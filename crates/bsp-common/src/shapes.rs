//! Brush collision shapes for the engine physics backend, plus the shared
//! "attach as a component" step.
//!
//! BSP hulls and mesh vertices share the same model-local space. A movable
//! brush applies the entity transform once, through its kinematic body.

use std::path::Path;

use deerpunk_engine_common::physics::RigidBody;
use deerpunk_engine_sdk::engine::components::TransformComponent;
use deerpunk_engine_sdk::engine::physics::{
    abi::{Collider, BODY_TYPE_KINEMATIC},
    categories, encode_shape_box, encode_shape_convex, encode_shape_trimesh, PhysCollider,
};
use deerpunk_engine_sdk::physics::ColliderPart;
use deerpunk_engine_sdk::world::WorldApiResolved;
use deerpunk_engine_sdk::{Component, EngineApi, EntityId};

use crate::{map_trimesh, BrushConvex};

/// Physics body a brush collider attaches as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrushBody {
    /// World-baked geometry on a static body: the map case, the pose never
    /// changes.
    Static,
    /// Pivot-centred geometry on a kinematic body: the entity transform is the
    /// pose and the backend teleports the body to it every tick.
    Kinematic,
}

/// A collider built from brush geometry: the registered shape handles and
/// their parts list, a log summary and the lowest z of the geometry
/// (fall-rescue bounds).
pub struct BrushShapes {
    pub shapes: Vec<u32>,
    pub parts: Vec<ColliderPart>,
    pub desc: String,
    pub min_z: f32,
}

/// Encode one shape per model-local convex, or the fallback map trimesh
/// when the world has no hull-0 solid space.
pub fn generate_shapes(
    api: &EngineApi,
    convexes: &[BrushConvex],
    bsp_path: &Path,
) -> Option<BrushShapes> {
    if convexes.is_empty() {
        let (verts, indices) = match map_trimesh(bsp_path) {
            Ok(mesh) => mesh,
            Err(e) => {
                log::error!(
                    "[gold-bsp] map trimesh failed ({}): {e}",
                    bsp_path.display()
                );
                return None;
            }
        };
        let shape = api
            .physics
            .create_shape(&encode_shape_trimesh(&verts, &indices));
        if shape == 0 {
            log::error!("[gold-bsp] map collider: create_shape failed");
            return None;
        }
        return Some(BrushShapes {
            min_z: verts.iter().map(|v| v[2]).fold(f32::INFINITY, f32::min),
            shapes: vec![shape],
            parts: vec![ColliderPart::identity(shape)],
            desc: format!("trimesh {} tris", indices.len() / 3),
        });
    }
    let min_z = convexes
        .iter()
        .map(|c| match c {
            BrushConvex::AxisBox { mins, .. } => mins[2],
            BrushConvex::Hull { vertices } => {
                vertices.iter().map(|v| v[2]).fold(f32::INFINITY, f32::min)
            }
        })
        .fold(f32::INFINITY, f32::min);
    let mut out = BrushShapes {
        shapes: Vec::with_capacity(convexes.len()),
        parts: Vec::with_capacity(convexes.len()),
        desc: String::new(),
        min_z,
    };
    for convex in convexes {
        let (blob, center) = match convex {
            BrushConvex::AxisBox { mins, maxs } => (
                encode_shape_box([
                    (maxs[0] - mins[0]) * 0.5,
                    (maxs[1] - mins[1]) * 0.5,
                    (maxs[2] - mins[2]) * 0.5,
                ]),
                [
                    (mins[0] + maxs[0]) * 0.5,
                    (mins[1] + maxs[1]) * 0.5,
                    (mins[2] + maxs[2]) * 0.5,
                ],
            ),
            BrushConvex::Hull { vertices } => (encode_shape_convex(vertices), [0.0; 3]),
        };
        let shape = api.physics.create_shape(&blob);
        if shape == 0 {
            log::error!("[gold-bsp] map collider: create_shape failed");
            for handle in out.shapes.drain(..) {
                api.physics.destroy_shape(handle);
            }
            return None;
        }
        out.shapes.push(shape);
        out.parts.push(ColliderPart::with_pos(shape, center));
    }
    let boxes = convexes
        .iter()
        .filter(|c| matches!(c, BrushConvex::AxisBox { .. }))
        .count();
    out.desc = format!("{} convex volumes ({boxes} boxes)", convexes.len());
    Some(out)
}

/// Attach a brush collider to a server-world entity: register `parts` (one
/// body carries every part) and set the `PhysCollider` component. An identity
/// `TransformComponent` is set first **only when the entity has none** — the
/// backend's `PhysCollider` OnSet observer reads the transform for the body
/// pose: identity for world-baked ([`BrushBody::Static`]) geometry, the entity
/// pivot for a kinematic brush. Category `TERRAIN`, not 0: a Rapier collider
/// with memberships = 0 intersects no query filter and capsule casts would
/// never see it. [`BrushBody::Kinematic`] also sets `RigidBody`, which is what
/// makes the backend run its per-tick pose prepare for the entity. Returns the
/// parts handle (the caller releases it), `None` on `create_parts` failure.
pub fn attach_brush_collider(
    api: &EngineApi,
    world: &WorldApiResolved,
    entity: EntityId,
    parts: &[ColliderPart],
    body: BrushBody,
) -> Option<u32> {
    let handle = api.physics.create_parts(parts);
    if handle == 0 {
        log::error!("[gold-bsp] map collider: create_parts failed");
        return None;
    }
    if !world.has(entity, TransformComponent::index()) {
        world.set(
            entity,
            TransformComponent::index(),
            TransformComponent::default(),
        );
    }
    let mut collider = Collider::static_parts(handle, categories::TERRAIN, 0xFFFF);
    if body == BrushBody::Kinematic {
        collider.body_type = BODY_TYPE_KINEMATIC;
        world.set(
            entity,
            RigidBody::index(),
            RigidBody {
                body_type: BODY_TYPE_KINEMATIC,
                gravity_scale: 0.0,
                linear_damping: 0.0,
                angular_damping: 0.0,
                ccd_enabled: 0,
                can_sleep: 0,
            },
        );
    }
    world.set(entity, PhysCollider::index(), collider);
    Some(handle)
}

