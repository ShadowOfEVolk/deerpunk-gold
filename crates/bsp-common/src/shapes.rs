//! Brush collision shapes for the engine physics backend, plus the shared
//! "attach as a component" step.
//!
//! [`generate_shapes`] turns world-baked volumes
//! ([`crate::map_brush_convexes`] / [`crate::map_brush_convexes_by_model`])
//! into engine physics shapes; an empty volume list falls back to the
//! all-models trimesh.

use std::path::Path;

use deerpunk_engine_sdk::engine::components::TransformComponent;
use deerpunk_engine_sdk::engine::physics::{
    abi::Collider, categories, encode_shape_box, encode_shape_convex, encode_shape_trimesh,
    PhysCollider,
};
use deerpunk_engine_sdk::physics::ColliderPart;
use deerpunk_engine_sdk::world::WorldApiResolved;
use deerpunk_engine_sdk::{Component, EngineApi, EntityId};

use crate::{map_trimesh, BrushConvex};

/// A static collider built from brush geometry: the registered shape handles
/// and their parts list (identity transform — the volumes are world-baked),
/// a log summary and the lowest z of the geometry (fall-rescue bounds).
pub struct BrushShapes {
    pub shapes: Vec<u32>,
    pub parts: Vec<ColliderPart>,
    pub desc: String,
    pub min_z: f32,
}

/// Encode brush volumes as physics shapes: one shape per convex volume, boxes
/// translated to their center, hulls world-baked. An empty list is a
/// degenerate map without hull-0 solid space: the all-models trimesh is used
/// instead so there is still something to stand on. `None` after a logged
/// failure, with no shape left registered.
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
    let mut out = BrushShapes {
        shapes: Vec::with_capacity(convexes.len()),
        parts: Vec::with_capacity(convexes.len()),
        desc: String::new(),
        min_z: f32::INFINITY,
    };
    for convex in convexes {
        // Boxes translate to their center; hulls are world-baked (identity
        // local transform).
        let (blob, center) = match convex {
            BrushConvex::AxisBox { mins, maxs } => {
                out.min_z = out.min_z.min(mins[2]);
                (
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
                )
            }
            BrushConvex::Hull { vertices } => {
                out.min_z = out
                    .min_z
                    .min(vertices.iter().map(|v| v[2]).fold(f32::INFINITY, f32::min));
                (encode_shape_convex(vertices), [0.0; 3])
            }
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

/// Attach a static brush collider to a server-world entity: register `parts`
/// (one static body carries every part) and set the `PhysCollider` component.
/// An identity `TransformComponent` is set first **only when the entity has
/// none** — the backend's `PhysCollider` OnSet observer reads the transform
/// for the static body pose, and the geometry is world-baked so the pose is
/// identity; replicated brush entities already carry that identity transform
/// from their prefab. Category `TERRAIN`, not 0: a Rapier collider with
/// memberships = 0 intersects no query filter and capsule casts would never
/// see it. Returns the parts handle (the caller releases it), `None` on
/// `create_parts` failure.
pub fn attach_brush_collider(
    api: &EngineApi,
    world: &WorldApiResolved,
    entity: EntityId,
    parts: &[ColliderPart],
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
    world.set(
        entity,
        PhysCollider::index(),
        Collider::static_parts(handle, categories::TERRAIN, 0xFFFF),
    );
    Some(handle)
}
