//! Client-side static map collider: GoldSrc brush convex volumes → engine
//! `PhysCollider` components on worldspawn and collision-enabled brushes.
//! A visible BSP model alone does not imply a solid body.

use std::collections::{HashMap, HashSet};

use deerpunk_engine_sdk::client_world::ClientWorldApi;
use deerpunk_engine_sdk::engine::components::TransformComponent;
use deerpunk_engine_sdk::engine::physics::RigidBody;
use deerpunk_engine_sdk::engine::physics::{
    abi::{Collider, BODY_TYPE_KINEMATIC},
    categories, PhysCollider,
};
use deerpunk_engine_sdk::physics::ColliderPart;
use deerpunk_engine_sdk::{Component, EngineApi, EntityId};
use glam::Vec3;
use gold_bsp_common::components::BspModel;
use gold_bsp_common::{generate_shapes_from_resource, BrushBody, BspResource};

/// One BSP model's registered shape handles + parts descriptors, shared by
/// every static entity of that model (worldspawn = key `0`); built once per
/// map. Movable brushes use the same model-local shapes as static ones.
struct ModelShapes {
    shapes: Vec<u32>,
    parts: Vec<ColliderPart>,
}

/// Client map-collider state the game owns across frames: the parsed
/// per-model shapes and the host physics parts handles of the worldspawn +
/// brush-entity colliders, released on scene flush / map change
/// ([`release_map_colliders`]).
#[derive(Default)]
pub struct MapColliderState {
    pending: Option<Result<HashMap<u32, Vec<gold_bsp_common::BrushConvex>>, String>>,
    /// Parsed once per map; `None` until the first ensure / after a release.
    models: Option<HashMap<u32, ModelShapes>>,
    /// Worldspawn (model 0) collider: entity + its parts handle.
    worldspawn: Option<(EntityId, u32)>,
    /// Brush entity (`BspModel{index>0}`) → its own collider handles.
    entities: HashMap<EntityId, u32>,
    /// The one parse attempt per map is spent (built or failed); reset by
    /// `release_map_colliders`.
    tried: bool,
}

impl MapColliderState {
    /// Transfer decoded CPU geometry; shape handles are created only on the owner thread.
    pub fn stage(
        &mut self,
        geometry: Result<HashMap<u32, Vec<gold_bsp_common::BrushConvex>>, String>,
    ) {
        self.pending = Some(geometry);
    }
    /// The one-attempt map-collider parse is spent (built or failed) — the
    /// loading screen's COLLIDER phase is over either way.
    pub fn tried(&self) -> bool {
        self.tried
    }

    /// The worldspawn collider is attached: the predicted pawn may run its
    /// pmove against the map.
    pub fn worldspawn_ready(&self) -> bool {
        self.worldspawn.is_some()
    }
}

/// Attach a static brush collider to a client-world entity: register `parts`
/// and set the `PhysCollider` component the physics backend's OnSet observer
/// (flecs name "PhysCollider") turns into a static body on the entity
/// transform. An identity `TransformComponent` is set first only when the
/// entity has none — the geometry is world-baked so the pose is identity, and
/// replicated brush entities already carry that transform from their prefab.
/// Returns the parts handle (the caller releases it).
fn attach_brush_collider(
    api: &EngineApi,
    world: &ClientWorldApi,
    entity: EntityId,
    parts: &[ColliderPart],
    body: BrushBody,
    category: u32,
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
    let mut collider = Collider::static_parts(handle, category, 0xFFFF);
    if body == BrushBody::Kinematic {
        // Kinematic: the replicated entity transform is the pose and the
        // backend teleports the body to it each tick.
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

/// Client-side static map collider ensure: parse the map's hull-0 convex
/// volumes grouped per BSP model once (one file read), attach a `PhysCollider`
/// built from model 0's volumes to the worldspawn entity once it is known, and
/// attach a collider to submodels with the game's collision marker `M`.
/// Runs per frame next to the visual build; the parse is
/// gated by one attempt per map (`tried`).
///
/// Runs after every scene flush: the caller ([`release_map_colliders`]) has
/// freed the old handles and reset the state, so the new world rebuilds from
/// scratch. `worldspawn_entity` comes from the replicated-worldspawn OnAdd
/// hook. Any failure (missing BSP, physics backend unavailable) is logged and
/// leaves no shape registered; the one attempt is still spent.
/// `brush_category` runs once per attached submodel, not on every query.
/// Worldspawn always uses `TERRAIN`.
pub fn ensure_map_colliders<M: Component + Copy>(
    api: &EngineApi,
    state: &mut MapColliderState,
    worldspawn_entity: Option<EntityId>,
    bsp: &BspResource,
    brush_category: impl Fn(M) -> u32,
) {
    if state.models.is_none() {
        if state.tried {
            return;
        }
        // One attempt per map: a failure must not retry the parse every frame.
        state.tried = true;
        let start = std::time::Instant::now();
        let by_model = match state.pending.take().unwrap_or_else(|| bsp.convexes()) {
            Ok(by_model) => by_model,
            Err(e) => {
                log::error!(
                    "[gold-bsp] map convexes failed ({}): {e}",
                    bsp.path().display()
                );
                return;
            }
        };
        // A map with no hull-0 solid space anywhere is degenerate: the
        // all-models trimesh on the worldspawn is the fallback.
        let degenerate = by_model.values().all(|volumes| volumes.is_empty());
        let mut models = HashMap::with_capacity(by_model.len());
        if degenerate {
            match generate_shapes_from_resource(api, &[], bsp) {
                Some(shapes) => {
                    models.insert(
                        0,
                        ModelShapes {
                            shapes: shapes.shapes,
                            parts: shapes.parts,
                        },
                    );
                }
                None => return,
            }
        } else {
            for (index, volumes) in by_model {
                if volumes.is_empty() {
                    continue;
                }
                match generate_shapes_from_resource(api, &volumes, bsp) {
                    Some(shapes) => {
                        models.insert(
                            index,
                            ModelShapes {
                                shapes: shapes.shapes,
                                parts: shapes.parts,
                            },
                        );
                    }
                    None => {
                        for model in models.values() {
                            for handle in &model.shapes {
                                api.physics.destroy_shape(*handle);
                            }
                        }
                        return;
                    }
                }
            }
        }
        log::info!(
            "[map-load] client shapes_ms={:.2} models={}",
            start.elapsed().as_secs_f64() * 1000.0,
            models.len()
        );
        state.models = Some(models);
    }

    // Worldspawn collider: attach once its replicated entity is known.
    if state.worldspawn.is_none() {
        if let Some(entity) = worldspawn_entity {
            if let Some(model) = state.models.as_ref().and_then(|m| m.get(&0)) {
                let start = std::time::Instant::now();
                if let Some(parts) = attach_brush_collider(
                    api,
                    &api.client_world,
                    entity,
                    &model.parts,
                    BrushBody::Static,
                    categories::TERRAIN,
                ) {
                    log::info!(
                        "[gold-bsp] map collider: {} parts (worldspawn {entity:#x})",
                        model.parts.len()
                    );
                    log::info!(
                        "[map-load] client world_attach_ms={:.2}",
                        start.elapsed().as_secs_f64() * 1000.0
                    );
                    state.worldspawn = Some((entity, parts));
                }
            }
        }
    }

    // Brush entities: attach a collider to those lacking one.
    let world = &api.client_world;
    let bsp_model_id = BspModel::index();
    let marker_id = M::index();
    let indexed = world.query(&[bsp_model_id, marker_id], &[]);

    // Stream-out/destroy: an entity gone from the query had its static body
    // die with it (flecs cascades); release its parts handle. The shared shape
    // handles survive until release.
    if !state.entities.is_empty() {
        let alive: HashSet<EntityId> = indexed.iter().copied().collect();
        state.entities.retain(|entity, collider| {
            if alive.contains(entity) {
                return true;
            }
            api.physics.destroy_parts(*collider);
            false
        });
    }

    for entity in indexed {
        if state.entities.contains_key(&entity) {
            continue;
        }
        // An entity that already carries a collider (its prefab declared one)
        // is left alone.
        if world.has(entity, PhysCollider::index()) {
            continue;
        }
        let Some(brush) = world.get::<BspModel>(entity, bsp_model_id) else {
            continue;
        };
        if brush.index == 0 {
            continue;
        }
        let Some(model) = state.models.as_ref().and_then(|m| m.get(&brush.index)) else {
            continue;
        };
        let Some(marker) = world.get::<M>(entity, marker_id) else {
            continue;
        };
        let body = if world
            .get::<TransformComponent>(entity, TransformComponent::index())
            .is_some_and(|tf| tf.position != Vec3::ZERO)
        {
            BrushBody::Kinematic
        } else {
            BrushBody::Static
        };
        if let Some(parts) = attach_brush_collider(
            api,
            world,
            entity,
            &model.parts,
            body,
            brush_category(marker),
        ) {
            state.entities.insert(entity, parts);
        }
    }
}

/// Release the client map collider's host physics arena handles and reset the
/// build state (scene flush / map change): every entity's parts handle dies,
/// then the per-model shape handles.
pub fn release_map_colliders(api: &EngineApi, state: &mut MapColliderState) {
    if let Some((_, parts)) = state.worldspawn.take() {
        if parts != 0 {
            api.physics.destroy_parts(parts);
        }
    }
    for (_, parts) in state.entities.drain() {
        api.physics.destroy_parts(parts);
    }
    if let Some(models) = state.models.take() {
        for model in models.into_values() {
            for handle in model.shapes {
                api.physics.destroy_shape(handle);
            }
        }
    }
    state.pending = None;
    state.tried = false;
}
