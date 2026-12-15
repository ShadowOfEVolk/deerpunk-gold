//! BSP worldspawn + brush-submodel visual build: the parsed map the
//! frame-budgeted build consumes, the mesh-slab upload, and the per-entity
//! child visual spawns.

use std::collections::HashMap;
use std::path::Path;

use deerpunk_engine_sdk::engine::components::{Mesh3D, TransformComponent};
use deerpunk_engine_sdk::engine::material::{DrawMaterial, MaterialHandle};
use deerpunk_engine_sdk::engine::resource::mesh_handle::MeshHandle;
use deerpunk_engine_sdk::{Component, EngineApi, EntityId};
use gold_bsp_common::components::BspModel;
use gold_bsp_common::{BrushStyle, WorldVisual};

use crate::pvs::WorldPvs;
use crate::sidecars::SidecarIndex;

/// The parsed map the frame-budgeted visual build consumes: `world_visual`
/// plus the per-submodel render styles — parsed exactly once per map
/// (`map_brush_styles` re-reads the whole BSP per call, so caching it also
/// drops the second full parse the one-shot build used to do). Lives in the
/// caller's world state between the parse frame and the last batch frame.
pub struct BspBuild {
    /// The parsed world visual (worldspawn + brush-submodel groups).
    pub visual: WorldVisual,
    /// Per-submodel render styles (`map_brush_styles`).
    pub styles: HashMap<u32, BrushStyle>,
    /// Index of the next group to process in `visual.groups`.
    pub next_group: usize,
    /// Resolved materials, parallel to `visual.groups[0..next_group]` —
    /// phase 1 fills this budgeted per frame; phase 2 spawns with it.
    pub mats: Vec<MaterialHandle>,
    /// PrimeXT texture sidecars found for this map's miptex names (probed
    /// once here, at load; referenced read-only during the material phase).
    pub sidecars: SidecarIndex,
}

impl BspBuild {
    /// Fresh build at the start of the material phase.
    pub fn new(visual: WorldVisual, styles: HashMap<u32, BrushStyle>) -> Self {
        // The gamedir is the caller's cwd (the `maps/<name>.bsp` convention).
        let sidecars = SidecarIndex::scan(
            Path::new("textures"),
            visual.groups.iter().map(|g| &g.texture),
        );
        Self {
            visual,
            styles,
            next_group: 0,
            mats: Vec::new(),
            sidecars,
        }
    }
}

/// One uploaded brush-submodel group: BSP model index, its GPU mesh, the
/// shared per-texture brush material and the mesh bounds.
pub struct BrushGroup {
    model: u32,
    mesh: MeshHandle,
    mat: MaterialHandle,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

/// One-shot upload phase of the frame-budgeted BSP build: every group's mesh
/// is created under ONE slab-batch id (`MeshApi::create_from_mesh_batch`), so
/// the renderer uploads the whole map as a single vertex+index allocation and
/// each group's `Mesh3D` still draws only its own sub-range; the worldspawn
/// `MultiMesh3D` and the brush-submodel `BrushGroup`s spawn right after
/// (registry inserts are CPU-cheap). Brush-submodel meshes are not referenced
/// yet — the renderer uploads them ownerless into the same slab, and
/// [`spawn_brush_children`] cache-hits once the replicated entities spawn
/// their children.
///
/// `world_pvs` receives the world mesh + groups; `brush_groups` receives the
/// brush-submodel groups (worldspawn multicast). Returns `false` on upload
/// failure — the caller drops the map selection.
pub fn upload_world(
    api: &EngineApi,
    build: &mut BspBuild,
    world_pvs: &mut WorldPvs,
    brush_groups: &mut Vec<BrushGroup>,
    slab_batch: u64,
    map_name: &str,
) -> bool {
    // Worldspawn: ONE mesh (all leaf groups) + ONE MultiMesh3D entity. The
    // engine keeps the mesh alive through the component (mesh-adopt on set).
    let world_mesh_handle = api
        .mesh
        .create_from_mesh_batch(&build.visual.world_mesh, slab_batch);
    if world_mesh_handle == MeshHandle::INVALID {
        log::error!("[gold-bsp] bsp worldspawn mesh upload failed");
        return false;
    }
    let mut mm_groups = Vec::new();
    for (i, group) in build.visual.groups.iter().enumerate() {
        let mat = build.mats[i];
        if group.model != 0 {
            // Brush submodel: its own mesh — child visuals spawn on the
            // replicated `BspModel` entities in `spawn_brush_children`
            // (geometry is baked in world space).
            let mesh_handle = api.mesh.create_from_mesh_batch(&group.mesh, slab_batch);
            if mesh_handle == MeshHandle::INVALID {
                log::error!("[gold-bsp] bsp mesh upload failed for '{}'", group.texture);
                return false;
            }
            brush_groups.push(BrushGroup {
                model: group.model,
                mesh: mesh_handle,
                mat,
                bounds_min: group.mesh.bounds_min,
                bounds_max: group.mesh.bounds_max,
            });
        } else {
            mm_groups.push(world_pvs.make_group(
                group.first_index,
                group.index_count,
                mat,
                group.bounds_min,
                group.bounds_max,
            ));
        }
    }
    let worldspawn_groups = mm_groups.len();
    if !world_pvs.build(api, world_mesh_handle, mm_groups) {
        return false;
    }
    log::info!(
        "[gold-bsp] worldspawn MultiMesh3D armed ({worldspawn_groups} leaf groups) \
         + {} brush submodel groups 'maps/{map_name}.bsp' (slab batch {slab_batch}: one mesh \
         upload); attaches to the replicated Worldspawn entity on its OnAdd",
        brush_groups.len()
    );
    true
}

/// Spawn child visual entities for the replicated brush entities
/// (`BspModel{index}`): one child per uploaded group of that submodel,
/// identity transform, parented to the net entity (`ChildOf`) so destroying
/// the entity takes the visuals with it. Runs per frame next to the visual
/// build: the query is one call, spawns happen only for new entities and
/// newly uploaded groups (the group list grows across batch frames), and
/// vanished entities (stream-out/destroy) have their children destroyed.
///
/// `children` is the caller-owned bookkeeping map (replicated entity → its
/// child visuals); an entity that vanishes from the `BspModel` query
/// (stream-out/destroy) has its children destroyed.
pub fn spawn_brush_children(
    api: &EngineApi,
    groups: &[BrushGroup],
    children: &mut HashMap<EntityId, Vec<EntityId>>,
) {
    if groups.is_empty() {
        return; // map has no brush geometry (yet)
    }
    let bsp_model_id = BspModel::index();
    let w = &api.client_world;
    let indexed: Vec<(EntityId, u32)> = w
        .query(&[bsp_model_id], &[])
        .into_iter()
        .filter_map(|e| {
            w.get::<BspModel>(e, bsp_model_id)
                .filter(|b| b.index > 0)
                .map(|b| (e, b.index))
        })
        .collect();

    // Stream-out/destroy: children of entities no longer in the query die
    // with it (the entity itself may already be gone — flecs cascades
    // ChildOf deletes — so skip dead handles).
    let alive: std::collections::HashSet<EntityId> = indexed.iter().map(|&(e, _)| e).collect();
    let gone: Vec<EntityId> = children
        .keys()
        .copied()
        .filter(|e| !alive.contains(e))
        .collect();
    for e in gone {
        if let Some(kids) = children.remove(&e) {
            for child in kids {
                if w.is_alive(child) {
                    w.destroy(child);
                }
            }
        }
    }

    // New entities + newly uploaded groups: one child per group of the
    // entity's submodel. Several entities sharing a model index each get
    // their own children. Groups upload across batch frames, so a child
    // list grows with `groups`: the first `children.len()` groups of the
    // filtered walk already have their child (children spawn in the same
    // order the groups append), the rest spawn as their group lands —
    // entities already fully covered cost the walk and nothing else.
    for (e, index) in indexed {
        let kids = children.entry(e).or_default();
        // BSP vertices are already model-local. Only the parent applies origin.
        let mut covered = kids.len();
        for g in groups.iter().filter(|g| g.model == index) {
            if covered > 0 {
                covered -= 1;
                continue;
            }
            let child = w.spawn();
            w.set(
                child,
                TransformComponent::index(),
                TransformComponent::default(),
            );
            w.set(
                child,
                Mesh3D::index(),
                Mesh3D::with_handle(g.mesh).set_local_bounds(g.bounds_min, g.bounds_max),
            );
            w.set(
                child,
                DrawMaterial::index(),
                DrawMaterial::with_handle(g.mat),
            );
            w.set_parent(child, Some(e));
            kids.push(child);
        }
    }
}
