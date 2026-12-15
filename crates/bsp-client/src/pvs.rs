//! Worldspawn as ONE `MultiMesh3D` entity: every leaf group (texture × leaf)
//! is a group of the same component, visibility is a bit mask. The component
//! lives on the REPLICATED worldspawn entity (`Worldspawn` marker, StreamIn);
//! its OnAdd is the attach point — no anonymous entity is spawned anymore.
//!
//! The plan (per-leaf visible-LEAF masks + the hull-0 tree) is computed in one
//! pass while parsing the map in [`gold_bsp_common::pvs`]. Here it is expanded
//! into per-leaf GROUP masks (bit `g` = component group `g`): a group is
//! visible ⇔ its leaf is in the viewer's current leaf VIS row. The rows are
//! precomputed at load (SoA flat `u64`, one allocation) and live in this state
//! for the whole map — the component points at them (`mask_words > 4` is the
//! pointer form; `MultiMesh3D` contract: the caller owns the memory while the
//! component is alive).
//!
//! A leaf change is ONE component write (`client_world::set`): the engine
//! rewrites the slot's draw list in place (pre-reserved, no allocations) and
//! silences the invisible groups. The steady state (leaf unchanged) is zero
//! work, zero FFI. Degenerate VIS (no lump, `visleafs <= 1`, corrupt rows) is
//! a map-compile problem: every group is pinned for every leaf. Brush
//! submodels (func_*) and props are NOT in the PVS — they use frustum + HiZ.

use deerpunk_engine_sdk::engine::components::{MeshGroup, MultiMesh3D, RENDER_LAYER_DEFAULT_DRAW};
use deerpunk_engine_sdk::engine::material::MaterialHandle;
use deerpunk_engine_sdk::engine::resource::mesh_handle::MeshHandle;
use deerpunk_engine_sdk::{Component, EngineApi};
use gold_bsp_common::pvs::{Pvs, LEAF_ALWAYS, LEAF_NOT_IN_TREE};

/// Client-side worldspawn state (one per map).
pub struct WorldPvs {
    /// The map plan: per-leaf visible-leaf masks + the viewer-leaf tree.
    pvs: Option<Pvs>,
    /// The entity the visual is attached to.
    entity: u64,
    /// The replicated worldspawn entity (`Worldspawn` marker from the server):
    /// it arrives via StreamIn — before or after the visual build; the
    /// component is attached when both are present.
    worldspawn_entity: u64,
    /// The worldspawn mesh (one for all leaf groups).
    mesh: MeshHandle,
    /// Component groups in mask-bit order. Lives here for the whole map — the
    /// component points at this memory (caller-owned groups).
    groups: Vec<MeshGroup>,
    /// Per-cluster GROUP masks: row `c` = `rows[c * words .. + words]`, bit `g`
    /// = group `g` visible from cluster `c` (GoldSrc: cluster = leaf index − 1).
    rows: Vec<u64>,
    /// Words per row (`words_for_bits(group_count)`).
    words: usize,
    /// The "visible everything" row (degenerate VIS / viewer outside the tree /
    /// before the first update).
    all_row: Vec<u64>,
    /// Leaf of the current row (last written).
    cur_leaf: u32,
}

impl Default for WorldPvs {
    fn default() -> Self {
        Self {
            pvs: None,
            entity: 0,
            worldspawn_entity: 0,
            mesh: MeshHandle::INVALID,
            groups: Vec::new(),
            rows: Vec::new(),
            words: 0,
            all_row: Vec::new(),
            cur_leaf: LEAF_NOT_IN_TREE,
        }
    }
}

impl WorldPvs {
    /// The map parse finished: accept the plan and expand it into per-leaf
    /// group masks. `group_leafs` is the leaf of every worldspawn group in
    /// bit order (the `visual.groups` order, `model == 0`).
    pub fn on_map_parsed(&mut self, pvs: Option<Pvs>, group_leafs: &[u32]) {
        self.pvs = pvs;
        self.cur_leaf = LEAF_NOT_IN_TREE;
        let group_count = group_leafs.len() as u32;
        self.words = Pvs::words_for_bits(group_count);
        self.groups.clear();
        self.rows.clear();
        self.all_row.clear();
        let Some(pvs) = self.pvs.as_ref() else {
            return;
        };
        // Group → indices of the groups of this leaf (for row expansion).
        let mut leaf_groups: std::collections::HashMap<u32, Vec<u32>> = Default::default();
        let mut always_groups: Vec<u32> = Vec::new();
        for (g, &leaf) in group_leafs.iter().enumerate() {
            if leaf == LEAF_ALWAYS {
                always_groups.push(g as u32);
            } else {
                leaf_groups.entry(leaf).or_default().push(g as u32);
            }
        }
        // Cluster row c: bits of every group whose cluster is visible from c,
        // plus the bits of the "always" groups (visible from anywhere).
        self.all_row = vec![0u64; self.words];
        for (w, word) in self.all_row.iter_mut().enumerate() {
            let bits = (group_count.saturating_sub((w * 64) as u32)).min(64);
            *word = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
        }
        self.rows = vec![0u64; pvs.num_clusters as usize * self.words];
        for c in 0..pvs.num_clusters as usize {
            let row = &mut self.rows[c * self.words..(c + 1) * self.words];
            let vis = pvs.mask_for_leaf(c as u32);
            for (w, &vis_word) in vis.iter().enumerate() {
                if w >= self.words {
                    break;
                }
                let mut b = vis_word;
                while b != 0 {
                    let leaf = w as u32 * 64 + b.trailing_zeros();
                    b &= b - 1;
                    if let Some(group_bits) = leaf_groups.get(&leaf) {
                        for &g in group_bits {
                            row[(g / 64) as usize] |= 1u64 << (g % 64);
                        }
                    }
                }
            }
            for &g in &always_groups {
                row[(g / 64) as usize] |= 1u64 << (g % 64);
            }
        }
    }

    /// Visual build phase: remember the mesh (one for all leaf groups) and the
    /// caller-owned groups (mask-bit order). No entity is spawned — the visual
    /// attaches to the replicated worldspawn entity (`Worldspawn` marker) via
    /// [`Self::on_worldspawn_added`] / [`Self::attach`].
    pub fn build(&mut self, api: &EngineApi, mesh: MeshHandle, groups: Vec<MeshGroup>) -> bool {
        self.mesh = mesh;
        self.groups = groups;
        self.attach(api);
        true
    }

    /// Flecs OnAdd `Worldspawn` on the client world: the replicated worldspawn
    /// entity arrived. If the visual is already built the component attaches
    /// immediately; otherwise the entity is remembered and `build` attaches it
    /// once ready (StreamIn ↔ map load in any order).
    pub fn on_worldspawn_added(&mut self, api: &EngineApi, entity: u64) {
        if entity == 0 || self.entity != 0 {
            return;
        }
        self.worldspawn_entity = entity;
        self.attach(api);
    }

    /// Attach `MultiMesh3D` to the replicated worldspawn entity: both the
    /// entity and the built visual must be present. The starting mask is
    /// "visible everything" (before the first leaf update).
    fn attach(&mut self, api: &EngineApi) {
        if self.entity != 0
            || self.worldspawn_entity == 0
            || self.mesh == MeshHandle::INVALID
            || self.groups.is_empty()
        {
            return;
        }
        let entity = self.worldspawn_entity;
        self.entity = entity;
        self.write_mask(api, &self.all_row);
        log::info!(
            "[gold-bsp] MultiMesh3D attached to worldspawn entity {entity:#x} \
             ({} groups)",
            self.groups.len()
        );
    }

    /// Build a component group from a visual texture group.
    pub fn make_group(
        &self,
        first_index: u32,
        index_count: u32,
        material: MaterialHandle,
        bounds_min: [f32; 3],
        bounds_max: [f32; 3],
    ) -> MeshGroup {
        MeshGroup {
            first_index,
            index_count,
            vertex_offset: 0,
            material,
            bounds_min,
            bounds_max,
        }
    }

    /// World flush (reconnect/map change): the entity dies with the world (the
    /// scene slot drops it), the state resets — everything rebuilds on the
    /// next build.
    pub fn on_flush(&mut self) {
        self.pvs = None;
        self.entity = 0;
        self.worldspawn_entity = 0;
        self.mesh = MeshHandle::INVALID;
        self.groups.clear();
        self.rows.clear();
        self.all_row.clear();
        self.cur_leaf = LEAF_NOT_IN_TREE;
    }

    /// Component write with one mask row. Words ≤ 4 — inline; more — pointer
    /// form into caller-owned memory (the `rows` live in this state for the
    /// whole map).
    fn write_mask(&self, api: &EngineApi, row: &[u64]) {
        let value = MultiMesh3D {
            mesh: self.mesh,
            groups: self.groups.as_ptr(),
            group_count: self.groups.len() as u32,
            mask: {
                let mut m = [0u64; 4];
                if row.len() <= 4 {
                    m[..row.len()].copy_from_slice(row);
                } else {
                    m[0] = row.as_ptr() as u64;
                }
                m
            },
            mask_words: self.words as u32,
            // Worldspawn draws on the default layer (the PVS mask is its visibility).
            layer_mask: RENDER_LAYER_DEFAULT_DRAW,
        };
        api.client_world
            .set(self.entity, MultiMesh3D::index(), value);
    }

    /// Per-frame update: `eye` is the eye position (the flycam's for freecam,
    /// otherwise pawn + eye height). A leaf change is one component write;
    /// while the leaf is unchanged there is zero work, zero FFI.
    pub fn update(&mut self, api: &EngineApi, eye: Option<[f32; 3]>) {
        let Some(eye) = eye else {
            return;
        };
        let Some(pvs) = self.pvs.as_ref() else {
            return;
        };
        if self.groups.is_empty() || self.entity == 0 {
            return;
        }
        // Degenerate VIS / viewer outside the tree → pin everything. One
        // write, no allocations: the row lives in `rows`/`all_row`
        // (caller-owned memory, the component points at it too).
        // `r_nopvs 1` — the "everything visible" mask ignoring the leaf
        // (culling debug: compare the picture with and without PVS).
        let nopvs = api.cvar.get_f32_or("r_nopvs", 0.0) != 0.0;
        let leaf = if nopvs { u32::MAX } else { pvs.point_leaf(eye) };
        if leaf == self.cur_leaf {
            return;
        }
        // GoldSrc: cluster = leaf index − 1 (leaf 0 is the solid void; leaves
        // past the clusters are submodel ones without vis rows). All of those
        // take the "everything visible" row; otherwise the precomputed cluster
        // row.
        let cluster = leaf.saturating_sub(1);
        let row: &[u64] = if nopvs || pvs.degenerate || leaf == 0 || cluster >= pvs.num_clusters {
            &self.all_row
        } else {
            let start = cluster as usize * self.words;
            &self.rows[start..start + self.words]
        };
        self.write_mask(api, row);
        self.cur_leaf = leaf;
        log::debug!(
            "[gold-bsp] pvs: leaf {leaf} (cluster {cluster}/{}), visible groups {}/{} \
             (one component write)",
            pvs.num_clusters,
            Pvs::count_set(row),
            self.groups.len()
        );
    }
}
