//! Software PVS for the worldspawn geometry (GoldSrc VIS lump).
//!
//! The BSP's visibility lump carries one PVS bitset row per render cluster:
//! cluster `c` = leaf index `c + 1` (leaf 0 is the solid void catch-all;
//! GoldSrc numbering — xash3d `Mod_LoadLeafs` sets `cluster = leaf - 1` and
//! `R_MarkLeaves` maps PVS bit `b` to `leafs[b + 1]`). On top of it this
//! module builds the runtime culling plan the client needs:
//!
//! 1. **Leaf groups** — one worldspawn group per (texture, leaf): a face
//!    belongs to every leaf whose markfaces list references it (the BSP's
//!    own face→leaf membership, not a geometric approximation), so a shared
//!    face duplicates into each referencing leaf's group — conservative and
//!    correct. Faces no leaf references form the "always" group
//!    ([`LEAF_ALWAYS`]); brush-submodel faces keep one group per texture
//!    ([`NO_BIN`] — they are NOT PVS-culled; they keep frustum + HiZ).
//! 2. **Load-time precompute** — per-leaf visible-LEAF masks
//!    ([`Pvs::mask_for_leaf`]): the leaf's PVS row (fat-PVS'd around the
//!    leaf AABB, so a viewer parked on a boundary plane never pops) as leaf
//!    bits, own leaf always included. SoA flat `u64` words, one heap
//!    allocation for the whole table. The client maps these rows to group
//!    bits once at load (group visible ⇔ its leaf is in the viewer's row).
//! 3. **Runtime** — the client tracks the viewer leaf
//!    ([`Pvs::point_leaf`], integer hull-0 walk) and on a leaf change writes
//!    the ONE `MultiMesh3D` component with a pointer to that leaf's
//!    precomputed group-mask row. Nothing runs while the leaf is unchanged.
//!
//! Degenerate VIS (no lump, `visleafs <= 1`, corrupt rows) is a
//! map-compile problem, not something to work around: the plan stays
//! honest — [`Pvs::degenerate`] is set, the client pins every group for
//! every leaf and the machinery runs with zero writes.

use crate::records::{
    bsp_header, i16_at, i32_at, leaf_bounds_maxs, leaf_bounds_mins, leaf_contents, leaf_firstmarksurface,
    leaf_nummarksurfaces, leaf_visofs, lump_table, model_headnode, model_visleafs, plane_dist,
    plane_normal, tex_lump_bytes, u16_at, Lump, LEAF_SIZE, LUMP_LEAFS, LUMP_MARKSURFACES,
    LUMP_MODELS, LUMP_NODES, LUMP_PLANES, LUMP_VISIBILITY, MODEL_SIZE, NODE_SIZE, PLANE_SIZE,
};
use crate::visual::WalkFace;
/// `TexGroup.leaf` marker: brush-submodel groups (one per texture, not
/// PVS-culled).
pub const NO_BIN: u32 = u32::MAX;

/// `TexGroup.leaf` marker: worldspawn faces no leaf references (they draw
/// from every leaf's row — the compiler could not place them).
pub const LEAF_ALWAYS: u32 = u32::MAX - 1;

/// [`Pvs::point_leaf`] result: the hull-0 tree did not resolve (no tree,
/// depth guard, corrupt node) — the caller must pin everything.
pub const LEAF_NOT_IN_TREE: u32 = u32::MAX;

/// Hull-0 walk depth guard (corrupt cyclic tree).
const MAX_TREE_DEPTH: u32 = 128;

/// Fat-PVS pad around a leaf AABB (boundary-viewer pop guard), units.
pub const PVS_LEAF_PAD: f32 = 1.0;

/// The load-time PVS plan: per-leaf visible-leaf masks + the hull-0 tree
/// for viewer-leaf lookup. `mask_for_leaf` never allocates and never
/// panics — every corrupt/degenerate input resolves to the pin-everything
/// row.
pub struct Pvs {
    /// Render clusters with PVS rows (`model0.visleafs`); cluster `c` is
    /// leaf index `c + 1` (leaf 0 is the solid void).
    pub num_clusters: u32,
    /// Words per leaf-bit mask row.
    pub words: usize,
    /// True when the VIS lump is absent / degenerate / fully corrupt.
    /// Report the numbers, don't fake culling: the client pins every group.
    pub degenerate: bool,
    /// SoA masks: row `c` = `masks[c * words .. (c + 1) * words]`, leaf
    /// bits (fat-PVS'd, own leaf included).
    masks: Vec<u64>,
    /// Pin-everything row (bits `0..num_clusters`; out-of-range rows and a
    /// degenerate plan resolve here).
    all_mask: Vec<u64>,
    tree: LeafTree,
}

impl Pvs {
    /// Cluster-bit row for the viewer cluster (GoldSrc: cluster = leaf
    /// index − 1). Out-of-range clusters (a viewer leaf outside the vis
    /// range — the solid void leaf 0, brush-submodel leafs, the not-in-tree
    /// sentinel) return the pin-everything row — legacy engines render the
    /// world when the leaf has no VIS row, and so do we.
    pub fn mask_for_leaf(&self, cluster: u32) -> &[u64] {
        if cluster >= self.num_clusters {
            return &self.all_mask;
        }
        let start = cluster as usize * self.words;
        let end = start + self.words;
        self.masks.get(start..end).unwrap_or(&self.all_mask)
    }

    /// Hull-0 integer walk: **leaf index** holding `p` (the GoldSrc leafs
    /// array order; 0 = the solid void, leafs beyond `num_clusters` are
    /// brush-submodel leafs without vis rows). The caller maps to a cluster
    /// with `leaf - 1` ([`LEAF_NOT_IN_TREE`] when the tree is unusable).
    pub fn point_leaf(&self, p: [f32; 3]) -> u32 {
        self.tree.point_leaf(p)
    }

    /// Popcount of a mask (visible-leaf / group count for logs).
    pub fn count_set(mask: &[u64]) -> u32 {
        mask.iter().map(|w| w.count_ones()).sum()
    }

    /// `u64` words needed for a `count`-bit mask.
    pub fn words_for_bits(count: u32) -> usize {
        (count as usize).div_ceil(64)
    }
}

/// The world hull without render data. Negative child `i` means leaf `-i - 1`.
#[derive(Default)]
pub struct LeafTree {
    root: i32,
    nodes: Vec<(i32, [i16; 2])>,
    planes: Vec<([f32; 3], f32)>,
}

impl LeafTree {
    fn read(data: &[u8], lumps: &[Lump; 15], root: i32) -> Result<Self, String> {
        let nodes = lump_table(data, lumps[LUMP_NODES], NODE_SIZE)?;
        let planes = lump_table(data, lumps[LUMP_PLANES], PLANE_SIZE)?;
        Ok(Self {
            root,
            nodes: (0..nodes.len())
                .map(|i| {
                    let node = nodes.get(i).expect("index within node table");
                    (i32_at(node, 0), [i16_at(node, 4), i16_at(node, 6)])
                })
                .collect(),
            planes: (0..planes.len())
                .map(|i| {
                    let plane = planes.get(i).expect("index within plane table");
                    (plane_normal(plane), plane_dist(plane))
                })
                .collect(),
        })
    }

    fn split(&self, node: i32) -> Option<([i16; 2], [f32; 3], f32)> {
        let &(plane, children) = self.nodes.get(node as usize)?;
        let &(n, dist) = self.planes.get(plane as usize)?;
        Some((children, n, dist))
    }

    /// Raw leaf index, including the solid void (0), or [`LEAF_NOT_IN_TREE`].
    pub fn point_leaf(&self, p: [f32; 3]) -> u32 {
        if self.root < 0 || !p.into_iter().all(f32::is_finite) {
            return LEAF_NOT_IN_TREE;
        }
        let mut node = self.root;
        let mut depth = 0u32;
        loop {
            if node < 0 {
                return (-node - 1) as u32;
            }
            depth += 1;
            if depth > MAX_TREE_DEPTH {
                return LEAF_NOT_IN_TREE;
            }
            let Some((children, n, dist)) = self.split(node) else {
                return LEAF_NOT_IN_TREE;
            };
            let d = crate::records::dot(n, p) - dist;
            if !d.is_finite() {
                return LEAF_NOT_IN_TREE;
            }
            node = if d >= 0.0 {
                i32::from(children[0])
            } else {
                i32::from(children[1])
            };
        }
    }

    /// All non-void cluster indices touched by a world-space box. A split
    /// tangent to a face counts both sides. Never return a partial result on
    /// corrupt input; an empty list means there is no safe restriction.
    pub fn box_clusters(
        &self,
        center: [f32; 3],
        half: [f32; 3],
        stack: &mut Vec<i32>,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        stack.clear();
        if self.root < 0 || !half.into_iter().all(|h| h.is_finite() && h >= 0.0) {
            return;
        }
        stack.push(self.root);
        let mut remaining = self.nodes.len();
        while let Some(node) = stack.pop() {
            if node < 0 {
                if node != -1 {
                    out.push((-node - 2) as u32);
                }
                continue;
            }
            // A tree visits each internal node at most once. Bound cycles
            // even when a broken split pushes *both* branches repeatedly.
            let Some((children, n, dist)) = self.split(node) else {
                out.clear();
                return;
            };
            let d = crate::records::dot(n, center) - dist;
            let r = crate::records::dot(n.map(f32::abs), half);
            if remaining == 0 || !d.is_finite() || !r.is_finite() {
                out.clear();
                return;
            }
            remaining -= 1;
            if d <= r {
                stack.push(i32::from(children[1]));
            }
            if d >= -r {
                stack.push(i32::from(children[0]));
            }
        }
    }
}

/// Raw world VIS rows and the owned hull-0 tree, without walking faces,
/// building render masks or retaining a second copy of the PVS matrix.
pub struct WorldVis<'a> {
    pub tree: LeafTree,
    pub num_clusters: u32,
    leafs: crate::records::Table<'a>,
    vis: &'a [u8],
}

impl<'a> WorldVis<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, String> {
        let lumps = bsp_header(data)?;
        let models = lump_table(data, lumps[LUMP_MODELS], MODEL_SIZE)?;
        let world = models.get(0).ok_or("missing world model")?;
        let leafs = lump_table(data, lumps[LUMP_LEAFS], LEAF_SIZE)?;
        let count = model_visleafs(world);
        if count < 0 || count as usize >= leafs.len() {
            return Err("world visleafs outside leaf table".into());
        }
        let vis = tex_lump_bytes(data, lumps[LUMP_VISIBILITY]);
        if vis.len() != lumps[LUMP_VISIBILITY].length as usize {
            return Err("truncated visibility lump".into());
        }
        let tree = LeafTree::read(data, &lumps, model_headnode(world))?;
        if tree.split(tree.root).is_none() {
            return Err("missing world visibility tree".into());
        }
        Ok(Self {
            tree,
            num_clusters: count as u32,
            leafs,
            vis,
        })
    }

    /// Load one LSB-first cluster row (leaf = cluster + 1), always including
    /// the viewer's own cluster. False means solid, missing or invalid VIS.
    pub fn read_row(&self, cluster: u32, row: &mut [u8]) -> bool {
        if cluster >= self.num_clusters || row.len() != self.num_clusters.div_ceil(8) as usize {
            return false;
        }
        let Some(leaf) = self.leafs.get(cluster as usize + 1) else {
            return false;
        };
        let Some(tail) = self.vis.get(leaf_visofs(leaf) as usize..) else {
            return false;
        };
        const CONTENTS_SOLID: i32 = -2;
        if leaf_contents(leaf) == CONTENTS_SOLID || decompress_into(tail, row).is_none() {
            return false;
        }
        row[cluster as usize / 8] |= 1 << (cluster % 8);
        true
    }
}

/// GoldSrc/Quake PVS row decompression (RLE of zero words: a `0x00` byte
/// is followed by a run-length byte skipping that many zero bytes).
/// Corrupt input (truncated, or a run overflowing the row) → `None` → the
/// caller pins everything for that leaf.
pub fn decompress_vis(inp: &[u8], num_clusters: u32) -> Option<Vec<u8>> {
    let row = ((num_clusters as usize) + 7) / 8;
    let mut out = vec![0u8; row];
    decompress_into(inp, &mut out)?;
    Some(out)
}

fn decompress_into(inp: &[u8], out: &mut [u8]) -> Option<()> {
    let row = out.len();
    let mut o = 0usize;
    let mut p = 0usize;
    while o < row {
        let b = *inp.get(p)?;
        if b != 0 {
            out[o] = b;
            o += 1;
            p += 1;
        } else {
            let run = usize::from(*inp.get(p + 1)?);
            p += 2;
            out.get_mut(o..o + run)?.fill(0);
            o += run;
        }
    }
    Some(())
}

/// Build result handed to the visual builder: the plan (`None` = no
/// worldspawn faces at all) and the per-walk-face leaf lists (model-0
/// faces: the leafs whose markfaces reference them — a shared face lists
/// in several leafs; empty = no leaf → the "always" group. Brush-submodel
/// faces: empty — they are not PVS'd).
pub(crate) struct PvsPlan {
    pub pvs: Option<Pvs>,
    pub face_leafs: Vec<Vec<u32>>,
}

/// Load-time precompute (runs once per map, on the parse frame): per-leaf
/// visible-leaf masks and the viewer-leaf tree. Fully total — any corrupt
/// lump degrades to the honest pin-everything plan, never to an error (a
/// broken VIS must not kill the map load).
pub(crate) fn build_pvs_plan(
    data: &[u8],
    lumps: &[Lump; 15],
    walk: &[WalkFace],
    face_to_walk: &[u32],
) -> PvsPlan {
    let mut face_leafs: Vec<Vec<u32>> = vec![Vec::new(); walk.len()];
    let Ok(models) = lump_table(data, lumps[LUMP_MODELS], MODEL_SIZE) else {
        return empty_plan(walk);
    };
    let Some(m0) = models.get(0) else {
        return empty_plan(walk);
    };
    let world_faces = walk.iter().filter(|f| f.model == 0).count();
    if world_faces == 0 {
        return PvsPlan {
            pvs: None,
            face_leafs,
        };
    }

    // --- visibility lump + leafs: rows + degeneracy report ---------------
    let vis = tex_lump_bytes(data, lumps[LUMP_VISIBILITY]);
    let visleafs = u32::try_from(model_visleafs(m0).max(0)).unwrap_or(0);
    let Ok(leafs) = lump_table(data, lumps[LUMP_LEAFS], LEAF_SIZE) else {
        // No usable leafs lump: honest pin-everything plan.
        return pin_all_plan(face_leafs);
    };
    // Corrupt guard: clusters must address real leafs.
    let num_clusters = visleafs.min(leafs.len() as u32);
    let words = Pvs::words_for_bits(num_clusters);

    // Face → clusters from the marksurface lists (the BSP's own membership).
    // GoldSrc cluster numbering (xash3d `Mod_LoadLeafs` / `R_MarkLeaves`):
    // leaf 0 is the solid void catch-all, cluster `c` = leaf index `c + 1`,
    // and PVS bit `b` addresses `leafs[b + 1]`. Leaf 0 has no row; leafs
    // beyond `num_clusters` are brush-submodel leafs without vis rows — a
    // worldspawn face referenced only by them (or by nothing) falls to the
    // "always" group below, never to a bit that does not exist.
    // Worldspawn faces only: submodel faces live in submodel trees, not PVS'd.
    let marks = tex_lump_bytes(data, lumps[LUMP_MARKSURFACES]);
    for cluster in 0..num_clusters {
        let leaf_idx = cluster as usize + 1;
        let Some(l) = leafs.get(leaf_idx) else { break };
        let first = usize::from(leaf_firstmarksurface(l));
        let count = usize::from(leaf_nummarksurfaces(l));
        for m in first..first.saturating_add(count) {
            let mb = m.checked_mul(2).and_then(|o| marks.get(o..o + 2));
            let Some(marksurf) = mb else { break };
            let fi = usize::from(u16_at(marksurf, 0));
            let wi = face_to_walk.get(fi).copied().unwrap_or(u32::MAX);
            if wi == u32::MAX {
                continue; // face not in the walk (tool texture / malformed)
            }
            if walk[wi as usize].model != 0 {
                continue;
            }
            face_leafs[wi as usize].push(cluster);
        }
    }

    // Raw PVS rows, decompressed once (cluster `c` reads leaf `c + 1` —
    // leaf 0 is the solid void; every render leaf has a cluster). Leaf rows
    // the compiler left empty (visofs < 0) resolve to pin-everything.
    let row_bytes = ((num_clusters as usize) + 7) / 8;
    let raw: Vec<Option<Vec<u8>>> = (0..num_clusters)
        .map(|c| {
            if vis.len() < row_bytes {
                None
            } else {
                leafs
                    .get(c as usize + 1)
                    .map(|l| leaf_visofs(l))
                    .filter(|&ofs| ofs >= 0)
                    .and_then(|ofs| vis.get(ofs as usize..))
                    .and_then(|tail| decompress_vis(tail, num_clusters))
            }
        })
        .collect();
    let valid_rows = raw.iter().filter(|r| r.is_some()).count();
    let degenerate = vis.is_empty() || num_clusters <= 1 || valid_rows == 0;

    // Fat PVS: each leaf's raw row OR'd with the raw rows of every leaf
    // whose AABB touches its pad-expanded AABB — a viewer parked on a
    // boundary plane must not pop between the two rows. O(n²) AABB overlap
    // with an early-x reject; load-time only.
    let leaf_aabb: Vec<[[f32; 3]; 2]> = (0..num_clusters as usize)
        .map(|c| match leafs.get(c + 1) {
            Some(l) => [leaf_bounds_mins(l), leaf_bounds_maxs(l)],
            None => [[0.0; 3]; 2],
        })
        .collect();
    let mut fat: Vec<Vec<u8>> = raw
        .iter()
        .map(|r| r.clone().unwrap_or_else(|| vec![0u8; row_bytes]))
        .collect();
    let pad = PVS_LEAF_PAD;
    for c in 0..num_clusters as usize {
        let (cmin, cmax) = (leaf_aabb[c][0], leaf_aabb[c][1]);
        for m in 0..num_clusters as usize {
            if m == c {
                continue;
            }
            let (mmin, mmax) = (leaf_aabb[m][0], leaf_aabb[m][1]);
            let mut touches = true;
            for a in 0..3 {
                if cmin[a] - pad > mmax[a] || cmax[a] + pad < mmin[a] {
                    touches = false;
                    break;
                }
            }
            if touches {
                let src = fat[m].clone();
                for (fb, mb) in fat[c].iter_mut().zip(&src) {
                    *fb |= mb;
                }
            }
        }
    }

    // Final rows: leaf bits (fat ∪ own); a leaf whose raw row is corrupt
    // pins every leaf. All-ones row for out-of-tree viewers.
    let mut all_mask = vec![0u64; words];
    for b in 0..num_clusters {
        all_mask[(b / 64) as usize] |= 1u64 << (b % 64);
    }
    let mut masks = vec![0u64; num_clusters as usize * words];
    for c in 0..num_clusters as usize {
        let row = &mut masks[c * words..(c + 1) * words];
        if raw[c].is_none() {
            row.copy_from_slice(&all_mask);
            continue;
        }
        row[c / 64] |= 1u64 << (c % 64); // own leaf always
        for (bi, byte) in fat[c].iter().enumerate() {
            if *byte == 0 {
                continue;
            }
            for k in 0..8u32 {
                if byte & (1 << k) == 0 {
                    continue;
                }
                let leaf = bi as u32 * 8 + k;
                if leaf < num_clusters {
                    row[(leaf / 64) as usize] |= 1u64 << (leaf % 64);
                }
            }
        }
    }

    let tree = LeafTree::read(data, lumps, model_headnode(m0)).unwrap_or_default();

    // Load report (also the degenerate-map numbers the user asked for).
    let density: usize = raw
        .iter()
        .filter_map(|r| r.as_ref())
        .map(|bytes| bytes.iter().map(|b| b.count_ones() as usize).sum::<usize>())
        .sum();
    let visible_avg = if degenerate {
        num_clusters
    } else {
        let sum: u64 = (0..num_clusters as usize)
            .map(|c| u64::from(Pvs::count_set(&masks[c * words..(c + 1) * words])))
            .sum();
        (sum / num_clusters.max(1) as u64) as u32
    };
    if degenerate {
        log::info!(
            "[gold-bsp] pvs: DEGENERATE VIS (lump {} B, visleafs {visleafs}, valid rows \
             {valid_rows}/{num_clusters}) — every leaf pins all groups",
            vis.len(),
        );
    } else {
        log::info!(
            "[gold-bsp] pvs: {} clusters, row {row_bytes} B, raw PVS density {:.1}%, \
             avg visible leafs {visible_avg}/{num_clusters} ({} B/leaf mask)",
            num_clusters,
            100.0 * density as f64 / (num_clusters as u64 * num_clusters as u64) as f64,
            words * 8,
        );
    }

    PvsPlan {
        pvs: Some(Pvs {
            num_clusters,
            words,
            degenerate,
            masks,
            all_mask,
            tree,
        }),
        face_leafs,
    }
}

/// No worldspawn faces (or a corrupt models lump): nothing to cull.
fn empty_plan(walk: &[WalkFace]) -> PvsPlan {
    PvsPlan {
        pvs: None,
        face_leafs: vec![Vec::new(); walk.len()],
    }
}

/// Worldspawn faces exist but the VIS/leafs lumps are unusable: an honest
/// pin-everything plan (every leaf row resolves to pin-everything; the
/// client pins every group).
fn pin_all_plan(face_leafs: Vec<Vec<u32>>) -> PvsPlan {
    log::info!("[gold-bsp] pvs: no usable VIS/leafs lumps — every leaf pins all groups");
    PvsPlan {
        pvs: Some(Pvs {
            num_clusters: 0,
            words: 0,
            degenerate: true,
            masks: Vec::new(),
            all_mask: Vec::new(),
            tree: LeafTree::default(),
        }),
        face_leafs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::records::bsp_header;

    /// Fixture map under `$GOLD_GAMEDIR`; `None` when the env var is unset.
    fn test_bsp() -> Option<std::path::PathBuf> {
        Some(
            std::path::Path::new(&std::env::var("GOLD_GAMEDIR").ok()?).join("maps/oldlifehome.bsp"),
        )
    }

    #[test]
    fn vis_decompression_rle() {
        // 10 clusters → 2-byte rows. Plain row: bits 0 and 9 set.
        let plain = [0b0000_0001, 0b0000_0010];
        assert_eq!(decompress_vis(&plain, 10).unwrap(), plain);
        // RLE: zero run of 1 then 0x40 → [0x00, 0x40].
        let rle = [0x00, 0x01, 0x40];
        assert_eq!(decompress_vis(&rle, 10).unwrap(), [0x00, 0x40]);
        // Truncated input → corrupt.
        assert!(decompress_vis(&[0x00], 10).is_none());
        assert!(decompress_vis(&[0x00, 0xFF], 10).is_none()); // run overflows
        assert!(decompress_vis(&[], 10).is_none());
        // 64 clusters → 8-byte rows; full RLE to the end.
        let long = [0x00, 0x08, 0x00, 0x00];
        assert_eq!(decompress_vis(&long, 64).unwrap(), [0; 8]);
    }

    #[test]
    fn box_clusters_include_tangents_and_drop_partial_results_on_bad_trees() {
        let mut tree = LeafTree {
            root: 0,
            nodes: vec![(0, [-2, 1]), (1, [-3, -1])],
            planes: vec![([1.0, 0.0, 0.0], 0.0), ([0.0, 0.0, 1.0], 32.0)],
        };
        let (mut stack, mut hits) = (Vec::new(), Vec::new());
        assert_eq!(tree.point_leaf([-1.0, 0.0, 64.0]), 2);
        assert_eq!(tree.point_leaf([-1.0, 0.0, 30.0]), 0);
        tree.box_clusters([4.0, 0.0, 36.0], [4.0; 3], &mut stack, &mut hits);
        assert_eq!(hits, [0, 1]);
        tree.box_clusters([-8.0, 0.0, 1.0], [4.0; 3], &mut stack, &mut hits);
        assert!(hits.is_empty());
        tree.nodes[1].1[0] = 1;
        tree.box_clusters([0.0, 0.0, 36.0], [4.0; 3], &mut stack, &mut hits);
        assert!(hits.is_empty());
    }

    #[test]
    fn raw_rows_skip_solid_missing_and_truncated_vis_and_reuse_the_output() {
        let mut bytes = [0u8; 11 * LEAF_SIZE];
        for (leaf, contents, offset) in [(1, -1i32, 0i32), (2, -2, 0), (3, -1, -1), (4, -1, 3)] {
            bytes[leaf * LEAF_SIZE..][..4].copy_from_slice(&contents.to_le_bytes());
            bytes[leaf * LEAF_SIZE + 4..][..4].copy_from_slice(&offset.to_le_bytes());
        }
        let lump = Lump { offset: 0, length: bytes.len() as u32 };
        let vis = WorldVis {
            tree: LeafTree::default(),
            num_clusters: 10,
            leafs: lump_table(&bytes, lump, LEAF_SIZE).unwrap(),
            vis: &[0, 1, 2, 0],
        };
        let mut row = [0xff; 2];
        assert!(vis.read_row(0, &mut row));
        assert_eq!(row, [1, 2]);
        for cluster in [1, 2, 3, 10] {
            assert!(!vis.read_row(cluster, &mut row));
        }
    }

    /// LEB32 helper for lump descriptors.
    fn le32(v: u32) -> [u8; 4] {
        v.to_le_bytes()
    }

    /// A synthetic BSP30 exercising the GoldSrc cluster mapping: leaf 0 is
    /// the solid void, clusters `c` = leaf `c + 1`, PVS bit `b` → leaf
    /// `b + 1`, and leafs beyond the vis range are submodel leafs without
    /// vis rows. 5 leafs, 3 clusters, 4 worldspawn faces:
    /// - face A: referenced by leafs 1 and 3 → clusters {0, 2}
    /// - face B: referenced only by leaf 3 (last cluster) → {2}
    /// - face C: referenced only by leaf 2 → {1}
    /// - face D: referenced only by leaf 4 (beyond vis range) → {} (always)
    #[test]
    fn cluster_mapping_synthetic_bsp() {
        // VIS rows (1 byte per cluster): row0 = {0,2} via RLE, row1 = {1},
        // row2 = {0,1,2}. Plus a corrupt row tail for the overflow check is
        // covered by `vis_decompression_rle`.
        let vis: Vec<u8> = [0x00u8, 0x00, 0x05, 0x02, 0x07].to_vec();
        // leafs: contents i32, visofs i32, mins/maxs i16[3], first u16,
        // count u16, ambient 4 B → 28 bytes.
        let leaf = |contents: i32, visofs: i32, first: u16, count: u16, min: i16, max: i16| {
            let mut b = Vec::with_capacity(28);
            b.extend_from_slice(&le32(contents as u32));
            b.extend_from_slice(&le32(visofs as u32));
            for v in [min, min, min, max, max, max] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&first.to_le_bytes());
            b.extend_from_slice(&count.to_le_bytes());
            b.extend_from_slice(&[0u8; 4]);
            b
        };
        let mut leafs_lump = Vec::new();
        // Distinct AABBs (fat-PVS merges only touching leafs): far apart on x.
        leafs_lump.extend(leaf(-2, 0, 0, 0, 0, 10)); // 0: solid void
        leafs_lump.extend(leaf(-1, 0, 0, 1, 0, 10)); // 1: cluster 0 → face A
        leafs_lump.extend(leaf(-1, 3, 1, 1, 100, 110)); // 2: cluster 1 → face C
        leafs_lump.extend(leaf(-1, 4, 2, 2, 200, 210)); // 3: cluster 2 → faces A, B
        leafs_lump.extend(leaf(-1, -1, 4, 1, 300, 310)); // 4: beyond vis → face D
        let marks_lump: Vec<u8> = [0u16, 2, 0, 1, 3]
            .iter()
            .flat_map(|m| m.to_le_bytes())
            .collect();
        // model0: visleafs 3, headnode -1 (no tree), firstface 0, numfaces 4.
        let mut m0 = vec![0u8; 64];
        let put = |b: &mut Vec<u8>, off: usize, v: i32| {
            b[off..off + 4].copy_from_slice(&le32(v as u32));
        };
        put(&mut m0, 52, 3); // visleafs
        put(&mut m0, 36, -1); // headnode0
        put(&mut m0, 56, 0); // firstface
        put(&mut m0, 60, 4); // numfaces
        let models_lump = m0;

        // Assemble the blob: header + raw lumps.
        let mut blob: Vec<u8> = Vec::new();
        blob.extend_from_slice(&le32(30)); // BSP30
        let mut lumps: [Lump; 15] = std::array::from_fn(|_| Lump {
            offset: 0,
            length: 0,
        });
        let section = |blob: &mut Vec<u8>, bytes: &[u8]| -> Lump {
            let offset = blob.len() as u32;
            blob.extend_from_slice(bytes);
            Lump {
                offset,
                length: bytes.len() as u32,
            }
        };
        lumps[LUMP_VISIBILITY] = section(&mut blob, &vis);
        lumps[LUMP_LEAFS] = section(&mut blob, &leafs_lump);
        lumps[LUMP_MARKSURFACES] = section(&mut blob, &marks_lump);
        lumps[LUMP_MODELS] = section(&mut blob, &models_lump);
        blob.extend_from_slice(&le32(0)); // map revision

        // 4 worldspawn walk faces, face i → walk slot i.
        let walk: Vec<WalkFace> = (0..4).map(|_| crate::visual::walk_face_stub(0)).collect();
        let face_to_walk: Vec<u32> = vec![0, 1, 2, 3];

        let plan = build_pvs_plan(&blob, &lumps, &walk, &face_to_walk);
        let pvs = plan.pvs.expect("synthetic VIS present");
        assert!(!pvs.degenerate);
        assert_eq!(pvs.num_clusters, 3);

        // Faces key by CLUSTER (leaf index − 1), not by leaf index.
        assert_eq!(plan.face_leafs[0], vec![0, 2], "face A: leafs 1,3");
        assert_eq!(plan.face_leafs[1], vec![2], "face B: leaf 3 only");
        assert_eq!(plan.face_leafs[2], vec![1], "face C: leaf 2 only");
        assert!(plan.face_leafs[3].is_empty(), "face D: beyond vis range");

        // Cluster rows come from leaf c + 1's visofs: row0 = leaf 1 (RLE
        // decode) = {0, 2}; row1 = leaf 2 = {1}; row2 = leaf 3 = {0,1,2}.
        let bit = |row: &[u64], b: u32| row[(b / 64) as usize] & (1u64 << (b % 64)) != 0;
        let row0 = pvs.mask_for_leaf(0);
        assert!(
            bit(row0, 0) && !bit(row0, 1) && bit(row0, 2),
            "row0 {row0:?}"
        );
        let row1 = pvs.mask_for_leaf(1);
        assert!(
            !bit(row1, 0) && bit(row1, 1) && !bit(row1, 2),
            "row1 {row1:?}"
        );
        let row2 = pvs.mask_for_leaf(2);
        assert!(
            bit(row2, 0) && bit(row2, 1) && bit(row2, 2),
            "row2 {row2:?}"
        );

        // Out-of-range cluster → pin everything (all 3 bits).
        assert_eq!(Pvs::count_set(pvs.mask_for_leaf(3)), 3);
    }

    // --- plan tests on the real map (skipped when absent) ------------------

    #[test]
    fn pvs_plan_deterministic_and_sane() {
        let Some(path) = test_bsp() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        if !path.is_file() {
            eprintln!("skipping: {} absent", path.display());
            return;
        }
        let data = std::fs::read(&path).unwrap();
        let lumps = bsp_header(&data).unwrap();
        let (walk, face_to_walk) = crate::visual::walk_bsp_faces(&data, &lumps).unwrap();
        let t0 = std::time::Instant::now();
        let plan = build_pvs_plan(&data, &lumps, &walk, &face_to_walk);
        println!(
            "pvs precompute: {:.2} ms ({} walk faces)",
            t0.elapsed().as_secs_f64() * 1e3,
            walk.len()
        );
        let pvs = plan.pvs.expect("oldlifehome has VIS");
        assert!(!pvs.degenerate, "oldlifehome VIS is real");
        assert_eq!(pvs.num_clusters, 799, "worldspawn visleafs");
        assert_eq!(pvs.words, Pvs::words_for_bits(pvs.num_clusters));
        // Every model-0 face the marksurfaces reference knows its leafs;
        // worldspawn faces with no leaf are the load's always-face count.
        let grouped = plan
            .face_leafs
            .iter()
            .enumerate()
            .filter(|(fi, leafs)| !leafs.is_empty() && walk[*fi].model == 0)
            .count();
        assert!(grouped > 0, "the marksurfaces cover worldspawn faces");
        // Every leaf row includes its own leaf and fits the width.
        for c in 0..pvs.num_clusters {
            let row = pvs.mask_for_leaf(c);
            assert_eq!(row.len(), pvs.words);
            assert_ne!(row[c as usize / 64] & (1u64 << (c % 64)), 0, "own leaf");
        }
        // Deterministic precompute (bit-exact).
        let data2 = std::fs::read(&path).unwrap();
        let lumps2 = bsp_header(&data2).unwrap();
        let (walk2, f2w2) = crate::visual::walk_bsp_faces(&data2, &lumps2).unwrap();
        let plan2 = build_pvs_plan(&data2, &lumps2, &walk2, &f2w2);
        let pvs2 = plan2.pvs.unwrap();
        assert_eq!(pvs.masks, pvs2.masks);
        assert_eq!(plan.face_leafs, plan2.face_leafs);
        println!(
            "leaf rows: {} clusters x {} words; leafs per face: max {}",
            pvs.num_clusters,
            pvs.words,
            plan.face_leafs.iter().map(|l| l.len()).max().unwrap_or(0)
        );
    }

    #[test]
    fn point_leaf_edges() {
        let Some(path) = test_bsp() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        if !path.is_file() {
            eprintln!("skipping: {} absent", path.display());
            return;
        }
        let data = std::fs::read(&path).unwrap();
        let lumps = bsp_header(&data).unwrap();
        let (walk, face_to_walk) = crate::visual::walk_bsp_faces(&data, &lumps).unwrap();
        let plan = build_pvs_plan(&data, &lumps, &walk, &face_to_walk);
        let pvs = plan.pvs.expect("has VIS");

        // Outside the model-0 bounds the hull-0 tree still resolves — into
        // the void leaf (0) or a boundary leaf, never out of range.
        let outside = pvs.point_leaf([-1_000_000.0, -1_000_000.0, -1_000_000.0]);
        assert!(
            outside == 0 || outside < pvs.num_clusters,
            "outside → {outside}"
        );
        assert!(
            matches!(pvs.mask_for_leaf(outside).len(), n if n == pvs.words),
            "every resolvable leaf has a full-width mask row"
        );
        // Out-of-tree sentinel resolves to the pin-everything row.
        assert_eq!(pvs.mask_for_leaf(LEAF_NOT_IN_TREE).len(), pvs.words);
        assert_eq!(
            Pvs::count_set(pvs.mask_for_leaf(LEAF_NOT_IN_TREE)),
            pvs.num_clusters
        );
        // A sample of interior points must resolve to valid clusters.
        let mut seen = std::collections::HashSet::new();
        for i in 0..200u32 {
            let x = -700.0 + i as f32 * 3.3;
            let y = -600.0 + (i % 37) as f32 * 15.0;
            let z = -150.0 + (i % 11) as f32 * 25.0;
            let leaf = pvs.point_leaf([x, y, z]);
            if leaf < pvs.num_clusters {
                seen.insert(leaf);
                assert_eq!(pvs.mask_for_leaf(leaf).len(), pvs.words);
            } else {
                assert_eq!(leaf, LEAF_NOT_IN_TREE);
            }
        }
        println!("interior sample: {} distinct leafs hit", seen.len());
        assert!(!seen.is_empty(), "some sample points landed in real leafs");
    }
}
