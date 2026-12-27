//! World brush collision from the render BSP tree (what the engine calls
//! hull 0).
//!
//! Decoupled from the running engine: hull 0 is **not** the CLIPNODES lump —
//! GoldSrc builds it from the render BSP nodes ([`crate::records::LUMP_NODES`]),
//! with negative children replaced by the referenced leaf's contents
//! ([`crate::records::LUMP_LEAFS`]). Walking the same tree straight from the
//! file reproduces the engine's hull-0 walk exactly.
//!
//! Algorithm: DFS from the model's `headnode[0]` (model 0, or a brush
//! submodel for the entities' collision); every solid
//! (`CONTENTS_SOLID`) leaf arrival records its path half-spaces — the BSP
//! cell the leaf stands in. Cell vertices come from triple-plane
//! intersections ([`volume_vertices`]); exactly-8-AABB-corner cells become
//! axis boxes, the rest are handed to the physics backend as convex hulls.
//! Cells open toward the void (map-edge brushes; on maps whose compiler
//! merges all solid space into the catch-all void leaf 0 — like oldlifehome —
//! this is *every* solid cell) are closed against the worldspawn AABB padded
//! by [`WORLD_CLAMP_PAD`].

use std::collections::HashMap;
use std::path::Path;

use crate::records::{
    bsp_header, leaf_contents, lump_table, model_headnode, model_maxs, model_mins, node_child,
    node_planenum, plane_dist, plane_normal, Lump, Table, LEAF_SIZE, LUMP_LEAFS, LUMP_MODELS,
    LUMP_NODES, LUMP_PLANES, MODEL_SIZE, NODE_SIZE, PLANE_SIZE,
};

const MAX_DEPTH: i32 = 256;
const INSIDE_EPS: f32 = 0.25;
const VERTEX_MERGE_EPS: f32 = 0.5;
const BOX_CORNER_EPS: f32 = 0.5;
/// Open hulls at map edges are clipped to the model AABB ± this padding.
const WORLD_CLAMP_PAD: f32 = 64.0;
const UNBOUND_PROBE_DIST: f32 = 4096.0;

/// GoldSrc brush contents: solid geometry (walls, floors, void).
const CONTENTS_SOLID: i32 = -2;

/// Half-space: interior region is `normal . x <= dist`.
#[derive(Clone, Copy, Debug)]
struct HalfSpace {
    normal: [f32; 3],
    dist: f32,
}

/// One convex collision volume of the worldspawn hull-0 tree, in world
/// space.
#[derive(Debug, Clone)]
pub enum BrushConvex {
    /// Axis-aligned box (`mins`/`maxs` world corners; half extents > 0 by
    /// construction — degenerate boxes are skipped by the generator).
    AxisBox { mins: [f32; 3], maxs: [f32; 3] },
    /// General convex polyhedron as a model-local vertex cloud (the physics
    /// backend builds the hull, like the old stack's `convex_hull`).
    Hull { vertices: Vec<[f32; 3]> },
}

/// Collision volumes of the worldspawn hull-0 tree, in world space.
pub fn map_brush_convexes(bsp_path: &Path) -> Result<Vec<BrushConvex>, String> {
    let data = std::fs::read(bsp_path).map_err(|e| format!("{}: {e}", bsp_path.display()))?;
    brush_convexes(&data, &bsp_header(&data)?, 0)
}

/// Collision volumes of the map's static geometry grouped per BSP model, in
/// world space: `0` → the worldspawn hull-0 tree, `N > 0` → each solid brush
/// submodel (walls, shelves, doors). Brush entities carry identity transforms
/// — their geometry is compiled in world coordinates — so each entity's
/// `PhysCollider` takes the volumes of its own model. One file read.
pub(crate) fn convexes_by_model(data: &[u8]) -> Result<HashMap<u32, Vec<BrushConvex>>, String> {
    let lumps = bsp_header(data)?;
    let mut models = vec![0];
    models.extend(solid_brush_models(data, &lumps)?);
    log::info!(
        "[gold-bsp] map collision: worldspawn + {} solid brush submodels",
        models.len() - 1
    );
    let mut by_model = HashMap::with_capacity(models.len());
    for index in models {
        match brush_convexes(data, &lumps, index) {
            Ok(volumes) => {
                by_model.insert(index, volumes);
            }
            // The worldspawn tree is the map; a failing submodel is one
            // brush entity without collision.
            Err(e) if index == 0 => return Err(e),
            Err(e) => log::warn!("[gold-bsp] model {index} convexes skipped: {e}"),
        }
    }
    Ok(by_model)
}

/// Brush submodels referenced by entities other than `trigger_*` volumes:
/// triggers are SOLID_TRIGGER gameplay zones, never collision. Sorted, unique.
fn solid_brush_models(data: &[u8], lumps: &[Lump; 15]) -> Result<Vec<u32>, String> {
    let mut models: Vec<u32> = crate::entities::map_entities_from_bytes(data, lumps)?
        .into_iter()
        .filter(|kv| {
            !kv.get("classname")
                .is_some_and(|class| class.to_ascii_lowercase().starts_with("trigger_"))
        })
        .filter_map(|kv| kv.get("model")?.strip_prefix('*')?.parse::<u32>().ok())
        .filter(|index| *index > 0)
        .collect();
    models.sort_unstable();
    models.dedup();
    Ok(models)
}

/// Hull-0 walk of BSP `model_index` (0 = worldspawn, otherwise a brush
/// submodel). Submodels are many and quiet: only the worldspawn reports at
/// info level.
fn brush_convexes(
    data: &[u8],
    lumps: &[Lump; 15],
    model_index: u32,
) -> Result<Vec<BrushConvex>, String> {
    let models = lump_table(data, lumps[LUMP_MODELS], MODEL_SIZE)?;
    let Some(model) = models.get(model_index as usize) else {
        return Err(format!("no BSP model {model_index}"));
    };
    let root = model_headnode(model);
    if root < 0 {
        return Err(format!(
            "model {model_index} has no hull-0 tree (headnode[0] < 0)"
        ));
    }

    let bounds = (
        sub3(model_mins(model), [WORLD_CLAMP_PAD; 3]),
        add3(model_maxs(model), [WORLD_CLAMP_PAD; 3]),
    );

    let nodes = lump_table(data, lumps[LUMP_NODES], NODE_SIZE)?;
    let planes = lump_table(data, lumps[LUMP_PLANES], PLANE_SIZE)?;
    let leafs = lump_table(data, lumps[LUMP_LEAFS], LEAF_SIZE)?;

    let mut volumes = Vec::new();
    let mut max_depth = 0i32;
    let mut bailed = 0u32;
    collect_solid_volumes(
        root,
        &nodes,
        &planes,
        &leafs,
        &mut Vec::new(),
        &mut volumes,
        0,
        &mut max_depth,
        &mut bailed,
    );
    let label = if model_index == 0 {
        "map convexes".to_owned()
    } else {
        format!("model {model_index} convexes")
    };
    // Per-model walk detail is debug; INFO carries only the map total
    // (`convexes_by_model`).
    log::debug!(
        "[gold-bsp] {label}: hull 0 root {root}: {} volumes, max_depth={max_depth}, bailed={bailed}",
        volumes.len()
    );
    if volumes.is_empty() {
        log::debug!("[gold-bsp] {label}: no solid hull-0 volumes");
        return Ok(Vec::new());
    }

    // Each leaf is independent. Both listen-server worlds can be cooking at
    // once, so leave cores for the other world, rendering and asset decode.
    let workers = if volumes.len() < 512 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| (n.get() / 3).clamp(1, 6))
            .min(volumes.len().div_ceil(256))
    };
    let cook = |batch: &[Vec<HalfSpace>]| {
        let mut shapes = Vec::with_capacity(batch.len());
        shapes.extend(
            batch
                .iter()
                .filter_map(|planes| volume_to_convex(bounded_vertices(planes, bounds))),
        );
        shapes
    };
    if workers == 1 {
        return Ok(cook(&volumes));
    }
    // Concatenate in DFS order, not completion order: part indices are stable.
    std::thread::scope(|scope| {
        let mut batches = volumes.chunks(volumes.len().div_ceil(workers));
        let first = batches.next().unwrap();
        let jobs: Vec<_> = batches
            .map(|batch| {
                let job = std::thread::Builder::new()
                    .name("bsp-leaves".into())
                    .spawn_scoped(scope, move || cook(batch));
                (batch, job)
            })
            .collect();
        let mut shapes = Vec::with_capacity(volumes.len());
        shapes.extend(cook(first));
        for (batch, job) in jobs {
            shapes.extend(match job {
                Ok(handle) => handle
                    .join()
                    .map_err(|_| "BSP leaf worker panicked".to_owned())?,
                Err(_) => cook(batch),
            });
        }
        Ok(shapes)
    })
}

/// DFS over the render tree collecting every solid leaf's path half-spaces.
/// Mirrors the engine's hull-0 walk: node children are i16, negative =
/// leaf ref (`-child - 1`), and the engine substitutes the leaf contents for
/// the negative child — so a solid leaf arrival here is exactly a
/// `CONTENTS_SOLID` branch of the engine's hull-0 tree.
fn collect_solid_volumes(
    node: i32,
    nodes: &Table<'_>,
    planes: &Table<'_>,
    leafs: &Table<'_>,
    path: &mut Vec<HalfSpace>,
    out: &mut Vec<Vec<HalfSpace>>,
    depth: i32,
    max_depth: &mut i32,
    bailed: &mut u32,
) {
    if node < 0 {
        let leaf = (-node - 1) as usize;
        if let Some(l) = leafs.get(leaf) {
            if is_solid_contents(leaf_contents(l)) {
                out.push(path.clone());
            }
        }
        return;
    }
    if depth > *max_depth {
        *max_depth = depth;
    }
    if depth >= MAX_DEPTH {
        *bailed += 1;
        return;
    }
    let Some(n) = nodes.get(node as usize) else {
        return;
    };
    let planenum = node_planenum(n);
    if planenum < 0 {
        return;
    }
    let Some(p) = planes.get(planenum as usize) else {
        return;
    };
    let (front, back) = half_spaces(plane_normal(p), plane_dist(p));
    let child0 = node_child(n, 0);
    let child1 = node_child(n, 1);

    path.push(front);
    collect_solid_volumes(
        child0,
        nodes,
        planes,
        leafs,
        path,
        out,
        depth + 1,
        max_depth,
        bailed,
    );
    path.pop();

    path.push(back);
    collect_solid_volumes(
        child1,
        nodes,
        planes,
        leafs,
        path,
        out,
        depth + 1,
        max_depth,
        bailed,
    );
    path.pop();
}

/// Returns (front_halfspace, back_halfspace) for a BSP plane.
/// Front (`children[0]`): `normal . x >= dist` → as <=-halfspace: `(-n, -d)`.
/// Back (`children[1]`): `normal . x <= dist` → `(n, d)`.
fn half_spaces(normal: [f32; 3], dist: f32) -> (HalfSpace, HalfSpace) {
    (
        HalfSpace {
            normal: neg3(normal),
            dist: -dist,
        },
        HalfSpace { normal, dist },
    )
}

/// Closed convex polyhedron vs half-space wedge open toward void (map edge
/// brushes): probe far along each axis from the cell's center — a bounded
/// cell must escape every probe.
fn is_volume_bounded(planes: &[HalfSpace], verts: &[[f32; 3]]) -> bool {
    if verts.len() < 4 {
        return false;
    }
    if !verts.iter().all(|v| v.iter().all(|c| c.is_finite())) {
        return false;
    }
    let (vmin, vmax) = aabb(verts);
    let center = mul3(add3(vmin, vmax), [0.5; 3]);
    let extent = (vmax[0] - vmin[0])
        .max(vmax[1] - vmin[1])
        .max(vmax[2] - vmin[2])
        .max(16.0);
    let far = extent + UNBOUND_PROBE_DIST;

    let probes = [
        add3(center, [far, 0.0, 0.0]),
        sub3(center, [far, 0.0, 0.0]),
        add3(center, [0.0, far, 0.0]),
        sub3(center, [0.0, far, 0.0]),
        add3(center, [0.0, 0.0, far]),
        sub3(center, [0.0, 0.0, far]),
    ];
    !probes.iter().any(|p| inside_all(*p, planes))
}

/// Open leaf hulls (map edges) have no closing planes — clip them to the
/// padded world AABB. Also clamps degenerate cells (no finite vertices).
fn bounded_vertices(planes: &[HalfSpace], bounds: ([f32; 3], [f32; 3])) -> Vec<[f32; 3]> {
    // Triple-plane intersections dominate hull extraction. Reuse the same
    // vertices for the probes, size test and output unless we actually clip.
    let verts = volume_vertices(planes);
    if is_volume_bounded(planes, &verts) {
        let (vmin, vmax) = aabb(&verts);
        let world_size = sub3(bounds.1, bounds.0);
        let vol_size = sub3(vmax, vmin);
        if !(0..3).any(|i| vol_size[i] > world_size[i] * 1.25) {
            return verts;
        }
    }
    let mut clipped = Vec::with_capacity(planes.len() + 6);
    clipped.extend_from_slice(planes);
    clipped.extend_from_slice(&bounds_half_spaces(bounds));
    volume_vertices(&clipped)
}

fn bounds_half_spaces(bounds: ([f32; 3], [f32; 3])) -> [HalfSpace; 6] {
    let (mins, maxs) = bounds;
    [
        HalfSpace {
            normal: [1.0, 0.0, 0.0],
            dist: maxs[0],
        },
        HalfSpace {
            normal: [-1.0, 0.0, 0.0],
            dist: -mins[0],
        },
        HalfSpace {
            normal: [0.0, 1.0, 0.0],
            dist: maxs[1],
        },
        HalfSpace {
            normal: [0.0, -1.0, 0.0],
            dist: -mins[1],
        },
        HalfSpace {
            normal: [0.0, 0.0, 1.0],
            dist: maxs[2],
        },
        HalfSpace {
            normal: [0.0, 0.0, -1.0],
            dist: -mins[2],
        },
    ]
}

/// Solid brush fragments from hull 0 (`CONTENTS_SOLID` only).
fn is_solid_contents(contents: i32) -> bool {
    contents == CONTENTS_SOLID
}

fn volume_to_convex(verts: Vec<[f32; 3]>) -> Option<BrushConvex> {
    if verts.len() < 4 {
        return None;
    }

    if let Some((mins, maxs)) = axis_box_from_verts(&verts) {
        let half = mul3(sub3(maxs, mins), [0.5; 3]);
        if half[0] > 0.0 && half[1] > 0.0 && half[2] > 0.0 {
            return Some(BrushConvex::AxisBox { mins, maxs });
        }
        // Degenerate "box" (a slab collapsed by the merge epsilon): the old
        // stack fell through to `convex_hull`, which rejects degenerate point
        // sets — same net effect here: skip.
        return None;
    }

    Some(BrushConvex::Hull { vertices: verts })
}

/// If the vertices are the 8 corners of an AABB (within tolerance), return
/// its bounds. Redundant cutting planes from the render-BSP do not affect
/// this: the vertices of a box-shaped cell still land on the 8 corners
/// regardless of extra path planes.
fn axis_box_from_verts(verts: &[[f32; 3]]) -> Option<([f32; 3], [f32; 3])> {
    let (mins, maxs) = aabb(verts);
    for sx in [0u8, 1] {
        for sy in [0u8, 1] {
            for sz in [0u8, 1] {
                let corner = [
                    if sx == 0 { mins[0] } else { maxs[0] },
                    if sy == 0 { mins[1] } else { maxs[1] },
                    if sz == 0 { mins[2] } else { maxs[2] },
                ];
                let found = verts
                    .iter()
                    .any(|v| dist_sq3(*v, corner) < BOX_CORNER_EPS * BOX_CORNER_EPS);
                if !found {
                    return None;
                }
            }
        }
    }
    Some((mins, maxs))
}

/// Vertices of the convex cell bounded by `planes`: every triple-plane
/// intersection that satisfies all half-spaces (merge epsilon
/// [`VERTEX_MERGE_EPS`]).
fn volume_vertices(planes: &[HalfSpace]) -> Vec<[f32; 3]> {
    let mut verts = Vec::new();
    let n = planes.len();
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                let Some(v) = intersect_three(&planes[i], &planes[j], &planes[k]) else {
                    continue;
                };
                if inside_all(v, planes) {
                    push_vertex(&mut verts, v);
                }
            }
        }
    }
    verts
}

fn intersect_three(a: &HalfSpace, b: &HalfSpace, c: &HalfSpace) -> Option<[f32; 3]> {
    let denom = dot3(a.normal, cross3(b.normal, c.normal));
    if denom.abs() < 1e-5 {
        return None;
    }
    Some(div3(
        add3(
            add3(
                scale3(cross3(b.normal, c.normal), a.dist),
                scale3(cross3(c.normal, a.normal), b.dist),
            ),
            scale3(cross3(a.normal, b.normal), c.dist),
        ),
        denom,
    ))
}

fn inside_all(v: [f32; 3], planes: &[HalfSpace]) -> bool {
    planes
        .iter()
        .all(|p| dot3(p.normal, v) <= p.dist + INSIDE_EPS)
}

fn push_vertex(verts: &mut Vec<[f32; 3]>, v: [f32; 3]) {
    if verts
        .iter()
        .any(|p| dist_sq3(*p, v) < VERTEX_MERGE_EPS * VERTEX_MERGE_EPS)
    {
        return;
    }
    verts.push(v);
}

fn aabb(verts: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut mins = [f32::INFINITY; 3];
    let mut maxs = [f32::NEG_INFINITY; 3];
    for v in verts {
        mins = min3(mins, *v);
        maxs = max3(maxs, *v);
    }
    (mins, maxs)
}

// --- plain-f32 vec3 helpers (the crate carries no glam dependency) ---

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn mul3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn div3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] / s, a[1] / s, a[2] / s]
}

fn neg3(a: [f32; 3]) -> [f32; 3] {
    [-a[0], -a[1], -a[2]]
}

fn min3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}

fn max3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

fn dist_sq3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(nx: f32, ny: f32, nz: f32, dist: f32) -> HalfSpace {
        HalfSpace {
            normal: [nx, ny, nz],
            dist,
        }
    }

    #[test]
    fn box_with_redundant_planes_is_cuboid() {
        // 6 box planes + 2 redundant diagonal cutting planes from render-BSP
        let planes = vec![
            plane(1.0, 0.0, 0.0, 16.0),
            plane(-1.0, 0.0, 0.0, 0.0),
            plane(0.0, 1.0, 0.0, 32.0),
            plane(0.0, -1.0, 0.0, -8.0),
            plane(0.0, 0.0, 1.0, 4.0),
            plane(0.0, 0.0, -1.0, -1.0),
            plane(0.5_f32.sqrt(), 0.5_f32.sqrt(), 0.0, 100.0), // redundant, box is inside
            plane(-0.5_f32.sqrt(), -0.5_f32.sqrt(), 0.0, 100.0),
        ];
        let Some(BrushConvex::AxisBox { mins, maxs }) = volume_to_convex(volume_vertices(&planes))
        else {
            panic!("expected a cuboid");
        };
        assert_eq!(mins, [0.0, 8.0, 1.0]);
        assert_eq!(maxs, [16.0, 32.0, 4.0]);
    }

    #[test]
    fn slab_is_convex() {
        let s = 0.5_f32.sqrt();
        let planes = vec![
            plane(1.0, 0.0, 0.0, 16.0),
            plane(-1.0, 0.0, 0.0, 0.0),
            plane(0.0, 1.0, 0.0, 32.0),
            plane(0.0, -1.0, 0.0, -8.0),
            plane(0.0, 0.0, 1.0, 4.0),
            plane(s, 0.0, s, 10.0), // real diagonal face, not redundant
        ];
        assert!(matches!(
            volume_to_convex(volume_vertices(&planes)),
            Some(BrushConvex::Hull { .. })
        ));
    }

    #[test]
    fn axis_box_from_verts_detects_box() {
        let verts: Vec<[f32; 3]> = (0..8)
            .map(|i| {
                [
                    if i & 1 != 0 { 16.0 } else { 0.0 },
                    if i & 2 != 0 { 32.0 } else { 8.0 },
                    if i & 4 != 0 { 4.0 } else { 1.0 },
                ]
            })
            .collect();
        let (mins, maxs) = axis_box_from_verts(&verts).unwrap();
        assert_eq!(mins, [0.0, 8.0, 1.0]);
        assert_eq!(maxs, [16.0, 32.0, 4.0]);
    }

    #[test]
    fn axis_box_from_verts_rejects_non_box() {
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        assert!(axis_box_from_verts(&verts).is_none());
    }

    #[test]
    fn open_volume_clamps_to_world_bounds() {
        let planes = vec![plane(1.0, 0.0, 0.0, 0.0)];
        assert!(volume_vertices(&planes).is_empty());
        let bounds = ([-64.0, -64.0, -64.0], [128.0, 128.0, 128.0]);
        let verts = bounded_vertices(&planes, bounds);
        assert!(verts.len() >= 4);
        let (mins, maxs) = aabb(&verts);
        assert!(mins[0] >= bounds.0[0] - INSIDE_EPS);
        assert!(maxs[0] <= bounds.1[0] + INSIDE_EPS);
    }

    #[test]
    fn edge_brush_slab_is_unbounded_without_world_clamp() {
        // Brush 9-like slab: closed on 5 sides, open toward +X (void / map edge).
        let planes = vec![
            plane(-1.0, 0.0, 0.0, 355.0),
            plane(0.0, 1.0, 0.0, -384.0),
            plane(0.0, -1.0, 0.0, 628.0),
            plane(0.0, 0.0, 1.0, 0.0),
            plane(0.0, 0.0, -1.0, 16.0),
        ];
        assert!(!is_volume_bounded(&planes, &volume_vertices(&planes)));
        let bounds = ([-419.0, -448.0, -64.0], [80.0, 692.0, 64.0]);
        let verts = bounded_vertices(&planes, bounds);
        let mut clipped = planes;
        clipped.extend_from_slice(&bounds_half_spaces(bounds));
        assert!(is_volume_bounded(&clipped, &verts));
        assert!(verts.len() >= 4);
        let (mins, maxs) = aabb(&verts);
        assert!(maxs[0] <= bounds.1[0] + INSIDE_EPS);
    }
}

#[cfg(test)]
mod probe {
    use super::*;

    #[test]
    fn volumes_containing_spawn() {
        let Some(gamedir) = std::env::var("GOLD_GAMEDIR").ok() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        let path = std::path::Path::new(&gamedir).join("maps/oldlifehome.bsp");
        let Ok(vols) = map_brush_convexes(&path) else {
            eprintln!("skipping: {} absent", path.display());
            return;
        };
        for (i, c) in vols.iter().enumerate() {
            let (mins, maxs) = match c {
                BrushConvex::AxisBox { mins, maxs } => (*mins, *maxs),
                BrushConvex::Hull { vertices } => {
                    let mut mn = *vertices.iter().next().unwrap();
                    let mut mx = mn;
                    for v in vertices {
                        for a in 0..3 {
                            mn[a] = mn[a].min(v[a]);
                            mx[a] = mx[a].max(v[a]);
                        }
                    }
                    (mn, mx)
                }
            };
            // Probe points: pawn spawn area (feet -132) + mid-room.
            let pts: [([f32; 3], &str); 2] = [
                ([-288.0, -212.0, -120.0], "pawn spawn"),
                ([-280.0, -220.0, -110.0], "cup drop"),
            ];
            for (p, tag) in pts {
                let inside = (0..3).all(|a| p[a] >= mins[a] - 0.5 && p[a] <= maxs[a] + 0.5);
                if inside {
                    println!("PROBE {tag}: volume {i} covers {p:?} mins={mins:?} maxs={maxs:?}");
                }
            }
        }
    }
}
