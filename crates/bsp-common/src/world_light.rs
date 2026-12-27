//! Client-side world-light sampler — GoldSrc `R_LightPoint` parity (FWGS
//! `ref/common/ref_light.c`): a model-0 node trace straight down
//! (`origin + 8 z` → `origin − 2048 z`), near-to-far, sampling the per-face
//! lightstyle blocks the lightmap atlas was packed from. The client
//! resolves a [`LightProbe`] against the current style values and packs
//! the linear RGB into `mesh_uniform_slots[draw_slot].material_data.y`.
//!
//! Semantics locked to the FWGS reference:
//! - map without a lighting lump → [`LightProbe::FULLBRIGHT`] (Xash returns
//!   white when `world->lightdata` is absent);
//! - lit-map miss (the ray reaches a leaf / the tree is unusable) →
//!   [`LightProbe::BLACK`], never fullbright;
//! - a face WITH a lightmap block terminates the trace even when all its
//!   texels are black — black is a valid sample, never a miss;
//! - faces WITHOUT a block (lightofs < 0, or ZHLT styleless `lightofs ≥ 0`
//!   faces that own no data) are skipped and the search continues to the
//!   next face / down the far child — a deliberate deviation from FWGS,
//!   which stops on the first in-extents face regardless (requested: keep
//!   tracing to the sampled surface);
//! - the first sampled face whose (reconciled, atlas-matching) lightmap
//!   rectangle contains the ray/plane crossing point wins, Xash face order.

use crate::lightmap::{Lighting, STYLE_COUNT, STYLE_SLOTS, UNUSED_STYLE_ROW};
use crate::records::{
    bsp_header, lump_table, model_headnode, node_child, node_firstface, node_numfaces,
    node_planenum, plane_dist, plane_normal, tex_lump_bytes, LUMP_LIGHTING, LUMP_MODELS,
    LUMP_NODES, LUMP_PLANES, MODEL_SIZE, NODE_SIZE, PLANE_SIZE,
};
use crate::visual::{measure_lightmaps, walk_bsp_faces};

/// Probe of one world point: up to four linear-RGB samples, one per
/// lightstyle slot, with the atlas style row per slot.
///
/// [`resolve`](Self::resolve) mirrors the brush shader: the atlas band of
/// slot `k` (a linear texel, 0..1) times the slot's style value (byte/255)
/// summed over the slots. Unused slots carry the sentinel row
/// ([`UNUSED_STYLE_ROW`]) AND a black sample, so they contribute nothing
/// however the style rows animate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightProbe {
    /// Style row per slot (`[`UNUSED_STYLE_ROW`]` = unused sentinel).
    pub styles: [u8; STYLE_SLOTS],
    /// Linear RGB (lightmap texel byte/255) per slot; black when unused.
    pub samples: [[f32; 3]; STYLE_SLOTS],
}

impl LightProbe {
    /// Fullbright: one white sample on the reserved constant-fullbright row
    /// 63 (unused slots stay black). For maps without a lighting lump and
    /// for a client without a loaded sampler. Resolves to `[1, 1, 1]` as
    /// long as row 63 keeps its curve (`default_style_curves` pins it to
    /// constant `z`; the same guarantee the atlas fullbright path relies on).
    pub const FULLBRIGHT: Self = Self {
        styles: [UNUSED_STYLE_ROW; STYLE_SLOTS],
        samples: {
            let mut s = [[0.0f32; 3]; STYLE_SLOTS];
            s[0] = [1.0; 3];
            s
        },
    };

    /// Black: every slot black. A lit-map miss, or a hit on a fully
    /// shadowed texel row — packed RGB 0 is simply black, no sentinel.
    pub const BLACK: Self = Self {
        styles: [UNUSED_STYLE_ROW; STYLE_SLOTS],
        samples: [[0.0; 3]; STYLE_SLOTS],
    };

    /// Sum of per-slot contributions against the current style values:
    /// `Σ samples[k] · values[styles[k]] / 255`. Peaks at 4.0 — the max
    /// additive contribution of four unit style layers.
    pub fn resolve(&self, values: &[u8; STYLE_COUNT]) -> [f32; 3] {
        let mut out = [0.0f32; 3];
        for (slot, &row) in self.styles.iter().enumerate() {
            let row = row.min((STYLE_COUNT - 1) as u8) as usize;
            let scale = values[row] as f32 / 255.0;
            for c in 0..3 {
                out[c] += self.samples[slot][c] * scale;
            }
        }
        out
    }
}

/// One traceable worldspawn face: texture-space projection vectors, the
/// (reconciled — exactly what the atlas packed) lightmap rectangle, and the
/// lighting-block offset. Faces without a block never enter the table.
struct TraceFace {
    /// Texture-space projection (texel units per world unit) + offset.
    vs: [f32; 4],
    vt: [f32; 4],
    /// Luxel-grid origin in world texel units (reconciled, as the atlas).
    mins: [i32; 2],
    /// Hit-test bounds in world texel units: `(width-1, height-1) · 16`.
    exts: [i32; 2],
    width: u32,
    height: u32,
    /// Byte offset of the style-0 block in the lighting lump.
    block_ofs: u32,
    nstyles: u8,
    /// Style row per slot ([`UNUSED_STYLE_ROW`] = unused), as the atlas.
    styles: [u8; STYLE_SLOTS],
}

struct TraceNode {
    plane: u32,
    children: [i32; 2],
    firstface: u32,
    numfaces: u32,
}

/// Node-visit budget per sample: bounds malformed or cyclic node graphs.
const TRACE_VISITS: u32 = 4096;
/// Recursion depth cap for the near-side descent (valid BSP trees stay
/// well under 64 nodes deep).
const TRACE_DEPTH: u32 = 128;

/// Per-map world-light sampler: model-0 BSP node tree + the per-face
/// lightmap blocks (the same measured/reconciled geometry the atlas was
/// packed from) + the raw lighting lump. Load once per map
/// ([`WorldLight::load`]), [`sample`](Self::sample) per entity per frame —
/// no allocation on the sample path.
pub struct WorldLight {
    nodes: Vec<TraceNode>,
    planes: Vec<([f32; 3], f32)>,
    /// Sampled model-0 faces, dense.
    faces: Vec<TraceFace>,
    /// Face index → `faces` slot (`u32::MAX` = not traceable).
    face_to_trace: Vec<u32>,
    /// Model-0 headnode, validated against `nodes`.
    root: Option<usize>,
    /// `(rgb = 3 bytes/texel flag, lighting lump bytes)`.
    lighting: Option<(bool, Vec<u8>)>,
}

impl WorldLight {
    /// Parse the BSP once per map. A map without a lighting lump loads
    /// fine (samples are [`LightProbe::FULLBRIGHT`]); only a structurally
    /// broken file errors.
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&data)
    }

    fn unlit() -> Self {
        Self {
            nodes: Vec::new(),
            planes: Vec::new(),
            faces: Vec::new(),
            face_to_trace: Vec::new(),
            root: None,
            lighting: None,
        }
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let lumps = bsp_header(data)?;
        let lighting_bytes = tex_lump_bytes(data, lumps[LUMP_LIGHTING]);
        if lighting_bytes.is_empty() {
            return Ok(Self::unlit());
        }

        // Face walk over ALL models (the lightofs delta chain spans the
        // whole map in face order); only worldspawn faces become trace
        // targets.
        let (walk, mut face_to_trace) = walk_bsp_faces(data, &lumps)?;
        let (lm_slots, lighting) = measure_lightmaps(&walk, lighting_bytes);
        // Unreachable: `lighting_bytes` is non-empty, so measure decoded it.
        let lighting = lighting.expect("lighting lump is non-empty");

        let nodes_l = lump_table(data, lumps[LUMP_NODES], NODE_SIZE)?;
        let planes_l = lump_table(data, lumps[LUMP_PLANES], PLANE_SIZE)?;
        let models = lump_table(data, lumps[LUMP_MODELS], MODEL_SIZE)?;

        let nodes: Vec<TraceNode> = (0..nodes_l.len())
            .map(|i| {
                let e = nodes_l.get(i).expect("in-range node");
                TraceNode {
                    plane: node_planenum(e).max(0) as u32,
                    children: [node_child(e, 0), node_child(e, 1)],
                    firstface: node_firstface(e) as u32,
                    numfaces: node_numfaces(e) as u32,
                }
            })
            .collect();
        let planes: Vec<([f32; 3], f32)> = (0..planes_l.len())
            .map(|i| {
                let e = planes_l.get(i).expect("in-range plane");
                (plane_normal(e), plane_dist(e))
            })
            .collect();

        let headnode = models.get(0).map(model_headnode).unwrap_or(-1);
        let root = (headnode >= 0)
            .then_some(headnode as usize)
            .filter(|&n| n < nodes.len());

        // Sampled worldspawn faces → the dense trace table; the face map
        // doubles as the per-face trace index (`u32::MAX` = skip).
        let mut faces: Vec<TraceFace> = Vec::new();
        for slot in face_to_trace.iter_mut() {
            if *slot == u32::MAX {
                continue;
            }
            let ws = *slot as usize;
            let wf = &walk[ws];
            let lm = lm_slots[ws].as_ref();
            let texels = lm.map_or(0, |l| l.width as u64 * l.height as u64);
            // A trace target must own a lighting block: ZHLT styleless
            // faces (no style slots, lightofs ≥ 0 without a block) are not
            // traceable — the search continues past them at sample time.
            let traceable = wf.model == 0
                && wf.lightofs >= 0
                && lm.is_some()
                && lighting
                    .slot_block(wf.lightofs as usize, 0, texels)
                    .is_some();
            if !traceable {
                *slot = u32::MAX;
                continue;
            }
            let lm = lm.expect("checked above");
            faces.push(TraceFace {
                vs: wf.vs,
                vt: wf.vt,
                mins: lm.texturemins,
                exts: [
                    (lm.width.max(1) - 1) as i32 * 16,
                    (lm.height.max(1) - 1) as i32 * 16,
                ],
                width: lm.width,
                height: lm.height,
                block_ofs: wf.lightofs as u32,
                nstyles: lm.nstyles as u8,
                styles: lm.styles,
            });
            *slot = (faces.len() - 1) as u32;
        }

        Ok(Self {
            nodes,
            planes,
            faces,
            face_to_trace,
            root,
            lighting: Some((lighting.rgb, lighting.data.to_vec())),
        })
    }

    /// Sample the world light at `origin` with the classic floor trace:
    /// from `origin + 8 z` straight down 2048 units (Xash `R_LightPoint`).
    /// Fullbright for maps without a lighting lump; black for a lit-map
    /// miss.
    pub fn sample(&self, origin: [f32; 3]) -> LightProbe {
        if !self.has_lighting() {
            return LightProbe::FULLBRIGHT;
        }
        let start = [origin[0], origin[1], origin[2] + 8.0];
        // A lit map with an unusable node tree has no hit: the `trace` miss
        // is the same `LightProbe::BLACK` the old inline path returned.
        // `2056 = 8 + 2048` reproduces the classic `origin+8 → origin-2048`
        // span exactly (`start + dir·max_dist == origin - 2048`). Nearest
        // luxel keeps the FWGS-parity studio samples bit-identical.
        self.trace_impl(start, [0.0, 0.0, -1.0], 2056.0, false)
            .unwrap_or(LightProbe::BLACK)
    }

    /// Whether the map carries a lighting lump. An unlit map samples
    /// fullbright ([`LightProbe::FULLBRIGHT`]); a lit map never does.
    pub fn has_lighting(&self) -> bool {
        self.lighting.is_some()
    }

    /// The distinct light style rows owned by the map's traceable faces, in
    /// ascending order. A light grid builds one slot per entry.
    pub fn used_styles(&self) -> Vec<u8> {
        let mut seen = [false; STYLE_COUNT];
        for f in &self.faces {
            for &s in f.styles.iter().take(f.nstyles as usize) {
                if (s as usize) < STYLE_COUNT {
                    seen[s as usize] = true;
                }
            }
        }
        (0..STYLE_COUNT)
            .filter(|&s| seen[s])
            .map(|s| s as u8)
            .collect()
    }

    /// First traceable face along `origin → origin + dir·max_dist`, sampled
    /// per style slot — the fixed ±axis gather a light grid bakes from. The
    /// hit luxel is **bilinearly** blended across the face's lightmap
    /// rectangle. `None` on a miss: no traceable face (including every ray
    /// of an unlit map). Faces without a lightmap block are skipped exactly
    /// as in [`sample`](Self::sample), so the trace continues past solid /
    /// tool faces to the first lit surface.
    pub fn trace(&self, origin: [f32; 3], dir: [f32; 3], max_dist: f32) -> Option<LightProbe> {
        self.trace_impl(origin, dir, max_dist, true)
    }

    /// Shared descent for [`sample`](Self::sample) (nearest luxel) and
    /// [`trace`](Self::trace) (bilinear).
    fn trace_impl(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        bilinear: bool,
    ) -> Option<LightProbe> {
        let (rgb, light) = self.lighting.as_ref()?;
        let root = self.root?;
        let end = [
            origin[0] + dir[0] * max_dist,
            origin[1] + dir[1] * max_dist,
            origin[2] + dir[2] * max_dist,
        ];
        let mut visits = TRACE_VISITS;
        self.descend(root, origin, end, 0, &mut visits, *rgb, light, bilinear)
    }

    /// Near-to-far node descent (FWGS `R_RecursiveLightPoint`): same-side
    /// halves skip the node entirely; at a plane crossing the near child
    /// is searched first, then this node's faces at the crossing point,
    /// then the descent continues down the far child.
    #[allow(clippy::too_many_arguments)]
    fn descend(
        &self,
        node_i: usize,
        start: [f32; 3],
        end: [f32; 3],
        depth: u32,
        visits: &mut u32,
        rgb: bool,
        light: &[u8],
        bilinear: bool,
    ) -> Option<LightProbe> {
        if depth > TRACE_DEPTH {
            return None;
        }
        let mut node_i = node_i;
        let mut start = start;
        loop {
            if *visits == 0 {
                return None;
            }
            *visits -= 1;
            let node = self.nodes.get(node_i)?;
            let &(normal, dist) = self.planes.get(node.plane as usize)?;
            let front = dot3(start, &normal) - dist;
            let back = dot3(end, &normal) - dist;
            let side = front < 0.0;
            if (back < 0.0) == side {
                // Both endpoints on the same side: only that half matters.
                match Self::child_node(node.children[side as usize], &self.nodes) {
                    Some(c) => {
                        node_i = c;
                        continue;
                    }
                    None => return None, // leaf: nothing in this half-space
                }
            }
            let frac = front / (front - back);
            let mid = [
                start[0] + (end[0] - start[0]) * frac,
                start[1] + (end[1] - start[1]) * frac,
                start[2] + (end[2] - start[2]) * frac,
            ];
            // Near side first.
            if let Some(c) = Self::child_node(node.children[side as usize], &self.nodes) {
                if let Some(p) =
                    self.descend(c, start, mid, depth + 1, visits, rgb, light, bilinear)
                {
                    return Some(p);
                }
            }
            // This node's faces at the crossing point.
            if let Some(p) = self.faces_at(node, mid, rgb, light, bilinear) {
                return Some(p);
            }
            // Far side (tail call).
            match Self::child_node(node.children[1 - side as usize], &self.nodes) {
                Some(c) => {
                    node_i = c;
                    start = mid;
                }
                None => return None,
            }
        }
    }

    /// Child index → node index; negative = leaf (the branch misses).
    fn child_node(child: i32, nodes: &[TraceNode]) -> Option<usize> {
        (child >= 0)
            .then_some(child as usize)
            .filter(|&n| n < nodes.len())
    }

    /// Faces of one node at the ray/plane crossing point. Tool-texture and
    /// block-less faces are absent from the table (skipped); the first
    /// sampled face whose lightmap rectangle contains the point decides.
    fn faces_at(
        &self,
        node: &TraceNode,
        mid: [f32; 3],
        rgb: bool,
        light: &[u8],
        bilinear: bool,
    ) -> Option<LightProbe> {
        let lighting = Lighting { data: light, rgb };
        let start = node.firstface as usize;
        let end = start
            .saturating_add(node.numfaces as usize)
            .min(self.face_to_trace.len());
        for fi in start..end {
            let ti = self.face_to_trace[fi];
            if ti == u32::MAX {
                continue;
            }
            let f = &self.faces[ti as usize];
            let s = dot3(mid, &f.vs[..3]) + f.vs[3];
            let t = dot3(mid, &f.vt[..3]) + f.vt[3];
            if s < f.mins[0] as f32 || t < f.mins[1] as f32 {
                continue;
            }
            let ds = s - f.mins[0] as f32;
            let dt = t - f.mins[1] as f32;
            if ds > f.exts[0] as f32 || dt > f.exts[1] as f32 {
                continue;
            }
            let w = f.width as usize;
            let h = f.height as usize;
            let bpt = lighting.bytes_per_texel();
            // Luxel coordinate: the projected point lands in `[0, w-1] ×
            // [0, h-1]` (the extents are exactly `(w-1)·16`). The studio
            // path samples the nearest luxel (FWGS parity); the light grid
            // blends the four surrounding luxels.
            let fxl = (ds / 16.0).clamp(0.0, (w - 1) as f32);
            let fyl = (dt / 16.0).clamp(0.0, (h - 1) as f32);
            let (x0, x1, tx) = if bilinear {
                let x0 = fxl.floor() as usize;
                (x0, (x0 + 1).min(w - 1), fxl - x0 as f32)
            } else {
                let x = fxl.round() as usize;
                (x, x, 0.0)
            };
            let (y0, y1, ty) = if bilinear {
                let y0 = fyl.floor() as usize;
                (y0, (y0 + 1).min(h - 1), fyl - y0 as f32)
            } else {
                let y = fyl.round() as usize;
                (y, y, 0.0)
            };
            let mut probe = LightProbe {
                styles: f.styles,
                samples: [[0.0; 3]; STYLE_SLOTS],
            };
            let texels = w as u64 * h as u64;
            for band in 0..f.nstyles as usize {
                // Truncated lump: remaining slots stay black, like the
                // atlas bands.
                let Some(block) = lighting.slot_block(f.block_ofs as usize, band, texels) else {
                    break;
                };
                let c00 = texel(block, w, x0, y0, bpt, rgb);
                let c10 = texel(block, w, x1, y0, bpt, rgb);
                let c01 = texel(block, w, x0, y1, bpt, rgb);
                let c11 = texel(block, w, x1, y1, bpt, rgb);
                probe.samples[band] = [0usize, 1, 2].map(|c| {
                    let top = c00[c] + (c10[c] - c00[c]) * tx;
                    let bot = c01[c] + (c11[c] - c01[c]) * tx;
                    top + (bot - top) * ty
                });
            }
            return Some(probe);
        }
        None
    }
}

/// One lightmap texel as linear RGB (`bpt` bytes per texel; a mono texel
/// replicates its single channel).
fn texel(block: &[u8], w: usize, x: usize, y: usize, bpt: usize, rgb: bool) -> [f32; 3] {
    let base = (y * w + x) * bpt;
    if rgb {
        [
            block[base] as f32 / 255.0,
            block[base + 1] as f32 / 255.0,
            block[base + 2] as f32 / 255.0,
        ]
    } else {
        let v = block[base] as f32 / 255.0;
        [v; 3]
    }
}

fn dot3(a: [f32; 3], b: &[f32]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    // Minimal BSP30 fixture: a vertical chain of z-normal planes, one
    // 32×32 face per level around the origin (shared texinfo s = x + 16,
    // t = y + 16 → a 3×3 luxel tile per face), each face on its own node,
    // far children chaining downward. A level is (z, styles, light block
    // or None); no lit levels → no lighting lump.

    fn chain_bsp(levels: &[(f32, [u8; 4], Option<&[u8]>)]) -> Vec<u8> {
        let le4 = |v: i32, out: &mut Vec<u8>| out.extend_from_slice(&v.to_le_bytes());
        let mut lighting = Vec::new();
        let mut lightofs = vec![-1i32; levels.len()];
        for (i, (_, styles, block)) in levels.iter().enumerate() {
            if let Some(b) = *block {
                lightofs[i] = lighting.len() as i32;
                for _ in 0..styles.iter().take_while(|&&s| s != 255).count() {
                    lighting.extend_from_slice(b); // one block per style slot
                }
            }
        }
        let (mut planes, mut verts, mut edges) = (Vec::new(), Vec::new(), Vec::new());
        let (mut surf, mut faces, mut nodes) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &(z, styles, _)) in levels.iter().enumerate() {
            planes.extend([0.0f32, 0.0, 1.0, z].iter().flat_map(|f| f.to_le_bytes()));
            le4(0, &mut planes); // plane type: axial
            let vb = (verts.len() / 12) as u16;
            for (x, y) in [
                (-16.0f32, -16.0),
                (16.0, -16.0),
                (16.0, 16.0),
                (-16.0, 16.0),
            ] {
                verts.extend([x, y, z].iter().flat_map(|f| f.to_le_bytes()));
            }
            for k in 0..4u16 {
                edges.extend((vb + k).to_le_bytes());
                edges.extend((vb + (k + 1) % 4).to_le_bytes());
                le4(vb as i32 + k as i32, &mut surf);
            }
            faces.extend((i as i16).to_le_bytes()); // planenum
            faces.extend(0i16.to_le_bytes()); // side
            faces.extend((i as i32 * 4).to_le_bytes()); // firstedge (surfedges)
            faces.extend(4i16.to_le_bytes()); // numedges
            faces.extend(0i16.to_le_bytes()); // texinfo 0
            faces.extend(styles);
            faces.extend(lightofs[i].to_le_bytes());
            let far: i32 = if i + 1 < levels.len() {
                i as i32 + 1
            } else {
                -1
            };
            nodes.extend((i as i32).to_le_bytes()); // planenum
            nodes.extend((-1i16).to_le_bytes()); // near child: leaf
            nodes.extend((far as i16).to_le_bytes());
            for _ in 0..6 {
                nodes.extend(0i16.to_le_bytes()); // node bounds (unused)
            }
            nodes.extend((i as u16).to_le_bytes()); // firstface
            nodes.extend(1u16.to_le_bytes()); // numfaces
        }
        let mut texinfo = Vec::new();
        for v in [[1.0f32, 0.0, 0.0, 16.0], [0.0, 1.0, 0.0, 16.0]] {
            texinfo.extend(v.iter().flat_map(|f| f.to_le_bytes()));
        }
        le4(0, &mut texinfo); // miptex
        le4(0, &mut texinfo); // flags
        let mut tex = 1i32.to_le_bytes().to_vec(); // miptex count
        tex.extend(8i32.to_le_bytes()); // entry at 8
        let mut name = vec![0u8; 16];
        name[..5].copy_from_slice(b"floor");
        tex.extend(name);
        tex.extend(16u32.to_le_bytes()); // width
        tex.extend(16u32.to_le_bytes()); // height
        for _ in 0..4 {
            tex.extend(0u32.to_le_bytes()); // wad-hosted, no embedded data
        }
        let mut models = Vec::new(); // model 0: headnode 0, all faces
        for _ in 0..9 {
            models.extend(0f32.to_le_bytes()); // mins/maxs/origin
        }
        for _ in 0..4 {
            le4(0, &mut models); // headnode[4]
        }
        le4(0, &mut models); // visleafs
        le4(0, &mut models); // firstface
        le4(levels.len() as i32, &mut models);

        let lumps: [Vec<u8>; 15] = [
            Vec::new(),
            planes,
            tex,
            verts,
            Vec::new(),
            nodes,
            texinfo,
            faces,
            lighting,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            edges,
            surf,
            models,
        ];
        let mut out = Vec::new();
        out.extend(30u32.to_le_bytes());
        let mut ofs = (4 + 15 * 8) as u32;
        for l in &lumps {
            out.extend(ofs.to_le_bytes());
            out.extend((l.len() as u32).to_le_bytes());
            ofs += l.len() as u32;
        }
        out.extend(lumps.iter().flatten().copied());
        out
    }

    /// 3×3 texels: texel (x, y) = (10x+1, 10y+2, x+y); mono → 10x + y.
    fn gradient(bpt: usize) -> Vec<u8> {
        let mut b = Vec::new();
        for y in 0..3u8 {
            for x in 0..3u8 {
                match bpt {
                    3 => b.extend_from_slice(&[x * 10 + 1, y * 10 + 2, x + y]),
                    _ => b.push(x * 10 + y),
                }
            }
        }
        b
    }

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn probe_style_semantics() {
        // Sentinel slots carry the sentinel row AND a black sample: they
        // add nothing even though that row is constant fullbright.
        let p = LightProbe {
            styles: [0, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW],
            samples: [[1.0, 0.0, 0.5], [0.0; 3], [0.0; 3], [0.0; 3]],
        };
        let mut values = [0u8; STYLE_COUNT];
        values[0] = 255;
        values[UNUSED_STYLE_ROW as usize] = 255;
        assert_eq!(p.resolve(&values), [1.0, 0.0, 0.5]);

        // Used slots sum, scaled by values[row]/255; the sampler always
        // pairs a sentinel row with a black sample, so the fullbright
        // sentinel row cannot leak light in through unused slots.
        let p = LightProbe {
            styles: [0, 7, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW],
            samples: [[1.0, 0.0, 0.5], [0.0, 2.0, 0.0], [0.0; 3], [0.0; 3]],
        };
        values[7] = 128;
        let r = p.resolve(&values);
        assert!(
            approx(r[0], 1.0) && approx(r[1], 2.0 * 128.0 / 255.0) && approx(r[2], 0.5),
            "{r:?}"
        );

        // FULLBRIGHT rides the reserved row 63; BLACK resolves to zero.
        assert_eq!(LightProbe::FULLBRIGHT.resolve(&values), [1.0; 3]);
        assert_eq!(LightProbe::BLACK.resolve(&values), [0.0; 3]);
    }

    #[test]
    fn floor_trace_hit_and_miss() {
        let wl =
            WorldLight::from_bytes(&chain_bsp(&[(0.0, [0, 255, 255, 255], Some(&gradient(3)))]))
                .expect("fixture parses");
        // Center texel (1,1) = (11, 12, 2), style row 0; unused slots
        // sentinel + black; deterministic.
        let p = wl.sample([0.0, 0.0, 64.0]);
        assert_eq!(
            p.styles,
            [0, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW]
        );
        assert!(approx(p.samples[0][0], 11.0 / 255.0), "{:?}", p.samples[0]);
        assert!(approx(p.samples[0][1], 12.0 / 255.0));
        assert!(approx(p.samples[0][2], 2.0 / 255.0));
        for slot in &p.samples[1..] {
            assert_eq!(*slot, [0.0; 3]);
        }
        assert_eq!(p, wl.sample([0.0, 0.0, 64.0]));
        // Off-center luxel (0, 2) = (1, 22, 2).
        let p = wl.sample([-10.0, 10.0, 64.0]);
        assert!(approx(p.samples[0][0], 1.0 / 255.0), "{:?}", p.samples[0]);
        assert!(approx(p.samples[0][1], 22.0 / 255.0));

        // Off the face: a lit-map miss is black, never fullbright.
        assert_eq!(wl.sample([1000.0, 1000.0, 64.0]), LightProbe::BLACK);

        // Mono maps replicate the single channel.
        let wl =
            WorldLight::from_bytes(&chain_bsp(&[(0.0, [0, 255, 255, 255], Some(&gradient(1)))]))
                .expect("fixture parses");
        let p = wl.sample([0.0, 0.0, 64.0]);
        assert!(approx(p.samples[0][0], 11.0 / 255.0), "{:?}", p.samples[0]);
        assert_eq!(p.samples[0][1], p.samples[0][0]);
        assert_eq!(p.samples[0][2], p.samples[0][0]);

        // Two style slots: both bands read their own block copy; resolve
        // sums the scaled contributions.
        let wl = WorldLight::from_bytes(&chain_bsp(&[(0.0, [3, 5, 255, 255], Some(&gradient(3)))]))
            .expect("fixture parses");
        let p = wl.sample([0.0, 0.0, 64.0]);
        assert_eq!(p.styles, [3, 5, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW]);
        let mut values = [0u8; STYLE_COUNT];
        values[3] = 255;
        values[5] = 128;
        let r = p.resolve(&values);
        let gain = 1.0 + 128.0 / 255.0; // slot 0 full, slot 1 at 128/255
        assert!(
            approx(r[0], 11.0 / 255.0 * gain)
                && approx(r[1], 12.0 / 255.0 * gain)
                && approx(r[2], 2.0 / 255.0 * gain),
            "{r:?}"
        );
    }

    #[test]
    fn directional_trace_matches_sample_and_reports_styles() {
        let wl =
            WorldLight::from_bytes(&chain_bsp(&[(0.0, [3, 255, 255, 255], Some(&gradient(3)))]))
                .expect("fixture parses");
        // At a luxel centre the bilinear trace equals the nearest sample.
        let down = wl.trace([0.0, 0.0, 64.0], [0.0, 0.0, -1.0], 2048.0);
        assert_eq!(down, Some(wl.sample([0.0, 0.0, 64.0])));
        assert_eq!(
            down.unwrap().styles,
            [3, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW]
        );
        // Nothing above the single floor: a clean miss, not black.
        assert_eq!(wl.trace([0.0, 0.0, 64.0], [0.0, 0.0, 1.0], 2048.0), None);
        // The floor is caught from below too.
        assert_eq!(wl.trace([0.0, 0.0, -64.0], [0.0, 0.0, 1.0], 2048.0), down);
        // The map's style set is the face's own row.
        assert!(wl.has_lighting());
        assert_eq!(wl.used_styles(), vec![3]);
    }

    #[test]
    fn trace_bilinear_blends_between_luxels() {
        let wl =
            WorldLight::from_bytes(&chain_bsp(&[(0.0, [0, 255, 255, 255], Some(&gradient(1)))]))
                .expect("fixture parses");
        // Mono texel (x, y) = 10x + y. `s = x + 16`, so x = -8 sits exactly
        // between luxel 0 and 1 (ds = 8) at y-luxel 1: the grid trace
        // averages them, the nearest-luxel studio sample picks luxel 1.
        let b = wl
            .trace([-8.0, 0.0, 64.0], [0.0, 0.0, -1.0], 2048.0)
            .expect("hit");
        let n = wl.sample([-8.0, 0.0, 64.0]);
        assert!(approx(b.samples[0][0], 6.0 / 255.0), "{:?}", b.samples[0]);
        assert!(approx(n.samples[0][0], 11.0 / 255.0), "{:?}", n.samples[0]);
    }

    #[test]
    fn unlit_map_is_fullbright() {
        let wl =
            WorldLight::from_bytes(&chain_bsp(&[(0.0, [255; 4], None)])).expect("fixture parses");
        assert_eq!(wl.sample([0.0, 0.0, 64.0]), LightProbe::FULLBRIGHT);
    }

    #[test]
    fn unlit_faces_are_skipped_and_black_hits_stop_the_trace() {
        // A styleless face (ZHLT: no styles, no block) above a sampled
        // floor: the probe keeps tracing to the sampled surface below.
        let wl = WorldLight::from_bytes(&chain_bsp(&[
            (48.0, [255; 4], None),
            (0.0, [0, 255, 255, 255], Some(&gradient(3))),
        ]))
        .expect("fixture parses");
        let p = wl.sample([0.0, 0.0, 64.0]);
        assert!(approx(p.samples[0][0], 11.0 / 255.0), "{:?}", p.samples);

        // A sampled-but-black floor above a white floor: the black hit
        // terminates the trace — slot 0 carries the floor's own style row
        // (a miss would carry the sentinel row) and nothing lit below
        // leaks through.
        let mut white = gradient(3);
        white.fill(255);
        let wl = WorldLight::from_bytes(&chain_bsp(&[
            (0.0, [0, 255, 255, 255], Some(&[0u8; 27])),
            (-32.0, [0, 255, 255, 255], Some(&white)),
        ]))
        .expect("fixture parses");
        let p = wl.sample([0.0, 0.0, 64.0]);
        assert_eq!(p.styles[0], 0);
        for slot in p.samples {
            assert_eq!(slot, [0.0; 3]);
        }
    }

    #[test]
    fn malformed_nodes_are_bounded() {
        // Node records start at header + planes(20) + tex(48) + verts(48);
        // a node record holds i16 children[0] at +4, children[1] at +6.
        let nodes_ofs = 4 + 15 * 8 + 20 + 48 + 48;
        let base = chain_bsp(&[(0.0, [0, 255, 255, 255], Some(&gradient(3)))]);

        // Far child out of range: the off-face ray misses (black), no panic.
        let mut bsp = base.clone();
        bsp[nodes_ofs + 6..nodes_ofs + 8].copy_from_slice(&30000i16.to_le_bytes());
        let wl = WorldLight::from_bytes(&bsp).expect("fixture parses");
        assert_eq!(wl.sample([1000.0, 1000.0, 64.0]), LightProbe::BLACK);

        // Near child out of range: the near recursion is skipped, the
        // node's own faces still decide.
        let mut bsp = base.clone();
        bsp[nodes_ofs + 4..nodes_ofs + 6].copy_from_slice(&30000i16.to_le_bytes());
        let wl = WorldLight::from_bytes(&bsp).expect("fixture parses");
        assert!(approx(
            wl.sample([0.0, 0.0, 64.0]).samples[0][0],
            11.0 / 255.0
        ));

        // Far child pointing at node 0 itself: the far-side tail loop
        // revisits the node until the visit budget ends the trace.
        let mut bsp = base;
        bsp[nodes_ofs + 6..nodes_ofs + 8].copy_from_slice(&0i16.to_le_bytes());
        let wl = WorldLight::from_bytes(&bsp).expect("fixture parses");
        assert_eq!(wl.sample([1000.0, 1000.0, 64.0]), LightProbe::BLACK);
    }

    // Real map: structural invariants + the smoke-test origins.

    #[test]
    fn real_map_probes() {
        let Some(gamedir) = std::env::var("GOLD_GAMEDIR").ok() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        let path = Path::new(&gamedir).join("maps/oldlifehome.bsp");
        if !path.is_file() {
            eprintln!("skipping: {} absent", path.display());
            return;
        }
        let wl = WorldLight::load(&path).expect("oldlifehome.bsp parses");
        let all_on = [255u8; STYLE_COUNT];
        for origin in [
            [0.0, 0.0, 40.0],
            [-264.0, -611.0, 79.0],
            [-45.0, -570.0, 32.0],
        ] {
            let p = wl.sample(origin);
            assert_eq!(p, wl.sample(origin), "deterministic at {origin:?}");
            for row in p.styles {
                assert!(row < STYLE_COUNT as u8, "style row {row} out of range");
            }
            for slot in p.samples {
                for c in slot {
                    assert!((0.0..=1.0).contains(&c), "sample {c} outside [0, 1]");
                }
            }
            let r = p.resolve(&all_on);
            for c in r {
                assert!((0.0..=4.0).contains(&c), "resolved {c} outside [0, 4]");
            }
            eprintln!(
                "origin {origin:?} → styles {:?} samples {:?} resolved {r:?}",
                p.styles, p.samples
            );
        }
        // High above the map: a real probe (the ray may pass skipped sky
        // faces and land on the ground), never fullbright on a lit map.
        assert_ne!(wl.sample([0.0, 0.0, 10000.0]), LightProbe::FULLBRIGHT);
    }
}
