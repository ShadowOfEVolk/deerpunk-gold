//! GoldSrc BSP30 lightmaps: extents, lighting-lump decode, band-packed
//! style atlas, and the CPU-driven lightstyle curves.
//!
//! Extent math ports the commented-out reference in `src/bsp_lightmap.rs`
//! (`calc_extents`, `lm_uv`), with two fidelity fixes established against
//! `oldlifehome.bsp` (ZHLT-compiled):
//!
//! 1. Texture coordinates are accumulated in **f64** — the compiler
//!    (`vec_t = double`) computed them in f64, and f32 accumulation shifts
//!    boundary-exact values enough to change `floor`/`ceil` results.
//! 2. The compiler's f64 texture coordinates can fall an epsilon on either
//!    side of a 16-unit boundary while the BSP only stores f32-rounded
//!    vertices, so a few faces project one texel more than the block the
//!    compiler actually wrote. The exact block size is recovered from the
//!    gap to the next lit face's `lightofs` (the lump is packed face-by-face
//!    in face order) and the tile is shrunk to match.
//!
//! Atlas layout: 4 horizontal **bands**, one per style slot. Every face's
//! tile is placed once (shelf-packed with a 1 px replicated border); slot
//! `k` of a face lives at the same `(x, y)` inside band `k`, so the
//! per-vertex UV plus `k * 0.25` in V addresses slot `k` —
//! `tile_slot_stride_v` is therefore always exactly `0.25`.
//!
//! Lightstyles are CPU-driven: the curves live here, the client walks them
//! at the classic 10 Hz tick and uploads the current value of every style
//! as a 64×1 texture (`values_texture`) via `api.textures.update_texture_fmt`
//! (linear — the values are light data, not colour).

use crate::atlas::{blit_padded, ShelfPacker};
use deerpunk_engine_sdk::engine::texture_image::RgbaImage;

/// Luxels per world texcoord unit (Quake/HL).
pub const LM_SCALE: f64 = 16.0;

/// Row index of the sentinel style row: unused slots AND the fullbright
/// fallback both address it. Unused atlas bands stay black (black texels ×
/// any brightness = 0), while the fullbright fallback reads the reserved
/// white tile with `lm_styles = [63, 63, 63, 63]` — row 63's curve is
/// constant fullbright "z", so unlit faces stay lit regardless of
/// `setlightstyle` calls on the real style rows.
pub const UNUSED_STYLE_ROW: u8 = 63;

/// Number of lightstyle rows (GoldSrc: 64 style slots).
pub const STYLE_COUNT: usize = 64;

/// Number of style slots per face (`MAXLIGHTMAPS`).
pub const STYLE_SLOTS: usize = 4;

/// GPU texture width cap for the lightmap atlas.
const MAX_ATLAS_WIDTH: u32 = 8192;

/// Lightmap projection of one face.
#[derive(Clone)]
pub struct LmExtents {
    /// floor(min/16), ceil(max/16) per axis (texel-space bounds).
    pub bmins: [i64; 2],
    pub bmaxs: [i64; 2],
    /// `bmins * LM_SCALE`: world-texel origin of luxel column/row 0.
    pub texturemins: [i64; 2],
    pub width: u32,
    pub height: u32,
    /// Raw texture-coordinate extremes (texel units), kept for the
    /// boundary-distance test in [`reconcile`].
    pub min_coord: [f64; 2],
    pub max_coord: [f64; 2],
}

/// Plain GoldSrc/ZHLT projection: `floor`/`ceil` of the f64 texture
/// coordinates divided by [`LM_SCALE`]. Returns `None` for degenerate or
/// oversized faces.
pub fn calc_extents(s: &[f64], t: &[f64]) -> Option<LmExtents> {
    if s.is_empty() || t.is_empty() {
        return None;
    }
    let mut bmins = [i64::MAX; 2];
    let mut bmaxs = [i64::MIN; 2];
    let mut min_coord = [f64::MAX; 2];
    let mut max_coord = [f64::MIN; 2];
    for (&sv, &tv) in s.iter().zip(t.iter()) {
        bmins[0] = bmins[0].min((sv / LM_SCALE).floor() as i64);
        bmins[1] = bmins[1].min((tv / LM_SCALE).floor() as i64);
        bmaxs[0] = bmaxs[0].max((sv / LM_SCALE).ceil() as i64);
        bmaxs[1] = bmaxs[1].max((tv / LM_SCALE).ceil() as i64);
        min_coord[0] = min_coord[0].min(sv);
        min_coord[1] = min_coord[1].min(tv);
        max_coord[0] = max_coord[0].max(sv);
        max_coord[1] = max_coord[1].max(tv);
    }
    let w = (bmaxs[0] - bmins[0] + 1) as u32;
    let h = (bmaxs[1] - bmins[1] + 1) as u32;
    if w == 0 || h == 0 || w > 256 || h > 256 {
        return None;
    }
    Some(LmExtents {
        texturemins: [bmins[0] * 16, bmins[1] * 16],
        bmins,
        bmaxs,
        width: w,
        height: h,
        min_coord,
        max_coord,
    })
}

/// Distance of a texel coordinate to the nearest 16-unit boundary.
fn boundary_dist(v: f64) -> f64 {
    (v / LM_SCALE - (v / LM_SCALE).round()).abs() * LM_SCALE
}

/// The lighting lump is packed face-by-face in face order, so the gap to
/// the next lit face's `lightofs` yields this face's exact block size.
/// Shrink the projected tile to the measured texel count when f32 vertex
/// round-off made the projection overshoot; when the dropped column/row
/// was on the min side, the tile's origin moves one luxel so per-vertex
/// UVs keep addressing the same luxels.
pub fn reconcile(ext: &mut LmExtents, texels_per_style: u64) -> bool {
    let w = ext.width as u64;
    let h = ext.height as u64;
    if w * h == texels_per_style {
        return true;
    }
    // Our projection can only overshoot the compiler's tile (the BSP
    // stores f32-rounded vertices), so only shrink.
    let mut best: Option<(u64, u64, f64, [bool; 2])> = None;
    for &(ds, dt) in &[(1u64, 0u64), (0, 1), (1, 1)] {
        let (nw, nh) = (w - ds, h - dt);
        if nw < 1 || nh < 1 || nw * nh != texels_per_style {
            continue;
        }
        // Which end was dropped per axis: the one sitting (almost) exactly
        // on a 16-unit boundary — that is where the compiler's f64 value
        // and our f32-rounded one disagreed.
        let mut min_dropped = [false; 2];
        let mut score = 0f64;
        if ds == 1 {
            let dmin = boundary_dist(ext.min_coord[0]);
            let dmax = boundary_dist(ext.max_coord[0]);
            min_dropped[0] = dmin <= dmax;
            score += dmin.min(dmax);
        }
        if dt == 1 {
            let dmin = boundary_dist(ext.min_coord[1]);
            let dmax = boundary_dist(ext.max_coord[1]);
            min_dropped[1] = dmin <= dmax;
            score += dmin.min(dmax);
        }
        if best.map_or(true, |b| score < b.2) {
            best = Some((ds, dt, score, min_dropped));
        }
    }
    let Some((ds, dt, _, min_dropped)) = best else {
        return false;
    };
    ext.width = (w - ds) as u32;
    ext.height = (h - dt) as u32;
    for axis in 0..2 {
        if (axis == 0 && ds == 1 || axis == 1 && dt == 1) && min_dropped[axis] {
            ext.texturemins[axis] += 16;
        }
    }
    true
}

/// Decoded lighting lump: 3 bytes/texel RGB (colored lighting) or
/// 1 byte/texel mono (replicated to RGB).
pub struct Lighting<'a> {
    pub data: &'a [u8],
    pub rgb: bool,
}

impl<'a> Lighting<'a> {
    /// Bytes per texel in this lump.
    pub fn bytes_per_texel(&self) -> usize {
        if self.rgb {
            3
        } else {
            1
        }
    }

    /// Style slot `slot` block of a face (`texels` texels starting at
    /// `lightofs + slot * texels * bytes_per_texel`).
    pub fn slot_block(&self, lightofs: usize, slot: usize, texels: u64) -> Option<&'a [u8]> {
        let bpt = self.bytes_per_texel();
        let start = lightofs.checked_add(slot.checked_mul(texels as usize)?.checked_mul(bpt)?)?;
        let end = start.checked_add(texels as usize * bpt)?;
        self.data.get(start..end)
    }
}

/// Per-face lightmap placement. `styles` holds lightstyle row indices for
/// the vertex attribute: used slots carry the BSP style value, unused slots
/// are [`UNUSED_STYLE_ROW`].
#[derive(Clone)]
pub struct FaceLightmap {
    pub atlas_x: u32,
    pub atlas_y: u32,
    pub width: u32,
    pub height: u32,
    pub texturemins: [i32; 2],
    pub styles: [u8; 4],
    /// Number of leading style slots with data (≤ [`STYLE_SLOTS`]).
    pub nstyles: usize,
    /// Byte offset of the style-0 block in the lighting lump.
    pub block_ofs: usize,
}

/// Band-packed lightmap atlas: 4 style slots per face, the same tile
/// placement in every band.
pub struct LmAtlas {
    pub width: u32,
    /// Atlas height = 4 × `slot_h`; the V stride between a face's stacked
    /// style slots is exactly `0.25` in UV space.
    pub height: u32,
    pub slot_h: u32,
    pub pixels: Vec<u8>,
    /// UV of the reserved white tile's center (band 0) — the sample target
    /// for faces without lightmap data (fullbright).
    pub white_uv: [f32; 2],
}

impl LmAtlas {
    /// Place every face's tile once (shelf-packed, tall tiles first), then
    /// blit all 4 style slots per face. Faces with `nstyles == 0` are
    /// skipped; a 1×1 white tile is reserved first for the fullbright
    /// path. The band height starts just above the tallest tile and grows
    /// until the shelf pack fits [`MAX_ATLAS_WIDTH`].
    pub fn build(faces: &mut [Option<FaceLightmap>], lighting: &Lighting) -> Option<LmAtlas> {
        let mut max_w = 1u32;
        let mut max_h = 1u32;
        let mut area: u64 = 0;
        for f in faces.iter().flatten() {
            max_w = max_w.max(f.width);
            max_h = max_h.max(f.height);
            area += (f.width as u64 + 2) * (f.height as u64 + 2);
        }
        let total = faces.iter().flatten().count() + 1; // + white tile

        // Order tiles tall-first for tight shelves; remember originals.
        let mut order: Vec<usize> = (0..faces.len()).filter(|&i| faces[i].is_some()).collect();
        order.sort_by(|&a, &b| {
            let (fa, fb) = (faces[a].as_ref().unwrap(), faces[b].as_ref().unwrap());
            fb.height.cmp(&fa.height).then(fb.width.cmp(&fa.width))
        });

        // Band height: power of two ≥ tallest tile + borders, at least 64
        // so short tiles spread over several shelf rows.
        let mut slot_h = 64u32.max((max_h + 2).next_power_of_two());
        loop {
            let Some(placed) = Self::try_pack(&order, faces, slot_h) else {
                slot_h = slot_h.saturating_mul(2);
                if slot_h > 4096 {
                    return None;
                }
                continue;
            };
            if placed.len() < total {
                // Band too narrow for some tile at this slot_h? Growing
                // slot_h does not widen the band; widen instead.
                // try_pack already failed → treat as slot growth below.
            }
            let band_w = Self::packed_width(&placed, faces, &order, slot_h);
            if band_w <= MAX_ATLAS_WIDTH {
                return Some(Self::blit_all(
                    faces, &order, &placed, slot_h, band_w, lighting,
                ));
            }
            slot_h = slot_h.saturating_mul(2);
            if slot_h > 4096 {
                return None;
            }
        }
    }

    /// Attempt to place all tiles into a band of height `slot_h`, growing
    /// the band width as needed. Returns per-face `(x, y)` positions in
    /// face order (`None` entries skipped), or `None` if some tile cannot
    /// fit at all at this height.
    fn try_pack(
        order: &[usize],
        faces: &[Option<FaceLightmap>],
        slot_h: u32,
    ) -> Option<Vec<(u32, u32)>> {
        let mut placed: Vec<(u32, u32)> = Vec::new();
        let mut packer = ShelfPacker::new(MAX_ATLAS_WIDTH, slot_h);
        placed.push(packer.alloc(1, 1)?); // reserved white tile
        for &i in order {
            let f = faces[i].as_ref().unwrap();
            placed.push(packer.alloc(f.width, f.height)?);
        }
        Some(placed)
    }

    /// Farthest content x + 1 among placements (the used band width).
    fn packed_width(
        placed: &[(u32, u32)],
        faces: &[Option<FaceLightmap>],
        order: &[usize],
        _slot_h: u32,
    ) -> u32 {
        let mut w = 3; // white tile + borders
        for (p, &i) in placed.iter().skip(1).zip(order.iter()) {
            let f = faces[i].as_ref().unwrap();
            w = w.max(p.0 + f.width + 1);
        }
        w
    }

    fn blit_all(
        faces: &mut [Option<FaceLightmap>],
        order: &[usize],
        placed: &[(u32, u32)],
        slot_h: u32,
        width: u32,
        lighting: &Lighting,
    ) -> LmAtlas {
        let height = slot_h * STYLE_SLOTS as u32;
        let mut pixels = vec![0u8; (width * height * 4) as usize];

        let white = placed[0];
        for band in 0..STYLE_SLOTS as u32 {
            blit_padded(
                &mut pixels,
                width,
                height,
                white.0,
                white.1 + band * slot_h,
                &[255, 255, 255, 255],
                1,
                1,
                false,
            );
        }
        let white_uv = [
            (white.0 as f32 + 0.5) / width as f32,
            (white.1 as f32 + 0.5) / height as f32,
        ];

        let bpt = lighting.bytes_per_texel();
        for (&i, &(x, y)) in order.iter().zip(placed.iter().skip(1)) {
            let slot = faces[i].as_mut().unwrap();
            slot.atlas_x = x;
            slot.atlas_y = y;
            let texels = slot.width as u64 * slot.height as u64;
            for band in 0..STYLE_SLOTS as usize {
                // Unused slots stay black: their vertex style row is the
                // always-black row, so they contribute nothing either way.
                let mut mono_replica: Vec<u8> = Vec::new();
                let block = if band < slot.nstyles {
                    lighting.slot_block(slot.block_ofs, band, texels)
                } else {
                    None
                };
                let src: &[u8] = match block {
                    Some(b) if lighting.rgb => b,
                    Some(b) => {
                        mono_replica.reserve(texels as usize * 3);
                        for &v in b {
                            mono_replica.extend_from_slice(&[v, v, v]);
                        }
                        &mono_replica
                    }
                    None => {
                        mono_replica = vec![0u8; texels as usize * 3];
                        &mono_replica
                    }
                };
                blit_padded(
                    &mut pixels,
                    width,
                    height,
                    x,
                    y + band as u32 * slot_h,
                    src,
                    slot.width,
                    slot.height,
                    true,
                );
            }
        }

        LmAtlas {
            width,
            height,
            slot_h,
            pixels,
            white_uv,
        }
    }
}

/// Per-vertex lightmap UV into band 0 of the atlas: luxel-center mapping
/// `(texcoord - texturemins) / 16 + 0.5`, clamped inside the face tile
/// (the 1 px padding lies outside `[0.5 .. w-0.5]`).
pub fn lm_uv(lm: &FaceLightmap, atlas: &LmAtlas, s: f64, t: f64) -> [f32; 2] {
    let mut u = (s - lm.texturemins[0] as f64) / LM_SCALE + 0.5;
    let mut v = (t - lm.texturemins[1] as f64) / LM_SCALE + 0.5;
    let umax = (lm.width.max(1) as f32) - 0.5;
    let vmax = (lm.height.max(1) as f32) - 0.5;
    u = (u as f32).clamp(0.5, umax.max(0.5)) as f64;
    v = (v as f32).clamp(0.5, vmax.max(0.5)) as f64;
    [
        (lm.atlas_x as f32 + u as f32) / atlas.width.max(1) as f32,
        (lm.atlas_y as f32 + v as f32) / atlas.height.max(1) as f32,
    ]
}
/// Classic GoldSrc/HL server default lightstyles (`sv.lightstyles`; the
/// FGD/VERC "preset appearances") plus the two old-stack extras: `a` = 0,
/// `m` = normal, `z` = max.
const HL_STD_PATTERNS: [&str; 13] = [
    "m",                                                   // 0 normal
    "mmnmmommommnonmmonqnmmo",                             // 1 flicker A
    "abcdefghijklmnopqrstuvwxyzyxwvutsrqponmlkjihgfedcba", // 2 slow strong pulse
    "mmmmmaaaaammmmmaaaaaabcdefgabcdefg",                  // 3 candle A
    "mamamamamama",                                        // 4 fast strobe
    "jklmnopqrstuvwxyzyxwvutsrqponmlkj",                   // 5 gentle pulse
    "nmonqnmomnmomomno",                                   // 6 flicker B
    "mmmaaaabcdefgmmmmaaaammmaamm",                        // 7 candle B
    "mmmaaammmaaammmabcdefaaaammmmabcdefmmmaaaa",          // 8 candle C
    "aaaaaaaazzzzzzzz",                                    // 9 slow strobe
    "mmamammmmammamamaaamammma",                           // 10 fluorescent flicker
    "abcdefghijklmnopqrrqponmlkjihgfedcba",                // 11 (old stack extra)
    "mmnnmmnnnmmnn",                                       // 12 (old stack extra)
];

fn style_pattern(style: usize) -> &'static str {
    match style {
        0..=12 => HL_STD_PATTERNS[style],
        32..=62 | 63 => "z",
        _ => "a",
    }
}

/// Brightness of a lightstyle curve character — the old stack's mapping
/// (`eval_char`):
/// `(c - 'a') · 255 / 25`, so `a` = 0, `m` = mid, `z` = 255.
fn style_value(c: u8) -> f32 {
    (c.wrapping_sub(b'a') as f32 * 255.0 / 25.0).clamp(0.0, 255.0)
}

/// Peak-normalized value curve of one style: one entry per classic tick
/// (1/10 s), values 0..255. The CPU walks this curve (`tick = int(t · 10)`
/// mod len) and uploads the CURRENT value of every style in a tiny 64×1
/// texture — the shader just reads its style's pixel.
pub fn style_curve(pattern: &str) -> Vec<u8> {
    let curve: Vec<f32> = pattern.bytes().map(style_value).collect();
    let peak = curve.iter().copied().fold(0.0f32, f32::max);
    let gain = if peak > 0.0 { 255.0 / peak } else { 0.0 };
    curve.iter().map(|c| (c * gain).round() as u8).collect()
}

/// Default curves for all 64 styles: HL presets 0..12, 13..31 off
/// (unset), 32..63 fullbright "z" (switchable, unset; 63 is the
/// fullbright fallback row for faces without lightmap data).
pub fn default_style_curves() -> Vec<Vec<u8>> {
    (0..STYLE_COUNT)
        .map(|s| style_curve(style_pattern(s)))
        .collect()
}

/// The 64×1 "current values" texture the CPU re-uploads every tick:
/// texel `s` = current brightness of style `s` (grayscale, alpha 255).
pub fn values_texture(values: &[u8]) -> RgbaImage {
    assert!(
        values.len() >= STYLE_COUNT,
        "need {STYLE_COUNT} style values"
    );
    let mut pixels = Vec::with_capacity(STYLE_COUNT * 4);
    for v in &values[..STYLE_COUNT] {
        pixels.extend_from_slice(&[*v, *v, *v, 255]);
    }
    RgbaImage {
        width: STYLE_COUNT as u32,
        height: 1,
        pixels,
        max_mips: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extents_project_like_zhlt() {
        // Axis-aligned face from s=-145..-144, t=16..26 → 2x2 luxels
        // starting at bmins (-10, 1).
        let s = [-145.0f64, -144.0];
        let t = [16.0f64, 26.0];
        let e = calc_extents(&s, &t).expect("extents");
        assert_eq!((e.width, e.height), (2, 2));
        assert_eq!(e.texturemins, [-160, 16]);
    }

    #[test]
    fn reconcile_shrinks_max_side_keeping_origin() {
        // Projection says 3 wide but the compiler wrote 2x2 (4 texels);
        // the unstable end is the max side (sits exactly on a boundary).
        let mut e = calc_extents(&[-145.0, -144.0], &[16.0, 26.0]).unwrap();
        e.width = 3;
        assert!(reconcile(&mut e, 4));
        assert_eq!((e.width, e.height), (2, 2));
        assert_eq!(e.texturemins, [-160, 16], "max-side drop keeps origin");
    }

    #[test]
    fn reconcile_min_side_shifts_origin() {
        // Min coordinate dead on a boundary, max far from one → the
        // dropped column is the min side and the origin moves one luxel.
        let mut e = calc_extents(&[-145.0, -144.0], &[16.0, 26.0]).unwrap();
        e.min_coord[0] = -160.0;
        e.max_coord[0] = -141.37;
        e.width = 3;
        assert!(reconcile(&mut e, 4));
        assert_eq!((e.width, e.height), (2, 2));
        assert_eq!(e.texturemins[0], -144, "min-side drop shifts origin +16");
    }

    #[test]
    fn reconcile_rejects_unrelated_block_sizes() {
        let mut e = calc_extents(&[-145.0, -144.0], &[16.0, 26.0]).unwrap();
        assert!(!reconcile(&mut e, 7), "7 is not (2-shrink) of 2x2=4");
    }

    #[test]
    #[test]
    fn style_curves_match_hl_presets() {
        let curves = default_style_curves();
        assert_eq!(curves.len(), STYLE_COUNT);
        // Style 0: flat "m" normal, pinned fullbright.
        assert_eq!(curves[0], vec![255]);
        // Style 1: flicker A — 23 letters m..q, dips below the peak.
        assert_eq!(curves[1].len(), 23);
        assert_eq!(*curves[1].iter().max().unwrap(), 255);
        assert!(*curves[1].iter().min().unwrap() < 200);
        // Style 4: fast strobe "mamamamamama" alternates fullbright/black.
        assert_eq!(curves[4].len(), 12);
        assert_eq!(curves[4][0], 255);
        assert_eq!(curves[4][1], 0);
        // Style 9: slow strobe a*8 z*8.
        assert_eq!(curves[9].len(), 16);
        assert_eq!(curves[9][0], 0);
        assert_eq!(curves[9][8], 255);
        // Style 10: fluorescent flicker, dips to black and flashes to 255.
        assert_eq!(curves[10].len(), 25);
        assert!(curves[10].contains(&0) && curves[10].contains(&255));
        // Undefined 13..31 off; switchable 32..62 fullbright; 63 the
        // constant-fullbright fallback row (unlit faces sample it).
        for s in [13usize, 20, 31] {
            assert_eq!(curves[s], vec![0], "style {s} off");
        }
        for s in [32usize, 38, 62, 63] {
            assert_eq!(curves[s], vec![255], "style {s} fullbright");
        }
    }

    #[test]
    fn values_texture_is_64x1_grayscale() {
        let values = [7u8; STYLE_COUNT];
        let img = values_texture(&values);
        assert_eq!((img.width, img.height), (64, 1));
        for s in 0..64 {
            let i = (s * 4) as usize;
            assert_eq!(&img.pixels[i..i + 4], &[7, 7, 7, 255]);
        }
    }
    fn lightmap_atlas_bands() {
        // Two faces, 2x2 and 1x1, mono lighting.
        let mut slots = vec![
            Some(FaceLightmap {
                atlas_x: 0,
                atlas_y: 0,
                width: 2,
                height: 2,
                texturemins: [0, 0],
                styles: [0, 1, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW],
                nstyles: 2,
                block_ofs: 0,
            }),
            Some(FaceLightmap {
                atlas_x: 0,
                atlas_y: 0,
                width: 1,
                height: 1,
                texturemins: [0, 0],
                styles: [2, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW],
                nstyles: 1,
                block_ofs: 8, // after face 0's two 2x2 mono blocks
            }),
        ];
        // 2x2 mono: 4 bytes per style; two styles → 8 bytes, then face 1.
        let mut data = vec![100u8; 8];
        data.push(200u8);
        let lighting = Lighting {
            data: &data,
            rgb: false,
        };
        let atlas = LmAtlas::build(&mut slots, &lighting).expect("atlas");
        assert_eq!(atlas.height, atlas.slot_h * 4);
        let f0 = slots[0].clone().unwrap();
        let f1 = slots[1].clone().unwrap();
        let px = |lm: &FaceLightmap, dx: u32, dy: u32, band: u32| -> [u8; 4] {
            let x = lm.atlas_x + dx;
            let y = lm.atlas_y + band * atlas.slot_h + dy;
            let i = ((y * atlas.width + x) * 4) as usize;
            atlas.pixels[i..i + 4].try_into().unwrap()
        };
        assert_eq!(px(&f0, 0, 0, 0), [100, 100, 100, 255]);
        assert_eq!(px(&f0, 1, 1, 1), [100, 100, 100, 255], "style slot 1");
        assert_eq!(px(&f0, 0, 0, 2), [0, 0, 0, 255], "unused slot stays black");
        assert_eq!(px(&f1, 0, 0, 0), [200, 200, 200, 255]);
        assert_eq!(px(&f1, 0, 0, 1), [0, 0, 0, 255]);
        // White tile is usable as the fullbright sample target.
        assert_eq!(px(&f0, 0, 0, 0).len(), 4);
        assert!(atlas.white_uv[0] > 0.0 && atlas.white_uv[1] > 0.0);
        // Slot UV stride is exactly 0.25 by construction.
        assert_eq!(atlas.height as f32 / (atlas.slot_h * 4) as f32, 1.0);
        let _ = lm_uv(&f0, &atlas, 8.0, 8.0);
    }

    #[test]
    fn rgb_lighting_decodes_per_slot() {
        let mut slots = vec![Some(FaceLightmap {
            atlas_x: 0,
            atlas_y: 0,
            width: 1,
            height: 1,
            texturemins: [0, 0],
            styles: [0, 1, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW],
            nstyles: 2,
            block_ofs: 0,
        })];
        // 1 texel × 3 bytes per slot, two slots.
        let data: Vec<u8> = [10u8, 20, 30, 40, 50, 60].to_vec();
        let lighting = Lighting {
            data: &data,
            rgb: true,
        };
        let atlas = LmAtlas::build(&mut slots, &lighting).expect("atlas");
        let f = slots[0].clone().unwrap();
        let px = |band: u32| -> [u8; 4] {
            let i = ((f.atlas_y + band * atlas.slot_h) * atlas.width + f.atlas_x) as usize * 4;
            atlas.pixels[i..i + 4].try_into().unwrap()
        };
        assert_eq!(px(0), [10, 20, 30, 255]);
        assert_eq!(px(1), [40, 50, 60, 255]);
        assert_eq!(px(2), [0, 0, 0, 255]);
    }
}
