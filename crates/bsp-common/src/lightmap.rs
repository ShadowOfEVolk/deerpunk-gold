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
//!    vertices, so each of the four edges can add a spurious luxel.
//!    The exact block size is recovered from the
//!    gap to the next lit face's `lightofs` (the lump is packed face-by-face
//!    in face order) and the tile is shrunk to match.
//!
//! Atlas layout: 4 horizontal **bands**, one per style slot. Every face's
//! tile is placed once (shelf-packed with a 1 px replicated border); slot
//! `k` of a face lives at the same `(x, y)` inside band `k`, so the
//! per-vertex UV plus `k * 0.25` in V addresses slot `k` —
//! `tile_slot_stride_v` is therefore always exactly `0.25`.
//!
//! XASH deluxemap (extra lump 0 of the v4 `XASH` extra header, or a `.dlit`
//! sidecar, size-validated against the lighting lump) is packed into the
//! atlas's RIGHT half with the exact same tile layout: mesh UVs address the
//! color half (atlas `uv_width`), the shader samples color at `uv * 0.5`
//! and direction at `uv * 0.5 + 0.5` — direction bytes pass through
//! unmodified (neutral = 128).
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

/// XASH v4 extra lump 0 (deluxemap): a `dextrahdr_t` sits right after the
/// 124-byte BSP30 header — ident `"XASH"`, version 4, then 12 `(ofs, len)`
/// pairs; lump 0 holds tangent-space directions, 3 bytes/texel, byte-parallel
/// to the lighting lump. Returns the raw lump bytes, `None` when absent.
pub fn extra_deluxe_lump(bsp: &[u8]) -> Option<&[u8]> {
    const HDR: usize = 4 + 15 * 8;
    let hdr = bsp.get(HDR..HDR + 8)?;
    if hdr[..4] != *b"XASH" || u32::from_le_bytes(hdr[4..].try_into().ok()?) != 4 {
        return None;
    }
    let read = |p: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bsp.get(p..p + 4)?.try_into().ok()?))
    };
    let ofs = read(HDR + 8)? as usize;
    let len = read(HDR + 12)? as usize;
    (len > 0).then_some(()).and_then(|()| bsp.get(ofs..ofs + len))
}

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
    // Each bound can round out independently. Score the distance to the
    // *inward* grid line: an exact outer boundary is not a rounding error.
    let mut best = None;
    let mut best_error = f64::INFINITY;
    for ds in 0..w.min(3) {
        for dt in 0..h.min(3) {
            if (w - ds) * (h - dt) != texels_per_style {
                continue;
            }
            let mut trim_min = [false; 2];
            let mut error = 0.0;
            for (axis, trim) in [ds, dt].into_iter().enumerate() {
                if trim == 0 {
                    continue;
                }
                let lo = (ext.bmins[axis] + 1) as f64 * LM_SCALE - ext.min_coord[axis];
                let hi = ext.max_coord[axis] - (ext.bmaxs[axis] - 1) as f64 * LM_SCALE;
                trim_min[axis] = trim == 2 || lo <= hi;
                error += if trim == 2 { lo + hi } else { lo.min(hi) };
            }
            if error < best_error {
                best_error = error;
                best = Some(([ds, dt], trim_min));
            }
        }
    }
    let Some(([ds, dt], trim_min)) = best else {
        return false;
    };
    ext.width -= ds as u32;
    ext.height -= dt as u32;
    for (axis, trim) in [ds, dt].into_iter().enumerate() {
        let lo = i64::from(trim_min[axis]);
        ext.bmins[axis] += lo;
        ext.bmaxs[axis] -= trim as i64 - lo;
        ext.texturemins[axis] = ext.bmins[axis] * LM_SCALE as i64;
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
    /// Black across every band, for baked faces whose zero layers were stripped.
    pub black_uv: [f32; 2],
    /// Deluxemap presence flag (XASH v4 extra lump 0 or a `.dlit` sidecar,
    /// validated against the lighting lump).
    pub deluxe: bool,
    /// Width the mesh lightmap UVs are normalized against: the color half.
    /// When [`LmAtlas::deluxe`] is set, `width == 2 * uv_width` — the color
    /// light lives in the left half at the original layout, the direction
    /// half mirrors it on the right; the shader samples color at `uv * 0.5`
    /// and direction at `uv * 0.5 + 0.5` (V unchanged), so mesh UVs never
    /// change.
    pub uv_width: u32,
}

impl LmAtlas {
    /// Place every face's tile once (shelf-packed, tall tiles first), then
    /// blit all 4 style slots per face. Faces with `nstyles == 0` are
    /// skipped; one padded white and one padded black sample share the
    /// first reservation. The band height starts just above the tallest tile and grows
    /// until the shelf pack fits [`MAX_ATLAS_WIDTH`].
    /// `deluxe`: raw XASH v4 extra lump 0 bytes (or a `.dlit` sidecar).
    /// Accepted when its texel count matches the color lump's (RGB color:
    /// same size; mono color: 3× size — the deluxe data is always 3 bytes
    /// per texel); otherwise ignored with a warning and the atlas packs
    /// color-only.
    pub fn build<'a>(
        faces: &mut [Option<FaceLightmap>],
        lighting: &Lighting<'a>,
        deluxe: Option<&'a [u8]>,
    ) -> Option<LmAtlas> {
        let deluxe = deluxe.filter(|d| {
            let ok = if lighting.rgb {
                d.len() == lighting.data.len()
            } else {
                d.len() == lighting.data.len() * 3
            };
            if !ok {
                log::warn!(
                    "[gold-bsp] deluxemap lump size {} does not match lighting lump {} texels \
                     ({}) — ignoring",
                    d.len(),
                    lighting.data.len() / lighting.bytes_per_texel(),
                    if lighting.rgb { "rgb" } else { "mono" }
                );
            }
            ok
        });
        let deluxe = deluxe.map(|d| Lighting { data: d, rgb: true });
        if let Some(a) = Self::build_inner(faces, lighting, deluxe.as_ref()) {
            return Some(a);
        }
        if deluxe.is_some() {
            // A direction half doubles the texture width; beyond the cap a
            // color-only atlas beats no atlas at all.
            log::warn!("[gold-bsp] atlas too wide for packed deluxe — falling back to color-only");
            return Self::build_inner(faces, lighting, None);
        }
        None
    }

    fn build_inner(
        faces: &mut [Option<FaceLightmap>],
        lighting: &Lighting,
        deluxe: Option<&Lighting>,
    ) -> Option<LmAtlas> {
        let mut max_w = 1u32;
        let mut max_h = 1u32;
        let mut area: u64 = 0;
        for f in faces.iter().flatten() {
            max_w = max_w.max(f.width);
            max_h = max_h.max(f.height);
            area += (f.width as u64 + 2) * (f.height as u64 + 2);
        }
        let total = faces.iter().flatten().count() + 1; // + fallback samples
        let band_cap = MAX_ATLAS_WIDTH / (1 + u32::from(deluxe.is_some()));
        if max_w > band_cap {
            // A single tile wider than the capped band cannot pack deluxe.
            return None;
        }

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
            let Some(placed) = Self::try_pack(&order, faces, slot_h, band_cap) else {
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
            if band_w <= band_cap {
                return Some(Self::blit_all(
                    faces, &order, &placed, slot_h, band_w, lighting, deluxe,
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
        band_cap: u32,
    ) -> Option<Vec<(u32, u32)>> {
        let mut placed: Vec<(u32, u32)> = Vec::new();
        let mut packer = ShelfPacker::new(band_cap, slot_h);
        // One six-pixel span including padding: white at x, black at x+3.
        placed.push(packer.alloc(4, 1)?);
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
        let mut w = 6; // both fallback samples + borders
        for (p, &i) in placed.iter().skip(1).zip(order.iter()) {
            let f = faces[i].as_ref().unwrap();
            w = w.max(p.0 + f.width + 1);
        }
        w
    }

    /// `width` is the color band width; with `deluxe` the final texture is
    /// `2 * width`, the right half blitted separately and row-merged so no
    /// deluxe gutter can bleed into the color half.
    fn blit_all(
        faces: &mut [Option<FaceLightmap>],
        order: &[usize],
        placed: &[(u32, u32)],
        slot_h: u32,
        width: u32,
        lighting: &Lighting,
        deluxe: Option<&Lighting>,
    ) -> LmAtlas {
        let height = slot_h * STYLE_SLOTS as u32;
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        let mut dx_pixels = deluxe.map(|_| vec![0u8; (width * height * 4) as usize]);

        let white = placed[0];
        let black_x = white.0 + 3;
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
        if let Some(dp) = dx_pixels.as_mut() {
            for band in 0..STYLE_SLOTS as u32 {
                // Neutral direction (128,128,128) for the fullbright tile.
                blit_padded(
                    dp,
                    width,
                    height,
                    white.0,
                    white.1 + band * slot_h,
                    &[128, 128, 128, 255],
                    1,
                    1,
                    false,
                );
            }
        }
        let white_uv = [
            (white.0 as f32 + 0.5) / width as f32,
            (white.1 as f32 + 0.5) / height as f32,
        ];

        // The black tile and its padding are zero-initialized in every band.
        let black_uv = [(black_x as f32 + 0.5) / width as f32, white_uv[1]];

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
                // Direction half: byte-parallel to the color blocks. The
                // deluxe lump is always 3 bytes/texel; for mono color maps
                // the byte offset converts from the 1-byte color stride.
                if let Some((dp, dl)) = dx_pixels.as_mut().zip(deluxe) {
                    // Unused slots stay black like their color half; a used
                    // slot with an out-of-range block blits neutral so the
                    // shader's direction decode stays bounded.
                    let dx_src: Vec<u8> = if band >= slot.nstyles {
                        vec![0u8; texels as usize * 3]
                    } else {
                        let dx_ofs = slot.block_ofs / bpt * 3
                            + band.checked_mul(texels as usize).unwrap_or(usize::MAX) * 3;
                        dl.data
                            .get(dx_ofs..dx_ofs + texels as usize * 3)
                            .map(<[u8]>::to_vec)
                            .unwrap_or_else(|| vec![128u8; texels as usize * 3])
                    };
                    blit_padded(
                        dp,
                        width,
                        height,
                        x,
                        y + band as u32 * slot_h,
                        &dx_src,
                        slot.width,
                        slot.height,
                        true,
                    );
                }
            }
        }

        // Merge the two halves: row [color | direction], mesh UVs address
        // the color half (uv_width) unchanged.
        let packed = dx_pixels.is_some();
        let (final_w, final_pixels) = match dx_pixels {
            None => (width, pixels),
            Some(dp) => {
                let row = (width * 4) as usize;
                let mut full = vec![0u8; row * height as usize * 2];
                for y in 0..height as usize {
                    full[y * 2 * row..y * 2 * row + row].copy_from_slice(&pixels[y * row..][..row]);
                    full[y * 2 * row + row..(y + 1) * 2 * row]
                        .copy_from_slice(&dp[y * row..][..row]);
                }
                (width * 2, full)
            }
        };

        LmAtlas {
            width: final_w,
            height,
            slot_h,
            pixels: final_pixels,
            white_uv,
            black_uv,
            deluxe: packed,
            uv_width: width,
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
        (lm.atlas_x as f32 + u as f32) / atlas.uv_width.max(1) as f32,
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
        // the max side rounded just beyond a grid line.
        let mut e = calc_extents(&[-160.0, -143.999999], &[16.0, 26.0]).unwrap();
        assert!(reconcile(&mut e, 4));
        assert_eq!((e.width, e.height), (2, 2));
        assert_eq!(e.texturemins, [-160, 16], "max-side drop keeps origin");
    }

    #[test]
    fn reconcile_min_side_shifts_origin() {
        let mut e = calc_extents(&[-144.000001, -128.0], &[16.0, 26.0]).unwrap();
        assert!(reconcile(&mut e, 4));
        assert_eq!((e.width, e.height), (2, 2));
        assert_eq!(e.texturemins[0], -144, "min-side drop shifts origin +16");
    }

    #[test]
    fn opposite_edges_round_out_without_reading_the_next_lightstyle() {
        let mut e = calc_extents(&[1920.00007, 2048.00007], &[-768.000001, -511.999999]).unwrap();
        assert_eq!((e.width, e.height), (10, 19));
        assert!(reconcile(&mut e, 153));
        assert_eq!((e.width, e.height), (9, 17));
        assert_eq!(e.texturemins, [1920, -768]);
        assert_eq!(e.bmaxs, [128, -32]);
    }

    #[test]
    fn reconcile_can_trim_all_four_edges() {
        let mut e = calc_extents(&[-0.00001, 32.00001], &[-16.00001, 16.00001]).unwrap();
        assert!(reconcile(&mut e, 9));
        assert_eq!((e.width, e.height), (3, 3));
        assert_eq!(e.texturemins, [0, -16]);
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
        let atlas = LmAtlas::build(&mut slots, &lighting, None).expect("atlas");
        assert_eq!(atlas.height, atlas.slot_h * 4);
        assert!(!atlas.deluxe);
        assert_eq!(atlas.uv_width, atlas.width);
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
        let atlas = LmAtlas::build(&mut slots, &lighting, None).expect("atlas");
        let f = slots[0].clone().unwrap();
        let px = |band: u32| -> [u8; 4] {
            let i = ((f.atlas_y + band * atlas.slot_h) * atlas.width + f.atlas_x) as usize * 4;
            atlas.pixels[i..i + 4].try_into().unwrap()
        };
        assert_eq!(px(0), [10, 20, 30, 255]);
        assert_eq!(px(1), [40, 50, 60, 255]);
        assert_eq!(px(2), [0, 0, 0, 255]);
    }

    #[test]
    fn deluxe_packs_right_half() {
        // One 1x1 face, two rgb style slots + a matching deluxe lump.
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
        let data: Vec<u8> = [10u8, 20, 30, 40, 50, 60].to_vec();
        let lighting = Lighting { data: &data, rgb: true };
        let deluxe: Vec<u8> = [200u8, 128, 128, 128, 90, 160].to_vec();
        let atlas = LmAtlas::build(&mut slots, &lighting, Some(&deluxe)).expect("atlas");
        assert!(atlas.deluxe);
        assert_eq!(atlas.width, atlas.uv_width * 2);
        let f = slots[0].clone().unwrap();
        let px = |band: u32, half: u32| -> [u8; 4] {
            let i = ((f.atlas_y + band * atlas.slot_h) * atlas.width
                + f.atlas_x
                + half * atlas.uv_width) as usize
                * 4;
            atlas.pixels[i..i + 4].try_into().unwrap()
        };
        // Color half unchanged; direction half mirrors per style slot.
        assert_eq!(px(0, 0), [10, 20, 30, 255]);
        assert_eq!(px(0, 1), [200, 128, 128, 255]);
        assert_eq!(px(1, 1), [128, 90, 160, 255]);
        // Unused slot: black in both halves.
        assert_eq!(px(2, 0), [0, 0, 0, 255]);
        assert_eq!(px(2, 1), [0, 0, 0, 255]);
        // Mesh UVs address the color half (uv_width, not full width); the
        // shader's deluxe sample is u * 0.5 + 0.5 — inside the right half.
        let uv = lm_uv(&f, &atlas, 8.0, 8.0);
        assert_eq!(uv[0] * atlas.uv_width as f32, f.atlas_x as f32 + 0.5);
        let du = uv[0] * 0.5 + 0.5;
        assert!(du > 0.5 && du < 1.0);
    }

    #[test]
    fn extra_deluxe_lump_parses_v4_header() {
        // 124-byte BSP30 header (version 30 + 15 lumps), then the XASH v4
        // extra header with lump 0 = the deluxemap.
        let mut bsp = vec![0u8; 124];
        bsp[0..4].copy_from_slice(&30u32.to_le_bytes());
        let lump0_ofs = 124 + 8 + 96;
        let payload = [7u8, 8, 9];
        let mut extra = Vec::new();
        extra.extend_from_slice(b"XASH");
        extra.extend_from_slice(&4u32.to_le_bytes());
        extra.extend_from_slice(&(lump0_ofs as u32).to_le_bytes());
        extra.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        extra.extend_from_slice(&[0u8; 4 * 11 * 2]); // remaining 11 lumps
        bsp.extend_from_slice(&extra);
        bsp.extend_from_slice(&payload);
        assert_eq!(extra_deluxe_lump(&bsp), Some(&payload[..]));

        // Wrong version / ident / bounds → None.
        bsp[124 + 4..124 + 8].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(extra_deluxe_lump(&bsp), None);
        bsp[124..128].copy_from_slice(b"SPAX");
        bsp[124 + 4..124 + 8].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(extra_deluxe_lump(&bsp), None);
        bsp[124..128].copy_from_slice(b"XASH");
        let bad_ofs = (bsp.len() as u32 + 4).to_le_bytes();
        bsp[128 + 4..128 + 8].copy_from_slice(&bad_ofs);
        assert_eq!(extra_deluxe_lump(&bsp), None);
        // No extra header at all.
        assert_eq!(extra_deluxe_lump(&vec![0u8; 200]), None);
    }

    #[test]
    fn deluxe_size_mismatch_is_ignored() {
        let slots = vec![Some(FaceLightmap {
            atlas_x: 0,
            atlas_y: 0,
            width: 1,
            height: 1,
            texturemins: [0, 0],
            styles: [0, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW, UNUSED_STYLE_ROW],
            nstyles: 1,
            block_ofs: 0,
        })];
        let data: Vec<u8> = [10u8, 20, 30].to_vec();
        let lighting = Lighting { data: &data, rgb: true };
        let mut slots = slots;
        let atlas = LmAtlas::build(&mut slots, &lighting, Some(&[1u8, 2])).expect("atlas");
        assert!(!atlas.deluxe);
        assert_eq!(atlas.uv_width, atlas.width);
    }
}
