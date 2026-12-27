//! GoldSrc/Xash sprite (`.spr`, `dsprite_hl_t`) → RGBA texture.
//!
//! 40-byte header: `ident "IDSP"`, `version = 2`, `type`, `texFormat`,
//! `boundingradius (f32)`, `bounds[2]`, `numframes`, `facetype`, `synctype`;
//! then the palette: `u16 count` + RGB×count; then the frames: `u32 group`
//! (0 = single frame, otherwise grouped animation — unsupported), for a single
//! frame: `[i32; 2] origin` + `u32 w`, `u32 h`, and `w*h` indexed pixels.
//! INDEXALPHA stores opacity in the pixel index and color in palette entry 255.
//!
//! Sprite sheets: one file holds several frames. The loader serves the whole
//! frame as a texture; the renderer selects a canvas region through
//! `Sprite3D.uv_rect` (content picks the region coordinates, pixels are never
//! cropped).

use std::io::Read;

const IDENT: &[u8; 4] = b"IDSP";
const VERSION: u32 = 2;
const HEADER_LEN: usize = 40;
const SPR_ADDITIVE: u32 = 1;
const SPR_INDEXALPHA: u32 = 2;
const LAST_PALETTE_INDEX: u8 = 255;

/// One `.spr` frame, whole (no cropping).
pub struct SprFrame {
    /// Frame RGBA pixels, row-major, `width * height * 4`.
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Sprite offset from the center (pixels, HL convention).
    pub origin: [i32; 2],
}

/// Render and animation metadata from the GoldSrc v2 sprite header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SprMetadata {
    /// Grouped frames count as one group each.
    pub frame_count: u32,
    pub additive: bool,
    /// The frame stores a continuous opacity field rather than palette colors.
    pub index_alpha: bool,
}

/// Read only the fixed-size header, without reading or decoding frame data.
pub fn read_spr_metadata(mut reader: impl Read) -> Result<SprMetadata, String> {
    let mut header = [0; HEADER_LEN];
    reader.read_exact(&mut header).map_err(|e| e.to_string())?;
    parse_spr_metadata(&header)
}

fn parse_spr_metadata(data: &[u8]) -> Result<SprMetadata, String> {
    if data.len() < HEADER_LEN {
        return Err(format!("file too small for dsprite header: {}", data.len()));
    }
    if &data[0..4] != IDENT {
        return Err(format!(
            "bad ident {:?} (expected \"IDSP\")",
            String::from_utf8_lossy(&data[0..4])
        ));
    }
    let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
    if version != VERSION {
        return Err(format!(
            "unsupported version {version} (expected {VERSION})"
        ));
    }
    let frame_count = i32::from_le_bytes(data[28..32].try_into().unwrap());
    if frame_count <= 0 {
        return Err(format!("invalid frame count {frame_count}"));
    }
    let format = u32::from_le_bytes(data[12..16].try_into().unwrap());
    Ok(SprMetadata {
        frame_count: frame_count as u32,
        additive: format == SPR_ADDITIVE,
        index_alpha: format == SPR_INDEXALPHA,
    })
}

/// Pixel extents relative to the sprite's authored origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SprGeometry {
    pub origin: [i32; 2],
    pub width: u32,
    pub height: u32,
}

/// Read the frame extents without decoding any pixels.
pub fn spr_frame_geometry(data: &[u8]) -> Result<Vec<SprGeometry>, String> {
    let header = parse_spr_metadata(data)?;
    let (mut frames, _) = sprite_frames(data)?;
    (0..header.frame_count)
        .map(|_| take_frame(&mut frames).map(|(geometry, _)| geometry))
        .collect()
}

fn sprite_frames(data: &[u8]) -> Result<(&[u8], &[u8]), String> {
    let mut frames = &data[HEADER_LEN..];
    let colors = u16::from_le_bytes(take(&mut frames, 2)?.try_into().unwrap()) as usize;
    let palette = take(&mut frames, colors * 3)?;
    Ok((frames, palette))
}

fn take_frame<'a>(frames: &mut &'a [u8]) -> Result<(SprGeometry, &'a [u8]), String> {
    let group = u32::from_le_bytes(take(frames, 4)?.try_into().unwrap());
    if group != 0 {
        return Err("grouped sprite frames are not supported".into());
    }
    let origin = [
        i32::from_le_bytes(take(frames, 4)?.try_into().unwrap()),
        i32::from_le_bytes(take(frames, 4)?.try_into().unwrap()),
    ];
    let width = u32::from_le_bytes(take(frames, 4)?.try_into().unwrap());
    let height = u32::from_le_bytes(take(frames, 4)?.try_into().unwrap());
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("sprite frame dimensions overflow")?;
    Ok((
        SprGeometry {
            origin,
            width,
            height,
        },
        take(frames, pixels)?,
    ))
}

/// Read frame `frame` of a `.spr`. Grouped frames (`group != 0`) and unknown
/// versions are unsupported — an error.
pub fn parse_spr_frame(data: &[u8], frame: usize) -> Result<SprFrame, String> {
    let header = parse_spr_metadata(data)?;
    let numframes = header.frame_count as usize;
    if frame >= numframes {
        return Err(format!(
            "frame {frame} out of range (numframes {numframes})"
        ));
    }

    let (mut frames, palette) = sprite_frames(data)?;
    for _ in 0..frame {
        take_frame(&mut frames)?;
    }
    let (
        SprGeometry {
            origin,
            width,
            height,
        },
        pixels,
    ) = take_frame(&mut frames)?;
    let mut rgba = Vec::with_capacity(pixels.len() * 4);
    if header.index_alpha {
        let last = usize::from(LAST_PALETTE_INDEX) * 3;
        let rgb = palette
            .get(last..last + 3)
            .ok_or("INDEXALPHA sprite has no palette entry 255")?;
        for &alpha in pixels {
            rgba.extend_from_slice(rgb);
            rgba.push(alpha);
        }
    } else {
        for &i in pixels {
            // Additive blending sums RGB regardless of alpha. A colored
            // transparent key must contribute no light, even after filtering.
            if i == LAST_PALETTE_INDEX {
                rgba.extend_from_slice(&[0; 4]);
                continue;
            }
            let start = usize::from(i) * 3;
            let rgb = palette
                .get(start..start + 3)
                .ok_or("sprite palette index out of range")?;
            rgba.extend_from_slice(rgb);
            rgba.push(255);
        }
    }
    Ok(SprFrame {
        rgba,
        width,
        height,
        origin,
    })
}

fn take<'a>(p: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    if p.len() < n {
        return Err(format!("unexpected end of sprite data (need {n} bytes)"));
    }
    let (head, tail) = p.split_at(n);
    *p = tail;
    Ok(head)
}

// ── Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // The header of flame.spr: orientation 4, SPR_ADDITIVE, 64×64, 51 frames.
    const FLAME_HEADER: [u8; HEADER_LEN] = *b"IDSP\x02\0\0\0\x04\0\0\0\x01\0\0\0\
        \xf3\x04\x35\x42\x40\0\0\0\x40\0\0\0\x33\0\0\0\0\0\0\0\x01\0\0\0";

    #[test]
    fn reads_goldsrc_texture_format_and_frame_count() {
        assert_eq!(
            read_spr_metadata(&FLAME_HEADER[..]).unwrap(),
            SprMetadata {
                frame_count: 51,
                additive: true,
                index_alpha: false,
            }
        );

        for tex_format in [0_u8, 2, 3] {
            let mut header = FLAME_HEADER;
            header[8] = 1;
            header[12] = tex_format;
            let meta = read_spr_metadata(&header[..]).unwrap();
            assert!(!meta.additive);
            assert_eq!(meta.index_alpha, tex_format == 2);
        }
    }

    fn sprite_with_indexed_pixels(format: u32) -> Vec<u8> {
        let mut sprite = FLAME_HEADER.to_vec();
        sprite[12..16].copy_from_slice(&format.to_le_bytes());
        sprite[28..32].copy_from_slice(&1_i32.to_le_bytes());
        sprite.extend_from_slice(&256_u16.to_le_bytes());
        let mut palette = [0; 256 * 3];
        palette[73 * 3..74 * 3].copy_from_slice(&[202, 108, 26]);
        palette[255 * 3..256 * 3].copy_from_slice(&[19, 117, 221]);
        sprite.extend_from_slice(&palette);
        for field in [0_u32, 0, 0, 3, 1] {
            sprite.extend_from_slice(&field.to_le_bytes());
        }
        sprite.extend_from_slice(&[0, 73, 255]);
        sprite
    }

    #[test]
    fn indexalpha_uses_pixel_indices_as_opacity_over_a_single_palette_color() {
        let sprite = sprite_with_indexed_pixels(SPR_INDEXALPHA);
        assert_eq!(
            parse_spr_frame(&sprite, 0).unwrap().rgba,
            [19, 117, 221, 0, 19, 117, 221, 73, 19, 117, 221, 255]
        );
    }

    #[test]
    fn transparent_key_contributes_no_light_even_with_a_colored_palette_entry() {
        for format in [0, SPR_ADDITIVE, 3] {
            let sprite = sprite_with_indexed_pixels(format);
            assert_eq!(
                parse_spr_frame(&sprite, 0).unwrap().rgba,
                [0, 0, 0, 255, 202, 108, 26, 255, 0, 0, 0, 0],
                "format {format}"
            );
        }
    }

    #[test]
    fn rejects_corrupt_sprite_headers() {
        assert!(read_spr_metadata(&FLAME_HEADER[..HEADER_LEN - 1]).is_err());
        for (offset, value) in [(0, b'X'), (4, 1), (28, 0), (31, 0xff)] {
            let mut header = FLAME_HEADER;
            header[offset] = value;
            assert!(read_spr_metadata(&header[..]).is_err());
        }
    }

    /// `cursor.spr` under `$GOLD_GAMEDIR`; `None` when the env var is unset.
    fn cursor_path() -> Option<std::path::PathBuf> {
        Some(std::path::Path::new(&std::env::var("GOLD_GAMEDIR").ok()?).join("sprites/cursor.spr"))
    }

    #[test]
    fn parses_cursor_sprite() {
        let Some(path) = cursor_path() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        let data = std::fs::read(&path).expect("cursor.spr exists");
        let f = parse_spr_frame(&data, 0).expect("frame 0 parses");
        assert_eq!((f.width, f.height), (256, 256));
        assert_eq!(f.rgba.len(), 256 * 256 * 4);
    }

    #[test]
    fn frame_out_of_range_fails() {
        let Some(path) = cursor_path() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        let data = std::fs::read(&path).expect("cursor.spr exists");
        assert!(parse_spr_frame(&data, 1).is_err());
    }
}
