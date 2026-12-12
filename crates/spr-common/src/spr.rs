//! GoldSrc/Xash sprite (`.spr`, `dsprite_hl_t`) → RGBA texture.
//!
//! 40-byte header: `ident "IDSP"`, `version = 2`, `type`, `texFormat`,
//! `boundingradius (f32)`, `bounds[2]`, `numframes`, `facetype`, `synctype`;
//! then the palette: `u16 count` + RGB×count; then the frames: `u32 group`
//! (0 = single frame, otherwise grouped animation — unsupported), for a single
//! frame: `[f32; 2] origin` + `u16 w`, `u16 h`, indexed pixels (`u8` w*h,
//! 255 = transparent).
//!
//! Sprite sheets: one file holds several frames. The loader serves the whole
//! frame as a texture; the renderer selects a canvas region through
//! `Sprite3D.uv_rect` (content picks the region coordinates, pixels are never
//! cropped).

const IDENT: &[u8; 4] = b"IDSP";
const VERSION: u32 = 2;
/// Palette index that is fully transparent.
const TRANSPARENT_INDEX: u8 = 255;

/// One `.spr` frame, whole (no cropping).
pub struct SprFrame {
    /// Frame RGBA pixels, row-major, `width * height * 4`.
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Sprite offset from the center (pixels, HL convention).
    pub origin: [i32; 2],
}

/// Number of frames in a `.spr` (`numframes`, header offset 28). Grouped
/// frames count as one group each. Cheap: header only, no frame decode.
pub fn spr_frame_count(data: &[u8]) -> Result<usize, String> {
    if data.len() < 40 {
        return Err(format!("file too small for dsprite header: {}", data.len()));
    }
    if &data[0..4] != IDENT {
        return Err(format!(
            "bad ident {:?} (expected \"IDSP\")",
            String::from_utf8_lossy(&data[0..4])
        ));
    }
    Ok(u32::from_le_bytes(data[28..32].try_into().unwrap()) as usize)
}

/// Read frame `frame` of a `.spr`. Grouped frames (`group != 0`) and unknown
/// versions are unsupported — an error.
pub fn parse_spr_frame(data: &[u8], frame: usize) -> Result<SprFrame, String> {
    if data.len() < 40 {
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
    // texFormat@12, boundingradius@16, bounds@20..28, numframes@28, facetype@32,
    // synctype@36, palette offset 40.
    let numframes = u32::from_le_bytes(data[28..32].try_into().unwrap()) as usize;
    if frame >= numframes {
        return Err(format!(
            "frame {frame} out of range (numframes {numframes})"
        ));
    }

    // Palette: u16 count + RGB * count.
    let p = &mut &data[40..];
    let pal_count = u16::from_le_bytes(take(p, 2)?.try_into().unwrap()) as usize;
    let pal = take(p, pal_count * 3)?;

    // Walk frames up to the requested one: singles are decoded, groups skipped
    // (not needed yet).
    let mut cur = 0usize;
    while cur <= frame {
        let group = u32::from_le_bytes(take(p, 4)?.try_into().unwrap());
        if group != 0 {
            return Err("grouped sprite frames are not supported".into());
        }
        // FRAME_SINGLE: origin [i32; 2], w, h (u32), pixels.
        let origin = [
            i32::from_le_bytes(take(p, 4)?.try_into().unwrap()),
            i32::from_le_bytes(take(p, 4)?.try_into().unwrap()),
        ];
        let w = u32::from_le_bytes(take(p, 4)?.try_into().unwrap());
        let h = u32::from_le_bytes(take(p, 4)?.try_into().unwrap());
        let idx = take(p, (w * h) as usize)?;
        if cur == frame {
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            for &i in idx {
                let (r, g, b) = (
                    pal[i as usize * 3],
                    pal[i as usize * 3 + 1],
                    pal[i as usize * 3 + 2],
                );
                let a = if i == TRANSPARENT_INDEX { 0 } else { 255 };
                rgba.extend_from_slice(&[r, g, b, a]);
            }
            return Ok(SprFrame {
                rgba,
                width: w,
                height: h,
                origin,
            });
        }
        cur += 1;
    }
    unreachable!()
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
