//! WAD3 (GoldSrc) texture container: MIPTEX entries → RGBA8 pixels.
//!
//! Layout (all little-endian):
//! - header: magic `"WAD3"`, `numlumps: u32`, `dirofs: u32` (12 bytes);
//! - directory entry (32 bytes): `filepos u32, disksize u32, size u32,
//!   type u8, compression u8, pad u16, name[16]`;
//! - MIPTEX entry (type `0x43` `'C'`) at `filepos`: `name[16], width u32,
//!   height u32, offsets[4] u32` (relative to entry start), mip0..mip3 data,
//!   2-byte pad, 256×3-byte RGB palette at the end of the entry
//!   (palette starts at `offsets[3] + mip3_size + 2`).
//!
//! Texture lookup is case-insensitive (wad names are usually lowercase,
//! BSP names mixed-case). Names starting with `'{'` are masked: palette
//! index 255 is transparent (alpha 0).

use std::collections::HashMap;
use std::path::Path;

/// One decoded MIPTEX texture: mip0 pixels expanded through the palette.
#[derive(Clone)]
pub struct WadTexture {
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` RGBA8 bytes.
    pub rgba: Vec<u8>,
}

/// A parsed WAD3 file; textures keyed by lowercase name.
pub struct WadFile {
    textures: HashMap<String, WadTexture>,
    /// Palette of the first decoded entry — fallback for BSP-embedded
    /// textures whose name is absent from this wad (GoldSrc stores pixel
    /// data in the BSP but the palette only in wads).
    pub fallback_palette: Option<Vec<[u8; 3]>>,
}

const WAD_ENTRY_SIZE: usize = 32;
const MIPTEX_TYPE: u8 = 0x43;

impl WadFile {
    pub fn load(path: &Path) -> Result<WadFile, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        WadFile::from_bytes(&data).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_bytes(data: &[u8]) -> Result<WadFile, String> {
        if data.len() < 12 || &data[0..4] != b"WAD3" {
            return Err("not a WAD3 file".into());
        }
        let numlumps = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let dirofs = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;

        let mut wad = WadFile {
            textures: HashMap::new(),
            fallback_palette: None,
        };
        for i in 0..numlumps {
            let dir = dirofs
                .checked_add(i.checked_mul(WAD_ENTRY_SIZE).ok_or("wad dir overflow")?)
                .ok_or("wad dir overflow")?;
            let Some(e) = data.get(dir..dir + WAD_ENTRY_SIZE) else {
                return Err(format!("wad dir entry {i} out of range"));
            };
            if e[12] != MIPTEX_TYPE {
                continue; // only miptex lumps (type 'C') carry color data
            }
            if e[13] != 0 {
                log::warn!(
                    "[gold-bsp] wad entry '{}' compressed, skipped",
                    cstr(&e[16..32])
                );
                continue;
            }
            let filepos = u32::from_le_bytes(e[0..4].try_into().unwrap()) as usize;
            let name = cstr(&e[16..32]);
            match decode_miptex(data, filepos, &name, wad.fallback_palette.as_ref()) {
                Ok(tex) => {
                    if wad.fallback_palette.is_none() {
                        wad.fallback_palette = decode_palette(data, filepos);
                    }
                    wad.textures.insert(tex.name.to_ascii_lowercase(), tex);
                }
                Err(e) => log::warn!("[gold-bsp] wad miptex '{name}': {e}"),
            }
        }
        Ok(wad)
    }

    /// Case-insensitive lookup (wad names are typically lowercase, BSP
    /// names mixed-case).
    pub fn get(&self, name: &str) -> Option<&WadTexture> {
        self.textures.get(&name.to_ascii_lowercase())
    }

    pub fn len(&self) -> usize {
        self.textures.len()
    }
}

/// NUL-terminated fixed-width name field → String.
fn cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
}

fn u32_at(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(d[off..off + 4].try_into().unwrap())
}

/// Palette offset inside a MIPTEX entry: after mip3 data (`offsets[3] +
/// (w/8)*(h/8)`) plus a 2-byte pad.
fn palette_offset(entry: &[u8]) -> Option<usize> {
    let w = u32_at(entry, 16) as usize;
    let h = u32_at(entry, 20) as usize;
    let ofs3 = u32_at(entry, 36) as usize;
    let mip3 = (w / 8) * (h / 8);
    Some(ofs3.checked_add(mip3)?.checked_add(2)?)
}

fn decode_palette(data: &[u8], filepos: usize) -> Option<Vec<[u8; 3]>> {
    let entry = data.get(filepos..filepos + 40)?;
    let pal = palette_offset(entry)?;
    let bytes = data.get(filepos + pal..filepos + pal + 768)?;
    Some(bytes.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

/// Decode one MIPTEX entry's mip0 through its palette into RGBA8.
fn decode_miptex(
    data: &[u8],
    filepos: usize,
    fallback_name: &str,
    fallback_palette: Option<&Vec<[u8; 3]>>,
) -> Result<WadTexture, String> {
    let Some(entry) = data.get(filepos..filepos + 40) else {
        return Err("entry out of range".into());
    };
    let name = cstr(&entry[0..16]);
    let name = if name.is_empty() {
        fallback_name
    } else {
        &name
    };
    let w = u32_at(entry, 16);
    let h = u32_at(entry, 20);
    if w == 0 || h == 0 || w > 4096 || h > 4096 {
        return Err(format!("bad dimensions {w}x{h}"));
    }
    let ofs0 = u32_at(entry, 24) as usize;
    let Some(pixels) = data.get(filepos + ofs0..filepos + ofs0 + (w as usize) * (h as usize))
    else {
        return Err("mip0 data out of range".into());
    };
    let palette = decode_palette(data, filepos)
        .or_else(|| fallback_palette.cloned())
        // No palette anywhere: grayscale ramp keeps the texture readable.
        .unwrap_or_else(|| (0..256u32).map(|i| [i as u8; 3]).collect());

    // Binary alpha: a `{`-masked texture's palette index 255 is the cutout
    // color. It decodes to fully transparent with RGB zeroed — index 255 is
    // the blue chroma key in classic palettes, and keeping its RGB would
    // bleed into unweighted-averaged mip levels as blue fringes.
    // Premultiplied-alpha convention, keeps filtered edges clean; every
    // other texel stays opaque with its palette RGB.
    let masked = name.starts_with('{');
    let mut rgba = Vec::with_capacity(pixels.len() * 4);
    for &idx in pixels {
        if masked && idx == 255 {
            rgba.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let c = palette[idx as usize];
            rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
    }
    Ok(WadTexture {
        name: name.to_owned(),
        width: w,
        height: h,
        rgba,
    })
}

/// Decode a BSP miptex entry (LUMP_TEXTURES slice at `ofs`) that embeds its
/// pixel data (`offsets[0] > 0`). The palette comes from the wads (BSP30
/// never stores one); falls back to grayscale if unresolved.
pub fn decode_bsp_miptex(
    tex: &[u8],
    ofs: usize,
    palette: Option<&Vec<[u8; 3]>>,
) -> Result<WadTexture, String> {
    let Some(entry) = tex.get(ofs..ofs + 40) else {
        return Err("miptex entry out of range".into());
    };
    let name = cstr(&entry[0..16]);
    let ofs0 = u32_at(entry, 24) as usize;
    if ofs0 == 0 {
        return Err("no embedded pixel data (external texture)".into());
    }
    // The pixel block lives inside the same lump; palette is supplied.
    let w = u32_at(entry, 16);
    let h = u32_at(entry, 20);
    if w == 0 || h == 0 || w > 4096 || h > 4096 {
        return Err(format!("bad dimensions {w}x{h}"));
    }
    let Some(pixels) = tex.get(ofs + ofs0..ofs + ofs0 + (w as usize) * (h as usize)) else {
        return Err("mip0 data out of range".into());
    };
    let palette = palette
        .cloned()
        .unwrap_or_else(|| (0..256u32).map(|i| [i as u8; 3]).collect());
    let masked = name.starts_with('{');
    let mut rgba = Vec::with_capacity(pixels.len() * 4);
    for &idx in pixels {
        // Same premultiplied convention as the WAD path above: zero the RGB
        // of the chroma texel so mip averaging cannot bleed it.
        if masked && idx == 255 {
            rgba.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let c = palette[idx as usize];
            rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
    }
    Ok(WadTexture {
        name,
        width: w,
        height: h,
        rgba,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `.wad` under `$GOLD_GAMEDIR` that carries the fixture texture;
    /// `None` when the env var is unset or no such wad exists.
    fn gamedir_wad() -> Option<WadFile> {
        let gamedir = std::env::var("GOLD_GAMEDIR").ok()?;
        std::fs::read_dir(gamedir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("wad")))
            .find_map(|p| WadFile::load(&p).ok().filter(|w| w.get("wall01").is_some()))
    }

    #[test]
    fn parse_fixture_wad() {
        let Some(wad) = gamedir_wad() else {
            eprintln!("skipping: GOLD_GAMEDIR unset or no fixture wad");
            return;
        };
        assert!(
            wad.len() >= 50,
            "expected ~52 miptex entries, got {}",
            wad.len()
        );
        let wall = wad.get("wall01").expect("wall01 present");
        assert_eq!((wall.width, wall.height), (128, 128));
        assert_eq!(wall.rgba.len(), (wall.width * wall.height * 4) as usize);
        // Case-insensitive lookup matches the BSP's mixed-case names.
        assert!(wad.get("WALL01").is_some());
        // Palette fallback was captured.
        assert!(wad.fallback_palette.is_some());
    }
}
