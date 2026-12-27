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

    /// GoldSrc decal WADs can store coverage in the index and ink in palette slot 255.
    pub fn load_decals(path: &Path) -> Result<WadFile, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&data, true).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_bytes(data: &[u8]) -> Result<WadFile, String> {
        Self::parse(data, false)
    }

    fn parse(data: &[u8], decals: bool) -> Result<WadFile, String> {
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
            match decode_miptex(data, filepos, &name, wad.fallback_palette.as_ref(), decals) {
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

    /// Lowercase names of successfully decoded textures.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.textures.keys().map(String::as_str)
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
    decals: bool,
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
    // Decal editors can write ascending, inverted or quantized preview
    // ramps. Only a blue key in slot 255 selects regular masked colour.
    let coverage = decals && palette[255] != [0, 0, 255];
    let mut rgba = Vec::with_capacity(pixels.len() * 4);
    for &idx in pixels {
        if coverage {
            rgba.extend_from_slice(&palette[255]);
            rgba.push(idx);
        } else if masked && idx == 255 {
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

/// Palette embedded in a BSP miptex entry (BSP30 MIPTEX = the WAD3 MIPTEX
/// layout + its own 2-byte count and 256×RGB palette). `None` when the
/// entry carries none (or the count is not 256), so palette-less BSPs keep
/// the wad/grayscale fallback instead of reading the next entry's bytes.
fn bsp_entry_palette(tex: &[u8], ofs: usize) -> Option<Vec<[u8; 3]>> {
    let pal = palette_offset(tex.get(ofs..ofs + 40)?)?;
    let count = u16::from_le_bytes(tex.get(ofs + pal - 2..ofs + pal)?.try_into().ok()?);
    (count == 256).then(|| decode_palette(tex, ofs)).flatten()
}

/// Decode a BSP miptex entry (LUMP_TEXTURES slice at `ofs`, the entry's own
/// directory offset) that embeds its pixel data (`offsets[0] > 0`). The
/// entry's embedded palette wins; the wad-supplied one is the fallback, and
/// grayscale the last resort.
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
    // The pixel block lives inside the same lump.
    let w = u32_at(entry, 16);
    let h = u32_at(entry, 20);
    if w == 0 || h == 0 || w > 4096 || h > 4096 {
        return Err(format!("bad dimensions {w}x{h}"));
    }
    let Some(pixels) = tex.get(ofs + ofs0..ofs + ofs0 + (w as usize) * (h as usize)) else {
        return Err("mip0 data out of range".into());
    };
    let palette = bsp_entry_palette(tex, ofs)
        .or_else(|| palette.cloned())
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

    /// Synthetic BSP30 LUMP_TEXTURES: `colors.len()` embedded 8×8 entries
    /// (mip0 = palette index `entry_index + 1`, palette index 0 black) plus
    /// one external (name-only) entry. Returns (lump, embedded offsets).
    fn embedded_lump(colors: &[[u8; 3]]) -> (Vec<u8>, Vec<usize>) {
        const ENTRY: usize = 40 + 64 + 16 + 4 + 1 + 2 + 768; // mip3 = 1
        let n = colors.len();
        let dir = 4 + (n + 1) * 4;
        let mut lump = vec![0u8; dir + n * ENTRY + 40];
        lump[0..4].copy_from_slice(&((n + 1) as i32).to_le_bytes());
        let mut offs = Vec::with_capacity(n);
        for (i, c) in colors.iter().enumerate() {
            let o = dir + i * ENTRY;
            offs.push(o);
            lump[4 + i * 4..8 + i * 4].copy_from_slice(&(o as i32).to_le_bytes());
            let name = format!("T{i}");
            lump[o..o + name.len()].copy_from_slice(name.as_bytes());
            lump[o + 16..o + 20].copy_from_slice(&8u32.to_le_bytes());
            lump[o + 20..o + 24].copy_from_slice(&8u32.to_le_bytes());
            for (k, v) in [40u32, 104, 120, 124].into_iter().enumerate() {
                lump[o + 24 + k * 4..o + 28 + k * 4].copy_from_slice(&v.to_le_bytes());
            }
            lump[o + 40..o + 104].fill(i as u8 + 1); // mip0 indices
            lump[o + 125..o + 127].copy_from_slice(&256u16.to_le_bytes());
            let pal = o + 127;
            lump[pal + (i + 1) * 3..pal + (i + 2) * 3].copy_from_slice(c);
        }
        // Last directory slot: external (offsets[0] == 0), name-only.
        let ext = dir + n * ENTRY;
        lump[4 + n * 4..8 + n * 4].copy_from_slice(&(ext as i32).to_le_bytes());
        lump[ext..ext + 8].copy_from_slice(b"EXTERNAL");
        (lump, offs)
    }

    #[test]
    fn decal_ramp_uses_last_colour_and_index_coverage_only_for_decals() {
        let (mut data, offsets) = embedded_lump(&[[0; 3]]);
        let o = offsets[0];
        data[o] = b'{';
        data[o + 40..o + 43].copy_from_slice(&[0, 128, 255]);
        let pal = o + 127;
        for i in 0..255 {
            data[pal + i * 3..pal + i * 3 + 3].fill(i as u8);
        }
        data[pal + 765..pal + 768].copy_from_slice(&[97, 0, 0]);
        let decal = decode_miptex(&data, o, "", None, true).unwrap();
        assert_eq!(
            &decal.rgba[..12],
            &[97, 0, 0, 0, 97, 0, 0, 128, 97, 0, 0, 255]
        );
        let wall = decode_miptex(&data, o, "", None, false).unwrap();
        assert_eq!(&wall.rgba[..4], &[0, 0, 0, 255]);
        assert_eq!(&wall.rgba[8..12], &[0; 4]);
        for i in 0..255 {
            data[pal + i * 3..pal + i * 3 + 3].fill(255 - i as u8);
        }
        let inverted = decode_miptex(&data, o, "", None, true).unwrap();
        assert_eq!(inverted.rgba, decal.rgba);
        data[pal + 765..pal + 768].copy_from_slice(&[0, 0, 255]);
        let keyed = decode_miptex(&data, o, "", None, true).unwrap();
        assert_eq!(&keyed.rgba[..4], &[255; 4]);
        assert_eq!(&keyed.rgba[8..12], &[0; 4]);
    }

    #[test]
    fn bsp_embedded_entries_use_own_offset_and_palette() {
        let colors = [[10, 20, 30], [200, 100, 50], [1, 2, 3]];
        let (lump, offs) = embedded_lump(&colors);
        let entries = crate::miptex::parse_miptex_entries(&lump);
        assert_eq!(entries.len(), colors.len() + 1);
        for (i, c) in colors.iter().enumerate() {
            let e = entries[i].as_ref().expect("embedded entry");
            assert_eq!(e.embedded_ofs, Some(offs[i]), "directory offset, not mip0");
            // Decoding each entry by its own offset yields that entry's own
            // palette color at every texel — distinct entries, distinct data.
            let t = decode_bsp_miptex(&lump, offs[i], None).expect("decode");
            assert_eq!((t.width, t.height), (8, 8));
            assert!(t.rgba.chunks_exact(4).all(|p| p == [c[0], c[1], c[2], 255]));
        }
        assert_eq!(
            entries[colors.len()].as_ref().unwrap().embedded_ofs,
            None,
            "offsets[0] == 0 is external"
        );
    }

    #[test]
    fn bsp_entry_without_palette_uses_fallback() {
        let (mut lump, offs) = embedded_lump(&[[9, 8, 7]]);
        lump[offs[0] + 125..offs[0] + 127].copy_from_slice(&0u16.to_le_bytes());
        let fallback: Vec<[u8; 3]> = (0..256).map(|_| [77, 88, 99]).collect();
        let t = decode_bsp_miptex(&lump, offs[0], Some(&fallback)).expect("decode");
        assert!(t.rgba.chunks_exact(4).all(|p| p == [77, 88, 99, 255]));
    }
}
