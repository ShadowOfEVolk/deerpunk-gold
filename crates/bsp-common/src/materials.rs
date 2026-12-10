//! GoldSource `sound/materials.txt` — texture base name → footstep surface
//! id. Port of the legacy `init_texture_types` / `strip_texture_prefix` /
//! `find_texture_type` (legacy player-move), trimmed to what the
//! footstep feature needs.
//!
//! File format: `//` comment lines, then one record per line
//! `<material char> <texture base name>` (single spaces, no internal
//! whitespace in the name). Only the first 12 characters of a texture name
//! are significant (GoldSrc `CBTEXTURENAMEMAX - 1`), at most 512 records
//! (`CTEXTURESMAX`), lookup is case-insensitive and falls back to concrete.

use std::path::Path;

/// Significant length of a texture name (GoldSrc `CBTEXTURENAMEMAX - 1`).
const NAME_MAX: usize = 12;
/// Hard cap on tagged textures (GoldSrc `CTEXTURESMAX`).
const RECORDS_MAX: usize = 512;

/// Footstep surface ids — the FMOD `footstep` event's `surface` parameter
/// (legacy `pmove_sfx` enum).
pub const SURFACE_CONCRETE: u8 = 0;
pub const SURFACE_DIRT: u8 = 1;
pub const SURFACE_CARPET: u8 = 2;
pub const SURFACE_WOOD: u8 = 3;
pub const SURFACE_METAL: u8 = 4;

/// Surface id → human-readable name (log lines).
pub fn surface_name(id: u8) -> &'static str {
    match id {
        SURFACE_DIRT => "dirt",
        SURFACE_CARPET => "carpet",
        SURFACE_WOOD => "wood",
        SURFACE_METAL => "metal",
        _ => "concrete",
    }
}

/// Lowercased, truncated-to-12 texture name key: fixed buffer, so lookups
/// (a few per second) stay allocation-free.
type NameKey = ([u8; NAME_MAX], u8);

fn name_key(name: &[u8]) -> NameKey {
    let mut key = [0u8; NAME_MAX];
    let len = name.len().min(NAME_MAX);
    for (k, b) in key[..len].iter_mut().zip(&name[..len]) {
        *k = b.to_ascii_lowercase();
    }
    (key, len as u8)
}

/// `sound/materials.txt` records: texture name key → material char
/// (uppercased, as in the file).
#[derive(Default)]
pub struct SurfaceMaterials {
    records: Vec<(NameKey, u8)>,
}

impl SurfaceMaterials {
    /// Parse `<gamedir>/sound/materials.txt`. A missing/broken file is not an
    /// error for the caller flow — [`Self::load`] reports it and the game
    /// runs with the empty table (every surface resolves to concrete).
    pub fn load(gamedir: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(gamedir.join("sound/materials.txt"))
            .map_err(|e| format!("sound/materials.txt: {e}"))?;
        let mut records = Vec::with_capacity(64);
        for line in text.lines() {
            let line = line.trim_start();
            // `//` comments and blank lines.
            if line.is_empty() || line.starts_with("//") {
                continue;
            }
            let Some(ch) = line.chars().next() else {
                continue;
            };
            if !ch.is_ascii_alphabetic() {
                continue;
            }
            let name = line[ch.len_utf8()..].trim();
            // Legacy rule: the name must be one bare token.
            if name.is_empty() || name.bytes().any(|b| b.is_ascii_whitespace()) {
                continue;
            }
            if records.len() >= RECORDS_MAX {
                break;
            }
            records.push((name_key(name.as_bytes()), ch.to_ascii_uppercase() as u8));
        }
        Ok(Self { records })
    }

    /// Number of parsed records (the map-load log line).
    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    /// Footstep surface id of a BSP miptex name: animation/transparent
    /// prefixes stripped, 12 significant chars, case-insensitive lookup;
    /// unknown names default to concrete.
    pub fn surface_id(&self, texture_name: &str) -> u8 {
        self.material_char(texture_name)
            .map_or(SURFACE_CONCRETE, |ch| match ch {
                b'D' => SURFACE_DIRT,
                b'R' => SURFACE_CARPET,
                b'W' => SURFACE_WOOD,
                b'M' => SURFACE_METAL,
                _ => SURFACE_CONCRETE,
            })
    }

    /// Ambient-sound surface id of a BSP miptex name for the FMOD
    /// `ambient` event, which authors `surface` variants 0/1/3/4 only.
    /// Port of the legacy `texture_ambient_surface` Lua binding
    /// (`texture_type_from_name` + `texture_type_to_ambient_sound_group` +
    /// `texture_type_to_surface_id`): a lookup miss defaults to wood
    /// (legacy `unwrap_or(CHAR_TEX_WOOD)`), every tagged type with an
    /// ambient group keeps its surface id (D/W/M) or lands on concrete
    /// (C/V/G/T/S/P/Y/F); carpet and unsupported explicit types have no
    /// authored variant → `None`.
    pub fn ambient_surface_id(&self, texture_name: &str) -> Option<u8> {
        let ch = self.material_char(texture_name).unwrap_or(b'W');
        match ch {
            b'D' => Some(SURFACE_DIRT),
            b'W' => Some(SURFACE_WOOD),
            b'M' => Some(SURFACE_METAL),
            // These tag concrete in `texture_type_to_surface_id`, and all
            // have authored ambient groups.
            b'C' | b'V' | b'G' | b'T' | b'S' | b'P' | b'Y' | b'F' => Some(SURFACE_CONCRETE),
            // R (carpet → surface 2) is not authored in the event; any
            // other explicit type has no ambient group at all.
            _ => None,
        }
    }

    /// Material char for a texture name (`None` = untagged). Port of the
    /// legacy `strip_texture_prefix` + binary search.
    fn material_char(&self, texture_name: &str) -> Option<u8> {
        let mut name = texture_name.as_bytes();
        // Animated textures: `+N`/`-N` frame prefix (one byte digit).
        if matches!(name.first(), Some(b'-' | b'+') if name.len() >= 2) {
            name = &name[2..];
        }
        // Transparent (`{`), water (`!`), scrolling (`~`), padded (` `).
        if matches!(name.first(), Some(b'{' | b'!' | b'~' | b' ')) {
            name = &name[1..];
        }
        let key = name_key(name);
        self.records
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, ch)| *ch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_stripping() {
        let mats = SurfaceMaterials {
            records: vec![
                (name_key(b"GRID"), b'M'),
                (name_key(b"FENCE"), b'T'),
                (name_key(b"WATER1"), b'!'),
                (name_key(b"SCROLL"), b'~'),
                (name_key(b"BUTTON"), b'M'),
            ],
        };
        // Animation frames (`+N`/`-N`) and the single-char prefixes.
        assert_eq!(mats.material_char("+0BUTTON"), Some(b'M'));
        assert_eq!(mats.material_char("-1BUTTON"), Some(b'M'));
        assert_eq!(mats.material_char("{FENCE"), Some(b'T'));
        assert_eq!(mats.material_char("!WATER1"), Some(b'!'));
        assert_eq!(mats.material_char("~SCROLL"), Some(b'~'));
        // Stacked: animation frame, then the transparent mark.
        assert_eq!(mats.material_char("+2{FENCE"), Some(b'T'));
        assert_eq!(mats.material_char("GRID"), Some(b'M'));
        assert_eq!(mats.material_char("unknown"), None);
    }

    #[test]
    fn twelve_chars_are_significant() {
        // Both share the first 12 chars; the 13th must not differentiate.
        let a = "BREAKABLEWALL";
        let b = "BREAKABLEWALS";
        assert_eq!(&a[..NAME_MAX], &b[..NAME_MAX]);
        let mats = SurfaceMaterials {
            records: vec![(name_key(a.as_bytes()), b'W')],
        };
        assert_eq!(mats.material_char(a), Some(b'W'));
        assert_eq!(mats.material_char(b), Some(b'W'));
    }

    #[test]
    fn case_insensitive_lookup() {
        let mats = SurfaceMaterials {
            records: vec![(name_key(b"MetalWhite"), b'M')],
        };
        assert_eq!(mats.surface_id("METALWHITE"), SURFACE_METAL);
        assert_eq!(mats.surface_id("metalwhite"), SURFACE_METAL);
        assert_eq!(mats.surface_id("MetalWhite"), SURFACE_METAL);
    }

    #[test]
    fn defaults_to_concrete() {
        let mats = SurfaceMaterials::default();
        assert_eq!(mats.record_count(), 0);
        assert_eq!(mats.surface_id("ANYTHING"), SURFACE_CONCRETE);
        let loaded = SurfaceMaterials {
            records: vec![(name_key(b"DIRT"), b'D')],
        };
        assert_eq!(loaded.surface_id("DIRT"), SURFACE_DIRT);
        assert_eq!(loaded.surface_id("CARPET_X"), SURFACE_CONCRETE);
    }

    #[test]
    fn char_to_surface_map() {
        let mats = SurfaceMaterials {
            records: [
                (name_key(b"DIRT"), b'D'),
                (name_key(b"CARPET_LOUNG"), b'R'),
                (name_key(b"FLOOR01"), b'W'),
                (name_key(b"GRID"), b'M'),
                (name_key(b"CONCRETE"), b'C'),
            ]
            .into_iter()
            .collect(),
        };
        assert_eq!(mats.surface_id("DIRT"), SURFACE_DIRT);
        assert_eq!(mats.surface_id("CARPET_LOUNG"), SURFACE_CARPET);
        assert_eq!(mats.surface_id("FLOOR01"), SURFACE_WOOD);
        assert_eq!(mats.surface_id("GRID"), SURFACE_METAL);
        // Untagged material char → concrete.
        assert_eq!(mats.surface_id("CONCRETE"), SURFACE_CONCRETE);
    }

    #[test]
    fn ambient_surface_ids() {
        let mats = SurfaceMaterials {
            records: [
                (name_key(b"DIRT"), b'D'),
                (name_key(b"WOOD01"), b'W'),
                (name_key(b"GRID"), b'M'),
                (name_key(b"CARPET_LOUNG"), b'R'),
                (name_key(b"TILE01"), b'T'),
                (name_key(b"GLASS01"), b'Y'),
            ]
            .into_iter()
            .collect(),
        };
        // Directly authored variants.
        assert_eq!(mats.ambient_surface_id("DIRT"), Some(SURFACE_DIRT));
        assert_eq!(mats.ambient_surface_id("WOOD01"), Some(SURFACE_WOOD));
        assert_eq!(mats.ambient_surface_id("GRID"), Some(SURFACE_METAL));
        // Tagged types with an ambient group, concrete in the event.
        assert_eq!(mats.ambient_surface_id("TILE01"), Some(SURFACE_CONCRETE));
        assert_eq!(mats.ambient_surface_id("GLASS01"), Some(SURFACE_CONCRETE));
        // Carpet (surface 2) is not authored in the event.
        assert_eq!(mats.ambient_surface_id("CARPET_LOUNG"), None);
        // Legacy lookup-miss default: wood, not concrete.
        assert_eq!(
            mats.ambient_surface_id("NO_SUCH_TEXTURE"),
            Some(SURFACE_WOOD)
        );
    }

    #[test]
    fn load_real_materials_file() {
        let Some(gamedir) = std::env::var("GOLD_GAMEDIR").ok() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        let gamedir = std::path::PathBuf::from(gamedir);
        let file = gamedir.join("sound/materials.txt");
        if !file.is_file() {
            eprintln!("skipping: {} absent", file.display());
            return;
        }
        let mats = SurfaceMaterials::load(&gamedir).expect("parse");
        assert!(mats.record_count() > 0, "the shipped file tags textures");
        assert_eq!(mats.surface_id("FLOOR01"), SURFACE_WOOD);
        assert_eq!(mats.surface_id("CARPET_LOUNG"), SURFACE_CARPET);
        assert_eq!(mats.surface_id("NO_SUCH_TEXTURE"), SURFACE_CONCRETE);
    }
}
