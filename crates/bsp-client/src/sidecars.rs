//! PrimeXT-style optional per-miptex texture sidecars, resolved once per map
//! load and cached in a plain struct the caller owns (no per-draw filesystem
//! access). Convention: `textures/<lowercase miptex><suffix>.ktx2` (or
//! `.png`), with the KTX2 sibling preferred when both exist.

use std::collections::HashMap;
use std::path::Path;

/// Sidecar textures found for one miptex: `file://` URIs the material props
/// reference, or `None` where the map has no sidecar (the shader's declared
/// default textures stand in).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SidecarSet {
    /// `_DataMap0` (normal, linear), `_DataMap1` (height, linear),
    /// `_DataMap2` (PBR, linear).
    pub data_maps: [Option<String>; 3],
    /// `_EmissionMap` (luma, sRGB).
    pub emission: Option<String>,
    /// `_SurfaceMaps` bitmask: 1 = `_norm`, 2 = `_hmap`, 4 = `_pbr`/`_gloss`,
    /// 8 = `_luma`.
    pub mask: u32,
}

/// Slot index + `_SurfaceMaps` bit per sidecar suffix. `_gloss` maps to the
/// same PBR slot as `_pbr` (same channel layout) and only applies when no
/// `_pbr` file exists.
const SUFFIXES: [(&str, usize, u32); 5] = [
    ("_norm", 0, 1),
    ("_hmap", 1, 2),
    ("_pbr", 2, 4),
    ("_gloss", 2, 4),
    ("_luma", 3, 8),
];
/// Extensions tried in order per suffix (KTX2 first).
const SUFFIX_EXTS: [&str; 2] = ["ktx2", "png"];

/// Per-map sidecar index: normalized miptex name → found sidecars. Absence
/// is normal content state, never an error.
#[derive(Debug, Clone, Default)]
pub struct SidecarIndex {
    entries: HashMap<String, SidecarSet>,
}

impl SidecarIndex {
    /// Scan `textures_dir` (gamedir-relative, e.g. `textures`) once for the
    /// given brush group texture names. Missing dir or missing files are
    /// silent; every probe is a load-time stat.
    pub fn scan(textures_dir: &Path, names: impl IntoIterator<Item = impl AsRef<str>>) -> Self {
        let mut entries = HashMap::new();
        for name in names {
            let Some(key) = normalize(name.as_ref()) else {
                continue;
            };
            // One stat round per distinct miptex; absent sidecars cache as an
            // empty set so later lookups never touch the filesystem.
            entries
                .entry(key.clone())
                .or_insert_with(|| scan_one(textures_dir, &key).unwrap_or_default());
        }
        Self { entries }
    }

    /// Set for a brush group texture name. The loader's `<name>:missing`
    /// fallback fragment and any path separator never resolve (the miptex
    /// was absent from the WADs / the name is not a file name). Names are
    /// matched against the lowercase-at-insert keys; already-lowercase
    /// names (the common case) look up without allocating.
    pub fn get(&self, texture: &str) -> Option<&SidecarSet> {
        if texture.is_empty() || texture.contains([':', '/', '\\']) {
            return None;
        }
        if texture.bytes().any(|b| b.is_ascii_uppercase()) {
            self.entries.get(&texture.to_ascii_lowercase())
        } else {
            self.entries.get(texture)
        }
    }
}

/// Lowercased miptex cache key; `None` for names that can never have a
/// sidecar (fallback fragments, separators, empty). GoldSrc special prefix
/// chars (`{`, `!`, `~`) stay: the files are named after the full name.
fn normalize(texture: &str) -> Option<String> {
    if texture.is_empty() || texture.contains([':', '/', '\\']) {
        return None;
    }
    Some(texture.to_ascii_lowercase())
}

fn scan_one(textures_dir: &Path, base: &str) -> Option<SidecarSet> {
    let mut uri_base = String::from("file://");
    uri_base.push_str(textures_dir.to_string_lossy().trim_end_matches('/'));
    uri_base.push('/');
    let mut set = SidecarSet::default();
    for (suffix, slot, bit) in SUFFIXES {
        // KTX2 preferred over the PNG sibling of the same slot.
        let path = SUFFIX_EXTS
            .iter()
            .map(|ext| textures_dir.join(format!("{base}{suffix}.{ext}")))
            .find(|path| path.is_file());
        let Some(path) = path else { continue };
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let uri = format!("{uri_base}{name}");
        if slot == 3 {
            set.emission = Some(uri);
        } else {
            // `_pbr` wins over `_gloss` for the shared PBR slot.
            if set.data_maps[slot].is_none() {
                set.data_maps[slot] = Some(uri);
            }
        }
        set.mask |= bit;
    }
    (set.mask != 0).then_some(set)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gold-sidecars-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn finds_ktx2_over_png_and_gloss_over_pbr() {
        let dir = temp_dir("ktx2");
        std::fs::write(dir.join("wall01_norm.png"), b"n").unwrap();
        std::fs::write(dir.join("wall01_norm.ktx2"), b"n").unwrap();
        std::fs::write(dir.join("wall01_pbr.ktx2"), b"p").unwrap();
        std::fs::write(dir.join("wall01_luma.png"), b"l").unwrap();
        let idx = SidecarIndex::scan(&dir, ["wall01"]);
        let set = idx.get("wall01").unwrap();
        assert_eq!(set.mask, 1 | 4 | 8);
        assert!(set.data_maps[0].as_deref().unwrap().ends_with("wall01_norm.ktx2"));
        assert!(set.data_maps[2].as_deref().unwrap().ends_with("wall01_pbr.ktx2"));
        assert!(set.emission.as_deref().unwrap().ends_with("wall01_luma.png"));
        // Fallback fragment and separators never resolve; an uppercase
        // variant of the same name hits the lowercase key.
        assert_eq!(idx.get("wall01:missing"), None);
        assert_eq!(idx.get("wall01/nope"), None);
        assert_eq!(idx.get("WALL01"), idx.get("wall01"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn absent_dir_and_files_are_cached_empty_sets() {
        // Missing dir and missing files are silent, cached as empty sets
        // (mask 0) — no repeated stats, no sidecar props emitted.
        let idx = SidecarIndex::scan(Path::new("textures/nope"), ["wall01"]);
        assert_eq!(idx.get("wall01").unwrap().mask, 0);
        let dir = temp_dir("empty");
        let idx = SidecarIndex::scan(&dir, ["wall01"]);
        assert_eq!(idx.get("wall01").unwrap().mask, 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn gloss_used_without_pbr() {
        let dir = temp_dir("gloss");
        std::fs::write(dir.join("{glass_gloss.png"), b"g").unwrap();
        let idx = SidecarIndex::scan(&dir, ["{glass"]);
        let set = idx.get("{glass").unwrap();
        assert_eq!(set.mask, 4);
        assert!(set.data_maps[2].as_deref().unwrap().ends_with("{glass_gloss.png"));
        let _ = std::fs::remove_dir_all(dir);
    }
}
