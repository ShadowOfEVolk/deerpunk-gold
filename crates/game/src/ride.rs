//! Shared by the two example gamelibs, not the format crates.
use deerpunk_engine_sdk::user_message;
use std::path::{Path, PathBuf};

#[user_message(custom, size = -1)]
pub struct RideSignal<'a>(pub &'a str);

impl<'a> RideSignal<'a> {
    fn encode(&self) -> &'a [u8] {
        self.0.as_bytes()
    }
    pub fn decode(bytes: &'a [u8]) -> Option<Self> {
        std::str::from_utf8(bytes).ok().map(Self)
    }
}

/// The map the session starts on (`+map` startup): set by the launcher.
pub fn initial_map() -> PathBuf {
    std::env::var_os("GOLD_BSP")
        .map(PathBuf::from)
        .expect("launch with gold")
}

/// Slot names come from the console or the wire, never accept a path.
pub fn save_path(slot: &str) -> Option<PathBuf> {
    if slot.is_empty()
        || slot.len() > 32
        || !slot
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return None;
    }
    let dir =
        std::env::var_os("GOLD_SAVE_DIR").map_or_else(|| PathBuf::from("saves"), PathBuf::from);
    Some(dir.join(format!("slot-{slot}.dps")))
}

/// One map next to `current`: names ride in the same maps folder, the
/// `.bsp` suffix is optional, paths and missing files are rejected.
fn sibling_map(current: &Path, name: &str) -> Result<PathBuf, String> {
    let name = name.strip_suffix(".bsp").unwrap_or(name);
    if name.is_empty()
        || name.contains(['/', '\\', ':', '#', '?', '"'])
        || matches!(name, "." | "..")
    {
        return Err(format!("invalid map name {name:?}"));
    }
    let path = current.with_file_name(format!("{name}.bsp"));
    if !path.is_file() {
        return Err(format!("missing map {}", path.display()));
    }
    Ok(path)
}

/// Changelevel target from the map in play.
pub fn next_map(current: &Path, name: &str) -> Result<PathBuf, String> {
    sibling_map(current, name)
}

/// Manually requested map (console `map`, menu, or a `server_start_map`
/// world name): the maps folder in play — `current`'s, or the launch map's
/// before a session exists. The launch stem resolves to the launch map.
pub fn manual_map(current: Option<&Path>, name: &str) -> Result<PathBuf, String> {
    sibling_map(&current.map_or_else(initial_map, PathBuf::from), name)
}

/// Manual `map` request carried by the `server_start_map` world name:
/// [`manual_map`] against `anchor` (the loaded session's map, or `None`
/// before one exists). Unusable or rejected names log a warning and return
/// `None`; the caller falls back to its launch/reload path.
///
/// # Safety
/// `name` must be the engine's world name, readable for `len` bytes during this call.
pub unsafe fn start_map_request(
    tag: &str,
    anchor: Option<&Path>,
    name: *const u8,
    len: usize,
) -> Option<PathBuf> {
    // SAFETY: the engine owns this slice for the duration of server_start_map.
    let bytes = if name.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(name, len) }
    };
    std::str::from_utf8(bytes)
        .ok()
        .filter(|n| !n.is_empty())
        .ok_or_else(|| "no world name".to_owned())
        .and_then(|n| manual_map(anchor, n))
        .map_err(|e| log::warn!("[{tag}] ignoring map request: {e}"))
        .ok()
}

pub fn model_path(root: &Path, name: &str) -> Option<PathBuf> {
    let path = Path::new(name);
    if !name.starts_with("models/")
        || !name.ends_with(".mdl")
        || name.contains([':', '\\'])
        || !path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
    {
        return None;
    }
    Some(root.join(path))
}
