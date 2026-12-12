//! `GoldSprite` — the GoldSrc sprite entity (`.spr`), sibling of
//! `gold_mdl_common::components::StudioModel`: a thin orchestrator with no
//! logic of its own.
//!
//! `model` is a NUL-terminated gamedir-relative path (`sprites/star.spr`);
//! replicated `cold`. The client path (`gold_spr_client`) turns the
//! component into an engine `Sprite3D` (`sprite://<name>#f<frame>`; the
//! loader lives in `gold_spr_common`); the engine does billboarding and mesh
//! materialization. Empty string = no sprite.
//! `frame` is the frame index of the sprite sheet (0 = first); changing the
//! frame changes the texture URI, and frame animation is gameplay (Lua)
//! writing the field.
//! By default the entity scale gives the quad's world size. Native sizing uses
//! the frame's pixel extents and pivot, with entity scale as a multiplier.

use deerpunk_engine_sdk::{game_component, PrefabFromValue};
use gold_mdl_common::components::MODEL_PATH_MAX;
use serde_json::Value;

#[game_component(both, prefab, layout, name = "GoldSprite")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GoldSprite {
    /// Gamedir-relative path to the `.spr`; empty = no sprite.
    #[layout(prefab, replicate(cold), save)]
    pub model: [u8; MODEL_PATH_MAX],
    /// Frame index in the `.spr` (sprite sheet); 0 = first.
    #[layout(prefab, replicate(cold), save)]
    pub frame: u32,
    /// Use GoldSrc frame geometry; the entity scale is units per pixel.
    #[layout(prefab, replicate(cold), save)]
    pub native_size: bool,
}

// `Default` cannot be derived for `[u8; 64]` — same as `StudioModel`.
impl Default for GoldSprite {
    fn default() -> Self {
        Self {
            model: [0; MODEL_PATH_MAX],
            frame: 0,
            native_size: false,
        }
    }
}

impl GoldSprite {
    /// Model at the given path (truncated to 63 bytes + NUL).
    pub fn from_name(name: &str) -> Self {
        let mut this = Self::default();
        this.set_name(name);
        this
    }

    /// Write the path into the buffer: truncate to 63 bytes, always NUL-terminated.
    pub fn set_name(&mut self, name: &str) {
        self.model = [0; MODEL_PATH_MAX];
        let bytes = name.as_bytes();
        let n = bytes.len().min(MODEL_PATH_MAX - 1);
        self.model[..n].copy_from_slice(&bytes[..n]);
    }

    /// Read the path up to the first NUL (invalid UTF-8 → empty string).
    pub fn name(&self) -> &str {
        let end = self
            .model
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(MODEL_PATH_MAX);
        std::str::from_utf8(&self.model[..end]).unwrap_or("")
    }
}

impl PrefabFromValue for GoldSprite {
    fn from_prefab_value(value: &Value) -> Self {
        // Accept both a bare path string and an object like
        // `{ "model": "sprites/star.spr", "frame": 0 }`.
        let model = value
            .as_str()
            .or_else(|| value.get("model").and_then(|v| v.as_str()))
            .unwrap_or("");
        let mut this = Self::from_name(model);
        this.frame = value.get("frame").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        this.native_size = value.get("native_size").and_then(Value::as_bool).unwrap_or(false);
        this
    }
}

// The `.spr` parser is not in this crate — the `sprite://` loader lives in
// `gold_spr_common` (`spr::parse_spr_frame`); the engine knows no
// GenericSprite formats.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefab_and_path_roundtrip() {
        let g = GoldSprite::from_name("sprites/star.spr");
        assert_eq!(g.name(), "sprites/star.spr");

        // Object with a frame.
        let v: Value =
            serde_json::from_str(r#"{"model": "sprites/star.spr", "frame": 2}"#).unwrap();
        let g = GoldSprite::from_prefab_value(&v);
        assert_eq!(g.name(), "sprites/star.spr");
        assert_eq!(g.frame, 2);

        // Bare string.
        let g = GoldSprite::from_prefab_value(&Value::String("sprites/glow.spr".into()));
        assert_eq!(g.name(), "sprites/glow.spr");
        assert_eq!(g.frame, 0);

        // A long path is truncated with a NUL terminator.
        let long = "x".repeat(100);
        let g = GoldSprite::from_prefab_value(&Value::String(long.into()));
        assert_eq!(g.name().len(), 63);
    }
}
