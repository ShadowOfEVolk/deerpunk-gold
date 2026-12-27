//! StudioModel entity components: the `.mdl` path + body/skin + the legacy
//! player-rig normalization flag (`StudioModel`), and the replicated
//! sequence + gait indices (`StudioAnim`). Registered via
//! `#[game_component]`; the game re-exports them under its own component
//! crate.

use deerpunk_engine_sdk::{game_component, PrefabFromValue};
use serde_json::Value;

/// Fixed buffer for the `.mdl` path (NUL-terminated, ≤63 path bytes).
pub const MODEL_PATH_MAX: usize = 64;

/// A studio-model entity (cycler and friends).
///
/// `model` is a NUL-terminated gamedir-relative path (`models/tv_prop.mdl`);
/// replicated cold. Empty string = no model — the client draws nothing.
/// `body`/`skin` are the `.mdl` bodygroup/skin indices; also cold: they do
/// not change after spawn (a dynamic switcher is a future slice).
#[game_component(both, prefab, layout, name = "StudioModel")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StudioModel {
    /// Gamedir-relative path to the `.mdl`; empty = no model.
    #[layout(prefab, replicate(cold), save)]
    pub model: [u8; MODEL_PATH_MAX],
    /// Bodygroup index.
    #[layout(prefab, replicate(cold), save)]
    pub body: u32,
    /// Skin index.
    #[layout(prefab, replicate(cold), save)]
    pub skin: u32,
    /// Legacy player-rig normalization at load time (set by the spawner,
    /// never derived from the model name). `player.mdl` carries two legacy
    /// conventions: the bind pose sits in a "feet-at-origin" frame at yaw
    /// −90°, while the sequences use an "origin at the hull center" frame at
    /// yaw 0 (Xash draws the model with its origin at the capsule center:
    /// feet at −36.6). The flag enables client-side normalization
    /// (`studio_anim`): a +90° yaw vertex bake (as in the static parser),
    /// the skeleton root into a canonical pose, and the sequence root lifted
    /// by (bind z − seq0 z) ≈ +36.64.
    /// u32 (not bool): the wire `FieldValue` has no Bool variant — body/skin
    /// already travel as U32.
    #[layout(prefab, replicate(cold), save)]
    pub player_frame: u32,
    /// Keep the MDL bind axes for static geometry. Fixed by the prefab;
    /// animated models take their basis from the selected sequence.
    #[layout(prefab, save)]
    pub authored_axes: u32,
}

// `Default` cannot be derived for `[u8; 64]` — same as `WorldspawnComponent`.
impl Default for StudioModel {
    fn default() -> Self {
        Self {
            model: [0; MODEL_PATH_MAX],
            body: 0,
            skin: 0,
            player_frame: 0,
            authored_axes: 0,
        }
    }
}

impl StudioModel {
    /// Both collision geometry and rendering must use the same local axes.
    pub fn static_basis(&self) -> crate::StaticBasis {
        if self.authored_axes != 0 {
            crate::StaticBasis::Authored
        } else {
            crate::StaticBasis::ForwardY
        }
    }

    /// Model at the given path (truncated to 63 bytes + NUL).
    pub fn from_name(name: &str) -> Self {
        let mut this = Self::default();
        this.set_name(name);
        this
    }

    /// Write the path into the buffer: truncate to 63 bytes, always
    /// NUL-terminated.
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

impl PrefabFromValue for StudioModel {
    fn from_prefab_value(value: &Value) -> Self {
        // Accept both a bare path string and an object like
        // `{ "model": "models/tv_prop.mdl", "body": 0, "skin": 0 }`.
        let model = value
            .as_str()
            .or_else(|| value.get("model").and_then(|v| v.as_str()))
            .unwrap_or("");
        let mut this = Self::from_name(model);
        this.body = value.get("body").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        this.skin = value.get("skin").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        this.player_frame = value
            .get("player_frame")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        this.authored_axes = u32::from(value.get("authored_axes") == Some(&Value::Bool(true)));
        this
    }
}

/// Index of a studio model's sequence, plus the independent gait index.
///
/// The server switches the sequence (fan: disabled→idle, enabled→low,
/// glitched→swing low); the client plays it through the `v1:anim:*` binds.
/// The index is the order of `mstudioseqdesc_t` in the `.mdl`; hot: a change
/// must reach the client immediately, without waiting for a spawn.
///
/// `gait_sequence` is a second, independent sequence index: the locomotion
/// cycle the client overlays on the LOWER BODY (the leg subtrees) while
/// `sequence` keeps driving everything else. The overlay is clocked by
/// distance — rate = plane speed ÷ the gait's `linearmovement.x` stride, the
/// speed measured from the entity's interpolated transform — so the feet
/// match the actual displacement at any speed. `0` = no gait (the default,
/// and every non-locomotion state): the client leaves the legs on the base
/// clip and behaves exactly as if the field did not exist.
#[game_component(both, prefab, layout, name = "StudioAnim")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StudioAnim {
    /// Sequence index in the `.mdl` (zero-based, seqdesc order).
    #[layout(prefab, replicate(hot), save)]
    pub sequence: u32,
    /// Gait (locomotion) sequence index; `0` = absent — no leg overlay.
    #[layout(prefab, replicate(hot), save)]
    pub gait_sequence: u32,
}

impl PrefabFromValue for StudioAnim {
    fn from_prefab_value(value: &Value) -> Self {
        // Accept both a bare number (`4`) and an object
        // `{ "sequence": 4, "gait_sequence": 5 }`; a bare number (or a
        // missing key) is the main sequence with no gait.
        let sequence = value
            .as_u64()
            .or_else(|| value.get("sequence").and_then(|v| v.as_u64()))
            .unwrap_or(0) as u32;
        let gait_sequence = value
            .get("gait_sequence")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        Self {
            sequence,
            gait_sequence,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::layout_meta::{FieldFlags, LayoutDescribe, WireKind};

    #[test]
    fn layout_meta_flags() {
        let meta = StudioAnim::layout_meta();
        assert_eq!(meta.name, "StudioAnim");
        assert_eq!(
            meta.role,
            deerpunk_engine_common::layout_meta::ComponentRole::Replicated
        );
        assert_eq!(meta.size, 8);
        assert_eq!(meta.align, 4);
        assert_eq!(meta.fields.len(), 2);
        assert_eq!(
            std::mem::size_of::<StudioAnim>(),
            meta.size as usize,
            "layout size must match the repr(C) struct"
        );

        for (index, (name, offset)) in [("sequence", 0), ("gait_sequence", 4)]
            .into_iter()
            .enumerate()
        {
            let field = &meta.fields[index];
            assert_eq!(field.name, name);
            assert_eq!(field.offset, offset);
            assert_eq!(field.size, 4);
            assert_eq!(field.wire, WireKind::U32);
            assert!(field.flags.contains(FieldFlags::PREFAB));
            assert!(field.flags.contains(FieldFlags::REPLICATE_HOT));
            assert!(field.flags.contains(FieldFlags::SAVE));
            assert!(!field.flags.contains(FieldFlags::REPLICATE_COLD));
        }
    }

    #[test]
    fn prefab_value_forms() {
        assert_eq!(
            StudioAnim::from_prefab_value(&serde_json::json!(4)).sequence,
            4
        );
        assert_eq!(
            StudioAnim::from_prefab_value(&serde_json::json!({"sequence": 2})).sequence,
            2
        );
        assert_eq!(
            StudioAnim::from_prefab_value(&serde_json::json!({"other": 2})).sequence,
            0
        );
        assert_eq!(StudioAnim::default().sequence, 0);
        // The gait is object-only (a bare number means the main sequence).
        let both = StudioAnim::from_prefab_value(&serde_json::json!(
            {"sequence": 2, "gait_sequence": 7}
        ));
        assert_eq!(both.sequence, 2);
        assert_eq!(both.gait_sequence, 7);
        let gait_only = StudioAnim::from_prefab_value(&serde_json::json!({"gait_sequence": 7}));
        assert_eq!(gait_only.sequence, 0);
        assert_eq!(gait_only.gait_sequence, 7);
        assert_eq!(StudioAnim::default().gait_sequence, 0, "absent = 0");
    }

    #[test]
    fn studio_model_path_roundtrip() {
        let m = StudioModel::from_name("models/props/tv_prop.mdl");
        assert_eq!(m.name(), "models/props/tv_prop.mdl");
        let long = "x".repeat(100);
        let m = StudioModel::from_name(&long);
        assert_eq!(m.name().len(), MODEL_PATH_MAX - 1);
        let v: Value = serde_json::from_str(
            r#"{"model":"models/clock.mdl","body":2,"skin":1,"player_frame":1}"#,
        )
        .unwrap();
        let m = StudioModel::from_prefab_value(&v);
        assert_eq!(m.name(), "models/clock.mdl");
        assert_eq!(m.body, 2);
        assert_eq!(m.skin, 1);
        assert_eq!(m.player_frame, 1);
    }
}
