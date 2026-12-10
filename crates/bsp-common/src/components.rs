//! `BspModel` — BSP submodel index from the entities lump (`model` `*N`).
//!
//! Replicated; the client builds the brush mesh for the index against the
//! loaded map. GoldSrc brush geometry is world-baked — the transform stays
//! identity (the map `origin` is not applied).

use deerpunk_engine_sdk::{game_component, PrefabFromValue};
use serde_json::Value;

#[game_component(both, prefab, layout, name = "BspModel")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BspModel {
    /// BSP submodel index (`*N` from the entities lump; `*0` = world, unused here).
    #[layout(prefab, replicate(cold), save)]
    pub index: u32,
}

impl BspModel {
    pub fn new(index: u32) -> Self {
        Self { index }
    }
}

impl PrefabFromValue for BspModel {
    fn from_prefab_value(value: &Value) -> Self {
        // JSON: either a number (`"BspModel": 3`) or an object (`{"index": 3}`).
        let index = value
            .as_u64()
            .or_else(|| value.get("index").and_then(|v| v.as_u64()))
            .unwrap_or(0) as u32;
        Self { index }
    }
}
