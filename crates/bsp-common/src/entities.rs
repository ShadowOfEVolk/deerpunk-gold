//! Entities lump accessors: key/value blocks, brush styles, model bounds.

use std::collections::HashMap;
use std::path::Path;

use crate::bsp_entities::{self, EntityKv};
use crate::records::{
    bsp_header, lump_table, model_maxs, model_mins, Lump, LUMP_ENTITIES, LUMP_MODELS, MODEL_SIZE,
};

pub fn map_entities(bsp_path: &Path) -> Result<Vec<EntityKv>, String> {
    let data = std::fs::read(bsp_path).map_err(|e| format!("{}: {e}", bsp_path.display()))?;
    entities_from_bytes(&data)
}

/// [`map_entities`] for a BSP image shared with collision and model readers.
pub fn entities_from_bytes(data: &[u8]) -> Result<Vec<EntityKv>, String> {
    map_entities_from_bytes(data, &bsp_header(data)?)
}

/// [`map_entities`] of an already-read BSP file.
pub(crate) fn map_entities_from_bytes(
    data: &[u8],
    lumps: &[Lump; 15],
) -> Result<Vec<EntityKv>, String> {
    let lump = lumps[LUMP_ENTITIES];
    let bytes = data
        .get(lump.offset as usize..(lump.offset as usize + lump.length as usize))
        .ok_or_else(|| "entities lump out of bounds".to_string())?;
    // Legacy editors wrote local 8-bit strings, including in WAD paths.
    // Preserve byte identity for matching targets if this isn't UTF-8.
    match std::str::from_utf8(bytes) {
        Ok(text) => Ok(bsp_entities::parse_entity_blocks(text)),
        Err(_) => {
            let text: String = bytes.iter().copied().map(char::from).collect();
            Ok(bsp_entities::parse_entity_blocks(&text))
        }
    }
}

/// GoldSrc render style of one brush submodel, parsed from the entities
/// lump (`model` key `*<index>` + `rendermode`/`renderamt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrushStyle {
    /// GoldSrc rendermode (4 = kRenderTransAlpha, 2 = kRenderTransTexture,
    /// 5 = kRenderTransAdd, 3 = kRenderGlow).
    pub rendermode: u32,
    /// `renderamt` (0..255); the mapper usually sets it for any non-normal
    /// rendermode — 255 (no fade) when omitted.
    pub renderamt: u32,
}

/// Per-submodel render style (BSP model index → [`BrushStyle`]). The
/// worldspawn (model 0) never gets an entry — it renders opaque; entities
/// without `rendermode` don't either. Stateless: re-reads the file per
/// call, like the other loaders.
pub fn map_brush_styles(bsp_path: &Path) -> Result<HashMap<u32, BrushStyle>, String> {
    Ok(brush_styles(&map_entities(bsp_path)?))
}

/// Extract submodel styles from a lump already loaded for other consumers.
pub fn brush_styles(entities: &[EntityKv]) -> HashMap<u32, BrushStyle> {
    entities
        .iter()
        .filter_map(|kv| {
            // `model` = `*<index>`; anything else (worldspawn, path-model
            // entities) isn't a brush submodel.
            let index = kv.get("model")?.strip_prefix('*')?.parse::<u32>().ok()?;
            let rendermode = kv.get("rendermode")?.parse::<u32>().ok()?;
            let renderamt = kv
                .get("renderamt")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(255);
            Some((
                index,
                BrushStyle {
                    rendermode,
                    renderamt,
                },
            ))
        })
        .collect()
}

/// Raw dmodel bounds of every BSP model (worldspawn included), indexed by
/// model index. No geometry/face requirements: brush models compiled as
/// pure triggers have `numfaces == 0` but still carry valid mins/maxs in
/// the models lump — exactly what the server needs for bulk bounds.
/// Stateless: one file read, no per-model parsing.
pub fn map_model_bounds(bsp_path: &Path) -> Result<Vec<([f32; 3], [f32; 3])>, String> {
    let data = std::fs::read(bsp_path).map_err(|e| format!("{}: {e}", bsp_path.display()))?;
    model_bounds_from_bytes(&data)
}

/// [`map_model_bounds`] for a BSP image shared with another lump reader.
pub fn model_bounds_from_bytes(data: &[u8]) -> Result<Vec<([f32; 3], [f32; 3])>, String> {
    let lumps = bsp_header(data)?;
    let models = lump_table(data, lumps[LUMP_MODELS], MODEL_SIZE)?;
    Ok((0..models.len())
        .map(|i| {
            let m = models.get(i).expect("index < Table::len");
            (model_mins(m), model_maxs(m))
        })
        .collect())
}
