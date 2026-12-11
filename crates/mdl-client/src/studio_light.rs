//! Baked-lighting plumbing for the StudioModel visuals: the per-map
//! `WorldLight` probe sampler, per-entity probe/aux caching and the packed
//! `uniform_aux` (→ `material_data.y` of the scene slot — `studio.wgsl`
//! unpacks it as the baked diffuse). Style values are published by one
//! canonical helper shared with the brush lightstyles texture.

use std::collections::HashMap;
use std::path::Path;

use deerpunk_engine_sdk::EntityId;
use gold_bsp_common::{LightProbe, WorldLight, STYLE_COUNT};

/// Packed baked diffuse for a scene slot's `uniform_aux`: 10-bit UNORM per
/// channel — R in bits 0..9, G in 10..19, B in 20..29 —
/// `round(clamp(c, 0, 4) * 1023 / 4)`. A channel can hold up to four unit
/// style layers summed (the probe resolve sums up to four samples); 0 is
/// black by contract (a probe miss is dark, not fullbright), no sentinel bit.
pub fn pack_baked_rgb(rgb: [f32; 3]) -> u32 {
    fn enc(c: f32) -> u32 {
        (c.clamp(0.0, 4.0) * (1023.0 / 4.0)).round() as u32
    }
    enc(rgb[0]) | enc(rgb[1]) << 10 | enc(rgb[2]) << 20
}

/// Current value of every lightstyle at `tick`: the same authoritative bytes
/// the brush lightstyles texture publishes. An empty curve stays dark.
pub fn style_values(curves: &[Vec<u8>], tick: u64) -> [u8; STYLE_COUNT] {
    let mut values = [0u8; STYLE_COUNT];
    for (s, curve) in curves.iter().enumerate().take(STYLE_COUNT) {
        values[s] = if curve.is_empty() {
            0
        } else {
            curve[(tick as usize) % curve.len()]
        };
    }
    values
}

/// Number of quantized emissive levels for studio parts (see [`lit_level`]):
/// 0 = fully off, the rest rise toward full brightness. Material variants
/// are built once per level (see `load_part_level_materials`).
pub const LIT_LEVELS: usize = 4;

/// Emission scale of each quantized lit level (off, faint, bright, full).
/// Deliberately non-linear: flicker styles spend most ticks at the
/// extremes, the mid steps only smooth fast fades.
pub const LIT_EMISSION: [f32; LIT_LEVELS] = [0.0, 0.45, 0.75, 1.0];

/// Quantize a lightstyle value (0..255) to an emissive material level.
/// Below 16 counts as off (styles idle low; avoids glow on dither ticks),
/// then two mid steps before full brightness.
pub fn lit_level(value: u8) -> usize {
    match value {
        0..=15 => 0,
        16..=109 => 1,
        110..=189 => 2,
        _ => 3,
    }
}

/// One entity's baked-light cache: the probe with the position it was
/// sampled at, and the `uniform_aux` currently live on its slots.
struct ProbeRecord {
    pos: [f32; 3],
    probe: LightProbe,
    aux: u32,
}

/// Per-map baked-light state for the studio visuals.
pub struct StudioLight {
    loaded_map: Option<String>,
    /// The map's probe sampler; `None` (load failure, not loaded) → every
    /// probe is [`LightProbe::FULLBRIGHT`]. A map without a lighting lump
    /// loads as Ok with constant white.
    sampler: Option<WorldLight>,
    /// Probe + aux per entity: re-sampled only on a move, rotation/body/
    /// skin/scale changes reuse the record; `refresh` updates aux in place.
    entries: HashMap<EntityId, ProbeRecord>,
    /// The last published style values (the studio side of the canonical
    /// publish — same lifetime as the brush curves: survives a flush,
    /// republished on every map build).
    values: [u8; STYLE_COUNT],
}

impl Default for StudioLight {
    fn default() -> Self {
        Self {
            loaded_map: None,
            sampler: None,
            entries: HashMap::new(),
            values: [0; STYLE_COUNT],
        }
    }
}

impl StudioLight {
    /// Load the map's sampler once per map (keyed on the map name).
    /// A load error is a real failure — fullbright fallback.
    pub fn ensure_loaded(&mut self, map: &str, bsp_path: &Path) {
        if self.loaded_map.as_deref() == Some(map) {
            return;
        }
        self.clear();
        self.loaded_map = Some(map.to_owned());
        match WorldLight::load(bsp_path) {
            Ok(light) => self.sampler = Some(light),
            Err(e) => log::error!(
                "[gold-mdl] studio light sampler 'maps/{map}.bsp': {e} — fullbright fallback"
            ),
        }
    }

    /// Scene flush / map change: the sampler and every cached record die.
    pub fn clear(&mut self) {
        self.loaded_map = None;
        self.sampler = None;
        self.clear_entries();
    }

    /// Slots died (scene flush detected through the scene epoch): the cached
    /// records are stale. The sampler survives — the same map rebuilds.
    pub fn clear_entries(&mut self) {
        self.entries.clear();
    }

    /// Prune records of entities the engine destroyed (liveness — the client
    /// SDK exposes no OnRemove observer).
    pub fn retain_alive(&mut self, is_alive: impl Fn(EntityId) -> bool) {
        self.entries.retain(|e, _| is_alive(*e));
    }

    /// Swap in a published values snapshot; `true` when a byte changed
    /// (the studio refresh only runs on real changes).
    pub fn sync_values(&mut self, values: &[u8; STYLE_COUNT]) -> bool {
        if *values == self.values {
            return false;
        }
        self.values = *values;
        true
    }

    /// The last published style values — the same bytes the brush
    /// lightstyles texture shows right now. Emissive consumers (lit-level
    /// bulbs) read the snapshot instead of re-walking the curves, so they
    /// can never disagree with the brushes about the current brightness.
    pub fn values(&self) -> &[u8; STYLE_COUNT] {
        &self.values
    }

    /// Baked diffuse (linear RGB) at `pos` under the current style values —
    /// the same probe `aux_at` samples, without an entity or a cache. For
    /// scene-level consumers that are not entities (e.g. the engine's
    /// lit-particle ambient). No sampler → white, mirroring `aux_at`.
    pub fn sample_rgb(&self, pos: [f32; 3]) -> [f32; 3] {
        match self.sampler.as_ref() {
            Some(light) => light.sample(pos).resolve(&self.values),
            None => [1.0, 1.0, 1.0],
        }
    }

    /// Packed `uniform_aux` for `entity` at `pos`, one hash lookup: a
    /// position hit returns the live aux, a move (or first sight) samples
    /// the probe and packs under the current values.
    pub fn aux_at(&mut self, entity: EntityId, pos: [f32; 3]) -> u32 {
        if let Some(record) = self.entries.get(&entity) {
            if record.pos == pos {
                return record.aux;
            }
        }
        let probe = match self.sampler.as_ref() {
            Some(light) => light.sample(pos),
            None => LightProbe::FULLBRIGHT,
        };
        let aux = pack_baked_rgb(probe.resolve(&self.values));
        self.entries.insert(entity, ProbeRecord { pos, probe, aux });
        aux
    }

    /// A style value changed: re-pack every cached probe in place, push
    /// only where the packed value differs (slots are reused for pure
    /// lighting changes). `push` applies `api.scene.update_aux` per entity
    /// — the caller resolves the entity's slot list.
    pub fn refresh(&mut self, mut push: impl FnMut(EntityId, u32)) {
        for (&entity, record) in self.entries.iter_mut() {
            let packed = pack_baked_rgb(record.probe.resolve(&self.values));
            if record.aux != packed {
                record.aux = packed;
                push(entity, packed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{lit_level, pack_baked_rgb, style_values, LIT_EMISSION, LIT_LEVELS, STYLE_COUNT};

    #[test]
    fn lit_level_quantizes_style_value() {
        // Off at the bottom of the range and at the style-idle low nibble.
        assert_eq!(lit_level(0), 0);
        assert_eq!(lit_level(15), 0);
        assert_eq!(lit_level(16), 1);
        // Two mid steps, then full at the top.
        assert_eq!(lit_level(109), 1);
        assert_eq!(lit_level(110), 2);
        assert_eq!(lit_level(189), 2);
        assert_eq!(lit_level(190), 3);
        assert_eq!(lit_level(255), 3);
        // Every level has a scale, level 0 adds no emission.
        assert_eq!(LIT_EMISSION.len(), LIT_LEVELS);
        assert_eq!(LIT_EMISSION[0], 0.0);
        assert!(LIT_EMISSION.iter().is_sorted_by(|a, b| a <= b));
    }

    #[test]
    fn pack_matches_shader_decode() {
        // 0 = black; the shader decodes with the inverse 4/1023 scale.
        assert_eq!(pack_baked_rgb([0.0; 3]), 0u32);
        // One unit style layer: round(1 · 1023/4) = 256.
        assert_eq!(pack_baked_rgb([1.0, 0.0, 0.0]), 256u32);
        // Channels land in their own bit fields (2.0 → round(511.5) = 512).
        assert_eq!(pack_baked_rgb([0.0, 1.0, 2.0]), 256u32 << 10 | 512u32 << 20);
        // Full scale: clamp at 4 → 1023 per channel.
        let full: u32 = 0x3FF | 0x3FF << 10 | 0x3FF << 20;
        assert_eq!(pack_baked_rgb([4.0; 3]), full);
        // Above range clamps, negatives clamp to black.
        assert_eq!(pack_baked_rgb([5.0, -1.0, 4.5]), 0x3FF | 0x3FF << 20);
    }

    #[test]
    fn style_values_walk_curves() {
        let curves = vec![vec![7u8, 8], vec![9], vec![], vec![1, 2, 3]];
        // Tick 0 reads curve[0]; the empty curve stays dark.
        assert_eq!(style_values(&curves, 0)[..4], [7, 9, 0, 1]);
        // Wrap per curve length.
        assert_eq!(style_values(&curves, 3)[..4], [8, 9, 0, 1]);
        assert_eq!(style_values(&curves, 4)[..4], [7, 9, 0, 2]);
        // Curves beyond the fixed style count are ignored.
        let extra = vec![vec![5u8]; STYLE_COUNT + 4];
        assert_eq!(style_values(&extra, 0)[STYLE_COUNT - 1], 5);
    }
}
