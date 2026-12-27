//! Brush shader variant selection and the per-texture brush materials.

use std::collections::HashMap;

use deerpunk_engine_sdk::engine::material::MaterialHandle;
use deerpunk_engine_sdk::EngineApi;
use gold_bsp_common::WorldVisual;
use gold_common::json_escape;

use crate::sidecars::SidecarIndex;

/// Brush shader variant, picked per BSP submodel from its GoldSrc rendermode.
///
/// The variant is a separate shader file and the engine's shader/pipeline
/// choice unit is exactly that file's `#@shader` metadata — pass and blend
/// state live there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BrushShaderKind {
    Opaque,
    Cutout,
    Transparent,
    Additive,
}

impl BrushShaderKind {
    /// GoldSrc rendermode → variant: 4 = kRenderTransAlpha (alpha-test
    /// cutout), 2 = kRenderTransTexture (alpha blend, opacity =
    /// renderamt/255), 5/3 = kRenderTransAdd/kRenderGlow (additive).
    /// Unknown (0, 1, anything else) falls back to opaque.
    pub fn from_rendermode(rendermode: u32) -> Self {
        match rendermode {
            4 => BrushShaderKind::Cutout,
            2 => BrushShaderKind::Transparent,
            5 | 3 => BrushShaderKind::Additive,
            _ => BrushShaderKind::Opaque,
        }
    }

    /// Shader URI per variant (opaque is the classic `brush.wgsl`).
    pub fn shader_uri(self) -> &'static str {
        match self {
            BrushShaderKind::Opaque => "file://shaders/brush.wgsl",
            BrushShaderKind::Cutout => "file://shaders/brush_cutout.wgsl",
            BrushShaderKind::Transparent => "file://shaders/brush_transparent.wgsl",
            BrushShaderKind::Additive => "file://shaders/brush_additive.wgsl",
        }
    }

    /// Variants whose alpha is the mapped `renderamt` (cutout alpha-tests
    /// the texture alpha; opaque pipelines drop alpha anyway).
    pub fn uses_renderamt(self) -> bool {
        matches!(
            self,
            BrushShaderKind::Transparent | BrushShaderKind::Additive
        )
    }
}

/// Cached brush materials per (miptex, shader variant, receiver class, opacity).
/// Drop this cache on every client scene flush, including same-map reconnects:
/// the host reclaims the handles and may reuse their IDs in the next scene.
#[derive(Default)]
pub struct BrushMaterialCache {
    map: Option<String>,
    mats: HashMap<(String, BrushShaderKind, bool, u32), MaterialHandle>,
    overrides: HashMap<BrushShaderKind, String>,
    detail: Option<crate::sidecars::SidecarSet>,
}

impl BrushMaterialCache {
    /// Map-local WGSL is game content, never code or a path from the BSP.
    /// A shader pack can supply a shared linear detail atlas in _DataMap0.
    fn select_map(&mut self, name: &str) {
        self.map = Some(name.to_owned());
        self.overrides.clear();
        self.detail = None;
        if name.is_empty()
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return;
        }
        let dir = format!("shaders/maps/{name}");
        if !std::path::Path::new(&dir).is_dir() {
            return;
        }
        use BrushShaderKind::*;
        for kind in [Opaque, Cutout, Transparent, Additive] {
            let file = kind.shader_uri().trim_start_matches("file://shaders/");
            let path = format!("{dir}/{file}");
            if std::path::Path::new(&path).is_file() {
                self.overrides.insert(kind, format!("file://{path}"));
            }
        }
        let atlas = format!("{dir}/detail.png");
        if std::path::Path::new(&atlas).is_file() {
            self.detail = Some(crate::sidecars::SidecarSet {
                data_maps: [Some(format!("file://{atlas}")), None, None],
                ..Default::default()
            });
        }
    }
}

/// Props JSON of the per-map brush material (`Vec<(String, PropertyValueSer)>`
/// — serde emits `[["prop", value], …]`, which the host also accepts).
///
/// Textures resolve as loader URIs through the registered `bsp://` loader
/// (`GpuTextureResolver` → `ResourceManager::load`, the same route glTF
/// materials take with their `gltf://` URIs; the host unpacks the loader's
/// `texture-image` payload and uploads it). The shader maps them onto the
/// standard PBR slots (see `brush.wgsl`): albedo atlas → `_BaseMap`,
/// lightmap atlas → `_NormalMap`, lightstyles → `_ORMMap`; the per-map
/// scalars ride `_Metallic`/`_Roughness` → `mat.params.xy` (the engine
/// uploads only the eight PBR-named props).
///
/// A map without a lighting lump (`lightmap: None`) skips the lightmap prop:
/// the shader's white default texture stands in, and the BSP slice's
/// `[0, 63, 63, 63]` style rows + reserved white tile render every face
/// fullbright through the regular path.
///
/// PrimeXT sidecars (see [`crate::sidecars`]) ride the shader's data-map
/// props when present: `_DataMap0`..`_DataMap2` (linear normal / height /
/// PBR) and `_EmissionMap` (sRGB luma); `_SurfaceMaps` is the bitmask of
/// the slots that exist (`mat.custom0.x`, bits 1/2/4/8) and `_Relief`
/// (`mat.custom0.y`) is the fixed relief depth. A texture without sidecars
/// emits only the mask (0) and the relief default; the shader's declared
/// white defaults cover the textures.
///
/// When the map carries a validated XASH deluxemap (extra lump 0 or `.dlit`),
/// `_Deluxe` (`mat.custom0.z`) is set to 1: the lightmap atlas then packs the
/// direction data in its right half and the shader samples color at
/// `uv * 0.5`, direction at `uv * 0.5 + 0.5` (mesh UVs unchanged).
pub fn brush_props_json(
    map: &str,
    texture: &str,
    visual: &WorldVisual,
    opacity: f32,
    sidecars: Option<&crate::sidecars::SidecarSet>,
) -> String {
    let map = json_escape(map);
    let texture = json_escape(texture);
    // `_BaseColor.a` rides into the shader's `mat.color.a` (brush.wgsl
    // already multiplies the albedo alpha through it): the renderamt/255
    // opacity of Transparent/Additive submodels, 1.0 for opaque/cutout.
    let mut out = format!(
        "[[\"_BaseColor\",[1,1,1,{opacity}]],\
         [\"_BaseMap\",\"bsp://maps/{map}.bsp#tex:{texture}\"],"
    );
    if visual.lightmap.is_some() {
        out.push_str(&format!(
            "[\"_NormalMap\",\"bsp://maps/{map}.bsp#lightmap:world\"],"
        ));
    }
    out.push_str(&format!(
        "[\"_ORMMap\",\"bsp://maps/{map}.bsp#lightstyles\"],\
         [\"_Metallic\",{}],",
        visual.tile_slot_stride_v
    ));
    if let Some(sidecars) = sidecars {
        for (name, uri) in [
            ("_DataMap0", sidecars.data_maps[0].as_deref()),
            ("_DataMap1", sidecars.data_maps[1].as_deref()),
            ("_DataMap2", sidecars.data_maps[2].as_deref()),
            ("_EmissionMap", sidecars.emission.as_deref()),
        ] {
            if let Some(uri) = uri {
                out.push_str(&format!("[\"{name}\",\"{}\"],", json_escape(uri)));
            }
        }
        out.push_str(&format!(
            "[\"_SurfaceMaps\",{}],[\"_Relief\",0.025]",
            sidecars.mask
        ));
    } else {
        out.push_str("[\"_SurfaceMaps\",0],[\"_Relief\",0.025]");
    }
    // `_Deluxe` → mat.custom0.z (after `_SurfaceMaps`/`_Relief`): the
    // lightmap atlas packs the XASH deluxemap in its right half; the shader
    // then samples color at `uv * 0.5` and direction at `uv * 0.5 + 0.5`.
    if visual.deluxe {
        out.push_str(",[\"_Deluxe\",1.0]");
    }
    out.push(']');
    out
}

/// Create (or reuse) the brush material for one miptex texture of the map.
/// `None` on failure (texture URI unresolved, shader error) — the caller
/// drops the map selection so it does not retry every frame.
/// The shader define distinguishes BSP submodels from the world receiver
/// even when they share a texture. `r_fullbright` still resolves by cvar.
pub fn ensure_brush_material(
    api: &EngineApi,
    cache: &mut BrushMaterialCache,
    map_name: &str,
    texture: &str,
    visual: &WorldVisual,
    sidecars: &SidecarIndex,
    kind: BrushShaderKind,
    opacity: f32,
    movable: bool,
) -> Option<MaterialHandle> {
    if cache.map.as_deref() != Some(map_name) {
        for h in cache.mats.values() {
            api.materials.release(h.0);
        }
        cache.mats.clear();
        cache.select_map(map_name);
    }
    let key = (texture.to_owned(), kind, movable, opacity.to_bits());
    if let Some(h) = cache.mats.get(&key) {
        return Some(*h);
    }
    let custom = cache.overrides.get(&kind);
    let maps = custom
        .and(cache.detail.as_ref())
        .or_else(|| sidecars.get(texture));
    let props = brush_props_json(map_name, texture, visual, opacity, maps);
    let handle = api.materials.create(
        custom.map_or_else(|| kind.shader_uri(), String::as_str),
        if movable { "MOVABLE_BRUSH" } else { "" },
        props.as_bytes(),
    );
    if handle == 0 {
        log::error!("[gold-bsp] brush material create failed for texture '{texture}'");
        return None;
    }
    let first = cache.mats.is_empty();
    cache.mats.insert(key, MaterialHandle(handle));
    if first {
        for (variant, shader) in &cache.overrides {
            log::info!("[gold-bsp] {variant:?} shader: {shader}");
        }
        log::info!(
            "[gold-bsp] brush materials for 'maps/{map_name}.bsp' \
             (textures via the bsp:// loader route{}; lm slot stride {})",
            if visual.lightmap.is_some() {
                ""
            } else {
                "; no lighting lump — default white lightmap, fullbright"
            },
            visual.tile_slot_stride_v,
        );
    }
    Some(MaterialHandle(handle))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gold_bsp_common::WorldVisual;

    fn vis(deluxe: bool) -> WorldVisual {
        WorldVisual {
            groups: Vec::new(),
            world_mesh: deerpunk_engine_sdk::engine::resource::mesh::Mesh::empty(),
            pvs: None,
            lightmap: None,
            lightstyles: deerpunk_engine_sdk::engine::texture_image::RgbaImage {
                width: 64,
                height: 1,
                pixels: vec![0; 64 * 4],
                max_mips: None,
            },
            style_curves: vec![vec![0u8]; 64],
            tile_slot_stride_v: 0.25,
            deluxe,
        }
    }

    #[test]
    fn deluxe_prop_follows_map_state() {
        let plain = brush_props_json("m", "t", &vis(false), 1.0, None);
        assert!(!plain.contains("_Deluxe"), "absent deluxe: no prop");
        assert!(plain.ends_with("[\"_SurfaceMaps\",0],[\"_Relief\",0.025]]"));

        let packed = brush_props_json("m", "t", &vis(true), 1.0, None);
        let relief = packed.find("_Relief").unwrap();
        let del = packed.find("_Deluxe").unwrap();
        assert!(packed.ends_with(",[\"_Deluxe\",1.0]]"), "{packed}");
        assert!(relief < del, "_Deluxe rides after _Relief");
    }
}
