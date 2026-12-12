//! Brush shader variant selection and the per-texture brush materials.

use std::collections::HashMap;

use deerpunk_engine_sdk::engine::material::MaterialHandle;
use deerpunk_engine_sdk::EngineApi;
use gold_bsp_common::WorldVisual;
use gold_common::json_escape;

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

/// Cached brush materials per (miptex, shader variant, receiver class). Owned by
/// the caller (ideally a world-state struct); survives reconnects and is
/// recreated when the map changes — props carry the map's texture URIs,
/// lightmap scalars and the renderamt opacity.
#[derive(Default)]
pub struct BrushMaterialCache {
    map: Option<String>,
    mats: HashMap<(String, BrushShaderKind, bool), MaterialHandle>,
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
pub fn brush_props_json(map: &str, texture: &str, visual: &WorldVisual, opacity: f32) -> String {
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
         [\"_Metallic\",{}]]",
        visual.tile_slot_stride_v
    ));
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
    kind: BrushShaderKind,
    opacity: f32,
    movable: bool,
) -> Option<MaterialHandle> {
    if cache.map.as_deref() != Some(map_name) {
        for h in cache.mats.values() {
            api.materials.release(h.0);
        }
        cache.mats.clear();
        cache.map = None;
    }
    let key = (texture.to_owned(), kind, movable);
    if let Some(h) = cache.mats.get(&key) {
        return Some(*h);
    }
    let props = brush_props_json(map_name, texture, visual, opacity);
    let handle = api
        .materials
        .create(
            kind.shader_uri(),
            if movable { "MOVABLE_BRUSH" } else { "" },
            props.as_bytes(),
        );
    if handle == 0 {
        log::error!("[gold-bsp] brush material create failed for texture '{texture}'");
        return None;
    }
    let first = cache.mats.is_empty();
    cache.mats.insert(key, MaterialHandle(handle));
    if cache.map.is_none() {
        cache.map = Some(map_name.to_owned());
    }
    if first {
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
