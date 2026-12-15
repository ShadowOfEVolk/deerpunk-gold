//! `bsp://` resource loader registration and the dynamic payload bridge.

use std::ffi::c_void;
use std::path::Path;

use deerpunk_engine_sdk::engine::resource::mesh::Mesh;
use deerpunk_engine_sdk::engine::texture_image::TextureImage;
use deerpunk_engine_sdk::{drop_dynamic, pack_dynamic_load, EngineApi};

use crate::mesh::{model_mesh, world_mesh};
use crate::visual::{texture_rgba, world_visual};

/// Register the gamelib resource loader for scheme `bsp`
/// (`bsp://<path-relative-to-gamedir>[#fragment]`). Payloads are dynamic
/// loads (inner tags `mesh` / `texture-image`): `#mesh:<N>` → render mesh,
/// `#tex:<name>` / `#lightmap:world` / `#lightstyles` → texture payloads
/// for material props: WAD albedo as sRGB colour
/// ([`TextureImage::Rgba`]), lightmap atlas and lightstyle rows as linear
/// data ([`TextureImage::RgbaLinear`]). With a validated XASH deluxemap the
/// lightmap atlas is the single combined resource: color left half, direction
/// right half. Stateless — re-parses per call (the host cache may evict and
/// re-ask).
pub fn register_bsp_loader(api: &EngineApi) -> Result<(), String> {
    api.resources.register_loader(
        "bsp",
        "bsp",
        "dynamic",
        std::ptr::null_mut(),
        bsp_load,
        drop_dynamic,
    )
}

/// Fragment of a `bsp://` URI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BspQuery {
    /// Render mesh of BSP model `N` (0 = the [`WorldVisual`] world mesh).
    Mesh(u32),
    /// Single albedo texture `tex:<miptex name>` (case-insensitive lookup).
    Texture(String),
    WorldLightmap,
    Lightstyles,
}

/// What a load hands to the host.
enum BspPayload {
    Mesh(Mesh),
    Image(TextureImage),
}

/// Fragment → query: empty / `mesh:N` / bare `N` → mesh; `tex:<name>`,
/// `lightmap:world`, `lightstyles` → the corresponding images.
pub(crate) fn parse_query(query: &str) -> Result<BspQuery, String> {
    match query.trim() {
        "" => return Ok(BspQuery::Mesh(0)),
        "lightmap:world" => return Ok(BspQuery::WorldLightmap),
        "lightstyles" => return Ok(BspQuery::Lightstyles),
        q => {
            if let Some(name) = q.strip_prefix("tex:") {
                let name = name.trim();
                if name.is_empty() {
                    return Err(format!("empty texture name in fragment '{query}'"));
                }
                return Ok(BspQuery::Texture(name.to_owned()));
            }
            q.strip_prefix("mesh:")
                .unwrap_or(q)
                .parse::<u32>()
                .map(BspQuery::Mesh)
                .map_err(|_| {
                    format!(
                        "unsupported fragment '{query}' (want `mesh:<N>`, `tex:<name>`, \
                         `lightmap:world` or `lightstyles`)"
                    )
                })
        }
    }
}

fn load_bsp_payload(path: &str, query: BspQuery) -> Result<BspPayload, String> {
    let p = Path::new(path);
    match query {
        BspQuery::Mesh(0) => Ok(BspPayload::Mesh(world_mesh(p)?)),
        BspQuery::Mesh(n) => Ok(BspPayload::Mesh(model_mesh(p, n)?)),
        BspQuery::Texture(name) => Ok(BspPayload::Image(TextureImage::Rgba(texture_rgba(
            p, &name,
        )?))),
        BspQuery::WorldLightmap => {
            let wv = world_visual(p)?;
            let img = wv
                .lightmap
                .ok_or_else(|| format!("{path}: map has no lighting lump"))?;
            // The lightmap atlas is linear lighting data, not color: the linear
            // pool class keeps the sRGB sampler decode from distorting light.
            Ok(BspPayload::Image(TextureImage::RgbaLinear(img)))
        }
        // Lightstyle tables are data, not color: the linear format spares them
        // the sampler's sRGB decode (see TextureImage::RgbaLinear).
        BspQuery::Lightstyles => Ok(BspPayload::Image(TextureImage::RgbaLinear(
            world_visual(p)?.lightstyles,
        ))),
    }
}

extern "C" fn bsp_load(
    _user: *mut c_void,
    path_ptr: *const u8,
    path_len: usize,
    query_ptr: *const u8,
    query_len: usize,
) -> *mut c_void {
    let path = read_str(path_ptr, path_len);
    let query_raw = read_str(query_ptr, query_len);
    let query = match parse_query(&query_raw) {
        Ok(q) => q,
        Err(e) => {
            log::error!("[gold-bsp] bsp://{path}#{query_raw}: {e}");
            return std::ptr::null_mut();
        }
    };
    match load_bsp_payload(&path, query) {
        Ok(BspPayload::Mesh(mesh)) => pack_dynamic_load(
            "mesh",
            Box::into_raw(Box::new(mesh)).cast(),
            drop_mesh_payload,
        ),
        Ok(BspPayload::Image(img)) => pack_dynamic_load(
            "texture-image",
            Box::into_raw(Box::new(img)).cast(),
            drop_texture_image_payload,
        ),
        Err(e) => {
            log::error!("[gold-bsp] load bsp://{path}#{query_raw}: {e}");
            std::ptr::null_mut()
        }
    }
}

/// Drop the boxed mesh payload (host-side ownership fallback; for known
/// tags the host unpacker transfers ownership instead).
extern "C" fn drop_mesh_payload(ptr: *mut c_void) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(ptr.cast::<Mesh>()) });
    }
}

/// Drop the boxed texture payload (see [`drop_mesh_payload`]).
extern "C" fn drop_texture_image_payload(ptr: *mut c_void) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(ptr.cast::<TextureImage>()) });
    }
}

fn read_str<'a>(ptr: *const u8, len: usize) -> &'a str {
    if ptr.is_null() || len == 0 {
        return "";
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes).unwrap_or("")
}
