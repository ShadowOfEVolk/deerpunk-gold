//! `sprite://` resource loader registration and the dynamic payload bridge.

use std::ffi::c_void;
use std::path::Path;

use deerpunk_engine_sdk::engine::texture_image::{RgbaImage, TextureImage};
use deerpunk_engine_sdk::{drop_dynamic, pack_dynamic_load, EngineApi};

use crate::spr;

/// Register the gamelib resource loader for scheme `sprite`
/// (`sprite://cursor.spr` → RGBA texture). The path resolves relative to the
/// gamedir (`sprites/<name>`).
pub fn register_sprite_loader(api: &EngineApi) -> Result<(), String> {
    api.resources.register_loader(
        "sprite",
        "spr",
        "dynamic",
        std::ptr::null_mut(),
        sprite_load,
        drop_dynamic,
    )
}

extern "C" fn sprite_load(
    _user: *mut c_void,
    path_ptr: *const u8,
    path_len: usize,
    query_ptr: *const u8,
    query_len: usize,
) -> *mut c_void {
    let name = read_str(path_ptr, path_len);
    // Fragment `#f<N>` selects the sprite-sheet frame; default is the first.
    let query = read_str(query_ptr, query_len);
    let frame = query
        .trim()
        .strip_prefix('f')
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let path = Path::new("sprites").join(name);
    match std::fs::read(&path)
        .map_err(|e| e.to_string())
        .and_then(|data| {
            spr::parse_spr_frame(&data, frame).map(|f| {
                TextureImage::Rgba(RgbaImage {
                    width: f.width,
                    height: f.height,
                    pixels: f.rgba,
                    max_mips: None,
                })
            })
        }) {
        Ok(img) => pack_dynamic_load(
            "texture-image",
            Box::into_raw(Box::new(img)).cast(),
            drop_texture_image_payload,
        ),
        Err(e) => {
            log::error!("[gold-spr] load sprite://{name}#{query}: {e}");
            std::ptr::null_mut()
        }
    }
}

/// Drop the boxed texture payload (host-side ownership fallback; for known
/// tags the host unpacker transfers ownership instead).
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
