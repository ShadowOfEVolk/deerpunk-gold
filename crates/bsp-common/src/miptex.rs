//! BSP miptex directory parsing: names and embedded-vs-wad pixel data.

use crate::records::{i32_at, u32_at};

/// One BSP miptex directory entry: name plus where its pixel data lives.
/// GoldSrc keeps wad-hosted textures as name-only entries (`offsets[0] ==
/// 0`); fully embedded entries carry their own mip chain.
pub(crate) struct MiptexEntry {
    pub(crate) name: String,
    /// Offset of the miptex entry inside the textures lump when it embeds
    /// pixel data (`offsets[0] > 0`); `None` = external (wad-hosted).
    pub(crate) embedded_ofs: Option<usize>,
}

/// Miptex directory → entries; `None` = unused slot (`ofs < 0`).
pub(crate) fn parse_miptex_entries(tex: &[u8]) -> Vec<Option<MiptexEntry>> {
    if tex.len() < 4 {
        return Vec::new();
    }
    let num = i32_at(tex, 0);
    if num <= 0 {
        return Vec::new();
    }
    let num = num as usize;
    if 4 + num * 4 > tex.len() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(num);
    for i in 0..num {
        let ofs = i32_at(tex, 4 + i * 4);
        if ofs < 0 {
            out.push(None);
            continue;
        }
        let o = ofs as usize;
        let name = tex.get(o..o + 16).map(cstr16).unwrap_or_default();
        // `embedded_ofs` is the entry's own directory offset (what
        // `decode_bsp_miptex` takes), gated on `offsets[0] > 0` = the
        // entry embeds its mip chain instead of pointing into a wad.
        let embedded_ofs = (o + 28 <= tex.len() && u32_at(tex, o + 24) > 0).then_some(o);
        out.push(Some(MiptexEntry { name, embedded_ofs }));
    }
    out
}

/// Miptex directory → names; `None` = external (`ofs < 0`, wad-hosted) or
/// unreadable — those faces are kept, we cannot tell tool textures apart.
pub(crate) fn parse_miptex_names(tex: &[u8]) -> Vec<Option<String>> {
    parse_miptex_entries(tex)
        .into_iter()
        .map(|e| e.map(|m| m.name))
        .collect()
}

pub(crate) fn cstr16(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
}

/// Invisible compiler-mark surfaces: never render their faces.
pub(crate) fn skip_tool_texture(name: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    n.starts_with("sky")
        || matches!(
            n.as_str(),
            "clip" | "trigger" | "hint" | "skip" | "null" | "aaatrigger" | "origin" | "bbox"
        )
        || n.starts_with('!')
}
