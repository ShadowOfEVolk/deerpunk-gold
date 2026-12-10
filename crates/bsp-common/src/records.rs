//! Fixed-size BSP30 record layouts and per-field accessors.
//!
//! Records are byte slices; every accessor is bounds-checked by the caller
//! through `Table`, so no transmutes anywhere.

pub(crate) const LUMP_ENTITIES: usize = 0;
pub(crate) const LUMP_TEXTURES: usize = 2;
pub(crate) const LUMP_VERTEXES: usize = 3;
pub(crate) const LUMP_TEXINFO: usize = 6;
pub(crate) const LUMP_FACES: usize = 7;
pub(crate) const LUMP_NODES: usize = 5;
pub(crate) const LUMP_PLANES: usize = 1;
pub(crate) const LUMP_VISIBILITY: usize = 4;
pub(crate) const LUMP_MARKSURFACES: usize = 11;
pub(crate) const LUMP_EDGES: usize = 12;
pub(crate) const LUMP_SURFEDGES: usize = 13;
pub(crate) const LUMP_MODELS: usize = 14;
pub(crate) const LUMP_LIGHTING: usize = 8;
pub(crate) const LUMP_LEAFS: usize = 10;

pub(crate) const BSP_VERSION: u32 = 30;

/// Structural limit from the old parser: a face has at most this many edges.
pub(crate) const MAX_FACE_EDGES: usize = 64;

// Fixed-size record layouts (bytes per element in the lump).
pub(crate) const PLANE_SIZE: usize = 4 * 4 + 4; // normal[3] f32, dist f32, type i32
pub(crate) const FACE_SIZE: usize = 2 + 2 + 4 + 2 + 2 + 4 + 4; // planenum, side, firstedge, numedges, texinfo, styles[4], lightofs
pub(crate) const EDGE_SIZE: usize = 4; // v[2] u16
pub(crate) const TEXINFO_SIZE: usize = 4 * 8 + 4 + 4; // vecs[2][4] f32, miptex i32, flags i32
pub(crate) const MODEL_SIZE: usize = 36 + 16 + 12; // mins/maxs/origin f32[3], headnode i32[4], visleafs/firstface/numfaces i32
pub(crate) const NODE_SIZE: usize = 4 + 4 + 6 + 6 + 2 + 2; // planenum i32, children[2] i16 (GoldSrc), mins/maxs i16[3], firstface u16, numfaces u16
pub(crate) const LEAF_SIZE: usize = 4 + 4 + 6 + 6 + 2 + 2 + 4; // contents i32, visofs i32, mins/maxs i16[3], firstmarksurface u16, nummarksurfaces u16, ambient_level[4]

#[derive(Clone, Copy)]
pub(crate) struct Lump {
    pub(crate) offset: u32,
    pub(crate) length: u32,
}

/// A lump viewed as an array of fixed-size records; per-field readers below
/// index into the element bytes (bounds-checked, no transmutes).
pub(crate) struct Table<'a> {
    data: &'a [u8],
    elem_size: usize,
}

impl<'a> Table<'a> {
    pub(crate) fn len(&self) -> usize {
        self.data.len() / self.elem_size
    }

    pub(crate) fn get(&self, i: usize) -> Option<&'a [u8]> {
        let start = i.checked_mul(self.elem_size)?;
        self.data.get(start..start + self.elem_size)
    }
}

pub(crate) fn u16_at(e: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(e[off..off + 2].try_into().unwrap())
}

pub(crate) fn u32_at(e: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(e[off..off + 4].try_into().unwrap())
}

pub(crate) fn i16_at(e: &[u8], off: usize) -> i16 {
    i16::from_le_bytes(e[off..off + 2].try_into().unwrap())
}

pub(crate) fn i32_at(e: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(e[off..off + 4].try_into().unwrap())
}

pub(crate) fn f32_at(e: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(e[off..off + 4].try_into().unwrap())
}

// Plane accessors.
pub(crate) fn plane_normal(e: &[u8]) -> [f32; 3] {
    [f32_at(e, 0), f32_at(e, 4), f32_at(e, 8)]
}
pub(crate) fn plane_dist(e: &[u8]) -> f32 {
    f32_at(e, 12)
}

// Node accessors (model-0 light trace, see [`world_light`]; GoldSrc
// dnode_t: children are i16, negative = leaf).
pub(crate) fn node_planenum(e: &[u8]) -> i32 {
    i32_at(e, 0)
}
pub(crate) fn node_child(e: &[u8], i: usize) -> i32 {
    i16_at(e, 4 + i * 2) as i32
}
pub(crate) fn node_firstface(e: &[u8]) -> u16 {
    u16_at(e, 20)
}
pub(crate) fn node_numfaces(e: &[u8]) -> u16 {
    u16_at(e, 22)
}

// Leaf accessor (brush_convex hull-0 walk; GoldSrc dleaf_t: contents is the
// first field — leaf 0 is the catch-all solid/void leaf).
pub(crate) fn leaf_contents(e: &[u8]) -> i32 {
    i32_at(e, 0)
}

// Leaf VIS accessors (pvs plan; GoldSrc dleaf_t layout: contents i32,
// visofs i32, mins/maxs i16[3], firstmarksurface u16, nummarksurfaces u16).
pub(crate) fn leaf_visofs(e: &[u8]) -> i32 {
    i32_at(e, 4)
}
pub(crate) fn leaf_bounds_mins(e: &[u8]) -> [f32; 3] {
    [
        f32::from(i16_at(e, 8)),
        f32::from(i16_at(e, 10)),
        f32::from(i16_at(e, 12)),
    ]
}
pub(crate) fn leaf_bounds_maxs(e: &[u8]) -> [f32; 3] {
    [
        f32::from(i16_at(e, 14)),
        f32::from(i16_at(e, 16)),
        f32::from(i16_at(e, 18)),
    ]
}
pub(crate) fn leaf_firstmarksurface(e: &[u8]) -> u16 {
    u16_at(e, 20)
}
pub(crate) fn leaf_nummarksurfaces(e: &[u8]) -> u16 {
    u16_at(e, 22)
}

// Face accessors.
pub(crate) fn face_planenum(e: &[u8]) -> i16 {
    i16_at(e, 0)
}
pub(crate) fn face_side(e: &[u8]) -> i16 {
    i16_at(e, 2)
}
pub(crate) fn face_firstedge(e: &[u8]) -> i32 {
    i32_at(e, 4)
}
pub(crate) fn face_numedges(e: &[u8]) -> i16 {
    i16_at(e, 8)
}
pub(crate) fn face_texinfo(e: &[u8]) -> i16 {
    i16_at(e, 10)
}

// Texinfo accessors: texture-space projection vectors (s and t).
pub(crate) fn texinfo_vecs(e: &[u8], which: usize) -> [f32; 4] {
    let base = which * 16;
    [
        f32_at(e, base),
        f32_at(e, base + 4),
        f32_at(e, base + 8),
        f32_at(e, base + 12),
    ]
}
pub(crate) fn texinfo_miptex(e: &[u8]) -> i32 {
    i32_at(e, 32)
}

// Model accessors.
pub(crate) fn model_firstface(e: &[u8]) -> i32 {
    i32_at(e, 56)
}
pub(crate) fn model_numfaces(e: &[u8]) -> i32 {
    i32_at(e, 60)
}
/// `dmodel_t.visleafs` — render leafs of the model's hull 0 (worldspawn:
/// the VIS cluster count, cluster id == leaf id).
pub(crate) fn model_visleafs(e: &[u8]) -> i32 {
    i32_at(e, 52)
}
pub(crate) fn model_headnode(e: &[u8]) -> i32 {
    i32_at(e, 36)
}
pub(crate) fn model_mins(e: &[u8]) -> [f32; 3] {
    [f32_at(e, 0), f32_at(e, 4), f32_at(e, 8)]
}
pub(crate) fn model_maxs(e: &[u8]) -> [f32; 3] {
    [f32_at(e, 12), f32_at(e, 16), f32_at(e, 20)]
}

pub(crate) fn bsp_header(data: &[u8]) -> Result<[Lump; 15], String> {
    if data.len() < 4 + 15 * 8 {
        return Err("file too small for BSP header".into());
    }
    let version = u32::from_le_bytes(data[0..4].try_into().unwrap());
    if version != BSP_VERSION {
        return Err(format!("expected BSP30, got version {version}"));
    }
    let mut lumps = [Lump {
        offset: 0,
        length: 0,
    }; 15];
    for (i, lump) in lumps.iter_mut().enumerate() {
        let o = 4 + i * 8;
        lump.offset = u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
        lump.length = u32::from_le_bytes(data[o + 4..o + 8].try_into().unwrap());
    }
    Ok(lumps)
}

/// Newell's method: polygon normal for the given winding (robust for
/// non-planar/collinear-adjacent rings).
pub(crate) fn newell_normal(verts: &[[f32; 3]]) -> [f32; 3] {
    let mut n = [0.0f32; 3];
    for i in 0..verts.len() {
        let a = verts[i];
        let b = verts[(i + 1) % verts.len()];
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    n
}

pub(crate) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn lump_table<'a>(
    data: &'a [u8],
    lump: Lump,
    elem_size: usize,
) -> Result<Table<'a>, String> {
    let start = lump.offset as usize;
    let end = start
        .checked_add(lump.length as usize)
        .ok_or("lump overflow")?;
    let bytes = data
        .get(start..end)
        .ok_or_else(|| format!("lump out of range {start}..{end}"))?;
    if elem_size == 0 || bytes.len() % elem_size != 0 {
        return Err(format!(
            "lump size {} not multiple of {}",
            bytes.len(),
            elem_size
        ));
    }
    Ok(Table {
        data: bytes,
        elem_size,
    })
}

pub(crate) fn tex_lump_bytes<'a>(data: &'a [u8], lump: Lump) -> &'a [u8] {
    let start = lump.offset as usize;
    let end = start.saturating_add(lump.length as usize).min(data.len());
    if start >= end {
        return &[];
    }
    &data[start..end]
}
