//! World visual build: per-texture groups, face walk, lightmap atlas and
//! lightstyle animation, plus WAD resolution.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use deerpunk_engine_sdk::engine::resource::mesh::Mesh;
use deerpunk_engine_sdk::engine::texture_image::RgbaImage;

use crate::lightmap;
use crate::mesh::{face_range_of, infer_world_face_end};
use crate::miptex::{parse_miptex_entries, skip_tool_texture, MiptexEntry};
use crate::pvs;
use crate::records::*;
use crate::wad;

// ---------------------------------------------------------------------------
// World visual: per-texture model-0 meshes + lightmap atlas + lightstyles
// ---------------------------------------------------------------------------

/// One draw group of the BSP visual. Worldspawn groups are per
/// (texture, leaf): a face belongs to every leaf whose markfaces list
/// references it (shared faces duplicate into each leaf's group), and its
/// geometry is a range of [`WorldVisual::world_mesh`]. Brush-submodel
/// groups (model > 0) keep one mesh per texture ([`pvs::NO_BIN`] leaf —
/// they are not PVS-culled; they draw through per-entity `Mesh3D`).
pub struct TexGroup {
    /// BSP model index the faces came from (0 = worldspawn).
    pub model: u32,
    /// PVS leaf of the group ([`pvs::NO_BIN`] for brush-submodel groups,
    /// [`pvs::LEAF_ALWAYS`] for worldspawn faces no leaf references — they
    /// draw from every leaf's mask row).
    pub leaf: u32,
    /// Worldspawn groups: the group's first index into
    /// [`WorldVisual::world_mesh`] (mesh-relative). Brush groups ignore it.
    pub first_index: u32,
    /// Worldspawn groups: the group's index count in
    /// [`WorldVisual::world_mesh`]. Brush groups ignore it.
    pub index_count: u32,
    /// World-space AABB of the group's faces (the group's bbox column).
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// Brush-submodel groups only: their own mesh (uploaded separately,
    /// drawn per `BspModel` entity). Worldspawn groups carry an empty mesh.
    pub mesh: Mesh,
    /// Resolved miptex name this group samples (the `#tex:` loader fragment
    /// to bind). Fallback groups carry `<name>:missing`.
    pub texture: String,
    /// The group texture's native size in texels (UV space period).
    pub base_size: (u32, u32),
}

/// Mip levels the lightmap atlas GPU texture carries (base level included).
///
/// Evidence for the cap: the lightmap atlas is sampled exclusively by the
/// brush shader (`the brush shader`) with an explicit
/// LOD — `textureSampleLevel(.., u_sampler_linear, uv, 0.0)` — because the
/// atlas stacks the 4 style bands and mip selection must never bleed light
/// across band rows. Level 0 is the only level the sampler can ever
/// select, so the rest of the chain (1/3 of the atlas bytes on oldlifehome)
/// is pure VRAM and upload-time waste. `1` keeps the sampled image
/// pixel-identical; raise it only together with a shader change that makes
/// the sampler LOD-aware.
pub const LIGHTMAP_MAX_MIPS: u32 = 1;

/// Full BSP visual for the brush shader: one [`TexGroup`] per
/// (model, distinct resolved miptex) across ALL models (worldspawn +
/// brush submodels, sorted by `(model, texture)`), the shared lightmap
/// atlas and the lightstyle animation texture.
pub struct WorldVisual {
    /// Draw groups: worldspawn ones per (texture, leaf) as ranges of
    /// [`WorldVisual::world_mesh`], brush-submodel ones per texture with
    /// their own mesh.
    pub groups: Vec<TexGroup>,
    /// The ONE worldspawn mesh: every leaf group's geometry concatenated in
    /// group order — the `MultiMesh3D` mesh all worldspawn groups
    /// index into.
    pub world_mesh: Mesh,
    /// Load-time PVS plan (per-leaf visible-leaf masks + viewer-leaf tree).
    /// `None` when the map has no worldspawn geometry at all.
    pub pvs: Option<pvs::Pvs>,
    /// Lightmap atlas (RGB colored light, 4 style bands per face).
    /// `None` = the map has no lighting lump (bind a default white texture).
    pub lightmap: Option<RgbaImage>,
    /// Lightstyle "current values" texture: 64×1, texel s = style s
    /// brightness at tick 0 (the client re-uploads it every tick).
    pub lightstyles: RgbaImage,
    /// Per-style value curves (one entry per classic tick, peak-normalized).
    /// The CPU walks these and re-uploads the values texture every tick.
    pub style_curves: Vec<Vec<u8>>,
    /// Vertical UV stride between a face's stacked style slots (always 0.25).
    pub tile_slot_stride_v: f32,
    /// The lightmap atlas packs XASH deluxemap direction data in its right
    /// half (mesh UVs unchanged; the shader samples `uv * 0.5` for color and
    /// `uv * 0.5 + 0.5` for direction). Drives the material's `_Deluxe` prop.
    pub deluxe: bool,
}

/// Build the full BSP visual: per-(model, texture) meshes + lightmap atlas +
/// lightstyle texture. Model 0 = the worldspawn visual; `model > 0` groups
/// are brush-submodel geometry for replicated `BspModel` entities.

/// WADs the map needs: file names from the worldspawn `wad` key
/// (semicolon-separated; GoldSrc stores absolute paths, so only the file name
/// is used). Each name is searched in the gamedir root (`<bsp dir>/..`), then
/// beside the map, then the cwd; a map without a `wad` key loads no WADs.
/// Every distinct existing file is loaded once; lookups take the first hit
/// per name.
fn wad_files_for(bsp_path: &Path, data: &[u8]) -> Vec<wad::WadFile> {
    let dir = bsp_path.parent().unwrap_or(Path::new("."));
    let root = dir.parent();
    let mut names: Vec<String> = Vec::new();
    if let Ok(lumps) = bsp_header(data) {
        if let Ok(ents) = crate::entities::map_entities_from_bytes(data, &lumps) {
            for list in ents.iter().filter_map(|e| e.get("wad")) {
                for part in list.split(';') {
                    let basename = part.trim().rsplit(['/', '\\']).next().unwrap_or_default();
                    if let Some(name) = Path::new(basename).file_name().and_then(|s| s.to_str()) {
                        names.push(name.to_owned());
                    }
                }
            }
        }
    }

    let mut paths: Vec<PathBuf> = Vec::new();
    for name in &names {
        let mut cands: Vec<PathBuf> = Vec::new();
        if let Some(root) = root {
            cands.push(root.join(name));
        }
        cands.push(dir.join(name));
        cands.push(PathBuf::from(name));
        if let Some(hit) = cands.into_iter().find(|c| c.is_file()) {
            paths.push(hit);
        }
    }
    let mut seen = HashSet::new();
    paths.retain(|p| seen.insert(p.clone()));

    let mut wads = Vec::new();
    for p in &paths {
        match wad::WadFile::load(p) {
            Ok(w) => wads.push(w),
            Err(e) => log::warn!("[gold-bsp] wad '{}': {e}", p.display()),
        }
    }
    // No blanket "no wads resolved" warning: unresolved textures are
    // reported per-name by the callers (world_visual / texture_rgba), so a
    // map that needs no wads (all textures embedded) stays quiet.
    wads
}

pub fn world_visual(bsp_path: &Path) -> Result<WorldVisual, String> {
    world_visual_with_textures(bsp_path, |_, _, _, _| Ok(()))
}

/// Visit each distinct albedo during the visual build, before the WADs are
/// dropped. Hosts mounting external maps can populate their texture cache
/// without copying files into the gamedir or decoding every WAD per material.
/// The callback gets the group name, native width, height and sRGB RGBA8.
pub fn world_visual_with_textures(
    bsp_path: &Path,
    mut upload: impl FnMut(&str, u32, u32, &[u8]) -> Result<(), String>,
) -> Result<WorldVisual, String> {
    let data = std::fs::read(bsp_path).map_err(|e| format!("{}: {e}", bsp_path.display()))?;
    visual_from_snapshot(bsp_path, &data, |t| {
        upload(&t.name, t.width, t.height, &t.rgba)
    })
}

impl crate::BspResource {
    /// Geometry-only callers do not retain the decoded albedo set.
    pub fn visual(&self) -> Result<WorldVisual, String> {
        visual_from_snapshot(self.path(), self.bytes(), |_| Ok(()))
    }
    /// Keep decoded pixels for later publication on the graphics thread.
    pub fn prepare_visual(&self) -> Result<(WorldVisual, Vec<wad::WadTexture>), String> {
        let mut textures = Vec::new();
        let visual = visual_from_snapshot(self.path(), self.bytes(), |t| {
            textures.push(t);
            Ok(())
        })?;
        Ok((visual, textures))
    }
}

fn visual_from_snapshot(
    bsp_path: &Path,
    data: &[u8],
    upload: impl FnMut(wad::WadTexture) -> Result<(), String>,
) -> Result<WorldVisual, String> {
    let wads = wad_files_for(bsp_path, data);
    // Embedded XASH directions take precedence over the sidecar.
    let sidecar;
    let deluxe = if let Some(bytes) = lightmap::extra_deluxe_lump(data) {
        Some(bytes)
    } else {
        let p = bsp_path.with_extension("dlit");
        sidecar = std::fs::read(&p)
            .ok()
            .inspect(|_| log::info!("[gold-bsp] using sidecar {}", p.display()));
        sidecar.as_deref()
    };
    world_visual_from_bytes(data, &wads, deluxe, upload)
        .map_err(|e| format!("{}: {e}", bsp_path.display()))
}

/// Legacy wrapper kept for existing callers (`#mesh:0`, tests): all
/// **model-0** texture groups' geometry concatenated into one
/// 56-byte-stride mesh (brush-submodel groups stay out — they render
/// through the per-entity visuals). UVs are wrapped (`.rem_euclid(1.0)`)
/// into [0, 1) per texture — a merged mesh cannot honor the per-group
/// albedo (every group samples its own texture), so this mesh is only for

/// Per-face data collected by the all-models walk (parallel arrays per
/// face).
pub(crate) struct WalkFace {
    /// BSP model index the face belongs to (0 = worldspawn).
    pub(crate) model: u32,
    pub(crate) positions: Vec<[f32; 3]>,
    normal: [f32; 3],
    /// Texture coords in texel units, f64 (ZHLT fidelity — see
    /// [`lightmap`] module docs).
    s: Vec<f64>,
    t: Vec<f64>,
    /// Texture-space projection vectors (texel units; s and t) — the
    /// world-light trace hit test ([`world_light`]).
    pub(crate) vs: [f32; 4],
    pub(crate) vt: [f32; 4],
    miptex: i32,
    styles: [u8; 4],
    pub(crate) lightofs: i32,
    tex_special: bool,
}

/// Test-only stub walk face: the private fields are lightmap inputs the
/// PVS plan never reads.
#[cfg(test)]
pub(crate) fn walk_face_stub(model: u32) -> WalkFace {
    WalkFace {
        model,
        positions: Vec::new(),
        normal: [0.0; 3],
        s: Vec::new(),
        t: Vec::new(),
        vs: [0.0; 4],
        vt: [0.0; 4],
        miptex: 0,
        styles: [0; 4],
        lightofs: -1,
        tex_special: false,
    }
}

/// Face walk over ALL models (worldspawn + brush submodels), collecting
/// lightmap inputs per face in face order — shared by the visual builder
/// ([`world_visual`]) and the world-light sampler ([`WorldLight`]). Returns
/// the walk faces plus the global-face-index → walk-slot map (`u32::MAX` =
/// face not in the walk: out of range, malformed, or a tool texture).
pub(crate) fn walk_bsp_faces(
    data: &[u8],
    lumps: &[Lump; 15],
) -> Result<(Vec<WalkFace>, Vec<u32>), String> {
    let planes = lump_table(data, lumps[LUMP_PLANES], PLANE_SIZE)?;
    let vertices = lump_table(data, lumps[LUMP_VERTEXES], 12)?;
    let texinfos = lump_table(data, lumps[LUMP_TEXINFO], TEXINFO_SIZE)?;
    let faces = lump_table(data, lumps[LUMP_FACES], FACE_SIZE)?;
    let edges = lump_table(data, lumps[LUMP_EDGES], EDGE_SIZE)?;
    let surfedges = lump_table(data, lumps[LUMP_SURFEDGES], 4)?;
    let models = lump_table(data, lumps[LUMP_MODELS], MODEL_SIZE)?;
    let tex_lump = tex_lump_bytes(data, lumps[LUMP_TEXTURES]);

    if models.len() == 0 {
        return Err("BSP has no models".into());
    }
    // Face ranges per model: model 0 = worldspawn with the same fallback as
    // `model_mesh_from_bytes`; brush submodels take their stored range and
    // are skipped (with a warning) when invalid.
    let mut ranges: Vec<(u32, std::ops::Range<usize>)> = Vec::new();
    let m0 = models.get(0).unwrap();
    let world_range = match face_range_of(m0, faces.len()) {
        Some(r) => r,
        None => {
            log::warn!(
                "[gold-bsp] model0 face range invalid (firstface={}, numfaces={}); inferring",
                model_firstface(m0),
                model_numfaces(m0)
            );
            0..infer_world_face_end(&models, faces.len())
        }
    };
    ranges.push((0, world_range));
    for mi in 1..models.len() {
        let m = models.get(mi).unwrap();
        match face_range_of(m, faces.len()) {
            Some(r) => ranges.push((mi as u32, r)),
            None => {
                let first = model_firstface(m);
                let num = model_numfaces(m);
                // A well-formed empty submodel (e.g. an empty func_) is not
                // an error; only a genuinely broken range stays loud.
                if !(num == 0 && (0..=faces.len()).contains(&(first.max(0) as usize))) {
                    log::warn!(
                        "[gold-bsp] model {mi} face range invalid (firstface={first}, \
                         numfaces={num}); model skipped"
                    );
                }
            }
        }
    }

    let entries = parse_miptex_entries(tex_lump);

    // --- face walk over ALL models (mirrors `model_mesh_from_bytes`;
    //     collects LM inputs) ---
    let mut walk: Vec<WalkFace> = Vec::new();
    let mut face_to_walk = vec![u32::MAX; faces.len()];
    let mut faces_skipped = 0u32;
    for (model, face_i) in ranges
        .iter()
        .flat_map(|(m, r)| std::iter::repeat(*m).zip(r.clone()))
    {
        let Some(face) = faces.get(face_i) else {
            faces_skipped += 1;
            continue;
        };
        let numedges = face_numedges(face) as usize;
        if !(3..=MAX_FACE_EDGES).contains(&numedges)
            || !(0..=1).contains(&face_side(face))
            || face_planenum(face) < 0
            || face_planenum(face) as usize >= planes.len()
            || face_texinfo(face) < 0
            || face_texinfo(face) as usize >= texinfos.len()
        {
            faces_skipped += 1;
            continue;
        }
        let first_edge = face_firstedge(face) as usize;
        let Some(edge_end) = first_edge
            .checked_add(numedges)
            .filter(|&e| e <= surfedges.len())
        else {
            faces_skipped += 1;
            continue;
        };

        let plane = planes.get(face_planenum(face) as usize).unwrap();
        let mut n = plane_normal(plane);
        if face_side(face) != 0 {
            n = [-n[0], -n[1], -n[2]];
        }

        let Some(ti) = texinfos.get(face_texinfo(face) as usize) else {
            faces_skipped += 1;
            continue;
        };
        let miptex = texinfo_miptex(ti);
        if miptex >= 0
            && entries
                .get(miptex as usize)
                .and_then(|e| e.as_ref())
                .is_some_and(|m| skip_tool_texture(&m.name))
        {
            faces_skipped += 1;
            continue;
        }
        let s_vecs = texinfo_vecs(ti, 0);
        let t_vecs = texinfo_vecs(ti, 1);

        let mut verts: Vec<[f32; 3]> = Vec::with_capacity(numedges);
        let mut s_coords: Vec<f64> = Vec::with_capacity(numedges);
        let mut t_coords: Vec<f64> = Vec::with_capacity(numedges);
        let mut face_ok = true;
        for se_i in first_edge..edge_end {
            let se = i32_at(surfedges.get(se_i).unwrap(), 0);
            let Some(edge) = edges.get(se.unsigned_abs() as usize) else {
                face_ok = false;
                break;
            };
            let v = if se >= 0 {
                u16_at(edge, 0)
            } else {
                u16_at(edge, 2)
            } as usize;
            match vertices.get(v) {
                Some(p) => {
                    let (x, y, z) = (f32_at(p, 0), f32_at(p, 4), f32_at(p, 8));
                    verts.push([x, y, z]);
                    // f64 accumulation: the compiler (ZHLT, vec_t = double)
                    // computed lightmap extents from f64 dots of the same
                    // f32 inputs (see `lightmap` module docs).
                    s_coords.push(
                        x as f64 * s_vecs[0] as f64
                            + y as f64 * s_vecs[1] as f64
                            + z as f64 * s_vecs[2] as f64
                            + s_vecs[3] as f64,
                    );
                    t_coords.push(
                        x as f64 * t_vecs[0] as f64
                            + y as f64 * t_vecs[1] as f64
                            + z as f64 * t_vecs[2] as f64
                            + t_vecs[3] as f64,
                    );
                }
                None => {
                    face_ok = false;
                    break;
                }
            }
        }
        if !face_ok {
            faces_skipped += 1;
            continue;
        }

        // Make the winding CCW around the face normal (see
        // `model_mesh_from_bytes`); keep positions and texcoords parallel.
        let poly_n = newell_normal(&verts);
        if dot(poly_n, n) < 0.0 {
            verts.reverse();
            s_coords.reverse();
            t_coords.reverse();
        }

        // dface_t: styles[4] at byte 12, lightofs i32 at 16.
        let styles = [face[12], face[13], face[14], face[15]];
        let lightofs = i32_at(face, 16);

        face_to_walk[face_i] = walk.len() as u32;
        walk.push(WalkFace {
            model,
            positions: verts,
            normal: n,
            s: s_coords,
            t: t_coords,
            vs: s_vecs,
            vt: t_vecs,
            miptex,
            styles,
            lightofs,
            tex_special: i32_at(ti, 36) & 1 != 0,
        });
    }
    if walk.is_empty() {
        return Err(format!(
            "no geometry in any model ({} faces skipped)",
            faces_skipped
        ));
    }
    log::debug!(
        "[gold-bsp] face walk: {} kept, {} skipped (tool textures / malformed)",
        walk.len(),
        faces_skipped
    );
    Ok((walk, face_to_walk))
}

impl WalkFace {
    fn lightmap_sample(
        &self,
        vertex: usize,
        slot: Option<&lightmap::FaceLightmap>,
        atlas: Option<&lightmap::LmAtlas>,
        lighting_len: usize,
    ) -> ([f32; 2], [f32; 4]) {
        let unused = [lightmap::UNUSED_STYLE_ROW as f32; 4];
        let Some(atlas) = atlas else {
            return ([0.5, 0.5], unused);
        };
        if let Some(tile) = slot {
            return (
                lightmap::lm_uv(tile, atlas, self.s[vertex], self.t[vertex]),
                tile.styles.map(f32::from),
            );
        }
        // PXRad strips all-black styles but retains the current write
        // offset, which can be the end of the lump. Never sample the next
        // face's block. TEX_SPECIAL and -1 mean deliberately unlit.
        let stripped = !self.tex_special
            && self.styles == [255; 4]
            && (self.lightofs as usize) <= lighting_len;
        let uv = if stripped {
            atlas.black_uv
        } else {
            atlas.white_uv
        };
        (uv, unused)
    }
}

/// Build the whole visual from raw BSP bytes.
fn world_visual_from_bytes(
    data: &[u8],
    wads: &[wad::WadFile],
    deluxe_bytes: Option<&[u8]>,
    mut upload: impl FnMut(wad::WadTexture) -> Result<(), String>,
) -> Result<WorldVisual, String> {
    let lumps = bsp_header(data)?;
    let tex_lump = tex_lump_bytes(data, lumps[LUMP_TEXTURES]);
    let lighting_bytes = tex_lump_bytes(data, lumps[LUMP_LIGHTING]);
    let entries = parse_miptex_entries(tex_lump);
    let (walk, _face_to_walk) = walk_bsp_faces(data, &lumps)?;

    // --- PVS leaf plan: per-face leaf lists (the BSP's own face→leaf
    // membership) + per-leaf visible-leaf masks (load-time precompute,
    // see `pvs`) ---
    let plan = pvs::build_pvs_plan(data, &lumps, &walk, &_face_to_walk);

    // --- texture groups: worldspawn ones per (texture, leaf) — a shared
    // face duplicates into each referencing leaf's group, faces no leaf
    // references form the "always" group — and brush-submodel ones per
    // texture. Sorted by (model, texture, leaf): the worldspawn groups'
    // order IS their mask-bit order (the client maps leaf rows to these
    // bit indices). ---
    // Group key = the resolved texture's own name (wad entry / BSP-embedded
    // entry). Unresolvable names form per-name fallback groups
    // `<name>:missing` sampling a 1×1 white via the loader.
    struct GroupInfo {
        width: u32,
        height: u32,
        faces: Vec<usize>,
    }
    let mut groups: std::collections::BTreeMap<(u32, String, u32), GroupInfo> = Default::default();
    // Resolution cache by lowercase entry name.
    let mut resolved: HashMap<String, (String, u32, u32)> = HashMap::new();
    for (fi, f) in walk.iter().enumerate() {
        let entry = (f.miptex >= 0)
            .then(|| entries.get(f.miptex as usize).and_then(|e| e.as_ref()))
            .flatten();
        let (texture, w, h) = match entry.filter(|e| !e.name.is_empty()) {
            Some(e) => {
                let key = e.name.to_ascii_lowercase();
                use std::collections::hash_map::Entry;
                match resolved.entry(key) {
                    Entry::Occupied(hit) => hit.get().clone(),
                    Entry::Vacant(slot) => {
                        let info = if let Some(t) = resolve_entry_pixels(e, tex_lump, wads)
                            .filter(|t| t.width != 0 && t.height != 0)
                        {
                            let info = (t.name.clone(), t.width, t.height);
                            upload(t)?;
                            info
                        } else {
                            let name = format!("{}:missing", e.name);
                            log::warn!("[gold-bsp] missing texture '{}'", e.name);
                            upload(wad::WadTexture {
                                name: name.clone(),
                                width: 1,
                                height: 1,
                                rgba: vec![255; 4],
                            })?;
                            (name, 1, 1)
                        };
                        slot.insert(info).clone()
                    }
                }
            }
            // Unknown/unreadable miptex index: name reported as `<unnamed>`.
            None => {
                let name = "unnamed:missing";
                if !resolved.contains_key(name) {
                    upload(wad::WadTexture {
                        name: name.into(),
                        width: 1,
                        height: 1,
                        rgba: vec![255; 4],
                    })?;
                    resolved.insert(name.into(), (name.into(), 1, 1));
                }
                (name.to_owned(), 1, 1)
            }
        };
        let leaf_keys: Vec<u32> = if f.model != 0 {
            vec![pvs::NO_BIN]
        } else {
            let leafs = &plan.face_leafs[fi];
            if leafs.is_empty() {
                vec![pvs::LEAF_ALWAYS]
            } else {
                leafs.clone()
            }
        };
        for leaf in leaf_keys {
            groups
                .entry((f.model, texture.clone(), leaf))
                .or_insert_with(|| GroupInfo {
                    width: w,
                    height: h,
                    faces: Vec::new(),
                })
                .faces
                .push(fi);
        }
    }

    // --- lightmap stage ---
    // The walk covers every model, so the lightofs-delta chain in
    // `build_lightmaps` runs to the end of the lighting lump; only the map's
    // very last lit face lacks a next-face measurement (keeps its projected
    // tile, as any tail face did before).
    let (lm_slots, lm_atlas) = build_lightmaps(&walk, lighting_bytes, deluxe_bytes);

    // --- mesh assembly: leaf groups append into the ONE worldspawn mesh
    // (each records its index range + bbox — the `MultiMesh3D` group
    // columns); brush-submodel groups keep one mesh per texture
    // (`Mesh::lightmap_uvs`/`lightmap_styles` stay empty — the brush shader
    // consumes the prepacked bytes). Native UVs: texcoord / texsize, may
    // exceed [0, 1] — the repeat sampler tiles.
    let mut tex_groups: Vec<TexGroup> = Vec::with_capacity(groups.len());
    let mut world_mesh = Mesh::empty();
    for ((model, texture, leaf), info) in &groups {
        let (tw, th) = (info.width as f64, info.height as f64);
        if *model == 0 {
            // Worldspawn leaf group: append into the shared mesh.
            let first_index = world_mesh.indices.len() as u32;
            let (mut gmin, mut gmax) = ([f32::MAX; 3], [f32::MIN; 3]);
            for &fi in &info.faces {
                let f = &walk[fi];
                let base = world_mesh.positions.len() as u32;
                let lm = lm_slots[fi].as_ref();
                for v in 0..f.positions.len() {
                    let u = (f.s[v] / tw) as f32;
                    let vv = (f.t[v] / th) as f32;
                    let (lmu, rows) =
                        f.lightmap_sample(v, lm, lm_atlas.as_ref(), lighting_bytes.len());
                    let p = &f.positions[v];
                    for a in 0..3 {
                        gmin[a] = gmin[a].min(p[a]);
                        gmax[a] = gmax[a].max(p[a]);
                    }
                    world_mesh.positions.push(*p);
                    world_mesh.normals.push(f.normal);
                    world_mesh.uvs.push([u, vv]);
                    world_mesh
                        .vertex_bytes
                        .extend_from_slice(&p[0].to_le_bytes());
                    world_mesh
                        .vertex_bytes
                        .extend_from_slice(&p[1].to_le_bytes());
                    world_mesh
                        .vertex_bytes
                        .extend_from_slice(&p[2].to_le_bytes());
                    for c in f.normal {
                        world_mesh.vertex_bytes.extend_from_slice(&c.to_le_bytes());
                    }
                    world_mesh.vertex_bytes.extend_from_slice(&u.to_le_bytes());
                    world_mesh.vertex_bytes.extend_from_slice(&vv.to_le_bytes());
                    world_mesh
                        .vertex_bytes
                        .extend_from_slice(&lmu[0].to_le_bytes());
                    world_mesh
                        .vertex_bytes
                        .extend_from_slice(&lmu[1].to_le_bytes());
                    for c in rows {
                        world_mesh.vertex_bytes.extend_from_slice(&c.to_le_bytes());
                    }
                }
                for i in 1..(f.positions.len() as u32 - 1) {
                    world_mesh
                        .indices
                        .extend_from_slice(&[base, base + i, base + i + 1]);
                }
            }
            debug_assert_eq!(
                world_mesh.vertex_bytes.len(),
                world_mesh.positions.len() * 56
            );
            tex_groups.push(TexGroup {
                model: *model,
                leaf: *leaf,
                first_index,
                index_count: world_mesh.indices.len() as u32 - first_index,
                bounds_min: gmin,
                bounds_max: gmax,
                mesh: Mesh::empty(),
                texture: texture.clone(),
                base_size: (info.width, info.height),
            });
            continue;
        }
        // Brush submodel group: its own mesh.
        let mut mesh = Mesh::empty();
        let (mut gmin, mut gmax) = ([f32::MAX; 3], [f32::MIN; 3]);
        for &fi in &info.faces {
            let f = &walk[fi];
            let base = mesh.positions.len() as u32;
            let lm = lm_slots[fi].as_ref();
            for v in 0..f.positions.len() {
                let u = (f.s[v] / tw) as f32;
                let vv = (f.t[v] / th) as f32;
                let (lmu, rows) = f.lightmap_sample(v, lm, lm_atlas.as_ref(), lighting_bytes.len());
                let p = &f.positions[v];
                for a in 0..3 {
                    gmin[a] = gmin[a].min(p[a]);
                    gmax[a] = gmax[a].max(p[a]);
                }
                mesh.positions.push(*p);
                mesh.normals.push(f.normal);
                mesh.uvs.push([u, vv]);
                mesh.vertex_bytes.extend_from_slice(&p[0].to_le_bytes());
                mesh.vertex_bytes.extend_from_slice(&p[1].to_le_bytes());
                mesh.vertex_bytes.extend_from_slice(&p[2].to_le_bytes());
                for c in f.normal {
                    mesh.vertex_bytes.extend_from_slice(&c.to_le_bytes());
                }
                mesh.vertex_bytes.extend_from_slice(&u.to_le_bytes());
                mesh.vertex_bytes.extend_from_slice(&vv.to_le_bytes());
                mesh.vertex_bytes.extend_from_slice(&lmu[0].to_le_bytes());
                mesh.vertex_bytes.extend_from_slice(&lmu[1].to_le_bytes());
                for c in rows {
                    mesh.vertex_bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            for i in 1..(f.positions.len() as u32 - 1) {
                mesh.indices
                    .extend_from_slice(&[base, base + i, base + i + 1]);
            }
        }
        debug_assert_eq!(mesh.vertex_bytes.len(), mesh.positions.len() * 56);
        mesh.vertex_size = 56;
        mesh.ensure_local_bounds();
        tex_groups.push(TexGroup {
            model: *model,
            leaf: *leaf,
            first_index: 0,
            index_count: mesh.indices.len() as u32,
            bounds_min: gmin,
            bounds_max: gmax,
            mesh,
            texture: texture.clone(),
            base_size: (info.width, info.height),
        });
    }
    world_mesh.vertex_size = 56;
    world_mesh.ensure_local_bounds();

    let verts: usize = tex_groups
        .iter()
        .filter(|g| g.model == 0)
        .map(|g| g.index_count as usize)
        .sum::<usize>()
        .max(world_mesh.positions.len());
    let _ = verts;
    let tris: usize = world_mesh.indices.len() / 3
        + tex_groups
            .iter()
            .filter(|g| g.model != 0)
            .map(|g| g.mesh.indices.len() / 3)
            .sum::<usize>();
    let world_groups = tex_groups.iter().filter(|g| g.model == 0).count();
    let brush_faces = walk.iter().filter(|f| f.model != 0).count();
    let always_groups = tex_groups
        .iter()
        .filter(|g| g.model == 0 && g.leaf == pvs::LEAF_ALWAYS)
        .count();
    log::info!(
        "[gold-bsp] world visual: {} faces walked ({} brush), {} texture groups \
         ({} world leaf groups, {} always, {} brush), worldspawn verts {}, tris {}, \
         lm atlas {:?}, lm tiles {}, multi-style faces {}",
        walk.len(),
        brush_faces,
        tex_groups.len(),
        world_groups - always_groups,
        always_groups,
        tex_groups.len() - world_groups,
        world_mesh.positions.len(),
        world_mesh.indices.len() / 3,
        lm_atlas.as_ref().map(|a| (a.width, a.height)),
        lm_slots.iter().flatten().count(),
        lm_slots.iter().flatten().filter(|l| l.nstyles > 1).count(),
    );
    let _ = tris;

    let style_curves = lightmap::default_style_curves();
    let tick0: Vec<u8> = style_curves.iter().map(|c| c[0]).collect();

    let deluxe = lm_atlas.as_ref().map_or(false, |a| a.deluxe);
    Ok(WorldVisual {
        groups: tex_groups,
        world_mesh,
        pvs: plan.pvs,
        lightmap: lm_atlas.map(|a| RgbaImage {
            width: a.width,
            height: a.height,
            pixels: a.pixels,
            // Sampled at explicit LOD 0 only (see `LIGHTMAP_MAX_MIPS`).
            max_mips: Some(LIGHTMAP_MAX_MIPS),
        }),
        lightstyles: lightmap::values_texture(&tick0),
        style_curves,
        tile_slot_stride_v: 0.25,
        deluxe,
    })
}

/// Resolve exactly the miptex selected by the face. GoldSrc marks animation
/// with a prefix, not a numeric suffix: WALL01 and WALL02 are distinct assets.
fn resolve_entry_pixels(
    entry: &MiptexEntry,
    tex_lump: &[u8],
    wads: &[wad::WadFile],
) -> Option<wad::WadTexture> {
    match entry.embedded_ofs {
        Some(ofs) => {
            let palette = wads.first().and_then(|w| w.fallback_palette.as_ref());
            wad::decode_bsp_miptex(tex_lump, ofs, palette).ok()
        }
        None => wads.iter().find_map(|w| w.get(&entry.name)).cloned(),
    }
}

/// Lightmap stage part 1: extents → block-size reconciliation → per-face
/// style slots. Shared by the atlas packer ([`build_lightmaps`]) and the
/// world-light sampler ([`WorldLight`]): one slot per walk face (`None` =
/// face without lightmap data) plus the decoded lighting lump (`None` when
/// the map has no lighting lump). `walk` covers every BSP model — the
/// lighting lump packs all of them face-by-face in the same order, so the

pub(crate) fn measure_lightmaps<'a>(
    walk: &[WalkFace],
    lighting_bytes: &'a [u8],
) -> (
    Vec<Option<lightmap::FaceLightmap>>,
    Option<lightmap::Lighting<'a>>,
) {
    use lightmap::{calc_extents, FaceLightmap, Lighting, LmExtents, UNUSED_STYLE_ROW};

    // Faces that actually own a lighting block: `lightofs >= 0` AND at
    // least one style slot. ZHLT also emits lightofs ≥ 0 on styleless
    // faces (60 in oldlifehome) without writing a block — they must not
    // join the lightofs delta chain below.
    let lit: Vec<usize> = walk
        .iter()
        .enumerate()
        .filter(|(_, f)| f.lightofs >= 0 && style_count(&f.styles) > 0)
        .map(|(i, _)| i)
        .collect();

    // Projection first (f64 texture coords, plain floor/ceil — ZHLT math).
    let mut extents: Vec<Option<LmExtents>> =
        walk.iter().map(|f| calc_extents(&f.s, &f.t)).collect();

    // Detect the lump layout: RGB colored lighting (3 bytes/texel — this
    // pipeline's BSPs carry it inline) vs mono GoldSrc (1 byte/texel). The
    // lump packs lit faces' blocks face-by-face, so the gap to the next lit
    // face's lightofs votes on bytes-per-texel.
    let mut rgb_votes = 0u32;
    let mut mono_votes = 0u32;
    for pair in lit.windows(2) {
        let (i, j) = (pair[0], pair[1]);
        let (Some(ei), Some(_ej)) = (extents[i].as_ref(), extents[j].as_ref()) else {
            continue;
        };
        let nst = style_count(&walk[i].styles);
        if nst == 0 {
            continue;
        }
        let delta = (walk[j].lightofs - walk[i].lightofs) as i64;
        if delta <= 0 {
            continue;
        }
        let q = delta / nst as i64;
        let area = (ei.width as i64) * (ei.height as i64);
        if q <= 0 {
            continue;
        }
        if q * 2 >= area * 5 {
            rgb_votes += 1;
        } else {
            mono_votes += 1;
        }
    }
    if lighting_bytes.is_empty() {
        return (vec![None; walk.len()], None);
    }
    let rgb = if rgb_votes + mono_votes > 0 {
        rgb_votes >= mono_votes
    } else {
        // No measurable gaps: pick whichever layout roughly fills the lump.
        let total: u64 = walk
            .iter()
            .enumerate()
            .filter(|(i, _)| lit.binary_search(i).is_ok())
            .filter_map(|(i, f)| {
                extents[i]
                    .as_ref()
                    .map(|e| e.width as u64 * e.height as u64 * style_count(&f.styles) as u64)
            })
            .sum();
        (total * 3).abs_diff(lighting_bytes.len() as u64)
            <= total.abs_diff(lighting_bytes.len() as u64)
    };
    let lighting = Lighting {
        data: lighting_bytes,
        rgb,
    };
    let bpt = lighting.bytes_per_texel() as i64;

    // Exact texel count per face from the lightofs gap (the lump is packed
    // sequentially in face order).
    let mut measured: Vec<Option<u64>> = vec![None; walk.len()];
    for pair in lit.windows(2) {
        let (i, j) = (pair[0], pair[1]);
        let nst = style_count(&walk[i].styles) as i64;
        if nst == 0 {
            continue;
        }
        let delta = (walk[j].lightofs - walk[i].lightofs) as i64;
        if delta > 0 && delta % (nst * bpt) == 0 {
            measured[i] = Some((delta / (nst * bpt)).max(0) as u64);
        }
    }
    // The map's very last lit face has no next face to measure against and
    // keeps its projected tile.

    let mut slots: Vec<Option<FaceLightmap>> = Vec::with_capacity(walk.len());
    let mut styles_seen: [u32; 64] = [0; 64];
    let mut multi_style = 0u32;
    let mut unreconciled = 0u32;
    for (i, f) in walk.iter().enumerate() {
        let nst = style_count(&f.styles);
        let (Some(ext), true) = (extents[i].take(), nst > 0 && f.lightofs >= 0) else {
            slots.push(None);
            continue;
        };
        let mut ext = ext;
        if let Some(texels) = measured[i] {
            if !lightmap::reconcile(&mut ext, texels) {
                unreconciled += 1;
                log::warn!(
                    "[gold-bsp] face {}: lightmap block {} texels/style does not match \
                     projected {}x{} tile; keeping projection",
                    i,
                    texels,
                    ext.width,
                    ext.height
                );
            }
        }
        let mut styles = [UNUSED_STYLE_ROW; 4];
        for (k, &s) in f.styles.iter().enumerate() {
            if k >= nst {
                break;
            }
            // Lightstyle row index; clamp pathological values into the 64
            // rows the texture provides.
            let row = s.min(lightmap::UNUSED_STYLE_ROW);
            styles[k] = row;
            styles_seen[row as usize] += 1;
        }
        if nst > 1 {
            multi_style += 1;
        }
        slots.push(Some(FaceLightmap {
            atlas_x: 0,
            atlas_y: 0,
            width: ext.width,
            height: ext.height,
            texturemins: [ext.texturemins[0] as i32, ext.texturemins[1] as i32],
            styles,
            nstyles: nst,
            block_ofs: f.lightofs as usize,
        }));
    }
    if unreconciled > 0 {
        log::warn!(
            "[gold-bsp] {} faces kept their projected lightmap tile",
            unreconciled
        );
    }
    log::debug!(
        "[gold-bsp] lightmaps: {} tiles ({} with >1 style), lighting {} bytes/texel, \
         style histogram {:?}",
        slots.iter().flatten().count(),
        multi_style,
        if rgb { 3 } else { 1 },
        styles_seen
            .iter()
            .enumerate()
            .filter(|(_, &c)| c > 0)
            .map(|(s, c)| (s, c))
            .collect::<Vec<_>>(),
    );

    (slots, Some(lighting))
}

/// Lightmap stage part 2: pack the measured per-face slots into the band
/// atlas (`None` for a map without a lighting lump — all slots `None`).
fn build_lightmaps<'a>(
    walk: &[WalkFace],
    lighting_bytes: &'a [u8],
    deluxe_bytes: Option<&'a [u8]>,
) -> (
    Vec<Option<lightmap::FaceLightmap>>,
    Option<lightmap::LmAtlas>,
) {
    let (mut slots, lighting) = measure_lightmaps(walk, lighting_bytes);
    let atlas = lighting.and_then(|l| lightmap::LmAtlas::build(&mut slots, &l, deluxe_bytes));
    (slots, atlas)
}

#[cfg(test)]
#[test]
fn stripped_bake_is_black_but_special_and_unlit_faces_stay_white() {
    let mut face = walk_face_stub(1);
    face.styles = [255; 4];
    let data = [1, 2, 3];
    for deluxe in [None, Some(&data[..])] {
        let (_, atlas) = build_lightmaps(&[], &data, deluxe);
        let atlas = atlas.unwrap();
        let sample = |f: &WalkFace, expected: u8| {
            let ([u, v], _) = f.lightmap_sample(0, None, Some(&atlas), data.len());
            let x = (u * atlas.uv_width as f32) as usize;
            let y = (v * atlas.height as f32) as usize;
            for band in 0..4 {
                let row = y + band * atlas.slot_h as usize;
                let offset = (row * atlas.width as usize + x) * 4;
                assert_eq!(&atlas.pixels[offset..offset + 3], &[expected; 3]);
            }
        };
        face.tex_special = false;
        face.lightofs = -1;
        sample(&face, 255);
        face.lightofs = 0;
        sample(&face, 0);
        face.lightofs = data.len() as i32;
        sample(&face, 0);
        face.tex_special = true;
        sample(&face, 255);
    }
    face.tex_special = false;
    let (_, atlas) = build_lightmaps(&[face], &[], None);
    assert!(atlas.is_none(), "no lighting lump uses the white material");
}

/// Number of leading style slots carrying data (255 = unused).
fn style_count(styles: &[u8; 4]) -> usize {
    styles.iter().take_while(|&&s| s != 255).count()
}

/// `#tex:<name>` payload: the single named texture as an RGBA image
/// Quantize a texture to the smallest power-of-two SQUARE bucket (64..1024)
/// that fits both axes, nearest-resampled. The engine's texture pool keeps
/// one array per distinct size (8 classes) and WAD textures come in arbitrary
/// sizes; square buckets keep the pool within budget. UVs stay in ORIGINAL
/// texel space (`texcoord / original_size`) — this is a content transform
/// only: the normalized UV maps onto the bucket the same way it mapped onto
/// the original, so tiling periods are preserved.
fn pot_bucket(t: &mut wad::WadTexture) {
    let b = [64u32, 128, 256, 512, 1024]
        .into_iter()
        .find(|&p| p >= t.width.max(t.height))
        .unwrap_or(1024);
    if t.width == b && t.height == b {
        return;
    }
    let (bw, bh) = (b, b);
    let mut out = vec![0u8; (bw * bh * 4) as usize];
    for y in 0..bh {
        let sy = (y as u64 * t.height as u64 / bh as u64) as u32;
        for x in 0..bw {
            let sx = (x as u64 * t.width as u64 / bw as u64) as u32;
            let s = ((sy * t.width + sx) * 4) as usize;
            let dd = ((y * bw + x) * 4) as usize;
            out[dd..dd + 4].copy_from_slice(&t.rgba[s..s + 4]);
        }
    }
    t.width = bw;
    t.height = bh;
    t.rgba = out;
}

/// Serve one group texture as `bsp://…#tex:<name>` (case-insensitive miptex
/// lookup). Unresolvable names serve a 1×1
/// white texture — fallback TexGroups are named `<name>:missing`, and the
/// loader cannot (and need not) tell those apart from any other unknown name.
pub(crate) fn texture_rgba(bsp_path: &Path, name: &str) -> Result<RgbaImage, String> {
    let data = std::fs::read(bsp_path).map_err(|e| format!("{}: {e}", bsp_path.display()))?;
    let wads = wad_files_for(bsp_path, &data);
    let lumps = bsp_header(&data).map_err(|e| format!("{}: {e}", bsp_path.display()))?;
    let tex_lump = tex_lump_bytes(&data, lumps[LUMP_TEXTURES]);
    let entry = parse_miptex_entries(tex_lump)
        .into_iter()
        .flatten()
        .find(|e| e.name.eq_ignore_ascii_case(name));
    let tex = entry.and_then(|e| resolve_entry_pixels(&e, tex_lump, &wads));
    Ok(match tex {
        Some(mut t) if t.width != 0 && t.height != 0 => {
            pot_bucket(&mut t);
            RgbaImage {
                width: t.width,
                height: t.height,
                pixels: t.rgba,
                max_mips: None,
            }
        }
        _ => {
            log::warn!(
                "[gold-bsp] bsp://{}#tex:{name}: texture not found; serving 64×64 white",
                bsp_path.display()
            );
            RgbaImage {
                width: 64,
                height: 64,
                pixels: vec![255; 64 * 64 * 4],
                max_mips: None,
            }
        }
    })
}
