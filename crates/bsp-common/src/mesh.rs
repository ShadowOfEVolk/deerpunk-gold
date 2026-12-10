//! Render meshes from BSP models: submodel meshes, the physics trimesh and
//! the merged world mesh.

use std::path::Path;

use deerpunk_engine_sdk::engine::resource::mesh::Mesh;

use crate::miptex::{parse_miptex_names, skip_tool_texture};
use crate::records::*;
use crate::visual::world_visual;

/// Render mesh of an arbitrary BSP submodel (`#mesh:<index>`): triangulated
/// faces, per-vertex normal from the face plane, tiled texinfo UVs, plain
/// 32-byte prepacked vertices. Model 0 goes through [`world_visual`] instead
/// (per-texture groups with native UVs + lightmaps, 56-byte stride).
pub fn model_mesh(bsp_path: &Path, model_index: u32) -> Result<Mesh, String> {
    let data = std::fs::read(bsp_path).map_err(|e| format!("{}: {e}", bsp_path.display()))?;
    model_mesh_from_bytes(&data, model_index).map_err(|e| format!("{}: {e}", bsp_path.display()))
}

/// Physics collider mesh for the whole map: triangle soup over ALL BSP models
/// (worldspawn model 0 + brush submodels), concatenated into one
/// `(verts, indices)` pair in world coordinates (brush-submodel geometry is
/// baked in world space, so no per-entity transforms are needed).
///
/// Tessellation is reused from [`model_mesh_from_bytes`] per model (same
/// surfedges walk, Newell CCW winding, fan triangulation) instead of a second
/// hand-rolled walk. Tool-texture faces (clip, sky, trigger, …) are skipped
/// exactly like in the visual builder: for the current target map
/// (oldlifehome) the miptex list has no clip/sky/trigger textures, so the
/// filter is a no-op; maps that use CLIP brushes would need a physics-only
/// walk that keeps them.
pub fn map_trimesh(bsp_path: &Path) -> Result<(Vec<[f32; 3]>, Vec<u32>), String> {
    let data = std::fs::read(bsp_path).map_err(|e| format!("{}: {e}", bsp_path.display()))?;
    let lumps = bsp_header(&data)?;
    let models = lump_table(&data, lumps[LUMP_MODELS], MODEL_SIZE)?;

    let mut verts: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut models_kept = 0usize;
    for mi in 0..models.len() {
        match model_mesh_from_bytes(&data, mi as u32) {
            Ok(mesh) => {
                let base = verts.len() as u32;
                verts.extend_from_slice(&mesh.positions);
                indices.extend(mesh.indices.iter().map(|&ix| ix + base));
                models_kept += 1;
            }
            // A submodel without valid geometry (empty func_, bad face range)
            // is not fatal for the collider — skip it.
            Err(e) => log::warn!("[gold-bsp] trimesh: model {mi} skipped: {e}"),
        }
    }
    if indices.is_empty() {
        return Err("no geometry in any model".into());
    }
    log::info!(
        "[gold-bsp] map trimesh: {models_kept}/{} models, {} verts, {} tris",
        models.len(),
        verts.len(),
        indices.len() / 3
    );
    Ok((verts, indices))
}

/// Entities lump (lump 0, raw ents text) → key/value blocks, one per entity.

fn model_mesh_from_bytes(data: &[u8], model_index: u32) -> Result<Mesh, String> {
    let lumps = bsp_header(data)?;

    let planes = lump_table(data, lumps[LUMP_PLANES], PLANE_SIZE)?;
    let vertices = lump_table(data, lumps[LUMP_VERTEXES], 12)?;
    let texinfos = lump_table(data, lumps[LUMP_TEXINFO], TEXINFO_SIZE)?;
    let faces = lump_table(data, lumps[LUMP_FACES], FACE_SIZE)?;
    let edges = lump_table(data, lumps[LUMP_EDGES], EDGE_SIZE)?;
    let surfedges = lump_table(data, lumps[LUMP_SURFEDGES], 4)?;
    let models = lump_table(data, lumps[LUMP_MODELS], MODEL_SIZE)?;

    if model_index as usize >= models.len() {
        return Err(format!(
            "model {model_index} out of range ({} models)",
            models.len()
        ));
    }

    // Miptex names only (no image decode): tool textures (clip, sky, …) are
    // invisible and their faces are dropped.
    let miptex_names = parse_miptex_names(tex_lump_bytes(data, lumps[LUMP_TEXTURES]));

    // Face range of the requested model; for the world model fall back to
    // "everything before the first valid submodel range" on bad data (old
    // parser behavior).
    let m = models.get(model_index as usize).unwrap();
    let face_range = match face_range_of(m, faces.len()) {
        Some(r) => r,
        None if model_index == 0 => {
            log::warn!(
                "[gold-bsp] model0 face range invalid (firstface={}, numfaces={}); inferring",
                model_firstface(m),
                model_numfaces(m)
            );
            0..infer_world_face_end(&models, faces.len())
        }
        None => {
            return Err(format!(
                "model {model_index} face range invalid (firstface={}, numfaces={})",
                model_firstface(m),
                model_numfaces(m)
            ));
        }
    };

    let mut mesh = Mesh::empty();
    let mut faces_kept = 0u32;
    let mut faces_skipped = 0u32;

    for face_i in face_range.clone() {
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
        // Face plane normal; `side` selects the back face → flip.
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
            && miptex_names
                .get(miptex as usize)
                .and_then(|n| n.as_deref())
                .is_some_and(skip_tool_texture)
        {
            faces_skipped += 1;
            continue;
        }
        let s_vecs = texinfo_vecs(ti, 0);
        let t_vecs = texinfo_vecs(ti, 1);

        // Walk surfedges: `se >= 0` → edge `se` start vertex, else the reverse
        // edge's end vertex (BSP edge-orientation trick).
        let mut verts: Vec<[f32; 3]> = Vec::with_capacity(numedges);
        let mut face_ok = true;
        for se_i in first_edge..edge_end {
            let se = i32_at(surfedges.get(se_i).unwrap(), 0);
            let edge = edges.get(se.unsigned_abs() as usize);
            let Some(edge) = edge else {
                face_ok = false;
                break;
            };
            let v = if se >= 0 {
                u16_at(edge, 0)
            } else {
                u16_at(edge, 2)
            } as usize;
            match vertices.get(v) {
                Some(p) => verts.push([f32_at(p, 0), f32_at(p, 4), f32_at(p, 8)]),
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

        // Make the winding CCW around the face normal (current engine renders
        // front faces CCW — see `Mesh::cube`); BSP winding needs no assumed
        // convention, the Newell normal settles it.
        let poly_n = newell_normal(&verts);
        if dot(poly_n, n) < 0.0 {
            verts.reverse();
        }

        let base = mesh.positions.len() as u32;
        for p in &verts {
            mesh.positions.push(*p);
            mesh.normals.push(n);
            mesh.uvs.push([
                p[0] * s_vecs[0] + p[1] * s_vecs[1] + p[2] * s_vecs[2] + s_vecs[3],
                p[0] * t_vecs[0] + p[1] * t_vecs[1] + p[2] * t_vecs[2] + t_vecs[3],
            ]);
        }
        for i in 1..(verts.len() as u32 - 1) {
            mesh.indices
                .extend_from_slice(&[base, base + i, base + i + 1]);
        }
        faces_kept += 1;
    }

    if mesh.positions.is_empty() {
        return Err(format!(
            "no geometry in model {model_index} ({} faces skipped)",
            faces_skipped
        ));
    }

    // Prepack interleaved vertices at the engine `mesh` shader layout
    // (`#@vertex position float3, normal float3, uv float2` — 32-byte stride).
    // `Mesh3D::with_uri` resolution does not require it, but
    // `api.mesh.create_from_mesh` does, so fill it while we are here.
    mesh.vertex_size = 32;
    mesh.vertex_bytes.reserve(mesh.positions.len() * 32);
    for i in 0..mesh.positions.len() {
        for v in mesh.positions[i] {
            mesh.vertex_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in mesh.normals[i] {
            mesh.vertex_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in mesh.uvs[i] {
            mesh.vertex_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    mesh.ensure_local_bounds();

    log::info!(
        "[gold-bsp] {} model {model_index}: faces kept {} skipped {}, verts {}, tris {}",
        bsp_name(model_index),
        faces_kept,
        faces_skipped,
        mesh.positions.len(),
        mesh.indices.len() / 3
    );

    Ok(mesh)
}

/// `model_index` for the log line: 0 = "world", else the index.
fn bsp_name(model_index: u32) -> &'static str {
    if model_index == 0 {
        "world"
    } else {
        "model"
    }
}

pub(crate) fn face_range_of(model: &[u8], faces_len: usize) -> Option<std::ops::Range<usize>> {
    let first = model_firstface(model);
    let num = model_numfaces(model);
    if first < 0 || num <= 0 {
        return None;
    }
    let start = first as usize;
    let end = start.checked_add(num as usize)?;
    if end > faces_len {
        return None;
    }
    Some(start..end)
}

/// Old `world_face_range` fallback: world owns every face before the first
/// valid brush-model face range.
pub(crate) fn infer_world_face_end(models: &Table<'_>, faces_len: usize) -> usize {
    let mut end = faces_len;
    for m_i in 1..models.len() {
        let Some(m) = models.get(m_i) else { break };
        if let Some(r) = face_range_of(m, faces_len) {
            end = end.min(r.start);
        }
    }
    end
}

/// Legacy wrapper kept for existing callers (`#mesh:0`, tests): all
/// **model-0** texture groups' geometry concatenated into one
/// 56-byte-stride mesh (brush-submodel groups stay out — they render
/// through the per-entity visuals). UVs are wrapped (`.rem_euclid(1.0)`)
/// into [0, 1) per texture — a merged mesh cannot honor the per-group
/// albedo (every group samples its own texture), so this mesh is only for
/// geometry checks / a repeating dummy texture.
pub fn world_mesh(bsp_path: &Path) -> Result<Mesh, String> {
    let wv = world_visual(bsp_path)?;
    let mut mesh = Mesh::empty();
    for g in wv.groups.iter().filter(|g| g.model == 0) {
        let m = &g.mesh;
        let base = mesh.positions.len() as u32;
        mesh.positions.extend_from_slice(&m.positions);
        mesh.normals.extend_from_slice(&m.normals);
        mesh.uvs.extend(
            m.uvs
                .iter()
                .map(|&[u, v]| [u.rem_euclid(1.0), v.rem_euclid(1.0)]),
        );
        // Copy the prepacked vertices, patching the uv float2 (byte 24)
        // with the wrapped values.
        mesh.vertex_bytes.extend_from_slice(&m.vertex_bytes);
        for (i, &[u, v]) in m.uvs.iter().enumerate() {
            let o = (base as usize + i) * 56 + 24;
            mesh.vertex_bytes[o..o + 4].copy_from_slice(&u.rem_euclid(1.0).to_le_bytes());
            mesh.vertex_bytes[o + 4..o + 8].copy_from_slice(&v.rem_euclid(1.0).to_le_bytes());
        }
        mesh.indices.extend(m.indices.iter().map(|&ix| ix + base));
    }
    if !mesh.positions.is_empty() {
        mesh.vertex_size = 56;
        mesh.ensure_local_bounds();
    }
    Ok(mesh)
}
