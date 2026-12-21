//! Asset-backed tests read the gamedir from `GOLD_GAMEDIR` and skip when unset.

use crate::entities::{map_entities, map_model_bounds};
use crate::loaders::bsp::{parse_query, BspQuery};
use crate::mesh::model_mesh;
use crate::records::*;
use crate::visual::{texture_rgba, world_visual};
use crate::*;

/// Fixture map under `$GOLD_GAMEDIR`; `None` when the env var is unset.
fn test_bsp() -> Option<std::path::PathBuf> {
    Some(std::path::Path::new(&std::env::var("GOLD_GAMEDIR").ok()?).join("maps/oldlifehome.bsp"))
}

#[test]
fn model_bounds_faceless_triggers() {
    let Some(path) = test_bsp() else {
        eprintln!("skipping: GOLD_GAMEDIR unset");
        return;
    };
    if !path.is_file() {
        eprintln!("skipping: {} absent", path.display());
        return;
    }
    let bounds = map_model_bounds(&path).expect("map_model_bounds");
    assert!(!bounds.is_empty(), "at least the worldspawn model");
    // GoldSrc keeps valid mins/maxs even for face-less trigger models:
    // every model's bounds must be non-degenerate and mins <= maxs.
    let faceless = models_with_numfaces(&path);
    for (i, &(mins, maxs)) in bounds.iter().enumerate() {
        for a in 0..3 {
            assert!(mins[a] <= maxs[a], "model {i}: mins > maxs on axis {a}");
            assert!(
                mins[a] < maxs[a] || mins[(a + 1) % 3] < maxs[(a + 1) % 3],
                "model {i}: fully degenerate bounds"
            );
        }
    }
    // The map is known to have face-less trigger submodels — and those
    // carry real bounds too (the reason this loader exists).
    assert!(
        bounds.len() > 1,
        "expected brush submodels, got {} models",
        bounds.len()
    );
    assert!(
        faceless.iter().any(|&i| i < bounds.len()),
        "expected at least one face-less trigger model"
    );
}

/// Model indices with `numfaces == 0` (face-less trigger models).
fn models_with_numfaces(path: &std::path::Path) -> Vec<usize> {
    let data = std::fs::read(path).unwrap();
    let lumps = bsp_header(&data).unwrap();
    let models = lump_table(&data, lumps[LUMP_MODELS], MODEL_SIZE).unwrap();
    (0..models.len())
        .filter(|&i| model_numfaces(models.get(i).unwrap()) == 0)
        .collect()
}

/// Byte offsets within the 56-byte prepacked vertex.
const LM_UV_OFF: usize = 32;
const LM_STYLES_OFF: usize = 40;

#[test]
fn world_visual_oldlifehome() {
    let Some(path) = test_bsp() else {
        eprintln!("skipping: GOLD_GAMEDIR unset");
        return;
    };
    if !path.is_file() {
        eprintln!("skipping: {} absent", path.display());
        return;
    }
    // BSP30 version word.
    let data = std::fs::read(&path).unwrap();
    assert!(data.len() >= 4);
    assert_eq!(
        u32::from_le_bytes(data[0..4].try_into().unwrap()),
        30,
        "expected BSP30 version"
    );

    let wv = world_visual(&path).expect("world_visual");
    // Worldspawn groups split by texture and visible leaf, brush groups by model and texture.
    assert!(
        wv.groups.len() >= 28,
        "expected ~30 world textures plus brush groups, got {}",
        wv.groups.len()
    );
    assert!(
        wv.groups
            .windows(2)
            .all(|w| (w[0].model, w[0].texture.as_str(), w[0].leaf)
                < (w[1].model, w[1].texture.as_str(), w[1].leaf)),
        "groups must be sorted by (model, texture, leaf)"
    );
    assert!(
        wv.groups
            .iter()
            .all(|g| g.model == 0 || g.leaf == pvs::NO_BIN),
        "brush-submodel groups are not PVS'd"
    );
    assert!(
        wv.groups
            .iter()
            .all(|g| g.leaf != pvs::NO_BIN || g.model > 0),
        "worldspawn groups carry a real leaf"
    );
    assert!(
        wv.pvs.as_ref().is_some_and(|p| p.num_clusters >= 1),
        "the plan always carries a PVS (oldlifehome has VIS)"
    );
    assert!(
        wv.groups.iter().any(|g| g.model == 0),
        "worldspawn groups present"
    );
    assert!(
        wv.groups.iter().any(|g| g.model > 0),
        "brush submodel groups present"
    );
    let mut world_groups = 0usize;
    let mut world_verts = 0usize;
    let mut brush_verts = 0usize;
    let mut saw_uv_over_1 = false;
    // Worldspawn groups are ranges of the ONE worldspawn mesh: ranges
    // tile the index buffer contiguously in group order.
    let mut next_first = 0u32;
    for g in &wv.groups {
        assert!(!g.texture.is_empty(), "group texture name");
        if g.model == 0 {
            world_groups += 1;
            world_verts += g.index_count as usize;
            assert_eq!(g.first_index, next_first, "ranges tile in group order");
            next_first = g.first_index + g.index_count;
            assert!(g.index_count >= 3, "group {} has no triangles", g.texture);
            assert!(
                g.bounds_min[0] <= g.bounds_max[0],
                "group {} bbox",
                g.texture
            );
        } else {
            brush_verts += g.mesh.positions.len();
            assert!(
                !g.mesh.indices.is_empty(),
                "group {} has no triangles",
                g.texture
            );
        }
        assert_eq!(wv.world_mesh.vertex_size, 56, "prepacked stride");
        assert_eq!(
            wv.world_mesh.vertex_bytes.len(),
            wv.world_mesh.positions.len() * 56,
            "56-byte prepacked stride covers the whole worldspawn mesh"
        );
        // SoA lightmap fields stay empty: the shader reads the prepacked bytes.
        assert!(wv.world_mesh.lightmap_uvs.is_empty());
        assert!(wv.world_mesh.lightmap_styles.is_empty());
        // Native UVs: texcoord / texsize — tiling space, values may
        // exceed [0, 1]. Worldspawn groups share the one mesh (vertex
        // offsets are per face, not per range), so their UVs are checked
        // over the whole mesh below; brush groups check their own.
        if g.model != 0 {
            for &[u, v] in &g.mesh.uvs {
                assert!(u.is_finite() && v.is_finite(), "group {} uv", g.texture);
                if u > 1.0 || v > 1.0 {
                    saw_uv_over_1 = true;
                }
            }
        }
    }
    assert!(world_groups > 0 && world_verts > 0);
    assert_eq!(next_first as usize, wv.world_mesh.indices.len());
    for &[u, v] in &wv.world_mesh.uvs {
        assert!(u.is_finite() && v.is_finite());
        if u > 1.0 || v > 1.0 {
            saw_uv_over_1 = true;
        }
    }
    assert!(brush_verts > 0, "brush submodels carry geometry");
    assert!(
        saw_uv_over_1,
        "oldlifehome must tile: some native uv should exceed [0, 1]"
    );
    eprintln!(
        "oldlifehome.bsp: {} texture groups ({} world leaf groups): {:?}",
        wv.groups.len(),
        world_groups,
        wv.groups
            .iter()
            .map(|g| g.texture.as_str())
            .collect::<Vec<_>>()
    );

    // The one worldspawn mesh carries every leaf group's geometry
    // (brush submodels render through their own meshes).
    assert_eq!(wv.world_mesh.vertex_size, 56);
    assert_eq!(
        wv.world_mesh.positions.len() * 56,
        wv.world_mesh.vertex_bytes.len()
    );

    // Lightmap atlas: this map HAS a lighting lump (RGB colored light).
    let lm = wv.lightmap.expect("oldlifehome has a lighting lump");
    assert!(lm.width > 0 && lm.height > 0);
    assert_eq!(lm.height % 4, 0, "4 style bands stacked vertically");
    assert_eq!(lm.pixels.len(), (lm.width * lm.height * 4) as usize);

    // XASH deluxemap: oldlifehome ships a .dlit sidecar → packed into the
    // atlas's right half; the width doubles but stays even.
    assert!(wv.deluxe, ".dlit sidecar packed as the deluxe half");
    assert!(lm.width % 2 == 0, "deluxe halves have equal width");
    // Direction bytes are unmodified (neutral 128 stays 128): the right
    // half's fullbright/neutral regions keep the encoded byte value.
    assert!(
        lm.pixels.iter().any(|&b| b == 128),
        "deluxe bytes pass through unquantized"
    );

    // Lightstyles: 64×1 "current values" texture (CPU-driven); at tick 0
    // style 0 (flat "m") reads fullbright, the fallback row 63 is
    // constant fullbright ("z") for unlit faces.
    let ls = &wv.lightstyles;
    assert_eq!((ls.width, ls.height), (64, 1));
    assert_eq!(ls.pixels[0], 255, "style 0 (normal) fullbright at tick 0");
    assert_eq!(
        ls.pixels[63 * 4],
        255,
        "style 63 (fullbright fallback row) is constant fullbright"
    );
    assert_eq!(wv.style_curves.len(), 64);
    assert_eq!(wv.style_curves[0], vec![255]);
    assert_eq!(wv.tile_slot_stride_v, 0.25);

    // Per-vertex data: lm_styles row indices in 0..=63, lm UV inside the
    // atlas, and the mesh must contain lightmapped faces.
    let mut saw_lit = false;
    let mut saw_fullbright = false;
    for i in 0..wv.world_mesh.positions.len() {
        let b = &wv.world_mesh.vertex_bytes[i * 56..(i + 1) * 56];
        let f32_at = |off: usize| -> [f32; 2] {
            [
                f32::from_le_bytes(b[off..off + 4].try_into().unwrap()),
                f32::from_le_bytes(b[off + 4..off + 8].try_into().unwrap()),
            ]
        };
        let [u, v] = f32_at(LM_UV_OFF);
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));
        let st: [f32; 4] = {
            let mut a = [0f32; 4];
            for (k, s) in a.iter_mut().enumerate() {
                *s = f32::from_le_bytes(
                    b[LM_STYLES_OFF + k * 4..LM_STYLES_OFF + k * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
            }
            a
        };
        for &row in &st {
            assert!((0.0..=63.0).contains(&row), "style row {row}");
        }
        match st[0] {
            // Fullbright fallback face: every style row is the sentinel
            // row 63 (reserved white tile × constant-1.0 row).
            63.0 => {
                saw_fullbright = true;
                assert_eq!(st, [63.0; 4]);
            }
            _ => saw_lit = true,
        }
    }
    assert!(saw_lit, "oldlifehome has lightmapped faces");
    eprintln!(
        "oldlifehome.bsp: {} groups ({} world, {} brush), world verts={}, \
             brush verts={}, lm {:?}x{}, fullbright verts present: {saw_fullbright}",
        wv.groups.len(),
        wv.groups.iter().filter(|g| g.model == 0).count(),
        wv.groups.iter().filter(|g| g.model > 0).count(),
        world_verts,
        brush_verts,
        lm.width,
        lm.height,
    );
}

#[test]
fn closed_door_edges_do_not_glow_when_the_brush_opens() {
    let Some(path) = test_bsp() else {
        return;
    };
    let visual = world_visual(&path).unwrap();
    let atlas = visual.lightmap.as_ref().unwrap();
    let color_width = if visual.deluxe {
        atlas.width / 2
    } else {
        atlas.width
    };
    let mut dark_edges = 0;
    for group in visual
        .groups
        .iter()
        .filter(|g| g.model != 0 && g.texture.eq_ignore_ascii_case("DOORWH"))
    {
        for vertex in group.mesh.vertex_bytes.chunks_exact(56) {
            let read = |offset| f32::from_le_bytes(vertex[offset..offset + 4].try_into().unwrap());
            if read(LM_STYLES_OFF) != 63.0 {
                continue;
            }
            let x = (read(LM_UV_OFF) * color_width as f32) as usize;
            let y = (read(LM_UV_OFF + 4) * atlas.height as f32) as usize;
            for band in 0..4 {
                let row = y + band * atlas.height as usize / 4;
                let offset = (row * atlas.width as usize + x) * 4;
                assert_eq!(&atlas.pixels[offset..offset + 3], &[0; 3]);
            }
            dark_edges += 1;
        }
    }
    assert!(dark_edges > 0, "fixture has no stripped door-edge lighting");
}

#[test]
fn brush_groups_cover_entity_submodels() {
    let Some(path) = test_bsp() else {
        eprintln!("skipping: GOLD_GAMEDIR unset");
        return;
    };
    if !path.is_file() {
        eprintln!("skipping: {} absent", path.display());
        return;
    }
    let wv = world_visual(&path).expect("world_visual");
    let ents = map_entities(&path).expect("entities lump");
    // Every brush entity's `model *N` must have produced visual groups —
    // exactly when the legacy per-model mesh path yields geometry.
    let mut brush_models: Vec<u32> = ents
        .iter()
        .filter_map(|e| e.get("model"))
        .filter_map(|m| m.strip_prefix('*'))
        .filter_map(|m| m.parse::<u32>().ok())
        .filter(|&m| m > 0)
        .collect();
    assert!(!brush_models.is_empty(), "oldlifehome has func_* entities");
    brush_models.sort_unstable();
    brush_models.dedup();
    let mut brush_faces = 0usize;
    let mut brush_fullbright_groups = 0usize;
    for m in &brush_models {
        let groups: Vec<&TexGroup> = wv.groups.iter().filter(|g| g.model == *m).collect();
        let legacy_ok = model_mesh(&path, *m).is_ok();
        assert_eq!(
            !groups.is_empty(),
            legacy_ok,
            "model *{m}: group/legacy geometry mismatch"
        );
        for g in &groups {
            assert_eq!(g.mesh.vertex_size, 56, "model *{m} group stride");
            assert!(!g.mesh.positions.is_empty(), "model *{m} group geometry");
            assert_eq!(
                g.mesh.vertex_bytes.len(),
                g.mesh.positions.len() * 56,
                "model *{m} group prepack"
            );
            brush_faces += g.mesh.indices.len() / 3;
            // A group whose every vertex samples the fullbright fallback
            // (all style rows = 63).
            if g.mesh.vertex_bytes.chunks_exact(56).all(|b| {
                b[LM_STYLES_OFF..LM_STYLES_OFF + 16]
                    .chunks_exact(4)
                    .all(|row| row == [63, 63, 63, 63])
            }) {
                brush_fullbright_groups += 1;
            }
        }
    }
    assert!(brush_faces > 0, "brush submodels carry triangles");
    eprintln!(
        "oldlifehome.bsp: {} brush models referenced, {} brush groups, \
             {} brush tris, {} all-fullbright groups",
        brush_models.len(),
        wv.groups.iter().filter(|g| g.model > 0).count(),
        brush_faces,
        brush_fullbright_groups,
    );
    // Fan meshes: tris = verts - 2 per face → faces = (verts - tris) / 2.
    let brush_verts: usize = wv
        .groups
        .iter()
        .filter(|g| g.model > 0)
        .map(|g| g.mesh.positions.len())
        .sum();
    eprintln!(
        "oldlifehome.bsp: brush faces kept {} (verts {}, tris {})",
        (brush_verts - brush_faces) / 2,
        brush_verts,
        brush_faces,
    );
}

#[test]
fn submodel_mesh_keeps_plain_layout() {
    let Some(path) = test_bsp() else {
        eprintln!("skipping: GOLD_GAMEDIR unset");
        return;
    };
    if !path.is_file() {
        eprintln!("skipping: {} absent", path.display());
        return;
    }
    // oldlifehome carries func_* submodels; model 1 may be empty for
    // other maps, hence the guard.
    if let Ok(mesh) = model_mesh(&path, 1) {
        if !mesh.positions.is_empty() {
            assert_eq!(mesh.vertex_size, 32);
            assert_eq!(mesh.vertex_bytes.len(), mesh.positions.len() * 32);
        }
    }
}

#[test]
fn loader_tex_serves_group_texture() {
    let Some(path) = test_bsp() else {
        eprintln!("skipping: GOLD_GAMEDIR unset");
        return;
    };
    if !path.is_file() {
        eprintln!("skipping: {} absent", path.display());
        return;
    }
    let wv = world_visual(&path).expect("world_visual");
    let name = &wv
        .groups
        .iter()
        .find(|g| !g.texture.ends_with(":missing"))
        .expect("oldlifehome has resolved textures")
        .texture;
    let img = texture_rgba(&path, name).expect("texture_rgba");
    assert!(
        img.width > 0 && img.height > 0,
        "group '{name}' texture size"
    );
    assert_eq!(img.pixels.len(), (img.width * img.height * 4) as usize);
    // Case-insensitive lookup (wad.rs names, BSP entries mixed-case).
    let upper = texture_rgba(&path, &name.to_ascii_uppercase()).expect("upper");
    assert_eq!((upper.width, upper.height), (img.width, img.height));
    assert_eq!(upper.pixels, img.pixels);
    // Unknown names serve the 64×64 white fallback (bucketed size class).
    let miss = texture_rgba(&path, &format!("{name}:missing")).expect("missing");
    assert_eq!((miss.width, miss.height), (64, 64));
    assert_eq!(miss.pixels, vec![255; 64 * 64 * 4]);
}

#[test]
fn loader_query_fragments() {
    assert_eq!(parse_query("").unwrap(), BspQuery::Mesh(0));
    assert_eq!(parse_query("mesh:3").unwrap(), BspQuery::Mesh(3));
    assert_eq!(parse_query("2").unwrap(), BspQuery::Mesh(2));
    assert_eq!(
        parse_query("tex:wall01").unwrap(),
        BspQuery::Texture("wall01".to_owned())
    );
    assert_eq!(
        parse_query("tex: aatrigger").unwrap(),
        BspQuery::Texture("aatrigger".to_owned())
    );
    assert_eq!(
        parse_query("lightmap:world").unwrap(),
        BspQuery::WorldLightmap
    );
    assert_eq!(parse_query("lightstyles").unwrap(), BspQuery::Lightstyles);
    assert!(parse_query("tex:").is_err());
    assert!(parse_query("bogus").is_err());
}

#[test]
fn numbered_wallpapers_keep_their_own_groups_and_wad_pixels() {
    let Some(path) = test_bsp().filter(|p| p.is_file()) else {
        return;
    };
    let gamedir = path.parent().unwrap().parent().unwrap();
    let wad = crate::WadFile::load(&gamedir.join("darkdemo.wad")).unwrap();
    let world = world_visual(&path).unwrap();
    for name in ["WALL01", "WALL02", "WALL03", "WALL04", "WALL05"] {
        assert!(
            world
                .groups
                .iter()
                .any(|g| g.model == 0 && g.texture.eq_ignore_ascii_case(name)),
            "missing distinct world group for {name}"
        );
        let image = texture_rgba(&path, name).unwrap();
        assert!(image.pixels == wad.get(name).unwrap().rgba, "{name}");
    }
}
