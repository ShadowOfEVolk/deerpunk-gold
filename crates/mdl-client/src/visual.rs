//! Static studio visual: one GPU mesh bundle per `.mdl` path (all bodyparts
//! and bodygroup variants in one upload), the group tables, the (body, skin)
//! mask rows and the `StudioMeta` change-detection record. Plus the
//! gamedir-path resolver and the `.mat.json` material-override loader.

use std::collections::{HashMap, HashSet};

use deerpunk_engine_sdk::engine::components::{MeshGroup, MultiMesh3D, RENDER_LAYER_DEFAULT_DRAW};
use deerpunk_engine_sdk::engine::material::MaterialHandle;
use deerpunk_engine_sdk::engine::resource::mesh::Mesh;
use deerpunk_engine_sdk::engine::resource::mesh_handle::MeshHandle;
use deerpunk_engine_sdk::EngineApi;
use gold_mdl_common::{STUDIO_NF_ADDITIVE, STUDIO_NF_CHROME, STUDIO_NF_FULLBRIGHT};

use crate::studio_light::{LIT_EMISSION, LIT_LEVELS};

/// One studio model's GPU bundle — ONE upload per MODEL path (+ its
/// `player_frame` rig variant): every bodypart's every bodygroup variant
/// concatenated into a single vertex + index buffer (one `MeshHandle`),
/// parts expressed as index ranges.
///
/// The group table is static and variant-independent: one group per
/// (bodypart, variant, skin-family texture), materials resolved
/// once per model (whole-model + per-part `.mat.json` overrides, embedded
/// fallback). A `(body, skin)` combination selects its groups through a
/// MASK ROW — switching a variant is one component set pointing at that
/// row (the engine's mask-only fast path; no mesh or groups touch, no
/// re-upload). Two row variants per (body, skin): full, and with the
/// first-person-hidden bodyparts off (the local pawn in first person —
/// body/legs stay visible, hands and head do not block the camera).
/// Lit-level material
/// variants (bulb glass emission steps) keep the group ORDER and swap
/// materials: `tables` holds one group array per quantized level
/// (`tables.len() == 1` when no part carries an `_Emission` override),
/// and a level change re-sets the component with the other table's pointer.
///
/// Everything here is caller-owned and must stay put while a component
/// points at it (`MultiMesh3D` pointer contract): group tables are
/// built once at load and never mutated, mask rows are boxed. Lives in the
/// caller's state until the scene flush drops the world that references it.
pub struct StudioVisual {
    pub(crate) mesh: MeshHandle,
    /// Per-lit-level group tables, same group order; empty = poisoned
    /// (load failed — the caller never retries per frame).
    pub(crate) tables: Vec<Vec<MeshGroup>>,
    /// Mask row per (body, skin) combination seen so far: bit `g` = group
    /// `g` visible. Boxed rows keep stable addresses (pointer-form masks).
    pub(crate) masks: HashMap<(u32, u32), Box<[u64]>>,
    /// Same with the first-person-hidden bodyparts off (LocalPlayer row
    /// variant: `hands`/`head`).
    pub(crate) masks_fp_hidden: HashMap<(u32, u32), Box<[u64]>>,
    /// Body/variant/family + first-person-hidden flag of each group, in
    /// group order (the mask builder's input).
    pub(crate) group_keys: Vec<(usize, u32, u32, bool)>,
    /// `(base, nummodels)` per bodypart — GoldSrc body-integer encoding.
    pub(crate) bodyparts: Vec<(u32, u32)>,
    /// Skin-family count.
    pub(crate) families: usize,
}

impl StudioVisual {
    /// A poisoned (load-failed) bundle: empty tables — the caller skips the
    /// entity, and the empty result is cached so a broken model never
    /// re-parses every frame.
    pub(crate) fn poisoned() -> Self {
        Self {
            mesh: MeshHandle::INVALID,
            tables: Vec::new(),
            masks: HashMap::new(),
            masks_fp_hidden: HashMap::new(),
            group_keys: Vec::new(),
            bodyparts: Vec::new(),
            families: 0,
        }
    }

    /// `true` for a poisoned (load-failed) bundle — the caller skips the
    /// entity instead of re-parsing it every frame.
    pub fn is_poisoned(&self) -> bool {
        self.tables.is_empty()
    }

    /// Compute the mask rows for (body, skin) on first sight — full and
    /// first-person (cached; boxed rows keep stable addresses — pointer-form
    /// masks point at them). Variant/skin resolution mirrors
    /// `gold_mdl_common`: per bodypart the variant is
    /// `(body / base) % nummodels` (mixed-radix, wraps like GoldSrc), the
    /// skin family is
    /// `skin.min(families - 1)`. A group is first-person-hidden (bit set
    /// only in the full row) when its group key says so — the `hands`/`head`
    /// bodyparts of the player model.
    fn ensure_mask_row(&mut self, body: u32, skin: u32) {
        if self.masks.contains_key(&(body, skin)) {
            return;
        }
        let words = self.tables.first().map_or(0, |t| t.len().div_ceil(64));
        let mut row = vec![0u64; words];
        let mut row_fp_hidden = vec![0u64; words];
        for (g, &(bi, variant, family, fp_hide)) in self.group_keys.iter().enumerate() {
            let Some(&(base, nummodels)) = self.bodyparts.get(bi) else {
                continue;
            };
            if nummodels == 0 {
                continue;
            }
            let selected = (body / base.max(1)) % nummodels;
            let family_sel = (skin as usize).min(self.families.saturating_sub(1)) as u32;
            if selected == variant && family_sel == family {
                row[g / 64] |= 1u64 << (g % 64);
                if !fp_hide {
                    row_fp_hidden[g / 64] |= 1u64 << (g % 64);
                }
            }
        }
        self.masks.insert((body, skin), row.into_boxed_slice());
        self.masks_fp_hidden
            .insert((body, skin), row_fp_hidden.into_boxed_slice());
    }

    /// The cached mask row (must be pre-computed by [`Self::ensure_mask_row`]).
    fn mask_row(&self, body: u32, skin: u32, fp_hide: bool) -> &[u64] {
        let map = if fp_hide {
            &self.masks_fp_hidden
        } else {
            &self.masks
        };
        map.get(&(body, skin))
            .expect("mask row cached by ensure_mask_row")
    }

    /// The `MultiMesh3D` value drawing group table `lit_idx` with the
    /// (body, skin) mask row applied (`fp_hide` = the LocalPlayer variant
    /// without the `hands`/`head` bodyparts): the one mesh, the table's group array
    /// and the row — inline words when the row fits 4 words, otherwise the
    /// pointer form. The row is computed on first sight and cached; both
    /// the group table and the boxed row are caller-owned memory that must
    /// outlive the component (they live in the model caches until flush).
    pub fn multimesh_value(
        &mut self,
        lit_idx: usize,
        body: u32,
        skin: u32,
        fp_hide: bool,
    ) -> MultiMesh3D {
        self.ensure_mask_row(body, skin);
        let row = self.mask_row(body, skin, fp_hide);
        let lit_idx = lit_idx.min(self.tables.len().saturating_sub(1));
        let table = &self.tables[lit_idx];
        MultiMesh3D {
            mesh: self.mesh,
            groups: table.as_ptr(),
            group_count: table.len() as u32,
            mask: {
                let mut m = [0u64; 4];
                if row.len() <= 4 {
                    m[..row.len()].copy_from_slice(row);
                } else {
                    m[0] = row.as_ptr() as u64;
                }
                m
            },
            mask_words: row.len() as u32,
            layer_mask: RENDER_LAYER_DEFAULT_DRAW,
        }
    }
}

/// The raw model name + variant + quantized lit level + baked-light aux last
/// set on one `StudioModel` entity's `MultiMesh3D` — everything the drain
/// compares before uploading. `name` is the raw `StudioModel.model` bytes:
/// the gamedir path is resolved from it only when this changes, so an
/// unchanged entity never re-resolves (fs probe + String).
pub struct StudioMeta {
    pub name: String,
    pub basis: gold_mdl_common::StaticBasis,
    pub body: u32,
    pub skin: u32,
    /// Quantized lightstyle level (0..`LIT_LEVELS`) the groups were set
    /// with: crossing a step re-sets the component with the level's group
    /// table. 0 for entities without a `LightBulb` row.
    pub lit: u32,
    /// Packed baked-light aux (`MeshUniformAux`) last written on the entity.
    pub aux: u32,
}

/// Short model name from kv → gamedir-relative path: accepts
/// `tv_prop`, `tv_prop.mdl`, `models/tv_prop(.mdl)`, nested
/// `models/props/battery(.mdl)` and strips `file://`/`/`. The first
/// existing file wins; fallback is `models/<name>.mdl` (a load error is
/// logged once through the empty-list cache).
pub fn resolve_studio_model_path(name: &str) -> String {
    let name = name
        .trim()
        .trim_start_matches("file://")
        .trim_start_matches('/');
    let rel = name.strip_prefix("models/").unwrap_or(name);
    let base = rel.strip_suffix(".mdl").unwrap_or(rel);
    let candidates = [
        format!("models/{base}.mdl"),
        format!("models/{rel}"),
        format!("{base}.mdl"),
        name.to_owned(),
    ];
    candidates
        .into_iter()
        .find(|p| std::fs::exists(p).unwrap_or(false))
        .unwrap_or_else(|| format!("models/{base}.mdl"))
}

/// Parse + upload one studio MODEL (all bodyparts, all bodygroup variants):
/// `gold_mdl_common::load` from the gamedir-relative path, every raw part's
/// mesh concatenated into ONE vertex + index buffer (one `MeshHandle`;
/// parts are index ranges into it), then one group per (bodypart, variant,
/// skin-family texture) with per-lit-level materials. The part texture
/// materializes once per URI through `update_texture_fmt` (fmt 0 = sRGB —
/// what `_BaseMap` samples). Poisoned (empty tables) on failure — the
/// caller caches that, never retrying per frame.
///
/// Material override conventions (checked in this order):
/// - Whole model: a `.mat.json` under `materials/` with the model's path
///   (`.mdl` extension stripped) — e.g. `materials/models/props/vodka.mat.json`
///   for `models/props/vodka.mdl` — replaces the embedded per-part materials
///   with ONE shared material for the whole model (glass, liquid, …).
/// - One part: `materials/{base}.tex{N}.mat.json` — e.g.
///   `materials/models/bulb.tex1.mat.json` — targets only the part whose
///   resolved texture index is N; other parts keep the embedded material.
///   A file with an `_Emission` colour builds one material per quantized
///   lit level (see [`load_part_level_materials`]) so an entity's
///   lightstyle row can drive its self-glow (lit bulb glass).
///
/// Override files are registered before the part textures upload and
/// resolved after them, because a `mdl://…#tex:N` texture prop resolves
/// against slots `update_texture_fmt` materializes. Missing file or failed
/// resolve → the embedded `studio.wgsl` path.
///
/// UV shortcut: groups of every skin family share the loader's family-0
/// vertex normalization (`StudioPartRaw.mesh`); a family that remaps a
/// skinref to a DIFFERENT-SIZE texture than the family-0 mapping would draw
/// with wrong UVs (logged once per model). No gamedir model has more than
/// one skin family today.
pub fn load_studio_model(
    api: &EngineApi,
    tex_uploaded: &mut HashSet<String>,
    model: &str,
    basis: gold_mdl_common::StaticBasis,
) -> StudioVisual {
    let start = std::time::Instant::now();
    let data = match gold_mdl_common::load_in_basis(model, basis) {
        Ok(data) => data,
        Err(e) => {
            log::error!("[gold-mdl] studio model load '{model}': {e}");
            return StudioVisual::poisoned();
        }
    };
    let decode_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut upload = std::time::Duration::ZERO;
    if data.skins.is_empty() {
        log::error!("[gold-mdl] studio model '{model}': empty skin table");
        return StudioVisual::poisoned();
    }
    let base = model.strip_suffix(".mdl").unwrap_or(model);
    let mat_path = format!("materials/{base}.mat.json");
    // Only touch the loader when the file exists: `materials.load` logs an
    // error per miss, and models without an override must stay silent.
    let override_asset = if std::path::Path::new(&mat_path).exists() {
        api.materials.load(&mat_path)
    } else {
        0
    };
    if override_asset != 0 {
        log::info!("[gold-mdl] studio model '{model}': material override '{mat_path}'");
    }
    let mut override_mat: Option<MaterialHandle> = None;
    let mut override_failed = false;
    // Per-part override materials keyed by the part's resolved texture
    // index (`materials/{base}.tex{N}.mat.json`); `None` is cached too
    // (missing file or failed build → the embedded material fallback).
    let mut part_mats: HashMap<usize, Option<[MaterialHandle; LIT_LEVELS]>> = HashMap::new();

    // ONE mesh: every raw part of every bodypart variant, back-to-back —
    // each part's vertices upload once, its index range shared by the
    // family groups that draw it. UVs are the loader's family-0
    // normalization (see the doc's UV shortcut).
    let mut vertex_bytes: Vec<u8> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let (mut bounds_min, mut bounds_max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let mut stride = 0u32;
    let mut tables: Vec<Vec<MeshGroup>> = vec![Vec::new(); LIT_LEVELS];
    let mut group_keys: Vec<(usize, u32, u32, bool)> = Vec::new();
    let mut bodyparts_meta: Vec<(u32, u32)> = Vec::new();
    let mut uv_warned = false;
    for (bi, bp) in data.bodyparts.iter().enumerate() {
        // The placeholder keeps group_keys' bodypart index aligned with
        // this list across skipped bodyparts (they carry no groups).
        bodyparts_meta.push(if bp.nummodels == 0 {
            (0, 0)
        } else {
            (bp.base, bp.nummodels)
        });
        if bp.nummodels == 0 {
            continue;
        }
        for mi in 0..bp.nummodels as usize {
            for part in &data.parts {
                if part.bodypart_index != bi || part.model_index != mi {
                    continue;
                }
                let part_stride = part.mesh.vertex_size;
                if part_stride == 0 || (stride != 0 && part_stride != stride) {
                    log::error!(
                        "[gold-mdl] studio model '{model}': part {} stride {part_stride} \
                         (expected {})",
                        part.skinref,
                        if stride == 0 { "?" } else { "same" }
                    );
                    return StudioVisual::poisoned();
                }
                stride = part_stride;
                let base_v = (vertex_bytes.len() / part_stride as usize) as u32;
                let first_index = indices.len() as u32;
                let index_count = part.mesh.indices.len() as u32;
                vertex_bytes.extend_from_slice(&part.mesh.vertex_bytes);
                indices.extend(part.mesh.indices.iter().map(|&i| i + base_v));
                for a in 0..3 {
                    bounds_min[a] = bounds_min[a].min(part.mesh.bounds_min[a]);
                    bounds_max[a] = bounds_max[a].max(part.mesh.bounds_max[a]);
                }
                for (family, row) in data.skins.iter().enumerate() {
                    let tex_i = row[part.skinref.min(row.len().saturating_sub(1))] as usize;
                    let Some(tex) = data.textures.get(tex_i) else {
                        log::error!(
                            "[gold-mdl] studio model '{model}': part texture {tex_i} out of range"
                        );
                        return StudioVisual::poisoned();
                    };
                    // Family 0 defines the baked UVs; a family remapping the
                    // same skinref to a different-SIZE texture would sample
                    // them wrong (see the doc's UV shortcut).
                    if family > 0 && !uv_warned {
                        if let Some(r0) = data.skins.first() {
                            let t0 = r0[part.skinref.min(r0.len() - 1)] as usize;
                            if let Some(t0) = data.textures.get(t0) {
                                if (t0.width, t0.height) != (tex.width, tex.height) {
                                    log::warn!(
                                        "[gold-mdl] studio model '{model}': skin family \
                                         {family} remaps skinref {} to a different-size texture \
                                         — UVs are family-0 (no such model expected)",
                                        part.skinref
                                    );
                                    uv_warned = true;
                                }
                            }
                        }
                    }
                    // `texture_index` points into the model's embedded
                    // texture list; the URI encodes (model, texture) so
                    // every entity sharing the model samples the same
                    // uploaded texture.
                    let tex_uri = format!("mdl://{model}#tex:{tex_i}");
                    if tex_uploaded.insert(tex_uri.clone()) {
                        let t = std::time::Instant::now();
                        if let Err(e) = api
                            .textures
                            .update_texture_fmt(&tex_uri, tex.width, tex.height, &tex.rgba, 0)
                        {
                            log::error!("[gold-mdl] studio texture '{tex_uri}': {e}");
                            tex_uploaded.remove(&tex_uri);
                            return StudioVisual::poisoned();
                        }
                        upload += t.elapsed();
                    }
                    // Texture flags → shader variant. STUDIO_NF_ADDITIVE: full
                    // additive part, no opacity prop needed. STUDIO_NF_CHROME:
                    // env-mapped metal — GoldSrc derives the face UVs from the
                    // reflected view vector at runtime and the MDL's own tri
                    // UVs are junk constants, so the part goes to the
                    // procedural-env chrome shader instead of sampling a
                    // single (dark) texel through the lit path.
                    // Chrome beats additive: textures with both bits
                    // (`chrome_glass`, 0x23) carry junk tri UVs — the additive
                    // path would sample one texel instead of env-mapping.
                    let shader = if tex.flags & STUDIO_NF_CHROME != 0 {
                        "file://shaders/studio_chrome.wgsl"
                    } else if tex.flags & STUDIO_NF_ADDITIVE != 0 {
                        "file://shaders/studio_additive.wgsl"
                    } else {
                        "file://shaders/studio.wgsl"
                    };
                    // Override material first: resolved lazily here, after
                    // the part texture above materialized its `mdl://` slot
                    // (the file's texture props resolve against those
                    // slots). The whole-model file shares one handle across
                    // every part and every lit level.
                    let mat = if override_asset != 0 && !override_failed {
                        if override_mat.is_none() {
                            match api.materials.resolve(override_asset) {
                                0 => {
                                    log::error!(
                                        "[gold-mdl] studio material override '{mat_path}': \
                                         resolve failed — falling back to embedded materials"
                                    );
                                    override_failed = true;
                                }
                                h => override_mat = Some(MaterialHandle(h)),
                            }
                        }
                        override_mat
                    } else {
                        None
                    };
                    // Whole-model override → one material for everything.
                    // Otherwise the per-part file (cached per texture index)
                    // supplies the lit-level materials; no usable file → the
                    // embedded material for all levels.
                    let mats = match mat {
                        Some(h) => [h; LIT_LEVELS],
                        None => match *part_mats.entry(tex_i).or_insert_with(|| {
                            load_part_level_materials(api, base, tex_i, &tex_uri)
                        }) {
                            Some(mats) => mats,
                            None => {
                                let props = format!(
                                    "[[\"_BaseMap\",\"{}\"]]",
                                    gold_common::json_escape(&tex_uri)
                                );
                                // STUDIO_NF_FULLBRIGHT: the texture is unlit in
                                // GoldSrc — force the FULLBRIGHT variant of the
                                // selected shader (the same define the
                                // `r_fullbright` cvar toggles). Additive parts
                                // combine (additive shader + unlit).
                                let defines = if tex.flags & STUDIO_NF_FULLBRIGHT != 0 {
                                    "FULLBRIGHT"
                                } else {
                                    ""
                                };
                                match api.materials.create(shader, defines, props.as_bytes()) {
                                    0 => {
                                        log::error!(
                                            "[gold-mdl] studio material create failed for \
                                             '{model}' part {tex_i}"
                                        );
                                        return StudioVisual::poisoned();
                                    }
                                    h => [MaterialHandle(h); LIT_LEVELS],
                                }
                            }
                        },
                    };
                    for (level, table) in tables.iter_mut().enumerate() {
                        table.push(MeshGroup {
                            first_index,
                            index_count,
                            vertex_offset: 0,
                            material: mats[level],
                            // Model-space: the engine bakes the boxes to
                            // world with the entity's transform.
                            bounds_min: part.mesh.bounds_min,
                            bounds_max: part.mesh.bounds_max,
                        });
                    }
                    // The static path carries no FP mask (full mask; the flag
                    // is set only by the skinned player path).
                    group_keys.push((bi, mi as u32, family as u32, false));
                }
            }
        }
    }
    if group_keys.is_empty() {
        log::error!("[gold-mdl] studio model '{model}': no meshes");
        return StudioVisual::poisoned();
    }
    let mut mesh_data = Mesh::empty();
    mesh_data.vertex_bytes = vertex_bytes;
    mesh_data.vertex_size = stride;
    mesh_data.indices = indices;
    mesh_data.bounds_min = bounds_min;
    mesh_data.bounds_max = bounds_max;
    let mesh = api.mesh.create_from_mesh(&mesh_data);
    if mesh == MeshHandle::INVALID {
        log::error!("[gold-mdl] studio mesh upload failed for '{model}'");
        return StudioVisual::poisoned();
    }
    // The static visual is cached per MODEL path in the caller and outlives
    // every entity that references it: a prop streaming out drops its
    // component refs and would otherwise free the slot while the cache still
    // hands the handle to the next entity of the same model (stale handle →
    // the mesh is skipped). The map flush clears the registry, releasing it.
    api.mesh.pin(mesh);
    log::info!("[map-load] static_mdl={model} textures={} decode_ms={decode_ms:.2} upload_ms={:.2} visual_ms={:.2}",data.textures.len(),upload.as_secs_f64()*1000.0,start.elapsed().as_secs_f64()*1000.0);
    StudioVisual {
        mesh,
        tables,
        masks: HashMap::new(),
        masks_fp_hidden: HashMap::new(),
        group_keys,
        bodyparts: bodyparts_meta,
        families: data.skins.len(),
    }
}

/// Build the per-lit-level materials for ONE studio part from an optional
/// per-part override file, `materials/{base}.tex{texture}.mat.json`:
///
/// - File missing → `None` (the caller falls back to the embedded
///   `studio.wgsl` / `studio_additive.wgsl` material).
/// - File with an `_Emission` colour → one material per quantized lit
///   level (`LIT_LEVELS`), the file's `_Emission` rgb scaled
///   by `LIT_EMISSION[level]` — level 0 adds no emission, so
///   an "off" bulb shades like plain glass.
/// - File without `_Emission` → one lit-independent material repeated for
///   every level.
///
/// The file's remaining properties pass through to `materials.create`
/// unchanged (`_BaseColor`, textures, …); an omitted `_BaseMap` defaults
/// to the part's own embedded texture URI (`mdl://…#tex:N`), which the
/// caller materialized just before. Parse or create failure → `None`
/// (embedded fallback), logged once per part per model load.
fn load_part_level_materials(
    api: &EngineApi,
    base: &str,
    texture: usize,
    default_map: &str,
) -> Option<[MaterialHandle; LIT_LEVELS]> {
    let path = format!("materials/{base}.tex{texture}.mat.json");
    let source = std::fs::read_to_string(&path).ok()?;
    let root: serde_json::Value = match serde_json::from_str(&source) {
        Ok(v) => v,
        Err(e) => {
            log::error!("[gold-mdl] studio part material '{path}': {e}");
            return None;
        }
    };
    let Some(shader) = root
        .get("shader")
        .and_then(|v| v.as_str())
        .map(str::to_owned)
    else {
        log::error!("[gold-mdl] studio part material '{path}': missing 'shader'");
        return None;
    };
    let defines = root
        .get("shader_defines")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|d| d.as_str())
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_default();
    let Some(props) = root.get("properties").and_then(|v| v.as_object()) else {
        log::error!("[gold-mdl] studio part material '{path}': missing 'properties'");
        return None;
    };
    // `_Emission` drives the lit-level steps; a malformed one is an
    // authoring error, not a missing override — fall back to embedded.
    let emission = match props.get("_Emission") {
        None => None,
        Some(v) if v.is_array() && v.as_array().is_some_and(|a| a.len() == 4) => Some(v.clone()),
        Some(_) => {
            log::error!("[gold-mdl] studio part material '{path}': '_Emission' must be [r,g,b,a]");
            return None;
        }
    };

    // Serialize one variant's properties as `[["Name", value], …]` — the
    // `materials.create` props format (`PropertyValueSer` untagged: numbers
    // → floats, 4-arrays → colours, strings → textures).
    let build = |scale: f32| -> Option<MaterialHandle> {
        let mut pairs: Vec<serde_json::Value> = Vec::with_capacity(props.len() + 1);
        for (name, value) in props {
            if name == "_Emission" {
                continue;
            }
            pairs.push(serde_json::Value::Array(vec![
                serde_json::Value::String(name.clone()),
                value.clone(),
            ]));
        }
        if !props.contains_key("_BaseMap") {
            pairs.push(serde_json::Value::Array(vec![
                serde_json::Value::String("_BaseMap".to_owned()),
                serde_json::Value::String(default_map.to_owned()),
            ]));
        }
        if let Some(rgb) = &emission {
            let arr = rgb.as_array().expect("checked above");
            let mut rgba: Vec<serde_json::Value> = arr[..3]
                .iter()
                .map(|v| serde_json::Value::from(v.as_f64().unwrap_or(0.0) * scale as f64))
                .collect();
            rgba.push(arr[3].clone());
            pairs.push(serde_json::Value::Array(vec![
                serde_json::Value::String("_Emission".to_owned()),
                serde_json::Value::Array(rgba),
            ]));
        }
        let json = serde_json::to_string(&pairs).ok()?;
        let handle = api.materials.create(&shader, &defines, json.as_bytes());
        if handle == 0 {
            log::error!("[gold-mdl] studio part material '{path}': create failed");
            return None;
        }
        Some(MaterialHandle(handle))
    };

    match emission {
        None => {
            let h = build(0.0)?;
            Some([h; LIT_LEVELS])
        }
        Some(_) => {
            let mut mats = [MaterialHandle::NONE; LIT_LEVELS];
            for (level, &scale) in LIT_EMISSION.iter().enumerate() {
                mats[level] = build(scale)?;
            }
            Some(mats)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The alternate head must not change the torso, legs or hands.
    #[test]
    fn mask_row_uses_mixed_radix_body() {
        let dummy = MeshGroup {
            first_index: 0,
            index_count: 3,
            vertex_offset: 0,
            material: MaterialHandle::NONE,
            bounds_min: [0.0; 3],
            bounds_max: [1.0; 3],
        };
        let mut vis = StudioVisual::poisoned();
        vis.tables = vec![vec![dummy; 8]];
        // group_keys: one group per (bodypart, variant); family 0; no FP hide.
        vis.group_keys = (0..4usize)
            .flat_map(|bi| [(bi, 0u32, 0u32, false), (bi, 1, 0, false)])
            .collect();
        vis.bodyparts = vec![(1, 2), (2, 2), (4, 2), (8, 2)];
        vis.families = 1;

        vis.ensure_mask_row(8, 0);
        let row = &vis.masks[&(8, 0)];
        let bits: Vec<usize> = (0..8)
            .filter(|g| row[g / 64] & (1u64 << (g % 64)) != 0)
            .collect();
        assert_eq!(bits, vec![0, 2, 4, 7]);

        // Mixed selection: body=3 → variant 1 of bases 1,2; variant 0 of 4,8.
        vis.ensure_mask_row(3, 0);
        let bits: Vec<usize> = (0..8)
            .filter(|g| vis.masks[&(3, 0)][g / 64] & (1u64 << (g % 64)) != 0)
            .collect();
        assert_eq!(bits, vec![1, 3, 4, 6], "body=3 mixed-radix selection");
    }

    /// A bodypart with `nummodels == 0` must be skipped, not divide or
    /// select a nonexistent variant.
    #[test]
    fn mask_row_skips_empty_bodypart() {
        let mut vis = StudioVisual::poisoned();
        vis.tables = vec![vec![MeshGroup {
            first_index: 0,
            index_count: 3,
            vertex_offset: 0,
            material: MaterialHandle::NONE,
            bounds_min: [0.0; 3],
            bounds_max: [1.0; 3],
        }]];
        vis.group_keys = vec![(0usize, 0u32, 0u32, false)];
        vis.bodyparts = vec![(1, 0)];
        vis.families = 1;

        vis.ensure_mask_row(3, 0);
        assert_eq!(vis.masks[&(3, 0)][0], 0);
    }
}
