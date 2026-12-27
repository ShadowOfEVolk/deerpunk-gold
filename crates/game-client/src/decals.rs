//! Map-local DBuffer projectors. The host owns textures, materials and
//! entities until scene flush; a moving brush owns its projectors as children.
use crate::effects::{props_json, PropValue};
use deerpunk_engine_sdk::{
    engine::{
        components::{DecalProjector, TransformComponent},
        material::MaterialHandle,
    },
    Component, EngineApi, EntityId,
};
use glam::{Mat3, Quat, Vec3};
use gold_bsp_common::{components::BspModel, EntityKv, PlayerHulls, WadFile};
use gold_game::{
    level::origin,
    temp::{BloodColor, Mark},
};
use std::{
    collections::{HashMap, VecDeque},
    path::{Path, PathBuf},
};

const MAX_DECALS: usize = 256;
const TRACE_DISTANCE: f32 = 16.;

#[derive(Clone, Copy)]
struct Ink {
    material: MaterialHandle,
    size: [f32; 3],
}

#[derive(Default)]
struct Palette {
    wad: Option<WadFile>,
    /// Impact pools: bullet holes, scorches, red blood, yellow blood.
    groups: [Vec<Box<str>>; 4],
    materials: [HashMap<Box<str>, Option<Ink>>; 3],
}

impl Palette {
    fn load(root: &Path) -> Self {
        match WadFile::load_decals(&root.join("decals.wad")) {
            Ok(wad) => Self::from_wad(wad),
            Err(error) => {
                log::warn!("[gold-decals] {error}");
                Self::default()
            }
        }
    }

    /// Split the wad's decal names into impact pools. Hand prints and
    /// authored signs join no pool, and the two blood fluids never mix:
    /// red splats (`{blood…`) stay separate from xen yellow (`{yblood…`).
    fn from_wad(wad: WadFile) -> Self {
        let mut palette = Self::default();
        let pools: [&[&str]; 4] = [
            &["{shot", "{bullet"],
            &["{scorch", "{smscorch"],
            &["{blood"],
            &["{yblood"],
        ];
        for (group, prefixes) in palette.groups.iter_mut().zip(pools) {
            group.extend(
                wad.names()
                    .filter(|name| {
                        prefixes.iter().any(|prefix| {
                            name.strip_prefix(prefix).is_some_and(|s| {
                                !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
                            })
                        })
                    })
                    .map(Box::from),
            );
            group.sort_unstable();
        }
        palette.wad = Some(wad);
        palette
    }

    /// Materialized ink for one texture. `fluid` tints monochrome blood
    /// artwork with the actor's blood color; colored artwork (ink stored in
    /// palette slot 255, or painted splats) keeps its own colors.
    fn ink(
        api: &EngineApi,
        wad: &Option<WadFile>,
        materials: &mut [HashMap<Box<str>, Option<Ink>>; 3],
        texture: &str,
        fluid: Option<BloodColor>,
    ) -> Option<Ink> {
        let cache = &mut materials[match fluid {
            None => 0,
            Some(BloodColor::Red) => 1,
            Some(BloodColor::Yellow) => 2,
        }];
        if let Some(cached) = cache.get(texture) {
            return *cached;
        }
        let tex = wad.as_ref()?.get(texture)?;
        let uri = format!("goldfx://decal/{}", tex.name);
        let color = match fluid {
            Some(fluid) if monochrome(&tex.rgba) => fluid.ink(),
            _ => [1.0; 3],
        };
        let ink = match api
            .textures
            .update_texture(&uri, tex.width, tex.height, &tex.rgba)
        {
            Ok(()) => {
                let props = props_json(&[
                    (
                        "_BaseColor",
                        PropValue::Color([color[0], color[1], color[2], 1.0]),
                    ),
                    ("_BaseMap", PropValue::Texture(&uri)),
                ]);
                let handle =
                    api.materials
                        .create("file://shaders/brush.wgsl", "", props.as_bytes());
                (handle != 0).then_some(Ink {
                    material: MaterialHandle(handle),
                    size: [8., tex.width as f32, tex.height as f32],
                })
            }
            Err(e) => {
                log::warn!("[gold-decals] {texture}: {e}");
                None
            }
        };
        cache.insert(texture.into(), ink);
        ink
    }
}

/// True when the artwork stores intensity rather than color: the mean
/// chroma of its visible texels is near-achromatic. Some decal WADs ship
/// white blood splat masks; those carry the actor's blood color as ink,
/// while painted splats keep their own.
fn monochrome(rgba: &[u8]) -> bool {
    let (mut sum, mut count) = (0u64, 0u64);
    for px in rgba.chunks_exact(4) {
        if px[3] == 0 {
            continue;
        }
        let (hi, lo) = (px[0].max(px[1]).max(px[2]), px[0].min(px[1]).min(px[2]));
        sum += u64::from(hi - lo);
        count += 1;
    }
    count == 0 || sum <= count * 24
}

struct Pending {
    target: Box<str>,
    texture: Box<str>,
    origin: Vec3,
}

#[derive(Default)]
pub(crate) struct Decals {
    root: PathBuf,
    palette: Option<Palette>,
    brushes: HashMap<u32, EntityId>,
    pending: Vec<Pending>,
    fixed: VecDeque<EntityId>,
    impacts: VecDeque<EntityId>,
    rng: u32,
}

impl Decals {
    pub(crate) fn load(
        api: &EngineApi,
        root: &Path,
        hulls: Option<&PlayerHulls>,
        entities: &[EntityKv],
    ) -> Self {
        let id = BspModel::index();
        let world = &api.client_world;
        let brushes = world
            .query(&[id], &[])
            .into_iter()
            .filter_map(|entity| Some((world.get::<BspModel>(entity, id)?.index, entity)))
            .collect();
        let mut decals = Self {
            root: root.into(),
            brushes,
            rng: 0x9e37_79b9,
            ..Self::default()
        };
        let Some(hulls) = hulls else { return decals };
        for kv in entities {
            if !kv.get("classname").is_some_and(|c| c == "infodecal") {
                continue;
            }
            let Some(name) = kv.get("texture").filter(|s| !s.is_empty()) else {
                continue;
            };
            let texture = name.trim().to_ascii_lowercase();
            if let Some(target) = kv.get("targetname").filter(|s| !s.is_empty()) {
                decals.pending.push(Pending {
                    target: target.as_str().into(),
                    texture: texture.into(),
                    origin: origin(kv),
                });
            } else {
                decals.place_static(api, hulls, &texture, origin(kv));
            }
        }
        log::info!(
            "[gold-decals] {} static, {} named",
            decals.fixed.len(),
            decals.pending.len()
        );
        decals
    }

    pub(crate) fn fire(&mut self, api: &EngineApi, hulls: Option<&PlayerHulls>, target: &str) {
        let Some(hulls) = hulls else { return };
        let mut pending = std::mem::take(&mut self.pending);
        pending.retain(|p| {
            p.target.as_ref() != target || !self.place_static(api, hulls, &p.texture, p.origin)
        });
        self.pending = pending;
    }

    fn place_static(
        &mut self,
        api: &EngineApi,
        hulls: &PlayerHulls,
        texture: &str,
        origin: Vec3,
    ) -> bool {
        let mut nearest = f32::INFINITY;
        let mut best = None;
        let receivers =
            std::iter::once((0, None)).chain(self.brushes.iter().map(|(&m, &e)| (m, Some(e))));
        for (model, parent) in receivers {
            let pose = match parent {
                None => TransformComponent::default(),
                Some(e) => {
                    let Some(tf) = api
                        .client_world
                        .get::<TransformComponent>(e, TransformComponent::index())
                    else {
                        continue;
                    };
                    tf
                }
            };
            let inv = pose.rotation.inverse();
            let start = inv * (origin - pose.position);
            for dir in [
                Vec3::X,
                Vec3::NEG_X,
                Vec3::Y,
                Vec3::NEG_Y,
                Vec3::Z,
                Vec3::NEG_Z,
            ] {
                let delta = inv * dir * TRACE_DISTANCE;
                let Some(hit) = hulls.trace_point(model, start.to_array(), delta.to_array()) else {
                    continue;
                };
                let normal = Vec3::from_array(hit.normal);
                if hit.fraction < nearest && normal != Vec3::ZERO {
                    nearest = hit.fraction;
                    best = Some((parent, start + delta * nearest, normal));
                }
            }
        }
        let Some((parent, at, normal)) = best else {
            return false;
        };
        let palette = self
            .palette
            .get_or_insert_with(|| Palette::load(&self.root));
        let Some(ink) = Palette::ink(api, &palette.wad, &mut palette.materials, texture, None)
        else {
            return false;
        };
        self.place(api, ink, at, normal, parent, false);
        true
    }

    pub(crate) fn impact(
        &mut self,
        api: &EngineApi,
        mark: Mark,
        model: u32,
        mut at: Vec3,
        mut normal: Vec3,
    ) {
        if normal.length_squared() < 1e-6 {
            return;
        }
        let mut parent = None;
        if model != 0 {
            let Some(&entity) = self.brushes.get(&model) else {
                return;
            };
            let Some(pose) = api
                .client_world
                .get::<TransformComponent>(entity, TransformComponent::index())
            else {
                return;
            };
            let inv = pose.rotation.inverse();
            at = inv * (at - pose.position);
            normal = inv * normal;
            parent = Some(entity);
        }
        let palette = self
            .palette
            .get_or_insert_with(|| Palette::load(&self.root));
        let (group, fluid) = match mark {
            Mark::Bullet => (0, None),
            Mark::Scorch => (1, None),
            Mark::Blood(color) => (2 + usize::from(color == BloodColor::Yellow), Some(color)),
        };
        let names = &palette.groups[group];
        if names.is_empty() {
            return;
        }
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        let name = &names[self.rng as usize % names.len()];
        let ink = Palette::ink(api, &palette.wad, &mut palette.materials, name, fluid);
        if let Some(ink) = ink {
            self.place(api, ink, at, normal, parent, true);
        }
    }

    // Keep the projector in receiver-local space. Its +X faces out of the wall.
    fn place(
        &mut self,
        api: &EngineApi,
        ink: Ink,
        at: Vec3,
        normal: Vec3,
        parent: Option<EntityId>,
        dynamic: bool,
    ) {
        let world = &api.client_world;
        if self.fixed.len() + self.impacts.len() >= MAX_DECALS {
            if let Some(old) = self.impacts.pop_front().or_else(|| self.fixed.pop_front()) {
                if world.is_alive(old) {
                    world.destroy(old);
                }
            }
        }
        let n = normal.normalize();
        let helper = if n.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
        let right = helper.cross(n).normalize();
        let rotation = Quat::from_mat3(&Mat3::from_cols(n, right, n.cross(right)));
        let entity = world.spawn();
        if parent.is_some() {
            world.set_parent(entity, parent);
        }
        world.set(
            entity,
            TransformComponent::index(),
            TransformComponent {
                position: at,
                rotation,
                scale: Vec3::ONE,
            },
        );
        let layer = if parent.is_some() { 2 } else { 1 };
        world.set(
            entity,
            DecalProjector::index(),
            DecalProjector::new(ink.material, ink.size, 1., 0.25, layer, 0),
        );
        if dynamic {
            self.impacts.push_back(entity);
        } else {
            self.fixed.push_back(entity);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One synthetic 8×8 decal miptex: gray coverage ramp, ink at palette
    /// slot 255 (the real decals.wad convention).
    fn miptex(name: &str, ink: [u8; 3]) -> Vec<u8> {
        let mut e = vec![0u8; 16];
        e[..name.len()].copy_from_slice(name.as_bytes());
        e.extend_from_slice(&8u32.to_le_bytes());
        e.extend_from_slice(&8u32.to_le_bytes());
        for ofs in [40u32, 104, 120, 124] {
            e.extend_from_slice(&ofs.to_le_bytes());
        }
        e.resize(127, 0); // mip0..mip3 + pad; palette follows
        e.extend((0..256u32).flat_map(|i| [i as u8, i as u8, i as u8]));
        let last = e.len() - 3;
        e[last..].copy_from_slice(&ink);
        e
    }

    /// WAD3 file bytes around the given decal entries.
    fn wad(entries: &[(&str, [u8; 3])]) -> WadFile {
        let blobs: Vec<Vec<u8>> = entries.iter().map(|(n, ink)| miptex(n, *ink)).collect();
        let dir_ofs = 12 + blobs.iter().map(Vec::len).sum::<usize>();
        let mut data = Vec::new();
        data.extend_from_slice(b"WAD3");
        data.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
        data.extend_from_slice(&(dir_ofs as u32).to_le_bytes());
        let mut dir = Vec::new();
        for (blob, (name, _)) in blobs.iter().zip(entries) {
            let filepos = data.len() as u32;
            data.extend_from_slice(blob);
            dir.extend_from_slice(&filepos.to_le_bytes());
            dir.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            dir.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            dir.push(0x43);
            dir.extend_from_slice(&[0, 0, 0]);
            let mut slot = [0u8; 16];
            slot[..name.len()].copy_from_slice(name.as_bytes());
            dir.extend_from_slice(&slot);
        }
        data.extend_from_slice(&dir);
        WadFile::from_bytes(&data).unwrap()
    }

    #[test]
    fn blood_pools_stay_split_per_fluid() {
        let palette = Palette::from_wad(wad(&[
            ("{blood1", [105, 6, 6]),
            ("{blood2", [127, 8, 5]),
            ("{yblood1", [160, 140, 20]),
            ("{shot1", [96, 96, 96]),
            ("{scorch1", [40, 40, 40]),
            ("{bloodht3", [105, 6, 6]), // hand print joins no pool
        ]));
        assert_eq!(palette.groups[0], [Box::from("{shot1")]);
        assert_eq!(palette.groups[1], [Box::from("{scorch1")]);
        assert_eq!(
            palette.groups[2],
            [Box::from("{blood1"), Box::from("{blood2")]
        );
        assert_eq!(palette.groups[3], [Box::from("{yblood1")]);
    }

    #[test]
    fn monochrome_masks_take_fluid_ink_painted_splats_keep_theirs() {
        let white = [255u8, 255, 255, 255];
        let red = [180u8, 20, 16, 255];
        // A white splat mask, transparent-key texel excluded from the vote.
        let mut mask = white.repeat(4);
        mask.extend_from_slice(&[0, 0, 0, 0]);
        assert!(monochrome(&mask));
        // A fully transparent texture has no opinion: tint it.
        assert!(monochrome(&[0, 0, 0, 0]));
        // Painted red artwork stays colored.
        let mut painted = mask[..16].to_vec();
        painted.extend_from_slice(&red.repeat(8));
        assert!(!monochrome(&painted));
    }
}
