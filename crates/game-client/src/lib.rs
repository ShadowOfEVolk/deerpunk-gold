//! Rendering and input shared by DeerPunk gamelibs mounting external GoldSrc data.
mod decals;
pub mod effects;
mod fragments;
pub mod maps;
mod rooms;
mod screen;
pub mod sound;
pub mod titles;

use deerpunk_engine_sdk::{
    engine::components::{CameraComponent, Mesh3D, MultiMesh3D, NetworkEntity, TransformComponent},
    input::*,
    Component, EngineApi, EntityId,
};
use glam::{Quat, Vec3};
use gold_bsp_client::{
    ensure_brush_material, spawn_brush_children, upload_world, BrushMaterialCache, BrushShaderKind,
    BspBuild, WorldPvs,
};
use gold_bsp_common::{
    brush_styles, map_entities, world_visual_with_textures, EntityKv, STYLE_COUNT,
};
use gold_game::ride;
use gold_mdl_client::{ensure_entity, sync_sequences, AnimState};
use gold_mdl_common::components::StudioModel;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

/// Replicas may arrive after the initial map snapshot (e.g. projectiles).
struct Models {
    root: PathBuf,
    pending: Vec<EntityId>,
    uploaded: HashSet<String>,
    failed: HashSet<EntityId>,
    /// Prefab of the locally owned duelist body: kept off screen (duel only).
    hide: Option<String>,
}

impl Models {
    fn sync(&mut self, api: &EngineApi, anim: &mut AnimState) {
        let w = &api.client_world;
        anim.prune(api);
        let id = StudioModel::index();
        let net = NetworkEntity::index();
        w.query_into(&[id], &[MultiMesh3D::index()], &mut self.pending);
        for &e in &self.pending {
            if self.failed.contains(&e) {
                continue;
            }
            // The locally owned duelist body is never shown: its owner's
            // camera sits inside it. Decided on every pass so the first
            // sync already hides it, before any visual is uploaded.
            if self.hide.as_ref().is_some_and(|hide| {
                w.get::<NetworkEntity>(e, net)
                    .is_some_and(|n| hide == n.prefab_str())
            }) {
                continue;
            }
            let Some(model) = w.get::<StudioModel>(e, id) else {
                continue;
            };
            let Some(path) = ride::model_path(&self.root, model.name()) else {
                continue;
            };
            let path = path.to_string_lossy().replace('\\', "/");
            if !ensure_entity(
                api,
                anim,
                0,
                &mut self.uploaded,
                e,
                &path,
                model.body,
                model.skin,
                false,
                false,
                &[],
            ) {
                self.failed.insert(e);
                log::warn!("[ride] unable to display {}", model.name());
            }
        }
    }
}

/// A 64-unit grid on the same plane as the native sandbox hull. Use the
/// ordinary brush pipeline so depth and decal receivers work as on a map.
fn sandbox_floor(api: &EngineApi) -> Result<(), String> {
    use deerpunk_engine_sdk::engine::{
        material::{DrawMaterial, MaterialHandle},
        resource::{mesh::Mesh, mesh_handle::MeshHandle},
    };
    let mut tile = [0_u8; 64 * 64 * 4];
    for (i, rgba) in tile.chunks_exact_mut(4).enumerate() {
        let color = if i % 64 == 0 || i / 64 == 0 {
            [115, 135, 145, 255]
        } else {
            [72, 85, 95, 255]
        };
        rgba.copy_from_slice(&color);
    }
    api.textures
        .update_texture_fmt("goldfx://sandbox/grid", 64, 64, &tile, 0)?;
    let mut mesh = Mesh::quad_uv([-128., -128., 128., 128.]);
    mesh.indices.reverse();
    // Brush vertices extend the normal mesh with lightmap UV + four styles.
    mesh.vertex_size = 56;
    let mut bytes = Vec::with_capacity(4 * 56);
    for v in mesh.vertex_bytes.chunks_exact(32) {
        bytes.extend_from_slice(v);
        for field in [0_f32, 0., 0., 63., 63., 63.] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
    }
    mesh.vertex_bytes = bytes;
    let handle = api.mesh.create_from_mesh(&mesh);
    if handle == MeshHandle::INVALID {
        return Err("sandbox floor mesh upload failed".into());
    }
    let mat = api.materials.create(
        BrushShaderKind::Opaque.shader_uri(),
        "",
        br#"[["_BaseMap","goldfx://sandbox/grid"],["_BaseColor",[0.5,0.5,0.5,1.0]]]"#,
    );
    if mat == 0 {
        return Err("sandbox floor material creation failed".into());
    }
    let w = &api.client_world;
    let floor = w.spawn();
    w.set(
        floor,
        TransformComponent::index(),
        TransformComponent {
            scale: Vec3::new(16384., 16384., 1.),
            ..Default::default()
        },
    );
    w.set(
        floor,
        Mesh3D::index(),
        Mesh3D::with_handle(handle).set_local_bounds(mesh.bounds_min, mesh.bounds_max),
    );
    w.set(
        floor,
        DrawMaterial::index(),
        DrawMaterial::with_handle(MaterialHandle(mat)),
    );
    Ok(())
}

/// Camera far plane for the loaded map: the worldspawn's positive finite
/// `MaxRange` (the reference renderer's far key — maps with sky-scale
/// geometry author it in the hundreds of thousands), else the engine
/// default.
fn worldspawn_far(entities: &[EntityKv]) -> f32 {
    const DEFAULT_FAR: f32 = 16384.0;
    entities
        .iter()
        .find(|e| e.get("classname").map(String::as_str) == Some("worldspawn"))
        .and_then(|e| e.get("MaxRange"))
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|far| *far > 0.0 && far.is_finite())
        .unwrap_or(DEFAULT_FAR)
}

/// Everything [`Scene::load_with`] derives from the BSP world itself. The
/// native sandbox builds none of it: `WorldPvs::default()`, empty walls and
/// trains, and effects without hulls.
struct WorldParts {
    pvs: WorldPvs,
    curves: Vec<Vec<u8>>,
    dark_styles: u64,
    walls: HashMap<u32, Vec<EntityId>>,
    trains: Vec<(u32, EntityId)>,
    effects: effects::Effects,
    groups: usize,
}

pub struct Scene {
    pvs: WorldPvs,
    models: Models,
    camera: EntityId,
    passenger: EntityId,
    camera_active: bool,
    zoomed: bool,
    walls: HashMap<u32, Vec<EntityId>>,
    trains: Vec<(u32, EntityId)>,
    pub effects: effects::Effects,
    pub sound: sound::Sound,
    pub titles: titles::Titles,
    screen: screen::Screen,
    styles_uri: String,
    curves: Vec<Vec<u8>>,
    dark_styles: u64,
    time: f32,
}

impl Scene {
    /// Replicas include movements caused by server-only use and restored saves.
    pub fn train_poses<'a>(
        &'a self,
        api: &'a EngineApi,
    ) -> impl Iterator<Item = (u32, Vec3, Quat)> + 'a {
        let id = TransformComponent::index();
        self.trains.iter().filter_map(move |&(model, entity)| {
            let pose = api.client_world.get::<TransformComponent>(entity, id)?;
            Some((model, pose.position, pose.rotation))
        })
    }

    pub fn camera_active(&self) -> bool {
        self.camera_active
    }
    pub fn set_camera_active(&mut self, active: bool) {
        self.camera_active = active;
    }
    /// Keep brush replicas and their mesh handles alive while the wall is off.
    pub fn wall(&self, api: &EngineApi, message: &str) {
        let Some((model, on)) = message.split_once(' ') else {
            return;
        };
        let Some(kids) = model.parse::<u32>().ok().and_then(|m| self.walls.get(&m)) else {
            return;
        };
        let w = &api.client_world;
        let id = Mesh3D::index();
        for &e in kids {
            if w.is_alive(e) {
                if let Some(mut mesh) = w.get::<Mesh3D>(e, id) {
                    mesh.layer_mask = u32::from(on == "1");
                    w.set(e, id, mesh);
                }
            }
        }
    }
    pub fn flushed(mut self, api: &EngineApi) {
        self.screen.reset(api);
        self.effects.reset(api, api.scene.epoch());
    }

    pub fn load(
        api: &EngineApi,
        path: &Path,
        passenger: EntityId,
        anim: &mut AnimState,
        server_sentences: bool,
    ) -> Result<Self, String> {
        Self::load_with(api, path, passenger, anim, server_sentences, |_| {}, None)
    }

    /// [`Self::load`] with a game hook: `configure` rewrites the parsed
    /// entity list before the scene consumes it (point-entity prefab
    /// defaults). `hide_own` names the replica prefab of the locally owned
    /// duelist body (duel): [`Models::sync`] never displays it, from the
    /// first frame. The native sandbox (`maps/sandbox.bsp` that is not on
    /// disk) builds no BSP world: empty sky over the native flat floor,
    /// with studio models, sound and effects still live.
    pub fn load_with(
        api: &EngineApi,
        path: &Path,
        passenger: EntityId,
        anim: &mut AnimState,
        server_sentences: bool,
        configure: impl FnOnce(&mut [EntityKv]),
        hide_own: Option<&str>,
    ) -> Result<Self, String> {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or("non-UTF8 map name")?;
        let root = path
            .parent()
            .and_then(|p| p.parent())
            .ok_or("invalid map folder")?;
        let sandbox = ride::is_sandbox(path);
        let mut entities = if sandbox {
            ride::sandbox_entities()
        } else {
            map_entities(path)?
        };
        configure(&mut entities);
        let uri = format!("bsp://maps/{name}.bsp");
        let styles_uri = format!("{uri}#lightstyles");
        let world = if sandbox {
            sandbox_floor(api)?;
            WorldParts {
                pvs: WorldPvs::default(),
                curves: Vec::new(),
                dark_styles: 0,
                walls: HashMap::new(),
                trains: Vec::new(),
                effects: effects::Effects::load(api, root, path, &entities),
                groups: 0,
            }
        } else {
            Self::build_world(api, name, path, root, &entities)?
        };
        let WorldParts {
            pvs,
            curves,
            dark_styles,
            walls,
            trains,
            effects,
            groups,
        } = world;
        let w = &api.client_world;
        let mut models = Models {
            root: root.into(),
            pending: Vec::new(),
            uploaded: HashSet::new(),
            failed: HashSet::new(),
            hide: hide_own.map(str::to_owned),
        };
        models.sync(api, anim);
        let camera = w.spawn();
        w.set(
            camera,
            CameraComponent::index(),
            CameraComponent {
                near: 1.,
                far: worldspawn_far(&entities),
                fov_y: 70f32.to_radians(),
                ..Default::default()
            },
        );
        let sound = sound::Sound::load(api, root, path, &entities, server_sentences);
        let titles = titles::Titles::load(root, &entities);
        let screen = screen::Screen::load(
            &entities,
            w.get::<TransformComponent>(passenger, TransformComponent::index())
                .map_or(Vec3::ZERO, |t| t.position),
        );
        log::info!(
            "[ride] ready {name}: {} BSP groups, {} studio models",
            groups,
            anim.models_loaded()
        );
        Ok(Self {
            pvs,
            models,
            camera,
            passenger,
            camera_active: false,
            zoomed: false,
            walls,
            trains,
            effects,
            sound,
            titles,
            screen,
            styles_uri,
            curves,
            dark_styles,
            time: 0.,
        })
    }

    /// Parse and upload the BSP world of `path` (entities already read and
    /// configured) into the client world.
    fn build_world(
        api: &EngineApi,
        name: &str,
        path: &Path,
        root: &Path,
        entities: &[EntityKv],
    ) -> Result<WorldParts, String> {
        let uri = format!("bsp://maps/{name}.bsp");
        let mut visual = world_visual_with_textures(path, |tex, w, h, rgba| {
            api.textures
                .update_texture_fmt(&format!("{uri}#tex:{tex}"), w, h, rgba, 0)
        })?;
        if let Some(lm) = visual.lightmap.as_ref() {
            api.textures.update_texture_fmt(
                &format!("{uri}#lightmap:world"),
                lm.width,
                lm.height,
                &lm.pixels,
                1,
            )?;
        }
        let styles_uri = format!("{uri}#lightstyles");
        let mut curves = std::mem::take(&mut visual.style_curves);
        let mut dark_styles = 0;
        for e in entities {
            if !matches!(
                e.get("classname").map(String::as_str),
                Some("light" | "light_spot")
            ) || !e.contains_key("targetname")
            {
                continue;
            }
            let Some(style @ 32..=62) = e.get("style").and_then(|s| s.parse::<usize>().ok()) else {
                continue;
            };
            if let Some(pattern) = e
                .get("pattern")
                .or_else(|| e.get("_pattern"))
                .filter(|p| !p.is_empty())
            {
                curves[style] = gold_bsp_common::style_curve(pattern);
            }
            if e.get("spawnflags")
                .and_then(|f| f.parse::<u32>().ok())
                .unwrap_or(0)
                & 1
                != 0
            {
                dark_styles |= 1_u64 << style;
            }
            let value = if dark_styles & (1_u64 << style) != 0 {
                0
            } else {
                curves[style][0]
            };
            visual.lightstyles.pixels[style * 4..style * 4 + 3].fill(value);
        }
        api.textures.update_texture_fmt(
            &styles_uri,
            STYLE_COUNT as u32,
            1,
            &visual.lightstyles.pixels,
            1,
        )?;
        let mut pvs = WorldPvs::default();
        let leaves: Vec<_> = visual
            .groups
            .iter()
            .filter(|g| g.model == 0)
            .map(|g| g.leaf)
            .collect();
        pvs.on_map_parsed(visual.pvs.take(), &leaves);
        let mut build = BspBuild::new(visual, brush_styles(entities));
        let mut cache = BrushMaterialCache::default();
        for group in &build.visual.groups {
            let style = build.styles.get(&group.model);
            let kind = BrushShaderKind::from_rendermode(style.map_or(0, |s| s.rendermode));
            let alpha = if kind.uses_renderamt() {
                style.map_or(1., |s| s.renderamt.min(255) as f32 / 255.)
            } else {
                1.
            };
            let mat = ensure_brush_material(
                api,
                &mut cache,
                name,
                &group.texture,
                &build.visual,
                &build.sidecars,
                kind,
                alpha,
                group.model != 0,
            )
            .ok_or_else(|| format!("material failed: {}", group.texture))?;
            build.mats.push(mat);
        }
        let mut brushes = Vec::new();
        if !upload_world(api, &mut build, &mut pvs, &mut brushes, 1, name) {
            return Err("world upload failed".into());
        }
        let w = &api.client_world;
        let world = w.spawn();
        w.set(
            world,
            TransformComponent::index(),
            TransformComponent::default(),
        );
        pvs.on_worldspawn_added(api, world);
        let mut children = HashMap::new();
        spawn_brush_children(api, &brushes, &mut children);
        let mut effects = effects::Effects::load(api, root, path, entities);
        effects.bind_brushes(api, name, entities, &build, &mut cache, &children);
        let mut walls = HashMap::new();
        let mut train_models = HashSet::new();
        for e in entities {
            let Some(index) = gold_game::level::model(e) else {
                continue;
            };
            match e.get("classname").map(String::as_str) {
                Some("func_wall_toggle") => {
                    walls.insert(index, Vec::new());
                }
                Some("func_train") => {
                    train_models.insert(index);
                }
                _ => {}
            }
        }
        let mut trains = Vec::with_capacity(train_models.len());
        if !walls.is_empty() || !train_models.is_empty() {
            use gold_bsp_common::components::BspModel;
            for (parent, kids) in children {
                if let Some(model) = w.get::<BspModel>(parent, BspModel::index()) {
                    if let Some(group) = walls.get_mut(&model.index) {
                        *group = kids;
                    }
                    if train_models.contains(&model.index) {
                        trains.push((model.index, parent));
                    }
                }
            }
        }
        Ok(WorldParts {
            pvs,
            curves,
            dark_styles,
            walls,
            trains,
            effects,
            groups: build.mats.len(),
        })
    }

    /// Change world magnification independently of the view-model overlay.
    pub fn set_zoom(&mut self, api: &EngineApi, zoomed: bool) {
        if self.zoomed == zoomed {
            return;
        }
        let id = CameraComponent::index();
        if let Some(mut camera) = api.client_world.get::<CameraComponent>(self.camera, id) {
            camera.fov_y = if zoomed { 15_f32 } else { 70_f32 }.to_radians();
            api.client_world.set(self.camera, id, camera);
            self.zoomed = zoomed;
        }
    }

    pub fn render(&mut self, api: &EngineApi, anim: &mut AnimState, view: &mut View, dt: f32) {
        let prev = (self.time * 10.) as usize;
        self.time += dt;
        let tick = (self.time * 10.) as usize;
        if tick != prev && !self.curves.is_empty() {
            let mut pixels = [255; STYLE_COUNT * 4];
            for (i, (p, c)) in pixels.chunks_exact_mut(4).zip(&self.curves).enumerate() {
                p[..3].fill(if self.dark_styles & (1 << i) != 0 {
                    0
                } else {
                    c[tick % c.len()]
                });
            }
            if let Err(e) =
                api.textures
                    .update_texture_fmt(&self.styles_uri, STYLE_COUNT as u32, 1, &pixels, 1)
            {
                log::warn!("[ride] {e}");
            }
        }
        let id = TransformComponent::index();
        let Some(mut cam) = api
            .client_world
            .get::<TransformComponent>(self.passenger, id)
        else {
            return;
        };
        // The host stamps simorg after pre_render. Use this frame's eye
        // now, retaining the replicated orientation (including camera roll).
        if let Some(eye) = view.predicted_eye.take() {
            cam.position = eye;
        }
        let shake = self.screen.tick(api, dt, cam.position);
        if !self.camera_active {
            cam.rotation *= Quat::from_rotation_z(view.yaw) * Quat::from_rotation_x(view.pitch);
        }
        if let Some(free) = view.free.as_mut() {
            free.position += free.rotation * view.movement * dt;
            cam = *free;
        }
        self.pvs.update(api, Some(cam.position.to_array()));
        if view.free.is_none() {
            cam.position += shake.offset;
            cam.rotation *= Quat::from_rotation_y(shake.roll);
        }
        view.last = cam;
        api.client_world.set(self.camera, id, cam);
        self.models.sync(api, anim);
        sync_sequences(
            api,
            anim,
            |clips, _| {
                clips
                    .iter()
                    .enumerate()
                    .find(|(_, c)| c.0 != 0)
                    .map(|(i, c)| (i, c.0, c.1))
            },
            |_| false,
        );
        self.effects.tick(api, dt, cam.position);
        self.sound.tick(api, anim, dt, cam.position, cam.rotation);
        self.titles.tick(api, dt);
    }

    pub fn lights(&mut self, message: &str) {
        if let Ok(mask) = message.parse::<u64>() {
            self.dark_styles = mask & 0x7fff_ffff_0000_0000;
        }
    }

    /// Trigger camera effects by targetname.
    pub fn fire_screen(&mut self, target: &str) {
        self.screen.fire(target);
    }

    /// `kill` signal (`trigger_kill`): the target's screen effects can no
    /// longer fire; in-flight fades and shakes keep running (already
    /// delivered to this client).
    pub fn kill_screen(&mut self, target: &str) {
        self.screen.kill(target);
    }
}

#[derive(Default)]
pub struct View {
    pub yaw: f32,
    pub pitch: f32,
    last: TransformComponent,
    pub predicted_eye: Option<Vec3>,
    pub free: Option<TransformComponent>,
    tab: bool,
    movement: Vec3,
}

impl View {
    /// Final camera including the passenger's moving frame and free flight.
    pub fn camera(&self) -> TransformComponent {
        self.last
    }

    pub fn input(&mut self, api: &EngineApi) {
        let input = &api.input;
        self.movement = Vec3::ZERO;
        if api.cvar.get_f32_or("cl_console_show", 0.) != 0. || !input.window_focused() {
            return;
        }
        let down = |k: u16| input.is_key_down(u32::from(k));
        let tab = down(KEY_TAB);
        if tab && !self.tab {
            self.free = if self.free.is_some() {
                None
            } else {
                Some(self.last)
            };
        }
        self.tab = tab;
        let dx = -input.mouse_dx() * 0.0025;
        let dy = -input.mouse_dy() * 0.0025;
        if let Some(free) = self.free.as_mut() {
            free.rotation =
                (Quat::from_rotation_z(dx) * free.rotation * Quat::from_rotation_x(dy)).normalize();
            let axis = |a, b| f32::from(down(a) as u8) - f32::from(down(b) as u8);
            self.movement = Vec3::new(axis(KEY_D, KEY_A), axis(KEY_W, KEY_S), axis(KEY_E, 20))
                .normalize_or_zero()
                * if down(KEY_LSHIFT) { 960. } else { 320. };
        } else {
            self.yaw += dx;
            self.pitch = (self.pitch + dy).clamp(-1.54, 1.54);
        }
    }
}
