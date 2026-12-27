//! Generic GoldSrc point-effect entities — `env_sprite`, `env_glow`,
//! `env_beam` — materialized onto the client world straight from BSP entity
//! data. Purely data-driven: the map's own keyvalues decide everything;
//! nothing here knows or assumes a particular map, action or asset.
//!
//! # Rendering contract
//!
//! - Sprite textures come from the external GoldSrc asset tree (`root`):
//!   `<root>/<model>` (typically `<mod>/sprites/<name>.spr`). Frames decode
//!   through the existing `gold-spr-common` SPR decoder once and materialize
//!   in place as sRGB textures keyed by `goldfx://spr/<name>#f<N>` — no asset
//!   is copied into the gamedir, and every decoded frame stays in GPU memory
//!   for the map's lifetime.
//! - Pixel-extent quads preserve each frame's origin and aspect ratio. The map
//!   owns the materials so changing or hiding a sprite cannot evict a frame
//!   that will be reused on the next loop.
//! - `env_glow` (and `rendermode 3`) render additively with depth testing and
//!   the GoldSrc glare behavior: constant screen size (screen-size sprite
//!   mode) and brightness `clamp(19000/d², 0.05, 1)` quantized to alpha
//!   buckets so tint changes (and the material churn they cause) stay rare
//!   and content-deduped.
//! - `env_beam` renders as a camera-facing textured ribbon ([`Mesh3D`] with a
//!   pinned dynamic mesh + [`DrawMaterial`] on `shaders/beam.wgsl`,
//!   `gamedir/example/shaders/`), rebuilt per tick like the reference
//!   renderer: texture tiled every 100 world units, scrolling, noise-table
//!   animated displacements tapering to zero at the anchors,
//!   ribbon half-width in tenths of a unit. The whole ribbon shares one
//!   camera-facing axis, and the segment count thins out for wide bolts so
//!   consecutive quads cannot fold and stack additively. Endpoints resolve
//!   from `LightningStart` /
//!   `LightningEnd` (`target` as the Hammer-drawn end); a named endpoint
//!   follows replicated brush models or client entities with `EntityName`,
//!   falling back to the named BSP entity's origin.
//!
//! # Lifecycle
//!
//! One instance per map. All resources live in host memory: entities are
//! client-world entities, meshes are pinned `MeshRegistry` handles, materials
//! are content-deduped store handles created via `materials.create`. When the
//! host flushes the client scene (`scene.epoch()` changes) the world and its
//! material store are already gone; only pinned meshes need unpinning.
//!
//! # Not implemented (out of scope)
//!
//! Ring beams (`spawnflag 8`) need a torus pass and are skipped. Laser
//! contacts come from the server when available, otherwise from the
//! static world hull, which also anchors random arc strikes. `renderfx`
//! pulse/strobe/flicker curves are close approximations. Oriented
//! (`angles`) sprites always billboard. External studio models
//! (`models/**.mdl`) on `env_glow` / `env_sprite` / `cycler_sprite` /
//! `func_illusionary` render through the shared skinned pipeline
//! (`StudioModel` + `StudioAnim` on a client entity; body, skin, sequence,
//! angles and scale honored, per-entity rendermode blending is not). Brush
//! (`*N`) and bare-name models stay unrendered.
//!
//! Beyond the pure visuals: `cycler_sprite` materializes as a looping
//! `env_sprite`, `env_blood` / `env_bubbles` / `env_funnel` run as
//! client-side emitters feeding the transient-sprite pool, and `env_render`
//! rewrites the render properties of named sprites and beams when triggered
//! (its spawnflags keep renderfx / renderamt / rendermode / rendercolor
//! from being overwritten).

mod temp;
use crate::{decals::Decals, fragments::Fragments};
use temp::{Segment, SegmentKind, Spot, Transient};

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use deerpunk_engine_sdk::engine::components::{
    AnimationPlayer, EntityName, Mesh3D, MultiMesh3D, TransformComponent, WorldTransformComponent,
    ENTITY_NAME_MAX,
};
use deerpunk_engine_sdk::engine::material::{DrawMaterial, MaterialHandle};
use deerpunk_engine_sdk::engine::resource::mesh::Mesh;
use deerpunk_engine_sdk::engine::resource::mesh_handle::MeshHandle;
use deerpunk_engine_sdk::{Component, ComponentId, EngineApi, EntityId};
use glam::{Quat, Vec3};
use gold_bsp_common::{components::BspModel, parse_vec3_str, EntityKv, PlayerHulls};
use gold_game::temp::{BloodColor, BEAM_LIFETIME};
use gold_mdl_common::components::{StudioAnim, StudioModel};
use gold_spr_common::spr::{parse_spr_frame, read_spr_metadata, spr_frame_geometry, SprGeometry};

/// URI scheme prefix for textures this module materializes in place.
const TEXTURE_SCHEME: &str = "goldfx://spr/";

/// GoldSrc glare falloff (`GLARE_FALLOFF`): glow brightness is
/// `clamp(GLARE_FALLOFF / dist², MIN_BRIGHT, 1.0)`.
const GLOW_GLARE_FALLOFF: f32 = 19000.0;
const GLOW_MIN_BRIGHTNESS: f32 = 0.05;

/// World units per full texture repeat along a beam body.
const BEAM_TEX_SPAN: f32 = 100.0;
/// `TextureScroll` key units per second → texture repeats (`35` → 3.5/s).
const BEAM_SCROLL_SCALE: f32 = 0.1;
/// Reference beam noise lookup table size.
const NOISE_DIVISIONS: usize = 128;

/// Alpha quantization steps; buckets bound material churn from distance
/// fades and `renderfx` pulses (materials are content-deduped upstream).
const ALPHA_STEPS: f32 = 16.0;

/// Default sprite model when an entity omits `model` (Hammer FGD default).
const DEFAULT_SPRITE_MODEL: &str = "sprites/glow01.spr";
/// Default beam brightness when `renderamt` is missing (FGD default 100).
const DEFAULT_BEAM_BRIGHTNESS: f32 = 100.0;

/// Spawnflags shared by the effect entities (GoldSrc ids).
const SF_SPRITE_START_ON: u32 = 1;
const SF_SPRITE_PLAY_ONCE: u32 = 2;
const SF_BEAM_START_ON: u32 = 1;
const SF_BEAM_RANDOM: u32 = 4;
const SF_BEAM_RING: u32 = 8;
/// `env_bubbles` spawnflag 1: start off (even when unnamed).
const SF_BUBBLES_START_OFF: u32 = 1;
/// `env_render` spawnflags: each set bit keeps the corresponding property
/// of the targeted entities instead of overwriting it.
const SF_RENDER_KEEP_FX: u32 = 1;
const SF_RENDER_KEEP_AMT: u32 = 2;
const SF_RENDER_KEEP_MODE: u32 = 4;
const SF_RENDER_KEEP_COLOR: u32 = 8;

/// Shared cap on live transient sprites (server bursts + emitters), so a
/// pathological emitter setup cannot grow host memory without bound.
const TRANSIENT_CAP: usize = 128;
/// Lifetime of one emitter-spawned bubble.
const BUBBLE_LIFE: f32 = 5.0;
/// `env_bubbles` keyvalue clamps (`frequency` is bursts per second).
const BUBBLE_MAX_DENSITY: u32 = 32;
const BUBBLE_MIN_FREQUENCY: f32 = 0.05;
const BUBBLE_MAX_FREQUENCY: f32 = 10.0;
/// `env_funnel` steam burst: one trigger runs the column this long, feeding
/// one smoke sprite per emit period.
const FUNNEL_DURATION: f32 = 6.0;
const FUNNEL_EMIT_PERIOD: f32 = 0.08;

/// Upper clamp on the studio `framerate` clock multiplier; the reference
/// treats the key as a sprite fps, the skinned path only ever needs sane
/// multipliers of the authored sequence fps.
const MAX_STUDIO_FRAMERATE: f32 = 64.0;

/// `renderfx` values this module bends alpha for (GoldSrc engine ids).
const RFX_SLOW_PULSE: u32 = 1;
const RFX_FAST_PULSE: u32 = 2;
const RFX_SLOW_WIDE_PULSE: u32 = 3;
const RFX_FAST_WIDE_PULSE: u32 = 4;
const RFX_SLOW_STROBE: u32 = 9;
const RFX_FAST_STROBE: u32 = 10;
const RFX_FASTER_STROBE: u32 = 11;
const RFX_FLICKER: u32 = 13;
const RFX_CONSTANT_GLOW: u32 = 14;
const RFX_DISTORT: u32 = 15;
const RFX_HOLOGRAM: u32 = 16;

// ── Keyvalue parsing ───────────────────────────────────────────

/// `f32` keyvalue with a fallback default.
fn kv_f32(kv: &EntityKv, key: &str, default: f32) -> f32 {
    kv.get(key)
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Integer keyvalue with a fallback default (negatives clamp to 0).
fn kv_u32(kv: &EntityKv, key: &str, default: u32) -> u32 {
    kv.get(key)
        .and_then(|v| v.trim().parse::<i64>().ok())
        .map(|v| v.clamp(0, u32::MAX as i64) as u32)
        .unwrap_or(default)
}

/// `color255` keyvalue (`"R G B"`, 0–255, sRGB) → linear RGB.
fn kv_color(kv: &EntityKv, key: &str) -> Option<[f32; 3]> {
    let [r, g, b] = parse_vec3_str(kv.get(key)?)?;
    Some([srgb_channel(r), srgb_channel(g), srgb_channel(b)])
}

/// One 8-bit sRGB channel (0–255) → linear light.
fn srgb_channel(v: f32) -> f32 {
    (v / 255.0).clamp(0.0, 1.0).powf(2.2)
}

/// Entity origin, `Vec3::ZERO` when absent.
fn kv_origin(kv: &EntityKv) -> Vec3 {
    parse_vec3_str(kv.get("origin").map(String::as_str).unwrap_or(""))
        .map(Vec3::from_array)
        .unwrap_or(Vec3::ZERO)
}

/// Sanitize a sprite model path into the loader-name form: gamedir paths lose
/// their `sprites/` prefix, traversal (`..`, absolute paths, drive/URI
/// schemes, backslashes) is rejected. Returns `None` for anything unusable.
fn sprite_name(model: &str) -> Option<Box<str>> {
    let mut name = model.trim().replace('\\', "/");
    while let Some(stripped) = name.strip_prefix("./") {
        name = stripped.to_owned();
    }
    let name = name.strip_prefix("sprites/").unwrap_or(&name);
    if name.is_empty()
        || name.starts_with('/')
        || name.contains(':')
        || name.split('/').any(|seg| seg == ".." || seg.is_empty())
    {
        return None;
    }
    Some(name.into())
}

/// In-place texture URI for a sprite name and frame index.
fn texture_uri(name: &str, frame: u32) -> String {
    format!("{TEXTURE_SCHEME}{name}#f{frame}")
}

/// Extract the sprite name back out of a module texture URI.
fn sprite_name_of(uri: &str) -> &str {
    let rest = uri.strip_prefix(TEXTURE_SCHEME).unwrap_or(uri);
    rest.split_once("#f").map_or(rest, |(name, _)| name)
}

/// Parse the entity `targetname` into a non-empty owned key.
fn target_name(kv: &EntityKv) -> Option<Box<str>> {
    let name = kv.get("targetname")?.trim();
    (!name.is_empty()).then(|| name.into())
}

/// Quantized alpha bucket index (`0..16`) for an alpha in `[0, 1]`.
fn alpha_bucket(alpha: f32) -> u8 {
    ((alpha.clamp(0.0, 1.0) * (ALPHA_STEPS - 1.0)).round() as u8).min(ALPHA_STEPS as u8 - 1)
}

/// Bucket center for a bucket index — the alpha actually applied.
fn bucket_alpha(bucket: u8) -> f32 {
    f32::from(bucket) / (ALPHA_STEPS - 1.0)
}

/// Approximate GoldSrc `renderfx` brightness factor at time `t`. Strobes and
/// flicker are square waves, pulses smooth sines; periods follow the
/// engine's feel rather than exact constants.
fn renderfx_factor(renderfx: u32, t: f32) -> f32 {
    let pulse = |period: f32, floor: f32| {
        floor + (1.0 - floor) * (0.5 + 0.5 * (t * std::f32::consts::TAU / period).sin())
    };
    let strobe = |period: f32, duty: f32| {
        if t.rem_euclid(period) < period * duty {
            1.0
        } else {
            0.0
        }
    };
    match renderfx {
        RFX_SLOW_PULSE => pulse(1.2, 0.3),
        RFX_FAST_PULSE => pulse(0.4, 0.3),
        RFX_SLOW_WIDE_PULSE => pulse(1.2, 0.1),
        RFX_FAST_WIDE_PULSE => pulse(0.4, 0.1),
        RFX_SLOW_STROBE => strobe(1.2, 0.125),
        RFX_FAST_STROBE => strobe(0.6, 0.25),
        RFX_FASTER_STROBE => strobe(0.3, 0.33),
        RFX_FLICKER => {
            let s = (t * 10.0).sin() * 43_758.547;
            if s - s.floor() > 0.5 {
                1.0
            } else {
                0.0
            }
        }
        RFX_DISTORT | RFX_HOLOGRAM => 0.8 + 0.2 * (t * std::f32::consts::TAU / 0.25).sin().abs(),
        _ => 1.0,
    }
}

/// Deterministic xorshift → `[0, 1)` float, for pulse phases and random
/// strike timing.
fn xorshift01(state: &mut u32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    state.wrapping_add(1) as f32 / (u32::MAX as f32 + 1.0)
}

/// Reference-style beam noise table: one deterministic jitter sample per
/// division, resampled across beam segments.
fn noise_lut() -> [f32; NOISE_DIVISIONS] {
    let mut state = 0x9E37_79B9;
    std::array::from_fn(|_| xorshift01(&mut state) * 2.0 - 1.0)
}

/// Full local culling radius of one frame's pixel extents at a scale.
fn geometry_radius(geometry: SprGeometry, scale: f32) -> f32 {
    let [left, top] = [geometry.origin[0] as f32, geometry.origin[1] as f32];
    let right = left + geometry.width as f32;
    let bottom = top - geometry.height as f32;
    left.abs()
        .max(right.abs())
        .hypot(top.abs().max(bottom.abs()))
        * scale
}

// ── Sprite resources ───────────────────────────────────────────

/// Per-file SPR cache: header metadata, per-frame pixel extents and the raw
/// bytes (frames decode lazily, once each).
struct SprInfo {
    additive: bool,
    frame_count: u32,
    geometry: Vec<SprGeometry>,
    uris: std::sync::Arc<[String]>,
    bytes: Vec<u8>,
}

/// Read (and cache) a sprite file from the asset root. Negative results are
/// cached too, so an unreadable file logs once.
fn spr_info<'a>(
    root: &Path,
    cache: &'a mut HashMap<Box<str>, SprInfo>,
    name: &str,
) -> Option<&'a SprInfo> {
    if !cache.contains_key(name) {
        let bytes = std::fs::read(root.join("sprites").join(name)).unwrap_or_default();
        let info = if bytes.is_empty() {
            log::warn!(
                "[gold-fx] sprite '{name}' unreadable under {}",
                root.display()
            );
            SprInfo {
                additive: false,
                frame_count: 0,
                geometry: Vec::new(),
                uris: Default::default(),
                bytes,
            }
        } else {
            let meta = read_spr_metadata(&bytes[..]).ok();
            let geometry = spr_frame_geometry(&bytes).unwrap_or_default();
            let ok = meta.is_some() && !geometry.is_empty();
            if !ok {
                log::warn!("[gold-fx] sprite '{name}' is not a GoldSrc v2 sprite");
            }
            SprInfo {
                additive: meta.is_some_and(|m| m.additive),
                frame_count: geometry.len() as u32,
                uris: (0..geometry.len() as u32)
                    .map(|i| texture_uri(name, i))
                    .collect(),
                geometry,
                bytes,
            }
        };
        cache.insert(name.into(), info);
    }
    cache.get(name)
}

/// Decode one frame and materialize it in place at its texture URI. Returns
/// false when the frame is unavailable.
fn ensure_frame(
    api: &EngineApi,
    root: &Path,
    sprs: &mut HashMap<Box<str>, SprInfo>,
    materialized: &mut HashSet<(Box<str>, u32)>,
    name: &str,
    frame: u32,
) -> bool {
    let key = (Box::from(name), frame);
    if materialized.contains(&key) {
        return true;
    }
    let Some(info) = spr_info(root, sprs, name) else {
        return false;
    };
    if info.frame_count == 0 || info.geometry.is_empty() {
        return false;
    }
    let frame = frame.min(info.frame_count - 1);
    let Ok(decoded) = parse_spr_frame(&info.bytes, frame as usize) else {
        return false;
    };
    let uri = texture_uri(name, frame);
    if let Err(e) =
        api.textures
            .update_texture_fmt(&uri, decoded.width, decoded.height, &decoded.rgba, 0)
    {
        log::warn!("[gold-fx] texture '{uri}': {e}");
        return false;
    }
    materialized.insert(key);
    true
}

/// Shared quad mesh for one frame's pixel extents at a scale. The handle is
/// pinned: sprites swap it in and out across animation frames, and a pinned
/// mesh survives the registry sweep while unreferenced.
fn quad_mesh(
    api: &EngineApi,
    cache: &mut HashMap<(SprGeometry, u32), MeshHandle>,
    geometry: SprGeometry,
    scale_bits: u32,
) -> MeshHandle {
    let key = (geometry, scale_bits);
    if let Some(&handle) = cache.get(&key) {
        return handle;
    }
    let scale = f32::from_bits(scale_bits);
    let [left, top] = [geometry.origin[0] as f32, geometry.origin[1] as f32];
    let right = left + geometry.width as f32;
    let bottom = top - geometry.height as f32;
    let mut quad = Mesh::quad();
    for ((position, vertex), xy) in quad
        .positions
        .iter_mut()
        .zip(quad.vertex_bytes.chunks_exact_mut(32))
        .zip([[left, top], [right, top], [right, bottom], [left, bottom]])
    {
        let world = [xy[0] * scale, xy[1] * scale];
        position[..2].copy_from_slice(&world);
        vertex[..4].copy_from_slice(&world[0].to_le_bytes());
        vertex[4..8].copy_from_slice(&world[1].to_le_bytes());
    }
    let radius = geometry_radius(geometry, scale);
    quad.bounds_min = [-radius; 3];
    quad.bounds_max = [radius; 3];
    let handle = api.mesh.create_from_mesh(&quad);
    if handle != MeshHandle::INVALID {
        api.mesh.pin(handle);
    }
    cache.insert(key, handle);
    handle
}

// ── Materials ──────────────────────────────────────────────────

/// Content key of a sprite material (shader variant + texture + tint).
#[derive(Clone, PartialEq, Eq, Hash)]
struct SpriteMatKey {
    uri: Box<str>,
    color: [u32; 4],
    additive: bool,
    screen: bool,
}

/// Content key of a beam material (beam texture + tint).
#[derive(Clone, PartialEq, Eq, Hash)]
struct BeamMatKey {
    uri: Box<str>,
    color: [u32; 4],
}

fn color_bits(color: [f32; 4]) -> [u32; 4] {
    color.map(f32::to_bits)
}

fn color_from_bits(bits: [u32; 4]) -> [f32; 4] {
    bits.map(f32::from_bits)
}

/// Material property values accepted by [`props_json`].
pub(crate) enum PropValue<'a> {
    Float(f32),
    Color([f32; 4]),
    Texture(&'a str),
}

/// Hand-formatted `Vec<(name, value)>` material property JSON; float values
/// are guarded so the output always stays valid JSON.
pub(crate) fn props_json(pairs: &[(&str, PropValue)]) -> String {
    fn num(v: f32) -> String {
        if v.is_finite() {
            v.to_string()
        } else {
            "0".to_owned()
        }
    }
    let mut out = String::from("[");
    for (i, (name, value)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("[\"");
        out.push_str(name);
        out.push_str("\",");
        match *value {
            PropValue::Float(v) => out.push_str(&num(v)),
            PropValue::Color(c) => {
                out.push('[');
                for (j, v) in c.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    out.push_str(&num(*v));
                }
                out.push(']');
            }
            PropValue::Texture(uri) => {
                out.push('"');
                out.push_str(uri);
                out.push('"');
            }
        }
        out.push(']');
    }
    out.push(']');
    out
}

/// Internal sprite3d shader variant for a quad-path sprite. Glow sprites
/// force additive (the glow render path is additive like the reference).
fn sprite_shader(additive: bool) -> &'static str {
    if additive {
        "internal://shaders/sprite3d_additive.wgsl"
    } else {
        "internal://shaders/sprite3d.wgsl"
    }
}

// ── Sprite instances ───────────────────────────────────────────

/// One live `env_sprite` / `env_glow` visual.
struct SpriteFx {
    entity: EntityId,
    /// Additive blending (glow/additive render modes or additive format).
    additive: bool,
    /// Glow render path: additive, optional screen-size scaling.
    glow: bool,
    /// `renderfx` 14 cancels glow distance scaling and fade.
    const_glow: bool,
    target: Option<Box<str>>,
    /// Origin (glow fade distance reference).
    origin: Vec3,
    /// Per-frame texture URIs.
    uris: std::sync::Arc<[String]>,
    /// Animation position in frames (`framerate` fps) and mode state.
    frame_pos: f32,
    framerate: f32,
    play_once: bool,
    playing: bool,
    /// Seconds left in a play-once run.
    once_left: f32,
    visible: bool,
    /// Visual components currently attached to the entity.
    applied: bool,
    /// Sprite URI currently applied (empty = none).
    applied_uri: String,
    /// `scale` is baked into the quad extents.
    scale: f32,
    /// Current quad-path mesh and its culling radius.
    mesh: MeshHandle,
    mesh_radius: f32,
    /// Linear tint RGB (`rendercolor`), `renderamt`-derived base alpha.
    tint: [f32; 3],
    base_alpha: f32,
    renderfx: u32,
    /// Per-sprite phase so same-typed pulses don't blink in sync.
    phase: f32,
    /// Applied alpha bucket (`u8::MAX` = nothing applied yet).
    bucket: u8,
}

impl SpriteFx {
    /// Currently displayed frame index, clamped to the frame count.
    fn frame(&self) -> u32 {
        if self.frames() == 0 {
            0
        } else {
            (self.frame_pos.floor() as u32).min(self.frames() - 1)
        }
    }

    fn frames(&self) -> u32 {
        self.uris.len() as u32
    }
}

// ── Studio instances ───────────────────────────────────────────

/// True when the entity's `model` key names an external studio model the
/// shared pipeline can load (`models/**.mdl`); `*N` brush models, `.spr`
/// quads and bare names are not.
fn model_is_studio(kv: &EntityKv) -> bool {
    kv.get("model").is_some_and(|m| {
        let m = m.as_str();
        m.starts_with("models/") && m.ends_with(".mdl")
    })
}

/// GoldSrc `angles` ("pitch yaw roll", degrees; the `angle` key is the
/// yaw-only shorthand) → engine rotation for a studio entity. The reference
/// renderer composes `Rz(yaw)·Ry(pitch)·Rx(roll)` and skinned studio
/// geometry displays its authored axes (no bake in this pipeline), so the
/// engine quaternion is the same composition — the same convention the
/// replicated-prop spawners already use.
fn gold_angles_rotation(kv: &EntityKv) -> Quat {
    let (pitch, yaw, roll) =
        match parse_vec3_str(kv.get("angles").map(String::as_str).unwrap_or("")) {
            Some([pitch, yaw, roll]) => (pitch, yaw, roll),
            None => (0.0, kv_f32(kv, "angle", 0.0), 0.0),
        };
    Quat::from_rotation_z(yaw.to_radians())
        * Quat::from_rotation_y(pitch.to_radians())
        * Quat::from_rotation_x(roll.to_radians())
}

/// One live external studio-model visual (`env_glow` / `env_sprite` /
/// `cycler_sprite` / `func_illusionary` with a `models/**.mdl` model). The
/// mesh/animation upload itself rides the shared studio pipeline — this
/// module only spawns the entity ([`Effects::make_model`]) and drives its
/// visibility and clock afterwards.
struct StudioFx {
    entity: EntityId,
    target: Option<Box<str>>,
    /// `env_glow` never responds to Use in the reference engine (its
    /// targetname is killtarget only); the other classes toggle.
    toggleable: bool,
    visible: bool,
    /// GoldSrc `framerate` → `AnimationPlayer::speed` (1.0 = authored fps,
    /// 0 = frozen pose).
    speed: f32,
    /// Visibility/speed not yet applied: the `MultiMesh3D` appears when
    /// `Models::sync` uploads the model.
    pending: bool,
}

// ── Beam instances ─────────────────────────────────────────────

/// Beam endpoint: a fixed world point or a targetname resolved per tick.
#[derive(Debug, PartialEq)]
enum Endpoint {
    Fixed(Vec3),
    Named(Box<str>),
}

/// One live `env_beam`.
struct BeamFx {
    entity: EntityId,
    /// Pinned dynamic ribbon mesh (fixed vertex count per beam).
    mesh: MeshHandle,
    segments: usize,
    start: Endpoint,
    end: Endpoint,
    laser: bool,
    source: usize,
    server_end: Option<(Vec3, f32)>,
    /// Transient weapon-FX flavor (None on map beams). Segments recycle
    /// slots of their own flavor and re-tint when that look changes.
    segment: Option<SegmentKind>,
    expires: Option<f32>,
    spot: Option<SpriteFx>,
    /// A start-only discharge picks a new wall contact at each strike.
    radius: f32,
    contact: Option<Vec3>,
    /// Own origin: the fallback endpoint when a name is missing.
    origin: Vec3,
    /// Ribbon half-width in world units.
    half_width: f32,
    /// `NoiseAmplitude` key in hundredths.
    noise: f32,
    /// `TextureScroll` key (0–100).
    scroll: f32,
    /// Additive tint: `rendercolor` × `renderamt` brightness.
    tint: [f32; 4],
    /// Beam sprite name; texture URI adds frame `frame`.
    texture: Box<str>,
    frame: u32,
    /// Beam texture frame width in texels (u edge inset when sampling).
    tex_width: f32,
    /// Strike timing (`life` 0 = permanent), plus the toggle/random flags.
    life: f32,
    restrike: f32,
    random: bool,
    /// A disabled strike loop must not restart when its cooldown expires.
    enabled: bool,
    target: Option<Box<str>>,
    /// Current visible/strike state and bookkeeping.
    on: bool,
    applied: bool,
    strike_left: f32,
    off_left: f32,
    noise_phase: f32,
    rng: u32,
    material: Option<MaterialHandle>,
}

impl BeamFx {
    /// True when endpoint positions must be refreshed from live entities.
    fn tracks_entities(&self) -> bool {
        matches!(self.start, Endpoint::Named(_)) || matches!(self.end, Endpoint::Named(_))
    }
}

/// Beam endpoint from a target keyvalue (any non-empty name).
fn named_endpoint(value: &str) -> Option<Endpoint> {
    let name = value.trim();
    (!name.is_empty()).then_some(Endpoint::Named(name.into()))
}

/// A beam ribbon's initial (degenerate but valid) packed mesh: the vertex
/// count is fixed at creation so every rebuild stays a same-size upload.
fn empty_ribbon(segments: usize) -> Mesh {
    let mut mesh = Mesh::empty();
    let verts = segments * 2;
    mesh.positions.resize(verts, [0.0; 3]);
    mesh.normals.resize(verts, [0.0; 3]);
    mesh.uvs.resize(verts, [0.0; 2]);
    mesh.vertex_size = 32;
    mesh.vertex_bytes.resize(verts * 32, 0);
    ribbon_indices(&mut mesh.indices, segments);
    mesh.bounds_min = [-0.5; 3];
    mesh.bounds_max = [0.5; 3];
    mesh
}

fn ribbon_indices(indices: &mut Vec<u32>, rows: usize) {
    let count = (rows - 1) * 6;
    if indices.len() == count {
        return;
    }
    indices.clear();
    indices.reserve(count);
    for row in 0..rows as u32 - 1 {
        // Rows are (left, right), not clockwise quad corners. Share the
        // diagonal from this row's right to the next row's left.
        let i = row * 2;
        indices.extend_from_slice(&[i, i + 1, i + 2, i + 1, i + 3, i + 2]);
    }
}

/// Per-beam ribbon shape parameters, fixed at spawn.
struct RibbonShape {
    /// Ribbon half-width in world units.
    half_width: f32,
    /// `NoiseAmplitude` key in hundredths.
    noise: f32,
    /// Continuous phase, shared by a beam's core and its glow.
    noise_off: f32,
    /// Texture-along offset at the beam start (scroll + time, in 0..1).
    scroll_uv: f32,
    /// Beam texture width in texels (u edge inset for clean sampling).
    tex_width: f32,
    /// Allocated row count (2 vertices per row); the rebuild may collapse
    /// rows beyond the live segment density onto the last one.
    segments: usize,
}

/// Rebuild the beam ribbon into `scratch` (fixed 2×`segments` vertices) and
/// return the tight local AABB. Vertices are absolute world positions; the
/// carrier entity keeps an identity transform. The live segment count
/// follows the reference density and thins out for wide bolts (segment
/// spacing below the half-width diagonal would fold and overlap quads);
/// unused tail rows collapse onto the last one so the upload stays the
/// allocated size.
fn rebuild_ribbon(
    scratch: &mut Mesh,
    lut: &[f32; NOISE_DIVISIONS],
    start: Vec3,
    end: Vec3,
    eye: Vec3,
    shape: &RibbonShape,
) -> Option<[f32; 6]> {
    let RibbonShape {
        half_width,
        noise,
        noise_off,
        scroll_uv,
        tex_width,
        segments,
    } = *shape;
    let verts = segments * 2;
    if verts < 4 {
        return None;
    }
    let delta = end - start;
    let len = delta.length();
    if len < 1e-3 {
        return None;
    }
    let dir = delta / len;
    // Fixed perpendicular for the noise displacement: the world axis least
    // parallel to the beam, crossed with the beam direction.
    let axis = [Vec3::X, Vec3::Y, Vec3::Z]
        .into_iter()
        .min_by(|a, b| dir.dot(*a).abs().total_cmp(&dir.dot(*b).abs()))
        .unwrap_or(Vec3::Z);
    let perp = dir.cross(axis);
    let perp = if perp.length_squared() > 1e-6 {
        perp.normalize()
    } else {
        Vec3::Y
    };
    // Interpolate neighbouring samples rather than jittering each row
    // independently. A broad bend and two finer ripples share the anchors.
    let noise_scale = noise * 0.001 * len;
    let sample = |x: f32| {
        let i = x as usize;
        let a = lut[i % NOISE_DIVISIONS];
        a + (lut[(i + 1) % NOISE_DIVISIONS] - a) * x.fract()
    };
    // Segment density follows the reference renderer: one per ~4 world units
    // with noise, one per ~13 without, capped by the allocated rows — then
    // thinned out so consecutive quads (a half-width diagonal apart) cannot
    // fold and overlap additively. Wide bolts keep few long segments; the
    // fixed-size mesh's tail rows collapse onto the last one.
    let density = if noise > 0.5 { len * 0.25 } else { len * 0.075 };
    let initial = (density + 3.0).min(segments as f32).max(2.0) as usize;
    let max_spacing = half_width * 0.5 * std::f32::consts::SQRT_2;
    let spacing = len / (initial - 1) as f32;
    let used = if spacing < max_spacing {
        ((len / max_spacing) as usize + 1).clamp(2, initial)
    } else {
        initial
    };
    // Half-texel inset across the ribbon width keeps its edges from
    // bleeding across the repeat-wrapped texture seam.
    let u_inset = 0.5 / tex_width.max(1.0);
    let denom = (used - 1) as f32;

    scratch.positions.clear();
    scratch.normals.clear();
    scratch.uvs.clear();
    ribbon_indices(&mut scratch.indices, segments);
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    // The whole ribbon shares ONE facing axis, perpendicular to the beam and
    // the view ray to its midpoint. A per-segment axis fans into twisting,
    // crossing quads around the camera or on bending bolts. Degenerate view
    // rays (looking straight along the beam) fall back to the fixed
    // perpendicular.
    let facing = dir.cross(eye - (start + delta * 0.5));
    let facing = if facing.length_squared() > 1e-6 {
        facing.normalize()
    } else {
        perp
    };
    // One ribbon row per used segment: two vertices across, `used` along.
    for i in 0..used {
        let f = i as f32 / denom;
        let mut center = start + delta * f;
        if noise > 0.0 && i != 0 && i + 1 != used {
            let bend = sample(noise_off + 5. * f)
                + 0.3 * sample(noise_off + 17. * f + 23.)
                + 0.1 * sample(noise_off + 43. * f + 61.);
            center += facing * (bend * noise_scale * 4. * f * (1. - f));
        }
        let a = center + facing * half_width;
        let b = center - facing * half_width;
        let v = f * (len / BEAM_TEX_SPAN) + scroll_uv;
        for (p, u_raw) in [(a, 0.0), (b, 1.0)] {
            let u = u_inset + u_raw * (1.0 - 2.0 * u_inset);
            scratch.positions.push(p.to_array());
            // normal.x carries the normalized length coordinate for the
            // shader's shade-in/out term; the ribbon is unlit.
            scratch.normals.push([f, 0.0, 0.0]);
            scratch.uvs.push([u, v]);
            for (k, val) in p.to_array().into_iter().enumerate() {
                min[k] = min[k].min(val);
                max[k] = max[k].max(val);
            }
        }
    }
    // Rows past `used` duplicate the final one: the upload stays the
    // allocated size while the extra quads collapse to zero area and the
    // local AABB hugs the live geometry.
    let last = (used - 1) * 2;
    for _ in used..segments {
        scratch.positions.push(scratch.positions[last]);
        scratch.positions.push(scratch.positions[last + 1]);
        scratch.normals.push(scratch.normals[last]);
        scratch.normals.push(scratch.normals[last + 1]);
        scratch.uvs.push(scratch.uvs[last]);
        scratch.uvs.push(scratch.uvs[last + 1]);
    }
    // Prepack the standard 32-byte vertex layout (position f32×3 + normal
    // f32×3 + uv f32×2) — `beam.wgsl` declares exactly this layout.
    let n = scratch.positions.len();
    scratch.vertex_size = 32;
    scratch.vertex_bytes.clear();
    scratch.vertex_bytes.reserve(n * 32);
    for i in 0..n {
        for value in scratch.positions[i] {
            scratch.vertex_bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in scratch.normals[i] {
            scratch.vertex_bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in scratch.uvs[i] {
            scratch.vertex_bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    scratch.bounds_min = min;
    scratch.bounds_max = max;
    Some([min[0], min[1], min[2], max[0], max[1], max[2]])
}

/// One `env_render`: when its `trigger` fires, rewrite the render properties
/// of every entity named `target` (except the ones its spawnflags keep).
struct RenderCmd {
    brushes: Vec<(EntityId, MaterialHandle)>,
    trigger: Box<str>,
    target: Box<str>,
    keep_fx: bool,
    keep_amt: bool,
    keep_mode: bool,
    keep_color: bool,
    rendermode: u32,
    alpha: Option<f32>,
    color: Option<[f32; 3]>,
    renderfx: Option<u32>,
}

/// Emission payload of a point emitter (`env_blood` / `env_bubbles` /
/// `env_funnel`).
#[derive(Clone, Copy)]
enum EmitterKind {
    /// One burst per trigger.
    Blood {
        blood: BloodColor,
        scale: f32,
        count: u32,
    },
    /// Periodic bubble bursts while enabled.
    Bubbles { density: u32, period: f32 },
    /// One trigger runs a steam column for [`FUNNEL_DURATION`].
    Funnel,
}

/// A named point emitter. `next` is the next burst time (bubbles) or next
/// emit time (funnel); `until` bounds the funnel burst window.
struct Emitter {
    kind: EmitterKind,
    origin: Vec3,
    /// Brush model bounds (`env_bubbles` emission volume; None = point).
    bounds: Option<([f32; 3], [f32; 3])>,
    target: Option<Box<str>>,
    enabled: bool,
    next: f32,
    until: f32,
    rng: u32,
}

/// `env_render` keyvalues → command (None when unusable).
fn parse_render_cmd(kv: &EntityKv) -> Option<RenderCmd> {
    let target = kv.get("target").map(String::as_str).map(str::trim)?;
    if target.is_empty() {
        return None;
    }
    let trigger = target_name(kv)?;
    let flags = kv_u32(kv, "spawnflags", 0);
    let alpha = kv
        .contains_key("renderamt")
        .then(|| (kv_f32(kv, "renderamt", 255.0) / 255.0).clamp(0.0, 1.0));
    let renderfx = kv
        .contains_key("renderfx")
        .then(|| kv_u32(kv, "renderfx", 0));
    Some(RenderCmd {
        brushes: Vec::new(),
        trigger,
        target: target.into(),
        keep_fx: flags & SF_RENDER_KEEP_FX != 0,
        keep_amt: flags & SF_RENDER_KEEP_AMT != 0,
        keep_mode: flags & SF_RENDER_KEEP_MODE != 0,
        keep_color: flags & SF_RENDER_KEEP_COLOR != 0,
        rendermode: kv_u32(kv, "rendermode", 0),
        alpha,
        color: kv_color(kv, "rendercolor"),
        renderfx,
    })
}

/// Emitter keyvalues → emitter. `seed` derives the xorshift stream;
/// `bounds` is the brush model's world bounds (bubble emission volume).
fn parse_emitter(
    kv: &EntityKv,
    class: &str,
    seed: u32,
    bounds: Option<([f32; 3], [f32; 3])>,
) -> Emitter {
    let spawnflags = kv_u32(kv, "spawnflags", 0);
    let kind = match class {
        "env_blood" => {
            let blood = if kv_u32(kv, "color", 0) == 1 {
                BloodColor::Yellow
            } else {
                BloodColor::Red
            };
            let amount = kv_f32(kv, "amount", 100.0).clamp(1.0, 300.0);
            EmitterKind::Blood {
                blood,
                scale: 0.6 * amount / 100.0,
                count: (amount / 100.0).round().clamp(1.0, 3.0) as u32,
            }
        }
        "env_bubbles" => EmitterKind::Bubbles {
            density: kv_u32(kv, "density", 2).clamp(1, BUBBLE_MAX_DENSITY),
            period: 1.0
                / kv_f32(kv, "frequency", 2.0).clamp(BUBBLE_MIN_FREQUENCY, BUBBLE_MAX_FREQUENCY),
        },
        _ => EmitterKind::Funnel,
    };
    let target = target_name(kv);
    Emitter {
        kind,
        origin: kv_origin(kv),
        bounds,
        // Blood only ever bursts on a trigger, so it starts dormant.
        // Bubbles are on unless their start-off flag is set; funnels run
        // free when unnamed (a named funnel waits for its trigger).
        enabled: match kind {
            EmitterKind::Blood { .. } => false,
            EmitterKind::Bubbles { .. } => spawnflags & SF_BUBBLES_START_OFF == 0,
            EmitterKind::Funnel => target.is_none(),
        },
        target,
        next: 0.0,
        until: FUNNEL_DURATION,
        rng: seed.wrapping_mul(0x9E37_79B9) | 1,
    }
}

// ── Effects ────────────────────────────────────────────────────

/// Generic GoldSrc point-effect visuals for one map. Load once per map,
/// [`Effects::fire`] named activations (replicated train-ride triggers route
/// here), and [`Effects::tick`] every client frame with the camera eye.
pub struct Effects {
    /// Asset root the map's sprite files resolve under.
    root: PathBuf,
    epoch: u64,
    time: f32,
    /// Client `EntityName` component id (0 = live endpoint tracking off).
    entity_name_id: ComponentId,
    sprs: HashMap<Box<str>, SprInfo>,
    materialized: HashSet<(Box<str>, u32)>,
    quad_meshes: HashMap<(SprGeometry, u32), MeshHandle>,
    sprite_materials: HashMap<SpriteMatKey, MaterialHandle>,
    beam_materials: HashMap<BeamMatKey, MaterialHandle>,
    sprites: Vec<SpriteFx>,
    studios: Vec<StudioFx>,
    beams: Vec<BeamFx>,
    transient: Vec<Transient>,
    /// Refreshed RPG laser dot (`TempEntity::Dot`).
    dot: Option<Spot>,
    /// Refreshed energy-beam end glow (`TempEntity::Energy`, continuous).
    energy_glow: Option<Spot>,
    render_cmds: Vec<RenderCmd>,
    emitters: Vec<Emitter>,
    fragments: Fragments,
    decals: Decals,
    hulls: Option<PlayerHulls>,
    /// Static BSP targetname → origin map (beam endpoint fallback).
    name_positions: HashMap<Box<str>, (Vec3, Option<EntityId>)>,
    /// Per-tick live entity name → world position map (never cached across
    /// ticks; reused to avoid reallocation).
    live_names: HashMap<Box<str>, Vec3>,
    scratch: Mesh,
    lut: [f32; NOISE_DIVISIONS],
}

impl Effects {
    /// Scan the BSP entity list and materialize every `env_sprite`,
    /// `env_glow`, `env_beam` and `env_laser` onto the client world.
    ///
    /// Individual broken entries (unreadable sprite files, unknown beam
    /// targets, ring beams) are logged and skipped, so a partially broken
    /// asset tree still renders the rest of the map's effects.
    #[must_use]
    pub fn load(api: &EngineApi, root: &Path, bsp: &Path, entities: &[EntityKv]) -> Self {
        let bsp_bytes = std::fs::read(bsp).ok();
        let hulls = bsp_bytes
            .as_deref()
            .and_then(|bytes| PlayerHulls::from_bytes(bytes).ok());
        // Brush model bounds, for emitter emission volumes.
        let brush_bounds = bsp_bytes
            .as_deref()
            .and_then(|bytes| gold_bsp_common::model_bounds_from_bytes(bytes).ok());
        let mut fx = Self {
            root: root.to_path_buf(),
            epoch: api.scene.epoch(),
            time: 0.0,
            entity_name_id: api
                .client_world
                .register_component("EntityName", ENTITY_NAME_MAX, 1)
                .unwrap_or(0),
            sprs: HashMap::new(),
            materialized: HashSet::new(),
            quad_meshes: HashMap::new(),
            sprite_materials: HashMap::new(),
            beam_materials: HashMap::new(),
            sprites: Vec::new(),
            studios: Vec::new(),
            beams: Vec::new(),
            transient: Vec::new(),
            dot: None,
            energy_glow: None,
            render_cmds: Vec::new(),
            emitters: Vec::new(),
            fragments: Fragments::default(),
            decals: Decals::load(api, root, hulls.as_ref(), entities),
            hulls,
            name_positions: HashMap::new(),
            live_names: HashMap::new(),
            scratch: Mesh::empty(),
            lut: noise_lut(),
        };
        // Movers replicate the BSP model index, not their targetname. Capture
        // their handles from the initial snapshot, then follow the same
        // interpolated transform as the visible brush.
        if entities.iter().any(|kv| {
            matches!(
                kv.get("classname").map(String::as_str),
                Some("env_beam" | "env_laser")
            )
        }) {
            let id = BspModel::index();
            let world = &api.client_world;
            let brushes: HashMap<_, _> = world
                .query(&[id], &[])
                .into_iter()
                .filter_map(|e| Some((world.get::<BspModel>(e, id)?.index, e)))
                .collect();
            for kv in entities {
                if let Some(name) = target_name(kv) {
                    let brush = gold_game::level::model(kv).and_then(|i| brushes.get(&i).copied());
                    fx.name_positions
                        .entry(name)
                        .or_insert((kv_origin(kv), brush));
                }
            }
        }
        for (index, kv) in entities.iter().enumerate() {
            let class = kv.get("classname").map(String::as_str).unwrap_or("");
            match class {
                "env_sprite" | "env_glow" | "cycler_sprite" => {
                    if model_is_studio(kv) {
                        if let Some(studio) = fx.make_model(api, kv) {
                            fx.studios.push(studio);
                        }
                    } else if let Some(sprite) = fx.make_sprite(api, kv) {
                        fx.sprites.push(sprite);
                    }
                }
                "func_illusionary" => {
                    if let Some(studio) = fx.make_model(api, kv) {
                        fx.studios.push(studio);
                    }
                }
                "env_beam" | "env_laser" => fx.spawn_beam(api, index, kv, None),
                "env_render" => {
                    if let Some(cmd) = parse_render_cmd(kv) {
                        fx.render_cmds.push(cmd);
                    }
                }
                "env_blood" | "env_bubbles" | "env_funnel" => {
                    let seed = (fx.emitters.len() as u32).wrapping_add(1);
                    let bounds = gold_game::level::model(kv).and_then(|i| {
                        brush_bounds
                            .as_ref()
                            .and_then(|b| b.get(i as usize).copied())
                    });
                    fx.emitters.push(parse_emitter(kv, class, seed, bounds));
                }
                _ => {}
            }
        }
        log::info!(
            "[gold-fx] loaded {} sprite(s), {} studio model(s), {} beam(s), \
             {} emitter(s) from {}",
            fx.sprites.len(),
            fx.studios.len(),
            fx.beams.len(),
            fx.emitters.len(),
            root.display()
        );
        fx
    }

    /// A killtarget removes the effect permanently, including future strikes.
    pub fn kill(&mut self, api: &EngineApi, target: &str) {
        self.sprites.retain(|s| {
            if s.target.as_deref() != Some(target) {
                return true;
            }
            api.client_world.destroy(s.entity);
            false
        });
        self.studios.retain(|s| {
            if s.target.as_deref() != Some(target) {
                return true;
            }
            api.client_world.destroy(s.entity);
            false
        });
        self.beams.retain(|b| {
            if b.target.as_deref() != Some(target) {
                return true;
            }
            api.client_world.destroy(b.entity);
            if let Some(spot) = &b.spot {
                api.client_world.destroy(spot.entity);
            }
            api.mesh.unpin(b.mesh);
            false
        });
        self.emitters
            .retain(|e| e.target.as_deref() != Some(target));
        self.render_cmds.retain(|c| c.trigger.as_ref() != target);
    }

    /// Fire a named activation: toggles named sprites between visible and
    /// hidden (or restarts play-once runs), toggles permanent beams, and
    /// starts/stops strike-timed beams.
    pub fn fire(&mut self, api: &EngineApi, target: &str) {
        if target.is_empty() {
            return;
        }
        self.decals.fire(api, self.hulls.as_ref(), target);
        // env_render commands fire before the plain toggles so a render
        // rewrite and an on/off toggle on the same entity compose sanely.
        let cmds = std::mem::take(&mut self.render_cmds);
        for cmd in &cmds {
            if cmd.trigger.as_ref() == target {
                self.apply_render(api, cmd);
            }
        }
        self.render_cmds = cmds;

        let mut emitters = std::mem::take(&mut self.emitters);
        for e in &mut emitters {
            if e.target.as_deref() != Some(target) {
                continue;
            }
            match e.kind {
                EmitterKind::Blood { .. } => self.blood_burst(api, e),
                EmitterKind::Funnel => {
                    e.enabled = true;
                    e.until = self.time + FUNNEL_DURATION;
                    e.next = self.time;
                }
                EmitterKind::Bubbles { .. } => {
                    e.enabled = !e.enabled;
                    e.next = self.time;
                }
            }
        }
        self.emitters = emitters;

        let mut sprites = std::mem::take(&mut self.sprites);
        for s in &mut sprites {
            if s.target.as_deref() != Some(target) {
                continue;
            }
            if s.play_once {
                if s.playing {
                    // Triggered mid-run: stop and hide immediately.
                    s.playing = false;
                    s.visible = false;
                } else {
                    s.visible = true;
                    s.playing = true;
                    s.frame_pos = 0.0;
                    s.once_left = once_duration(s.framerate, s.frames());
                }
            } else {
                s.visible = !s.visible;
            }
            if s.visible {
                // Force a full re-apply on the next tick.
                s.bucket = u8::MAX;
                s.applied_uri.clear();
            } else if s.applied {
                self.detach_sprite(api, s);
            }
        }
        self.sprites = sprites;

        let mut studios = std::mem::take(&mut self.studios);
        for s in &mut studios {
            if !s.toggleable || s.target.as_deref() != Some(target) {
                continue;
            }
            s.visible = !s.visible;
            s.pending = true;
        }
        self.studios = studios;

        let mut beams = std::mem::take(&mut self.beams);
        for b in &mut beams {
            if b.target.as_deref() != Some(target) {
                continue;
            }
            b.enabled = !b.enabled;
            b.server_end = None;
            if b.enabled {
                start_strike(b);
            } else {
                b.on = false;
            }
        }
        self.beams = beams;
    }

    /// Advance every effect by `dt` seconds. `eye` is the camera world
    /// position (beam ribbons orient toward it; glow brightness fades with
    /// view distance).
    pub fn tick(&mut self, api: &EngineApi, dt: f32, eye: Vec3) {
        let epoch = api.scene.epoch();
        if epoch != self.epoch {
            self.reset(api, epoch);
        }
        self.time += dt;
        self.tick_transient(api, dt, eye);
        self.tick_spots(api, dt, eye);
        self.tick_emitters(api);
        if let Some(hulls) = &self.hulls {
            self.fragments.tick(api, hulls, dt);
        }

        // Live named-entity positions once per tick, only when a beam needs
        // them; the map is otherwise static.
        if self.entity_name_id != 0 && self.beams.iter().any(BeamFx::tracks_entities) {
            self.refresh_live_names(api);
        }

        let mut sprites = std::mem::take(&mut self.sprites);
        for s in &mut sprites {
            self.update_sprite(api, s, dt, eye);
        }
        self.sprites = sprites;

        // Studio fx: the model uploads through the shared pipeline
        // (`Models::sync` picks up the `StudioModel` component). Once its
        // `MultiMesh3D` exists, apply the pending visibility and the
        // `framerate` clock; afterwards only existence is watched.
        let mut studios = std::mem::take(&mut self.studios);
        studios.retain_mut(|s| {
            let w = &api.client_world;
            if !w.is_alive(s.entity) {
                return false;
            }
            if !s.pending {
                return true;
            }
            let mm_id = MultiMesh3D::index();
            if let Some(mut mm) = w.get::<MultiMesh3D>(s.entity, mm_id) {
                mm.layer_mask = u32::from(s.visible);
                w.set(s.entity, mm_id, mm);
                if s.speed != 1.0 {
                    let ap_id = AnimationPlayer::index();
                    if let Some(mut player) = w.get::<AnimationPlayer>(s.entity, ap_id) {
                        player.speed = s.speed;
                        w.set(s.entity, ap_id, player);
                    }
                }
                s.pending = false;
            }
            true
        });
        self.studios = studios;

        let mut beams = std::mem::take(&mut self.beams);
        for b in &mut beams {
            if b.expires.is_some_and(|until| until <= self.time) {
                b.on = false;
                if !b.applied {
                    continue;
                }
            }
            self.update_beam(api, b, dt, eye);
        }
        self.beams = beams;
    }

    /// Scene flush has already reclaimed the host material store.
    pub(crate) fn reset(&mut self, api: &EngineApi, epoch: u64) {
        self.epoch = epoch;
        self.time = 0.0;
        self.decals = Decals::default();
        self.transient.clear();
        self.dot = None;
        self.energy_glow = None;
        self.emitters.clear();
        self.render_cmds.clear();
        self.fragments = Fragments::default();
        self.sprite_materials.clear();
        self.beam_materials.clear();
        for (_, handle) in self.quad_meshes.drain() {
            api.mesh.unpin(handle);
        }
        for b in self.beams.drain(..) {
            api.mesh.unpin(b.mesh);
        }
        self.sprites.clear();
        self.studios.clear();
        self.materialized.clear();
        self.live_names.clear();
    }

    /// Refresh the live name → position map from the client world (entities
    /// carrying `EntityName` + `WorldTransformComponent`).
    fn refresh_live_names(&mut self, api: &EngineApi) {
        self.live_names.clear();
        let wt_id = <WorldTransformComponent as Component>::index();
        for entity in api.client_world.query(&[self.entity_name_id, wt_id], &[]) {
            let Some(name) = api
                .client_world
                .get::<EntityName>(entity, self.entity_name_id)
            else {
                continue;
            };
            let key = name.as_str();
            if key.is_empty() || self.live_names.contains_key(key) {
                continue;
            }
            if let Some(t) = api
                .client_world
                .get::<WorldTransformComponent>(entity, wt_id)
            {
                self.live_names.insert(key.into(), t.position);
            }
        }
    }

    /// Resolve one beam endpoint: live entity position when tracked, else the
    /// named BSP entity's spawn origin. Unresolvable names fall back to the
    /// beam's own origin; the resulting degenerate beam draws nothing.
    fn resolve(&self, api: &EngineApi, endpoint: &Endpoint, fallback: Vec3) -> Vec3 {
        match endpoint {
            Endpoint::Fixed(p) => *p,
            Endpoint::Named(name) => {
                if let Some(&position) = self.live_names.get(name) {
                    return position;
                }
                let Some(&(origin, brush)) = self.name_positions.get(name) else {
                    return fallback;
                };
                brush
                    .and_then(|e| {
                        api.client_world
                            .get::<TransformComponent>(e, TransformComponent::index())
                    })
                    .map_or(origin, |t| t.position)
            }
        }
    }

    // ── Spawning ───────────────────────────────────────────────

    fn make_sprite(&mut self, api: &EngineApi, kv: &EntityKv) -> Option<SpriteFx> {
        let glow_class = kv.get("classname").map(String::as_str) == Some("env_glow");
        let model = kv
            .get("model")
            .map(String::as_str)
            .unwrap_or(DEFAULT_SPRITE_MODEL);
        if model.ends_with(".mdl") || model.ends_with(".bsp") {
            log::debug!("[gold-fx] non-sprite model '{model}' skipped (sprites only)");
            return None;
        }
        let Some(name) = sprite_name(model) else {
            log::debug!("[gold-fx] sprite with unusable model '{model}' skipped");
            return None;
        };
        let info = spr_info(&self.root, &mut self.sprs, &name)?;
        if info.geometry.is_empty() {
            return None;
        }
        let scale = kv_f32(kv, "scale", 1.0).max(0.001);
        let rendermode = kv_u32(kv, "rendermode", 0);
        // env_glow forces the glow path; env_sprite opts in via rendermode 3.
        let glow = glow_class || rendermode == 3;
        let spawnflags = kv_u32(kv, "spawnflags", 0);
        let renderamt = kv_f32(kv, "renderamt", 255.0);
        let color = kv_color(kv, "rendercolor").unwrap_or([1.0; 3]);
        // Hammer's "0 0 0" rendercolor means white (reference renderer quirk).
        let tint = if color == [0.0; 3] { [1.0; 3] } else { color };
        let renderfx = kv_u32(kv, "renderfx", 0);
        let frames = info.frame_count;
        let framerate = kv_f32(kv, "framerate", 10.0);
        let play_once = spawnflags & SF_SPRITE_PLAY_ONCE != 0;
        // Unnamed sprites are always on; named ones need Start On (or a
        // play-once run, which starts on its own). env_glow ignores Use in
        // the reference engine — its targetname is killtarget only — so it
        // renders from spawn regardless of both.
        let visible = glow_class
            || target_name(kv).is_none()
            || spawnflags & SF_SPRITE_START_ON != 0
            || play_once;
        // Additive blending: glow/additive render modes, or an additive .spr
        // format (the formats are interchangeable in the reference engine).
        let additive = glow || rendermode == 5 || info.additive;

        let entity = api.client_world.spawn();
        let origin = kv_origin(kv);
        api.client_world.set(
            entity,
            <TransformComponent as Component>::index(),
            TransformComponent {
                position: origin,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        let uris = info.uris.clone();
        Some(SpriteFx {
            entity,
            glow,
            const_glow: renderfx == RFX_CONSTANT_GLOW,
            additive,
            target: target_name(kv),
            origin,
            uris,
            frame_pos: 0.0,
            framerate,
            play_once,
            playing: play_once || framerate > 0.0,
            once_left: once_duration(framerate, frames),
            visible,
            applied: false,
            applied_uri: String::new(),
            scale,
            mesh: MeshHandle::INVALID,
            mesh_radius: 0.,
            tint,
            base_alpha: if rendermode == 1 {
                1.0
            } else {
                renderamt / 255.0
            },
            renderfx,
            phase: {
                let mut seed = (entity as u32) | 1;
                xorshift01(&mut seed)
            },
            bucket: u8::MAX,
        })
    }

    /// One external studio model (`models/**.mdl`) on `env_glow` /
    /// `env_sprite` / `cycler_sprite` / `func_illusionary`: spawn a client
    /// entity carrying `StudioModel` + `StudioAnim` + transform. The shared
    /// pipeline uploads it (body/skin mask row, kv sequence 1:1 clip, model
    /// cached per path across all entities); visibility and the `framerate`
    /// clock are applied by [`Effects::tick`] once the upload lands.
    /// Returns `None` for brush (`*N`) or missing models — the reference
    /// server never spawns those as studio visuals.
    fn make_model(&mut self, api: &EngineApi, kv: &EntityKv) -> Option<StudioFx> {
        let class = kv.get("classname").map(String::as_str).unwrap_or("");
        let model = kv.get("model").map(String::as_str).unwrap_or("");
        if !model_is_studio(kv) {
            log::debug!("[gold-fx] {class} with non-studio model '{model}' skipped");
            return None;
        }
        let entity = api.client_world.spawn();
        api.client_world.set(
            entity,
            <TransformComponent as Component>::index(),
            TransformComponent {
                position: kv_origin(kv),
                rotation: gold_angles_rotation(kv),
                scale: Vec3::splat(kv_f32(kv, "scale", 1.0).max(0.001)),
            },
        );
        let mut studio = StudioModel::from_name(model);
        studio.body = kv_u32(kv, "body", 0);
        studio.skin = kv_u32(kv, "skin", 0);
        api.client_world.set(entity, StudioModel::index(), studio);
        api.client_world.set(
            entity,
            StudioAnim::index(),
            StudioAnim {
                // The kv sequence IS the pose: several of these models keep
                // their rest pose far from the play area in sequence 0.
                // Absent key → sequence 0.
                sequence: kv_u32(kv, "sequence", 0),
                gait_sequence: 0,
            },
        );
        // env_glow renders unconditionally (its targetname is killtarget
        // only); env_sprite honours Start On; named func_illusionary and
        // cycler_sprite are Use toggles.
        let glow = class == "env_glow";
        let spawnflags = kv_u32(kv, "spawnflags", 0);
        let visible = glow
            || target_name(kv).is_none()
            || spawnflags & SF_SPRITE_START_ON != 0
            || spawnflags & SF_SPRITE_PLAY_ONCE != 0;
        let framerate = kv_f32(kv, "framerate", 1.0);
        Some(StudioFx {
            entity,
            target: target_name(kv),
            toggleable: !glow,
            visible,
            speed: if framerate.is_finite() {
                framerate.clamp(0.0, MAX_STUDIO_FRAMERATE)
            } else {
                1.0
            },
            pending: true,
        })
    }

    fn spawn_beam(&mut self, api: &EngineApi, source: usize, kv: &EntityKv, span: Option<Segment>) {
        let laser = kv.get("classname").is_some_and(|c| c == "env_laser");
        let spawnflags = kv_u32(kv, "spawnflags", 0);
        if !laser && spawnflags & SF_BEAM_RING != 0 {
            log::debug!("[gold-fx] ring beam skipped (no torus pass)");
            return;
        }
        let model = kv
            .get("texture")
            .map(String::as_str)
            .unwrap_or("sprites/laserbeam.spr");
        let Some(name) = sprite_name(model) else {
            log::debug!("[gold-fx] beam with unusable texture '{model}' skipped");
            return;
        };
        let frame = kv_u32(kv, "framestart", 0);
        if !ensure_frame(
            api,
            &self.root,
            &mut self.sprs,
            &mut self.materialized,
            &name,
            frame,
        ) {
            log::warn!("[gold-fx] beam texture '{name}#f{frame}' unavailable, beam skipped");
            return;
        }
        let origin = kv_origin(kv);
        // Endpoints: LightningStart/LightningEnd named entities (the `target`
        // key is the Hammer-drawn end when LightningEnd is absent); a missing
        // name falls back to the beam's own origin.
        let start = kv
            .get("LightningStart")
            .and_then(|v| named_endpoint(v))
            .unwrap_or(Endpoint::Fixed(origin));
        let end = kv
            .get(if laser { "LaserTarget" } else { "LightningEnd" })
            .or_else(|| kv.get("target"))
            .and_then(|v| named_endpoint(v));
        let radius = if !laser && end.is_none() {
            kv_f32(kv, "Radius", 0.).max(0.)
        } else {
            0.
        };
        let end = end.unwrap_or(Endpoint::Fixed(origin));
        let (start, end, origin) = if let Some(seg) = span {
            (Endpoint::Fixed(seg.from), Endpoint::Fixed(seg.to), seg.from)
        } else {
            (start, end, origin)
        };
        // Endpoints size the ribbon at spawn: fixed ones resolve directly,
        // named ones fall back to their static BSP origin (their live
        // positions are tracked per tick). Sizing from the beam origin would
        // collapse tracked bolts to a handful of stretched-out segments.
        let (p0, p1) = (
            self.resolve(api, &start, origin),
            self.resolve(api, &end, origin),
        );
        let len = p0.distance(p1);
        if radius == 0.
            && len < 1e-3
            && matches!(start, Endpoint::Fixed(_))
            && matches!(end, Endpoint::Fixed(_))
        {
            return; // Degenerate: both endpoints are the beam origin.
        }
        let noise = kv_f32(kv, "NoiseAmplitude", kv_f32(kv, "noise", 0.0)).clamp(0.0, 255.0);
        // Static endpoints get the exact reference density (1 per ~4 units
        // with noise, ~13 without, capped at the engine's noise divisions);
        // tracked endpoints move, so allocate the full density and let the
        // rebuild thin it out against the live span and width every tick.
        let segments = if radius > 0.
            || matches!(start, Endpoint::Named(_))
            || matches!(end, Endpoint::Named(_))
        {
            NOISE_DIVISIONS
        } else {
            (if noise > 0.5 {
                len * 0.25 + 3.0
            } else {
                len * 0.075 + 3.0
            })
            .clamp(2.0, NOISE_DIVISIONS as f32) as usize
        };
        let tex_width = self
            .sprs
            .get(&name)
            .and_then(|info| info.geometry.get(frame as usize))
            .map(|g| g.width as f32)
            .unwrap_or(64.0);
        let color = kv_color(kv, "rendercolor").unwrap_or([1.0; 3]);
        let brightness = kv_f32(kv, "renderamt", DEFAULT_BEAM_BRIGHTNESS) / 255.0;
        let life = kv_f32(kv, "life", 0.0).max(0.0);
        let target = target_name(kv);
        let enabled = target.is_none() || spawnflags & SF_BEAM_START_ON != 0;

        let entity = api.client_world.spawn();
        api.client_world.set(
            entity,
            <TransformComponent as Component>::index(),
            TransformComponent::default(),
        );
        let mesh = api.mesh.create_from_mesh(&empty_ribbon(segments));
        if mesh == MeshHandle::INVALID {
            log::warn!("[gold-fx] beam ribbon mesh upload failed");
            api.client_world.destroy(entity);
            return;
        }
        api.mesh.pin(mesh);
        let spot = kv
            .get("EndSprite")
            .filter(|name| !name.is_empty())
            .and_then(|name| {
                let mut sprite = EntityKv::from([
                    ("model".into(), name.clone()),
                    ("rendermode".into(), "5".into()),
                ]);
                for key in ["renderamt", "rendercolor"] {
                    if let Some(value) = kv.get(key) {
                        sprite.insert(key.into(), value.clone());
                    }
                }
                self.make_sprite(api, &sprite)
            });
        let mut beam = BeamFx {
            laser,
            source,
            server_end: None,
            segment: span.map(|seg| seg.kind),
            expires: span.map(|_| self.time + BEAM_LIFETIME),
            spot,
            radius,
            contact: None,
            entity,
            mesh,
            segments,
            start,
            end,
            origin,
            // A muzzle starts just in front of the eye. Map-scale bolts
            // there would cover a large wedge of the first-person view, so
            // transient segments carry their own (tenths) BoltWidth instead.
            half_width: if span.is_some() {
                kv_f32(kv, "BoltWidth", 2.5).clamp(0.5, 255.) * 0.1
            } else {
                kv_f32(kv, "BoltWidth", kv_f32(kv, "width", 20.)).clamp(0.5, 255.) * 0.1
            },
            noise,
            scroll: kv_f32(kv, "TextureScroll", kv_f32(kv, "scroll", 35.0)),
            tint: [color[0], color[1], color[2], brightness],
            texture: name,
            frame,
            tex_width,
            life,
            restrike: kv_f32(kv, "StrikeTime", kv_f32(kv, "restrike", 0.0)).max(0.0),
            random: spawnflags & SF_BEAM_RANDOM != 0,
            enabled,
            target,
            on: false,
            applied: false,
            strike_left: 0.0,
            off_left: 0.0,
            noise_phase: 0.,
            // Scatter adjacent beams across the noise table even when
            // multiple discharges start in the same simulation tick.
            rng: (self.beams.len() as u32 + 1).wrapping_mul(0x9E37_79B9),
            material: None,
        };
        if enabled {
            start_strike(&mut beam);
        }
        self.beams.push(beam);
    }

    // ── env_render ─────────────────────────────────────────────

    /// Prepare brush variants while the map's visual and material cache are resident.
    pub(super) fn bind_brushes(
        &mut self,
        api: &EngineApi,
        map: &str,
        entities: &[EntityKv],
        build: &gold_bsp_client::BspBuild,
        cache: &mut gold_bsp_client::BrushMaterialCache,
        children: &HashMap<EntityId, Vec<EntityId>>,
    ) {
        use gold_bsp_client::{ensure_brush_material, BrushShaderKind};
        for cmd in &mut self.render_cmds {
            for e in entities.iter().filter(|e| {
                e.get("targetname")
                    .is_some_and(|name| name == cmd.target.as_ref())
            }) {
                let Some(model) = gold_game::level::model(e) else {
                    continue;
                };
                let mode = if cmd.keep_mode {
                    kv_u32(e, "rendermode", 0)
                } else {
                    cmd.rendermode
                };
                let kind = BrushShaderKind::from_rendermode(mode);
                let alpha = if kind.uses_renderamt() {
                    cmd.alpha
                        .filter(|_| !cmd.keep_amt)
                        .unwrap_or_else(|| kv_u32(e, "renderamt", 255).min(255) as f32 / 255.)
                } else {
                    1.
                };
                for (parent, kids) in children {
                    if !api
                        .client_world
                        .get::<BspModel>(*parent, BspModel::index())
                        .is_some_and(|b| b.index == model)
                    {
                        continue;
                    }
                    // Child order matches the submodel's visual texture groups.
                    for (&kid, group) in kids
                        .iter()
                        .zip(build.visual.groups.iter().filter(|g| g.model == model))
                    {
                        if let Some(mat) = ensure_brush_material(
                            api,
                            cache,
                            map,
                            &group.texture,
                            &build.visual,
                            &build.sidecars,
                            kind,
                            alpha,
                            true,
                        ) {
                            cmd.brushes.push((kid, mat));
                        }
                    }
                }
            }
        }
    }

    /// Apply one render command to the bound brushes, sprites and beams.
    fn apply_render(&mut self, api: &EngineApi, cmd: &RenderCmd) {
        for &(entity, mat) in &cmd.brushes {
            if api.client_world.is_alive(entity) {
                api.client_world.set(
                    entity,
                    DrawMaterial::index(),
                    DrawMaterial::with_handle(mat),
                );
            }
        }
        let mut sprites = std::mem::take(&mut self.sprites);
        for s in &mut sprites {
            if s.target.as_deref() == Some(&cmd.target) {
                self.apply_render_sprite(api, s, cmd);
            }
        }
        self.sprites = sprites;
        for b in &mut self.beams {
            if b.target.as_deref() == Some(&cmd.target) {
                // Beams are always additive; rendermode/renderfx have no
                // beam path here, so only tint keys apply.
                let mut tint = b.tint;
                if !cmd.keep_color {
                    if let Some(c) = cmd.color {
                        tint[0] = c[0];
                        tint[1] = c[1];
                        tint[2] = c[2];
                    }
                }
                if !cmd.keep_amt {
                    if let Some(a) = cmd.alpha {
                        tint[3] = a;
                    }
                }
                b.tint = tint;
                // Drop the cached material: the next visible tick rebuilds
                // and re-applies it with the new tint.
                b.material = None;
            }
        }
    }

    fn apply_render_sprite(&mut self, _api: &EngineApi, s: &mut SpriteFx, cmd: &RenderCmd) {
        if !cmd.keep_mode {
            s.glow = cmd.rendermode == 3;
            s.additive = s.glow || cmd.rendermode == 5;
            if cmd.rendermode == 1 {
                s.base_alpha = 1.0;
            }
        }
        if !cmd.keep_amt {
            if let Some(a) = cmd.alpha {
                s.base_alpha = a;
            }
        }
        if !cmd.keep_color {
            if let Some(c) = cmd.color {
                s.tint = c;
            }
        }
        if !cmd.keep_fx {
            if let Some(fx) = cmd.renderfx {
                s.renderfx = fx;
                s.const_glow = fx == RFX_CONSTANT_GLOW;
            }
        }
        // Force a full re-apply on the next update tick.
        s.bucket = u8::MAX;
        s.applied_uri.clear();
    }

    // ── Emitters ───────────────────────────────────────────────

    /// Advance every point emitter. Emissions feed the shared transient
    /// pool, which enforces the global cap.
    fn tick_emitters(&mut self, api: &EngineApi) {
        let mut emitters = std::mem::take(&mut self.emitters);
        // Cosmetic volumes must not starve short-lived hit and blast feedback.
        let budget = TRANSIENT_CAP * 3 / 4;
        for e in &mut emitters {
            if self.transient.len() >= budget {
                break;
            }
            match e.kind {
                EmitterKind::Blood { .. } => {}
                EmitterKind::Bubbles { density, period } => {
                    if !e.enabled || self.time < e.next {
                        continue;
                    }
                    // Catch up without stacking bursts after a long stall.
                    e.next = e.next.max(self.time - period) + period;
                    for _ in 0..(density as usize).min(budget - self.transient.len()) {
                        // Brush-bounded emitters seed bubbles anywhere in
                        // the volume; point emitters use a small disc.
                        let at = match e.bounds {
                            Some((min, max)) => {
                                let x = min[0] + xorshift01(&mut e.rng) * (max[0] - min[0]);
                                let y = min[1] + xorshift01(&mut e.rng) * (max[1] - min[1]);
                                let z = min[2] + xorshift01(&mut e.rng) * (max[2] - min[2]);
                                Vec3::new(x, y, z)
                            }
                            None => {
                                let a = xorshift01(&mut e.rng) * std::f32::consts::TAU;
                                let r = xorshift01(&mut e.rng) * 8.0;
                                e.origin + Vec3::new(a.cos() * r, a.sin() * r, 0.0)
                            }
                        };
                        let rise = 14.0 + xorshift01(&mut e.rng) * 12.0;
                        let seed = e.rng;
                        self.spawn_bubble(api, at, 0.4 + xorshift01(&mut e.rng) * 0.5, rise, seed);
                    }
                }
                EmitterKind::Funnel => {
                    if !e.enabled || self.time >= e.until || self.time < e.next {
                        continue;
                    }
                    e.next = self.time + FUNNEL_EMIT_PERIOD;
                    let a = xorshift01(&mut e.rng) * std::f32::consts::TAU;
                    let r = xorshift01(&mut e.rng) * 6.0;
                    let seed = e.rng;
                    let at = e.origin
                        + Vec3::new(a.cos() * r, a.sin() * r, xorshift01(&mut e.rng) * 8.0);
                    self.spawn_funnel_smoke(
                        api,
                        at,
                        0.35 + xorshift01(&mut e.rng) * 0.35,
                        30.0 + xorshift01(&mut e.rng) * 30.0,
                        seed,
                    );
                }
            }
        }
        self.emitters = emitters;
    }

    /// One `env_blood` trigger: a main spray plus a couple of droplets for
    /// larger amounts, all capped by the transient pool.
    fn blood_burst(&mut self, api: &EngineApi, e: &mut Emitter) {
        let EmitterKind::Blood {
            blood,
            scale,
            count,
        } = e.kind
        else {
            return;
        };
        let tint = blood.tint();
        self.spawn_transient(
            api,
            "bloodspray.spr",
            e.origin,
            scale,
            0.35,
            0.0,
            Vec3::Z * 24.0,
            temp::Motion::Drift,
            tint,
        );
        for _ in 1..count.max(1) {
            let a = xorshift01(&mut e.rng) * std::f32::consts::TAU;
            let r = 4.0 + xorshift01(&mut e.rng) * 6.0;
            let at = e.origin + Vec3::new(a.cos() * r, a.sin() * r, 0.0);
            self.spawn_transient(
                api,
                "bloodspray.spr",
                at,
                scale * 0.6,
                0.25,
                0.0,
                Vec3::Z * 12.0,
                temp::Motion::Drift,
                tint,
            );
        }
    }

    // ── Per-frame updates ──────────────────────────────────────

    fn update_sprite(&mut self, api: &EngineApi, s: &mut SpriteFx, dt: f32, eye: Vec3) {
        if s.playing {
            if s.framerate > 0.0 && s.frames() > 1 {
                s.frame_pos = (s.frame_pos + dt * s.framerate) % s.frames() as f32;
            }
            if s.play_once {
                s.once_left -= dt;
                if s.once_left <= 0.0 {
                    s.playing = false;
                    s.visible = false;
                }
            }
        }
        if !s.visible {
            if s.applied {
                self.detach_sprite(api, s);
            }
            return;
        }
        let frame = s.frame();
        let Some(uri) = s.uris.get(frame as usize) else {
            return;
        };
        // Alpha: base × renderfx curve × glow glare fade, quantized.
        let mut alpha = s.base_alpha;
        alpha *= renderfx_factor(s.renderfx, self.time + s.phase);
        if s.glow && !s.const_glow {
            let d2 = eye.distance_squared(s.origin).max(1.0);
            alpha *= (GLOW_GLARE_FALLOFF / d2).clamp(GLOW_MIN_BRIGHTNESS, 1.0);
        }
        let bucket = alpha_bucket(alpha);
        if s.applied && bucket == s.bucket && s.applied_uri.as_str() == uri {
            return; // Nothing visible changed this tick.
        }
        let name = sprite_name_of(uri);
        if !ensure_frame(
            api,
            &self.root,
            &mut self.sprs,
            &mut self.materialized,
            name,
            frame,
        ) {
            return;
        }
        let tint = [s.tint[0], s.tint[1], s.tint[2], bucket_alpha(bucket)];
        let world = &api.client_world;
        let geometry = self.sprs[name].geometry[frame as usize];
        let handle = quad_mesh(api, &mut self.quad_meshes, geometry, s.scale.to_bits());
        if handle == MeshHandle::INVALID {
            return;
        }
        if handle != s.mesh {
            s.mesh = handle;
            s.mesh_radius = geometry_radius(geometry, s.scale);
        }
        let key = SpriteMatKey {
            uri: uri.as_str().into(),
            color: color_bits(tint),
            additive: s.additive,
            screen: s.glow && !s.const_glow,
        };
        let material = *self.sprite_materials.entry(key.clone()).or_insert_with(|| {
            let shader = sprite_shader(key.additive);
            let props = props_json(&[
                ("_BaseColor", PropValue::Color(color_from_bits(key.color))),
                (
                    "_SpriteScreen",
                    PropValue::Float(f32::from(u8::from(key.screen))),
                ),
                ("_BaseMap", PropValue::Texture(&key.uri)),
            ]);
            let handle = MaterialHandle(api.materials.create(shader, "", props.as_bytes()));
            if handle.0 == 0 {
                log::warn!("[gold-fx] material for '{}' failed", key.uri);
            }
            handle
        });
        if material.0 != 0 {
            world.set(
                s.entity,
                <Mesh3D as Component>::index(),
                Mesh3D::with_handle(s.mesh)
                    .set_local_bounds([-s.mesh_radius; 3], [s.mesh_radius; 3]),
            );
            world.set(
                s.entity,
                <DrawMaterial as Component>::index(),
                DrawMaterial::with_handle(material),
            );
            s.applied = true;
            s.applied_uri.clone_from(uri);
            s.bucket = bucket;
        }
    }

    /// The material belongs to the shared cache, not to this entity.
    fn detach_sprite(&mut self, api: &EngineApi, s: &mut SpriteFx) {
        let world = &api.client_world;
        world.remove(s.entity, <Mesh3D as Component>::index());
        world.remove(s.entity, <DrawMaterial as Component>::index());
        s.applied = false;
        s.applied_uri.clear();
        s.bucket = u8::MAX;
    }

    fn update_beam(&mut self, api: &EngineApi, b: &mut BeamFx, dt: f32, eye: Vec3) {
        // Strike timing: on for `life`, off for `restrike` (randomized when
        // the flag is set), repeating until disabled.
        if b.enabled && b.life > 0.0 {
            if b.on {
                b.strike_left -= dt;
                if b.strike_left <= 0.0 {
                    b.on = false;
                    let wait = if b.random {
                        b.restrike * xorshift01(&mut b.rng)
                    } else {
                        b.restrike
                    };
                    b.off_left = wait.max(0.05);
                }
            } else {
                b.off_left -= dt;
                if b.off_left <= 0.0 {
                    start_strike(b);
                }
            }
        }
        let start = self.resolve(api, &b.start, b.origin);
        let mut end = self.resolve(api, &b.end, b.origin);
        if b.on {
            if let Some(hulls) = &self.hulls {
                if b.radius > 0. {
                    let radius = b.radius;
                    end = *b.contact.get_or_insert_with(|| {
                        wall_contact(hulls, start, radius, &mut b.rng).unwrap_or(start)
                    });
                } else if b.laser {
                    end = clip_laser(hulls, start, end);
                }
            }
        }
        if let Some((pos, until)) = b.server_end {
            if self.time <= until {
                end = pos;
            }
        }
        let visible = b.on && start.distance_squared(end) > 1e-6;
        if let Some(spot) = &mut b.spot {
            spot.visible = visible;
            if visible && spot.origin != end {
                spot.move_to(api, end);
            }
            self.update_sprite(api, spot, dt, eye);
        }
        if !visible {
            if b.applied {
                let world = &api.client_world;
                world.remove(b.entity, <Mesh3D as Component>::index());
                world.remove(b.entity, <DrawMaterial as Component>::index());
                b.applied = false;
            }
            return;
        }
        let shape = RibbonShape {
            half_width: b.half_width,
            noise: b.noise,
            noise_off: (self.time * 6. + b.noise_phase) % NOISE_DIVISIONS as f32,
            // Wrapped into 0..1: the texture repeats every unit, so folding
            // the scroll keeps the float exact over long sessions.
            scroll_uv: (self.time * b.scroll * BEAM_SCROLL_SCALE) % 1.0,
            tex_width: b.tex_width,
            segments: b.segments,
        };
        let Some(bounds) = rebuild_ribbon(&mut self.scratch, &self.lut, start, end, eye, &shape)
        else {
            return;
        };
        let rebuild = b.material.is_none();
        let material = *b.material.get_or_insert_with(|| {
            let uri = texture_uri(&b.texture, b.frame);
            let key = BeamMatKey {
                uri: uri.into(),
                color: color_bits(b.tint),
            };
            *self.beam_materials.entry(key.clone()).or_insert_with(|| {
                let props = props_json(&[
                    ("_BaseColor", PropValue::Color(color_from_bits(key.color))),
                    ("_BaseMap", PropValue::Texture(&key.uri)),
                ]);
                let handle = MaterialHandle(api.materials.create(
                    "file://shaders/beam.wgsl",
                    "",
                    props.as_bytes(),
                ));
                if handle.0 == 0 {
                    log::warn!("[gold-fx] beam material for '{}' failed", key.uri);
                }
                handle
            })
        });
        if material.0 == 0 || !api.mesh.update_from_mesh(b.mesh, &self.scratch) {
            return;
        }
        let world = &api.client_world;
        world.set(
            b.entity,
            <Mesh3D as Component>::index(),
            Mesh3D::with_handle(b.mesh).set_local_bounds(
                [bounds[0], bounds[1], bounds[2]],
                [bounds[3], bounds[4], bounds[5]],
            ),
        );
        if !b.applied || rebuild {
            world.set(
                b.entity,
                <DrawMaterial as Component>::index(),
                DrawMaterial::with_handle(material),
            );
        }
        b.applied = true;
    }
}

fn clip_laser(hulls: &PlayerHulls, start: Vec3, end: Vec3) -> Vec3 {
    let delta = end - start;
    hulls
        .trace_point(0, start.to_array(), delta.to_array())
        .map_or(end, |hit| start + delta * hit.fraction)
}

fn wall_contact(hulls: &PlayerHulls, start: Vec3, radius: f32, rng: &mut u32) -> Option<Vec3> {
    for _ in 0..16 {
        let z = xorshift01(rng) * 2. - 1.;
        let phi = xorshift01(rng) * std::f32::consts::TAU;
        let r = (1. - z * z).sqrt();
        let delta = Vec3::new(r * phi.cos(), r * phi.sin(), z) * radius;
        if let Some(hit) = hulls.trace_point(0, start.to_array(), delta.to_array()) {
            if hit.fraction > 0.05 {
                return Some(start + delta * hit.fraction);
            }
        }
    }
    None
}

/// Begin a strike: fresh window, new noise shape.
fn start_strike(b: &mut BeamFx) {
    b.on = true;
    b.contact = None;
    b.strike_left = b.life;
    b.noise_phase = xorshift01(&mut b.rng) * NOISE_DIVISIONS as f32;
}

/// Map count of a play-once run in seconds (frame-rate-driven, or a single
/// second when the sprite does not animate).
fn once_duration(framerate: f32, frames: u32) -> f32 {
    if framerate > 0.0 && frames > 1 {
        frames as f32 / framerate
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn studio_model_filter_matches_pipeline_resolver() {
        let kv = |pairs: &[(&str, &str)]| -> EntityKv {
            pairs
                .iter()
                .map(|&(k, v)| (k.to_owned(), v.to_owned()))
                .collect()
        };
        // ride::model_path (the pipeline resolver) accepts models/**.mdl only.
        assert!(model_is_studio(&kv(&[("model", "models/mossfall/mf_stones.mdl")])));
        assert!(!model_is_studio(&kv(&[("model", "sprites/glow01.spr")])));
        assert!(!model_is_studio(&kv(&[("model", "*55")])));
        assert!(!model_is_studio(&kv(&[("model", "mossfall/mf_stones.mdl")])));
        assert!(!model_is_studio(&kv(&[])));
    }

    #[test]
    fn gold_angles_rotation_matches_reference_composition() {
        let kv = |angles: &str| -> EntityKv {
            [("angles".to_owned(), angles.to_owned())].into_iter().collect()
        };
        let with_angle = |angle: f32| -> EntityKv {
            [("angle".to_owned(), angle.to_string())].into_iter().collect()
        };
        // Skinned studio geometry faces +X at identity: GoldSrc yaw 0 → +X.
        let fwd = |angles: &str| gold_angles_rotation(&kv(angles)) * Vec3::X;
        assert!((fwd("0 0 0") - Vec3::X).length() < 1e-4);
        assert!((fwd("0 90 0") - Vec3::Y).length() < 1e-4);
        // Positive pitch tips the forward axis down (−Z) in GoldSrc.
        assert!((fwd("90 0 0") - Vec3::NEG_Z).length() < 1e-4);
        // Yaw + yaw-shorthand `angle` agree.
        assert!(
            (gold_angles_rotation(&kv("0 30 0")) * Vec3::X
                - gold_angles_rotation(&with_angle(30.0)) * Vec3::X)
                .length()
                < 1e-4
        );
    }

    #[test]
    fn sprite_names_normalize_and_reject_traversal() {
        assert_eq!(
            sprite_name("sprites/glow01.spr").as_deref(),
            Some("glow01.spr")
        );
        assert_eq!(
            sprite_name("sprites\\fire\\big.spr").as_deref(),
            Some("fire/big.spr")
        );
        assert_eq!(sprite_name("glow01.spr").as_deref(), Some("glow01.spr"));
        assert_eq!(sprite_name("./sprites/x.spr").as_deref(), Some("x.spr"));
        assert_eq!(sprite_name(""), None);
        assert_eq!(sprite_name("sprites/"), None);
        assert_eq!(sprite_name("../sprites/x.spr"), None);
        assert_eq!(sprite_name("/abs/x.spr"), None);
        assert_eq!(sprite_name("sprites/a/../b.spr"), None);
        assert_eq!(sprite_name("http://x/y.spr"), None);
    }

    #[test]
    fn texture_uris_round_trip() {
        assert_eq!(texture_uri("glow01.spr", 0), "goldfx://spr/glow01.spr#f0");
        assert_eq!(
            texture_uri("fire/big.spr", 3),
            "goldfx://spr/fire/big.spr#f3"
        );
        assert_eq!(sprite_name_of(&texture_uri("glow01.spr", 2)), "glow01.spr");
        assert_eq!(sprite_name_of("goldfx://spr/x.spr"), "x.spr");
    }

    #[test]
    fn kv_parsing_defaults_and_color() {
        let mut kv = HashMap::new();
        kv.insert("renderamt".to_owned(), "63".to_owned());
        kv.insert("rendercolor".to_owned(), "255 128 0".to_owned());
        kv.insert("origin".to_owned(), "1.5 -2 3".to_owned());
        assert_eq!(kv_f32(&kv, "renderamt", 255.0), 63.0);
        assert_eq!(kv_f32(&kv, "scale", 1.0), 1.0);
        let color = kv_color(&kv, "rendercolor").unwrap();
        assert!((color[0] - 1.0).abs() < 1e-6);
        assert!((color[1] - 0.226).abs() < 0.01);
        assert_eq!(kv_color(&kv, "missing"), None);
        assert_eq!(kv_origin(&kv), Vec3::new(1.5, -2.0, 3.0));
        assert_eq!(kv_origin(&HashMap::new()), Vec3::ZERO);
        assert_eq!(kv_u32(&kv, "spawnflags", 0), 0);
        let mut neg = HashMap::new();
        neg.insert("renderfx".to_owned(), "-4".to_owned());
        assert_eq!(kv_u32(&neg, "renderfx", 0), 0);
    }

    #[test]
    fn alpha_buckets_are_bounded_and_invertible() {
        assert_eq!(alpha_bucket(-1.0), 0);
        assert_eq!(alpha_bucket(2.0), 15);
        assert_eq!(alpha_bucket(1.0), 15);
        for b in 0..16u8 {
            let a = bucket_alpha(b);
            assert_eq!(alpha_bucket(a), b, "bucket {b} not stable");
        }
        assert_eq!(alpha_bucket(0.5), 8);
    }

    #[test]
    fn renderfx_curves_stay_in_alpha_range() {
        for fx in [0u32, 1, 2, 3, 4, 9, 10, 11, 13, 14, 15, 16, 99] {
            let mut t = 0.0;
            for _ in 0..200 {
                let f = renderfx_factor(fx, t);
                assert!((-0.001..=1.001).contains(&f), "fx {fx} t {t} -> {f}");
                t += 0.037;
            }
        }
        // Strobes actually go dark somewhere in their period.
        let mut saw_dark = false;
        let mut t = 0.0;
        while t < 1.5 {
            if renderfx_factor(RFX_FAST_STROBE, t) == 0.0 {
                saw_dark = true;
                break;
            }
            t += 0.01;
        }
        assert!(saw_dark);
    }

    #[test]
    fn props_json_stays_valid_for_edge_floats() {
        let json = props_json(&[
            ("_BaseColor", PropValue::Color([1.0, 0.5, 0.0, f32::NAN])),
            ("_SpriteScreen", PropValue::Float(f32::INFINITY)),
            ("_BaseMap", PropValue::Texture("goldfx://spr/x.spr#f0")),
        ]);
        assert_eq!(
            json,
            r#"[["_BaseColor",[1,0.5,0,0]],["_SpriteScreen",0],["_BaseMap","goldfx://spr/x.spr#f0"]]"#
        );
    }

    #[test]
    fn beam_endpoints_parse_from_target_keys() {
        assert!(matches!(
            named_endpoint("train_a"),
            Some(Endpoint::Named(_))
        ));
        assert_eq!(named_endpoint("  "), None);
    }

    #[test]
    fn noise_lut_is_deterministic_and_bounded() {
        let a = noise_lut();
        let b = noise_lut();
        assert_eq!(a, b);
        assert!(a.iter().all(|v| (-1.0..=1.0).contains(v)));
    }

    #[test]
    fn empty_ribbon_has_fixed_topology() {
        let mesh = empty_ribbon(5);
        assert_eq!(mesh.positions.len(), 10);
        assert_eq!(mesh.indices.len(), (5 - 1) * 6);
        assert_eq!(mesh.vertex_bytes.len(), 10 * 32);
        assert!(mesh.uses_prepacked_vertices());
        assert!(mesh.has_local_bounds());
    }

    #[test]
    fn ribbon_rebuilds_straight_camera_facing_geometry() {
        let lut = [0.0; NOISE_DIVISIONS];
        let mut scratch = empty_ribbon(4);
        let start = Vec3::new(0.0, 0.0, 0.0);
        let end = Vec3::new(200.0, 0.0, 0.0);
        let eye = Vec3::new(100.0, 300.0, 50.0);
        let shape = RibbonShape {
            half_width: 2.0,
            noise: 0.0,
            noise_off: 0.,
            scroll_uv: 0.0,
            tex_width: 64.0,
            segments: 4,
        };
        let bounds = rebuild_ribbon(&mut scratch, &lut, start, end, eye, &shape)
            .expect("non-degenerate beam");
        // 8 vertices, 18 indices, same-size prepacked upload.
        assert_eq!(scratch.positions.len(), 8);
        assert_eq!(scratch.indices.len(), 3 * 6);
        assert_eq!(scratch.vertex_bytes.len(), 8 * 32);
        assert!(scratch.uses_prepacked_vertices());
        // The straight beam spans X 0..200 and extends ±width around it.
        assert!((bounds[0] - 0.0).abs() < 1e-4);
        assert!((bounds[3] - 200.0).abs() < 1e-4);
        assert!(bounds[4] <= 2.0 + 1e-4 && bounds[4] >= -2.0 - 1e-4);
        // Length coordinate rides in normal.x: ends 0 and 1.
        assert!((scratch.normals[0][0]).abs() < 1e-6);
        assert!((scratch.normals[7][0] - 1.0).abs() < 1e-6);
        // Texture tiles along the beam: last segment sits at len/100 = 2.
        let last_v = scratch.uvs[7][1];
        assert!((last_v - 2.0).abs() < 1e-4);
        // Both triangles must wind the same way and tile the whole strip.
        let mut area = Vec3::ZERO;
        for tri in scratch.indices.chunks_exact(3) {
            let p = |k: usize| Vec3::from_array(scratch.positions[tri[k] as usize]);
            area += (p(1) - p(0)).cross(p(2) - p(0)) * 0.5;
        }
        assert!((area.length() - 200. * 4.).abs() < 0.001);
        // Vertex pairs straddle the centerline by the full width.
        let first = Vec3::from_array(scratch.positions[0]);
        let second = Vec3::from_array(scratch.positions[1]);
        assert!((first.distance(second) - 4.0).abs() < 1e-3);
    }

    #[test]
    fn ribbon_noise_displaces_and_reseeds_per_strike() {
        let lut = noise_lut();
        let mut scratch = empty_ribbon(8);
        let start = Vec3::ZERO;
        let end = Vec3::new(0.0, 0.0, 400.0);
        let eye = Vec3::new(50.0, 0.0, 200.0);
        let shape_a = RibbonShape {
            half_width: 1.0,
            noise: 32.0,
            noise_off: 0.,
            scroll_uv: 0.0,
            tex_width: 64.0,
            segments: 8,
        };
        let shape_b = RibbonShape {
            half_width: 1.0,
            noise: 32.0,
            noise_off: 61.,
            scroll_uv: 0.0,
            tex_width: 64.0,
            segments: 8,
        };
        let bounds_a = rebuild_ribbon(&mut scratch, &lut, start, end, eye, &shape_a).unwrap();
        let bounds_b = rebuild_ribbon(&mut scratch, &lut, start, end, eye, &shape_b).unwrap();
        // Bends extend beyond the bare width without detaching the anchors.
        assert_eq!(scratch.positions[0], [0., 1., 0.]);
        assert_eq!(scratch.positions[14], [0., 1., 400.]);
        assert!(bounds_a[1] < -1.0 || bounds_a[4] > 1.0);
        assert_ne!(bounds_a, bounds_b);
    }

    #[test]
    fn wide_bolts_collapse_overlapping_segments() {
        let lut = noise_lut();
        // A wide bolt across a 40-unit span: the density cut
        // must keep consecutive quads a half-width diagonal apart instead of
        // stacking adjacent quads additively.
        let mut scratch = empty_ribbon(NOISE_DIVISIONS);
        let start = Vec3::ZERO;
        let end = Vec3::new(0.0, 0.0, 40.0);
        let eye = Vec3::new(300.0, 0.0, 20.0);
        let shape = RibbonShape {
            half_width: 25.0,
            noise: 50.0,
            noise_off: 0.,
            scroll_uv: 0.0,
            tex_width: 64.0,
            segments: NOISE_DIVISIONS,
        };
        let bounds = rebuild_ribbon(&mut scratch, &lut, start, end, eye, &shape).unwrap();
        // Same-size upload: every allocated row is present, ...
        assert_eq!(scratch.positions.len(), NOISE_DIVISIONS * 2);
        assert_eq!(scratch.indices.len(), (NOISE_DIVISIONS - 1) * 6);
        // Only three rows carry geometry: 40 / (25 × 0.5 × √2) + 1.
        let last = 2 * 2;
        for i in (3 * 2)..(NOISE_DIVISIONS * 2) {
            let edge = last + i % 2;
            assert_eq!(scratch.positions[i], scratch.positions[edge]);
            assert_eq!(scratch.uvs[i], scratch.uvs[edge]);
            assert_eq!(scratch.normals[i], scratch.normals[edge]);
        }
        // Beam length along Z, width across the facing axis (Y here).
        assert!((bounds[5] - 40.0).abs() < 1e-3);
        assert!(bounds[1] < -24.0 && bounds[4] > 24.0);
        assert!(bounds[0] > -1.0 && bounds[3] < 1.0);
        // Anchors: first and last live rows sit on the endpoints (half noise
        // at most), and their length coordinates span 0..1.
        assert!(scratch.positions[0][2].abs() < 1e-4);
        assert!((scratch.positions[last][2] - 40.0).abs() < 1e-4);
        assert!((scratch.normals[last][0] - 1.0).abs() < 1e-6);
        // Narrow bolts keep full density: all 103 reference rows, with only
        // the mesh's 128-row allocation collapsed past the live count.
        let mut narrow_scratch = empty_ribbon(NOISE_DIVISIONS);
        let narrow = RibbonShape {
            half_width: 2.0,
            ..shape
        };
        rebuild_ribbon(&mut narrow_scratch, &lut, start, end * 10., eye, &narrow).unwrap();
        let dense = 103;
        // The last two live rows are distinct; the row past the live count
        // duplicates the final live row.
        assert_ne!(
            narrow_scratch.positions[(dense - 2) * 2],
            narrow_scratch.positions[(dense - 1) * 2]
        );
        assert_eq!(
            narrow_scratch.positions[(dense - 1) * 2],
            narrow_scratch.positions[dense * 2]
        );
    }

    #[test]
    fn degenerate_ribbon_is_rejected() {
        let lut = [0.0; NOISE_DIVISIONS];
        let mut scratch = empty_ribbon(4);
        let shape = RibbonShape {
            half_width: 2.0,
            noise: 0.0,
            noise_off: 0.,
            scroll_uv: 0.0,
            tex_width: 64.0,
            segments: 4,
        };
        assert!(
            rebuild_ribbon(&mut scratch, &lut, Vec3::ONE, Vec3::ONE, Vec3::ZERO, &shape).is_none()
        );
    }

    #[test]
    fn play_once_duration_follows_framerate() {
        assert!((once_duration(10.0, 5) - 0.5).abs() < 1e-6);
        assert!((once_duration(0.0, 5) - 1.0).abs() < 1e-6);
        assert!((once_duration(10.0, 1) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn env_render_cmds_parse_keep_flags() {
        let mut kv = HashMap::new();
        kv.insert("targetname".to_owned(), "shoot_glow".to_owned());
        kv.insert("target".to_owned(), "  glow_a  ".to_owned());
        kv.insert("spawnflags".to_owned(), "9".to_owned()); // 1 | 8
        kv.insert("rendermode".to_owned(), "5".to_owned());
        kv.insert("renderamt".to_owned(), "128".to_owned());
        kv.insert("rendercolor".to_owned(), "255 0 0".to_owned());
        kv.insert("renderfx".to_owned(), "14".to_owned());
        let cmd = parse_render_cmd(&kv).expect("well-formed env_render");
        assert_eq!(cmd.trigger.as_ref(), "shoot_glow");
        assert_eq!(cmd.target.as_ref(), "glow_a");
        // Spawnflag 1 keeps renderfx, 8 keeps rendercolor; 2 and 4 unset.
        assert!(cmd.keep_fx && cmd.keep_color);
        assert!(!cmd.keep_amt && !cmd.keep_mode);
        assert_eq!(cmd.rendermode, 5);
        assert!((cmd.alpha.unwrap() - 128.0 / 255.0).abs() < 1e-6);
        assert!(cmd.color.is_some());
        assert_eq!(cmd.renderfx, Some(14));

        // Missing target or trigger → unusable.
        let mut no_target = kv.clone();
        no_target.remove("target");
        assert!(parse_render_cmd(&no_target).is_none());
        let mut no_trigger = kv.clone();
        no_trigger.remove("targetname");
        assert!(parse_render_cmd(&no_trigger).is_none());
    }

    #[test]
    fn emitters_parse_keys_and_clamp_bounded() {
        let mut blood = HashMap::new();
        blood.insert("origin".to_owned(), "1 2 3".to_owned());
        blood.insert("color".to_owned(), "1".to_owned());
        blood.insert("amount".to_owned(), "250".to_owned());
        let e = parse_emitter(&blood, "env_blood", 7, None);
        let EmitterKind::Blood {
            blood,
            scale,
            count,
        } = e.kind
        else {
            panic!("blood kind");
        };
        // Color 1 selects yellow; amount controls the size of the spray.
        assert_eq!(blood, BloodColor::Yellow);
        assert!((scale - 0.6 * 2.5).abs() < 1e-5);
        assert_eq!(count, 3);
        assert!(!e.enabled, "blood needs a trigger");

        let mut bubbles = HashMap::new();
        bubbles.insert("targetname".to_owned(), "tank_bubbles".to_owned());
        bubbles.insert("density".to_owned(), "999".to_owned());
        bubbles.insert("frequency".to_owned(), "0".to_owned());
        let e = parse_emitter(&bubbles, "env_bubbles", 7, None);
        let EmitterKind::Bubbles { density, period } = e.kind else {
            panic!("bubbles kind");
        };
        assert_eq!(density, BUBBLE_MAX_DENSITY);
        // Zero frequency clamps to the minimum burst rate.
        assert!((period - 1.0 / BUBBLE_MIN_FREQUENCY).abs() < 1e-4);
        // Named bubbles still start on (only spawnflag 1 starts off).
        assert!(e.enabled);
        assert!(e.target.is_some());

        let mut off = HashMap::new();
        off.insert("spawnflags".to_owned(), "1".to_owned());
        let e = parse_emitter(&off, "env_bubbles", 7, None);
        assert!(!e.enabled, "spawnflag 1 starts bubbles off");

        let funnel = parse_emitter(&HashMap::new(), "env_funnel", 7, None);
        assert!(matches!(funnel.kind, EmitterKind::Funnel));
        assert!(
            funnel.enabled && funnel.until > funnel.next,
            "unnamed funnel can emit at startup"
        );
        // Unnamed blood stays dormant (never triggerable in-map).
        let stray = parse_emitter(&HashMap::new(), "env_blood", 7, None);
        assert!(!stray.enabled);
        let EmitterKind::Blood { blood, .. } = stray.kind else {
            panic!("blood kind");
        };
        assert_eq!(blood, BloodColor::Red);
    }

    #[test]
    fn xorshift_seeded_by_entity_stays_positive() {
        let mut seed = 7u32 | 1;
        let first = xorshift01(&mut seed);
        let second = xorshift01(&mut seed);
        assert!((0.0..1.0).contains(&first));
        assert!((0.0..1.0).contains(&second));
        assert!(first != second);
    }
}
