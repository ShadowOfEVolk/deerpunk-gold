//! GoldSrc room acoustics for the ride client: `env_sound` radius entities
//! select a DSP preset, `worldspawn`'s `roomtype` is the fallback, and a Kira
//! effect chain installed on the main audio track renders the selected
//! preset. Purely data-driven from the map's own keyvalues; nothing here
//! assumes a particular map or asset.
//!
//! # Selection (`Rooms`)
//!
//! Mirrors GoldSrc `env_sound` semantics (HLSDK `CEnvSound`):
//!
//! - `radius` — activation radius in world units (FGD default 128). The
//!   comparison uses squared distance, so a zero radius only matches a
//!   listener standing exactly on the entity, as in the engine.
//! - `roomtype` — the DSP preset to apply while the listener is inside the
//!   radius **with line of sight**. The documented presets run 0..=28
//!   (0 = off/dry, 1 = generic, 2–4 metal, 5–7 tunnel, 8–10 chamber,
//!   11–13 bright, 14–16 water, 17–19 concrete, 20–22 big, 23–25 cavern,
//!   26–28 weirdo); values outside are clamped into that range. The alternate
//!   spelling `room_type` is accepted too.
//! - Once applied the style persists until another selection changes it
//!   (leaving the radius reverts to the worldspawn fallback), so `update`
//!   re-evaluates at the engine's 10 Hz `env_sound` cadence instead of every
//!   frame. Work per recheck is bounded: squared-distance tests first, and a
//!   BSP point trace only for candidates closer than the current best; the
//!   nearest visible sound wins.
//! - Line of sight is a hull-0 point trace from the listener's eye to the
//!   sound origin through [`PlayerHulls`] (built from the map's clipnodes).
//!   If the BSP cannot be read or parsed, tracing is skipped and visibility
//!   is assumed — the map still plays, just less precisely.
//! - `worldspawn`'s `roomtype` (first worldspawn block) is the map-wide
//!   default applied when no `env_sound` matches — the dry 0 unless the map
//!   says otherwise.
//!
//! # Rendering (`Dsp`)
//!
//! `Dsp::install` adds three effects to the main [`TrackBuilder`]: a
//! low-pass filter, a delay line (echo) and a reverb, processed in that
//! order so muffling also shades the echo and reverb tails (underwater stays
//! underwater). `set` tweens the preset's parameters over a short fade, so
//! room changes are audible and predictable rather than instantaneous
//! switches. Preset 0 leaves every effect at zero mix = fully dry.
//!
//! The preset table is our own acoustic mapping of the documented room-type
//! characters (sizes, echoes, muffling) onto Kira's parameters — no engine
//! DSP code is reproduced.
//!
//! Both structs are plain data kept next to the client tick thread; `Dsp`
//! holds Kira effect handles only.

use std::path::Path;
use std::time::Duration;

use glam::Vec3;
use gold_bsp_common::{parse_vec3_str, EntityKv, PlayerHulls};
use kira::effect::delay::{DelayBuilder, DelayHandle};
use kira::effect::filter::{FilterBuilder, FilterHandle, FilterMode};
use kira::effect::reverb::{ReverbBuilder, ReverbHandle};
use kira::track::TrackBuilder;
use kira::tween::{Easing, Tween};
use kira::StartTime;

/// Highest documented `roomtype` (Weirdo 3); anything above clamps here.
const MAX_ROOM: u8 = 28;

/// Lowest documented `roomtype` (off/dry); anything below clamps here.
const MIN_ROOM: u8 = 0;

/// `env_sound` activation radius when the entity omits one (FGD default).
const DEFAULT_RADIUS: f32 = 128.0;

/// Re-evaluation cadence: GoldSrc `env_sound`s think at 10 Hz.
const RECHECK_PERIOD: f32 = 0.1;

/// Room-change crossfade; short enough to stay responsive, long enough to
/// hear as a glide rather than a click.
const SETTLE: Duration = Duration::from_millis(250);

// ── Keyvalue parsing ───────────────────────────────────────────

/// `f32` keyvalue with a fallback default (trims surrounding whitespace).
fn kv_f32(kv: &EntityKv, key: &str, default: f32) -> f32 {
    kv.get(key)
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// A room preset number from `roomtype` (or the alternate `room_type`
/// spelling), clamped to the documented 0..=28. `None` when absent or
/// unparseable.
fn kv_room(kv: &EntityKv) -> Option<u8> {
    let raw = kv.get("roomtype").or_else(|| kv.get("room_type"))?;
    let value: i32 = raw.trim().parse().ok()?;
    Some(value.clamp(i32::from(MIN_ROOM), i32::from(MAX_ROOM)) as u8)
}

// ── Rooms ──────────────────────────────────────────────────────

/// One playable `env_sound`.
struct EnvSound {
    origin: Vec3,
    /// Squared `radius`; the activation test is `dist² ≤ radius²`.
    radius_sq: f32,
    room: u8,
}

/// `env_sound` selection state: nearest visible sound inside its radius wins,
/// otherwise the worldspawn `roomtype` fallback applies.
pub(crate) struct Rooms {
    /// Hull-0 clipnode tree for sight lines; `None` without a readable BSP.
    hulls: Option<PlayerHulls>,
    sounds: Vec<EnvSound>,
    /// First worldspawn's `roomtype` (the map-wide default).
    fallback: u8,
    /// Last selected room, returned unchanged between rechecks.
    active: u8,
    /// Countdown to the next recheck, in seconds.
    timer: f32,
}

impl Rooms {
    /// Collects the map's `env_sound`s and worldspawn default from parsed
    /// entity blocks, and loads the hull-0 clipnode tree from `bsp` for
    /// sight-line traces. A missing or corrupt BSP is not fatal: visibility
    /// then always passes.
    pub(crate) fn new(entities: &[EntityKv], bsp: &Path) -> Self {
        let mut fallback = MIN_ROOM;
        let mut fallback_locked = false;
        let mut sounds = Vec::new();
        for kv in entities {
            match kv.get("classname").map(String::as_str) {
                Some("env_sound") => {
                    let Some(origin) = kv.get("origin").and_then(|o| parse_vec3_str(o)) else {
                        continue;
                    };
                    let radius = kv_f32(kv, "radius", DEFAULT_RADIUS).max(0.0);
                    sounds.push(EnvSound {
                        origin: Vec3::from(origin),
                        radius_sq: radius * radius,
                        room: kv_room(kv).unwrap_or(MIN_ROOM),
                    });
                }
                Some("worldspawn") if !fallback_locked => {
                    fallback = kv_room(kv).unwrap_or(MIN_ROOM);
                    fallback_locked = true;
                }
                _ => {}
            }
        }
        let hulls = if sounds.is_empty() {
            None
        } else {
            std::fs::read(bsp)
                .ok()
                .and_then(|bytes| PlayerHulls::from_bytes(&bytes).ok())
        };
        Self {
            hulls,
            sounds,
            fallback,
            active: fallback,
            timer: 0.0,
        }
    }

    /// Advances the recheck clock and returns the room preset for the
    /// listener's eye. Between rechecks the last selection is returned
    /// unchanged, so callers may feed the result straight into
    /// [`Dsp::set`](crate::rooms::Dsp::set) every tick.
    pub(crate) fn update(&mut self, eye: Vec3, dt: f32) -> u8 {
        self.timer -= dt;
        if self.timer > 0.0 {
            return self.active;
        }
        self.timer = RECHECK_PERIOD;
        let mut best_dist_sq = f32::INFINITY;
        let mut room = self.fallback;
        for sound in &self.sounds {
            let dist_sq = sound.origin.distance_squared(eye);
            if dist_sq > sound.radius_sq || dist_sq >= best_dist_sq {
                continue;
            }
            if !self.line_of_sight(eye, sound.origin) {
                continue;
            }
            best_dist_sq = dist_sq;
            room = sound.room;
        }
        self.active = room;
        room
    }

    /// Hull-0 point trace from `eye` to `target` through the world; a solid
    /// along the segment blocks the sight line. Without clipnodes every line
    /// is clear.
    fn line_of_sight(&self, eye: Vec3, target: Vec3) -> bool {
        match &self.hulls {
            None => true,
            Some(hulls) => {
                let delta = target - eye;
                hulls
                    .trace_point(0, eye.to_array(), delta.to_array())
                    .is_none()
            }
        }
    }
}

// ── Dsp ────────────────────────────────────────────────────────

/// One room preset rendered onto the effect chain. Field order groups the
/// three effects: low-pass filter (cutoff Hz, resonance), echo (seconds,
/// feedback, mix) and reverb (decay feedback, damping, mix). All gains are
/// 0..1; a mix of 0 bypasses that effect (dry).
#[derive(Clone, Copy)]
struct RoomPreset {
    cutoff: f64,
    resonance: f64,
    echo_time: f64,
    echo_feedback: f64,
    echo_mix: f64,
    reverb_feedback: f64,
    reverb_damping: f64,
    reverb_mix: f64,
}

/// Filter cutoff for the dry starting state. Bypass entirely in room zero.
const FILTER_PASSBAND_HZ: f64 = 20_000.0;

/// The documented `roomtype` table (0..=28): dry, then small→large within
/// each family, sized by ear against the preset descriptions.
#[rustfmt::skip]
const PRESETS: [RoomPreset; 29] = [
    //                         cutoff       reso        echo time  echo fb    echo mix   rev fb     rev damp   rev mix
    /*  0 Normal (off)     */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.0,  echo_feedback: 0.0,  echo_mix: 0.0,  reverb_feedback: 0.0,  reverb_damping: 0.0,  reverb_mix: 0.0 },
    /*  1 Generic          */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.09, echo_feedback: 0.20, echo_mix: 0.10, reverb_feedback: 0.55, reverb_damping: 0.30, reverb_mix: 0.25 },
    /*  2 Metal small      */ RoomPreset { cutoff: 4_500.0, resonance: 0.55, echo_time: 0.11, echo_feedback: 0.30, echo_mix: 0.15, reverb_feedback: 0.60, reverb_damping: 0.15, reverb_mix: 0.28 },
    /*  3 Metal medium     */ RoomPreset { cutoff: 4_200.0, resonance: 0.60, echo_time: 0.16, echo_feedback: 0.40, echo_mix: 0.18, reverb_feedback: 0.66, reverb_damping: 0.12, reverb_mix: 0.30 },
    /*  4 Metal large      */ RoomPreset { cutoff: 4_000.0, resonance: 0.60, echo_time: 0.24, echo_feedback: 0.50, echo_mix: 0.22, reverb_feedback: 0.72, reverb_damping: 0.10, reverb_mix: 0.32 },
    /*  5 Tunnel small     */ RoomPreset { cutoff: 5_000.0, resonance: 0.30, echo_time: 0.28, echo_feedback: 0.50, echo_mix: 0.26, reverb_feedback: 0.74, reverb_damping: 0.08, reverb_mix: 0.30 },
    /*  6 Tunnel medium    */ RoomPreset { cutoff: 4_800.0, resonance: 0.30, echo_time: 0.40, echo_feedback: 0.60, echo_mix: 0.30, reverb_feedback: 0.80, reverb_damping: 0.06, reverb_mix: 0.32 },
    /*  7 Tunnel large     */ RoomPreset { cutoff: 4_600.0, resonance: 0.30, echo_time: 0.55, echo_feedback: 0.68, echo_mix: 0.33, reverb_feedback: 0.84, reverb_damping: 0.05, reverb_mix: 0.34 },
    /*  8 Chamber small    */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.10, echo_feedback: 0.25, echo_mix: 0.10, reverb_feedback: 0.72, reverb_damping: 0.20, reverb_mix: 0.36 },
    /*  9 Chamber medium   */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.14, echo_feedback: 0.30, echo_mix: 0.12, reverb_feedback: 0.80, reverb_damping: 0.20, reverb_mix: 0.38 },
    /* 10 Chamber large    */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.20, echo_feedback: 0.35, echo_mix: 0.14, reverb_feedback: 0.86, reverb_damping: 0.20, reverb_mix: 0.40 },
    /* 11 Bright small     */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.08, echo_feedback: 0.20, echo_mix: 0.08, reverb_feedback: 0.58, reverb_damping: 0.10, reverb_mix: 0.24 },
    /* 12 Bright medium    */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.12, echo_feedback: 0.25, echo_mix: 0.10, reverb_feedback: 0.68, reverb_damping: 0.08, reverb_mix: 0.28 },
    /* 13 Bright large     */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.16, echo_feedback: 0.30, echo_mix: 0.12, reverb_feedback: 0.76, reverb_damping: 0.06, reverb_mix: 0.30 },
    /* 14 Water 1          */ RoomPreset { cutoff: 700.0,   resonance: 0.0, echo_time: 0.0,  echo_feedback: 0.0,  echo_mix: 0.0,  reverb_feedback: 0.50, reverb_damping: 0.60, reverb_mix: 0.30 },
    /* 15 Water 2          */ RoomPreset { cutoff: 600.0,   resonance: 0.0, echo_time: 0.20, echo_feedback: 0.35, echo_mix: 0.16, reverb_feedback: 0.62, reverb_damping: 0.70, reverb_mix: 0.32 },
    /* 16 Water 3          */ RoomPreset { cutoff: 500.0,   resonance: 0.0, echo_time: 0.30, echo_feedback: 0.50, echo_mix: 0.20, reverb_feedback: 0.70, reverb_damping: 0.80, reverb_mix: 0.34 },
    /* 17 Concrete small   */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.08, echo_feedback: 0.25, echo_mix: 0.10, reverb_feedback: 0.62, reverb_damping: 0.25, reverb_mix: 0.30 },
    /* 18 Concrete medium  */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.15, echo_feedback: 0.32, echo_mix: 0.13, reverb_feedback: 0.72, reverb_damping: 0.25, reverb_mix: 0.32 },
    /* 19 Concrete large   */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.25, echo_feedback: 0.42, echo_mix: 0.16, reverb_feedback: 0.80, reverb_damping: 0.25, reverb_mix: 0.34 },
    /* 20 Big 1            */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.40, echo_feedback: 0.40, echo_mix: 0.18, reverb_feedback: 0.80, reverb_damping: 0.15, reverb_mix: 0.36 },
    /* 21 Big 2            */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.55, echo_feedback: 0.50, echo_mix: 0.22, reverb_feedback: 0.86, reverb_damping: 0.15, reverb_mix: 0.38 },
    /* 22 Big 3            */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.70, echo_feedback: 0.58, echo_mix: 0.26, reverb_feedback: 0.90, reverb_damping: 0.15, reverb_mix: 0.40 },
    /* 23 Cavern small     */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.12, echo_feedback: 0.55, echo_mix: 0.16, reverb_feedback: 0.78, reverb_damping: 0.30, reverb_mix: 0.38 },
    /* 24 Cavern medium    */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.20, echo_feedback: 0.62, echo_mix: 0.20, reverb_feedback: 0.84, reverb_damping: 0.32, reverb_mix: 0.40 },
    /* 25 Cavern large     */ RoomPreset { cutoff: FILTER_PASSBAND_HZ, resonance: 0.0, echo_time: 0.30, echo_feedback: 0.68, echo_mix: 0.24, reverb_feedback: 0.90, reverb_damping: 0.35, reverb_mix: 0.42 },
    /* 26 Weirdo 1         */ RoomPreset { cutoff: 3_500.0, resonance: 0.80, echo_time: 0.07, echo_feedback: 0.60, echo_mix: 0.16, reverb_feedback: 0.70, reverb_damping: 0.05, reverb_mix: 0.30 },
    /* 27 Weirdo 2         */ RoomPreset { cutoff: 3_000.0, resonance: 0.80, echo_time: 0.33, echo_feedback: 0.72, echo_mix: 0.24, reverb_feedback: 0.80, reverb_damping: 0.03, reverb_mix: 0.32 },
    /* 28 Weirdo 3         */ RoomPreset { cutoff: 2_600.0, resonance: 0.90, echo_time: 0.50, echo_feedback: 0.85, echo_mix: 0.28, reverb_feedback: 0.85, reverb_damping: 0.03, reverb_mix: 0.34 },
];

/// Room-preset renderer: three Kira effects installed on the main track, with
/// handles kept for preset switches. Preset 0 is fully dry.
pub(crate) struct Dsp {
    filter: FilterHandle,
    echo: DelayHandle,
    reverb: ReverbHandle,
    room: u8,
}

impl Dsp {
    /// Installs the low-pass filter → echo → reverb chain on `track` and
    /// leaves it fully dry (preset 0). The order muffles the echo and reverb
    /// tails along with the direct sound, which keeps underwater rooms
    /// underwater.
    pub(crate) fn install(track: &mut TrackBuilder) -> Self {
        let filter = track.add_effect(
            FilterBuilder::new()
                .mode(FilterMode::LowPass)
                .cutoff(FILTER_PASSBAND_HZ)
                .resonance(0.0)
                .mix(0.0),
        );
        let echo = track.add_effect(
            DelayBuilder::new()
                .delay_time(PRESETS[0].echo_time)
                .feedback(PRESETS[0].echo_feedback)
                .mix(0.0),
        );
        let reverb = track.add_effect(
            ReverbBuilder::new()
                .feedback(PRESETS[0].reverb_feedback)
                .damping(PRESETS[0].reverb_damping)
                .stereo_width(1.0)
                .mix(0.0),
        );
        Self {
            filter,
            echo,
            reverb,
            room: 0,
        }
    }

    /// Crossfades the effect chain to `room`'s preset. Values outside the
    /// documented 0..=28 clamp at the ends; switching to the current room is
    /// a no-op, so per-tick calls cost nothing.
    pub(crate) fn set(&mut self, room: u8) {
        let room = room.clamp(MIN_ROOM, MAX_ROOM);
        if room == self.room {
            return;
        }
        self.room = room;
        let preset = &PRESETS[room as usize];
        let tween = Tween {
            start_time: StartTime::Immediate,
            duration: SETTLE,
            easing: Easing::OutPowi(2),
        };
        self.filter
            .set_mix(if room == 0 { 0.0 } else { 1.0 }, tween);
        self.filter.set_cutoff(preset.cutoff, tween);
        self.filter.set_resonance(preset.resonance, tween);
        self.echo.set_delay_time(preset.echo_time, tween);
        self.echo.set_feedback(preset.echo_feedback, tween);
        self.echo.set_mix(preset.echo_mix, tween);
        self.reverb.set_feedback(preset.reverb_feedback, tween);
        self.reverb.set_damping(preset.reverb_damping, tween);
        self.reverb.set_mix(preset.reverb_mix, tween);
    }
}

// ── Tests ──────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use gold_bsp_common::parse_entity_blocks;

    /// Rooms without a readable BSP: visibility always passes, so selection
    /// is pure distance logic.
    fn rooms(entities: &str) -> Rooms {
        Rooms::new(
            &parse_entity_blocks(entities),
            Path::new("no-such-file-for-rooms-tests.bsp"),
        )
    }

    #[test]
    fn worldspawn_fallback_without_env_sounds() {
        let mut rooms = rooms(r#"{"classname" "worldspawn" "roomtype" "25"}"#);
        assert_eq!(rooms.update(Vec3::ZERO, 0.0), 25);
        // The fallback persists across rechecks wherever the listener goes.
        assert_eq!(rooms.update(Vec3::new(5000.0, 0.0, 0.0), 0.1), 25);
    }

    #[test]
    fn missing_worldspawn_roomtype_defaults_dry() {
        let mut rooms =
            rooms(r#"{"classname" "worldspawn"}{"classname" "env_sound" "origin" "100 0 0"}"#);
        assert_eq!(rooms.update(Vec3::ZERO, 0.0), 0);
    }

    #[test]
    fn nearest_sound_inside_radius_wins() {
        let mut rooms = rooms(
            r#"
            {"classname" "env_sound" "origin" "900 0 0" "radius" "200" "roomtype" "20"}
            {"classname" "env_sound" "origin" "300 0 0" "radius" "400" "roomtype" "8"}
            "#,
        );
        // Standing exactly on the first radius (boundary counts as inside):
        // both sounds apply and the nearer one wins.
        assert_eq!(rooms.update(Vec3::new(700.0, 0.0, 0.0), 0.0), 20);
        // Back at the origin only the second radius applies.
        assert_eq!(rooms.update(Vec3::ZERO, 0.1), 8);
    }

    #[test]
    fn roomtype_values_clamp_into_the_documented_range() {
        let room_of = |key: &str, value: &str| -> Option<u8> {
            let kv: EntityKv = [(key.to_string(), value.to_string())].into_iter().collect();
            kv_room(&kv)
        };
        assert_eq!(room_of("roomtype", "99"), Some(MAX_ROOM));
        assert_eq!(room_of("roomtype", "-4"), Some(MIN_ROOM));
        assert_eq!(room_of("roomtype", " 14 "), Some(14));
        assert_eq!(room_of("room_type", "13"), Some(13));
        assert_eq!(room_of("roomtype", "garbage"), None);
        assert_eq!(room_of("radius", "5"), None);
    }

    #[test]
    fn outside_radius_is_ignored() {
        let mut rooms =
            rooms(r#"{"classname" "env_sound" "origin" "1000 0 0" "radius" "100" "roomtype" "5"}"#);
        assert_eq!(rooms.update(Vec3::ZERO, 0.0), 0);
        assert_eq!(rooms.update(Vec3::new(920.0, 0.0, 0.0), 0.1), 5);
    }

    #[test]
    fn leaving_radius_reverts_to_fallback() {
        let mut rooms =
            rooms(r#"{"classname" "env_sound" "origin" "0 0 0" "radius" "300" "roomtype" "7"}"#);
        assert_eq!(rooms.update(Vec3::new(100.0, 0.0, 0.0), 0.0), 7);
        // Walk out; the next recheck after enough accumulated dt reverts.
        assert_eq!(rooms.update(Vec3::new(2000.0, 0.0, 0.0), 0.05), 7);
        assert_eq!(rooms.update(Vec3::new(2000.0, 0.0, 0.0), 0.05), 0);
    }

    #[test]
    fn zero_roomtype_sound_creates_dry_zone() {
        let mut rooms = rooms(
            r#"
            {"classname" "worldspawn" "roomtype" "21"}
            {"classname" "env_sound" "origin" "0 0 0" "radius" "256" "roomtype" "0"}
            "#,
        );
        assert_eq!(rooms.update(Vec3::new(10.0, 0.0, 0.0), 0.0), 0);
        assert_eq!(rooms.update(Vec3::new(4000.0, 0.0, 0.0), 0.1), 21);
    }

    #[test]
    fn zero_radius_matches_only_exact_origin() {
        let mut rooms =
            rooms(r#"{"classname" "env_sound" "origin" "0 0 0" "radius" "0" "roomtype" "12"}"#);
        assert_eq!(rooms.update(Vec3::new(0.5, 0.0, 0.0), 0.0), 0);
        assert_eq!(rooms.update(Vec3::ZERO, 0.1), 12);
    }

    #[test]
    fn worldspawn_accepts_room_type_alternate_spelling() {
        let mut rooms = rooms(
            r#"{"classname" "worldspawn" "room_type" "13"}
            {"classname" "env_sound" "origin" "2000 0 0" "radius" "100" "roomtype" "5"}"#,
        );
        assert_eq!(rooms.update(Vec3::ZERO, 0.0), 13);
        assert_eq!(rooms.update(Vec3::new(2000.0, 0.0, 0.0), 0.1), 5);
    }

    #[test]
    fn recheck_throttle_holds_selection_between_refreshes() {
        let mut rooms = rooms(
            r#"
            {"classname" "env_sound" "origin" "0 0 0" "radius" "300" "roomtype" "7"}
            {"classname" "env_sound" "origin" "2000 0 0" "radius" "300" "roomtype" "22"}
            "#,
        );
        assert_eq!(rooms.update(Vec3::ZERO, 0.0), 7);
        // Teleport well inside the second radius: until 0.1 s of dt accrues
        // the stale selection is returned untouched.
        assert_eq!(rooms.update(Vec3::new(2000.0, 0.0, 0.0), 0.05), 7);
        assert_eq!(rooms.update(Vec3::new(2000.0, 0.0, 0.0), 0.05), 22);
        // Steady state: the same room repeats without recomputing.
        assert_eq!(rooms.update(Vec3::new(2000.0, 0.0, 0.0), 0.09), 22);
    }

    #[test]
    fn preset_table_stays_within_effect_ranges() {
        for (room, preset) in PRESETS.iter().enumerate() {
            let RoomPreset {
                cutoff,
                resonance,
                echo_time,
                echo_feedback,
                echo_mix,
                reverb_feedback,
                reverb_damping,
                reverb_mix,
            } = *preset;
            assert!((0.0..=1.0).contains(&resonance), "room {room}");
            assert!((0.0..=1.0).contains(&echo_feedback), "room {room}");
            assert!((0.0..=1.0).contains(&echo_mix), "room {room}");
            assert!((0.0..=1.0).contains(&reverb_feedback), "room {room}");
            assert!((0.0..=1.0).contains(&reverb_damping), "room {room}");
            assert!((0.0..=1.0).contains(&reverb_mix), "room {room}");
            assert!(cutoff > 0.0 && echo_time >= 0.0, "room {room}");
            // The delay line's default buffer (10 s) bounds every echo.
            assert!(echo_time < 10.0, "room {room}");
        }
        assert_eq!(
            PRESETS[0].echo_mix + PRESETS[0].reverb_mix,
            0.0,
            "room 0 is dry"
        );
    }
}
