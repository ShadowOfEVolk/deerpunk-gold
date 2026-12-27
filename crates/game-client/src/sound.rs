//! GoldSrc ambient audio for the ride client: `ambient_generic` WAV sound
//! effects, `ambient_generic` `!sentence` and `speaker` voice announcements,
//! plus direct sentences.txt voice lines for server announcements — all read
//! at runtime from a user-supplied GoldSrc gamedir (`{root}/sound`).
//!
//! Why the SDK audio API is not used: `v1:audio:play_2d/play_3d` resolve event
//! names against datapack `sound_events`/`sound_banks` that are registered
//! when the engine's audio backend starts, and the gamelib has no methoddb
//! method to register sound events at runtime; `v1:audio:set_provider` would
//! replace the engine's whole backend, routing every other engine sound
//! through this module. Arbitrary gamedir WAVs therefore cannot be played via
//! the SDK, so this module owns a map-local Kira scene for loose WAVs.
//!
//! Local WAV effects and voices live under `sound/`; numeric track commands
//! select loose WAV or MP3 files under `media/`. No network or embedded media.
//!
//! Entity semantics mirror HLSDK `CAmbientGeneric`/`CSpeaker`
//! (`dlls/sound.cpp`):
//!
//! - `message` — WAV name under `sound/` (extension optional, `*` streaming
//!   hint accepted) or `!NAME` to announce a sentences.txt voice group.
//! - `health` — volume 0..10 (10 = full; HLSDK scales by 0.1). Missing →
//!   silent for `ambient_generic`, full for `speaker` (their FGD defaults).
//! - `spawnflags` — 1 everywhere (unattenuated), 2/4/8 radius (~800/1280/2000
//!   units: the engine fades to silence at `1600/attenuation` units), 16
//!   start silent, 32 not looped. Without flag 32 looping WAV ambients toggle
//!   on/off when triggered, one-shots restart.
//! - `pitchstart`/`pitch`/`spinup` — static playback pitch (100 = normal);
//!   ramp/LFO "dynamic presets" are not emulated.
//!
//! Not `Send`/`Sync` (it owns the playback device): keep the instance on the
//! client tick thread, one instance per map. Dropping it stops all sound.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

mod mixer;
mod output;
mod tracks;

use crate::rooms::Rooms;
use deerpunk_engine_sdk::{
    engine::{components::NetworkEntity, TransformComponent},
    Component, EngineApi, EntityId,
};
use glam::{Quat, Vec3};
use gold_bsp_common::{components::BspModel, parse_vec3_str, EntityKv};
use gold_mdl_client::AnimState;
use kira::sound::static_sound::StaticSoundData;
use mixer::{Mixer, Playing};

/// `ambient_generic` spawnflags (HLSDK `dlls/sound.cpp`).
const EVERYWHERE: u32 = 1;
const SMALL_RADIUS: u32 = 2;
const LARGE_RADIUS: u32 = 8;
const START_SILENT: u32 = 16;
const NOT_LOOPING: u32 = 32;

/// `speaker` spawnflag (HLSDK `CSpeaker`).
const SPEAKER_START_SILENT: u32 = 1;

/// Engine attenuation constants (HLSDK `common/const.h`).
const ATTN_IDLE: f32 = 2.0; // "Small Radius"
const ATTN_STATIC: f32 = 1.25; // "Medium Radius", and the default
const ATTN_NORM: f32 = 0.8; // "Large Radius"
const SPEAKER_ATTENUATION: f32 = 0.3; // `CSpeaker::SpeakerThink`

/// GoldSrc clip distance: a sound fades to silence at `1600 / attn` units —
/// Small ≈ 800, Medium ≈ 1280, Large ≈ 2000 (the spawnflag docs' radii).
const CLIP_DISTANCE: f32 = 1600.0;

/// `PITCH_NORM` — pitch bytes are 0..255 with 100 = normal speed.
const PITCH_NORM: u32 = 100;

/// First `speaker` announcement, seconds after spawn (`CSpeaker::Precache`).
const ANNOUNCE_FIRST_RANGE: (f32, f32) = (5.0, 15.0);
/// Repeat delay of group announcements (`ANNOUNCE_MINUTES_*` × 60).
const ANNOUNCE_REPEAT_RANGE: (f32, f32) = (15.0, 135.0);

/// Campaign sentence groups addressed by `speaker` `preset` 1..12.
const SPEAKER_PRESETS: [&str; 12] = [
    "C1A0_", "C1A1_", "C1A2_", "C1A3_", "C1A4_", "C2A1_", "C2A2_", "C2A3_", "C2A4_", "C2A5_",
    "C3A1_", "C3A2_",
];

/// Kira shares the decoded frames across playbacks.
#[derive(Clone)]
struct Clip {
    data: StaticSoundData,
    looped: bool,
}

// Loop eligibility comes from the WAV cue chunk. A looping entity alone
// must not make a button click or a door stop repeat for the entire map.
fn has_loop(reader: &mut BufReader<File>) -> std::io::Result<bool> {
    reader.seek(SeekFrom::Start(12))?;
    let mut chunk = [0; 8];
    while reader.read_exact(&mut chunk).is_ok() {
        let size = u32::from_le_bytes(chunk[4..].try_into().unwrap());
        if &chunk[..4] == b"cue " && size >= 28 {
            return Ok(true);
        }
        reader.seek(SeekFrom::Current(i64::from(size) + i64::from(size & 1)))?;
    }
    Ok(false)
}

/// What an entity plays: a WAV under `sound/` or a sentences.txt voice group.
#[derive(Clone)]
enum SoundRef {
    Wav(String),
    Sentence(String),
}

/// What a live playback belongs to (for trigger on/off bookkeeping).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Owner {
    Ambient(usize),
    Speaker(usize),
    Motor,
    MotorEvent,
    LocalLoop,
    Voice(EntityId),
    Effect,
    Track,
}

/// Parsed `ambient_generic` entity.
#[derive(Clone)]
struct Ambient {
    name: Option<Box<str>>,
    sound: SoundRef,
    /// `health`/10, clamped 0..1.
    volume: f32,
    /// Silence distance in HL units; `None` plays everywhere unattenuated.
    radius: Option<f32>,
    looping: bool,
    /// Speed ratio (`pitch` byte/100).
    pitch: f32,
    origin: Vec3,
    auto_start: bool,
}

/// Announcement kind of a `speaker` entity (`CSpeaker::SpeakerThink`).
#[derive(Clone)]
enum Announcement {
    /// `!NAME` — one specific sentence, played once per arming.
    Single(String),
    /// Sentence group: a random member whose name starts with the prefix.
    Group(String),
}

/// Parsed `speaker` entity — scheduled voice announcements.
struct Speaker {
    target: Option<Box<str>>,
    group: Announcement,
    volume: f32,
    origin: Vec3,
    /// Schedule armed: an announcement is (or will be) pending.
    active: bool,
    next_in: f32,
}

/// Map-owned output: flushing the scene also drops the mixer and its DSP tail.
pub struct Sound {
    tracks: tracks::Tracks,
    mixer: Option<Mixer>,
    rooms: Option<Rooms>,
    train: Option<EntityId>,
    paused: bool,
    /// Decoded clip cache keyed by resolved path (misses cached too — a
    /// missing file is not re-probed on every trigger).
    clips: HashMap<PathBuf, Option<Clip>>,
    /// sentences.txt voice groups (name upper-cased → word WAV list).
    sentences: HashMap<Box<str>, Vec<String>>,
    ambients: Vec<Ambient>,
    /// targetname → ambient indices (lower-cased; GoldSrc names are
    /// case-insensitive).
    named: HashMap<Box<str>, Vec<usize>>,
    speakers: Vec<Speaker>,
    speaker_named: HashMap<Box<str>, Vec<usize>>,
    playing: Vec<Playing>,
    sound_dir: PathBuf,
    /// xorshift64 state for sentence-group picks.
    rng: u64,
}

impl Sound {
    /// Loads every `ambient_generic` and `speaker` in `entities` and starts
    /// the non-silent looping ambients, like GoldSrc at map spawn.
    ///
    /// Infallible: entities it cannot play are skipped with a warning, and a
    /// missing audio device disables playback without failing the map.
    pub fn load(
        api: &EngineApi,
        root: &Path,
        bsp: &Path,
        entities: &[EntityKv],
        server_sentences: bool,
    ) -> Self {
        let mut sound = Self {
            tracks: tracks::Tracks::default(),
            mixer: None,
            rooms: None,
            paused: false,
            train: None,
            clips: HashMap::new(),
            sentences: HashMap::new(),
            ambients: Vec::new(),
            named: HashMap::new(),
            speakers: Vec::new(),
            speaker_named: HashMap::new(),
            playing: Vec::new(),
            sound_dir: root.join("sound"),
            rng: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15)
                | 1,
        };
        if std::env::var_os("DEERPUNK_NOSOUND").is_some()
            || std::env::var_os("DEERPUNK_HEADLESS").is_some()
        {
            return sound;
        }
        match Mixer::new(Default::default()) {
            Ok(mut mixer) => {
                mixer.update(
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    api.cvar.get_f32_or("s_volume", 1.).clamp(0., 1.),
                    0,
                );
                sound.mixer = Some(mixer);
                sound.rooms = Some(Rooms::new(entities, bsp));
            }
            Err(e) => {
                log::warn!("[gold/sound] Kira output disabled: {e}");
                return sound;
            }
        }
        for kv in entities {
            let classname = kv.get("classname").map(String::as_str).unwrap_or("");
            if classname.eq_ignore_ascii_case("ambient_generic")
                || (!server_sentences && classname.eq_ignore_ascii_case("scripted_sentence"))
            {
                let ambient = if classname.eq_ignore_ascii_case("scripted_sentence") {
                    Ambient::sentence(kv)
                } else {
                    Ambient::parse(kv)
                };
                if let Some(ambient) = ambient {
                    let index = sound.ambients.len();
                    if let Some(name) = ambient.name.clone() {
                        sound.named.entry(name).or_default().push(index);
                    }
                    sound.ambients.push(ambient);
                }
            } else if classname.eq_ignore_ascii_case("speaker") {
                if let Some(speaker) = Speaker::parse(kv) {
                    let index = sound.speakers.len();
                    if let Some(target) = speaker.target.clone() {
                        sound.speaker_named.entry(target).or_default().push(index);
                    }
                    sound.speakers.push(speaker);
                }
            }
        }
        if sound
            .ambients
            .iter()
            .any(|a| matches!(a.sound, SoundRef::Sentence(_)))
            || !sound.speakers.is_empty()
        {
            sound.load_sentences();
        }
        // GoldSrc starts non-silent looping ambients at spawn; one-shots and
        // sentences never auto-start.
        let auto: Vec<usize> = sound
            .ambients
            .iter()
            .enumerate()
            .filter(|(_, a)| a.auto_start)
            .map(|(i, _)| i)
            .collect();
        for i in auto {
            sound.play_ambient(i);
        }
        // `CSpeaker::Precache`: schedule the first announcement.
        let (lo, hi) = ANNOUNCE_FIRST_RANGE;
        let delays: Vec<f32> = (0..sound.speakers.len())
            .map(|_| sound.rand_range(lo, hi))
            .collect();
        for (speaker, delay) in sound.speakers.iter_mut().zip(delays) {
            if speaker.active {
                speaker.next_in = delay;
            }
        }
        log::info!(
            "[ride/sound] {} ambient_generic, {} speaker entities loaded",
            sound.ambients.len(),
            sound.speakers.len()
        );
        sound
    }

    /// Named activation (`targetname == target`, case-insensitive): runs
    /// GoldSrc use behaviour on every matching entity — looping ambients
    /// toggle on/off, one-shots and sentence voices restart, speakers arm or
    /// cancel their announcement schedule.
    pub fn fire(&mut self, _api: &EngineApi, target: &str) {
        if target.is_empty() {
            return;
        }
        let key = target.to_ascii_lowercase();
        if let Some(indices) = self.named.get(key.as_str()).cloned() {
            for i in indices {
                self.toggle_ambient(i);
            }
        }
        if let Some(indices) = self.speaker_named.get(key.as_str()).cloned() {
            for i in indices {
                self.toggle_speaker(i);
            }
        }
    }

    /// A single local sustained effect, stopped on release, interruption or death.
    pub fn local_loop(&mut self, name: Option<&str>, pitch: f32) {
        self.playing.retain(|p| p.owner != Owner::LocalLoop);
        if self.mixer.is_none() {
            return;
        }
        if let Some(rel) = name.and_then(sanitize_wav) {
            self.play_wav(Owner::LocalLoop, &rel, pitch, 1., None, Vec3::ZERO, true);
        }
    }

    pub fn local_pitch(&mut self, pitch: f32) {
        if let Some(p) = self
            .playing
            .iter_mut()
            .find(|p| p.owner == Owner::LocalLoop)
        {
            p.speed(pitch);
        }
    }

    /// One-shot WAV in the mounted sound directory. No origin for local UI/weapon sounds.
    pub fn effect(&mut self, name: &str, origin: Option<Vec3>) {
        if self.mixer.is_none() {
            return;
        }
        if let Some(rel) = sanitize_wav(name) {
            self.play_wav(
                Owner::Effect,
                &rel,
                1.,
                1.,
                origin.map(|_| CLIP_DISTANCE / ATTN_NORM),
                origin.unwrap_or_default(),
                false,
            );
        }
    }

    /// Server-authoritative NPC channel and position, rather than the script origin.
    pub fn sentence(&mut self, api: &EngineApi, params: &str) {
        if self.mixer.is_none() {
            return;
        }
        let mut parts = params.splitn(5, ' ');
        let Some(net_id) = parts.next().and_then(|s| s.parse::<u16>().ok()) else {
            return;
        };
        let mut pos = Vec3::ZERO;
        for i in 0..3 {
            let Some(value) = parts
                .next()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| v.is_finite())
            else {
                return;
            };
            pos[i] = value;
        }
        let Some(name) = parts.next() else { return };
        let name = name.trim().trim_start_matches('!').trim();
        if name.is_empty() {
            return;
        }
        // Maps may announce sentences without any entity referencing them.
        if self.sentences.is_empty() {
            self.load_sentences();
        }
        let words = match self.sentence_words(name) {
            Some(words) => words,
            None => match self.pick_sentence(name) {
                Some(words) => words,
                None => {
                    log::warn!("[ride/sound] unknown sentence '{name}' (sentences.txt)");
                    return;
                }
            },
        };
        let net = NetworkEntity::index();
        let actor = api
            .client_world
            .query(&[net], &[])
            .into_iter()
            .find(|&e| {
                net_id != 0
                    && api
                        .client_world
                        .get::<NetworkEntity>(e, net)
                        .is_some_and(|n| n.net_id == net_id)
            })
            .unwrap_or(0);
        let voice = Owner::Voice(actor);
        self.playing.retain(|p| p.owner != voice);
        self.play_words(voice, &words, 1., 1., Some(CLIP_DISTANCE / ATTN_NORM), pos);
    }

    /// Killtarget bookkeeping: stops every playback owned by an ambient or
    /// speaker carrying `targetname`, and disarms those speakers for good.
    pub fn kill(&mut self, _api: &EngineApi, target: &str) {
        if target.is_empty() {
            return;
        }
        let key = target.to_ascii_lowercase();
        let mut dead = Vec::new();
        if let Some(indices) = self.named.get(key.as_str()) {
            dead.extend(indices.iter().map(|&i| Owner::Ambient(i)));
        }
        if let Some(indices) = self.speaker_named.get(key.as_str()) {
            for &i in indices {
                dead.push(Owner::Speaker(i));
                if let Some(speaker) = self.speakers.get_mut(i) {
                    speaker.active = false;
                }
            }
        }
        if dead.is_empty() {
            return;
        }
        self.playing.retain(|p| !dead.contains(&p.owner));
    }

    pub fn motor(&mut self, api: &EngineApi, params: &str) {
        if self.mixer.is_none() {
            return;
        }
        let Some((model, params)) = params.split_once(' ') else {
            return;
        };
        let Ok(model) = model.parse::<u32>() else {
            return;
        };
        let Some([sound, volume, speed]) = parse_vec3_str(params) else {
            return;
        };
        let sound = sound as u8;
        let w = &api.client_world;
        let id = BspModel::index();
        if !self
            .train
            .is_some_and(|e| w.get::<BspModel>(e, id).is_some_and(|m| m.index == model))
        {
            self.train = w
                .query(&[id], &[])
                .into_iter()
                .find(|&e| w.get::<BspModel>(e, id).is_some_and(|m| m.index == model));
        }
        let Some(origin) = self.train_position(api) else {
            return;
        };
        let radius = Some(CLIP_DISTANCE / ATTN_NORM);
        let sample = match sound {
            1..=4 => sound,
            5 | 6 => sound + 1,
            _ => return,
        };
        if speed <= 0. {
            self.playing.retain(|p| p.owner != Owner::Motor);
            self.play_wav(
                Owner::MotorEvent,
                "plats/ttrain_brake1.wav",
                1.,
                volume,
                radius,
                origin,
                false,
            );
            return;
        }
        let pitch = 0.6 + speed / 1000. * 1.4;
        if let Some(p) = self.playing.iter_mut().find(|p| p.owner == Owner::Motor) {
            p.speed(pitch);
            return;
        }
        self.play_wav(
            Owner::MotorEvent,
            "plats/ttrain_start1.wav",
            1.,
            volume,
            radius,
            origin,
            false,
        );
        self.play_wav(
            Owner::Motor,
            &format!("plats/ttrain{sample}.wav"),
            pitch,
            volume,
            radius,
            origin,
            true,
        );
    }

    fn train_position(&self, api: &EngineApi) -> Option<Vec3> {
        api.client_world
            .get::<TransformComponent>(self.train?, TransformComponent::index())
            .map(|t| t.position)
    }

    pub fn pause(&mut self, paused: bool) {
        if self.paused == paused {
            return;
        }
        self.paused = paused;
        for p in &mut self.playing {
            p.pause(paused);
        }
    }

    pub fn tick(&mut self, api: &EngineApi, anim: &AnimState, dt: f32, eye: Vec3, rotation: Quat) {
        self.pause(api.cvar.get_i32_or("sys_paused", 0) != 0);
        if self.paused || self.mixer.is_none() {
            return;
        }
        self.tick_track();
        let train = self.train_position(api);
        let (Some(mixer), Some(rooms)) = (&mut self.mixer, &mut self.rooms) else {
            return;
        };
        let room = match api.cvar.get_i32_or("room_type", -1) {
            n @ 0..=28 => n as u8,
            _ => rooms.update(eye, dt),
        };
        mixer.update(
            eye,
            rotation,
            api.cvar.get_f32_or("s_volume", 1.).clamp(0., 1.),
            room,
        );
        self.playing.retain_mut(|p| {
            let moving = match p.owner {
                Owner::Motor | Owner::MotorEvent => train,
                Owner::Voice(actor) if actor != 0 => {
                    let Some(pose) = api
                        .client_world
                        .get::<TransformComponent>(actor, TransformComponent::index())
                    else {
                        return false;
                    };
                    Some(pose.position)
                }
                _ => None,
            };
            let alive = mixer.advance(p, moving);
            if let Owner::Voice(actor) = p.owner {
                if actor != 0 {
                    anim.mouth(api, actor, if alive { p.openness() } else { 0. });
                }
            }
            alive
        });
        self.tick_speakers(dt);
    }

    /// `CAmbientGeneric::ToggleUse` (use type unknown → toggle): an active
    /// looping ambient turns off; everything else starts, restarting a
    /// still-playing one-shot from the beginning.
    fn toggle_ambient(&mut self, i: usize) {
        let mine = |p: &Playing| matches!(p.owner, Owner::Ambient(j) if j == i);
        if self.ambients[i].looping && self.playing.iter().any(mine) {
            self.playing.retain(|p| !mine(p));
            return;
        }
        self.playing.retain(|p| !mine(p));
        self.play_ambient(i);
    }

    /// Starts (or restarts) ambient `i`.
    fn play_ambient(&mut self, i: usize) {
        let amb = self.ambients[i].clone();
        match &amb.sound {
            SoundRef::Wav(rel) => {
                self.play_wav(
                    Owner::Ambient(i),
                    rel,
                    amb.pitch,
                    amb.volume,
                    amb.radius,
                    amb.origin,
                    amb.looping,
                );
            }
            SoundRef::Sentence(name) => {
                let Some(words) = self.sentence_words(name) else {
                    log::warn!("[ride/sound] unknown sentence '!{name}' (sentences.txt)");
                    return;
                };
                self.play_words(
                    Owner::Ambient(i),
                    &words,
                    amb.pitch,
                    amb.volume,
                    amb.radius,
                    amb.origin,
                );
            }
        }
    }

    /// `CSpeaker::ToggleUse` (use type unknown → toggle): OFF cancels a
    /// pending announcement, ON re-arms the schedule.
    fn toggle_speaker(&mut self, i: usize) {
        let speaker = &mut self.speakers[i];
        if speaker.active {
            speaker.active = false;
        } else {
            speaker.active = true;
            speaker.next_in = 0.1;
        }
    }

    /// `CSpeaker::SpeakerThink` schedule: group announcements repeat every
    /// 15..135 s, single sentences play once and stay disarmed.
    fn tick_speakers(&mut self, dt: f32) {
        if self.speakers.is_empty() {
            return;
        }
        let mut due: Vec<usize> = Vec::new();
        for (i, speaker) in self.speakers.iter_mut().enumerate() {
            if !speaker.active {
                continue;
            }
            speaker.next_in -= dt;
            if speaker.next_in <= 0.0 {
                speaker.active = false;
                due.push(i);
            }
        }
        for i in due {
            let repeat = self.rand_range(ANNOUNCE_REPEAT_RANGE.0, ANNOUNCE_REPEAT_RANGE.1);
            if self.announce(i) && matches!(self.speakers[i].group, Announcement::Group(_)) {
                let speaker = &mut self.speakers[i];
                speaker.active = true;
                speaker.next_in = repeat;
            }
        }
    }

    /// Plays one announcement for speaker `si`.
    fn announce(&mut self, si: usize) -> bool {
        let (group, volume, origin) = {
            let speaker = &self.speakers[si];
            (speaker.group.clone(), speaker.volume, speaker.origin)
        };
        let radius = Some(CLIP_DISTANCE / SPEAKER_ATTENUATION);
        match group {
            Announcement::Group(prefix) => match self.pick_sentence(&prefix) {
                Some(words) => {
                    self.play_words(Owner::Speaker(si), &words, 1.0, volume, radius, origin)
                }
                None => {
                    log::warn!("[ride/sound] no sentences match group '{prefix}' (sentences.txt)");
                    false
                }
            },
            Announcement::Single(name) => match self.sentence_words(&name) {
                Some(words) => {
                    self.play_words(Owner::Speaker(si), &words, 1.0, volume, radius, origin)
                }
                None => {
                    log::warn!("[ride/sound] unknown sentence '!{name}' (sentences.txt)");
                    false
                }
            },
        }
    }

    /// The word WAVs of one sentence (name matched case-insensitively).
    fn sentence_words(&self, name: &str) -> Option<Vec<String>> {
        let key = name.to_ascii_uppercase();
        self.sentences.get(key.as_str()).cloned()
    }

    /// Random member of a sentences.txt group (GoldSrc `SENTENCEG_PlayRndSz`).
    fn pick_sentence(&mut self, prefix: &str) -> Option<Vec<String>> {
        let prefix = prefix.to_ascii_uppercase();
        let keys: Vec<Box<str>> = self
            .sentences
            .keys()
            .filter(|key| key.starts_with(prefix.as_str()))
            .cloned()
            .collect();
        if keys.is_empty() {
            return None;
        }
        let index = (self.rand_u64() % keys.len() as u64) as usize;
        self.sentences.get(&keys[index]).cloned()
    }

    /// Plays one WAV, optionally looped, with the entity's gain parameters.
    fn play_wav(
        &mut self,
        owner: Owner,
        rel: &str,
        pitch: f32,
        volume: f32,
        radius: Option<f32>,
        origin: Vec3,
        looping: bool,
    ) -> bool {
        let Some(clip) = self.clip(rel) else {
            return false;
        };
        let Some(mixer) = &mut self.mixer else {
            return false;
        };
        let data = if looping && (clip.looped || matches!(owner, Owner::Motor | Owner::LocalLoop)) {
            clip.data.loop_region(..)
        } else {
            clip.data
        };
        let Some(p) = mixer.play(owner, data, pitch, volume, radius, origin) else {
            return false;
        };
        self.playing.push(p);
        true
    }

    // Keep one emitter for a whole sentence, including words with different rates.
    fn play_words(
        &mut self,
        owner: Owner,
        words: &[String],
        pitch: f32,
        volume: f32,
        radius: Option<f32>,
        origin: Vec3,
    ) -> bool {
        let mut clips = words
            .iter()
            .filter_map(|word| self.clip(word).map(|clip| clip.data));
        let Some(first) = clips.next() else {
            return false;
        };
        let rest = clips.collect::<Vec<_>>();
        let Some(mixer) = &mut self.mixer else {
            return false;
        };
        let Some(mut p) = mixer.play(owner, first, pitch, volume, radius, origin) else {
            return false;
        };
        p.queue(rest.into_iter());
        self.playing.push(p);
        true
    }

    /// Decoded `sound/<rel>` WAV, cached (misses cached too).
    fn clip(&mut self, rel: &str) -> Option<Clip> {
        let path = self.sound_dir.join(rel);
        if let Some(hit) = self.clips.get(&path) {
            return hit.clone();
        }
        let lowercase = self.sound_dir.join(rel.to_lowercase());
        let decoded = open_wav(&path, &lowercase)
            .map(BufReader::new)
            .and_then(|mut reader| {
                let looped = has_loop(&mut reader).ok()?;
                reader.rewind().ok()?;
                let data = StaticSoundData::from_media_source(reader.into_inner()).ok()?;
                Some(Clip { data, looped })
            });
        if decoded.is_none() {
            log::debug!(
                "[ride/sound] wav not found or unreadable: {}",
                path.display()
            );
        }
        self.clips.insert(path, decoded.clone());
        decoded
    }

    /// Parses `{root}/sound/sentences.txt` (GoldSrc voice groups) once. The
    /// first definition of a name wins; names are matched case-insensitively.
    fn load_sentences(&mut self) {
        let path = self.sound_dir.join("sentences.txt");
        let text =
            match std::fs::read(&path).map(|bytes| String::from_utf8_lossy(&bytes).into_owned()) {
                Ok(text) => text,
                Err(_) => {
                    log::debug!(
                        "[ride/sound] no sentences.txt in {}",
                        self.sound_dir.display()
                    );
                    return;
                }
            };
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with("//") {
                continue;
            }
            let mut tokens = line.split_ascii_whitespace();
            let name = tokens.next().unwrap_or("").to_ascii_uppercase();
            if name.is_empty() || self.sentences.contains_key(name.as_str()) {
                continue;
            }
            let words: Vec<String> = tokens.filter_map(word_wave).collect();
            if !words.is_empty() {
                self.sentences.insert(name.into(), words);
            }
        }
    }

    /// Uniform `lo..hi` variate (xorshift64).
    fn rand_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u01 = (self.rand_u64() >> 11) as f32 / (1u64 << 53) as f32;
        lo + (hi - lo) * u01
    }

    fn rand_u64(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }
}

impl Ambient {
    fn sentence(kv: &EntityKv) -> Option<Self> {
        let name = kv.get("targetname")?.to_ascii_lowercase();
        let line = kv.get("sentence")?.strip_prefix('!')?;
        Some(Self {
            name: Some(name.into()),
            sound: SoundRef::Sentence(line.to_owned()),
            volume: kv
                .get("volume")
                .and_then(|v| v.parse::<f32>().ok())
                .map_or(1., |v| (v / 10.).clamp(0., 1.)),
            radius: Some(CLIP_DISTANCE / ATTN_NORM),
            looping: false,
            pitch: 1.,
            origin: kv
                .get("origin")
                .and_then(|s| parse_vec3_str(s))
                .map(Vec3::from)
                .unwrap_or_default(),
            auto_start: false,
        })
    }
    /// Parses one `ambient_generic`; `None` when it cannot play anything.
    fn parse(kv: &EntityKv) -> Option<Ambient> {
        let message = kv.get("message").map(String::as_str).unwrap_or("").trim();
        let sound = if let Some(name) = message.strip_prefix('!') {
            let name = name.trim();
            (!name.is_empty()).then(|| SoundRef::Sentence(name.to_string()))
        } else {
            sanitize_wav(message).map(SoundRef::Wav)
        };
        let Some(sound) = sound else {
            if !message.is_empty() {
                log::warn!("[ride/sound] ambient_generic 'message' rejected: {message:?}");
            }
            return None;
        };
        let flags = kv
            .get("spawnflags")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0);
        // `health` is the volume key: 0..10, scaled by 0.1 like HLSDK's
        // `InitModulationParms`. Missing/zero → silent, as in GoldSrc.
        let volume = (kv
            .get("health")
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.0)
            / 10.0)
            .clamp(0.0, 1.0);
        if volume == 0.0 {
            log::debug!(
                "[ride/sound] ambient at {:?} has zero volume (no 'health' key): {message:?}",
                kv.get("origin")
            );
        }
        // Radius flags → engine attenuation → silence distance.
        let radius = if flags & EVERYWHERE != 0 {
            None
        } else if flags & SMALL_RADIUS != 0 {
            Some(CLIP_DISTANCE / ATTN_IDLE)
        } else if flags & LARGE_RADIUS != 0 {
            Some(CLIP_DISTANCE / ATTN_NORM)
        } else {
            // "Medium Radius", and the GoldSrc default with no radius flag.
            Some(CLIP_DISTANCE / ATTN_STATIC)
        };
        let looping = flags & NOT_LOOPING == 0 && !matches!(&sound, SoundRef::Sentence(_));
        let origin = kv
            .get("origin")
            .and_then(|v| parse_vec3_str(v))
            .map(Vec3::from)
            .unwrap_or(Vec3::ZERO);
        let name = kv
            .get("targetname")
            .map(String::as_str)
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .map(|n| n.to_ascii_lowercase().into());
        Some(Ambient {
            name,
            sound,
            volume,
            radius,
            looping,
            pitch: parse_pitch(kv),
            origin,
            auto_start: looping && flags & START_SILENT == 0,
        })
    }
}

impl Speaker {
    /// Parses one `speaker`; `None` without a usable announcement source.
    fn parse(kv: &EntityKv) -> Option<Speaker> {
        let message = kv.get("message").map(String::as_str).unwrap_or("").trim();
        let preset = kv
            .get("preset")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let group = if let Some(name) = message.strip_prefix('!') {
            Announcement::Single(name.trim().to_string())
        } else if !message.is_empty() {
            Announcement::Group(message.to_string())
        } else if (1..=SPEAKER_PRESETS.len()).contains(&preset) {
            Announcement::Group(SPEAKER_PRESETS[preset - 1].to_string())
        } else {
            log::warn!(
                "[ride/sound] speaker with no sentence group at {:?}",
                kv.get("origin")
            );
            return None;
        };
        // `CSpeaker::SpeakerThink`: volume = health × 0.1, FGD default 10.
        let volume = (kv
            .get("health")
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(10.0)
            / 10.0)
            .clamp(0.0, 1.0);
        let active = kv
            .get("spawnflags")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|flags| flags & SPEAKER_START_SILENT == 0)
            .unwrap_or(true);
        let target = kv
            .get("targetname")
            .map(String::as_str)
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .map(|n| n.to_ascii_lowercase().into());
        Some(Speaker {
            target,
            group,
            volume,
            origin: kv
                .get("origin")
                .and_then(|v| parse_vec3_str(v))
                .map(Vec3::from)
                .unwrap_or(Vec3::ZERO),
            active,
            next_in: 0.0,
        })
    }
}

/// Static pitch from `pitchstart`/`pitch`/`spinup` (HLSDK `InitModulationParms`
/// start state; ramp/LFO modulation is not emulated). Returns a speed ratio.
fn parse_pitch(kv: &EntityKv) -> f32 {
    let pitch_start = kv
        .get("pitchstart")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let pitch_run = kv
        .get("pitch")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let spinup = kv
        .get("spinup")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    // With spinup the start pitch applies, else the running pitch.
    let pitch = if spinup > 0 { pitch_start } else { pitch_run };
    let pitch = if pitch == 0 { PITCH_NORM } else { pitch };
    pitch.clamp(1, 255) as f32 / PITCH_NORM as f32
}

/// Validates a GoldSrc `message` WAV path and returns a `sound/`-relative
/// forward-slash path ending in `.wav`. Absolute paths, traversal, empty
/// components and non-WAV media are rejected (sound effects and voice only —
/// no tracks/music). `*` (GoldSrc streaming hint) is accepted and dropped:
/// clips are small WAVs decoded straight from disk.
fn sanitize_wav(name: &str) -> Option<String> {
    let name = name.trim().trim_start_matches('*').replace('\\', "/");
    if name.is_empty() || name.starts_with('/') || name.contains(':') || name.contains('*') {
        return None;
    }
    if name
        .split('/')
        .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return None;
    }
    match Path::new(&name).extension().and_then(|e| e.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("wav") => Some(name),
        // Some other media — refuse rather than invent "x.mp3.wav".
        Some(_) => None,
        // GoldSrc appends the extension for extensionless names.
        None => Some(format!("{name}.wav")),
    }
}

/// Converts one sentences.txt word into a `sound/`-relative WAV name:
/// parenthesised modulation params `word(p)(p2)(s)(e)(v)` are dropped, words
/// without a directory default to `vox/`, and standalone `,` `.` `?` `!`
/// markers map to the matching vox marker word.
fn word_wave(token: &str) -> Option<String> {
    if let Some(marker) = marker_word(token) {
        return Some(marker.to_owned());
    }
    let word = token.split('(').next().unwrap_or("");
    let word = word.trim_end_matches([',', '.', '?', '!']);
    if word.is_empty() {
        return None;
    }
    let rel = if word.contains('/') {
        word.to_string()
    } else {
        format!("vox/{word}")
    };
    if rel.starts_with('/')
        || rel.contains('\\')
        || rel.contains("..")
        || rel.contains(':')
        || rel.split('/').any(|part| part.is_empty())
    {
        return None;
    }
    match Path::new(&rel).extension().and_then(|e| e.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("wav") => Some(rel),
        Some(_) => None,
        None => Some(format!("{rel}.wav")),
    }
}

/// GoldSrc's vox punctuation marker words.
fn marker_word(token: &str) -> Option<&'static str> {
    match token {
        "," => Some("vox/_comma.wav"),
        "." => Some("vox/_period.wav"),
        "?" => Some("vox/_question.wav"),
        "!" => Some("vox/_exclamation.wav"),
        _ => None,
    }
}

/// GoldSrc asset names are case-insensitive; try the given path, then an
/// all-lower-case variant of the sound-relative name.
fn open_wav(path: &Path, lowercase: &Path) -> Option<File> {
    File::open(path).ok().or_else(|| File::open(lowercase).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv(pairs: &[(&str, &str)]) -> EntityKv {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn wav_names_are_sanitized() {
        assert_eq!(
            sanitize_wav("ambient/alarms/klaxon1").as_deref(),
            Some("ambient/alarms/klaxon1.wav")
        );
        assert_eq!(
            sanitize_wav("ambience\\x.wav").as_deref(),
            Some("ambience/x.wav")
        );
        assert_eq!(
            sanitize_wav("*ambience/speak2.wav").as_deref(),
            Some("ambience/speak2.wav")
        );
    }

    #[test]
    fn traversal_and_non_wav_media_are_rejected() {
        assert_eq!(sanitize_wav("../evil.wav"), None);
        assert_eq!(sanitize_wav("a/../../evil.wav"), None);
        assert_eq!(sanitize_wav("/absolute.wav"), None);
        assert_eq!(sanitize_wav("c:/music/track.mp3"), None);
        assert_eq!(sanitize_wav("ambient/track.mp3"), None);
        assert_eq!(sanitize_wav("a//b.wav"), None);
        assert_eq!(sanitize_wav(""), None);
    }

    #[test]
    fn health_is_volume_over_ten() {
        let ambient = Ambient::parse(&kv(&[
            ("classname", "ambient_generic"),
            ("message", "ambience/x.wav"),
            ("health", "5"),
            // everywhere + not looped
            ("spawnflags", "33"),
        ]))
        .unwrap();
        assert_eq!(ambient.volume, 0.5);
        assert_eq!(ambient.radius, None);
        assert!(!ambient.looping);
        assert!(!ambient.auto_start);
    }

    #[test]
    fn medium_radius_is_the_default_and_looping_auto_starts() {
        let ambient = Ambient::parse(&kv(&[
            ("classname", "ambient_generic"),
            ("message", "ambience/x.wav"),
            ("health", "10"),
        ]))
        .unwrap();
        assert_eq!(ambient.volume, 1.0);
        let radius = ambient.radius.unwrap();
        assert!((radius - CLIP_DISTANCE / ATTN_STATIC).abs() < 0.01);
        assert!(ambient.looping);
        assert!(ambient.auto_start);
    }

    #[test]
    fn start_silent_waits_for_trigger() {
        let ambient = Ambient::parse(&kv(&[
            ("classname", "ambient_generic"),
            ("message", "ambience/x.wav"),
            ("health", "10"),
            ("spawnflags", "16"),
        ]))
        .unwrap();
        assert!(ambient.looping);
        assert!(!ambient.auto_start);
    }

    #[test]
    fn sentences_are_one_shot_voices_with_pitch() {
        let ambient = Ambient::parse(&kv(&[
            ("classname", "ambient_generic"),
            ("message", "!Welcome_Aboard"),
            ("pitch", "110"),
        ]))
        .unwrap();
        assert!(matches!(
            &ambient.sound,
            SoundRef::Sentence(s) if s == "Welcome_Aboard"
        ));
        assert!((ambient.pitch - 1.1).abs() < 1e-6);
        assert!(!ambient.looping);
        assert!(!ambient.auto_start);
    }

    #[test]
    fn spinup_uses_the_start_pitch() {
        let ambient = Ambient::parse(&kv(&[
            ("classname", "ambient_generic"),
            ("message", "ambience/x.wav"),
            ("pitchstart", "80"),
            ("pitch", "150"),
            ("spinup", "10"),
        ]))
        .unwrap();
        assert!((ambient.pitch - 0.8).abs() < 1e-6);
    }

    #[test]
    fn sentence_words_map_to_vox_waves() {
        assert_eq!(
            word_wave("vox/deconstrt(100)(105)(10)(90)").as_deref(),
            Some("vox/deconstrt.wav")
        );
        assert_eq!(word_wave("hello").as_deref(), Some("vox/hello.wav"));
        assert_eq!(word_wave(",").as_deref(), Some("vox/_comma.wav"));
        assert_eq!(word_wave("?").as_deref(), Some("vox/_question.wav"));
        assert_eq!(word_wave("vox/other.mp3"), None);
        assert_eq!(word_wave("vox/../../evil.wav"), None);
        assert_eq!(word_wave("vox/"), None);
    }

    #[test]
    fn speakers_default_to_full_volume_and_repeat() {
        let speaker = Speaker::parse(&kv(&[
            ("classname", "speaker"),
            ("message", "ANNOUNCE_STATION_"),
            ("health", "7"),
        ]))
        .unwrap();
        assert_eq!(speaker.volume, 0.7);
        assert!(speaker.active);
        assert!(matches!(
            &speaker.group,
            Announcement::Group(g) if g == "ANNOUNCE_STATION_"
        ));

        let silent = Speaker::parse(&kv(&[
            ("classname", "speaker"),
            ("message", "!Once"),
            ("spawnflags", "1"),
        ]))
        .unwrap();
        assert!(!silent.active);
        assert!(matches!(
            &silent.group,
            Announcement::Single(s) if s == "Once"
        ));
    }
}
