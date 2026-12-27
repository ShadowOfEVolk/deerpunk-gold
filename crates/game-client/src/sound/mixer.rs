use super::Owner;
use crate::rooms::Dsp;
use glam::{Quat, Vec3};
use kira::{
    manager::{backend::Backend, AudioManager, AudioManagerSettings},
    sound::{
        static_sound::{StaticSoundData, StaticSoundHandle},
        PlaybackState,
    },
    spatial::{
        emitter::{EmitterHandle, EmitterSettings},
        listener::ListenerHandle,
        scene::{SpatialSceneHandle, SpatialSceneSettings},
    },
    tween::Tween,
};
use std::time::Duration;

const FADE: Tween = Tween {
    duration: Duration::from_millis(12),
    start_time: kira::StartTime::Immediate,
    easing: kira::tween::Easing::Linear,
};

fn position(point: Vec3) -> mint::Vector3<f32> {
    // The listener's ear spacing is in metres, map coordinates are in inches.
    (point * 0.0254).to_array().into()
}

fn orientation(camera: Quat) -> mint::Quaternion<f32> {
    // Camera local forward/up = +Y/+Z; Kira local forward/up = -Z/+Y.
    let q = camera * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    mint::Quaternion {
        v: q.xyz().to_array().into(),
        s: q.w,
    }
}

pub(super) struct Mixer<B: Backend = super::output::Output> {
    manager: AudioManager<B>,
    scene: SpatialSceneHandle,
    listener: ListenerHandle,
    dsp: Dsp,
    eye: Option<Vec3>,
    volume: f32,
    room: Option<u8>,
}

pub(super) struct Playing {
    pub owner: Owner,
    pub handle: StaticSoundHandle,
    emitter: Option<EmitterHandle>,
    remaining: std::vec::IntoIter<StaticSoundData>,
    voice: Option<StaticSoundData>,
    pitch: f32,
    volume: f32,
    radius: Option<f32>,
    origin: Vec3,
    gain: f32,
}

impl Drop for Playing {
    fn drop(&mut self) {
        if self.handle.state() != PlaybackState::Stopped {
            self.handle.stop(FADE);
        }
    }
}

impl<B: Backend> Mixer<B> {
    pub fn new(mut settings: AudioManagerSettings<B>) -> Result<Self, String>
    where
        B::Error: std::fmt::Debug,
    {
        let dsp = Dsp::install(&mut settings.main_track_builder);
        let mut manager = AudioManager::new(settings).map_err(|e| format!("{e:?}"))?;
        let mut scene = manager
            .add_spatial_scene(
                SpatialSceneSettings::new().emitter_capacity(manager.sound_capacity()),
            )
            .map_err(|e| e.to_string())?;
        let listener = scene
            .add_listener(
                position(Vec3::ZERO),
                orientation(Quat::IDENTITY),
                Default::default(),
            )
            .map_err(|e| e.to_string())?;
        Ok(Self {
            manager,
            scene,
            listener,
            dsp,
            eye: None,
            volume: 1.,
            room: None,
        })
    }

    pub fn update(&mut self, eye: Vec3, rotation: Quat, volume: f32, room: u8) {
        self.eye = Some(eye);
        self.listener.set_position(position(eye), FADE);
        self.listener.set_orientation(orientation(rotation), FADE);
        if self.volume != volume {
            self.manager
                .main_track()
                .set_volume(f64::from(volume), FADE);
            self.volume = volume;
        }
        if self.room != Some(room) {
            self.dsp.set(room);
            self.room = Some(room);
            log::debug!("[gold/sound] room_type {room}");
        }
    }

    fn gain(&self, volume: f32, radius: Option<f32>, origin: Vec3) -> f32 {
        let Some(radius) = radius else { return volume };
        self.eye.map_or(0., |eye| {
            volume * (1. - eye.distance(origin) / radius).max(0.)
        })
    }

    pub fn play(
        &mut self,
        owner: Owner,
        data: StaticSoundData,
        pitch: f32,
        volume: f32,
        radius: Option<f32>,
        origin: Vec3,
    ) -> Option<Playing> {
        let gain = self.gain(volume, radius, origin);
        let mut data = data.volume(f64::from(gain)).playback_rate(f64::from(pitch));
        let emitter = if radius.is_some() {
            // Kira's default distance curve fades in dB, not GoldSrc linear amplitude.
            let emitter = self
                .scene
                .add_emitter(
                    position(origin),
                    EmitterSettings::new().attenuation_function(None),
                )
                .map_err(|e| log::warn!("[gold/sound] emitter: {e}"))
                .ok()?;
            data = data.output_destination(&emitter);
            Some(emitter)
        } else {
            None
        };
        let voice = matches!(owner, Owner::Voice(_)).then(|| data.clone());
        let handle = self
            .manager
            .play(data)
            .map_err(|e| log::warn!("[gold/sound] play: {e}"))
            .ok()?;
        Some(Playing {
            owner,
            handle,
            emitter,
            volume,
            radius,
            origin,
            gain,
            pitch,
            remaining: Vec::new().into_iter(),
            voice,
        })
    }

    pub fn advance(&mut self, sound: &mut Playing, moving: Option<Vec3>) -> bool {
        if let (Some(origin), Some(emitter)) = (moving, &mut sound.emitter) {
            sound.origin = origin;
            emitter.set_position(position(origin), FADE);
        }
        let gain = self.gain(sound.volume, sound.radius, sound.origin);
        if sound.handle.state() == PlaybackState::Stopped {
            let Some(word) = sound.remaining.next() else {
                return false;
            };
            let mut data = word
                .volume(f64::from(gain))
                .playback_rate(f64::from(sound.pitch));
            if let Some(emitter) = &sound.emitter {
                data = data.output_destination(emitter);
            }
            if sound.voice.is_some() {
                sound.voice = Some(data.clone());
            }
            match self.manager.play(data) {
                Ok(handle) => sound.handle = handle,
                Err(e) => {
                    log::warn!("[gold/sound] voice: {e}");
                    return false;
                }
            }
            sound.gain = gain;
        } else if (gain - sound.gain).abs() > 0.001 || (gain == 0. && sound.gain != 0.) {
            sound.handle.set_volume(f64::from(gain), FADE);
            sound.gain = gain;
        }
        true
    }
}

impl Playing {
    /// Sample the playing word, not the script's (often longer) talk timer.
    pub fn openness(&self) -> f32 {
        let Some(data) = &self.voice else { return 0. };
        let start = (self.handle.position() * f64::from(data.sample_rate)) as usize;
        let count = data.sample_rate as usize / 40;
        let mut energy = 0.;
        let mut frames = 0;
        for i in start..start + count {
            let Some(f) = data.frame_at_index(i) else {
                break;
            };
            energy += (f.left * f.left + f.right * f.right) * 0.5;
            frames += 1;
        }
        ((energy / frames.max(1) as f32).sqrt() * 5.).min(1.)
    }

    pub fn queue(&mut self, words: std::vec::IntoIter<StaticSoundData>) {
        self.remaining = words;
    }
    pub fn speed(&mut self, pitch: f32) {
        self.handle.set_playback_rate(f64::from(pitch), FADE);
    }
    pub fn pause(&mut self, paused: bool) {
        if paused {
            self.handle.pause(FADE);
        } else {
            self.handle.resume(FADE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kira::{manager::backend::mock::MockBackend, Frame};

    fn mixer() -> Mixer<MockBackend> {
        let mut settings = AudioManagerSettings::<MockBackend>::default();
        settings.backend_settings.sample_rate = 44100;
        Mixer::new(settings).unwrap()
    }
    fn tone() -> StaticSoundData {
        StaticSoundData {
            sample_rate: 44100,
            frames: vec![Frame::from_mono(0.4); 64].into(),
            settings: Default::default(),
            slice: None,
        }
        .loop_region(..)
    }
    fn render(m: &mut Mixer<MockBackend>, count: usize) -> Frame {
        let b = m.manager.backend_mut();
        b.on_start_processing();
        for _ in 1..count {
            let _ = b.process();
        }
        b.process()
    }
    #[test]
    fn mouth_tracks_word_boundaries_and_silence() {
        let mut m = mixer();
        let word = |amplitude| StaticSoundData {
            sample_rate: 44100,
            frames: vec![Frame::from_mono(amplitude); 4410].into(),
            settings: Default::default(),
            slice: None,
        };
        let mut voice = m
            .play(Owner::Voice(1), word(0.15), 1., 1., None, Vec3::ZERO)
            .unwrap();
        voice.queue(vec![word(0.)].into_iter());
        render(&mut m, 1000);
        assert!(voice.openness() > 0.5);
        render(&mut m, 4500);
        assert!(m.advance(&mut voice, None));
        render(&mut m, 500);
        assert_eq!(voice.openness(), 0.);
    }

    #[test]
    fn camera_turn_motion_radius_pause_and_stop() {
        let mut m = mixer();
        m.update(Vec3::ZERO, Quat::IDENTITY, 1., 0);
        let mut p = m
            .play(
                Owner::Ambient(0),
                tone(),
                1.,
                1.,
                Some(800.),
                Vec3::X * 100.,
            )
            .unwrap();
        let right = render(&mut m, 1800);
        assert!(right.right > right.left * 1.2);
        m.update(
            Vec3::ZERO,
            Quat::from_rotation_z(std::f32::consts::PI),
            1.,
            0,
        );
        let left = render(&mut m, 1800);
        assert!(left.left > left.right * 1.2);
        m.advance(&mut p, Some(-Vec3::X * 100.));
        let other = render(&mut m, 1800);
        assert!(other.right > other.left * 1.2);
        m.advance(&mut p, Some(Vec3::Y * 801.));
        assert_eq!(render(&mut m, 1800), Frame::ZERO);
        m.advance(&mut p, Some(Vec3::Y * 100.));
        p.pause(true);
        assert_eq!(render(&mut m, 1800), Frame::ZERO);
        p.pause(false);
        assert!(render(&mut m, 1800).left > 0.1);
        drop(p);
        assert_eq!(render(&mut m, 1800), Frame::ZERO);
    }
    #[test]
    fn everywhere_bypasses_position_and_room_adds_tail() {
        let mut m = mixer();
        m.update(Vec3::ZERO, Quat::IDENTITY, 1., 0);
        let p = m
            .play(Owner::Ambient(1), tone(), 1., 1., None, Vec3::X * 9000.)
            .unwrap();
        let dry = render(&mut m, 4096);
        assert_eq!(dry.left, dry.right);
        assert!(dry.left > 0.2);
        m.update(Vec3::ZERO, Quat::IDENTITY, 1., 14);
        render(&mut m, 44100);
        drop(p);
        render(&mut m, 1200);
        let tail: f32 = (0..12000)
            .map(|_| m.manager.backend_mut().process().left.abs())
            .sum();
        assert!(tail > 0.01, "missing reverb: {tail}");
    }
}
