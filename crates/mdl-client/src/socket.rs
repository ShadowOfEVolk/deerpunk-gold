//! CPU sockets for studio attachments. Keep only the requested root-to-joint
//! chain from the same keys sent to the engine (including player root lifts).

use deerpunk_engine_sdk::engine::components::{AnimLoopMode, AnimationPlayer, PoseOverride};
use glam::{Quat, Vec3, Vec4};

use super::MdlBone;

#[derive(Clone, Copy)]
struct Pose {
    position: Vec3,
    rotation: Quat,
}

impl Pose {
    const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    fn lerp(self, next: Self, t: f32) -> Self {
        let q = rotation_vec(self.rotation);
        let r = same_hemisphere(q, rotation_vec(next.rotation));
        Self {
            position: self.position.lerp(next.position, t),
            rotation: Quat::from_array(q.lerp(r, t).normalize().to_array()),
        }
    }
}

fn rotation_vec(rotation: Quat) -> Vec4 {
    Vec4::from_array(rotation.to_array())
}

fn same_hemisphere(a: Vec4, b: Vec4) -> Vec4 {
    if a.dot(b) < 0.0 {
        -b
    } else {
        b
    }
}

struct Clip {
    duration: f32,
    fps: f32,
    tracks: Vec<Vec<Pose>>,
}

impl Clip {
    fn frame(&self, time: f32, mode: u8) -> (usize, f32) {
        let time = if AnimLoopMode::from_u8(mode) == AnimLoopMode::PingPong {
            let phase = time.rem_euclid(2.0 * self.duration);
            phase.min(2.0 * self.duration - phase)
        } else {
            time.clamp(0.0, self.duration)
        };
        let frame = time * self.fps;
        (frame as usize, frame.fract())
    }
}

pub(super) struct Socket {
    chain: Vec<usize>,
    clips: Vec<Option<Clip>>,
}

impl Socket {
    pub(super) fn new(bones: &[MdlBone], name: &str) -> Option<Self> {
        let mut joint = bones
            .iter()
            .position(|b| b.name.eq_ignore_ascii_case(name))?;
        let mut chain = vec![joint];
        while bones[joint].parent >= 0 {
            joint = bones[joint].parent as usize;
            chain.push(joint);
        }
        chain.reverse();
        Some(Self {
            chain,
            clips: Vec::new(),
        })
    }

    pub(super) fn push_clip(&mut self, fps: f32, clip: Option<(f32, &[f32])>) {
        self.clips.push(clip.map(|(duration, keys)| {
            let mut tracks = vec![Vec::new(); self.chain.len()];
            let mut chain_index = 0;
            for key in keys.chunks_exact(12) {
                let joint = key[0].to_bits() as usize;
                while self.chain[chain_index] < joint {
                    chain_index += 1;
                    if chain_index == self.chain.len() {
                        break;
                    }
                }
                if chain_index == self.chain.len() {
                    break;
                }
                if self.chain[chain_index] == joint {
                    tracks[chain_index].push(Pose {
                        position: Vec3::new(key[2], key[3], key[4]),
                        rotation: Quat::from_xyzw(key[5], key[6], key[7], key[8]),
                    });
                }
            }
            Clip {
                duration,
                fps,
                tracks,
            }
        }));
    }

    /// Same clocks and joint weights as the palette sampled by the host.
    pub(super) fn pose(
        &self,
        player: &AnimationPlayer,
        overrides: Option<&PoseOverride>,
    ) -> Option<(Vec3, Quat)> {
        let sample = |clip: u8, time, mode, weight| {
            let clip = self.clips.get(clip as usize)?.as_ref()?;
            Some((clip, clip.frame(time, mode), weight))
        };
        let (base, frame, _) = sample(player.clip, player.time, player.loop_mode, 1.0)?;
        let fade = player
            .fade_active()
            .then(|| {
                sample(
                    player.fade_from_clip,
                    player.fade_from_time,
                    player.loop_mode,
                    1.0 - player.fade_weight,
                )
            })
            .flatten();
        let upper = player.upper.map(|layer| {
            layer
                .is_active(player.clip_count)
                .then(|| sample(layer.clip, layer.time, layer.loop_mode, layer.weight))
                .flatten()
                .map(|sample| (sample, layer.joints))
        });
        let track_pose = |clip: &Clip, chain_index: usize, (frame, t): (usize, f32)| {
            let track = &clip.tracks[chain_index];
            let start = frame.min(track.len() - 1);
            match track.get(start + 1) {
                Some(&next) if t > 0.0 => track[start].lerp(next, t),
                _ => track[start],
            }
        };

        let mut world = Pose::IDENTITY;
        for (i, &joint) in self.chain.iter().enumerate() {
            let base = track_pose(base, i, frame);
            let mut local = base;
            if fade.is_some()
                || upper
                    .iter()
                    .flatten()
                    .any(|(_, mask)| joint_enabled(mask, joint))
            {
                // Ozz blends weighted positions and hemisphere-aligned quaternions.
                let mut sum = fade.map_or(1.0, |_| player.fade_weight);
                let mut position = base.position * sum;
                let mut rotation = rotation_vec(base.rotation) * sum;
                let mut add = |(clip, frame, weight)| {
                    let next = track_pose(clip, i, frame);
                    position += next.position * weight;
                    rotation += same_hemisphere(rotation, rotation_vec(next.rotation)) * weight;
                    sum += weight;
                };
                if let Some(fade) = fade {
                    add(fade);
                }
                for &(sample, mask) in upper.iter().flatten() {
                    if joint_enabled(&mask, joint) {
                        add(sample);
                    }
                }
                local = Pose {
                    position: position / sum,
                    rotation: Quat::from_array(rotation.normalize().to_array()),
                };
            }
            if let Some(layer) = overrides {
                let entries = &layer.entries[..(layer.count as usize).min(layer.entries.len())];
                for entry in entries
                    .iter()
                    .filter(|e| e.bone as usize == joint && e.weight > 0.0)
                {
                    let delta = entry.rotation.normalize();
                    local.rotation =
                        Quat::IDENTITY.slerp(delta, entry.weight.min(1.0)) * local.rotation;
                }
            }
            world.position += world.rotation * local.position;
            world.rotation *= local.rotation;
        }
        Some((world.position, world.rotation.normalize()))
    }
}

fn joint_enabled(mask: &[u64; 4], joint: usize) -> bool {
    mask[joint / 64] & (1 << (joint % 64)) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn socket_composes_masked_motion_and_rotated_ancestors() {
        let key = |joint: u32, position: Vec3, rotation: Quat| {
            let [x, y, z] = position.to_array();
            let [qx, qy, qz, qw] = rotation.to_array();
            [
                f32::from_bits(joint),
                0.0,
                x,
                y,
                z,
                qx,
                qy,
                qz,
                qw,
                1.0,
                1.0,
                1.0,
            ]
        };
        let mut socket = Socket {
            chain: vec![0, 2],
            clips: Vec::new(),
        };
        let base = [
            key(0, Vec3::X, Quat::IDENTITY),
            key(2, Vec3::X, Quat::IDENTITY),
        ]
        .concat();
        let upper = [
            key(0, Vec3::splat(99.0), Quat::IDENTITY),
            key(2, Vec3::X * 3.0, Quat::IDENTITY),
        ]
        .concat();
        socket.push_clip(1.0, Some((1.0, &base)));
        socket.push_clip(1.0, Some((1.0, &upper)));
        let mut player = AnimationPlayer {
            clip_count: 2,
            ..AnimationPlayer::default()
        };
        let layer = &mut player.upper[0];
        layer.clip = 1;
        layer.weight = 1.0;
        layer.joints = [0; 4];
        layer.set_joint(2, true);
        let mut over = PoseOverride::default();
        over.push(0, Quat::from_rotation_z(std::f32::consts::FRAC_PI_2), 1.0);
        let (position, _) = socket.pose(&player, Some(&over)).unwrap();
        assert!(position.abs_diff_eq(Vec3::new(1.0, 2.0, 0.0), 1e-5));
    }
}
