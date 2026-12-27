//! Client-side movement prediction over native timed UserCmds.
//!
//! The server ticks every popped command with `walk.settle` +
//! [`Walk::cmd_drive`](crate::walk::Walk::cmd_drive) using the command's own
//! duration and attaches a [`Correction`] to its ack
//! (`NetApi::set_usercmd_ack_payload`). The client samples intent with
//! [`frame_commands`], sends it with `NetApi::send_usercmd`, and replays
//! every sequence the server has not acked yet (`NetApi::usercmd_lookup`
//! ring) against a locally loaded [`Level`]. A new ack snaps the portable
//! state (position, velocity, stance, ladder, long jump, button-edge mask,
//! view yaw) and the remaining sequences replay from it — the *player*
//! physics re-runs, but the world (movers, triggers) advances exactly once
//! per [`Predictor::tick`] regardless of how many commands replay or
//! re-replay, so repeated ack replays never accumulate world time. Each
//! sequence still integrates exactly once per stream position, so a
//! throttled send (`UsercmdSend::Throttled`) is never duplicated: the host
//! ring holds queued-but-unsent commands and flushes them itself.
//!
//! While the view is server-driven (scripted camera, free look, death) the
//! predictor pauses replay and relays the acked view pose through
//! `NetApi::set_simorg`; releasing it resyncs before the next replay. The
//! engine suppresses the pawn's replicated transform whenever `cl_predict`
//! is on, so `set_simorg` must be fed every frame — the pose is a camera
//! eye, not feet. Claimed-feet command flags stay clear: the server is
//! authoritative.

use crate::level::Level;
use crate::walk::Movement;
use deerpunk_engine_network::{
    UserCmd, UserCmdAckRpc, AXIS_FORWARD, AXIS_SIDE, BUTTON_DUCK, BUTTON_JUMP, BUTTON_SPEED,
    USERCMD_MAX_DURATION_US, USERCMD_RING_SIZE, USERCMD_SIZE,
};
use deerpunk_engine_sdk::net::NetApi;
use glam::Vec3;
use std::path::Path;

/// Maximum commands one long frame may produce; anything beyond drops and
/// lets the next acks catch the clock up.
const FRAME_CMD_LIMIT: usize = 8;

/// One frame of player intent decoded for [`Walk::cmd_drive`]. `decode`
/// consumes pressed edges into the caller's last-seen button mask, which
/// the server tick and the client replay must share to agree on jumps.
#[derive(Clone, Copy, Debug)]
pub struct CmdMotion {
    pub forward: f32,
    pub side: f32,
    /// Yaw delta relative to the current view heading.
    pub look: f32,
    /// Absolute pitch, positive up.
    pub pitch: f32,
    pub jump_held: bool,
    pub jump_pressed: bool,
    pub duck: bool,
    /// Walk modifier (Shift); `drive` handles it as its only speed bool.
    pub slow: bool,
    /// False when the server neutralized the input (scripted camera,
    /// frozen, mounted gun, train controls): physics still runs.
    pub applied: bool,
}

impl CmdMotion {
    /// Decode one command and consume its pressed edges into `buttons`.
    pub fn decode(cmd: &UserCmd, buttons: &mut u64) -> Self {
        let pressed = cmd.buttons & !*buttons;
        *buttons = cmd.buttons;
        Self {
            forward: cmd.axes[AXIS_FORWARD],
            side: cmd.axes[AXIS_SIDE],
            look: cmd.yaw,
            pitch: cmd.pitch,
            jump_held: cmd.buttons & BUTTON_JUMP != 0,
            jump_pressed: pressed & BUTTON_JUMP != 0,
            duck: cmd.buttons & BUTTON_DUCK != 0,
            slow: cmd.buttons & BUTTON_SPEED != 0,
            applied: true,
        }
    }

    /// Keep the look angles, drop all input (the server's neutral command).
    pub fn neutralized(mut self) -> Self {
        self.applied = false;
        self.forward = 0.;
        self.side = 0.;
        self.jump_held = false;
        self.jump_pressed = false;
        self.duck = false;
        self.slow = false;
        self
    }
}

/// Authoritative state after one command, riding its ack to the client.
/// Fixed 55-byte wire record ([`Correction::WIRE`]), stack-built; float
/// parts travel as bit patterns so nothing rejects a transient NaN — the
/// decoder does, and the client falls back to the acked view pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Correction {
    pub applied: bool,
    /// Feet (camera eye minus the stance offset) after the command.
    pub feet: Vec3,
    pub velocity: Vec3,
    pub ducked: bool,
    pub climbing: bool,
    pub ladder_cooldown: f32,
    pub gravity: Option<f32>,
    pub submerged: f32,
    pub drown_ticks: u8,
    /// Supporting brush in the loaded BSP's model numbering.
    pub ground: Option<u32>,
    pub long_jump: bool,
    /// Server's last-seen button mask: pressed-edge continuity.
    pub buttons: u64,
    /// Absolute view heading, train frame included (transfers and rides).
    pub yaw: f32,
}

impl Correction {
    /// Byte length of the fixed wire record.
    pub const WIRE: usize = 55;
    const VERSION: u8 = 1;

    /// Capture the state produced by ticking one command.
    pub fn capture(level: &Level, applied: bool, long_jump: bool, buttons: u64) -> Self {
        let (gravity, submerged, drown_ticks, velocity, ducked, climbing, ladder_cooldown) =
            level.walk.movement().prediction_parts();
        Self {
            applied,
            feet: level.logic.eye() - level.walk.eye_offset(),
            velocity,
            ducked,
            climbing,
            ladder_cooldown,
            gravity,
            submerged,
            drown_ticks,
            ground: level.walk.ground(),
            long_jump,
            buttons,
            yaw: level.logic.yaw(),
        }
    }

    /// Encode into a caller-owned bounded buffer; returns the used length.
    pub fn encode(&self, out: &mut [u8; UserCmdAckRpc::MAX_GAME_PAYLOAD]) -> usize {
        let mut flags = 0_u8;
        flags |= u8::from(self.applied);
        flags |= u8::from(self.ground.is_some()) << 1;
        flags |= u8::from(self.long_jump) << 2;
        flags |= u8::from(self.ducked) << 3;
        flags |= u8::from(self.climbing) << 4;
        flags |= u8::from(self.gravity.is_some()) << 5;
        let mut at = 0;
        put_u8(out, &mut at, Self::VERSION);
        put_u8(out, &mut at, flags);
        for v in self.feet.to_array() {
            put_f32(out, &mut at, v);
        }
        for v in self.velocity.to_array() {
            put_f32(out, &mut at, v);
        }
        put_f32(out, &mut at, self.ladder_cooldown);
        put_f32(out, &mut at, self.submerged);
        put_u8(out, &mut at, self.drown_ticks);
        put_f32(out, &mut at, self.gravity.unwrap_or(0.));
        put_u32(out, &mut at, self.ground.unwrap_or(0));
        put_u64(out, &mut at, self.buttons);
        put_f32(out, &mut at, self.yaw);
        debug_assert_eq!(at, Self::WIRE);
        at
    }

    /// Strict decode: version, length and float sanity must all hold.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::WIRE {
            return None;
        }
        let mut at = 0;
        if get_u8(bytes, &mut at)? != Self::VERSION {
            return None;
        }
        let flags = get_u8(bytes, &mut at)?;
        let feet = Vec3::from_array([
            get_f32(bytes, &mut at)?,
            get_f32(bytes, &mut at)?,
            get_f32(bytes, &mut at)?,
        ]);
        let velocity = Vec3::from_array([
            get_f32(bytes, &mut at)?,
            get_f32(bytes, &mut at)?,
            get_f32(bytes, &mut at)?,
        ]);
        let ladder_cooldown = get_f32(bytes, &mut at)?;
        let submerged = get_f32(bytes, &mut at)?;
        let drown_ticks = get_u8(bytes, &mut at)?;
        let gravity = get_f32(bytes, &mut at)?;
        let ground = get_u32(bytes, &mut at)?;
        let buttons = get_u64(bytes, &mut at)?;
        let yaw = get_f32(bytes, &mut at)?;
        let finite = |v: Vec3| v.is_finite();
        if !finite(feet)
            || !finite(velocity)
            || !ladder_cooldown.is_finite()
            || !submerged.is_finite()
            || (flags & 32 != 0 && !gravity.is_finite())
            || !yaw.is_finite()
        {
            return None;
        }
        Some(Self {
            applied: flags & 1 != 0,
            feet,
            velocity,
            ducked: flags & 8 != 0,
            climbing: flags & 16 != 0,
            ladder_cooldown,
            gravity: (flags & 32 != 0).then_some(gravity),
            submerged,
            drown_ticks,
            ground: (flags & 2 != 0).then_some(ground),
            long_jump: flags & 4 != 0,
            buttons,
            yaw,
        })
    }
}

fn put_u8(out: &mut [u8], at: &mut usize, v: u8) {
    out[*at] = v;
    *at += 1;
}

fn put_u32(out: &mut [u8], at: &mut usize, v: u32) {
    out[*at..*at + 4].copy_from_slice(&v.to_le_bytes());
    *at += 4;
}

fn put_u64(out: &mut [u8], at: &mut usize, v: u64) {
    out[*at..*at + 8].copy_from_slice(&v.to_le_bytes());
    *at += 8;
}

fn put_f32(out: &mut [u8], at: &mut usize, v: f32) {
    put_u32(out, at, v.to_bits());
}

fn get_u8(bytes: &[u8], at: &mut usize) -> Option<u8> {
    let v = *bytes.get(*at)?;
    *at += 1;
    Some(v)
}

fn get_u32(bytes: &[u8], at: &mut usize) -> Option<u32> {
    let v = bytes.get(*at..*at + 4)?;
    *at += 4;
    Some(u32::from_le_bytes(v.try_into().ok()?))
}

fn get_u64(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let v = bytes.get(*at..*at + 8)?;
    *at += 8;
    Some(u64::from_le_bytes(v.try_into().ok()?))
}

fn get_f32(bytes: &[u8], at: &mut usize) -> Option<f32> {
    Some(f32::from_bits(get_u32(bytes, at)?))
}

/// Timed command blobs for one frame of intent: equal sub-commands no
/// longer than `USERCMD_MAX_DURATION_US`, at most [`FRAME_CMD_LIMIT`] per
/// frame. Stack-only iterator — send each blob once and never resend a
/// dropped one; the host ring flushes throttled commands itself.
pub fn frame_commands(
    yaw: f32,
    pitch: f32,
    axes: [f32; 4],
    buttons: u64,
    dt: f32,
) -> impl Iterator<Item = [u8; USERCMD_SIZE]> {
    let microseconds = ((dt.max(0.) * 1_000_000.).round() as u32)
        .min(FRAME_CMD_LIMIT as u32 * USERCMD_MAX_DURATION_US);
    FrameCommands {
        yaw,
        pitch,
        axes,
        buttons,
        remaining_us: microseconds,
        slots: FRAME_CMD_LIMIT as u8,
    }
}

struct FrameCommands {
    yaw: f32,
    pitch: f32,
    axes: [f32; 4],
    buttons: u64,
    remaining_us: u32,
    slots: u8,
}

impl Iterator for FrameCommands {
    type Item = [u8; USERCMD_SIZE];

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining_us == 0 || self.slots == 0 {
            return None;
        }
        let slice = self.remaining_us.min(USERCMD_MAX_DURATION_US);
        let cmd = UserCmd {
            yaw: self.yaw,
            pitch: self.pitch,
            axes: self.axes,
            buttons: self.buttons,
            duration_us: slice,
            ..UserCmd::default()
        };
        self.remaining_us -= slice;
        self.slots -= 1;
        Some(cmd.encode())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let commands = (self.remaining_us + USERCMD_MAX_DURATION_US - 1) / USERCMD_MAX_DURATION_US;
        let n = commands.min(u32::from(self.slots)) as usize;
        (n, Some(n))
    }
}

/// Host-facing transport surface of [`Predictor`]. [`NetApi`] implements it
/// (reach it as `deerpunk_engine_sdk::api::NetApi`, i.e. `api.net`); tests
/// drive a stub.
pub trait Channel {
    /// Latest server-acked sequence; `0` before the first ack.
    fn ack(&self) -> u32;
    /// Next sequence the host will assign (exclusive replay horizon).
    fn horizon(&self) -> u32;
    /// One previously sequenced command from the outbound ring.
    fn lookup(&self, sequence: u32) -> Option<UserCmd>;
    /// Game payload of `sequence`'s ack, when it is still the newest.
    fn ack_payload(&self, sequence: u32) -> Option<Correction>;
    /// Acked server view pose (camera eye; overrides and death included).
    fn view(&self) -> Option<Vec3>;
    /// Publish the predicted camera pose for engine display stamping.
    fn set_simorg(&self, pose: Vec3);
}

impl Channel for NetApi {
    fn ack(&self) -> u32 {
        NetApi::usercmd_ack(self)
    }

    fn horizon(&self) -> u32 {
        NetApi::usercmd_outgoing(self)
    }

    fn lookup(&self, sequence: u32) -> Option<UserCmd> {
        NetApi::usercmd_lookup(self, sequence)
    }

    fn ack_payload(&self, sequence: u32) -> Option<Correction> {
        let mut buf = [0_u8; UserCmdAckRpc::MAX_GAME_PAYLOAD];
        let n = NetApi::usercmd_ack_payload(self, sequence, &mut buf).ok()?;
        // Games may append their own prediction state after movement.
        Correction::decode(buf[..n].get(..Correction::WIRE)?)
    }

    fn view(&self) -> Option<Vec3> {
        NetApi::server_feet(self).map(Vec3::from_array)
    }

    fn set_simorg(&self, pose: Vec3) {
        NetApi::set_simorg(self, pose.to_array());
    }
}

/// Local replay state machine for one client. Owns a freshly loaded
/// [`Level`] for the current map; rebuild it on map change (that is the
/// reset).
pub struct Predictor {
    level: Level,
    /// Last sequence whose physics the local level has integrated.
    applied: u32,
    /// Last sequence adopted from the server (snap) — replay resumes past it.
    acked: u32,
    /// Server's last-seen button mask (pressed-edge continuity).
    buttons: u64,
    /// Server-driven view: replay pauses, the acked view pose relays.
    locked: bool,
    /// Leave the scripted view: resync before the next replay.
    pending_resync: bool,
    /// Newest ack's input verdict: while false, replayed commands run
    /// neutralized (the server's scripted/frozen/mounted state persists
    /// until a later ack reports input applied again).
    input_applied: bool,
    last_correction: Option<Correction>,
}

impl Predictor {
    /// Freshly load the client-local physics world for `path`.
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::load_with(path, |_| {})
    }

    /// Apply the same class defaults as the authoritative simulation.
    pub fn load_with(
        path: &Path,
        configure: impl FnOnce(&mut [gold_bsp_common::EntityKv]),
    ) -> Result<Self, String> {
        Ok(Self {
            level: Level::load_with(path, None, configure)?,
            applied: 0,
            acked: 0,
            buttons: 0,
            locked: false,
            pending_resync: false,
            input_applied: true,
            last_correction: None,
        })
    }

    /// The view left the server's hands (scripted camera, free look,
    /// death): set to relaying; clear to resync and resume replay.
    pub fn set_view_locked(&mut self, locked: bool) {
        if !locked && self.locked {
            self.pending_resync = true;
        }
        self.locked = locked;
    }

    /// Mirror a server-operated current without replaying the switch or its other outputs.
    pub fn set_current(&mut self, entity: usize, active: bool) {
        self.level.walk.set_current(entity, active);
    }

    /// Call once per client frame after sending the frame's commands.
    /// Applies a new ack (snap), advances the local world once by `dt`
    /// (movers and triggers — never once per command), replays the still
    /// unacked sequences as player physics only, and feeds `set_simorg`.
    pub fn tick(
        &mut self,
        ch: &impl Channel,
        dt: f32,
        trains: impl IntoIterator<Item = (u32, Vec3, glam::Quat)>,
    ) {
        let ack = ch.ack();
        let horizon = ch.horizon();

        if self.locked {
            if ack > self.acked {
                self.acked = ack;
                self.applied = ack;
                if let Some(correction) = ch.ack_payload(ack) {
                    self.input_applied = correction.applied;
                    self.last_correction = Some(correction);
                }
            }
        } else {
            let resync = std::mem::replace(&mut self.pending_resync, false);
            if resync || (ack != 0 && ack > self.acked) {
                let correction = ch.ack_payload(ack);
                self.snap(ack, correction.as_ref(), ch.view());
                self.last_correction = correction;
            }
            // The client consumes no game events; drop what trigger replay
            // pushed so local queues never accumulate.
            self.level.step_world(dt);
            let level = &mut self.level;
            // Use the same pose for the visible brush, solid hull and moving
            // liquid. Replay neither advances the route nor re-fires its outputs.
            for (model, position, rotation) in trains {
                level.logic.sync_train_pose(model, (position, rotation));
            }
            for _ in level.logic.take_signals() {}
            for _ in level.logic.take_walls() {}
            for _ in level.logic.take_kills() {}
            let _ = level.logic.take_dark_styles();
            let _ = level.logic.take_changelevel();
            while level.logic.pop_break().is_some() {}
            self.replay(ch, horizon);
        }
        self.publish(ch);
    }

    /// Borrow the replay world for client-side sight and movement probes.
    pub fn level(&self) -> &Level {
        &self.level
    }
    /// Predicted feet.
    #[must_use]
    pub fn feet(&self) -> Vec3 {
        self.level.logic.eye() - self.level.walk.eye_offset()
    }

    /// Predicted camera pose (the [`Self::feet`] stance offset included).
    #[must_use]
    pub fn eye(&self) -> Vec3 {
        self.level.logic.eye()
    }

    /// Predicted velocity.
    #[must_use]
    pub fn velocity(&self) -> Vec3 {
        self.level.walk.velocity()
    }

    /// Newest applied correction, for HUD or diagnostics.
    #[must_use]
    pub fn correction(&self) -> Option<Correction> {
        self.last_correction
    }

    /// Adopt the server state produced by `ack`. The payload rides the ack
    /// exactly once; the paired view pose (a camera eye) is the fallback.
    /// `correction.applied` also gates the replay window: until a later ack
    /// says otherwise, commands run neutralized.
    fn snap(&mut self, ack: u32, correction: Option<&Correction>, view: Option<Vec3>) {
        let (motion, ground, long_jump) = match correction {
            Some(c) => {
                let motion = Movement::from_prediction(
                    c.gravity,
                    c.submerged,
                    c.drown_ticks,
                    c.velocity,
                    c.ducked,
                    c.climbing,
                    c.ladder_cooldown,
                );
                self.buttons = c.buttons;
                self.input_applied = c.applied;
                (motion, c.ground, c.long_jump)
            }
            None => self.level.walk.prediction_state(),
        };
        self.level
            .walk
            .restore_prediction(motion, ground, long_jump);
        let feet = match correction {
            Some(c) => c.feet,
            None => view.map_or_else(
                || self.level.logic.eye() - self.level.walk.eye_offset(),
                |eye| eye - self.level.walk.eye_offset(),
            ),
        };
        self.level
            .logic
            .place(feet + self.level.walk.eye_offset(), ground);
        if let Some(c) = correction {
            self.level.logic.set_yaw(c.yaw);
        }
        self.acked = ack;
        self.applied = ack;
    }

    /// Integrate every sequenced command the server has not acked yet,
    /// each exactly once — player physics only: the world already advanced
    /// this tick, and re-replaying a window after an ack must not advance
    /// it again.
    fn replay(&mut self, ch: &impl Channel, horizon: u32) {
        let base = self.applied;
        let count = horizon
            .wrapping_sub(base)
            .saturating_sub(1)
            .min(USERCMD_RING_SIZE as u32);
        for offset in 0..count {
            let sequence = base.wrapping_add(offset + 1);
            let Some(cmd) = ch.lookup(sequence) else {
                // Ring wrapped or reset: the next ack resyncs from payload.
                break;
            };
            let dt = cmd.duration_secs();
            let mut motion = CmdMotion::decode(&cmd, &mut self.buttons);
            if !self.input_applied {
                motion = motion.neutralized();
            }
            if dt > 0. {
                let level = &mut self.level;
                level.walk.settle(&mut level.logic, dt);
                level.walk.cmd_drive(&mut level.logic, &motion, dt);
            }
            // Legacy zero-duration commands carry no simulation time; only
            // their button edges join the stream.
            self.applied = sequence;
        }
    }

    /// Hand the engine the camera pose: the client eye while predicting,
    /// the acked server view while the view is scripted. The engine
    /// suppresses the pawn's replicated transform under `cl_predict`, so
    /// this must run every frame.
    fn publish(&mut self, ch: &impl Channel) {
        let pose = if self.locked {
            ch.view()
        } else {
            Some(self.eye())
        };
        if let Some(pose) = pose {
            ch.set_simorg(pose);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::path::PathBuf;

    #[test]
    fn correction_wire_roundtrips() {
        let mut base = Correction {
            applied: true,
            feet: Vec3::new(1.5, -2.25, 36.),
            velocity: Vec3::new(320., 0., -268.),
            ducked: true,
            climbing: false,
            ladder_cooldown: 0.25,
            gravity: Some(0.5),
            submerged: 0.75,
            drown_ticks: 3,
            ground: Some(7),
            long_jump: true,
            buttons: 0xdead_beef_cafe_f00d,
            yaw: -1.25,
        };
        let mut buf = [0_u8; UserCmdAckRpc::MAX_GAME_PAYLOAD];
        let n = base.encode(&mut buf);
        assert_eq!(n, Correction::WIRE);
        assert_eq!(Correction::decode(&buf[..n]), Some(base));

        base.ground = None;
        base.gravity = None;
        base.ducked = false;
        base.applied = false;
        let n = base.encode(&mut buf);
        assert_eq!(Correction::decode(&buf[..n]), Some(base));
    }

    #[test]
    fn correction_wire_rejects_garbage() {
        let value = Correction {
            applied: true,
            feet: Vec3::ONE,
            velocity: Vec3::ZERO,
            ducked: false,
            climbing: false,
            ladder_cooldown: 0.,
            gravity: None,
            submerged: 0.,
            drown_ticks: 0,
            ground: None,
            long_jump: false,
            buttons: 0,
            yaw: 0.,
        };
        let mut buf = [0_u8; UserCmdAckRpc::MAX_GAME_PAYLOAD];
        let n = value.encode(&mut buf);

        // Truncated record and wrong version both reject.
        assert_eq!(Correction::decode(&buf[..n - 1]), None);
        assert_eq!(Correction::decode(&buf[..n + 1]), None);
        buf[0] = 2;
        assert_eq!(Correction::decode(&buf[..n]), None);
        buf[0] = 1;

        // NaN position travels (bit pattern) but fails the sanity gate.
        let mut raw = value;
        raw.feet = Vec3::new(f32::NAN, 0., 0.);
        let n = raw.encode(&mut buf);
        assert_eq!(Correction::decode(&buf[..n]), None);
    }

    #[test]
    fn cmd_motion_pressed_edges_follow_the_button_stream() {
        let mut buttons = 0_u64;
        let held = UserCmd {
            buttons: BUTTON_JUMP | BUTTON_DUCK,
            yaw: 0.5,
            pitch: -0.25,
            axes: [1., -0.5, 0., 0.],
            ..UserCmd::default()
        };
        let motion = CmdMotion::decode(&held, &mut buttons);
        assert!(motion.jump_pressed && motion.jump_held && motion.duck);
        assert_eq!((motion.forward, motion.side), (1., -0.5));
        assert_eq!((motion.look, motion.pitch), (0.5, -0.25));

        // Holding the same buttons again yields no fresh edge.
        let motion = CmdMotion::decode(&held, &mut buttons);
        assert!(!motion.jump_pressed && motion.jump_held && motion.duck);

        // Release then press re-arms the edge.
        let released = UserCmd::default();
        let motion = CmdMotion::decode(&released, &mut buttons);
        assert!(!motion.jump_pressed && !motion.jump_held);
        let motion = CmdMotion::decode(&held, &mut buttons);
        assert!(motion.jump_pressed);

        // Neutralizing keeps the look angles but drops every input.
        let neutral = motion.neutralized();
        assert!(!neutral.applied);
        assert_eq!((neutral.forward, neutral.side), (0., 0.));
        assert!(!neutral.jump_pressed && !neutral.jump_held && !neutral.duck);
        assert_eq!((neutral.look, neutral.pitch), (0.5, -0.25));
    }

    #[test]
    fn frame_commands_split_long_frames_and_stay_bounded() {
        let mut splits = Vec::new();
        for blob in frame_commands(0.25, -0.5, [0., 1., 0., 0.], BUTTON_JUMP, 0.25) {
            let cmd = UserCmd::decode(&blob).expect("valid blob");
            assert_eq!(cmd.buttons, BUTTON_JUMP);
            splits.push(cmd.duration_us);
        }
        assert_eq!(splits, vec![100_000, 100_000, 50_000]);

        // Zero-length and absurdly long frames stay bounded and valid.
        assert_eq!(frame_commands(0., 0., [0.; 4], 0, 0.).count(), 0);
        let blobs: Vec<[u8; USERCMD_SIZE]> = frame_commands(0., 0., [0.; 4], 0, 5.).collect();
        assert_eq!(blobs.len(), FRAME_CMD_LIMIT);
        assert!(blobs
            .iter()
            .all(|b| UserCmd::decode(b).is_some_and(|c| c.duration_us == USERCMD_MAX_DURATION_US)));
    }

    /// Loopback harness: a server-simulated ring with lagging acks.
    struct Harness {
        ring: Vec<UserCmd>,
        payloads: Vec<[u8; Correction::WIRE]>,
        latest: u32,
        ack: u32,
        lag: u32,
        view: Option<Vec3>,
        simorg: Cell<Option<Vec3>>,
    }

    impl Harness {
        fn new(lag: u32) -> Self {
            Self {
                ring: Vec::new(),
                payloads: Vec::new(),
                latest: 0,
                ack: 0,
                lag,
                view: None,
                simorg: Cell::new(None),
            }
        }

        /// Server side: sequence one ticked command and its ack payload.
        fn serve(&mut self, cmd: UserCmd, level: &Level, buttons: u64) {
            let mut buf = [0_u8; UserCmdAckRpc::MAX_GAME_PAYLOAD];
            let n = Correction::capture(level, true, false, buttons).encode(&mut buf);
            let mut wire = [0_u8; Correction::WIRE];
            wire.copy_from_slice(&buf[..n]);
            self.ring.push(cmd);
            self.payloads.push(wire);
            self.latest += 1;
            self.ack = self.latest.saturating_sub(self.lag);
        }

        fn catch_up_acks(&mut self) {
            self.ack = self.latest;
        }
    }

    impl Channel for Harness {
        fn ack(&self) -> u32 {
            self.ack
        }

        fn horizon(&self) -> u32 {
            self.latest + 1
        }

        fn lookup(&self, sequence: u32) -> Option<UserCmd> {
            sequence
                .checked_sub(1)
                .and_then(|i| self.ring.get(i as usize))
                .copied()
        }

        fn ack_payload(&self, sequence: u32) -> Option<Correction> {
            sequence
                .checked_sub(1)
                .and_then(|i| self.payloads.get(i as usize))
                .and_then(|wire| Correction::decode(wire))
        }

        fn view(&self) -> Option<Vec3> {
            self.view
        }

        fn set_simorg(&self, pose: Vec3) {
            self.simorg.set(Some(pose));
        }
    }

    #[test]
    fn replay_swims_in_a_server_raised_pool_without_replaying_the_switch() {
        let Some(root) = std::env::var_os("GOLD_GAMEDIR") else {
            return;
        };
        let path = PathBuf::from(root).join("maps/c1a1b.bsp");
        if !path.is_file() {
            return;
        }
        let mut predictor = Predictor::load(&path).unwrap();
        let level = &mut predictor.level;
        let train = level
            .entities
            .iter()
            .find(|e| e["classname"] == "func_train" && e.get("skin").is_some_and(|s| s == "-3"))
            .unwrap();
        let model = crate::level::model(train).unwrap();
        let eye = Vec3::new(1896., -876., -320.);
        level.logic.restore_on_foot(eye, 0.);
        level.walk.reset();
        assert!(!level.walk.is_water(&level.logic, eye));
        let mut ch = Harness::new(1);
        let cmd = UserCmd {
            duration_us: 16_667,
            buttons: BUTTON_JUMP,
            ..Default::default()
        };
        ch.serve(cmd, level, BUTTON_JUMP);
        let currents: Vec<_> = level.walk.currents().collect();
        for &entity in &currents {
            predictor.set_current(entity, true);
        }
        let poses = [(model, Vec3::new(1776., -814., -707.), glam::Quat::IDENTITY)];
        predictor.tick(&ch, cmd.duration_secs(), poses);
        assert!(predictor.velocity().z > 0.);
        assert!(predictor.eye().y > eye.y);
        for entity in currents {
            predictor.set_current(entity, false);
        }
        ch.serve(cmd, &predictor.level, BUTTON_JUMP);
        predictor.tick(&ch, cmd.duration_secs(), poses);
        assert_eq!(
            predictor.eye().y,
            eye.y,
            "an inactive current must not push on replay"
        );
    }

    // Opt-in replay check against an installed campaign. No game data in Git.
    #[test]
    fn replay_tracks_the_server_through_lagging_acks_and_corrections() {
        let Some(root) = std::env::var_os("GOLD_GAMEDIR") else {
            return;
        };
        let path = PathBuf::from(root).join("maps/c0a0.bsp");
        if !path.is_file() {
            return;
        }
        let mut server = Level::load(&path, None).unwrap();
        let mut predictor = Predictor::load(&path).unwrap();
        let mut ch = Harness::new(2);
        let mut buttons = 0_u64;
        let frame = 1. / 60.;

        let server_feet = |level: &Level| level.logic.eye() - level.walk.eye_offset();
        for tick in 0..90 {
            server.step_world(frame);
            for blob in frame_commands(0., 0., [1., 0., 0., 0.], 0, frame) {
                let cmd = UserCmd::decode(&blob).unwrap();
                let motion = CmdMotion::decode(&cmd, &mut buttons);
                let dt = cmd.duration_secs();
                server.walk.settle(&mut server.logic, dt);
                server.walk.cmd_drive(&mut server.logic, &motion, dt);
                ch.serve(cmd, &server, buttons);
            }
            ch.view = Some(server.logic.eye());
            predictor.tick(&ch, frame, []);
            let error = predictor.feet().distance(server_feet(&server));
            assert!(
                error < 6.,
                "tick {tick}: predicted {:?} vs server {:?} (error {error})",
                predictor.feet(),
                server_feet(&server)
            );
        }
        // Predicted motion actually happened and stayed in sync.
        assert!(server_feet(&server).distance(predictor.feet()) < 6.);

        // A server-side teleport must ride the next ack into the client:
        // with the two-command ack lag the client predicts the old fall for
        // up to two ticks, then the payload snaps it onto the server, which
        // is settling back down from the teleport height.
        let start = server.logic.eye();
        server
            .logic
            .restore_on_foot(start + Vec3::new(0., 0., 128.), server.logic.yaw());
        server.walk.reset();
        let teleport_sequence = ch.latest + 1;
        for tick in 0..6 {
            server.step_world(frame);
            for blob in frame_commands(0., 0., [0., 0., 0., 0.], 0, frame) {
                let cmd = UserCmd::decode(&blob).unwrap();
                let motion = CmdMotion::decode(&cmd, &mut buttons);
                let dt = cmd.duration_secs();
                server.walk.settle(&mut server.logic, dt);
                server.walk.cmd_drive(&mut server.logic, &motion, dt);
                ch.serve(cmd, &server, buttons);
            }
            ch.view = Some(server.logic.eye());
            predictor.tick(&ch, frame, []);
            let error = predictor.feet().distance(server_feet(&server));
            if ch.ack < teleport_sequence {
                assert!(
                    error > 100.,
                    "unacknowledged teleport leaked into prediction"
                );
            } else {
                assert!(error < 6., "teleport tick {tick}: error {error}");
            }
        }
        // The lagged ack has reached the teleport sequence, and a catch-up
        // tick leaves the predictor holding exactly the acked state — the
        // server above the teleport origin, settling toward it again.
        assert!(ch.ack >= teleport_sequence);
        ch.catch_up_acks();
        predictor.tick(&ch, frame, []);
        assert!(
            predictor.eye().distance(server.logic.eye()) < 0.5,
            "post-ack parity: {:?} vs {:?}",
            predictor.eye(),
            server.logic.eye()
        );
        assert!(server.logic.eye().z > start.z, "teleport never applied");

        // Scripted view: no local physics, the acked view pose relays.
        predictor.set_view_locked(true);
        ch.ack = ch.latest;
        ch.view = Some(Vec3::new(11., 22., 33.));
        predictor.tick(&ch, frame, []);
        assert_eq!(ch.simorg.get(), Some(Vec3::new(11., 22., 33.)));
        predictor.set_view_locked(false);
        // The unlock resync replays the window against a world that did not
        // advance once per replayed command — it must stay bounded.
        predictor.tick(&ch, frame, []);
        assert!(predictor.feet().distance(server_feet(&server)) < 6.);
    }
}
