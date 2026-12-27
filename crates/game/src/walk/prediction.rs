//! Prediction bridge for [`Walk`]: portable state snapshots, the wire
//! mapping for corrections, and the single timed-command entry into
//! `drive`, shared by the server tick and the client replay so button
//! semantics cannot drift between the two.

use super::{Movement, Walk};
use crate::logic::Logic;
use crate::prediction::CmdMotion;
use glam::Vec3;

impl Movement {
    /// Assemble portable state from a correction's wire parts; the struct
    /// fields stay private to the walk module.
    #[allow(clippy::too_many_arguments)]
    pub fn from_prediction(
        gravity: Option<f32>,
        submerged: f32,
        drown_ticks: u8,
        velocity: Vec3,
        ducked: bool,
        climbing: bool,
        ladder_cooldown: f32,
    ) -> Self {
        Self {
            gravity,
            submerged,
            drown_ticks,
            velocity,
            ducked,
            climbing,
            ladder_cooldown,
        }
    }

    /// Split portable state into wire parts for a correction.
    pub fn prediction_parts(&self) -> (Option<f32>, f32, u8, Vec3, bool, bool, f32) {
        (
            self.gravity,
            self.submerged,
            self.drown_ticks,
            self.velocity,
            self.ducked,
            self.climbing,
            self.ladder_cooldown,
        )
    }
}

impl Walk {
    /// Portable prediction state: motion, supporting brush (model numbers
    /// of the loaded BSP) and the long-jump module flag.
    pub fn prediction_state(&self) -> (Movement, Option<u32>, bool) {
        (self.motion, self.ground, self.long_jump)
    }

    /// Adopt a correction without the reset semantics of
    /// [`Walk::restore_movement`]: the supporting brush and long-jump flag
    /// survive, ladder and water state ride inside `motion`.
    pub fn restore_prediction(&mut self, motion: Movement, ground: Option<u32>, long_jump: bool) {
        self.motion = motion;
        self.ground = ground;
        self.long_jump = long_jump;
        self.support = None;
        self.impact = None;
        self.environment.reset();
    }

    /// Velocity from the latest settle or correction.
    pub fn velocity(&self) -> Vec3 {
        self.motion.velocity
    }

    /// One timed command's input-driven physics: stance, jump (with the
    /// swim hold), acceleration and the wall slide. Vertical motion and
    /// support carrying happen in `settle`, which the caller runs first.
    ///
    /// This is the only place prediction calls `drive`; the server tick
    /// and the client replay both go through it.
    pub fn cmd_drive(&mut self, logic: &mut Logic, motion: &CmdMotion, dt: f32) {
        let (forward, side, jump, duck, slow) = if motion.applied {
            (
                motion.forward,
                motion.side,
                motion.jump_pressed || (self.swimming() && motion.jump_held),
                motion.duck,
                motion.slow,
            )
        } else {
            (0., 0., false, false, false)
        };
        self.drive(
            logic,
            forward,
            side,
            motion.look,
            motion.pitch,
            jump,
            duck,
            slow,
            dt,
        );
    }
}
