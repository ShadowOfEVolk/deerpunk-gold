//! Server movement in GoldSrc units. Hulls 1 and 3 trace standing and ducked centres.
use crate::{
    level::{model, origin},
    logic::{flags, Logic},
};
use glam::{Quat, Vec3};
use gold_bsp_common::{EntityKv, PlayerHulls};
use std::collections::HashMap;
mod environment;
mod prediction;
use environment::Environment;

pub const EYE: Vec3 = Vec3::new(0., 0., 28.);
pub const HALF: Vec3 = Vec3::new(16., 16., 36.);
const STEP: f32 = 18.;
const SKIN: f32 = 0.03125;
const LADDER_MOVE: f32 = 160.;
const WALK_SPEED: f32 = 120.;
const RUN_SPEED: f32 = 320.;
const DUCK_HALF: Vec3 = Vec3::new(16., 16., 18.);
const DUCK_EYE: Vec3 = Vec3::new(0., 0., 12.);
const FRICTION: f32 = 4.;
const STOP_SPEED: f32 = 100.;
const ACCEL: f32 = 10.;
const AIR_CAP: f32 = 30.;
const GRAVITY: f32 = 800.;
const JUMP: f32 = 268.;
const LADDER_COOLDOWN: f32 = 0.25;
const LADDER_SPEED: f32 = 0.9;
const CRATE_DROP: f32 = 24.;
// Allow small lips at the join between a moving platform and the floor.
// The downward support probe re-seats the crate after the horizontal sweep.
const CRATE_STEP: f32 = 2.;

type Pose = (Vec3, Quat);

/// Ground contact measured before the mover advances.
#[derive(Clone, Copy)]
struct Support {
    model: u32,
    pose: Pose,
}

impl Support {
    fn carry(self, logic: &Logic, p: Vec3) -> Vec3 {
        let Some((pos, q)) = logic.pose(self.model) else {
            return p;
        };
        pos + q * (self.pose.1.inverse() * (p - self.pose.0))
    }
}

struct Brush {
    index: u32,
    origin: Vec3,
    lo: Vec3, // raw model-space bounds at the entity pivot
    hi: Vec3,
    min: Vec3, // lo/hi expanded by the hull for centre sweeps
    max: Vec3,
}

struct Crate {
    model: u32,
    offset: Vec3,
    half: Vec3,
    support: Option<Support>,
    drop: f32,
}

impl Crate {
    fn center(&self, logic: &Logic) -> Vec3 {
        logic
            .pose(self.model)
            .map_or(self.offset, |(p, _)| p + self.offset)
    }
}

/// Nearest solid contact in world space; model zero is worldspawn.
#[derive(Clone, Copy)]
pub struct Hit {
    pub model: u32,
    pub end: Vec3,
    pub normal: Vec3,
    pub fraction: f32,
}

/// Portable state; support model numbers belong to the current BSP only.
#[derive(Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct Movement {
    gravity: Option<f32>,
    submerged: f32,
    drown_ticks: u8,
    velocity: Vec3,
    ducked: bool,
    climbing: bool,
    ladder_cooldown: f32,
}

impl Movement {
    fn accelerate(&mut self, wish: Vec3, grounded: bool, friction: f32, dt: f32) {
        let mut v = self.velocity.with_z(0.);
        if grounded {
            let speed = v.length();
            if speed > 0. {
                let loss = FRICTION * friction * speed.max(STOP_SPEED) * dt;
                v *= (1. - loss / speed).max(0.);
            }
        }
        let speed = wish.length();
        if speed > 0. {
            let dir = wish / speed;
            let cap = if grounded { speed } else { speed.min(AIR_CAP) };
            let gain = (cap - v.dot(dir)).clamp(0., ACCEL * speed * dt);
            v += dir * gain;
        }
        self.velocity = v.with_z(self.velocity.z);
    }
}

#[derive(Clone, Copy)]
enum Hull {
    Point,
    Standing,
    Duck,
}

/// Per-pawn physics between commands. Collision geometry, crates and the
/// volume index stay in the single map-owned `Walk`.
#[derive(Default)]
pub struct PawnMotion {
    motion: Movement,
    ground: Option<u32>,
    impact: Option<(u32, f32)>,
    support: Option<Support>,
    long_jump: bool,
}

pub struct Walk {
    hulls: PlayerHulls,
    environment: Environment,
    long_jump: bool,
    brushes: Vec<Brush>,
    monster_clips: Vec<(usize, u32, Vec3)>,
    ladders: Vec<(Vec3, Vec3)>, // world-space climb volumes
    crates: Vec<Crate>,
    support: Option<Support>,
    ground: Option<u32>,
    motion: Movement,
    impact: Option<(u32, f32)>,
}

fn world_box(pos: Vec3, q: Quat, lo: Vec3, hi: Vec3) -> (Vec3, Vec3) {
    if q == Quat::IDENTITY {
        return (pos + lo, pos + hi);
    }
    let center = pos + q * ((hi + lo) * 0.5);
    let half = glam::Mat3::from_quat(q).abs() * ((hi - lo) * 0.5);
    (center - half, center + half)
}

/// Entry fraction of `start + dir * t` against an axis-aligned box, if the
/// segment reaches it. Starting inside allows escaping through the far face.
fn sweep_box(start: Vec3, dir: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let mut enter = 0.0_f32;
    let mut exit = f32::INFINITY;
    let mut inside = true;
    for a in 0..3 {
        let (s, d, lo, hi) = (start[a], dir[a], min[a], max[a]);
        if s < lo || s > hi {
            inside = false;
        }
        if d.abs() < 1e-9 {
            if s < lo || s > hi {
                return None;
            }
            continue;
        }
        let (mut t0, mut t1) = ((lo - s) / d, (hi - s) / d);
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        enter = enter.max(t0);
        exit = exit.min(t1);
    }
    if inside {
        // Embedded: only movement that leaves the box is allowed.
        let exit = exit.min(1.);
        (exit > 0.).then_some(exit)
    } else {
        (enter <= exit && enter <= 1.).then_some(enter.max(0.))
    }
}

impl Walk {
    pub fn new(
        hulls: PlayerHulls,
        entities: &[EntityKv],
        bounds: &HashMap<u32, (Vec3, Vec3)>,
    ) -> Self {
        let brushes = entities
            .iter()
            .filter_map(|e| {
                let index = model(e)?;
                let class = e.get("classname")?.as_str();
                if !matches!(
                    class,
                    "func_wall"
                        | "func_wall_toggle"
                        | "func_breakable"
                        | "func_pushable"
                        | "func_train"
                        | "func_tracktrain"
                        | "func_trackautochange"
                        | "func_trackchange"
                        | "func_guntarget"
                        | "func_pendulum"
                        | "func_tank"
                        | "func_tanklaser"
                        | "func_tankrocket"
                        | "func_tankmortar"
                        | "func_door"
                        | "func_door_rotating"
                        | "func_button"
                        | "func_rot_button"
                        | "momentary_rot_button"
                        | "momentary_door"
                        | "func_rotating"
                        | "func_plat"
                        | "func_platrot"
                        | "func_conveyor"
                ) || (class == "func_conveyor" && flags(e) & 2 != 0)
                    || (class == "func_pendulum" && flags(e) & 8 != 0)
                    || (class == "func_train"
                        && (flags(e) & 8 != 0 || environment::liquid_train(e)))
                {
                    return None;
                }
                let &(lo, hi) = bounds.get(&index)?;
                Some(Brush {
                    index,
                    origin: origin(e),
                    lo,
                    hi,
                    min: lo - HALF,
                    max: hi + HALF,
                })
            })
            .collect();
        let ladders = entities
            .iter()
            .filter_map(|e| {
                if e.get("classname")?.as_str() != "func_ladder" {
                    return None;
                }
                let &(lo, hi) = bounds.get(&model(e)?)?;
                let pos = origin(e);
                Some((pos + lo, pos + hi))
            })
            .collect();
        let crates = entities
            .iter()
            .filter_map(|e| {
                if e.get("classname")?.as_str() != "func_pushable" {
                    return None;
                }
                let index = model(e)?;
                let &(lo, hi) = bounds.get(&index)?;
                Some(Crate {
                    model: index,
                    offset: (hi + lo) * 0.5,
                    half: (hi - lo) * 0.5,
                    support: None,
                    drop: 0.,
                })
            })
            .collect();
        Self {
            hulls,
            environment: Environment::load(entities, bounds),
            monster_clips: entities
                .iter()
                .enumerate()
                .filter_map(|(i, e)| {
                    if e.get("classname")? != "func_monsterclip" {
                        return None;
                    }
                    Some((i, model(e)?, origin(e)))
                })
                .collect(),
            long_jump: false,
            brushes,
            ladders,
            crates,
            support: None,
            ground: None,
            motion: Movement::default(),
            impact: None,
        }
    }

    fn trace(&self, logic: &Logic, start: Vec3, delta: Vec3, ignore: Option<u32>) -> Option<Hit> {
        self.sweep(Hull::Standing, logic, start, delta, ignore)
    }

    fn player_trace(
        &self,
        logic: &Logic,
        start: Vec3,
        delta: Vec3,
        ignore: Option<u32>,
    ) -> Option<Hit> {
        let hull = if self.motion.ducked {
            Hull::Duck
        } else {
            Hull::Standing
        };
        self.sweep(hull, logic, start, delta, ignore)
    }

    /// Unexpanded, model-local bounds of a solid submodel.
    pub fn brush_bounds(&self, model: u32) -> Option<(Vec3, Vec3)> {
        self.brushes
            .iter()
            .find(|b| b.index == model)
            .map(|b| (b.lo, b.hi))
    }

    /// Find open space beyond one solid world layer. Reverse tracing from
    /// the first open sample recovers the actual back face of a thin wall.
    pub fn world_exit(&self, entry: Vec3, dir: Vec3, depth: f32) -> Option<Vec3> {
        for step in 1..=depth.ceil() as u32 {
            let at = entry + dir * (step as f32).min(depth);
            if self.hulls.point_contents(0, at.to_array())? == -2 {
                continue;
            }
            let back = self
                .hulls
                .trace_point(0, at.to_array(), (entry - at).to_array())?;
            return Some(at.lerp(entry, back.fraction) + dir * SKIN);
        }
        None
    }

    pub fn add_velocity(&mut self, impulse: Vec3) {
        self.motion.velocity += impulse;
    }

    /// Point ray against worldspawn and the current poses of solid submodels.
    pub fn ray(&self, logic: &Logic, start: Vec3, delta: Vec3) -> Option<Hit> {
        self.sweep(Hull::Point, logic, start, delta, None)
    }

    fn sweep(
        &self,
        hull: Hull,
        logic: &Logic,
        start: Vec3,
        delta: Vec3,
        ignore: Option<u32>,
    ) -> Option<Hit> {
        let mut closest = None;
        let mut limit = 1.;
        let mut test = |model, local: Vec3, dir: Vec3, rotation: Quat| {
            if ignore == Some(model) {
                return;
            }
            let trace = match hull {
                Hull::Point => PlayerHulls::trace_point,
                Hull::Standing => PlayerHulls::trace,
                Hull::Duck => PlayerHulls::trace_duck,
            };
            if let Some(hit) = trace(&self.hulls, model, local.to_array(), dir.to_array()) {
                if hit.fraction <= limit {
                    limit = hit.fraction;
                    let normal = rotation * Vec3::from_array(hit.normal);
                    closest = Some(Hit {
                        model,
                        normal,
                        fraction: limit,
                        end: start + delta * limit + normal * SKIN,
                    });
                }
            }
        };
        test(0, start, delta, Quat::IDENTITY);
        for brush in &self.brushes {
            if ignore == Some(brush.index) || !logic.solid(brush.index) {
                continue;
            }
            let (pos, q) = logic
                .pose(brush.index)
                .unwrap_or((brush.origin, Quat::IDENTITY));
            let local = q.inverse() * (start - pos);
            let dir = q.inverse() * delta;
            let end = local + dir;
            if local.min(end).cmple(brush.max).all() && local.max(end).cmpge(brush.min).all() {
                test(brush.index, local, dir, q);
            }
        }
        closest
    }

    fn floor(&self, logic: &Logic, start: Vec3, depth: f32) -> Option<Hit> {
        self.trace(logic, start, Vec3::NEG_Z * depth, None)
            .filter(|h| h.normal.z >= 0.7)
    }

    /// Ground a standing, foot-origin actor without altering the player's support.
    pub fn floor_below(&self, logic: &Logic, feet: Vec3, depth: f32) -> Option<Vec3> {
        let offset = Vec3::Z * HALF.z;
        self.floor(logic, feet + offset + Vec3::Z, depth + 1.)
            .map(|hit| hit.end - offset)
    }

    pub fn is_water(&self, logic: &Logic, at: Vec3) -> bool {
        self.environment.in_water(&self.hulls, logic, at)
    }

    /// Monster-only barriers do not affect sight, bullets or player traces.
    pub fn monster_blocked(&self, logic: &Logic, start: Vec3, delta: Vec3) -> bool {
        self.monster_clips.iter().any(|&(entity, id, at)| {
            logic.volume_active(entity)
                && self
                    .hulls
                    .trace(id, (start - at).to_array(), delta.to_array())
                    .is_some()
        })
    }

    pub fn npc_trace(&self, logic: &Logic, start: Vec3, delta: Vec3) -> Option<Hit> {
        let mut best = self.trace(logic, start, delta, None);
        for &(entity, id, at) in &self.monster_clips {
            if !logic.volume_active(entity) {
                continue;
            }
            if let Some(hit) = self
                .hulls
                .trace(id, (start - at).to_array(), delta.to_array())
            {
                if hit.fraction <= best.map_or(1., |h| h.fraction) {
                    let normal = Vec3::from_array(hit.normal);
                    best = Some(Hit {
                        model: id,
                        end: start + delta * hit.fraction + normal * SKIN,
                        normal,
                        fraction: hit.fraction,
                    });
                }
            }
        }
        best
    }

    /// Try a grounded move without borrowing the player's velocity or support.
    /// Refuse walls, steep slopes and drops larger than one step.
    pub fn npc_step(&self, logic: &Logic, feet: Vec3, delta: Vec3) -> Option<Vec3> {
        let offset = Vec3::Z * HALF.z;
        let start = feet + offset;
        let delta = delta.with_z(0.);
        if self.monster_blocked(logic, start, delta) {
            return None;
        }
        let rise = if self.trace(logic, start, delta, None).is_some() {
            let up = Vec3::Z * STEP;
            if self.trace(logic, start, up, None).is_some()
                || self.trace(logic, start + up, delta, None).is_some()
            {
                return None;
            }
            up
        } else {
            Vec3::ZERO
        };
        self.floor(logic, start + rise + delta, rise.z + STEP + SKIN)
            .map(|hit| hit.end - offset)
    }

    pub fn set_long_jump(&mut self, enabled: bool) {
        self.long_jump = enabled;
    }

    pub fn swimming(&self) -> bool {
        self.environment.swimming
    }

    pub fn take_water_damage(&mut self) -> i32 {
        std::mem::take(&mut self.environment.damage)
    }

    pub fn movement(&self) -> Movement {
        self.motion
    }
    pub fn restore_movement(&mut self, motion: Movement) {
        self.motion = motion;
        self.environment.reset();
        self.ground = None;
        self.support = None;
        self.impact = None;
    }
    pub fn half(&self) -> Vec3 {
        if self.motion.ducked {
            DUCK_HALF
        } else {
            HALF
        }
    }
    pub fn eye_offset(&self) -> Vec3 {
        if self.motion.ducked {
            DUCK_EYE
        } else {
            EYE
        }
    }
    pub fn ground(&self) -> Option<u32> {
        self.ground
    }
    /// Strongest approach speed into a surface during the previous tick.
    pub fn last_impact(&self) -> Option<(u32, f32)> {
        self.impact
    }

    fn record_hit(&mut self, hit: Hit, velocity: Vec3) {
        let speed = -velocity.dot(hit.normal);
        if speed > self.impact.map_or(0., |(_, s)| s) {
            self.impact = Some((hit.model, speed));
        }
    }

    fn player_floor(&self, logic: &Logic, start: Vec3, depth: f32) -> Option<Hit> {
        self.player_trace(logic, start, Vec3::NEG_Z * depth, None)
            .filter(|h| h.normal.z >= 0.7)
    }

    pub fn snap_to_floor(&mut self, logic: &mut Logic) {
        if self.motion.velocity.z != 0.
            || self.motion.climbing
            || self
                .environment
                .in_water(&self.hulls, logic, logic.eye() - self.eye_offset())
        {
            return;
        }
        let eye = self.eye_offset();
        if let Some(hit) = self.player_floor(logic, logic.eye() - eye, self.half().z) {
            self.ground = Some(hit.model);
            logic.place(hit.end + eye, self.ground);
        }
    }

    fn change_stance(&mut self, logic: &mut Logic, duck: bool) {
        if duck == self.motion.ducked {
            return;
        }
        let mut center = logic.eye() - self.eye_offset();
        if self.ground.is_some() {
            center.z += if duck {
                DUCK_HALF.z - HALF.z
            } else {
                HALF.z - DUCK_HALF.z
            };
        }
        let hull = if duck { Hull::Duck } else { Hull::Standing };
        if self.sweep(hull, logic, center, Vec3::ZERO, None).is_none() {
            self.motion.ducked = duck;
            logic.place(center + self.eye_offset(), self.ground);
        }
    }

    /// Exchange the active pawn without resetting moving-platform contacts.
    /// Call between command batches, after draining water damage.
    pub fn swap_pawn(&mut self, pawn: &mut PawnMotion) {
        use std::mem::swap;
        swap(&mut self.motion, &mut pawn.motion);
        swap(&mut self.ground, &mut pawn.ground);
        swap(&mut self.impact, &mut pawn.impact);
        swap(&mut self.support, &mut pawn.support);
        swap(&mut self.long_jump, &mut pawn.long_jump);
        self.environment.reset();
    }

    pub fn before_step(&mut self, logic: &Logic) {
        self.before_player(logic);
        self.before_crates(logic);
    }

    pub(crate) fn before_player(&mut self, logic: &Logic) {
        self.impact = None;
        let support = |model| logic.pose(model).map(|pose| Support { model, pose });
        // Tracktrain riders already move in local space in Logic::eye.
        self.support = if logic.train_origin().is_none() {
            self.ground.and_then(support).filter(|s| {
                // Hull 1 extends 16 units past a brush. A fringe contact
                // (e.g. toes on a door sill) supports weight, but should
                // not drag the player sideways as the door slides away.
                let (p, q) = s.pose;
                let feet = (q.inverse() * (logic.eye() - self.eye_offset() - p)).truncate();
                self.brushes
                    .iter()
                    .find(|b| b.index == s.model)
                    .is_some_and(|b| {
                        feet.cmpge(b.lo.truncate()).all() && feet.cmple(b.hi.truncate()).all()
                    })
            })
        } else {
            None
        };
    }

    pub(crate) fn before_crates(&mut self, logic: &Logic) {
        let support = |model| logic.pose(model).map(|pose| Support { model, pose });
        self.crates
            .sort_unstable_by(|a, b| a.center(logic).z.total_cmp(&b.center(logic).z));
        for i in 0..self.crates.len() {
            let c = &self.crates[i];
            if !logic.solid(c.model) {
                continue;
            }
            // Probe with the player's feet aligned to the bottom of the box.
            // Never let the crate's own hull intercept the probe.
            let start = c.center(logic) + Vec3::Z * (HALF.z - c.half.z + CRATE_STEP);
            let hit = self.trace(
                logic,
                start,
                Vec3::NEG_Z * (CRATE_STEP + CRATE_DROP),
                Some(c.model),
            );
            let c = &mut self.crates[i];
            c.support = None;
            c.drop = 0.;
            match hit {
                Some(hit) if hit.normal.z >= 0.7 => {
                    c.drop = start.z - CRATE_STEP - hit.end.z;
                    c.support = support(hit.model);
                }
                None => c.drop = CRATE_DROP,
                _ => {}
            }
        }
    }

    pub fn settle(&mut self, logic: &mut Logic, dt: f32) {
        // A server frame can consume several commands. Carry each crate once.
        for c in &mut self.crates {
            if !logic.solid(c.model) {
                continue;
            }
            let center = c.center(logic);
            let dest = c.support.take().map_or(center, |s| s.carry(logic, center));
            let delta = dest - center - Vec3::Z * std::mem::take(&mut c.drop);
            if delta.length_squared() > 1e-6 {
                logic.shift_pushable(c.model, delta);
            }
        }
        let eye = self.eye_offset();
        let mut center = logic.eye() - eye;
        if let Some(support) = self.support.take().filter(|s| logic.solid(s.model)) {
            let dest = support.carry(logic, center);
            if dest != center {
                // A sliding sill can carry a passenger into the door jamb.
                // Sweep against the surroundings, not the supporting brush.
                center = self
                    .player_trace(logic, center, dest - center, Some(support.model))
                    .map_or(dest, |hit| hit.end);
                logic.place(center + eye, self.ground);
            }
        }
        // A world-only tick carries supports but must not probe down onto
        // the floor before the first timed sample of a jump moves us up.
        if dt <= 0. {
            return;
        }
        let half = self.half();
        self.environment.sample(
            &self.hulls,
            logic,
            &mut self.motion,
            center,
            half,
            self.ground,
            dt,
        );
        let velocity = self.motion.velocity;
        let gravity = if self.environment.swimming {
            0.
        } else {
            GRAVITY * self.motion.gravity.unwrap_or(1.)
        };
        let dz = if self.motion.climbing {
            0.
        } else {
            (velocity.z + self.environment.base.z - gravity * dt * 0.5) * dt
        };
        let delta = Vec3::Z * if dz > 0. { dz } else { dz.min(-0.25) };
        let mut ground = None;
        if let Some(hit) = self.player_trace(logic, center, delta, None) {
            self.record_hit(hit, velocity);
            self.motion.velocity.z = 0.;
            if hit.normal.z >= 0.7 {
                ground = Some(hit.model);
            }
            if (hit.end - center).length_squared() > 1e-6 {
                center = hit.end;
            }
        } else {
            center.z += dz;
            if !self.motion.climbing {
                self.motion.velocity.z = (velocity.z - gravity * dt).max(-2000.);
            }
        }
        if ground != self.ground || (center + eye - logic.eye()).length_squared() > 1e-6 {
            logic.place(center + eye, ground);
        }
        self.ground = ground;
    }

    fn ladder_at(&self, center: Vec3) -> Option<(Vec3, Vec3)> {
        let side = Vec3::new(HALF.x, HALF.y, 0.);
        self.ladders.iter().copied().find(|&(lo, hi)| {
            center.cmpge(lo - side - Vec3::Z * 4.).all()
                && center
                    .cmple(hi + side + Vec3::Z * (self.half().z + 16.))
                    .all()
        })
    }

    /// Player input for one tick. `look` is a yaw delta relative to
    /// `logic.yaw`; `pitch` is absolute, positive up. Gravity, movers and
    /// crates have already settled. Forward engages a ladder and pitch climbs
    /// it; jump leaves the ground or hops off the ladder; walking into a
    /// crate shoves it along.
    pub fn drive(
        &mut self,
        logic: &mut Logic,
        forward: f32,
        side: f32,
        look: f32,
        pitch: f32,
        jump: bool,
        duck: bool,
        slow: bool,
        dt: f32,
    ) {
        let dt = dt.max(0.);
        self.motion.ladder_cooldown = (self.motion.ladder_cooldown - dt).max(0.);
        if !(forward.is_finite() && side.is_finite() && look.is_finite() && pitch.is_finite()) {
            return;
        }
        self.change_stance(logic, duck);
        let eye = self.eye_offset();
        let yaw = logic.yaw() + look;
        let center = logic.eye() - eye;
        let wish = Quat::from_rotation_z(yaw) * Vec3::new(forward, -side, 0.).clamp_length_max(1.);
        let speed = if slow { WALK_SPEED } else { RUN_SPEED };
        let ladder_speed = speed.min(LADDER_MOVE);
        let ladder = (self.motion.ladder_cooldown <= 0.
            && (self.motion.climbing || (forward != 0. && pitch.abs() >= 0.2)))
            .then(|| self.ladder_at(center))
            .flatten();
        if jump && ladder.is_some() {
            self.motion.velocity = -Vec3::new(yaw.cos(), yaw.sin(), 0.) * 120. + Vec3::Z * JUMP;
            self.motion.ladder_cooldown = LADDER_COOLDOWN;
            self.ground = None;
            logic.place(logic.eye(), None);
        } else if let Some((lo, hi)) = ladder {
            let feet = center.z - self.half().z;
            if feet >= lo.z - 4. && (pitch.abs() >= 0.2 || wish == Vec3::ZERO) {
                self.motion.velocity = Vec3::ZERO;
                let delta = if feet > hi.z && pitch * forward > 0. {
                    wish * (ladder_speed * dt)
                } else {
                    Vec3::Z
                        * (ladder_speed * forward * pitch.clamp(-LADDER_SPEED, LADDER_SPEED) * dt)
                };
                let dest = self
                    .player_trace(logic, center, delta, None)
                    .map_or(center + delta, |h| h.end);
                let floor = self.player_floor(logic, dest, 0.25);
                self.ground = floor.map(|h| h.model);
                self.motion.climbing = floor.is_none();
                logic.place(floor.map_or(dest, |h| h.end) + eye, self.ground);
                return;
            }
            // A horizontal dismount starts from the ladder, not free fall.
            // Give the player walking speed to clear the gap to the landing.
            if self.motion.climbing {
                self.motion.velocity = wish * ladder_speed;
                self.motion.ladder_cooldown = LADDER_COOLDOWN;
            }
        } else if self.environment.swimming {
            let (sin, cos) = pitch.sin_cos();
            let mut swim =
                Quat::from_rotation_z(yaw) * Vec3::new(forward * cos, -side, forward * sin);
            if jump {
                swim.z = 1.;
            } else if duck {
                swim.z = -1.;
            }
            self.motion
                .swim(swim.clamp_length_max(1.) * (speed / RUN_SPEED), dt);
            if swim.z > 0. && self.motion.velocity.z > 0. && wish != Vec3::ZERO {
                self.water_exit(logic, center, wish);
            }
            self.ground = None;
            logic.place(logic.eye(), None);
        } else if jump && self.ground.take().is_some() {
            if self.long_jump
                && self.motion.ducked
                && forward > 0.
                && self.motion.velocity.truncate().length_squared() > 50. * 50.
            {
                self.motion.velocity = Vec3::new(yaw.cos() * 560., yaw.sin() * 560., 299.);
            } else {
                self.motion.velocity.z = JUMP;
            }
            logic.place(logic.eye(), None);
        }
        self.motion.climbing = false;
        let speed = if self.motion.ducked {
            speed / 3.
        } else {
            speed
        };
        if !self.environment.swimming {
            self.motion.accelerate(
                wish * speed,
                self.ground.is_some(),
                self.environment.friction,
                dt,
            );
        }
        let base = self.environment.base.with_z(0.);
        if (self.motion.velocity + base).truncate().length_squared() < 1e-6 {
            return;
        }
        let dest = self.slide(logic, center, base, dt);
        let floor = if self.motion.velocity.z > 0. || self.environment.swimming {
            None
        } else {
            self.player_floor(
                logic,
                dest,
                if self.ground.is_some() {
                    STEP + 0.25
                } else {
                    0.25
                },
            )
        };
        self.ground = floor.map(|h| h.model);
        if floor.is_some() {
            self.motion.velocity.z = 0.;
        }
        logic.place(floor.map_or(dest, |h| h.end) + eye, self.ground);
    }

    pub fn advance(&mut self, logic: &mut Logic, forward: f32, side: f32, look: f32, dt: f32) {
        self.drive(
            logic,
            forward,
            side,
            look,
            0.,
            false,
            self.motion.ducked,
            false,
            dt,
        );
    }

    /// Kick up onto a low bank only if the hull can clear the lip and land.
    /// An open shaft with a narrow rim needs more lift than a swim stroke;
    /// a wall, submerged ceiling or deep water must not grant a jump.
    fn water_exit(&mut self, logic: &Logic, center: Vec3, wish: Vec3) {
        if self.is_water(logic, logic.eye()) {
            return;
        }
        let across = wish.normalize() * (HALF.x + STEP);
        let up = Vec3::Z * (self.half().z + STEP);
        if self.player_trace(logic, center, across, None).is_none()
            || self.player_trace(logic, center, up, None).is_some()
            || self
                .player_trace(logic, center + up, across, None)
                .is_some()
        {
            return;
        }
        let Some(landing) = self.player_floor(logic, center + up + across, up.z) else {
            return;
        };
        let height = landing.end.z - center.z;
        let gravity = GRAVITY * self.motion.gravity.unwrap_or(1.);
        if height > 0. && gravity > 0. {
            let kick = (2. * gravity * (height + 4.)).sqrt();
            self.motion.velocity.z = self.motion.velocity.z.max(kick);
        }
    }

    fn slide(
        &mut self,
        logic: &mut Logic,
        mut center: Vec3,
        base: Vec3,
        mut remaining: f32,
    ) -> Vec3 {
        let original = self.motion.velocity.with_z(0.) + base;
        let mut velocity = original;
        let mut planes = [Vec3::ZERO; 4];
        let mut contacts = 0;
        for bump in 0..planes.len() {
            let delta = velocity * remaining;
            let mut contact = self.player_trace(logic, center, delta, None);
            if let Some(hit) = contact {
                if hit.normal != Vec3::ZERO
                    && hit.normal.z.abs() < 0.7
                    && self.crates.iter().any(|c| c.model == hit.model)
                {
                    let want = (center + delta - hit.end).with_z(0.);
                    if self.push_crate(logic, hit.model, want, 3).length_squared() > 1e-6 {
                        contact = self.player_trace(logic, center, delta, None);
                    }
                }
            }
            let Some(hit) = contact else {
                center += delta;
                break;
            };
            if hit.normal == Vec3::ZERO {
                velocity = Vec3::ZERO;
                break;
            }
            if self.ground.is_some() && hit.normal.z < 0.7 {
                let up = Vec3::Z * STEP;
                let raised = self
                    .player_trace(logic, center, up, None)
                    .map_or(center + up, |h| h.end);
                if self.player_trace(logic, raised, delta, None).is_none() {
                    if let Some(step) = self.player_floor(logic, raised + delta, STEP + 0.25) {
                        center = step.end;
                        break;
                    }
                }
            }
            self.record_hit(hit, velocity);
            center = hit.end;
            remaining *= 1. - hit.fraction;
            planes[bump] = hit.normal;
            contacts = bump + 1;
            velocity = clip_velocity(original, &planes[..contacts]);
            if velocity.dot(original) <= 0. || velocity.length_squared() < 1e-6 {
                velocity = Vec3::ZERO;
                break;
            }
        }
        // A belt pushes against a wall without storing an equal reverse impulse.
        if base == Vec3::ZERO || velocity == Vec3::ZERO && contacts == 0 {
            self.motion.velocity = velocity.with_z(self.motion.velocity.z);
        } else if contacts > 0 {
            self.motion.velocity =
                clip_velocity(self.motion.velocity.with_z(0.), &planes[..contacts])
                    .with_z(self.motion.velocity.z);
        }
        center
    }

    /// Push a crate horizontally. Blocked by world walls (hull sweep, floor
    /// and ceiling contacts do not count) and by other solid brushes swept as
    /// raw boxes; crates in the way are pushed first. Axis-split so crates
    /// slide along obstacles.
    fn push_crate(&self, logic: &mut Logic, model: u32, want: Vec3, depth: usize) -> Vec3 {
        let Some(i) = self.crates.iter().position(|c| c.model == model) else {
            return Vec3::ZERO;
        };
        let half = self.crates[i].half;
        let mut total = Vec3::ZERO;
        for axis in [Vec3::X, Vec3::Y] {
            let dir = axis * axis.dot(want);
            if dir.length_squared() < 1e-8 {
                continue;
            }
            let center = self.crates[i].center(logic);
            let mut hit = self.crate_blocker(logic, model, center, dir, half);
            if let Some((blocker, f)) = hit {
                if depth > 0 && self.crates.iter().any(|c| c.model == blocker) {
                    self.push_crate(logic, blocker, dir * (1. - f), depth - 1);
                    hit = self.crate_blocker(logic, model, center, dir, half);
                }
            }
            let moved = hit.map_or(dir, |(_, f)| {
                dir.normalize() * (dir.length() * f - SKIN).max(0.)
            });
            if moved.length_squared() > 1e-6 {
                logic.shift_pushable(model, moved);
                total += moved;
            }
        }
        total
    }

    /// Nearest solid obstruction (model, fraction) in a crate's path. World
    /// walls use the lifted hull so the floor the crate rests on never blocks
    /// its own push; brushes are swept with the crate's footprint and no
    /// vertical padding, so its support surface passes underneath.
    fn crate_blocker(
        &self,
        logic: &Logic,
        model: u32,
        center: Vec3,
        dir: Vec3,
        half: Vec3,
    ) -> Option<(u32, f32)> {
        let mut best: Option<(u32, f32)> = None;
        let lifted = center + Vec3::Z * (HALF.z - half.z + CRATE_STEP);
        if let Some(hit) = self.hulls.trace(0, lifted.to_array(), dir.to_array()) {
            if hit.normal == [0.; 3] || hit.normal[2].abs() <= 0.7 {
                best = Some((0, hit.fraction));
            }
        }
        let mut limit = best.map_or(1., |(_, f)| f);
        for brush in &self.brushes {
            if brush.index == model || !logic.solid(brush.index) {
                continue;
            }
            let (pos, q) = logic
                .pose(brush.index)
                .unwrap_or((brush.origin, Quat::IDENTITY));
            let (wmin, wmax) = world_box(pos, q, brush.lo, brush.hi);
            let ex = Vec3::new(half.x, half.y, 0.);
            let Some(f) = sweep_box(center, dir, wmin - ex, wmax + ex) else {
                continue;
            };
            if f < limit {
                limit = f;
                best = Some((brush.index, f));
            }
        }
        best
    }

    pub fn line_clear(&self, logic: &Logic, start: Vec3, end: Vec3) -> bool {
        self.ray(logic, start, end - start).is_none()
    }

    /// Ignore the usable brush itself, whose pivot may lie inside it.
    pub fn use_clear(&self, logic: &Logic, end: Vec3, model: u32) -> bool {
        let start = logic.eye();
        let delta = end - start;
        let dir = delta - delta.normalize_or_zero() * SKIN;
        self.sweep(Hull::Point, logic, start, dir, Some(model))
            .is_none()
    }

    /// Clear movement state after teleports and map transitions.
    pub fn reset(&mut self) {
        self.restore_movement(Movement::default());
    }
}

/// Keep tangential momentum without allowing a later contact to push us
/// through an earlier plane. At a crease only their shared axis is free.
fn clip_velocity(velocity: Vec3, planes: &[Vec3]) -> Vec3 {
    for &normal in planes {
        let candidate = velocity - normal * velocity.dot(normal).min(0.);
        if planes.iter().all(|&n| candidate.dot(n) >= -0.001) {
            return candidate;
        }
    }
    if let [a, b] = planes {
        let crease = a.cross(*b).normalize_or_zero();
        return crease * velocity.dot(crease);
    }
    Vec3::ZERO
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn friction_air_control_and_run_speed() {
        let mut motion = Movement::default();
        let dt = 1. / 60.;
        for _ in 0..30 {
            motion.accelerate(Vec3::X * RUN_SPEED, true, 1., dt);
        }
        assert!((motion.velocity.x - RUN_SPEED).abs() < 0.01);
        motion.velocity.z = JUMP;
        for _ in 0..15 {
            motion.accelerate(Vec3::Y * WALK_SPEED, false, 1., dt);
        }
        assert_eq!(motion.velocity, Vec3::new(RUN_SPEED, AIR_CAP, JUMP));
        for _ in 0..60 {
            motion.accelerate(Vec3::ZERO, true, 1., dt);
        }
        assert_eq!(motion.velocity.truncate(), glam::Vec2::ZERO);
    }

    #[test]
    fn slides_along_wall_and_stops_in_corner() {
        let v = Vec3::new(-120., -45., 0.);
        assert_eq!(clip_velocity(v, &[Vec3::X]), Vec3::new(0., -45., 0.));
        assert_eq!(clip_velocity(v, &[Vec3::X, Vec3::Y]), Vec3::ZERO);
    }
}
