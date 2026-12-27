use super::*;

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Cab {
    zone: Option<usize>,
    lo: Vec3,
    hi: Vec3,
    forward_only: bool,
}

impl Cab {
    pub(super) fn new(e: &EntityKv, lo: Vec3, hi: Vec3) -> Self {
        Self {
            zone: None,
            lo,
            hi: hi + Vec3::Z * 72.,
            forward_only: flags(e) & 4 != 0,
        }
    }

    pub(super) fn set_zone(&mut self, entity: usize, lo: Vec3, hi: Vec3) {
        self.zone = Some(entity);
        self.lo = lo;
        self.hi = hi;
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Target {
    source: usize,
    pub(super) health: i32,
    max_health: i32,
    message: String,
}

impl Target {
    pub(super) fn new(source: usize, e: &EntityKv) -> Self {
        let health = num(e, "health", 1.).max(1.) as i32;
        Self {
            source,
            health,
            max_health: health,
            message: get(e, "message").into(),
        }
    }

    pub(super) fn reset(&mut self) {
        self.health = self.max_health;
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Pendulum {
    pub(super) model: u32,
    pivot: Vec3,
    axis: Vec3,
    half_arc: f32,
    frequency: f32,
    damping: f32,
    pub(super) elapsed: f32,
    pub(super) active: bool,
    return_home: bool,
}

impl Pendulum {
    pub(super) fn new(model: u32, e: &EntityKv) -> Self {
        let bits = flags(e);
        let axis = if bits & 64 != 0 {
            Vec3::X
        } else if bits & 128 != 0 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let arc = num(e, "distance", 0.).to_radians() * if bits & 2 != 0 { -0.5 } else { 0.5 };
        let speed = num(e, "speed", 100.).abs().to_radians();
        Self {
            model,
            pivot: origin(e),
            axis,
            half_arc: arc,
            frequency: speed / arc.abs().max(0.001),
            damping: num(e, "damp", 0.).max(0.) * 0.001,
            elapsed: 0.,
            active: bits & 1 != 0,
            return_home: bits & 16 != 0,
        }
    }

    pub(super) fn trigger(&mut self, kind: Use) {
        self.active = kind.apply(self.active);
        if !self.active && self.return_home {
            self.elapsed = 0.;
        }
    }

    pub(super) fn pose(&self) -> Pose {
        let wave = (self.frequency * self.elapsed).cos() * (-self.damping * self.elapsed).exp();
        (
            self.pivot,
            Quat::from_axis_angle(self.axis, self.half_arc * (1. - wave)),
        )
    }
}

impl Logic {
    /// Cab coordinates follow the car, even through a turning lift. Release
    /// consumes the same use edge as boarding so it cannot press a button.
    pub fn drive_train(&mut self, use_pressed: bool, forward: f32) -> bool {
        let Some(i) = self.rider else { return false };
        let t = &self.trains[i];
        let Some(cab) = &t.cab else { return false };
        let center = self.local_eye - crate::walk::EYE;
        if !self.solid(t.model)
            || cab.zone.is_some_and(|id| !self.volume_active(id))
            || !center.cmpge(cab.lo).all()
            || !center.cmple(cab.hi).all()
        {
            self.driving = false;
            return false;
        }
        if use_pressed {
            self.driving = !self.driving;
            self.throttle = 0.;
            if !self.driving {
                return true;
            }
        }
        if !self.driving {
            return false;
        }
        if forward.abs() < 0.1 {
            self.throttle = 0.;
        } else if t.lift.is_none() && self.throttle <= 0. {
            let min = if cab.forward_only { 0. } else { -1. };
            let t = &mut self.trains[i];
            t.speed = (t.speed / t.cruise + forward.signum() * 0.25).clamp(min, 1.) * t.cruise;
            self.throttle = 0.2;
        }
        true
    }

    pub fn aim_brush(&mut self, model: u32, pose: Pose) {
        if let Some(barrel) = self.barrels.get_mut(&model) {
            *barrel = pose;
        }
    }

    pub fn hit_target(&mut self, model: u32, damage: i32) {
        if damage <= 0 || !self.solid(model) {
            return;
        }
        let Some(t) = self
            .trains
            .iter_mut()
            .find(|t| t.model == model && t.speed != 0.)
        else {
            return;
        };
        let Some(target) = &mut t.target else { return };
        target.health -= damage;
        if target.health <= 0 {
            t.speed = 0.;
            if !target.message.is_empty() {
                self.queue
                    .push(Event::from(target.source, &target.message, 0., Use::Toggle));
            }
        }
    }

    pub(super) fn start_transfer(&mut self, index: usize, kind: Use) {
        let lift = &mut self.lifts[index];
        let bottom = lift.fraction == 1.;
        if lift.moving || bottom == kind.apply(bottom) {
            return;
        }
        let t = &mut self.trains[lift.train];
        let dock = if bottom { lift.bottom } else { lift.top };
        let distance = t.pose.0.distance(self.nodes[dock].pos + t.offset);
        if distance <= t.wheelbase.max(1.) {
            if t.lift.is_some() || t.speed != 0. {
                return;
            }
            let (p, q) = lift.pose();
            lift.start = (q.inverse() * (t.pose.0 - p), q.inverse() * t.pose.1);
            t.lift = Some(index);
        }
        lift.moving = true;
        lift.descending = !bottom;
    }

    pub(super) fn move_platforms(&mut self, dt: f32) {
        self.throttle = (self.throttle - dt).max(0.);
        for pendulum in &mut self.pendulums {
            if pendulum.active && !self.removed.contains(&pendulum.model) {
                pendulum.elapsed += dt;
            }
        }
        for (index, lift) in self.lifts.iter_mut().enumerate() {
            if !lift.moving || self.removed.contains(&lift.model) {
                continue;
            }
            let step = dt / lift.duration;
            lift.fraction = if lift.descending {
                (lift.fraction + step).min(1.)
            } else {
                (lift.fraction - step).max(0.)
            };
            lift.moving = lift.fraction > 0. && lift.fraction < 1.;
            let t = &mut self.trains[lift.train];
            if t.lift != Some(index) {
                continue;
            }
            let (p, q) = lift.pose();
            t.pose = (p + q * lift.start.0, q * lift.start.1);
            if !lift.moving {
                t.node = if lift.descending {
                    lift.bottom
                } else {
                    lift.top
                };
                t.lift = None;
                t.speed = if lift.automatic { t.cruise } else { 0. };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scene(text: &str) -> Logic {
        let bounds = HashMap::from([
            (1, (-Vec3::splat(16.), Vec3::splat(16.))),
            (2, (-Vec3::splat(8.), Vec3::splat(8.))),
        ]);
        Logic::new(&gold_bsp_common::parse_entity_blocks(text), &bounds).unwrap()
    }

    #[test]
    fn local_cab_reverses_mid_segment_and_consumes_release() {
        let mut s = scene(
            r#"
            {"classname" "func_traincontrols" "target" "car" "model" "*2" "origin" "0 0 24"}
            {"classname" "func_tracktrain" "model" "*1" "targetname" "car" "target" "a" "speed" "100"}
            {"classname" "path_track" "targetname" "a" "target" "b"}
            {"classname" "path_track" "targetname" "b" "origin" "400 0 0"}
        "#,
        );
        s.place(Vec3::Z * 28., Some(1));
        assert!(!s.drive_train(true, 1.));
        s.place(Vec3::Z * 52., Some(1));
        assert!(s.drive_train(true, 1.));
        s.step(1.);
        assert!((s.eye().x - 25.).abs() < 0.01);
        s.drive_train(false, -1.);
        s.step(0.3);
        s.drive_train(false, -1.);
        s.step(0.4);
        assert!((s.eye().x - 15.).abs() < 0.01);
        assert!(s.drive_train(true, 0.));
        assert!(!s.drive_train(false, 1.));
    }

    #[test]
    fn manual_lift_carries_a_stopped_train_both_ways() {
        let mut s = scene(
            r#"
            {"classname" "func_trackchange" "targetname" "change" "train" "car" "toptrack" "a" "bottomtrack" "b" "model" "*2" "height" "100" "rotation" "90" "speed" "100"}
            {"classname" "func_tracktrain" "model" "*1" "targetname" "car" "target" "a"}
            {"classname" "path_track" "targetname" "a"}
            {"classname" "path_track" "targetname" "b" "origin" "0 0 -100"}
        "#,
        );
        s.place(Vec3::new(5., 0., 40.), Some(1));
        for expected in [Vec3::new(0., -5., -60.), Vec3::new(5., 0., 40.)] {
            s.fire("change");
            s.step(1.1);
            assert!(s.eye().distance(expected) < 0.01);
        }
    }

    #[test]
    fn target_stops_and_signals_once_and_pendulum_pauses() {
        let mut s = scene(
            r#"
            {"classname" "func_guntarget" "model" "*1" "target" "a" "speed" "50" "health" "5" "message" "stop" "spawnflags" "1"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "100 0 0"}
            {"classname" "func_pendulum" "targetname" "stop" "model" "*2" "distance" "90" "speed" "90" "spawnflags" "65"}
        "#,
        );
        s.step(0.25);
        s.hit_target(1, 4);
        s.step(0.25);
        let stopped = s.pose(1).unwrap();
        assert!((stopped.0.x - 25.).abs() < 0.01);
        let swing = s.pose(2).unwrap();
        assert!((swing.1 * Vec3::Y).z > 0.1);
        s.hit_target(1, 1);
        s.hit_target(1, 1);
        s.step(0.5);
        assert_eq!(s.take_signals().collect::<Vec<_>>(), ["stop"]);
        assert_eq!(s.pose(1), Some(stopped));
        assert_eq!(s.pose(2), Some(swing));
    }
}
