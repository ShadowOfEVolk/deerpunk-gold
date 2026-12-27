//! Map-local forces are sampled once per simulation tick. A push-once changes
//! momentum; continuous currents and belts only contribute displacement.
use super::{
    flags, model, origin, EntityKv, HashMap, Logic, Movement, PlayerHulls, Vec3, RUN_SPEED,
};
use crate::{level::overlaps, logic::num};
use gold_bsp_common::parse_vec3_str;

const AIR_SECONDS: f32 = 12.;

enum Force {
    Impulse(Vec3),
    // Only the predictor has an authoritative on/off override.
    Current(Vec3, Option<bool>),
    Gravity(f32),
    Friction(f32),
    Belt(u32, Vec3),
}

struct Zone {
    entity: usize,
    lo: Vec3,
    hi: Vec3,
    force: Force,
}

struct Pool {
    entity: usize,
    model: u32,
    origin: Vec3,
    moving: bool,
    lo: Vec3,
    hi: Vec3,
}

#[derive(Default)]
pub(super) struct Environment {
    pools: Vec<Pool>,
    zones: Vec<Zone>,
    pub base: Vec3,
    pub friction: f32,
    pub swimming: bool,
    pub damage: i32,
}

fn velocity(e: &EntityKv, default: f32) -> Vec3 {
    let [pitch, yaw, _] =
        e.get("angles")
            .and_then(|s| parse_vec3_str(s))
            .unwrap_or([0., num(e, "angle", 0.), 0.]);
    let dir = if yaw == -1. {
        Vec3::Z
    } else if yaw == -2. {
        Vec3::NEG_Z
    } else {
        let (s, c) = yaw.to_radians().sin_cos();
        let (sp, cp) = pitch.to_radians().sin_cos();
        Vec3::new(c * cp, s * cp, -sp)
    };
    let speed = num(e, "speed", default);
    dir * if speed == 0. { default } else { speed }
}

// A brush's negative skin can override its solid BSP leaves with liquid contents.
pub(super) fn liquid_train(e: &EntityKv) -> bool {
    e.get("classname")
        .is_some_and(|class| class == "func_train")
        && matches!(
            e.get("skin").and_then(|s| s.parse::<i32>().ok()),
            Some(-5..=-3 | -14..=-9)
        )
}

impl Environment {
    pub fn load(entities: &[EntityKv], bounds: &HashMap<u32, (Vec3, Vec3)>) -> Self {
        let mut env = Self::default();
        env.reset();
        for (entity, e) in entities.iter().enumerate() {
            let Some(id) = model(e) else { continue };
            let Some(&(lo, hi)) = bounds.get(&id) else {
                continue;
            };
            let at = origin(e);
            let moving = liquid_train(e);
            if moving
                || e.get("classname")
                    .is_some_and(|class| class == "func_water")
            {
                env.pools.push(Pool {
                    entity,
                    model: id,
                    origin: at,
                    moving,
                    lo,
                    hi,
                });
                continue;
            }
            let force = match e.get("classname").map(String::as_str) {
                Some("trigger_push") if flags(e) & 1 != 0 => Force::Impulse(velocity(e, 100.)),
                Some("trigger_push") => Force::Current(velocity(e, 100.), None),
                Some("trigger_gravity") => Force::Gravity(num(e, "gravity", 1.)),
                Some("func_friction") => Force::Friction(num(e, "modifier", 100.).max(0.) / 100.),
                Some("func_conveyor") if flags(e) & 3 == 0 => Force::Belt(id, velocity(e, 100.)),
                _ => continue,
            };
            env.zones.push(Zone {
                entity,
                lo: lo + at,
                hi: hi + at,
                force,
            });
        }
        env
    }

    pub fn reset(&mut self) {
        self.base = Vec3::ZERO;
        self.friction = 1.;
        self.swimming = false;
        self.damage = 0;
    }

    pub fn in_water(&self, hulls: &PlayerHulls, logic: &Logic, p: Vec3) -> bool {
        matches!(
            hulls.point_contents(0, p.to_array()),
            Some(-5..=-3 | -14..=-9)
        ) || self.pools.iter().any(|pool| {
            let q = if pool.moving {
                logic
                    .pose(pool.model)
                    .map_or(p - pool.origin, |(at, rotation)| {
                        rotation.inverse() * (p - at)
                    })
            } else {
                p - pool.origin
            };
            q.cmpge(pool.lo).all()
                && q.cmple(pool.hi).all()
                && logic.volume_active(pool.entity)
                && matches!(
                    hulls.point_contents(pool.model, q.to_array()),
                    Some(-5..=-2 | -14..=-9)
                )
        })
    }

    pub fn sample(
        &mut self,
        hulls: &PlayerHulls,
        logic: &mut Logic,
        motion: &mut Movement,
        center: Vec3,
        half: Vec3,
        ground: Option<u32>,
        dt: f32,
    ) {
        self.reset();
        self.swimming = self.in_water(hulls, logic, center);
        self.damage = motion.breathe(
            self.swimming && self.in_water(hulls, logic, logic.eye()),
            dt,
        );
        for zone in &self.zones {
            let touching = match zone.force {
                Force::Belt(id, _) => ground == Some(id),
                _ => overlaps(center, half, zone.lo, zone.hi),
            };
            if !touching {
                continue;
            }
            let active = match zone.force {
                Force::Current(_, Some(active)) => active,
                _ => logic.volume_active(zone.entity),
            };
            if !active {
                continue;
            }
            match zone.force {
                Force::Impulse(v) => {
                    motion.velocity += v;
                    logic.consume_volume(zone.entity);
                }
                Force::Current(v, _) => self.base += v,
                Force::Belt(id, v) => self.base += v * logic.conveyor_direction(id),
                Force::Gravity(g) => motion.gravity = Some(g),
                Force::Friction(f) => self.friction = f,
            }
        }
    }
}

impl super::Walk {
    /// BSP source indices of continuous push volumes, in map order.
    pub fn currents(&self) -> impl Iterator<Item = usize> + '_ {
        self.environment
            .zones
            .iter()
            .filter_map(|zone| matches!(zone.force, Force::Current(..)).then_some(zone.entity))
    }

    pub(crate) fn set_current(&mut self, entity: usize, active: bool) {
        if let Some(zone) = self
            .environment
            .zones
            .iter_mut()
            .find(|zone| zone.entity == entity)
        {
            if let Force::Current(_, state) = &mut zone.force {
                *state = Some(active);
            }
        }
    }
}

impl Movement {
    fn breathe(&mut self, submerged: bool, dt: f32) -> i32 {
        if !submerged {
            self.submerged = 0.;
            self.drown_ticks = 0;
            return 0;
        }
        self.submerged += dt;
        let mut damage = 0;
        while self.submerged >= AIR_SECONDS {
            self.submerged -= 1.;
            self.drown_ticks = (self.drown_ticks + 1).min(4);
            damage += i32::from(self.drown_ticks) + 1;
        }
        damage
    }

    pub(super) fn swim(&mut self, wish: Vec3, dt: f32) {
        let target = if wish == Vec3::ZERO {
            Vec3::NEG_Z * 60.
        } else {
            wish.clamp_length_max(1.) * (RUN_SPEED * 0.8)
        };
        self.velocity = self.velocity.lerp(target, (dt * 4.).min(1.));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drowning_accelerates_but_breathing_resets_the_clock() {
        let mut movement = Movement::default();
        assert_eq!(movement.breathe(true, 11.9), 0);
        assert_eq!(movement.breathe(true, 0.2), 2);
        assert_eq!(movement.breathe(true, 4.), 3 + 4 + 5 + 5);
        assert_eq!(movement.breathe(false, 0.1), 0);
        assert_eq!(movement.breathe(true, 11.9), 0);
        assert_eq!(movement.breathe(true, 0.2), 2);
    }
}
