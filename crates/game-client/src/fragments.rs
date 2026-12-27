//! Bounded local debris. Scene model sync attaches the visuals; expiry
//! destroys the carriers, and a map flush reclaims any survivors.
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use deerpunk_engine_sdk::engine::components::TransformComponent;
use deerpunk_engine_sdk::{Component, EngineApi, EntityId};
use glam::{Quat, Vec3};
use gold_bsp_common::PlayerHulls;
use gold_game::ride;
use gold_mdl_common::components::StudioModel;

/// Hard cap on simultaneously live fragments (across all bursts).
const MAX_FRAGMENTS: usize = 128;

/// Downward acceleration, GoldSrc `sv_gravity` default (world Z is up).
const GRAVITY: f32 = 800.0;
/// Fraction of impact speed kept after a bounce (HL gib restitution).
const BOUNCE: f32 = 0.45;
/// Fraction of tumble speed kept through an impact.
const BOUNCE_SPIN_KEEP: f32 = 0.5;
/// Speed below which a fragment on a mostly-level surface comes to rest.
const REST_SPEED: f32 = 30.0;
/// Up-normal above which a surface counts as "mostly level" for resting.
const REST_UP_DOT: f32 = 0.7;
/// Gap kept off a hit surface so the next sweep does not start inside it.
const CONTACT_SKIN: f32 = 0.5;
/// Random spawn jitter radius: same-tick fragments must not share one trace.
const SPAWN_JITTER: f32 = 2.0;
/// Per-fragment lifetime jitter as a fraction of the burst's `life`.
const LIFE_JITTER: f32 = 0.25;
/// Random body index range. `StudioModel::body` is the GoldSrc mixed-radix
/// integer (part variant = `(body / base) % nummodels`, and the mask builder
/// wraps any u32), so every value is valid: 0..16 covers all combinations of
/// models with up to 16 total variants and still varies the leading
/// bodyparts of bigger ones.
const BODY_RANGE: u32 = 16;
/// Angular speed range for tumbling (rad/s).
const SPIN_SPEED: (f32, f32) = (2.0, 10.0);

/// One live fragment: physics state plus its client-world entity.
struct Fragment {
    entity: EntityId,
    position: Vec3,
    velocity: Vec3,
    rotation: Quat,
    spin_axis: Vec3,
    spin_speed: f32,
    /// Seconds until despawn; `0` = persistent until recycled or flush.
    life: f32,
    /// Settled on a surface: physics skipped, transform frozen.
    resting: bool,
}

/// Bounded pool of client-side fragment entities.
///
/// `Default` is derived manually: the xorshift seed must be non-zero, so it
/// starts from the wall clock.
pub(crate) struct Fragments {
    fragments: Vec<Fragment>,
    rng: u64,
}

impl Default for Fragments {
    fn default() -> Self {
        Self {
            fragments: Vec::new(),
            rng: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(1, |d| (d.as_nanos() as u64).max(1)),
        }
    }
}

impl Fragments {
    /// Spawn a fragment burst: gibs, brush debris or `env_shooter` props.
    ///
    /// `model` must be a game-relative `models/*.mdl` path (same safety rules
    /// the ride model sync applies — rejected bursts log and no-op).
    /// `velocity` is the shared launch vector, `spread` the random
    /// world-units/sec variation added per fragment, `life` the seconds until
    /// each fragment despawns (`<= 0` = until recycled/flushed). Visuals are
    /// materialized by the scene's `Models::sync` on the next frame.
    pub(crate) fn burst(
        &mut self,
        api: &EngineApi,
        root: &Path,
        origin: Vec3,
        velocity: Vec3,
        spread: f32,
        count: u32,
        life: f32,
        model: &str,
    ) {
        if count == 0 {
            return;
        }
        if ride::model_path(root, model).is_none() {
            log::warn!("[fragments] rejected model {model:?}");
            return;
        }
        let w = &api.client_world;
        let count = (count as usize).min(MAX_FRAGMENTS);
        // Recycle the oldest live fragments when the burst exceeds the cap.
        let overflow = (self.fragments.len() + count).saturating_sub(MAX_FRAGMENTS);
        if overflow > 0 {
            for f in self.fragments.drain(..overflow) {
                w.destroy(f.entity);
            }
        }
        let transform_id = TransformComponent::index();
        let model_id = StudioModel::index();
        for _ in 0..count {
            let position = origin + self.rand_dir() * self.rand_f32(0., SPAWN_JITTER);
            let rotation =
                Quat::from_axis_angle(self.rand_axis(), self.rand_f32(0., std::f32::consts::TAU))
                    * Quat::from_axis_angle(
                        self.rand_axis(),
                        self.rand_f32(0., std::f32::consts::TAU),
                    );
            let e = w.spawn();
            w.set(
                e,
                transform_id,
                TransformComponent {
                    position,
                    rotation,
                    scale: Vec3::ONE,
                },
            );
            let mut comp = StudioModel::from_name(model);
            comp.body = self.rand_below(BODY_RANGE);
            w.set(e, model_id, comp);
            let fragment = Fragment {
                entity: e,
                position,
                velocity: velocity + self.rand_dir() * spread,
                rotation,
                spin_axis: self.rand_axis(),
                spin_speed: self.rand_f32(SPIN_SPEED.0, SPIN_SPEED.1),
                life: if life > 0.0 {
                    life * self.rand_f32(1. - LIFE_JITTER, 1. + LIFE_JITTER)
                } else {
                    0.
                },
                resting: false,
            };
            self.fragments.push(fragment);
        }
    }

    /// Advance gravity, world collision and lifetimes by `dt`.
    ///
    /// Expired fragments are destroyed; settled ones freeze their transform
    /// (no per-frame writes for the pile of gibs on the floor).
    pub(crate) fn tick(&mut self, api: &EngineApi, hulls: &PlayerHulls, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let w = &api.client_world;
        let transform_id = TransformComponent::index();
        self.fragments.retain_mut(|f| {
            if f.life > 0.0 {
                f.life -= dt;
                if f.life <= 0.0 {
                    w.destroy(f.entity);
                    return false;
                }
            }
            if f.resting {
                return true;
            }
            f.velocity.z -= GRAVITY * dt;
            let delta = f.velocity * dt;
            let mut moved = delta != Vec3::ZERO;
            match hulls.trace_point(0, f.position.to_array(), delta.to_array()) {
                // No solid along the frame's sweep: free flight.
                None => f.position += delta,
                Some(hit) => {
                    let normal = Vec3::from_array(hit.normal);
                    if normal == Vec3::ZERO {
                        // Spawned (or swept) inside a solid: settle in place.
                        f.velocity = Vec3::ZERO;
                        f.spin_speed = 0.0;
                        f.resting = true;
                    } else {
                        let into = f.velocity.dot(normal);
                        if into < 0.0 {
                            f.velocity = (f.velocity - normal * (2.0 * into)) * BOUNCE;
                            f.spin_speed *= BOUNCE_SPIN_KEEP;
                        }
                        // Sit just off the surface; the contact point itself
                        // would start the next sweep inside the solid.
                        f.position += delta * hit.fraction + normal * CONTACT_SKIN;
                        moved = true;
                        if normal.z > REST_UP_DOT
                            && f.velocity.length_squared() < REST_SPEED * REST_SPEED
                        {
                            f.velocity = Vec3::ZERO;
                            f.spin_speed = 0.0;
                            f.resting = true;
                        }
                    }
                }
            }
            if f.spin_speed > 0.0 {
                f.rotation = (Quat::from_axis_angle(f.spin_axis, f.spin_speed * dt) * f.rotation)
                    .normalize();
                moved = true;
            }
            if moved {
                w.set(
                    f.entity,
                    transform_id,
                    TransformComponent {
                        position: f.position,
                        rotation: f.rotation,
                        scale: Vec3::ONE,
                    },
                );
            }
            true
        });
    }

    /// Xorshift64 → raw state (never zero, seeded from the wall clock).
    fn rand_u64(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x.max(1);
        x
    }

    /// Uniform `lo..hi` variate.
    fn rand_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u01 = (self.rand_u64() >> 11) as f32 / (1u64 << 53) as f32;
        lo + (hi - lo) * u01
    }

    /// Uniform `0..n` variate (`n > 0`).
    fn rand_below(&mut self, n: u32) -> u32 {
        (self.rand_u64() % u64::from(n)) as u32
    }

    /// Random unit direction (rejection-sampled cube point; `ZERO` never).
    fn rand_axis(&mut self) -> Vec3 {
        for _ in 0..8 {
            let v = Vec3::new(
                self.rand_f32(-1., 1.),
                self.rand_f32(-1., 1.),
                self.rand_f32(-1., 1.),
            );
            let len = v.length();
            if len > 1e-3 {
                return v / len;
            }
        }
        Vec3::Y
    }

    /// Random direction scaled by `0..magnitude` (may be `ZERO`).
    fn rand_dir(&mut self) -> Vec3 {
        self.rand_axis() * self.rand_f32(0., 1.)
    }
}
