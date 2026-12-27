//! Map-driven camera effects. Removing an emitter does not recall a delivered effect.
use deerpunk_engine_sdk::EngineApi;
use glam::Vec3;
use gold_bsp_common::{parse_vec3_str, EntityKv};
use gold_game::level::origin;
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Fade {
    rgb: [u8; 3],
    peak: f32,
    duration: f32,
    hold: f32,
    from: bool,
}

impl Fade {
    fn opacity(self, t: f32) -> Option<u8> {
        if t >= self.duration + self.hold {
            return None;
        }
        let d = self.duration.max(0.001);
        let amount = if self.from {
            1. - (t - self.hold) / d
        } else {
            t / d
        };
        Some((amount.clamp(0., 1.) * self.peak).round() as u8)
    }
}

#[derive(Clone, Copy)]
struct Quake {
    center: Vec3,
    amplitude: f32,
    radius: f32,
    duration: f32,
    frequency: f32,
}

impl Quake {
    fn at(mut self, player: Vec3) -> Option<Self> {
        if self.radius > 0. {
            self.amplitude *= 1. - self.center.distance(player) / self.radius;
        }
        (self.amplitude > 0.).then_some(self)
    }

    fn sample(self, t: f32) -> Shake {
        // Seed from the jitter interval, independent of render frame rate.
        let mut seed = ((t * self.frequency) as u32).wrapping_mul(0x9e37_79b9) | 1;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32 * 2. - 1.) * self.amplitude
        };
        Shake {
            offset: Vec3::new(noise(), noise(), noise()),
            roll: noise() * 0.25_f32.to_radians(),
        }
    }
}

#[derive(Default, Debug, PartialEq)]
pub(super) struct Shake {
    pub offset: Vec3,
    pub roll: f32,
}

#[derive(Default)]
pub(super) struct Screen {
    fades: HashMap<String, Fade>,
    quakes: HashMap<String, Vec<Quake>>,
    fade: Option<(Fade, f32)>,
    shake: Option<(Quake, f32)>,
    player: Vec3,
    painted: Option<([u8; 3], u8)>,
}

impl Screen {
    pub fn load(entities: &[EntityKv], player: Vec3) -> Self {
        let mut screen = Self {
            player,
            ..Self::default()
        };
        for e in entities {
            let Some(name) = e.get("targetname").filter(|v| !v.is_empty()) else {
                continue;
            };
            let number = |key: &str, default| {
                e.get(key)
                    .and_then(|s| s.trim().parse::<f32>().ok())
                    .filter(|n| n.is_finite())
                    .unwrap_or(default)
            };
            let flags = || {
                e.get("spawnflags")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0)
            };
            match e.get("classname").map(String::as_str) {
                Some("env_fade" | "player_loadsaved") => {
                    let color = e.get("rendercolor").or_else(|| e.get("color"));
                    screen.fades.insert(
                        name.clone(),
                        Fade {
                            rgb: color
                                .and_then(|s| parse_vec3_str(s))
                                .unwrap_or_default()
                                .map(|c| c as u8),
                            peak: number("renderamt", 255.).clamp(0., 255.),
                            duration: number("duration", 2.).max(0.),
                            hold: number("holdtime", 0.).max(0.),
                            from: flags() & 1 != 0,
                        },
                    );
                }
                Some("env_shake") => screen.quakes.entry(name.clone()).or_default().push(Quake {
                    center: origin(e),
                    amplitude: number("amplitude", 4.).clamp(0., 16.),
                    radius: if flags() & 1 != 0 {
                        0.
                    } else {
                        number("radius", 500.).max(0.)
                    },
                    duration: number("duration", 1.).max(0.),
                    frequency: number("frequency", 2.5).max(0.1),
                }),
                _ => {}
            }
        }
        screen
    }

    pub fn fire(&mut self, target: &str) {
        if let Some(&spec) = self.fades.get(target) {
            self.fade = Some((spec, 0.));
        }
        if let Some(sources) = self.quakes.get(target) {
            if let Some(q) = sources
                .iter()
                .filter_map(|q| q.at(self.player))
                .max_by(|a, b| a.amplitude.total_cmp(&b.amplitude))
            {
                self.shake = Some((q, 0.));
            }
        }
    }

    pub fn kill(&mut self, target: &str) {
        self.fades.remove(target);
        self.quakes.remove(target);
    }

    fn advance_shake(&mut self, dt: f32) -> Shake {
        if let Some((q, t)) = &mut self.shake {
            *t += dt;
            if *t < q.duration {
                return q.sample(*t);
            }
            self.shake = None;
        }
        Shake::default()
    }

    pub fn tick(&mut self, api: &EngineApi, dt: f32, player: Vec3) -> Shake {
        self.player = player;
        if let Some((spec, t)) = &mut self.fade {
            *t += dt;
            if let Some(alpha) = spec.opacity(*t) {
                let value = (spec.rgb, alpha);
                if self.painted != Some(value) {
                    let [r, g, b] = spec.rgb;
                    let opacity = f32::from(alpha) / 255.;
                    let cmd = format!("local s=fade.style; s['background-color']='rgb({r},{g},{b})'; s.opacity='{opacity}'");
                    let result = api.ui.lua_eval(&cmd).and_then(|_| {
                        if self.painted.is_none() {
                            api.ui.show("screen")
                        } else {
                            Ok(())
                        }
                    });
                    match result {
                        Ok(()) => self.painted = Some(value),
                        Err(e) => {
                            log::warn!("[screen] {e}");
                            self.reset(api);
                        }
                    }
                }
            } else {
                self.reset(api);
            }
        }
        self.advance_shake(dt)
    }

    pub fn reset(&mut self, api: &EngineApi) {
        self.fade = None;
        if self.painted.take().is_some() {
            let _ = api.ui.hide("screen");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gold_bsp_common::parse_entity_blocks;

    #[test]
    fn fade_holds_on_the_opaque_side_and_can_retrigger() {
        let entities = parse_entity_blocks(
            r#"{"classname" "env_fade" "targetname" "flash" "rendercolor" "200 90 0" "renderamt" "120" "duration" "2" "holdtime" "1" "spawnflags" "2"}"#,
        );
        let mut screen = Screen::load(&entities, Vec3::ZERO);
        screen.fire("flash");
        let (mut f, _) = screen.fade.take().unwrap();
        assert_eq!(f.rgb, [200, 90, 0]);
        assert_eq!(f.opacity(1.), Some(60));
        assert_eq!(f.opacity(2.5), Some(120));
        assert_eq!(f.opacity(3.), None);
        f.from = true;
        assert_eq!(f.opacity(0.5), Some(120));
        assert_eq!(f.opacity(2.), Some(60));
        assert_eq!(f.opacity(3.), None);
        screen.fire("flash");
        assert!(screen.fade.is_some());
    }

    #[test]
    fn shake_uses_nearby_source_until_expiry_even_after_kill() {
        let entities = parse_entity_blocks(
            r#"
            {"classname" "env_shake" "targetname" "quake" "radius" "100" "amplitude" "8" "frequency" "4"}
            {"classname" "env_shake" "targetname" "quake" "origin" "2000 0 0" "radius" "100"}
            {"classname" "env_shake" "targetname" "global" "spawnflags" "1" "radius" "1"}
        "#,
        );
        let mut s = Screen::load(&entities, Vec3::X * 200.);
        s.fire("quake");
        assert!(s.shake.is_none());
        s.fire("global");
        assert_ne!(s.advance_shake(0.), Shake::default());
        s.player = Vec3::X * 75.;
        s.fire("quake");
        s.kill("quake");
        let a = s.advance_shake(0.1);
        assert_eq!(a.offset, s.advance_shake(0.1).offset);
        assert_ne!(a.offset, s.advance_shake(0.1).offset);
        assert!(a.offset.abs().max_element() <= 2.);
        s.fire("quake");
        assert_eq!(s.advance_shake(0.8), Shake::default());
    }
}
