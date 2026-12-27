//! Local lifetimes for server-originated bursts. The server owns hit tests;
//! this module owns the shared transient-sprite pool the map's point
//! emitters (`env_blood` / `env_bubbles` / `env_funnel`) also feed, plus the
//! weapon FX: the refreshed RPG laser dot, projectile-trail and energy-beam
//! ribbon segments, and muzzle flashes with ejected casings.
use super::{
    ensure_frame, spr_info, sprite_name_of, srgb_channel, xorshift01, Effects, Endpoint, EngineApi,
    SpriteFx, TransformComponent, Vec3, BEAM_LIFETIME, BUBBLE_LIFE, DEFAULT_BEAM_BRIGHTNESS,
    TRANSIENT_CAP,
};
use deerpunk_engine_sdk::{engine::resource::mesh_handle::MeshHandle, Component};
use gold_bsp_common::EntityKv;
use gold_game::temp::TempEntity;

/// Per-sprite motion after spawn: plain drift, a rising wobbling bubble, or
/// funnel steam that rises and widens away from the column axis. `seed`
/// scatters same-typed sprites so they don't move in lockstep.
#[derive(Clone, Copy)]
pub(super) enum Motion {
    Drift,
    Bubble { seed: u32 },
    Funnel { seed: u32 },
}

/// One refreshed spot sprite (RPG laser dot, energy-beam end glow): a
/// persistent transient-style sprite that expires one refresh window after
/// its last event and never outlives a scene flush.
pub(super) struct Spot {
    sprite: SpriteFx,
    /// Scene time after which the spot is torn down without a refresh.
    until: f32,
}

/// Reusable transient ribbon flavors. Each flavor recycles its own expired
/// slots, and a slot re-tints when its flavor's look changes, so overlapping
/// streams stay distinct without unbounded beam slots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum SegmentKind {
    /// `TempEntity::Beam`: bare white laser flash.
    Beam,
    /// `TempEntity::Trail`: projectile smoke ribbon in the event's color.
    Trail,
    /// `TempEntity::Energy`: a charged hot beam, else the thin blue stream.
    Energy { charged: bool },
}

/// One short-lived ribbon segment awaiting a spawn slot.
#[derive(Clone, Copy)]
pub(super) struct Segment {
    pub(super) from: Vec3,
    pub(super) to: Vec3,
    pub(super) kind: SegmentKind,
}

impl SegmentKind {
    /// Beam texture under the asset root's `sprites/`.
    fn texture(self) -> &'static str {
        match self {
            Self::Beam => "laserbeam.spr",
            Self::Trail => "smoke.spr",
            Self::Energy { charged: true } => "xbeam2.spr",
            Self::Energy { charged: false } => "xbeam1.spr",
        }
    }

    /// sRGB color and additive brightness the ribbon draws with. `Trail`
    /// tints with the event's own smoke color, quantized to 16 levels per
    /// channel: beam materials are cached per tint, and wire colors must
    /// not grow that cache without bound (same rationale as the sprite
    /// alpha buckets).
    fn color(self, trail: [u8; 3]) -> ([u8; 3], f32) {
        match self {
            Self::Beam => ([255; 3], DEFAULT_BEAM_BRIGHTNESS / 255.0),
            Self::Trail => (trail.map(|c| c & 0xf0), 230. / 255.),
            Self::Energy { charged } => {
                if charged {
                    ([255, 150, 40], 1.0)
                } else {
                    ([160, 190, 255], 230. / 255.)
                }
            }
        }
    }

    /// Additive beam tint (linear RGB) for direct slot refreshes.
    fn tint(self, trail: [u8; 3]) -> [f32; 4] {
        let (rgb, brightness) = self.color(trail);
        [
            srgb_channel(f32::from(rgb[0])),
            srgb_channel(f32::from(rgb[1])),
            srgb_channel(f32::from(rgb[2])),
            brightness,
        ]
    }

    /// Half-width in `BoltWidth` tenths (the keyvalue's own unit).
    fn bolt_width(self) -> f32 {
        match self {
            Self::Beam => 2.5,
            Self::Trail => 5.0,
            Self::Energy { charged: true } => 12.0,
            Self::Energy { charged: false } => 5.0,
        }
    }

    /// Keyvalues a fresh segment spawns its ribbon beam from. `spawn_beam`
    /// parses these back into exactly the tint [`SegmentKind::tint`] returns.
    fn keyvalues(self, trail: [u8; 3]) -> EntityKv {
        let (rgb, brightness) = self.color(trail);
        EntityKv::from([
            ("texture".into(), self.texture().into()),
            (
                "rendercolor".into(),
                format!("{} {} {}", rgb[0], rgb[1], rgb[2]),
            ),
            (
                "renderamt".into(),
                ((brightness * 255.0).round() as u32).to_string(),
            ),
            ("BoltWidth".into(), self.bolt_width().to_string()),
            ("noise".into(), "0".into()),
        ])
    }
}

pub(super) struct Transient {
    sprite: SpriteFx,
    velocity: Vec3,
    remaining: f32,
    delay: f32,
    /// Seconds this sprite has actually lived (drives wobble/widening).
    age: f32,
    motion: Motion,
}

impl SpriteFx {
    pub(super) fn move_to(&mut self, api: &EngineApi, position: Vec3) {
        self.origin = position;
        api.client_world.set(
            self.entity,
            TransformComponent::index(),
            TransformComponent {
                position,
                scale: Vec3::ONE,
                ..Default::default()
            },
        );
    }
}

impl Effects {
    /// Apply a single message to this scene. Never retain borrowed wire data.
    pub fn temp_entity(&mut self, api: &EngineApi, event: TempEntity<'_>) {
        match event {
            TempEntity::Decal(mark, model, at, normal) => {
                self.decals.impact(api, mark, model, at, normal);
            }
            TempEntity::Fragments {
                at,
                velocity,
                spread,
                count,
                life,
                model,
            } => {
                if self.hulls.is_some() {
                    self.fragments
                        .burst(api, &self.root, at, velocity, spread, count, life, &model);
                }
            }
            TempEntity::Laser {
                source,
                end,
                sparks,
            } => {
                let Some(beam) = self
                    .beams
                    .iter_mut()
                    .find(|b| b.source == source && b.laser)
                else {
                    return;
                };
                beam.server_end = Some((end, self.time + 0.2));
                if sparks {
                    let at = end + (beam.origin - end).normalize_or_zero() * 2.;
                    self.flash(api, "spark1.spr", at, 0.75, 0.14, 0., Vec3::ZERO);
                }
            }
            TempEntity::Beam { from, to } => {
                self.transient_segment(api, from, to, SegmentKind::Beam, [0; 3]);
            }
            TempEntity::Dot(at) => {
                let dot = self.dot.take();
                self.dot = self.refresh_spot(api, dot, "laserdot.spr", at, 1.0, [1.; 3]);
            }
            TempEntity::Trail { from, to, color } => {
                self.transient_segment(api, from, to, SegmentKind::Trail, color);
            }
            TempEntity::Energy {
                from,
                to,
                charged,
                continuous,
            } => {
                self.transient_segment(api, from, to, SegmentKind::Energy { charged }, [0; 3]);
                if continuous {
                    let (name, tint) = if charged {
                        ("hotglow.spr", [1.0, 0.55, 0.15])
                    } else {
                        ("glow01.spr", [0.45, 0.65, 1.0])
                    };
                    let glow = self.energy_glow.take();
                    self.energy_glow = self.refresh_spot(api, glow, name, to, 0.5, tint);
                } else {
                    let name = if charged { "hotglow.spr" } else { "glow01.spr" };
                    self.flash(api, name, to, 0.5, BEAM_LIFETIME, 0., Vec3::ZERO);
                }
            }
            TempEntity::Muzzle { at, right, shell } => {
                self.flash(api, "muzzleflash.spr", at, 0.16, 0.045, 0., Vec3::ZERO);
                self.eject_shell(api, at, right, shell);
            }
            TempEntity::Sparks(at) => self.flash(api, "spark1.spr", at, 1., 0.2, 0., Vec3::ZERO),
            TempEntity::Blood(at, blood) => self.spawn_transient(
                api,
                "bloodspray.spr",
                at,
                0.6,
                0.35,
                0.,
                Vec3::Z * 24.,
                Motion::Drift,
                blood.tint(),
            ),
            TempEntity::Explosion {
                at,
                magnitude,
                flags,
            } => {
                let scale = (magnitude / 55.).clamp(0.5, 6.);
                if flags & 4 == 0 {
                    self.flash(api, "xfireball3.spr", at, scale, 0.75, 0., Vec3::Z * 18.);
                }
                if flags & 8 == 0 {
                    self.flash(api, "smoke.spr", at, scale, 0.8, 0.35, Vec3::Z * 44.);
                }
                if flags & 32 == 0 {
                    self.flash(api, "spark1.spr", at, 1.5, 0.25, 0., Vec3::ZERO);
                }
            }
        }
    }

    /// One server burst flash at full brightness, drifting with `velocity`.
    fn flash(
        &mut self,
        api: &EngineApi,
        name: &str,
        at: Vec3,
        scale: f32,
        life: f32,
        delay: f32,
        velocity: Vec3,
    ) {
        self.spawn_transient(
            api,
            name,
            at,
            scale,
            life,
            delay,
            velocity,
            Motion::Drift,
            [1.; 3],
        );
    }

    /// Eject one spent casing sideways along the muzzle's `right` axis.
    /// Casings run the fragment physics, which needs the collision hulls;
    /// without them the casing could neither bounce nor despawn.
    fn eject_shell(&mut self, api: &EngineApi, at: Vec3, right: Vec3, shell: u8) {
        let Some((model, side, up, life)) = shell_casing(shell) else {
            return;
        };
        if self.hulls.is_none() {
            return;
        }
        // Per-event throw jitter; the burst adds its own spawn scatter.
        let mut rng = (self.time.to_bits()
            ^ at.x.to_bits()
            ^ at.y.to_bits().rotate_left(7)
            ^ at.z.to_bits().rotate_left(14))
            | 1;
        let velocity = right * (side.0 + xorshift01(&mut rng) * (side.1 - side.0))
            + Vec3::Z * (up.0 + xorshift01(&mut rng) * (up.1 - up.0));
        self.fragments
            .burst(api, &self.root, at, velocity, 12., 1, life, model);
    }

    /// Spawn (or refresh) one transient weapon-FX ribbon segment. Segments
    /// refresh the live slot anchored at `from` (a stationary stream must
    /// not brighten by stacking ribbons) and otherwise recycle any expired
    /// slot, so the live count stays bounded by the beam-slot cap.
    fn transient_segment(
        &mut self,
        api: &EngineApi,
        from: Vec3,
        to: Vec3,
        kind: SegmentKind,
        trail: [u8; 3],
    ) {
        let mut count = 0;
        let mut slot = None;
        for (index, beam) in self.beams.iter().enumerate() {
            let Some(until) = beam.expires else { continue };
            count += 1;
            if beam.origin.distance_squared(from) < 0.01 && beam.segment == Some(kind) {
                slot = Some(index);
                break;
            }
            if until <= self.time {
                slot = Some(index);
            }
        }
        if let Some(index) = slot {
            let beam = &mut self.beams[index];
            beam.start = Endpoint::Fixed(from);
            beam.end = Endpoint::Fixed(to);
            beam.origin = from;
            beam.on = true;
            beam.expires = Some(self.time + BEAM_LIFETIME);
            let tint = kind.tint(trail);
            if beam.segment != Some(kind) {
                let texture = kind.texture();
                // A recycled slot of another flavor: adopt the new look.
                // The new texture must be materialized before the width read
                // below and the next ribbon rebuild draw it.
                if !ensure_frame(
                    api,
                    &self.root,
                    &mut self.sprs,
                    &mut self.materialized,
                    texture,
                    0,
                ) {
                    beam.on = false;
                    beam.expires = Some(self.time);
                    return;
                }
                beam.segment = Some(kind);
                beam.texture = texture.into();
                beam.frame = 0;
                beam.tex_width = self
                    .sprs
                    .get(texture)
                    .and_then(|info| info.geometry.first())
                    .map_or(64.0, |g| g.width as f32);
                beam.half_width = kind.bolt_width() * 0.1;
                beam.noise = 0.;
                beam.tint = tint;
                beam.material = None;
            } else if beam.tint != tint {
                beam.tint = tint;
                beam.material = None;
            }
        } else if count < 128 {
            let kv = kind.keyvalues(trail);
            self.spawn_beam(api, usize::MAX, &kv, Some(Segment { from, to, kind }));
        }
    }

    /// Refresh (or create) the tracked spot in `slot`, keeping it alive one
    /// refresh window past `at`. Switching the slot to another sprite kind
    /// rebuilds its carrier entity in place.
    fn refresh_spot(
        &mut self,
        api: &EngineApi,
        slot: Option<Spot>,
        name: &str,
        at: Vec3,
        scale: f32,
        tint: [f32; 3],
    ) -> Option<Spot> {
        let until = self.time + BEAM_LIFETIME;
        let mut sprite = match slot {
            Some(spot)
                if spot
                    .sprite
                    .uris
                    .first()
                    .is_some_and(|uri| sprite_name_of(uri) == name) =>
            {
                spot.sprite
            }
            old => {
                if let Some(spot) = old {
                    api.client_world.destroy(spot.sprite.entity);
                }
                self.build_sprite(api, name, at, scale, tint, BEAM_LIFETIME)?
            }
        };
        sprite.move_to(api, at);
        Some(Spot { sprite, until })
    }

    /// Expire one spot past its refresh window; live spots animate in place.
    pub(super) fn tick_spots(&mut self, api: &EngineApi, dt: f32, eye: Vec3) {
        let spots = [self.dot.take(), self.energy_glow.take()];
        let mut update = |mut spot: Spot| {
            if self.time >= spot.until {
                api.client_world.destroy(spot.sprite.entity);
                return None;
            }
            self.update_sprite(api, &mut spot.sprite, dt, eye);
            Some(spot)
        };
        [self.dot, self.energy_glow] = spots.map(|spot| spot.and_then(&mut update));
    }

    /// Spawn one transient sprite into the shared pool (hard-capped, so
    /// emitters cannot grow host memory without bound).
    pub(super) fn spawn_transient(
        &mut self,
        api: &EngineApi,
        name: &str,
        at: Vec3,
        scale: f32,
        life: f32,
        delay: f32,
        velocity: Vec3,
        motion: Motion,
        tint: [f32; 3],
    ) {
        if self.transient.len() >= TRANSIENT_CAP {
            return;
        }
        let Some(sprite) = self.build_sprite(api, name, at, scale, tint, life) else {
            return;
        };
        self.transient.push(Transient {
            sprite,
            velocity,
            remaining: life,
            delay,
            age: 0.,
            motion,
        });
    }

    /// Construct the carrier sprite for one transient visual (and make its
    /// first frame available). `life` drives the animation rate.
    fn build_sprite(
        &mut self,
        api: &EngineApi,
        name: &str,
        at: Vec3,
        scale: f32,
        tint: [f32; 3],
        life: f32,
    ) -> Option<SpriteFx> {
        let info = spr_info(&self.root, &mut self.sprs, name)?;
        if info.geometry.is_empty() {
            return None;
        }
        let additive = info.additive || name == "spark1.spr" || name == "xfireball3.spr";
        // Quad meshes are cached by exact scale for the entire map.
        let scale = (scale * 16.).round().max(1.) / 16.;
        Some(SpriteFx {
            entity: api.client_world.spawn(),
            glow: false,
            const_glow: false,
            additive,
            target: None,
            origin: at,
            uris: info.uris.clone(),
            frame_pos: 0.,
            framerate: info.frame_count as f32 / life.max(0.001),
            play_once: false,
            playing: true,
            once_left: 0.,
            visible: true,
            applied: false,
            applied_uri: String::new(),
            scale,
            mesh: MeshHandle::INVALID,
            mesh_radius: 0.,
            tint,
            base_alpha: 1.,
            renderfx: 0,
            phase: 0.,
            bucket: u8::MAX,
        })
    }

    /// One bubble: rises at `rise` units/s with a seeded wobble for the full
    /// bubble lifetime.
    pub(super) fn spawn_bubble(
        &mut self,
        api: &EngineApi,
        at: Vec3,
        scale: f32,
        rise: f32,
        seed: u32,
    ) {
        self.spawn_transient(
            api,
            "bubble.spr",
            at,
            scale,
            BUBBLE_LIFE,
            0.,
            Vec3::Z * rise,
            Motion::Bubble { seed },
            [1.; 3],
        );
    }

    /// One funnel steam puff: rises and spreads away from the column axis,
    /// growing as it goes.
    pub(super) fn spawn_funnel_smoke(
        &mut self,
        api: &EngineApi,
        at: Vec3,
        scale: f32,
        rise: f32,
        seed: u32,
    ) {
        self.spawn_transient(
            api,
            "smoke.spr",
            at,
            scale,
            4.0,
            0.,
            Vec3::Z * rise,
            Motion::Funnel { seed },
            [0.2; 3],
        );
    }

    pub(super) fn tick_transient(&mut self, api: &EngineApi, dt: f32, eye: Vec3) {
        let mut effects = std::mem::take(&mut self.transient);
        effects.retain_mut(|fx| {
            fx.delay -= dt;
            if fx.delay > 0. {
                return true;
            }
            let s = &mut fx.sprite;
            let elapsed = dt.min(-fx.delay);
            if fx.remaining <= elapsed && s.applied {
                api.client_world.destroy(s.entity);
                return false;
            }
            match fx.motion {
                Motion::Drift => {
                    if !s.applied || fx.velocity != Vec3::ZERO {
                        s.move_to(api, s.origin + fx.velocity * elapsed);
                    }
                }
                Motion::Bubble { seed } => {
                    // Rise + a small slow wobble, seeded per bubble.
                    let phase = seed as f32 * (std::f32::consts::TAU / u32::MAX as f32);
                    let dx = (fx.age * 2.6 + phase).sin() * 2.5;
                    let dy = (fx.age * 3.4 + phase * 1.7).cos() * 1.8;
                    let rise = fx.velocity.z.max(6.0);
                    s.move_to(api, s.origin + Vec3::new(dx, dy, rise) * elapsed);
                }
                Motion::Funnel { seed } => {
                    // Rise, drifting outward from the axis: the column
                    // widens as the steam climbs.
                    let ang = seed as f32 * (std::f32::consts::TAU / u32::MAX as f32);
                    let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
                    let out = (fx.age * 8.0).min(20.0);
                    let rise = fx.velocity.z.max(20.0);
                    s.move_to(api, s.origin + (Vec3::Z * rise + dir * out) * elapsed);
                }
            }
            fx.age += elapsed;
            self.update_sprite(api, s, if s.applied { elapsed } else { 0. }, eye);
            fx.remaining -= elapsed;
            if !s.applied {
                api.client_world.destroy(s.entity);
                return false;
            }
            true
        });
        self.transient = effects;
    }
}

/// Casing for a `TempEntity::Muzzle` shell kind: model under the asset root,
/// side/up throw ranges (units/s) and flight time. `0` (none) and unknown
/// kinds eject nothing.
fn shell_casing(shell: u8) -> Option<(&'static str, (f32, f32), (f32, f32), f32)> {
    match shell {
        1 => Some(("models/shell.mdl", (50., 100.), (100., 150.), 2.5)),
        2 => Some(("models/shotgunshell.mdl", (30., 60.), (80., 120.), 3.0)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{kv_color, kv_f32};
    use super::*;

    #[test]
    fn shell_kinds_map_to_their_casings() {
        assert_eq!(shell_casing(0), None);
        assert_eq!(
            shell_casing(1).map(|(model, ..)| model),
            Some("models/shell.mdl")
        );
        assert_eq!(
            shell_casing(2).map(|(model, ..)| model),
            Some("models/shotgunshell.mdl")
        );
        assert_eq!(shell_casing(3), None);
        assert_eq!(shell_casing(u8::MAX), None);
    }

    #[test]
    fn segment_keyvalues_parse_to_their_direct_tints() {
        for kind in [
            SegmentKind::Beam,
            SegmentKind::Trail,
            SegmentKind::Energy { charged: true },
            SegmentKind::Energy { charged: false },
        ] {
            let color = [224u8, 224, 255];
            let kv = kind.keyvalues(color);
            let tint = kind.tint(color);
            // The spawn keyvalues parse back to the tint a slot refresh
            // applies directly, so both paths render the same ribbon.
            let rgb = kv_color(&kv, "rendercolor").unwrap();
            assert!((rgb[0] - tint[0]).abs() < 1e-6, "{kind:?}");
            assert!((rgb[1] - tint[1]).abs() < 1e-6, "{kind:?}");
            assert!((rgb[2] - tint[2]).abs() < 1e-6, "{kind:?}");
            let brightness = kv_f32(&kv, "renderamt", 0.0) / 255.0;
            assert!((brightness - tint[3]).abs() < 1e-6, "{kind:?}");
            // BoltWidth rides through unchanged (tenths of a unit).
            assert_eq!(kv_f32(&kv, "BoltWidth", 0.0), kind.bolt_width(), "{kind:?}");
            assert_eq!(kv_f32(&kv, "noise", 1.0), 0.0, "{kind:?}");
        }
    }

    #[test]
    fn trail_tints_follow_the_event_color() {
        let grey = SegmentKind::Trail.tint([255, 255, 255]);
        assert!((grey[0] - grey[2]).abs() < 1e-6);
        let blue = SegmentKind::Trail.tint([224, 224, 255]);
        assert!(blue[2] > blue[0], "blue-heavy trail tint");
        // Linear-light channels stay bounded for any event color bytes.
        for kind in [SegmentKind::Trail, SegmentKind::Energy { charged: true }] {
            for color in [[255u8, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]] {
                let tint = kind.tint(color);
                assert!(tint.iter().all(|c| (0.0..=1.0).contains(c)));
            }
        }
    }

    #[test]
    fn trail_colors_quantize_to_a_bounded_palette() {
        // Adjacent bytes share one palette step, so arbitrary event colors
        // cannot grow the beam-material cache beyond 16 levels per channel.
        assert_eq!(
            SegmentKind::Trail.tint([200, 200, 200]),
            SegmentKind::Trail.tint([205, 198, 202])
        );
        let mut steps = std::collections::HashSet::new();
        for byte in 0..=255u8 {
            let tint = SegmentKind::Trail.tint([byte, byte, byte]);
            steps.insert(tint[0].to_bits());
        }
        assert!(steps.len() <= 16, "{} distinct steps", steps.len());
    }
}
