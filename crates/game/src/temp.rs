//! Transient, map-local events transported over the gamelibs' RideSignal.
//! Entity indices refer to the BSP lump, never to host-side ECS handles.
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Persistent sources refresh before the ribbon expires, allowing for tick jitter.
pub const BEAM_REFRESH: f32 = 0.2;
pub const BEAM_LIFETIME: f32 = BEAM_REFRESH + 0.05;

/// Blood fluid kind carried with organic hit effects. Mechanical actors
/// bleed nothing: their hits emit a metallic spark impact instead.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum BloodColor {
    /// Humans and most creatures (reference `BLOOD_COLOR_RED`).
    #[default]
    Red,
    /// Xen creatures (reference `BLOOD_COLOR_YELLOW`).
    Yellow,
}

impl BloodColor {
    /// Linear RGB tint for the spray sprite, which stores intensity only.
    pub fn tint(self) -> [f32; 3] {
        match self {
            Self::Red => [0.72, 0.012, 0.006],
            Self::Yellow => [1.0, 0.92, 0.25],
        }
    }

    /// sRGB ink for monochrome decal artwork, matching the decal WAD's own
    /// red ink (`{blood1` palette slot 255 is `(105, 6, 6)`).
    pub fn ink(self) -> [f32; 3] {
        match self {
            Self::Red => [0.41, 0.024, 0.024],
            Self::Yellow => [0.63, 0.55, 0.08],
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub enum Mark {
    Bullet,
    Scorch,
    Blood(BloodColor),
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub enum TempEntity<'a> {
    /// World-space hit and normal; model zero is static world geometry.
    Decal(Mark, u32, Vec3, Vec3),
    Laser {
        source: usize,
        end: Vec3,
        sparks: bool,
    },
    Beam {
        from: Vec3,
        to: Vec3,
    },
    /// Refreshed RPG laser spot; sent while the sighted beam is live, and
    /// the client keeps the dot only for a refresh window past the last
    /// event.
    Dot(Vec3),
    /// One projectile-trail segment crossed this tick, in the projectile's
    /// own smoke color (sRGB, 0–255 per channel).
    Trail {
        from: Vec3,
        to: Vec3,
        color: [u8; 3],
    },
    /// Weapon energy discharge. `charged` selects the wide hot orange beam
    /// of a stored-charge shot, otherwise the thin blue stream; `continuous`
    /// streams refresh their beam and end glow until they stop.
    Energy {
        from: Vec3,
        to: Vec3,
        charged: bool,
        continuous: bool,
    },
    /// Gun flash at `at`. `right` is the muzzle's right axis so the client
    /// can throw the casing sideways; `shell` picks it: 0 none, 1 brass,
    /// 2 shotgun.
    Muzzle {
        at: Vec3,
        right: Vec3,
        shell: u8,
    },
    Sparks(Vec3),
    Blood(Vec3, BloodColor),
    Explosion {
        at: Vec3,
        magnitude: f32,
        flags: u32,
    },
    Fragments {
        at: Vec3,
        velocity: Vec3,
        spread: f32,
        count: u32,
        life: f32,
        #[serde(borrow)]
        model: std::borrow::Cow<'a, str>,
    },
}

impl<'a> TempEntity<'a> {
    pub fn send(&self, send: &mut impl FnMut(&str) -> Result<(), String>) -> Result<(), String> {
        let mut bytes = Vec::with_capacity(160);
        bytes.extend_from_slice(b"te:");
        serde_json::to_writer(&mut bytes, self).map_err(|e| e.to_string())?;
        send(std::str::from_utf8(&bytes).map_err(|e| e.to_string())?)
    }

    pub fn decode(payload: &'a str) -> Option<Self> {
        serde_json::from_str(payload).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Roundtrip one event over the actual `te:` wire encoding. `decode`
    /// borrows the wire, so assertions run against the borrowed decode.
    fn roundtrip(event: TempEntity<'static>, expect: impl FnOnce(TempEntity<'_>)) {
        let mut wire = String::new();
        event
            .send(&mut |payload| {
                wire.push_str(payload);
                Ok(())
            })
            .unwrap();
        let payload = wire.strip_prefix("te:").unwrap();
        expect(TempEntity::decode(payload).unwrap_or_else(|| panic!("undecodable {payload}")));
    }

    #[test]
    fn blood_effects_carry_their_fluid_through_the_wire() {
        for fluid in [BloodColor::Red, BloodColor::Yellow] {
            roundtrip(
                TempEntity::Blood(Vec3::new(1., 2., 3.), fluid),
                |decoded| match decoded {
                    TempEntity::Blood(at, color) => {
                        assert_eq!(at, Vec3::new(1., 2., 3.));
                        assert_eq!(color, fluid);
                    }
                    other => panic!("decoded {other:?}"),
                },
            );
            roundtrip(
                TempEntity::Decal(Mark::Blood(fluid), 7, Vec3::ZERO, Vec3::Z),
                |decoded| match decoded {
                    TempEntity::Decal(Mark::Blood(color), model, _, _) => {
                        assert_eq!(color, fluid);
                        assert_eq!(model, 7);
                    }
                    other => panic!("decoded {other:?}"),
                },
            );
        }
    }

    #[test]
    fn fluids_keep_distinct_render_colors() {
        assert_ne!(BloodColor::Red.tint(), BloodColor::Yellow.tint());
        assert_ne!(BloodColor::Red.ink(), BloodColor::Yellow.ink());
        // Red fluid reads red, yellow fluid reads yellow.
        let [r, g, b] = BloodColor::Red.tint();
        assert!(r > g * 10. && r > b * 10., "red tint {r} {g} {b}");
        let [r, g, _] = BloodColor::Yellow.tint();
        assert!(g >= r * 0.8, "yellow tint {r} {g}");
    }

    #[test]
    fn weapon_fx_events_survive_the_wire() {
        roundtrip(
            TempEntity::Dot(Vec3::new(4., 5., 6.)),
            |decoded| match decoded {
                TempEntity::Dot(at) => assert_eq!(at, Vec3::new(4., 5., 6.)),
                other => panic!("decoded {other:?}"),
            },
        );
        roundtrip(
            TempEntity::Trail {
                from: Vec3::new(10., 0., 64.),
                to: Vec3::new(10., 8., 62.),
                color: [224, 224, 255],
            },
            |decoded| match decoded {
                TempEntity::Trail { from, to, color } => {
                    assert_eq!(from, Vec3::new(10., 0., 64.));
                    assert_eq!(to, Vec3::new(10., 8., 62.));
                    assert_eq!(color, [224, 224, 255]);
                }
                other => panic!("decoded {other:?}"),
            },
        );
        roundtrip(
            TempEntity::Energy {
                from: Vec3::new(1., 2., 3.),
                to: Vec3::new(30., 2., 3.),
                charged: true,
                continuous: false,
            },
            |decoded| match decoded {
                TempEntity::Energy {
                    from,
                    to,
                    charged,
                    continuous,
                } => {
                    assert_eq!(from, Vec3::new(1., 2., 3.));
                    assert_eq!(to, Vec3::new(30., 2., 3.));
                    assert!(charged && !continuous);
                }
                other => panic!("decoded {other:?}"),
            },
        );
        roundtrip(
            TempEntity::Energy {
                from: Vec3::ZERO,
                to: Vec3::new(0., 0., -12.),
                charged: false,
                continuous: true,
            },
            |decoded| match decoded {
                TempEntity::Energy {
                    charged,
                    continuous,
                    ..
                } => {
                    assert!(!charged && continuous);
                }
                other => panic!("decoded {other:?}"),
            },
        );
        roundtrip(
            TempEntity::Muzzle {
                at: Vec3::new(320., 128., 48.),
                right: Vec3::new(0., 1., 0.),
                shell: 2,
            },
            |decoded| match decoded {
                TempEntity::Muzzle { at, right, shell } => {
                    assert_eq!(at, Vec3::new(320., 128., 48.));
                    assert_eq!(right, Vec3::new(0., 1., 0.));
                    assert_eq!(shell, 2);
                }
                other => panic!("decoded {other:?}"),
            },
        );
        roundtrip(
            TempEntity::Muzzle {
                at: Vec3::ZERO,
                right: Vec3::X,
                shell: 1,
            },
            |decoded| match decoded {
                TempEntity::Muzzle { shell, .. } => assert_eq!(shell, 1),
                other => panic!("decoded {other:?}"),
            },
        );
    }
}
