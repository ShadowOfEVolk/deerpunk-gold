use crate::{
    logic::{flags, Logic, Seat},
    ride::{is_sandbox, next_map, sandbox_entities},
    walk::{Movement, Walk, EYE, HALF},
};
use glam::{Quat, Vec3};
use gold_bsp_common::{
    entities_from_bytes, model_bounds_from_bytes, parse_vec3_str, EntityKv, PlayerHulls,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub fn origin(e: &EntityKv) -> Vec3 {
    e.get("origin")
        .and_then(|s| parse_vec3_str(s))
        .map(Vec3::from_array)
        .unwrap_or_default()
}

pub fn model(e: &EntityKv) -> Option<u32> {
    e.get("model")?.strip_prefix('*')?.parse().ok()
}

pub struct Transfer {
    pub path: PathBuf,
    landmark: String,
    passenger: Passenger,
    movement: Movement,
    actors: Vec<EntityKv>,
}

enum Passenger {
    Riding { train: Vec3, seat: Seat },
    Walking { eye: Vec3, yaw: f32 },
}

pub(crate) fn overlaps(center: Vec3, half: Vec3, mins: Vec3, maxs: Vec3) -> bool {
    (center + half).cmpge(mins).all() && (center - half).cmple(maxs).all()
}

struct Exit {
    map: String,
    landmark: String,
    mins: Vec3,
    maxs: Vec3,
    touch: bool,
    arriving: bool,
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Volume {
    entity: usize,
    lo: Vec3,
    hi: Vec3,
}

impl Volume {
    fn bounds(&self, entities: &[EntityKv], logic: &Logic) -> (Vec3, Vec3) {
        let e = &entities[self.entity];
        let (pos, q) = model(e)
            .and_then(|m| logic.pose(m))
            .unwrap_or_else(|| (origin(e), Quat::IDENTITY));
        let center = pos + q * ((self.lo + self.hi) * 0.5);
        let half = glam::Mat3::from_quat(q).abs() * ((self.hi - self.lo) * 0.5);
        (center - half, center + half)
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Trigger {
    zone: Volume,
    flags: u32,
    wait: f32,
    cooldown: f32,
    armed: bool,
    destination: Option<(Vec3, f32)>,
}

/// Only mutable simulation state; geometry and collision trees stay resident.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Checkpoint {
    logic: Logic,
    movement: Movement,
    triggers: Vec<Trigger>,
    arriving: Vec<bool>,
}

pub struct Level {
    pub path: PathBuf,
    pub entities: Vec<EntityKv>,
    pub bsp_crc: u32,
    pub bsp_entity_count: usize,
    bounds: HashMap<u32, (Vec3, Vec3)>,
    transitions: HashMap<String, Vec<Volume>>,
    pub logic: Logic,
    pub walk: Walk,
    triggers: Vec<Trigger>,
    pushables: Vec<Volume>,
    automatic: Vec<Volume>,
    usable: Vec<Volume>,
    exits: Vec<Exit>,
    autosave: bool,
    damage_zones: Vec<Volume>,
}

fn landmark(entities: &[EntityKv], name: &str) -> Result<Vec3, String> {
    entities
        .iter()
        .find(|e| {
            e.get("classname").is_some_and(|s| s == "info_landmark")
                && e.get("targetname").is_some_and(|s| s == name)
        })
        .map(origin)
        .ok_or_else(|| format!("missing info_landmark {name}"))
}

impl Level {
    pub fn load(path: &Path, transfer: Option<&Transfer>) -> Result<Self, String> {
        Self::load_with(path, transfer, |_| {})
    }

    /// [`Self::load`] with a game hook: `configure` applies instance defaults
    /// without changing source indices before [`Logic`] and [`Walk`]
    /// are constructed from it. The native sandbox world (`maps/sandbox.bsp`
    /// that is not on disk) needs no BSP: a flat floor at z=0 comes with the
    /// collision hulls and only the spawn entities are declared.
    pub fn load_with(
        path: &Path,
        transfer: Option<&Transfer>,
        configure: impl FnOnce(&mut [EntityKv]),
    ) -> Result<Self, String> {
        let (mut entities, bounds, crc, hulls) = if is_sandbox(path) {
            (
                sandbox_entities(),
                HashMap::new(),
                0,
                PlayerHulls::flat_floor(),
            )
        } else {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let bounds: HashMap<_, _> = model_bounds_from_bytes(&bytes)?
                .into_iter()
                .enumerate()
                .map(|(i, (lo, hi))| (i as u32, (Vec3::from_array(lo), Vec3::from_array(hi))))
                .collect();
            let hulls = PlayerHulls::from_bytes(&bytes)?;
            let crc = crc32fast::hash(&bytes);
            (entities_from_bytes(&bytes)?, bounds, crc, hulls)
        };
        let bsp_entity_count = entities.len();
        configure(&mut entities);
        let mut logic = Logic::new(&entities, &bounds)?;
        if let Some(t) = transfer {
            let base = landmark(&entities, &t.landmark)?;
            match &t.passenger {
                Passenger::Riding { train, seat } => logic.restore(base + *train, seat),
                Passenger::Walking { eye, yaw } => logic.restore_on_foot(base + *eye, *yaw),
            }
            // A script can refer to an actor carried across a landmark rather
            // than declaring a second copy of it in the destination BSP.
            for actor in &t.actors {
                let Some(name) = actor.get("targetname") else {
                    continue;
                };
                if !entities.iter().any(|e| e.get("m_iszEntity") == Some(name))
                    || entities.iter().any(|e| e.get("targetname") == Some(name))
                {
                    continue;
                }
                let mut actor = actor.clone();
                let p = origin(&actor) + base;
                actor.insert("origin".into(), format!("{} {} {}", p.x, p.y, p.z));
                entities.push(actor);
            }
        }
        let exits = entities
            .iter()
            .filter_map(|e| {
                if e.get("classname")? != "trigger_changelevel" {
                    return None;
                }
                let &(mins, maxs) = bounds.get(&model(e)?)?;
                let flags = flags(e);
                let map = e.get("map")?.clone();
                let landmark = e.get("landmark")?.clone();
                Some(Exit {
                    arriving: transfer.is_some_and(|t| t.landmark == landmark),
                    map,
                    landmark,
                    mins,
                    maxs,
                    touch: flags & 2 == 0,
                })
            })
            .collect();
        let mut triggers = Vec::new();
        let mut automatic = Vec::new();
        let mut usable = Vec::new();
        let mut pushables = Vec::new();
        let mut damage_zones = Vec::new();
        let mut transitions = HashMap::<String, Vec<Volume>>::new();
        for (entity, e) in entities.iter().enumerate() {
            let Some(&(lo, hi)) = model(e).and_then(|m| bounds.get(&m)) else {
                continue;
            };
            let zone = Volume { entity, lo, hi };
            let bits = flags(e);
            let class = e.get("classname").map(String::as_str).unwrap_or_default();
            match class {
                "func_door" | "func_door_rotating" if !e.contains_key("targetname") => {
                    if bits & 256 == 0 {
                        automatic.push(zone);
                    } else {
                        usable.push(zone);
                    }
                }
                "func_button" | "func_rot_button" if bits & 256 != 0 => automatic.push(zone),
                "func_button"
                | "func_rot_button"
                | "momentary_rot_button"
                | "func_healthcharger"
                | "func_recharge" => usable.push(zone),
                "trigger_transition" => {
                    if let Some(name) = e.get("targetname") {
                        transitions.entry(name.clone()).or_default().push(zone);
                    }
                }
                "func_pushable" => pushables.push(zone),
                "trigger_hurt" => damage_zones.push(zone),
                "trigger_once" | "trigger_multiple" | "trigger_teleport" | "trigger_autosave" => {
                    let destination = if class == "trigger_teleport" {
                        let Some(name) = e.get("target") else {
                            continue;
                        };
                        let Some(dest) = entities
                            .iter()
                            .find(|other| other.get("targetname") == Some(name))
                        else {
                            continue;
                        };
                        let angle = dest
                            .get("angle")
                            .and_then(|a| a.parse::<f32>().ok())
                            .unwrap_or_default();
                        Some((origin(dest) + Vec3::Z * (HALF.z + 1.), angle.to_radians()))
                    } else {
                        None
                    };
                    let wait = match class {
                        "trigger_multiple" => {
                            e.get("wait").and_then(|v| v.parse().ok()).unwrap_or(0.2)
                        }
                        "trigger_teleport" => 0.,
                        _ => -1.,
                    };
                    triggers.push(Trigger {
                        zone,
                        flags: bits,
                        wait,
                        cooldown: 0.,
                        armed: true,
                        destination,
                    });
                }
                _ => {}
            }
        }
        let mut walk = Walk::new(hulls, &entities, &bounds);
        if let Some(t) = transfer {
            walk.restore_movement(t.movement);
        }
        walk.snap_to_floor(&mut logic);
        Ok(Self {
            path: path.into(),
            bsp_crc: crc,
            bsp_entity_count,
            bounds,
            transitions,
            entities,
            logic,
            exits,
            walk,
            triggers,
            automatic,
            usable,
            pushables,
            autosave: false,
            damage_zones,
        })
    }

    pub fn model_bounds(&self, id: u32) -> Option<(Vec3, Vec3)> {
        self.bounds.get(&id).copied()
    }

    pub fn touches(&self, index: usize, center: Vec3, half: Vec3) -> bool {
        let Some((lo, hi)) = model(&self.entities[index]).and_then(|m| self.model_bounds(m)) else {
            return false;
        };
        let (lo, hi) = Volume {
            entity: index,
            lo,
            hi,
        }
        .bounds(&self.entities, &self.logic);
        overlaps(center, half, lo, hi)
    }

    pub fn touching_damage(&self) -> impl Iterator<Item = usize> + '_ {
        let center = self.logic.eye() - self.walk.eye_offset();
        let half = self.walk.half();
        self.damage_zones
            .iter()
            .filter_map(move |zone| overlaps(center, half, zone.lo, zone.hi).then_some(zone.entity))
    }

    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            logic: self.logic.clone(),
            movement: self.walk.movement(),
            triggers: self.triggers.clone(),
            arriving: self.exits.iter().map(|e| e.arriving).collect(),
        }
    }

    pub fn restore_checkpoint(&mut self, state: &Checkpoint) {
        self.logic.clone_from(&state.logic);
        self.triggers.clone_from(&state.triggers);
        for (exit, &arriving) in self.exits.iter_mut().zip(&state.arriving) {
            exit.arriving = arriving;
        }
        self.autosave = false;
        self.walk.restore_movement(state.movement);
    }

    /// Keep spent triggers in source order so an inspector can re-arm one.
    pub fn touch_state(&self, source: usize) -> Option<(bool, f32, f32)> {
        let i = self
            .triggers
            .binary_search_by_key(&source, |t| t.zone.entity)
            .ok()?;
        let t = &self.triggers[i];
        Some((t.armed, t.wait, t.cooldown))
    }

    pub fn set_touch_state(&mut self, source: usize, armed: bool, wait: f32, cooldown: f32) {
        if let Ok(i) = self
            .triggers
            .binary_search_by_key(&source, |t| t.zone.entity)
        {
            let t = &mut self.triggers[i];
            t.armed = armed;
            t.wait = wait;
            t.cooldown = cooldown.max(0.);
        }
    }

    pub fn take_autosave(&mut self) -> bool {
        std::mem::take(&mut self.autosave)
    }

    /// Resume a visited level without restarting timers or respawning pickups.
    pub fn arrive(&mut self, transfer: &Transfer) -> Result<(), String> {
        let base = landmark(&self.entities, &transfer.landmark)?;
        match &transfer.passenger {
            Passenger::Riding { train, seat } => self.logic.restore(base + *train, seat),
            Passenger::Walking { eye, yaw } => self.logic.restore_on_foot(base + *eye, *yaw),
        }
        for exit in &mut self.exits {
            exit.arriving = exit.landmark == transfer.landmark;
        }
        self.walk.restore_movement(transfer.movement);
        self.walk.snap_to_floor(&mut self.logic);
        Ok(())
    }

    /// Select the nearest visible part of a usable brush, not its (often buried) pivot.
    pub fn use_target(&self, look: f32, pitch: f32) -> Option<usize> {
        let eye = self.logic.eye();
        let yaw = self.logic.yaw() + look;
        let facing = Vec3::new(
            yaw.cos() * pitch.cos(),
            yaw.sin() * pitch.cos(),
            pitch.sin(),
        );
        let mut best = None;
        let mut score = f32::NEG_INFINITY;
        for zone in &self.usable {
            let e = &self.entities[zone.entity];
            if !self.logic.enabled(e) {
                continue;
            }
            let (lo, hi) = zone.bounds(&self.entities, &self.logic);
            let point = eye.clamp(lo, hi);
            let delta = point - eye;
            let distance = delta.length();
            if distance > 72. {
                continue;
            }
            let aim = facing.dot(delta.normalize_or_zero());
            let merit = aim - distance * 0.002;
            if aim >= 0.65 && merit > score && self.walk.use_clear(&self.logic, point, model(e)?) {
                best = Some(zone.entity);
                score = merit;
            }
        }
        best
    }

    pub fn step(&mut self, dt: f32) {
        self.step_world(dt);
        self.walk.settle(&mut self.logic, dt);
    }

    /// Trigger volumes, the support snapshot and mover physics — no player
    /// integration. A server that ticks timed commands separately calls
    /// this once per frame, then runs `walk.settle` + `walk.cmd_drive` per
    /// command with the command duration (`settle` drains the crate carry
    /// itself, so later commands never carry twice).
    pub fn step_world(&mut self, dt: f32) {
        self.prepare_player(dt);
        self.advance_movers(dt);
    }

    /// Touch volumes and snapshot the active pawn's support. Advance shared
    /// cooldowns on the first pawn only (pass zero for subsequent pawns).
    pub fn prepare_player(&mut self, dt: f32) {
        let center = self.logic.eye() - self.walk.eye_offset();
        let half = self.walk.half();
        for zone in &self.automatic {
            let (lo, hi) = zone.bounds(&self.entities, &self.logic);
            let margin = Vec3::splat(2.);
            if overlaps(center, half, lo - margin, hi + margin)
                && self.logic.enabled(&self.entities[zone.entity])
            {
                self.logic.activate(zone.entity);
            }
        }
        let mut teleported = false;
        for t in &mut self.triggers {
            if !t.armed {
                continue;
            }
            t.cooldown = (t.cooldown - dt).max(0.);
            if t.cooldown > 0. {
                continue;
            }
            let Volume { entity, lo, hi } = t.zone;
            let player = t.flags & 2 == 0 && !teleported && overlaps(center, half, lo, hi);
            let pushed = t.flags & 4 != 0
                && self.pushables.iter().any(|b| {
                    let (min, max) = b.bounds(&self.entities, &self.logic);
                    min.cmple(hi).all()
                        && max.cmpge(lo).all()
                        && model(&self.entities[b.entity]).is_some_and(|m| self.logic.solid(m))
                });
            if !player && !pushed {
                continue;
            }
            let e = &self.entities[entity];
            if !self.logic.enabled(e) {
                continue;
            }
            if let Some((pos, yaw)) = t.destination {
                if player {
                    self.logic.restore_on_foot(pos + EYE, yaw);
                    self.walk.reset();
                    teleported = true;
                }
            } else if e.get("classname").is_some_and(|c| c == "trigger_autosave") {
                self.autosave = true;
            } else {
                self.logic.activate(entity);
            }
            t.cooldown = t.wait.max(0.);
            t.armed = t.wait >= 0.;
        }
        self.walk.before_player(&self.logic);
    }

    /// Once per server tick, after all pawns have touched the old poses.
    pub fn advance_movers(&mut self, dt: f32) {
        self.walk.before_crates(&self.logic);
        self.logic.step(dt);
    }

    pub fn transition(&mut self) -> Result<Option<Transfer>, String> {
        let fired = self.logic.take_changelevel();
        let eye = self.logic.eye();
        let center = eye - self.walk.eye_offset();
        let half = self.walk.half();
        for exit in &mut self.exits {
            if exit.arriving && !overlaps(center, half, exit.mins, exit.maxs) {
                exit.arriving = false;
            }
        }
        let Some(exit) = self.exits.iter().find(|exit| {
            if let Some(volumes) = self.transitions.get(&exit.landmark) {
                if !volumes.iter().any(|v| overlaps(center, half, v.lo, v.hi)) {
                    return false;
                }
            }
            fired.as_ref().map_or_else(
                || exit.touch && !exit.arriving && overlaps(center, half, exit.mins, exit.maxs),
                |name| name == &exit.map,
            )
        }) else {
            return Ok(None);
        };
        let base = landmark(&self.entities, &exit.landmark)?;
        let actors = self
            .entities
            .iter()
            .filter(|e| {
                e.get("classname")
                    .is_some_and(|c| c.starts_with("monster_"))
                    && e.contains_key("targetname")
                    && self
                        .transitions
                        .get(&exit.landmark)
                        .map_or(true, |volumes| {
                            volumes
                                .iter()
                                .any(|v| overlaps(origin(e) + Vec3::Z * HALF.z, HALF, v.lo, v.hi))
                        })
            })
            .map(|e| {
                let mut actor = e.clone();
                let p = origin(&actor) - base;
                actor.insert("origin".into(), format!("{} {} {}", p.x, p.y, p.z));
                actor
            })
            .collect();
        Ok(Some(Transfer {
            path: next_map(&self.path, &exit.map)?,
            landmark: exit.landmark.clone(),
            movement: self.walk.movement(),
            passenger: match (self.logic.train_origin(), self.logic.seat()) {
                (Some(train), Some(seat)) => Passenger::Riding {
                    train: train - base,
                    seat,
                },
                _ => Passenger::Walking {
                    eye: eye - base,
                    yaw: self.logic.yaw(),
                },
            },
            actors,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;
    // Opt-in integration check against an installed campaign. No game data in Git.
    #[test]
    fn riding_across_landmarks_reaches_the_arrival_platform() {
        let Some(root) = std::env::var_os("GOLD_GAMEDIR") else {
            return;
        };
        let mut path = PathBuf::from(root).join("maps/c0a0.bsp");
        if !path.is_file() {
            return;
        }
        let mut transfer = None;
        let mut initial_seat = None;
        for expected in ["c0a0a", "c0a0b", "c0a0c", "c0a0d", "c0a0e"] {
            let mut level = Level::load(&path, transfer.as_ref()).unwrap();
            if transfer.is_none() {
                // Half stick keeps the turn inside the aisle, clear of the seats.
                let start = level.logic.eye();
                for _ in 0..8 {
                    level.walk.advance(&mut level.logic, -0.5, 0., 0., 1. / 60.);
                }
                let travel = level.logic.eye().x - start.x;
                assert!(
                    travel > 0. && travel < 160. * 8. / 60.,
                    "accelerating: {travel}"
                );
                for _ in 0..60 {
                    level.walk.advance(&mut level.logic, 0., 0.5, 0., 1. / 60.);
                }
                let side = level.logic.eye().y - level.logic.train_origin().unwrap().y;
                assert!((45. ..55.).contains(&side), "side wall: {side}");
            }
            let seat = Quat::from_rotation_z(-level.logic.yaw())
                * (level.logic.eye() - level.logic.train_origin().unwrap());
            assert!(seat.distance(*initial_seat.get_or_insert(seat)) < 0.01);
            let mut trail = Vec::new();
            transfer = (0..60 * 180).find_map(|tick| {
                level.step(1. / 60.);
                if tick % 600 == 0 {
                    trail.push(level.logic.train_origin());
                }
                level.transition().unwrap()
            });
            let t = transfer
                .as_ref()
                .unwrap_or_else(|| panic!("stuck on {}: {trail:?}", path.display()));
            assert_eq!(t.path.file_stem().unwrap(), expected);
            path = t.path.clone();
        }
        let mut last = Level::load(&path, transfer.as_ref()).unwrap();
        let pos = last.logic.eye();
        for _ in 0..600 {
            last.step(1. / 60.);
        }
        assert!(pos.distance(last.logic.eye()) < 1.0);
        let train = last.logic.train_origin().unwrap();
        let seat = Quat::from_rotation_z(-last.logic.yaw()) * (last.logic.eye() - train);
        assert!(seat.distance(initial_seat.unwrap()) < 0.01);
        let end = last
            .entities
            .iter()
            .find(|e| e.get("targetname").is_some_and(|n| n == "lower110"))
            .unwrap();
        assert!(train.distance(origin(end)) < 5.);

        // Align with the opening after the sideways drift during acceleration.
        let door = last
            .entities
            .iter()
            .find(|e| e.get("targetname").is_some_and(|s| s == "traindoor"))
            .unwrap();
        let door_y = last.logic.pose(model(door).unwrap()).unwrap().0.y;
        for _ in 0..90 {
            last.step(1. / 60.);
            let delta = door_y - last.logic.eye().y;
            let forward = (delta * last.logic.yaw().sin() / 24.).clamp(-1., 1.) * 0.5;
            last.walk
                .advance(&mut last.logic, forward, 0., 0., 1. / 60.);
        }
        assert!((last.logic.eye().y - door_y).abs() < 2.);
        // The sliding door is a separate brush; its closed and open poses
        // must block and then admit the very same movement command.
        let walk_out = |level: &mut Level| {
            for _ in 0..30 {
                level.step(1. / 60.);
                level.walk.advance(&mut level.logic, 0., 0.5, 0., 1. / 60.);
            }
        };
        walk_out(&mut last);
        // The closed door's sill can become the supporting brush.
        assert!(
            (train.x - 60. ..train.x - 52.).contains(&last.logic.eye().x),
            "expected to stop at the door, got {:?}",
            last.logic.eye()
        );
        last.logic.fire("traindoormm");
        for _ in 0..240 {
            last.step(1. / 60.);
        }
        walk_out(&mut last);
        assert!(
            last.logic.train_origin().is_none(),
            "stuck in car at {:?}",
            last.logic.eye()
        );
        let platform = last.logic.eye();
        assert!(
            platform.x < train.x - 100. && (platform.z + 189.).abs() < 1.,
            "{platform:?}"
        );

        // Walk around the end of the railing, then west to the entrance.
        for _ in 0..45 {
            last.step(1. / 60.);
            last.walk.advance(&mut last.logic, -0.5, 0., 0., 1. / 60.);
        }
        for _ in 0..300 {
            last.step(1. / 60.);
            last.walk.advance(&mut last.logic, 0., 0.5, 0., 1. / 60.);
        }
        assert!(
            last.logic.take_signals().any(|s| s == "barnwalk3"),
            "missed platform trigger at {:?}",
            last.logic.eye()
        );
        // Complete the guard's script, walk through the opening and let
        // the airlock's delayed changelevel fire without a train.
        last.logic.fire("entrymm");
        for _ in 0..800 {
            last.step(1. / 60.);
        }
        for _ in 0..240 {
            last.step(1. / 60.);
            last.walk.advance(&mut last.logic, 0., 0.5, 0., 1. / 60.);
        }
        for _ in 0..250 {
            last.step(1. / 60.);
        }
        let next = last
            .transition()
            .unwrap()
            .unwrap_or_else(|| panic!("stuck at {:?}", last.logic.eye()));
        assert_eq!(next.path.file_stem().unwrap(), "c1a0");
        let offset = last.logic.eye() - landmark(&last.entities, &next.landmark).unwrap();
        let mut entry = Level::load(&next.path, Some(&next)).unwrap();
        let restored = entry.logic.eye() - landmark(&entry.entities, &next.landmark).unwrap();
        assert!(restored.truncate().distance(offset.truncate()) < 0.01);
        assert!(entry.transition().unwrap().is_none());
    }

    fn sandbox_path() -> PathBuf {
        std::env::temp_dir()
            .join(format!("gold-sandbox-{}", std::process::id()))
            .join("maps/sandbox.bsp")
    }

    // The no-BSP sandbox: a virtual maps/sandbox.bsp loads a native empty
    // world, grounds the player on the flat floor at z=0 facing +X, and
    // never touches the filesystem for a BSP.
    #[test]
    fn sandbox_loads_without_a_bsp_and_grounds_the_player() {
        let path = sandbox_path();
        assert!(is_sandbox(&path));
        let mut level = Level::load(&path, None).unwrap();
        assert!(!path.is_file(), "no fake sandbox file may be created");
        assert_eq!(level.bsp_entity_count, 2);
        assert_eq!(level.bsp_crc, 0);
        assert!(level.logic.train_origin().is_none());
        for _ in 0..10 {
            level.step(1. / 60.);
        }
        let eye = level.logic.eye();
        assert!(
            (eye.z - HALF.z - EYE.z).abs() < 0.1,
            "eye above floor: {eye:?}"
        );
        assert!((level.logic.yaw()).abs() < 1e-6, "facing +X");
        for _ in 0..30 {
            level.step(1. / 60.);
            level.walk.advance(&mut level.logic, 0.5, 0., 0., 1. / 60.);
        }
        let moved = level.logic.eye().x - eye.x;
        assert!(moved > 40., "ran along +X: {moved}");
        let grounded = level.logic.eye();
        assert!(
            (grounded.z - HALF.z - EYE.z).abs() < 0.1,
            "still on the floor: {grounded:?}"
        );
    }

    // `load_with` rewrites the entity list before Logic and Walk are built:
    // moving the spawn moves the player, and the BSP entity count stays the
    // parsed (pre-configure) count.
    #[test]
    fn load_with_configures_entities_before_the_simulation() {
        let path = sandbox_path();
        let level = Level::load_with(&path, None, |entities| {
            let spawn = entities
                .iter_mut()
                .find(|e| e.get("classname").map(String::as_str) == Some("info_player_start"))
                .expect("sandbox spawn present");
            spawn.insert("origin".to_owned(), "256 0 37".to_owned());
        })
        .unwrap();
        assert_eq!(level.bsp_entity_count, 2);
        let mut level = level;
        for _ in 0..10 {
            level.step(1. / 60.);
        }
        let eye = level.logic.eye();
        assert!((eye.x - 256.).abs() < 2., "configured spawn: {eye:?}");
    }
}
