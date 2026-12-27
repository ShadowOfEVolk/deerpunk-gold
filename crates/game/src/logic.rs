//! Brush-space poses in GoldSrc units. The rider is attached to the train,
//! not a separately integrated approximation of its trajectory.
use crate::level::{model, origin};
use glam::{Quat, Vec3};
use gold_bsp_common::{parse_vec3_str, EntityKv};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

mod movers;
use movers::{Cab, Pendulum, Target};
type Pose = (Vec3, Quat);
fn get<'a>(e: &'a EntityKv, k: &str) -> &'a str {
    e.get(k).map_or("", String::as_str)
}
pub(crate) fn num(e: &EntityKv, k: &str, default: f32) -> f32 {
    get(e, k)
        .parse::<f32>()
        .ok()
        .filter(|x| x.is_finite())
        .unwrap_or(default)
}
pub(crate) fn flags(e: &EntityKv) -> u32 {
    get(e, "spawnflags").parse().unwrap_or(0)
}
fn yaw(e: &EntityKv) -> f32 {
    parse_vec3_str(get(e, "angles"))
        .map_or_else(|| num(e, "angle", 0.), |v| v[1])
        .to_radians()
}
fn heading(v: Vec3) -> f32 {
    v.y.atan2(v.x)
}

#[derive(Clone, Serialize, Deserialize)]
struct Node {
    pos: Vec3,
    next: Option<usize>,
    previous: Option<usize>,
    // Targetname, kept for matching route positions across maps.
    name: String,
    speed: f32,
    wait: f32,
    message: String,
    dead_end: String,
    once: bool,
    // A teleport destination replaces the leg leading to it with a snap.
    teleport: bool,
    // A corner that stops the train until it is triggered again.
    retrigger: bool,
    track: bool,
}
#[derive(Clone, Serialize, Deserialize)]
struct Train {
    model: u32,
    cab: Option<Cab>,
    target: Option<Target>,
    node: usize,
    offset: Vec3,
    speed: f32,
    // Plain trains resume at the last corner speed. For a tracktrain
    // this stays at the authored throttle ceiling.
    cruise: f32,
    wheelbase: f32,
    wait: f32,
    pose: Pose,
    lift: Option<usize>,
    global: String,
    sound: u8,
    volume: f32,
}
#[derive(Clone, Serialize, Deserialize)]
struct Lift {
    model: u32,
    top: usize,
    bottom: usize,
    origin: Vec3,
    travel: Vec3,
    turn: f32,
    duration: f32,
    fraction: f32,
    train: usize,
    automatic: bool,
    moving: bool,
    descending: bool,
    start: Pose,
}
impl Lift {
    fn pose(&self) -> Pose {
        (
            self.origin + self.travel * self.fraction,
            Quat::from_rotation_z(self.turn * self.fraction),
        )
    }
}
#[derive(Clone, Serialize, Deserialize)]
struct Door {
    entity: usize,
    global: String,
    button: bool,
    travel_end: Vec<Event>,
    return_end: Vec<Event>,
    model: u32,
    base: Vec3,
    slide: Vec3,
    axis: Vec3,
    start_angle: f32,
    angle: f32,
    duration: f32,
    fraction: f32,
    opening: bool,
    wait: f32,
    close_in: f32,
    toggle: bool,
}
impl Door {
    fn new(entity: usize, index: u32, e: &EntityKv, size: Vec3) -> Self {
        let f = flags(e);
        let class = get(e, "classname");
        let rotating = matches!(
            class,
            "func_door_rotating" | "func_rot_button" | "momentary_rot_button"
        );
        let button = matches!(
            class,
            "func_button" | "func_rot_button" | "momentary_rot_button"
        );
        let plat = matches!(class, "func_plat" | "func_platrot");
        let axis = if f & 64 != 0 {
            Vec3::X
        } else if f & 128 != 0 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let dir = match get(e, "angle") {
            "-1" => Vec3::Z,
            "-2" => -Vec3::Z,
            _ => Vec3::new(yaw(e).cos(), yaw(e).sin(), 0.),
        };
        let distance = if rotating {
            num(e, "distance", 90.)
        } else if plat {
            -num(e, "height", size.z - 8.)
        } else if button && f & 1 != 0 {
            0.
        } else {
            (dir.abs().dot(size - Vec3::splat(2.)) - num(e, "lip", 0.)).max(0.)
        };
        let slide = if rotating {
            Vec3::ZERO
        } else if plat {
            Vec3::Z * distance
        } else {
            dir * distance
        };
        let angle = if rotating {
            distance.to_radians() * if f & 2 != 0 { -1. } else { 1. }
        } else if plat {
            num(e, "rotation", 0.).to_radians()
        } else {
            0.
        };
        let open = !button && !plat && f & 1 != 0;
        let mut travel_end = outputs(entity, e, Use::Toggle);
        let mut return_end = Vec::new();
        if !button && !get(e, "netname").is_empty() {
            let edge = if open {
                &mut travel_end
            } else {
                &mut return_end
            };
            edge.push(Event::from(entity, get(e, "netname"), 0., Use::Toggle));
        }
        Self {
            entity,
            global: get(e, "globalname").into(),
            button,
            travel_end,
            return_end,
            model: index,
            base: if open { origin(e) + slide } else { origin(e) },
            slide: if open { -slide } else { slide },
            axis,
            // A named platrot spawns at its authored origin, turned to
            // the end angle. Its first trip returns to the unturned pose.
            start_angle: if open || plat { angle } else { 0. },
            angle: if open || plat { -angle } else { angle },
            duration: (distance.abs() / num(e, "speed", 100.).max(1.)).max(0.001),
            fraction: 0.,
            opening: false,
            wait: num(e, "wait", 3.),
            close_in: f32::INFINITY,
            toggle: if plat {
                f & 1 != 0
            } else {
                f & 32 != 0 || (button && num(e, "wait", 3.) < 0.)
            },
        }
    }
    fn activate(&mut self, direct: bool) {
        if !self.opening && self.fraction == 0. {
            self.opening = true;
        } else if self.opening && self.fraction >= 1. {
            if self.toggle && (!direct || self.button) {
                self.opening = false;
            } else if !self.toggle && !self.button && self.wait >= 0. {
                self.close_in = self.wait;
            }
        }
    }
    fn step(&mut self, dt: f32, queue: &mut Vec<Event>) {
        if self.opening && self.fraction >= 1. {
            self.close_in -= dt;
            if self.close_in <= 0. {
                self.opening = false;
            }
        }
        let prev = self.fraction;
        self.fraction =
            (prev + (if self.opening { dt } else { -dt }) / self.duration).clamp(0., 1.);
        if prev < 1. && self.fraction >= 1. {
            queue.extend_from_slice(&self.travel_end);
            if self.wait >= 0. && !self.toggle {
                self.close_in = self.wait;
            }
        } else if prev > 0. && self.fraction == 0. {
            queue.extend_from_slice(&self.return_end);
        }
    }
    fn pose(&self) -> Pose {
        (
            self.base + self.slide * self.fraction,
            Quat::from_axis_angle(self.axis, self.start_angle + self.angle * self.fraction),
        )
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
enum Use {
    On,
    Off,
    Toggle,
}
impl Use {
    fn of(e: &EntityKv) -> Self {
        match get(e, "triggerstate") {
            "0" => Self::Off,
            "1" => Self::On,
            _ => Self::Toggle,
        }
    }
    fn apply(self, old: bool) -> bool {
        match self {
            Self::On => true,
            Self::Off => false,
            Self::Toggle => !old,
        }
    }
}
#[derive(Clone, Serialize, Deserialize)]
struct Event {
    source: usize,
    kill: bool,
    delay: f32,
    target: String,
    kind: Use,
}
impl Event {
    fn new(target: &str, delay: f32, kind: Use) -> Self {
        Self::from(usize::MAX, target, delay, kind)
    }
    fn from(source: usize, target: &str, delay: f32, kind: Use) -> Self {
        Self {
            source,
            kill: false,
            target: target.into(),
            delay,
            kind,
        }
    }
}
fn outputs(index: usize, e: &EntityKv, kind: Use) -> Vec<Event> {
    let mut out = Vec::new();
    for key in ["killtarget", "target"] {
        let name = get(e, key);
        if !name.is_empty() {
            let mut event = Event::from(index, name, num(e, "delay", 0.), kind);
            event.kill = key == "killtarget";
            out.push(event);
        }
    }
    out
}
#[derive(Clone, Serialize, Deserialize)]
struct Gate {
    inputs: Vec<(usize, bool)>,
    output: Vec<Event>,
}
impl Gate {
    fn open(&self) -> bool {
        !self.inputs.is_empty() && self.inputs.iter().all(|(_, on)| *on)
    }
}
#[derive(Clone, Serialize, Deserialize)]
enum Action {
    None,
    Wall(u32),
    Light(u64),
    Conveyor(u32),
    Volume,
    StripWeapons,
    LoadSaved(f32),
    Gate(String),
    Break(u32, Vec<Event>),
    Global(String, i32),
    Train(usize),
    Lift(usize),
    Pendulum(usize),
    Rotor(u32),
    Door(usize),
    Relay(Vec<Event>),
    Change(String),
}

/// Wheels addressing the same door share one continuous position.
#[derive(Clone, Serialize, Deserialize)]
struct Control {
    target: String,
    wheels: Vec<usize>,
    leaves: Vec<usize>,
    reverse: bool,
    held: bool,
    was_held: bool,
    return_rate: f32,
}

pub struct Seat {
    global: String,
    eye: Vec3,
    yaw: f32,
    speed: f32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Logic {
    nodes: Vec<Node>,
    trains: Vec<Train>,
    driving: bool,
    throttle: f32,
    pendulums: Vec<Pendulum>,
    barrels: HashMap<u32, Pose>,
    doors: Vec<Door>,
    lifts: Vec<Lift>,
    targets: HashMap<String, Vec<usize>>,
    actions: Vec<Action>,
    masters: HashMap<usize, String>,
    once: HashSet<usize>,
    gates: HashMap<String, Gate>,
    globals: HashMap<String, bool>,
    killed: HashSet<String>,
    kills: Vec<String>,
    disabled: HashSet<usize>,
    models: HashMap<usize, u32>,
    removed: HashSet<u32>,
    walls: Vec<u32>,
    dark_styles: u64,
    #[serde(skip)]
    styles_dirty: bool,
    #[serde(skip)]
    wall_changes: Vec<u32>,
    inactive: HashSet<usize>,
    reversed: HashSet<u32>,
    controls: Vec<Control>,
    strip_weapons: bool,
    reload_in: Option<f32>,
    broken: Vec<usize>,
    pushables: HashMap<u32, Vec3>,
    rotors: HashMap<u32, (Pose, Vec3, f32, bool)>,
    queue: Vec<Event>,
    signals: Vec<String>,
    change: Option<String>,
    rider: Option<usize>,
    local_eye: Vec3,
    local_yaw: f32,
}

// A wheelbase look-ahead blends heading across corners. GoldSrc carts face
// local -X. Bound traversal also on cycles of coincident points.
fn direction(nodes: &[Node], mut node: usize, pos: Vec3, mut distance: f32) -> Option<f32> {
    let mut p = pos;
    for _ in 0..nodes.len() {
        let Some(next) = nodes[node].next else { break };
        let d = nodes[next].pos - p;
        let len = d.length();
        if len > distance {
            p += d * (distance / len);
            break;
        }
        p += d;
        distance -= len;
        node = next;
    }
    let d = pos - p;
    (d.truncate().length_squared() > 0.0001).then(|| heading(d))
}

impl Logic {
    pub fn new(entities: &[EntityKv], bounds: &HashMap<u32, (Vec3, Vec3)>) -> Result<Self, String> {
        let paths: Vec<_> = entities
            .iter()
            .filter(|e| matches!(get(e, "classname"), "path_track" | "path_corner"))
            .collect();
        let mut names = HashMap::new();
        for (i, e) in paths.iter().enumerate() {
            let name = get(e, "targetname");
            if !name.is_empty() {
                names.entry(name).or_insert(i);
            }
        }
        let mut nodes: Vec<_> = paths
            .iter()
            .map(|e| {
                // path_track and path_corner share bit assignments only in
                // part: 2 means "fire once" on a track and "teleport" on a
                // corner, and only corners retrigger or teleport.
                let track = get(e, "classname") == "path_track";
                let f = flags(e);
                Node {
                    pos: origin(e),
                    next: names.get(get(e, "target")).copied(),
                    previous: None,
                    name: get(e, "targetname").into(),
                    speed: num(e, "speed", 0.),
                    wait: num(e, "wait", 0.),
                    message: get(e, "message").into(),
                    dead_end: get(e, "netname").into(),
                    once: f & if track { 2 } else { 4 } != 0,
                    teleport: !track && f & 2 != 0,
                    retrigger: !track && f & 1 != 0,
                    track,
                }
            })
            .collect();
        for i in 0..nodes.len() {
            if let Some(next) = nodes[i].next {
                nodes[next].previous.get_or_insert(i);
            }
        }
        let start = entities
            .iter()
            .find(|e| get(e, "classname") == "info_player_start")
            .or_else(|| {
                entities
                    .iter()
                    .find(|e| get(e, "classname").starts_with("info_player_"))
            });
        let eye = start.map_or_else(
            || bounds.get(&0).map_or(Vec3::ZERO, |(a, b)| (*a + *b) * 0.5),
            |e| origin(e) + Vec3::Z * 28.,
        );
        let mut s = Self {
            nodes,
            trains: Vec::new(),
            driving: false,
            throttle: 0.,
            pendulums: Vec::new(),
            barrels: HashMap::new(),
            doors: Vec::new(),
            lifts: Vec::new(),
            targets: HashMap::new(),
            actions: vec![Action::None; entities.len()],
            masters: HashMap::new(),
            once: HashSet::new(),
            gates: HashMap::new(),
            globals: HashMap::new(),
            killed: HashSet::new(),
            kills: Vec::new(),
            disabled: HashSet::new(),
            models: HashMap::new(),
            removed: HashSet::new(),
            walls: Vec::new(),
            dark_styles: 0,
            styles_dirty: false,
            wall_changes: Vec::new(),
            inactive: HashSet::new(),
            reversed: HashSet::new(),
            controls: Vec::new(),
            strip_weapons: false,
            reload_in: None,
            broken: Vec::new(),
            pushables: HashMap::new(),
            rotors: HashMap::new(),
            queue: Vec::new(),
            signals: Vec::new(),
            change: None,
            rider: None,
            local_eye: eye,
            local_yaw: start.map_or(0., yaw),
        };
        let mut closest = f32::INFINITY;
        let mut switches = 0_u64;
        for (entity, e) in entities.iter().enumerate() {
            let class = get(e, "classname");
            let name = get(e, "targetname");
            let target = get(e, "target");
            if !name.is_empty() {
                s.targets.entry(name.into()).or_default().push(entity);
            }
            if let Some(index) = model(e) {
                s.models.insert(entity, index);
            }
            if !get(e, "master").is_empty() {
                s.masters.insert(entity, get(e, "master").into());
            }
            let action = match class {
                "light" | "light_spot" if !name.is_empty() => {
                    let Some(style @ 32..=62) = get(e, "style").parse::<u32>().ok() else {
                        continue;
                    };
                    let bit = 1_u64 << style;
                    // One switch per compiled style, even if the BSP lists many bulbs.
                    if switches & bit != 0 {
                        continue;
                    }
                    switches |= bit;
                    if flags(e) & 1 != 0 {
                        s.dark_styles |= bit;
                    }
                    Action::Light(bit)
                }
                "func_wall_toggle" => {
                    let Some(m) = model(e) else { continue };
                    s.walls.push(m);
                    if flags(e) & 1 != 0 {
                        s.removed.insert(m);
                    }
                    Action::Wall(m)
                }
                "func_conveyor" => {
                    let Some(m) = model(e) else { continue };
                    Action::Conveyor(m)
                }
                "trigger_push" => {
                    if flags(e) & 2 != 0 {
                        s.inactive.insert(entity);
                    }
                    Action::Volume
                }
                "player_weaponstrip" => Action::StripWeapons,
                "player_loadsaved" => Action::LoadSaved(num(e, "loadtime", 0.).max(0.)),
                "func_pushable" => {
                    let Some(index) = model(e) else { continue };
                    s.pushables.insert(index, origin(e));
                    if flags(e) & 128 == 0 {
                        continue;
                    }
                    Action::Break(index, outputs(entity, e, Use::Toggle))
                }
                "func_breakable" => Action::Break(
                    model(e).ok_or("missing breakable model")?,
                    outputs(entity, e, Use::Toggle),
                ),
                "func_tank" | "func_tankrocket" | "func_tanklaser" | "func_tankmortar" => {
                    if let Some(index) = model(e) {
                        s.barrels.insert(index, (origin(e), Quat::IDENTITY));
                    }
                    continue;
                }
                "func_pendulum" => {
                    let Some(index) = model(e) else { continue };
                    let id = s.pendulums.len();
                    s.pendulums.push(Pendulum::new(index, e));
                    Action::Pendulum(id)
                }
                "func_rotating" => {
                    let Some(index) = model(e) else { continue };
                    let f = flags(e);
                    let axis = if f & 4 != 0 {
                        Vec3::X
                    } else if f & 8 != 0 {
                        Vec3::Y
                    } else {
                        Vec3::Z
                    };
                    let speed =
                        num(e, "speed", 0.).to_radians() * if f & 2 != 0 { -1. } else { 1. };
                    s.rotors.insert(
                        index,
                        ((origin(e), Quat::IDENTITY), axis, speed, f & 1 != 0),
                    );
                    Action::Rotor(index)
                }
                "multisource" => {
                    let inputs = entities
                        .iter()
                        .enumerate()
                        .filter(|(_, input)| {
                            get(input, "target") == name
                                || (get(input, "classname") == "multi_manager"
                                    && input.keys().any(|k| k.split('#').next() == Some(name)))
                        })
                        .map(|(i, _)| (i, false))
                        .collect();
                    s.gates.insert(
                        name.into(),
                        Gate {
                            inputs,
                            output: outputs(entity, e, Use::Toggle),
                        },
                    );
                    Action::Gate(name.into())
                }
                "env_global" => {
                    let key = get(e, "globalstate");
                    if flags(e) & 1 != 0 {
                        s.globals
                            .insert(key.into(), num(e, "initialstate", 0.) == 1.);
                    }
                    Action::Global(key.into(), num(e, "triggermode", 0.) as i32)
                }
                "func_tracktrain" | "func_train" | "func_guntarget" => {
                    let (Some(index), Some(&node)) = (model(e), names.get(target)) else {
                        continue;
                    };
                    let Some(&(lo, hi)) = bounds.get(&index) else {
                        continue;
                    };
                    let track = class == "func_tracktrain";
                    let gun = class == "func_guntarget";
                    let wheelbase = if track {
                        num(e, "wheels", 100.).max(1.)
                    } else {
                        0.
                    };
                    let p = s.nodes[node].pos;
                    let angle = if track {
                        direction(&s.nodes, node, p, wheelbase).unwrap_or_else(|| yaw(e))
                    } else {
                        // A translating brush keeps its authored orientation along the route.
                        yaw(e)
                    };
                    let rotation = Quat::from_rotation_z(angle);
                    // A path_corner locates the brush centre, not its rotation pivot.
                    let offset = if track {
                        Vec3::Z * num(e, "height", 0.)
                    } else {
                        rotation * (-(hi + lo) * 0.5)
                    };
                    let pose = (p + offset, rotation);
                    let own = num(e, "speed", 100.);
                    let cruise = if track || gun {
                        own.max(1.)
                    } else if s.nodes[node].speed > 0. {
                        s.nodes[node].speed
                    } else if own > 0. {
                        own
                    } else {
                        100.
                    };
                    let speed = if track {
                        num(e, "startspeed", 0.)
                    } else if (gun && flags(e) & 1 != 0) || (!gun && name.is_empty()) {
                        cruise
                    } else {
                        0.
                    };
                    let id = s.trains.len();
                    let global = get(e, "globalname").to_owned();
                    if track {
                        let local = pose.1.inverse() * (eye - pose.0);
                        let distance = local.distance(local.clamp(lo, hi));
                        if distance < closest && distance < 64. {
                            s.rider = Some(id);
                            closest = distance;
                        }
                    }
                    s.trains.push(Train {
                        model: index,
                        cab: (track && flags(e) & 2 == 0).then(|| Cab::new(e, lo, hi)),
                        target: gun.then(|| Target::new(entity, e)),
                        node,
                        offset,
                        speed,
                        cruise,
                        pose,
                        wheelbase,
                        wait: 0.,
                        lift: None,
                        global,
                        sound: get(e, "sounds").parse().unwrap_or(0),
                        volume: (num(e, "volume", 10.) * 0.1).clamp(0., 1.),
                    });
                    Action::Train(id)
                }
                "func_door"
                | "func_door_rotating"
                | "func_button"
                | "func_rot_button"
                | "func_plat"
                | "func_platrot"
                | "momentary_door"
                | "momentary_rot_button" => {
                    let Some(index) = model(e) else { continue };
                    let Some(&(lo, hi)) = bounds.get(&index) else {
                        continue;
                    };
                    let id = s.doors.len();
                    s.doors.push(Door::new(entity, index, e, hi - lo));
                    if class.starts_with("momentary_") {
                        let key = if class == "momentary_door" {
                            name
                        } else {
                            target
                        };
                        if key.is_empty() {
                            continue;
                        }
                        let i = s
                            .controls
                            .iter()
                            .position(|c| c.target == key)
                            .unwrap_or_else(|| {
                                s.controls.push(Control {
                                    target: key.into(),
                                    wheels: Vec::new(),
                                    leaves: Vec::new(),
                                    reverse: true,
                                    held: false,
                                    was_held: false,
                                    return_rate: 0.,
                                });
                                s.controls.len() - 1
                            });
                        let control = &mut s.controls[i];
                        if class == "momentary_door" {
                            control.leaves.push(id);
                        } else {
                            control.wheels.push(id);
                            if flags(e) & 16 != 0 {
                                control.return_rate = num(e, "returnspeed", 0.).max(0.)
                                    / num(e, "distance", 90.).abs().max(1.);
                            }
                        }
                        continue;
                    }
                    Action::Door(id)
                }
                "multi_manager" => {
                    let mut events: Vec<_> = e
                        .iter()
                        .filter_map(|(k, v)| {
                            if matches!(
                                k.as_str(),
                                "origin"
                                    | "classname"
                                    | "targetname"
                                    | "spawnflags"
                                    | "angle"
                                    | "angles"
                            ) {
                                return None;
                            }
                            // A manager cannot start itself while dispatching.
                            if k.split('#').next() == Some(name) {
                                return None;
                            }
                            let time = v.parse::<f32>().ok()?;
                            time.is_finite().then(|| {
                                Event::from(
                                    entity,
                                    k.split('#').next().unwrap_or(k),
                                    time,
                                    Use::Toggle,
                                )
                            })
                        })
                        .collect();
                    events
                        .sort_by(|a, b| a.delay.total_cmp(&b.delay).then(a.target.cmp(&b.target)));
                    Action::Relay(events)
                }
                "trigger_auto" => {
                    s.queue.extend(outputs(entity, e, Use::of(e)));
                    continue;
                }
                "trigger_relay" => {
                    if flags(e) & 1 != 0 {
                        s.once.insert(entity);
                    }
                    Action::Relay(outputs(entity, e, Use::of(e)))
                }
                "trigger_once" | "trigger_multiple" | "world_items" | "item_suit"
                | "item_battery" | "item_healthkit" | "item_longjump" | "item_antidote"
                | "item_sodacan" | "weaponbox" => Action::Relay(outputs(entity, e, Use::Toggle)),
                class if class.starts_with("weapon_") || class.starts_with("ammo_") => {
                    Action::Relay(outputs(entity, e, Use::Toggle))
                }
                "trigger_changelevel" => Action::Change(get(e, "map").into()),
                _ => continue,
            };
            s.actions[entity] = action;
        }
        for (entity, e) in entities.iter().enumerate() {
            let class = get(e, "classname");
            if !matches!(
                class,
                "func_trackautochange" | "func_trackchange" | "func_traincontrols"
            ) {
                continue;
            }
            let key = if class == "func_traincontrols" {
                "target"
            } else {
                "train"
            };
            let Some((source, train)) = s.targets.get(get(e, key)).and_then(|ids| {
                ids.iter().find_map(|&id| match s.actions[id] {
                    Action::Train(i) => Some((id, i)),
                    _ => None,
                })
            }) else {
                continue;
            };
            if class == "func_traincontrols" {
                if let (Some(cab), Some(&(lo, hi))) = (
                    &mut s.trains[train].cab,
                    model(e).and_then(|m| bounds.get(&m)),
                ) {
                    let offset = origin(e) - origin(&entities[source]);
                    cab.set_zone(entity, lo + offset, hi + offset);
                }
                continue;
            }
            let (Some(index), Some(&top), Some(&bottom)) = (
                model(e),
                names.get(get(e, "toptrack")),
                names.get(get(e, "bottomtrack")),
            ) else {
                continue;
            };
            let automatic = class == "func_trackautochange";
            let travel = Vec3::NEG_Z * num(e, "height", s.nodes[top].pos.z - s.nodes[bottom].pos.z);
            let turn = -num(e, "rotation", 0.);
            let distance = if travel == Vec3::ZERO {
                turn.abs()
            } else {
                travel.length()
            };
            let duration = (distance / num(e, "speed", 100.).max(1.)).max(0.01);
            if !automatic {
                s.actions[entity] = Action::Lift(s.lifts.len());
            }
            s.lifts.push(Lift {
                model: index,
                top,
                bottom,
                train,
                origin: origin(e),
                travel,
                turn: turn.to_radians(),
                duration,
                automatic,
                moving: false,
                descending: true,
                fraction: if !automatic && flags(e) & 8 != 0 {
                    1.
                } else {
                    0.
                },
                start: (Vec3::ZERO, Quat::IDENTITY),
            });
        }
        if let Some(i) = s.rider {
            s.attach(i, eye, s.local_yaw);
        }
        Ok(s)
    }

    fn attach(&mut self, i: usize, eye: Vec3, yaw: f32) {
        self.rider = Some(i);
        let (pos, q) = self.trains[i].pose;
        self.local_eye = q.inverse() * (eye - pos);
        self.local_yaw = yaw - heading(q * Vec3::X);
    }
    /// Keep the view heading continuous when stepping onto or off a moving brush.
    pub fn place(&mut self, eye: Vec3, ground: Option<u32>) {
        let yaw = self.yaw();
        if let Some(i) = ground.and_then(|m| {
            self.trains
                .iter()
                .position(|t| t.model == m && t.wheelbase > 0.)
        }) {
            self.attach(i, eye, yaw);
        } else {
            self.restore_on_foot(eye, yaw);
        }
    }
    pub fn restore_on_foot(&mut self, eye: Vec3, yaw: f32) {
        self.driving = false;
        self.rider = None;
        self.local_eye = eye;
        self.local_yaw = yaw;
    }
    pub fn eye(&self) -> Vec3 {
        self.rider.map_or(self.local_eye, |i| {
            let (p, q) = self.trains[i].pose;
            p + q * self.local_eye
        })
    }
    pub fn yaw(&self) -> f32 {
        self.local_yaw
            + self
                .rider
                .map_or(0., |i| heading(self.trains[i].pose.1 * Vec3::X))
    }
    /// Prediction: adopt an absolute view heading, train frame included.
    /// Keeps the current attachment; only the local yaw compensates.
    pub fn set_yaw(&mut self, yaw: f32) {
        let frame = self.yaw() - self.local_yaw;
        self.local_yaw = yaw - frame;
    }
    pub fn train_origin(&self) -> Option<Vec3> {
        self.rider.map(|i| self.trains[i].pose.0)
    }
    pub fn seat(&self) -> Option<Seat> {
        let train = &self.trains[self.rider?];
        Some(Seat {
            global: train.global.clone(),
            eye: self.local_eye,
            yaw: self.local_yaw,
            speed: train.speed,
        })
    }
    pub fn motor(&self) -> Option<(u32, u8, f32, f32)> {
        let t = &self.trains[self.rider?];
        (t.sound != 0).then_some((t.model, t.sound, t.volume, t.speed))
    }
    pub fn pose(&self, model: u32) -> Option<Pose> {
        if let Some(&pose) = self.barrels.get(&model) {
            return Some(pose);
        }
        if let Some(p) = self.pendulums.iter().find(|p| p.model == model) {
            return Some(p.pose());
        }
        if let Some(p) = self.pushables.get(&model) {
            return Some((*p, Quat::IDENTITY));
        }
        if let Some(r) = self.rotors.get(&model) {
            return Some(r.0);
        }
        self.trains
            .iter()
            .find(|t| t.model == model)
            .map(|t| t.pose)
            .or_else(|| self.doors.iter().find(|d| d.model == model).map(Door::pose))
            .or_else(|| self.lifts.iter().find(|l| l.model == model).map(Lift::pose))
    }
    pub fn restore(&mut self, near: Vec3, seat: &Seat) {
        let Some(i) = self
            .trains
            .iter()
            .position(|t| !seat.global.is_empty() && t.global == seat.global)
            .or(self.rider)
        else {
            return;
        };
        let train = &mut self.trains[i];
        let position = near - train.offset;
        let mut best = f32::INFINITY;
        for (index, node) in self.nodes.iter().enumerate() {
            if !node.track {
                continue;
            }
            let Some(next) = node.next else { continue };
            let d = self.nodes[next].pos - node.pos;
            let t = ((position - node.pos).dot(d) / d.length_squared().max(0.001)).clamp(0., 1.);
            let projection = node.pos + d * t;
            let error = position.distance_squared(projection);
            if error < best {
                best = error;
                train.node = if t >= 1. { next } else { index };
                train.pose.0 = projection + train.offset;
                let angle = direction(&self.nodes, train.node, projection, train.wheelbase)
                    .unwrap_or_else(|| heading(-d));
                train.pose.1 = Quat::from_rotation_z(angle);
            }
        }
        train.speed = seat.speed;
        // The two maps can approximate the same curve with different segments.
        // Keep the seat in brush space, not relative to either track tangent.
        self.rider = Some(i);
        self.local_eye = seat.eye;
        self.local_yaw = seat.yaw;
    }
    pub fn fire(&mut self, name: &str) {
        self.queue.push(Event::new(name, 0., Use::Toggle));
    }
    pub fn fire_from(&mut self, index: usize, name: &str) {
        self.queue.push(Event::from(index, name, 0., Use::Toggle));
    }
    pub fn solid(&self, model: u32) -> bool {
        !self.removed.contains(&model)
    }
    pub fn switchable(&self, model: u32) -> bool {
        self.walls.contains(&model)
    }

    /// Re-send current visibility on connection, including restored checkpoints.
    pub fn sync_visibility(&mut self) {
        self.wall_changes.clone_from(&self.walls);
        self.styles_dirty = true;
    }

    pub fn take_dark_styles(&mut self) -> Option<u64> {
        std::mem::take(&mut self.styles_dirty).then_some(self.dark_styles)
    }

    pub fn take_walls(&mut self) -> impl Iterator<Item = (u32, bool)> + '_ {
        self.wall_changes
            .drain(..)
            .map(|m| (m, !self.removed.contains(&m)))
    }

    pub fn volume_active(&self, entity: usize) -> bool {
        !self.disabled.contains(&entity)
            && !self.inactive.contains(&entity)
            && !self
                .masters
                .get(&entity)
                .is_some_and(|name| !self.unlocked(name))
    }

    pub fn consume_volume(&mut self, entity: usize) {
        self.disabled.insert(entity);
    }

    pub fn conveyor_direction(&self, model: u32) -> f32 {
        if self.reversed.contains(&model) {
            -1.
        } else {
            1.
        }
    }

    pub fn take_weapon_strip(&mut self) -> bool {
        std::mem::take(&mut self.strip_weapons)
    }

    pub fn reload_due(&self) -> bool {
        self.reload_in.is_some_and(|t| t <= 0.)
    }

    pub fn hold_control(&mut self, entity: usize) {
        if !self.volume_active(entity) {
            return;
        }
        for control in &mut self.controls {
            if control
                .wheels
                .iter()
                .any(|&i| self.doors[i].entity == entity)
            {
                control.held = true;
                break;
            }
        }
    }

    pub fn shift_pushable(&mut self, model: u32, delta: Vec3) {
        if let Some(p) = self.pushables.get_mut(&model) {
            *p += delta;
        }
    }
    pub fn kill(&mut self, name: &str) {
        if !self.killed.insert(name.into()) {
            return;
        }
        self.kills.push(name.into());
        if let Some(ids) = self.targets.get(name) {
            for &id in ids {
                self.disabled.insert(id);
                if let Some(m) = self.models.get(&id) {
                    if self.removed.insert(*m) && self.walls.contains(m) {
                        self.wall_changes.push(*m);
                    }
                }
            }
        }
    }
    pub fn take_kills(&mut self) -> impl Iterator<Item = String> + '_ {
        self.kills.drain(..)
    }
    fn unlocked(&self, name: &str) -> bool {
        self.gates.get(name).map_or_else(
            || self.globals.get(name).copied().unwrap_or(true),
            Gate::open,
        )
    }
    pub fn enabled(&self, e: &EntityKv) -> bool {
        !self.killed.contains(get(e, "targetname")) && self.unlocked(get(e, "master"))
    }
    pub fn sync_globals(&mut self, prev: &Self) {
        self.globals.extend(prev.globals.clone());
        for door in &mut self.doors {
            if door.global.is_empty() {
                continue;
            }
            if let Some(prior) = prev.doors.iter().find(|d| d.global == door.global) {
                door.fraction = prior.fraction;
                door.opening = prior.opening;
                door.close_in = prior.close_in;
            }
        }
        // A plain func_train with a global name keeps its route position
        // across the maps that declare it: the corner it left is matched by
        // targetname and the segment progress transfers onto the new leg.
        // Tracktrains are excluded; a rider seat restores those instead.
        for t in &mut self.trains {
            if t.global.is_empty() || t.wheelbase > 0. || t.cab.is_some() || t.target.is_some() {
                continue;
            }
            let Some(p) = prev.trains.iter().find(|p| {
                p.global == t.global && p.wheelbase == 0. && p.cab.is_none() && p.target.is_none()
            }) else {
                continue;
            };
            let (name, track) = {
                let node = &prev.nodes[p.node];
                (node.name.as_str(), node.track)
            };
            let Some(node) = self
                .nodes
                .iter()
                .position(|n| n.track == track && n.name == name)
                .filter(|_| !name.is_empty())
            else {
                continue;
            };
            let from = self.nodes[node].pos;
            let fraction = prev.nodes[p.node]
                .next
                .filter(|&next| {
                    prev.nodes[p.node]
                        .pos
                        .distance_squared(prev.nodes[next].pos)
                        > 0.
                })
                .map_or(0., |next| {
                    let centre = p.pose.0 - p.offset;
                    let (a, b) = (prev.nodes[p.node].pos, prev.nodes[next].pos);
                    ((centre - a).dot(b - a) / a.distance_squared(b)).clamp(0., 1.)
                });
            let centre = self.nodes[node]
                .next
                .map_or(from, |next| from + (self.nodes[next].pos - from) * fraction);
            t.node = node;
            t.pose.0 = centre + t.offset;
            t.speed = p.speed;
            t.wait = p.wait;
            t.cruise = p.cruise;
        }
    }

    /// Prediction: adopt a replicated pose for a non-track train before
    /// movement replay. Tracktrains stay under seat and cab authority.
    pub(crate) fn sync_train_pose(&mut self, model: u32, pose: (Vec3, Quat)) {
        if let Some(t) = self
            .trains
            .iter_mut()
            .find(|t| t.model == model && t.wheelbase == 0.)
        {
            t.pose = pose;
        }
    }
    pub fn activate(&mut self, index: usize) {
        self.apply(index, Use::Toggle, usize::MAX, true);
    }

    /// Runtime mover state mirrored to the server's ECS components: what a
    /// publish writes out and a restore reads back. Doors report travel
    /// fraction, motion direction and the pending close timer (-1 = none).
    pub fn door_state(&self, entity: usize) -> Option<(f32, bool, f32)> {
        let d = self.doors.iter().find(|d| d.entity == entity)?;
        Some((
            d.fraction,
            d.opening,
            if d.close_in.is_finite() {
                d.close_in.max(0.)
            } else {
                -1.
            },
        ))
    }

    /// Adopt door travel mid-open or mid-close; a negative timer parks it.
    pub fn set_door_state(&mut self, entity: usize, fraction: f32, opening: bool, close_in: f32) {
        let Some(d) = self.doors.iter_mut().find(|d| d.entity == entity) else {
            return;
        };
        d.fraction = fraction.clamp(0., 1.);
        d.opening = opening;
        d.close_in = if close_in >= 0. {
            close_in
        } else {
            f32::INFINITY
        };
    }

    /// Current route speed, corner wait, cruise ceiling and gun-target health.
    pub fn train_state(&self, entity: usize) -> Option<(f32, f32, f32, i32)> {
        let Action::Train(i) = self.actions.get(entity)? else {
            return None;
        };
        let t = &self.trains[*i];
        Some((
            t.speed,
            t.wait,
            t.cruise,
            t.target.as_ref().map_or(1, |t| t.health),
        ))
    }

    pub fn set_train_state(
        &mut self,
        entity: usize,
        speed: f32,
        wait: f32,
        cruise: f32,
        health: i32,
    ) {
        let Some(Action::Train(i)) = self.actions.get(entity) else {
            return;
        };
        let t = &mut self.trains[*i];
        t.speed = speed;
        t.wait = wait;
        t.cruise = cruise.max(1.);
        if let Some(target) = &mut t.target {
            target.health = health.max(1);
        }
    }

    /// Swing phase and running flag of a pendulum brush.
    pub fn pendulum_state(&self, entity: usize) -> Option<(f32, bool)> {
        let Action::Pendulum(i) = self.actions.get(entity)? else {
            return None;
        };
        let p = &self.pendulums[*i];
        Some((p.elapsed, p.active))
    }

    pub fn set_pendulum_state(&mut self, entity: usize, elapsed: f32, active: bool) {
        let Some(Action::Pendulum(i)) = self.actions.get(entity) else {
            return;
        };
        let p = &mut self.pendulums[*i];
        p.elapsed = elapsed.max(0.);
        p.active = active;
    }

    pub fn rotor_is_on(&self, entity: usize) -> Option<bool> {
        let Action::Rotor(m) = self.actions.get(entity)? else {
            return None;
        };
        Some(self.rotors.get(m)?.3)
    }

    pub fn set_rotor_on(&mut self, entity: usize, on: bool) {
        let Some(Action::Rotor(m)) = self.actions.get(entity) else {
            return;
        };
        if let Some(r) = self.rotors.get_mut(m) {
            r.3 = on;
        }
    }

    pub fn conveyor_reversed(&self, model: u32) -> bool {
        self.reversed.contains(&model)
    }

    pub fn set_conveyor(&mut self, model: u32, reversed: bool) {
        if reversed {
            self.reversed.insert(model);
        } else {
            self.reversed.remove(&model);
        }
    }

    /// Switchable brush visibility, mirroring the wall toggle action: only an
    /// actual flip records a visibility change.
    pub fn set_wall(&mut self, model: u32, visible: bool) {
        if self.removed.contains(&model) == !visible {
            return;
        }
        if visible {
            self.removed.remove(&model);
        } else {
            self.removed.insert(model);
        }
        self.wall_changes.push(model);
    }

    /// Manual and automatic track lifts: motion flags and travel fraction.
    /// Restoring mid-transfer loses the carried train's brush-space seat.
    pub fn lift_state(&self, model: u32) -> Option<(bool, bool, f32)> {
        let l = self.lifts.iter().find(|l| l.model == model)?;
        Some((l.moving, l.descending, l.fraction))
    }

    pub fn set_lift_state(&mut self, model: u32, moving: bool, descending: bool, fraction: f32) {
        let Some(l) = self.lifts.iter_mut().find(|l| l.model == model) else {
            return;
        };
        l.moving = moving;
        l.descending = descending;
        l.fraction = fraction.clamp(0., 1.);
    }

    pub fn relay_armed(&self, entity: usize) -> bool {
        !self.disabled.contains(&entity)
    }

    pub fn set_relay_armed(&mut self, entity: usize, armed: bool) {
        if armed {
            self.disabled.remove(&entity);
        } else {
            self.disabled.insert(entity);
        }
    }

    /// Continuous current zones (trigger_push): on until toggled off.
    pub fn zone_active(&self, entity: usize) -> bool {
        !self.inactive.contains(&entity)
    }

    pub fn set_zone_active(&mut self, entity: usize, on: bool) {
        if on {
            self.inactive.remove(&entity);
        } else {
            self.inactive.insert(entity);
        }
    }

    pub fn take_changelevel(&mut self) -> Option<String> {
        self.change.take()
    }
    /// Actual break events, distinct from silent killtarget removal.
    pub fn pop_break(&mut self) -> Option<usize> {
        self.broken.pop()
    }
    pub fn take_signals(&mut self) -> impl Iterator<Item = String> + '_ {
        self.signals.drain(..)
    }

    fn apply(&mut self, index: usize, kind: Use, source: usize, direct: bool) {
        if self.disabled.contains(&index)
            || self
                .masters
                .get(&index)
                .is_some_and(|name| !self.unlocked(name))
        {
            return;
        }
        if self.once.contains(&index) {
            self.disabled.insert(index);
        }
        match &self.actions[index] {
            Action::None => {}
            Action::Light(bit) => {
                let on = self.dark_styles & bit == 0;
                if kind.apply(on) != on {
                    self.dark_styles ^= bit;
                    self.styles_dirty = true;
                }
            }
            Action::Wall(m) => {
                let visible = !self.removed.contains(m);
                if kind.apply(visible) != visible {
                    if visible {
                        self.removed.insert(*m);
                    } else {
                        self.removed.remove(m);
                    }
                    self.wall_changes.push(*m);
                }
            }
            Action::Volume => {
                if kind.apply(!self.inactive.contains(&index)) {
                    self.inactive.remove(&index);
                } else {
                    self.inactive.insert(index);
                }
            }
            Action::Conveyor(m) => {
                if kind.apply(!self.reversed.contains(m)) {
                    self.reversed.remove(m);
                } else {
                    self.reversed.insert(*m);
                }
            }
            Action::StripWeapons => self.strip_weapons = true,
            Action::LoadSaved(delay) => self.reload_in = Some(*delay),
            Action::Lift(i) => self.start_transfer(*i, kind),
            Action::Pendulum(i) => self.pendulums[*i].trigger(kind),
            Action::Train(i) => {
                let t = &mut self.trains[*i];
                if !kind.apply(t.speed != 0.) {
                    t.speed = 0.;
                } else if t.speed == 0. {
                    t.speed = t.cruise;
                    t.wait = 0.;
                    if let Some(target) = &mut t.target {
                        target.reset();
                    }
                }
            }
            Action::Door(i) => self.doors[*i].activate(direct),
            Action::Rotor(m) => {
                let r = self.rotors.get_mut(m).unwrap();
                r.3 = kind.apply(r.3);
            }
            Action::Relay(events) => self.queue.extend_from_slice(events),
            Action::Change(map) => self.change = Some(map.clone()),
            Action::Break(model, events) => {
                self.removed.insert(*model);
                self.broken.push(index);
                self.disabled.insert(index);
                self.queue.extend_from_slice(events);
            }
            Action::Gate(name) => {
                let gate = self.gates.get_mut(name).unwrap();
                if let Some((_, on)) = gate.inputs.iter_mut().find(|(id, _)| *id == source) {
                    *on = !*on;
                    if gate.open() {
                        self.queue.extend_from_slice(&gate.output);
                    }
                }
            }
            Action::Global(key, mode) => {
                let on = self.globals.entry(key.clone()).or_default();
                *on = match mode {
                    1 => true,
                    3 => !*on,
                    _ => false,
                };
            }
        }
    }

    fn dispatch(&mut self, dt: f32) {
        for e in &mut self.queue {
            e.delay -= dt;
        }
        // Bound zero-delay relay cycles in malformed maps.
        for _ in 0..1024 {
            let Some(i) = self.queue.iter().position(|e| e.delay <= 0.) else {
                return;
            };
            let event = self.queue.remove(i);
            if event.kill {
                self.kill(&event.target);
                continue;
            }
            if self.killed.contains(&event.target) {
                continue;
            }
            if let Some(ids) = self.targets.get(&event.target) {
                for j in 0..ids.len() {
                    let index = self.targets[&event.target][j];
                    self.apply(index, event.kind, event.source, false);
                }
            }
            self.signals.push(event.target);
        }
        self.queue.retain(|e| e.delay > 0.);
        log::warn!("[ride] cyclic trigger chain");
    }

    /// Process reaching a corner or track: departure speed, pass target,
    /// waits, and dead ends. Returns true when the train stops here.
    fn arrive(&mut self, i: usize, corner: usize, reverse: bool) -> bool {
        let (pos, speed, wait, retrigger, track) = {
            let node = &self.nodes[corner];
            (node.pos, node.speed, node.wait, node.retrigger, node.track)
        };
        let offset = self.trains[i].offset;
        self.trains[i].node = corner;
        self.trains[i].pose.0 = pos + offset;
        if speed > 0. {
            let sign = self.trains[i].speed.signum();
            self.trains[i].speed = speed.copysign(sign);
            // Plain func_trains keep the corner speed through a manual stop;
            // tracktrains and guntargets return to their authored speed.
            if self.trains[i].wheelbase == 0. && self.trains[i].target.is_none() {
                self.trains[i].cruise = speed;
            }
        }
        if !self.nodes[corner].message.is_empty() {
            let once = self.nodes[corner].once;
            let message = std::mem::take(&mut self.nodes[corner].message);
            self.queue.push(Event::new(&message, 0., Use::Toggle));
            if !once {
                self.nodes[corner].message = message;
            }
        }
        if !track {
            self.trains[i].wait = wait;
            // A negative wait or an explicit retrigger flag parks the train
            // until it is triggered again.
            if wait < 0. || retrigger {
                self.trains[i].speed = 0.;
            }
        }
        let ended = (if reverse {
            self.nodes[corner].previous
        } else {
            self.nodes[corner].next
        })
        .is_none();
        if ended {
            self.trains[i].speed = 0.;
            let dead_end = std::mem::take(&mut self.nodes[corner].dead_end);
            if !dead_end.is_empty() {
                self.queue.push(Event::new(&dead_end, 0., Use::Toggle));
            }
            if let Some((j, lift)) =
                self.lifts.iter_mut().enumerate().find(|(_, l)| {
                    l.automatic && l.train == i && l.top == corner && l.fraction == 0.
                })
            {
                lift.start = (self.trains[i].pose.0 - lift.origin, self.trains[i].pose.1);
                lift.moving = true;
                self.trains[i].lift = Some(j);
            }
        }
        self.trains[i].speed == 0.
    }

    /// A teleport-flagged destination replaces the outgoing leg with a snap
    /// across it. Chains are bounded by the path length so a cyclic corner
    /// cannot spin forever.
    fn teleport_chain(&mut self, i: usize) {
        for _ in 0..self.nodes.len() {
            let node = self.trains[i].node;
            let Some(next) = self.nodes[node].next else {
                return;
            };
            if !self.nodes[next].teleport || self.trains[i].wait > 0. || self.arrive(i, next, false)
            {
                return;
            }
        }
        // A chain this long must have revisited a corner without waiting.
        self.trains[i].speed = 0.;
    }

    fn advance(&mut self, i: usize, dt: f32) {
        if self.trains[i].lift.is_some()
            || self.trains[i].speed == 0.
            || self.removed.contains(&self.trains[i].model)
        {
            return;
        }
        if self.trains[i].wait > 0. {
            self.trains[i].wait -= dt;
            return;
        }
        // Departing: a teleport destination snaps instead of sliding.
        self.teleport_chain(i);
        if self.trains[i].speed == 0. || self.trains[i].wait > 0. {
            return;
        }
        // `node` is the lower endpoint of the current segment in path order,
        // independent of the direction of travel.
        let (reverse, node, offset, pose, step) = {
            let t = &self.trains[i];
            (t.speed < 0., t.node, t.offset, t.pose.0, t.speed.abs() * dt)
        };
        let next = if reverse && pose != self.nodes[node].pos + offset {
            Some(node)
        } else if reverse {
            self.nodes[node].previous
        } else {
            self.nodes[node].next
        };
        let Some(next) = next else {
            self.trains[i].speed = 0.;
            return;
        };
        if reverse {
            self.trains[i].node = next;
        }
        let delta = self.nodes[next].pos + offset - pose;
        let distance = delta.length();
        if distance > step {
            self.trains[i].pose.0 += delta * (step / distance);
        } else {
            // Reached the corner: its speed, pass target, waits, dead end.
            let stopped = self.arrive(i, next, reverse);
            // A corner that waits defers its teleport destination until the
            // wait elapses; otherwise the snap happens this frame.
            if !stopped && self.trains[i].wait <= 0. {
                self.teleport_chain(i);
            }
        }
        if self.trains[i].wheelbase > 0. {
            let t = &self.trains[i];
            if let Some(angle) = direction(&self.nodes, t.node, t.pose.0 - t.offset, t.wheelbase) {
                self.trains[i].pose.1 = Quat::from_rotation_z(angle);
            }
        }
    }

    pub fn step(&mut self, mut dt: f32) {
        while dt > 0. {
            let delta = dt.min(1. / 60.);
            if let Some(t) = &mut self.reload_in {
                *t -= delta;
            }
            self.dispatch(delta);
            for i in 0..self.trains.len() {
                self.advance(i, delta);
            }
            self.move_platforms(delta);
            self.dispatch(0.);
            for door in &mut self.doors {
                if matches!(self.actions[door.entity], Action::Door(_))
                    && !self.disabled.contains(&door.entity)
                {
                    door.step(delta, &mut self.queue);
                }
            }
            for c in &mut self.controls {
                let Some(&first) = c.wheels.first() else {
                    continue;
                };
                if c.held && !c.was_held {
                    c.reverse = c.return_rate == 0. && !c.reverse;
                }
                let wheel = &self.doors[first];
                let rate = if c.held {
                    (if c.reverse { -1. } else { 1. }) / wheel.duration
                } else {
                    -c.return_rate
                };
                c.was_held = c.held;
                if rate == 0. {
                    continue;
                }
                let fraction = (wheel.fraction + rate * delta).clamp(0., 1.);
                for &i in c.wheels.iter().chain(&c.leaves) {
                    self.doors[i].fraction = fraction;
                }
            }
            for (pose, axis, speed, on) in self.rotors.values_mut() {
                if *on {
                    pose.1 = (Quat::from_axis_angle(*axis, *speed * delta) * pose.1).normalize();
                }
            }
            dt -= delta;
        }
        for control in &mut self.controls {
            control.held = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gold_bsp_common::parse_entity_blocks;

    #[test]
    fn shared_switches_respect_explicit_on_and_kill() {
        let entities = parse_entity_blocks(
            r#"
            {"classname" "func_wall_toggle" "model" "*1" "targetname" "zone" "spawnflags" "1"}
            {"classname" "light" "style" "35" "targetname" "zone" "spawnflags" "1"}
            {"classname" "light_spot" "style" "35" "targetname" "zone" "spawnflags" "1"}
            {"classname" "trigger_push" "targetname" "zone" "spawnflags" "2"}
            {"classname" "trigger_relay" "target" "zone" "triggerstate" "1"}
        "#,
        );
        let mut logic = Logic::new(&entities, &HashMap::new()).unwrap();
        logic.sync_visibility();
        assert_eq!(logic.take_dark_styles(), Some(1 << 35));
        assert_eq!(logic.take_walls().next(), Some((1, false)));
        assert!(!logic.volume_active(3));
        for _ in 0..2 {
            logic.activate(4);
            logic.step(0.1);
            assert!(logic.solid(1) && logic.volume_active(3));
        }
        assert_eq!(logic.take_dark_styles(), Some(0));
        assert_eq!(logic.take_walls().collect::<Vec<_>>(), [(1, true)]);
        logic.fire("zone");
        logic.step(0.1);
        assert_eq!(logic.take_dark_styles(), Some(1 << 35));
        assert!(!logic.solid(1) && !logic.volume_active(3));
        logic.activate(4);
        logic.step(0.1);
        logic.kill("zone");
        logic.activate(4);
        logic.step(0.1);
        assert!(!logic.solid(1) && !logic.volume_active(3));
        assert_eq!(logic.take_walls().last(), Some((1, false)));
    }

    #[test]
    fn wheel_drives_door_proportionally_and_reverses_after_release() {
        let entities = parse_entity_blocks(
            r#"
            {"classname" "momentary_rot_button" "model" "*1" "target" "lock" "distance" "90" "speed" "90"}
            {"classname" "momentary_door" "model" "*2" "targetname" "lock" "angle" "-1"}
        "#,
        );
        let bounds = HashMap::from([
            (1, (Vec3::ZERO, Vec3::splat(8.))),
            (2, (Vec3::ZERO, Vec3::splat(102.))),
        ]);
        let mut logic = Logic::new(&entities, &bounds).unwrap();
        logic.hold_control(0);
        logic.step(0.5);
        assert!((logic.pose(2).unwrap().0.z - 50.).abs() < 0.01);
        logic.step(0.25);
        assert!((logic.pose(2).unwrap().0.z - 50.).abs() < 0.01);
        logic.hold_control(0);
        logic.step(0.25);
        assert!((logic.pose(2).unwrap().0.z - 25.).abs() < 0.01);
    }

    fn scene(bounds: &[(u32, (Vec3, Vec3))], text: &str) -> Logic {
        Logic::new(
            &gold_bsp_common::parse_entity_blocks(text),
            &bounds.iter().copied().collect(),
        )
        .unwrap()
    }

    fn cube(model: u32) -> (u32, (Vec3, Vec3)) {
        (model, (-Vec3::splat(16.), Vec3::splat(16.)))
    }

    #[test]
    fn named_trains_start_at_their_own_speed_and_keep_it_on_resume() {
        let mut dethv = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "dethv" "target" "a" "speed" "64"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0"}
        "#,
        );
        assert_eq!(dethv.pose(1).unwrap().0, Vec3::ZERO);
        dethv.step(1.);
        assert_eq!(dethv.pose(1).unwrap().0.x, 0.);
        dethv.fire("dethv");
        dethv.step(1.);
        assert!((dethv.pose(1).unwrap().0.x - 64.).abs() < 0.01);
        dethv.fire("dethv");
        dethv.step(0.5);
        assert!((dethv.pose(1).unwrap().0.x - 64.).abs() < 0.01);
        dethv.fire("dethv");
        dethv.step(1.);
        assert!((dethv.pose(1).unwrap().0.x - 128.).abs() < 0.01);

        let mut deth2 = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "deth2" "target" "a" "speed" "600"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "1200 0 0"}
        "#,
        );
        deth2.fire("deth2");
        deth2.step(0.5);
        assert!((deth2.pose(1).unwrap().0.x - 300.).abs() < 0.01);

        // An unnamed train departs on its own at its authored speed.
        let mut auto = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "target" "a" "speed" "100"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0"}
        "#,
        );
        auto.step(1.);
        assert!((auto.pose(1).unwrap().0.x - 100.).abs() < 0.01);
    }

    #[test]
    fn first_corner_speed_leads_and_later_corners_take_over() {
        let mut s = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "water" "target" "a" "speed" "150"}
            {"classname" "path_corner" "targetname" "a" "target" "b" "speed" "300"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0" "target" "c" "speed" "75"}
            {"classname" "path_corner" "targetname" "c" "origin" "800 0 0"}
        "#,
        );
        s.fire("water");
        s.step(1.2);
        assert!((s.pose(1).unwrap().0.x - 360.).abs() < 0.02);
        s.step(1.);
        assert!((s.pose(1).unwrap().0.x - 465.).abs() < 3.);
        s.fire("water");
        s.step(0.2);
        assert!((s.pose(1).unwrap().0.x - 465.).abs() < 3.);
        s.fire("water");
        s.step(1.);
        assert!((s.pose(1).unwrap().0.x - 540.).abs() < 3.);
    }

    #[test]
    fn corner_waits_pause_and_negative_or_flagged_corners_park() {
        let mut s = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "t" "target" "a" "speed" "100"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0" "target" "c" "wait" "2"}
            {"classname" "path_corner" "targetname" "c" "origin" "800 0 0"}
        "#,
        );
        s.fire("t");
        s.step(4.1);
        assert!((s.pose(1).unwrap().0.x - 400.).abs() < 2.);
        s.step(1.5);
        assert!((s.pose(1).unwrap().0.x - 400.).abs() < 0.02);
        s.step(0.5);
        let x = s.pose(1).unwrap().0.x;
        assert!(x > 405. && x < 430.);

        let mut park = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "t" "target" "a" "speed" "100"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0" "target" "c" "wait" "-1"}
            {"classname" "path_corner" "targetname" "c" "origin" "800 0 0"}
        "#,
        );
        park.fire("t");
        park.step(4.2);
        assert!((park.pose(1).unwrap().0.x - 400.).abs() < 0.02);
        park.step(1.);
        assert!((park.pose(1).unwrap().0.x - 400.).abs() < 0.02);
        park.fire("t");
        park.step(1.);
        assert!((park.pose(1).unwrap().0.x - 500.).abs() < 0.02);

        let mut flagged = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "t" "target" "a" "speed" "100"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0" "target" "c" "spawnflags" "1"}
            {"classname" "path_corner" "targetname" "c" "origin" "800 0 0"}
        "#,
        );
        flagged.fire("t");
        flagged.step(4.2);
        assert!((flagged.pose(1).unwrap().0.x - 400.).abs() < 0.02);
        flagged.step(1.);
        assert!((flagged.pose(1).unwrap().0.x - 400.).abs() < 0.02);
        flagged.fire("t");
        flagged.step(1.);
        assert!((flagged.pose(1).unwrap().0.x - 500.).abs() < 0.02);
    }

    #[test]
    fn teleport_corner_snaps_the_leg_and_cyclic_chains_stay_bounded() {
        let mut s = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "t" "target" "a" "speed" "100"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0" "target" "c" "spawnflags" "2"}
            {"classname" "path_corner" "targetname" "c" "origin" "800 0 0"}
        "#,
        );
        s.fire("t");
        s.step(0.05);
        assert!((s.pose(1).unwrap().0.x - 405.).abs() < 2.);
        s.step(3.95);
        assert!((s.pose(1).unwrap().0.x - 800.).abs() < 3.);

        // Two teleport corners in a row snap straight to the dead end.
        let mut chain = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "t" "target" "a" "speed" "100"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0" "target" "c" "spawnflags" "2"}
            {"classname" "path_corner" "targetname" "c" "origin" "800 0 0" "spawnflags" "2"}
        "#,
        );
        chain.fire("t");
        chain.step(0.02);
        assert!((chain.pose(1).unwrap().0.x - 800.).abs() < 0.02);
        chain.step(1.);
        assert!((chain.pose(1).unwrap().0.x - 800.).abs() < 0.02);

        // A teleport cycle never spins unbounded inside one step.
        let mut cycle = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "t" "target" "a" "speed" "100"}
            {"classname" "path_corner" "targetname" "a" "target" "b" "spawnflags" "2"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0" "target" "a" "spawnflags" "2"}
        "#,
        );
        cycle.fire("t");
        cycle.step(2.);
        let x = cycle.pose(1).unwrap().0.x;
        assert!(
            x == 0. || x == 400.,
            "cyclic route should never slide between teleports"
        );
    }

    #[test]
    fn corner_pass_target_fires_once_per_flag() {
        let mut s = scene(
            &[cube(1)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "t" "target" "a" "speed" "100"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0" "target" "c" "message" "bell" "spawnflags" "4"}
            {"classname" "path_corner" "targetname" "c" "origin" "800 0 0" "target" "a"}
        "#,
        );
        s.fire("t");
        s.step(4.2);
        assert_eq!(s.take_signals().collect::<Vec<_>>(), ["t", "bell"]);
        s.step(17.);
        assert_eq!(s.take_signals().collect::<Vec<_>>(), Vec::<String>::new());
    }

    #[test]
    fn train_keeps_authored_yaw_and_centres_the_rotated_brush_on_the_path() {
        let mut s = scene(
            &[(1, (Vec3::ZERO, Vec3::new(32., 16., 8.)))],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "t" "target" "a" "angle" "90" "speed" "100"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0"}
        "#,
        );
        let centre = |s: &Logic| {
            let (pos, rot) = s.pose(1).unwrap();
            assert!((rot * Vec3::X).distance(Vec3::Y) < 0.001);
            pos + rot * Vec3::new(16., 8., 4.)
        };
        assert!(centre(&s).length() < 0.001);
        s.fire("t");
        s.step(1.);
        assert!(centre(&s).distance(Vec3::X * 100.) < 0.01);
    }

    #[test]
    fn sync_globals_carries_train_progress_across_maps_by_corner_name() {
        let mut prev = scene(
            &[cube(1), cube(2)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "water" "target" "a" "speed" "150" "globalname" "wt"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "200 0 0" "wait" "5" "target" "c"}
            {"classname" "path_corner" "targetname" "c" "origin" "600 0 0"}
            {"classname" "func_tracktrain" "model" "*2" "targetname" "rail" "target" "t" "globalname" "rt" "wheels" "40"}
            {"classname" "path_track" "targetname" "t" "target" "u"}
            {"classname" "path_track" "targetname" "u" "origin" "500 0 0"}
        "#,
        );
        let map = r#"
            {"classname" "func_train" "model" "*1" "targetname" "water" "target" "a" "speed" "150" "globalname" "wt"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0" "wait" "5" "target" "c"}
            {"classname" "path_corner" "targetname" "c" "origin" "1200 0 0"}
            {"classname" "func_tracktrain" "model" "*2" "targetname" "rail" "target" "t" "globalname" "rt" "wheels" "40"}
            {"classname" "path_track" "targetname" "t" "target" "u"}
            {"classname" "path_track" "targetname" "u" "origin" "900 0 0"}
        "#;
        prev.fire("water");
        prev.step(1.);
        assert!((prev.pose(1).unwrap().0.x - 150.).abs() < 0.02);

        // Mid-segment: three quarters along the old leg land at the same
        // fraction of the new, differently scaled leg.
        let mut next = scene(&[cube(1), cube(2)], map);
        next.sync_globals(&prev);
        assert!((next.pose(1).unwrap().0.x - 300.).abs() < 0.02);
        assert_eq!(next.trains[0].speed, 150.);
        assert_eq!(next.trains[0].cruise, 150.);
        assert_eq!(next.trains[0].wait, 0.);
        assert_eq!(next.pose(2).unwrap().0, Vec3::ZERO);
        next.step(0.5);
        assert!((next.pose(1).unwrap().0.x - 375.).abs() < 0.02);

        // At a waiting corner: the park transfers with its remaining time.
        prev.step(1.35);
        let mut next = scene(&[cube(1), cube(2)], map);
        next.sync_globals(&prev);
        assert!((next.pose(1).unwrap().0.x - 400.).abs() < 0.02);
        assert!((next.trains[0].wait - 3.98).abs() < 0.1);
        next.step(4.2);
        assert!(next.pose(1).unwrap().0.x > 400.);
    }

    #[test]
    fn sync_train_pose_adopts_replicated_poses_for_plain_trains_only() {
        let mut s = scene(
            &[cube(1), cube(2)],
            r#"
            {"classname" "func_train" "model" "*1" "targetname" "t" "target" "a" "speed" "100"}
            {"classname" "path_corner" "targetname" "a" "target" "b"}
            {"classname" "path_corner" "targetname" "b" "origin" "400 0 0"}
            {"classname" "func_tracktrain" "model" "*2" "targetname" "r" "target" "p" "wheels" "40"}
            {"classname" "path_track" "targetname" "p" "target" "q"}
            {"classname" "path_track" "targetname" "q" "origin" "500 0 0"}
        "#,
        );
        let before = s.pose(2);
        s.sync_train_pose(1, (Vec3::new(50., 3., 0.), Quat::IDENTITY));
        assert_eq!(s.pose(1).unwrap().0, Vec3::new(50., 3., 0.));
        s.sync_train_pose(2, (Vec3::new(99., 0., 0.), Quat::IDENTITY));
        assert_eq!(s.pose(2), before);
        s.sync_train_pose(9, (Vec3::ZERO, Quat::IDENTITY));
        assert_eq!(s.pose(1).unwrap().0, Vec3::new(50., 3., 0.));
    }
}
