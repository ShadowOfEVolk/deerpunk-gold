use crate::{level::origin, ride::model_path};
use deerpunk_engine_sdk::{engine::TransformComponent, Component, EngineApi, EntityId};
use glam::{Quat, Vec3};
use gold_bsp_common::{parse_vec3_str, EntityKv};
use gold_mdl_common::{
    components::{StudioAnim, StudioModel},
    sequence_meta::{read_sequence_meta, SequenceMeta},
};
use std::{collections::HashMap, path::Path, sync::Arc};

struct Action {
    goal: Vec3,
    speed: f32,
    facing: Quat,
    play: u32,
    remaining: f32,
    target: Option<String>,
}

struct Actor {
    entity: EntityId,
    pose: TransformComponent,
    sequences: Arc<[SequenceMeta]>,
    action: Option<Action>,
    playing: u32,
    playing_gait: u32,
}

fn facing(e: &EntityKv) -> Quat {
    let yaw = e
        .get("angles")
        .and_then(|v| parse_vec3_str(v))
        .map(|v| v[1])
        .or_else(|| e.get("angle")?.parse().ok())
        .unwrap_or(0.);
    Quat::from_rotation_z(yaw.to_radians())
}

impl Actor {
    /// Play `clip` as the main sequence and `gait` as the replicated gait
    /// (0 = none). The client overlays the gait on the leg subtrees with its
    /// stride clock, so the feet match the actual displacement; the main
    /// clip keeps driving everything else.
    fn play(&mut self, api: &EngineApi, clip: u32, gait: u32) {
        if self.playing != clip || self.playing_gait != gait {
            api.world.set(
                self.entity,
                StudioAnim::index(),
                StudioAnim {
                    sequence: clip,
                    gait_sequence: gait,
                },
            );
            self.playing = clip;
            self.playing_gait = gait;
        }
    }

    fn start(&mut self, api: &EngineApi, script: &EntityKv) {
        let mode = script.get("m_fMoveTo").map(String::as_str).unwrap_or("0");
        let goal = if mode == "0" {
            self.pose.position
        } else {
            origin(script)
        };
        let (speed, activity) = match mode {
            "1" => (90., 3),
            "2" => (200., 4),
            _ => (0., 1),
        };
        let clip = script.get("m_iszPlay").and_then(|name| {
            self.sequences
                .iter()
                .position(|s| s.label.eq_ignore_ascii_case(name))
        });
        let duration = clip
            .map(|i| {
                let s = &self.sequences[i];
                s.frames.saturating_sub(1) as f32 / s.fps.max(1.)
            })
            .unwrap_or(0.);
        // While moving, the walk/run cycle plays as the base clip too (arm
        // swing and all, as before) AND as the replicated gait: the client
        // re-drives the legs on its stride clock. Arrival clears the gait.
        if speed > 0. {
            let gait = self
                .sequences
                .iter()
                .position(|s| s.activity == activity)
                .unwrap_or(0) as u32;
            self.play(api, gait, gait);
        }
        self.action = Some(Action {
            goal,
            speed,
            facing: facing(script),
            play: clip.unwrap_or(0) as u32,
            remaining: duration
                + script
                    .get("delay")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.),
            target: script.get("target").cloned(),
        });
    }

    fn tick(&mut self, api: &EngineApi, dt: f32) -> Option<String> {
        let mut a = self.action.take()?;
        let delta = a.goal - self.pose.position;
        if a.speed > 0. && delta.length() > dt * a.speed {
            self.pose.position += delta.normalize() * dt * a.speed;
            self.pose.rotation = Quat::from_rotation_z(delta.y.atan2(delta.x));
        } else {
            self.pose.position = a.goal;
            self.pose.rotation = a.facing;
            self.play(api, a.play, 0);
            a.remaining -= dt;
        }
        api.world
            .set(self.entity, TransformComponent::index(), self.pose);
        if a.remaining <= 0. && self.pose.position == a.goal {
            return a.target;
        }
        self.action = Some(a);
        None
    }
}

#[derive(Default)]
pub struct Actors {
    named: HashMap<String, Actor>,
    scripts: HashMap<String, Vec<usize>>,
}

impl Actors {
    pub fn load(api: &EngineApi, root: &Path, entities: &[EntityKv]) -> Result<Self, String> {
        let mut actors = Self::default();
        let mut models: HashMap<String, Arc<[SequenceMeta]>> = HashMap::new();
        for (index, e) in entities.iter().enumerate() {
            let class = e.get("classname").map(String::as_str).unwrap_or_default();
            if class == "scripted_sequence" {
                actors
                    .scripts
                    .entry(e.get("targetname").cloned().unwrap_or_default())
                    .or_default()
                    .push(index);
                continue;
            }
            let name = match e.get("model").map(String::as_str) {
                Some(name) => name,
                None => match class {
                    "monster_sitting_scientist" | "monster_scientist" => "models/scientist.mdl",
                    "monster_barney" => "models/barney.mdl",
                    "monster_gman" => "models/gman.mdl",
                    _ => continue,
                },
            };
            let Some(path) = model_path(root, name) else {
                continue;
            };
            if !path.is_file() {
                continue;
            }
            let entity = api.world.spawn_prefab("Actor")?;
            let pose = TransformComponent {
                position: origin(e),
                rotation: facing(e),
                ..Default::default()
            };
            let mut model = StudioModel::from_name(name);
            model.body = e.get("body").and_then(|s| s.parse().ok()).unwrap_or(0);
            model.skin = e.get("skin").and_then(|s| s.parse().ok()).unwrap_or(0);
            api.world.set(entity, StudioModel::index(), model);
            api.world.set(entity, TransformComponent::index(), pose);
            if let Some(key) = e.get("targetname") {
                let sequences = models.entry(name.into()).or_insert_with(|| {
                    std::fs::read(&path)
                        .ok()
                        .and_then(|data| read_sequence_meta(&data).ok())
                        .unwrap_or_default()
                        .into()
                });
                actors.named.insert(
                    key.clone(),
                    Actor {
                        entity,
                        pose,
                        sequences: sequences.clone(),
                        action: None,
                        playing: 0,
                        playing_gait: 0,
                    },
                );
            }
        }
        actors.fire(api, entities, "");
        Ok(actors)
    }

    pub fn fire(&mut self, api: &EngineApi, entities: &[EntityKv], target: &str) {
        if let Some(scripts) = self.scripts.get(target) {
            for &idx in scripts {
                let script = &entities[idx];
                if let Some(actor) = script
                    .get("m_iszEntity")
                    .and_then(|name| self.named.get_mut(name))
                {
                    actor.start(api, script);
                }
            }
        }
    }

    pub fn tick(&mut self, api: &EngineApi, dt: f32, mut fire: impl FnMut(&str)) {
        for actor in self.named.values_mut() {
            if let Some(target) = actor.tick(api, dt) {
                fire(&target);
            }
        }
    }
}
