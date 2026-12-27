//! Single-player listen server for an external BSP and its entities.
mod actors;
use gold_game::{level, ride};

use actors::Actors;
use deerpunk_engine_network::{
    UserCmd, AXIS_FORWARD, AXIS_SIDE, BUTTON_DUCK, BUTTON_JUMP, BUTTON_SPEED, BUTTON_USE,
    USERCMD_SIZE,
};
use deerpunk_engine_sdk::{
    engine, engine::TransformComponent, install_engine, install_gamelib_logger,
    register_server_inventory_components, Component, EngineApi, EntityId, ServerInitData,
};
use glam::Quat;
use gold_bsp_common::components::BspModel;
use level::{Level, Transfer};
use ride::RideSignal;
use std::cell::RefCell;

struct Session {
    level: Level,
    actors: Actors,
    passenger: EntityId,
    movers: Vec<(u32, EntityId)>,
    player: Option<u32>,
    motor_speed: f32,
    jumping: bool,
    using: bool,
    pending: Option<Transfer>,
}

impl Session {
    fn load(
        api: &EngineApi,
        transfer: Option<Transfer>,
        requested: Option<std::path::PathBuf>,
    ) -> Result<Self, String> {
        let (path, transfer) = match transfer {
            // Ordinary changelevel/reload: the staged transfer carries the
            // session across and owns the map.
            Some(t) => {
                let path = t.path.clone();
                (path, Some(t))
            }
            // Manual `map <name>`: a fresh session at the requested map. No
            // request (the launch `+map` cycle) starts the launch map.
            None => (requested.unwrap_or_else(ride::initial_map), None),
        };
        let level = Level::load(&path, transfer.as_ref())?;
        let root = path
            .parent()
            .and_then(|p| p.parent())
            .ok_or("expected gamedir/maps/file.bsp")?;
        let actors = Actors::load(api, root, &level.entities)?;
        let mut movers = Vec::new();
        for e in &level.entities {
            let Some(index) = level::model(e) else {
                continue;
            };
            let class = e.get("classname").map(String::as_str).unwrap_or_default();
            if class.starts_with("trigger_")
                || matches!(
                    class,
                    "func_ladder"
                        | "func_traincontrols"
                        | "func_tankcontrols"
                        | "func_mortar_field"
                        | "env_bubbles"
                        | "func_buyzone"
                        | "func_bomb_target"
                        | "func_friction"
                        | "func_monsterclip"
                )
            {
                continue;
            }
            let moving = level.logic.pose(index).is_some();
            let id = api
                .world
                .spawn_prefab(if moving { "Mover" } else { "Brush" })?;
            api.world.set(id, BspModel::index(), BspModel::new(index));
            if moving {
                movers.push((index, id));
            } else {
                api.world.set(
                    id,
                    TransformComponent::index(),
                    TransformComponent {
                        position: level::origin(e),
                        ..Default::default()
                    },
                );
            }
        }
        let passenger = api.world.spawn_prefab("Passenger")?;
        let session = Self {
            level,
            actors,
            passenger,
            movers,
            player: None,
            motor_speed: 0.,
            jumping: false,
            using: false,
            pending: None,
        };
        session.publish(api);
        log::info!(
            "[ride] server {}: {} movers, passenger {:?}",
            path.display(),
            session.movers.len(),
            session.level.logic.eye()
        );
        Ok(session)
    }

    fn publish(&self, api: &EngineApi) {
        let id = TransformComponent::index();
        let logic = &self.level.logic;
        for &(index, entity) in &self.movers {
            if let Some((position, rotation)) = logic.pose(index) {
                api.world.set(
                    entity,
                    id,
                    TransformComponent {
                        position,
                        rotation,
                        ..Default::default()
                    },
                );
            }
        }
        api.world.set(
            self.passenger,
            id,
            TransformComponent {
                position: logic.eye(),
                rotation: Quat::from_rotation_z(logic.yaw() - std::f32::consts::FRAC_PI_2),
                ..Default::default()
            },
        );
    }

    fn tick(&mut self, api: &EngineApi, dt: f32) -> Result<(), String> {
        while let Some((slot, line)) = api.net.pop_client_command() {
            if line == "ride_ready" {
                api.net.set_player_entity(slot, self.passenger);
                self.player = Some(slot);
                self.level.logic.sync_visibility();
            }
        }
        let Some(slot) = self.player else {
            return Ok(());
        };
        if self.pending.is_some() {
            return Ok(());
        }
        self.actors
            .tick(api, dt, |name| self.level.logic.fire(name));
        self.level.step(dt);
        let mut bytes = [0; USERCMD_SIZE];
        api.net.get_usercmd(slot, &mut bytes)?;
        let cmd = UserCmd::decode(&bytes).ok_or("invalid player command")?;
        let using = cmd.buttons & BUTTON_USE != 0;
        let driving = self
            .level
            .logic
            .drive_train(using && !self.using, cmd.axes[AXIS_FORWARD]);
        self.using = using;
        let jump = !driving && cmd.buttons & BUTTON_JUMP != 0;
        self.level.walk.drive(
            &mut self.level.logic,
            if driving { 0. } else { cmd.axes[AXIS_FORWARD] },
            if driving { 0. } else { cmd.axes[AXIS_SIDE] },
            cmd.yaw,
            cmd.pitch,
            jump && (!self.jumping || self.level.walk.swimming()),
            cmd.buttons & BUTTON_DUCK != 0,
            cmd.buttons & BUTTON_SPEED != 0,
            dt,
        );
        self.jumping = jump;
        let logic = &mut self.level.logic;
        if let Some((model, sound, volume, speed)) = logic.motor() {
            if speed != self.motor_speed {
                RideSignal(&format!("motor:{model} {sound} {volume} {speed}")).broadcast(api)?;
                self.motor_speed = speed;
            }
        }
        for name in logic.take_kills() {
            RideSignal(&format!("kill:{name}")).broadcast(api)?;
        }
        if let Some(mask) = logic.take_dark_styles() {
            RideSignal(&format!("lights:{mask}")).broadcast(api)?;
        }
        for (index, on) in logic.take_walls() {
            RideSignal(&format!("wall:{index} {}", u8::from(on))).broadcast(api)?;
        }
        for signal in logic.take_signals() {
            self.actors.fire(api, &self.level.entities, &signal);
            RideSignal(&format!("use:{signal}")).broadcast(api)?;
        }
        self.publish(api);
        if let Some(next) = self.level.transition()? {
            let map = next
                .path
                .file_stem()
                .and_then(|v| v.to_str())
                .ok_or("invalid map name")?;
            log::info!("[ride] changelevel {map}");
            RideSignal(&format!("map:{map}")).broadcast(api)?;
            self.pending = Some(next);
        }
        Ok(())
    }
}

thread_local! {static GAME:RefCell<Option<Session>>=const {RefCell::new(None)};}

#[no_mangle]
pub extern "C" fn server_init(data: ServerInitData) {
    let api = install_engine(data.ctx, data.resolver);
    let _ = install_gamelib_logger(api);
    register_server_inventory_components(api);
    if let Err(e) = RideSignal::register(api) {
        log::error!("[ride] {e}");
    }
}

/// # Safety
/// The host supplies a world name readable for `len` bytes throughout the callback.
#[no_mangle]
pub unsafe extern "C" fn server_start_map(name: *const u8, len: usize, _seed: i64) {
    let api = engine();
    api.net.set_server_enabled(false);
    api.world.clear();
    let previous = GAME.with(|g| g.take());
    let requested = if previous.as_ref().is_some_and(|s| s.pending.is_some()) {
        None
    } else {
        let anchor = previous.as_ref().map(|s| s.level.path.as_path());
        // SAFETY: forwarded from the host callback without retaining the pointer.
        unsafe { ride::start_map_request("ride", anchor, name, len) }
    };
    let transfer = previous.and_then(|s| s.pending);
    match Session::load(api, transfer, requested) {
        Ok(game) => {
            GAME.with(|g| g.replace(Some(game)));
            api.net.set_server_enabled(true);
            api.net.server_activated();
        }
        Err(e) => {
            log::error!("[ride] server map failed: {e}");
            api.world.clear();
        }
    }
}

#[no_mangle]
pub extern "C" fn server_frame(dt: f32) {
    GAME.with(|g| {
        if let Some(game) = g.borrow_mut().as_mut() {
            if let Err(e) = game.tick(engine(), dt) {
                game.player = None;
                log::error!("[ride] simulation stopped: {e}");
            }
        }
    });
}

#[no_mangle]
pub extern "C" fn server_shutdown() {
    GAME.with(|g| g.take());
    engine().net.set_server_enabled(false);
    engine().world.clear();
}
