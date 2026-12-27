//! Client for the example game. Mount content, never foreign game libraries.
use deerpunk_engine_network::UserCmd;
use deerpunk_engine_sdk::{
    engine, engine::components::NetworkEntity, hook_user_message, install_engine,
    install_gamelib_logger, register_client_inventory_components, ClientInitData, Component,
    EngineApi,
};
use gold_game::ride::RideSignal;
use gold_game_client::{
    maps::{self, MapState},
    Scene, View,
};
use gold_mdl_client::AnimState;
use std::{cell::RefCell, ffi::c_void};

#[derive(Default)]
struct Client {
    map: MapState,
    scene: Option<Scene>,
    anim: AnimState,
    view: View,
    reset: bool,
}

impl Client {
    fn frame(&mut self, api: &EngineApi) -> Result<(), String> {
        if self.reset {
            self.anim.on_scene_reset_inner(api);
            let _ = api.ui.hide("titles");
            self.reset = false;
        }
        if self.map.request_pending(api, &mut self.view)?
            || api.cvar.get_i32_or("sys_paused", 0) != 0
        {
            return Ok(());
        }
        if self.scene.is_some() && api.net.in_game() {
            self.view.input(api);
            // No local prediction: sample intent, integrate on the train's server clock.
            // Send a neutral sample while flying or typing to release held movement.
            let mut cmd = UserCmd {
                yaw: self.view.yaw,
                pitch: self.view.pitch,
                ..Default::default()
            };
            if self.view.free.is_none() && api.cvar.get_f32_or("cl_console_show", 0.) == 0. {
                api.net.move_snapshot(&mut cmd.axes, &mut cmd.buttons)?;
            }
            api.net.send_usercmd(&cmd.encode())?;
        }
        Ok(())
    }

    fn render(&mut self, api: &EngineApi, dt: f32) -> Result<(), String> {
        if !api.net.in_game() {
            return Ok(());
        }
        if self.scene.is_none() {
            let w = &api.client_world;
            let net = NetworkEntity::index();
            let Some(id) = w.query(&[net], &[]).into_iter().find(|&e| {
                w.get::<NetworkEntity>(e, net)
                    .is_some_and(|n| n.prefab_str() == "Passenger")
            }) else {
                return Ok(());
            };
            self.scene = Some(Scene::load(
                api,
                &self.map.current,
                id,
                &mut self.anim,
                false,
            )?);
            api.input.set_relative_mouse(true);
            api.net.send_client_command("ride_ready")?;
        }
        if let Some(scene) = &mut self.scene {
            scene.render(api, &mut self.anim, &mut self.view, dt);
        }
        Ok(())
    }
}

// The gamelib ABI has no user-data slot. All callbacks run on the host's client thread.
thread_local! {static CLIENT:RefCell<Client>=RefCell::new(Client::default());}

extern "C" fn cmd_map(
    argc: i32,
    argv: *const *const u8,
    argv_lens: *const usize,
    _user: *mut c_void,
) {
    // Console input is user text: a bad `map` line logs, it never quits.
    // SAFETY: `argv`/`argv_lens` are the host's callback argv arrays (the
    // host invokes commands synchronously with its own argv alive).
    CLIENT.with(|c| unsafe { maps::command(&mut c.borrow_mut().map, argc, argv, argv_lens) });
}

fn checked(f: impl FnOnce(&mut Client, &EngineApi) -> Result<(), String>) {
    let api = engine();
    if let Err(e) = CLIENT.with(|c| f(&mut c.borrow_mut(), api)) {
        log::error!("[ride] {e}");
        let _ = api.cmd.execute("quit 1");
    }
}

#[no_mangle]
pub extern "C" fn client_init(data: ClientInitData) {
    let api = install_engine(data.ctx, data.resolver);
    let _ = install_gamelib_logger(api);
    register_client_inventory_components(api);
    checked(|client, api| {
        client.map.launch();
        api.ui.load("titles")?;
        api.ui.load("screen")?;
        let _ = api.renderer.set_procedural_sky(true);
        RideSignal::register(api)?;
        api.cvar.register("room_type", "-1", 0);
        api.cmd.register("map", cmd_map, std::ptr::null_mut())?;
        hook_user_message!(api, RideSignal<'_>, |msg| checked(|c, api| {
            if let Some(map) = msg.0.strip_prefix("map:") {
                c.map.follow_server(map)?;
            } else if let (Some(params), Some(scene)) = (msg.0.strip_prefix("motor:"), &mut c.scene)
            {
                scene.sound.motor(api, params);
            } else if let (Some(target), Some(scene)) = (msg.0.strip_prefix("use:"), &mut c.scene) {
                scene.fire_screen(target);
                scene.effects.fire(api, target);
                scene.sound.fire(api, target);
                scene.titles.fire(api, target);
            } else if let (Some(target), Some(scene)) = (msg.0.strip_prefix("kill:"), &mut c.scene)
            {
                scene.kill_screen(target);
                scene.sound.kill(api, target);
                scene.effects.kill(api, target);
            } else if let (Some(mask), Some(scene)) = (msg.0.strip_prefix("lights:"), &mut c.scene)
            {
                scene.lights(mask);
            } else if let (Some(params), Some(scene)) = (msg.0.strip_prefix("wall:"), &c.scene) {
                scene.wall(api, params);
            }
            Ok(())
        }))
    });
}

#[no_mangle]
pub extern "C" fn client_frame(_dt: f32) {
    checked(Client::frame);
}

#[no_mangle]
pub extern "C" fn client_pre_render(dt: f32) {
    checked(|c, api| c.render(api, dt));
}

#[no_mangle]
pub extern "C" fn client_scene_flushed() {
    CLIENT.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(scene) = c.scene.take() {
            scene.flushed(engine());
        }
        c.view.free = None;
        c.reset = true;
    });
}

#[no_mangle]
pub extern "C" fn client_shutdown() {
    CLIENT.with(|c| {
        c.take();
    });
}
