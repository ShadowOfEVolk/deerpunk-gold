//! Map state shared by the ride-style client DLLs: the map the client scene
//! rides on, the staged next map, and the console `map` command. The game
//! DLLs keep their own scene/view/HUD state beside one [`MapState`].
use std::path::PathBuf;

use deerpunk_engine_sdk::EngineApi;
use gold_game::ride;

/// One argument of a registered console command. The host invokes the
/// callback with `argc` UTF-8 (ptr, len) pairs — `argv` starts at slot 0,
/// after the command name (`map <name>` passes the name in slot 0) — and
/// calls it synchronously on the host's client thread, so the slices are
/// readable for the duration of the call (engine-host `invoke_dll_cmd`
/// keeps its argv `Vec`s alive across the callback).
///
/// # Safety
/// `ptrs`/`lens` must be the host-provided argv arrays of the running
/// callback, with at least `argc` entries, valid for the duration of the
/// call. Calling outside a callback invocation is undefined.
pub unsafe fn cmd_arg(
    argc: i32,
    ptrs: *const *const u8,
    lens: *const usize,
    i: usize,
) -> Option<String> {
    if i >= usize::try_from(argc).ok()? || ptrs.is_null() || lens.is_null() {
        return None;
    }
    // SAFETY: host-owned argv arrays, valid for this call — see above.
    unsafe {
        let ptr = *ptrs.add(i);
        let len = *lens.add(i);
        if ptr.is_null() {
            return None;
        }
        let bytes = std::slice::from_raw_parts(ptr, len);
        std::str::from_utf8(bytes).ok().map(str::to_owned)
    }
}

/// Map-loading state of a ride-style client: the map the current client
/// scene was built from and the next one to request from the host. Requested
/// maps fire one frame later, from [`MapState::request_pending`] in the
/// client frame — the single place that talks to `start_listen_map`.
#[derive(Default)]
pub struct MapState {
    /// Map the client scene is built from; empty before the first request.
    pub current: PathBuf,
    /// Staged map: a server changelevel/reload follow-up or a manual `map`.
    pub pending: Option<PathBuf>,
    follow: bool,
}

impl MapState {
    /// Stage the launch map (`+map` startup), as set by the launcher.
    pub fn launch(&mut self) {
        self.pending = Some(ride::initial_map());
    }

    /// Follow the server to its next map (`RideSignal "map:name"` — a
    /// changelevel or reload). The server stages the session transfer; the
    /// client only mirrors the map.
    pub fn follow_server(&mut self, name: &str) -> Result<(), String> {
        self.pending = Some(ride::next_map(&self.current, name)?);
        self.follow = true;
        Ok(())
    }

    /// Stage a manual map (console `map`, menu): resolved under the maps
    /// folder in play. A fresh session — even for the map already running,
    /// the server restart flushes scene and view — arrives with the next
    /// server cycle. Errors name the problem; callers log them.
    pub fn start(&mut self, name: &str) -> Result<(), String> {
        let anchor = (!self.current.as_os_str().is_empty()).then_some(self.current.as_path());
        self.pending = Some(ride::manual_map(anchor, name)?);
        self.follow = false;
        Ok(())
    }

    /// Fire a staged request on the client frame. Returns whether one fired.
    pub fn request_pending(
        &mut self,
        api: &EngineApi,
        view: &mut crate::View,
    ) -> Result<bool, String> {
        let Some(next) = self.pending.take() else {
            return Ok(false);
        };
        let name = next
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or("invalid map name")?;
        if api.host.start_listen_map(name, -1) != 0 {
            return Err(format!("failed to start {name}"));
        }
        if !std::mem::take(&mut self.follow) {
            *view = crate::View::default();
        }
        self.current = next;
        Ok(true)
    }
}

/// Console `map <name>` callback body (registered with `api.cmd.register`).
/// Exactly one argument in slot 0, optional `.bsp`; bad arity, bad names and
/// missing maps log and return — a console line must never kill the game.
///
/// # Safety
/// Same contract as [`cmd_arg`]: the argv arrays of a running host callback.
pub unsafe fn command(map: &mut MapState, argc: i32, ptrs: *const *const u8, lens: *const usize) {
    // SAFETY: `command` requires the callback-invocation contract.
    let Some(arg) = (unsafe { cmd_arg(argc, ptrs, lens, 0) }) else {
        log::info!("usage: map <name>");
        return;
    };
    if argc != 1 {
        log::info!("usage: map <name> (got {argc} arguments)");
        return;
    }
    let name = arg.trim();
    match map.start(name) {
        Ok(()) => log::info!("map {name}"),
        Err(e) => log::warn!("map {name}: {e}"),
    }
}
