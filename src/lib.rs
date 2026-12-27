//! Launch our own gamelibs even when the map lives in a third-party gamedir.
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

pub struct Game {
    pub root: &'static str,
    pub gamedir: &'static str,
    pub package_prefix: &'static str,
}
const USAGE: &str =
    "cargo run -- [-game NAME|DIRECTORY] [+map NAME] [--headless] [--duel-host|--duel-join] [+exec FILE]";

/// Two-slot duel transport: fixed loopback listener address, both processes.
const DUEL_HOST: &str = "127.0.0.1";
const DUEL_PORT: u16 = 28127;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Duel {
    Host,
    Join,
}

impl Duel {
    fn env_value(self) -> &'static str {
        match self {
            Duel::Host => "host",
            Duel::Join => "join",
        }
    }

    fn flag(self) -> &'static str {
        match self {
            Duel::Host => "--duel-host",
            Duel::Join => "--duel-join",
        }
    }
}

fn setting(dir: &Path, key: &str) -> Option<String> {
    for file in ["liblist.gam", "gameinfo.txt"] {
        if let Ok(data) = fs::read(dir.join(file)) {
            for line in String::from_utf8_lossy(&data).lines() {
                let mut words = line.split_whitespace();
                if words
                    .next()
                    .is_some_and(|k| k.trim_matches('"').eq_ignore_ascii_case(key))
                {
                    if let Some(value) = words.next() {
                        return Some(value.trim_matches('"').to_owned());
                    }
                }
            }
        }
    }
    None
}

fn select_map(config: &Game, game: &Path, map: Option<String>) -> Result<PathBuf, String> {
    let content = Path::new(config.root).join("gamedir");
    let local = content.join(game);
    let mut dir = if game.components().count() == 1 && local.is_dir() {
        local
    } else {
        env::current_dir().map_err(|e| e.to_string())?.join(game)
    };
    let mut map = map;
    if dir == content.join(config.gamedir) {
        map = map.or_else(|| setting(&dir, "startmap"));
        if let Some(base) = setting(&dir, "basedir") {
            dir = content.join(base);
        }
    }
    if !dir.is_dir() && game.components().count() == 1 {
        if let Some(name) = dir.file_name() {
            let shared = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("gamedir")
                .join(name);
            if shared.is_dir() {
                dir = shared;
            }
        }
    }
    if !dir.join("maps").is_dir() && dir.join("valve/maps").is_dir() {
        dir.push("valve");
    }
    // The native no-BSP sandbox needs no maps folder and no BSP file: keep
    // the path virtual for the gamelibs, which build the empty world.
    let sandbox = map
        .as_deref()
        .map(|m| m.strip_suffix(".bsp").unwrap_or(m))
        .is_some_and(|m| m.eq_ignore_ascii_case("sandbox"));
    if !dir.join("maps").is_dir() {
        if sandbox {
            return Ok(dir.join("maps").join("sandbox.bsp"));
        }
        return Err(format!(
            "{}: expected a GoldSrc folder with maps/",
            dir.display()
        ));
    }
    let name = map
        .or_else(|| setting(&dir, "startmap"))
        .ok_or_else(|| format!("{} has no startmap; specify +map NAME", dir.display()))?;
    let name = name.strip_suffix(".bsp").unwrap_or(&name);
    if name.is_empty()
        || name.contains(['/', '\\', ':', '#', '?', '"'])
        || matches!(name, "." | "..")
    {
        return Err("expected a map name, not a path".into());
    }
    let path = dir.join("maps").join(format!("{name}.bsp"));
    if !path.is_file() && !sandbox {
        return Err(format!("map not found: {}", path.display()));
    }
    Ok(path)
}

fn run(cmd: &mut Command) -> Result<(), String> {
    let status = cmd.status().map_err(|e| format!("{cmd:?}: {e}"))?;
    if !status.success() {
        return Err(format!("{cmd:?}: {status}"));
    }
    Ok(())
}

fn launch(config: Game) -> Result<(), String> {
    let mut game =
        env::var_os("GOLD_GAMEDIR").map_or_else(|| PathBuf::from(config.gamedir), PathBuf::from);
    let mut map = None;
    let mut engine_args = Vec::new();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            "-game" | "--gamedir" => game = args.next().ok_or(USAGE)?.into(),
            "+map" | "--map" => map = Some(args.next().ok_or(USAGE)?),
            "--headless" | "-nosound" | "--duel-host" | "--duel-join" => engine_args.push(arg),
            "+exec" => {
                engine_args.push(arg);
                let script = args.next().ok_or(USAGE)?;
                let path = env::current_dir().map_err(|e| e.to_string())?.join(script);
                if !path.is_file() {
                    return Err(format!("missing script: {}", path.display()));
                }
                engine_args.push(path.to_string_lossy().replace('\\', "/"));
            }
            _ => return Err(format!("unexpected argument: {arg}\n{USAGE}")),
        }
    }
    let duel = duel_mode(&config, map.as_deref(), &mut engine_args)?;
    let explicit_map = map.is_some();
    let bsp = select_map(&config, &game, map)?;
    let start = if explicit_map {
        select_map(&config, &game, None).ok()
    } else {
        None
    };
    let root = Path::new(config.root);
    let runtime = root.join("gamedir").join(config.gamedir);
    let runtime = match duel {
        Some(Duel::Host) => duel_runtime(root, &runtime, config.gamedir)?,
        _ => runtime,
    };
    let engine = root
        .parent()
        .ok_or("missing workspace parent")?
        .join("deerpunk");
    let bin = env::current_exe().map_err(|e| e.to_string())?;
    let output = bin.parent().ok_or("missing executable directory")?;
    let release = !cfg!(debug_assertions);
    let profile = if release { "release" } else { "debug" };
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let build = |cwd: &Path| {
        let mut cmd = Command::new(&cargo);
        cmd.current_dir(cwd).arg("build");
        if release {
            cmd.arg("--release");
        }
        cmd
    };
    let prefix = config.package_prefix;
    run(build(root).args([
        "-p",
        &format!("{prefix}-client"),
        "-p",
        &format!("{prefix}-server"),
    ]))?;
    let host = engine
        .join("target")
        .join(profile)
        .join(format!("deerpunk{}", env::consts::EXE_SUFFIX));
    // The duel host boots its listener through the `sv_loopback_only` cvar;
    // a stale engine without it would bind the duel listener publicly. So a
    // duel host always rebuilds the engine; other launches only on first use.
    if duel == Some(Duel::Host) || !host.is_file() {
        run(build(&engine).args(["--bin", "deerpunk", "--target-dir", "target"]))?;
    }
    let prefix = prefix.replace('-', "_");
    let lib = |name: &str| {
        output.join(format!(
            "{}{prefix}_{name}{}",
            env::consts::DLL_PREFIX,
            env::consts::DLL_SUFFIX
        ))
    };
    let fonts = runtime.join("ui/fonts");
    for face in ["LatoLatin-Regular.ttf", "LatoLatin-Bold.ttf"] {
        if fonts.join(face).is_file() {
            continue;
        }
        fs::create_dir_all(&fonts).map_err(|e| e.to_string())?;
        fs::copy(
            engine.join("examples/showcase/gamedir/ui/fonts").join(face),
            fonts.join(face),
        )
        .map_err(|e| format!("installing {face}: {e}"))?;
    }
    println!("[gold] {}", bsp.display());
    let mut process = Command::new(host);
    process
        .env("GOLD_BSP", &bsp)
        .env(
            "GOLD_SAVE_DIR",
            env::var_os("GOLD_SAVE_DIR").map_or_else(|| runtime.join("saves"), PathBuf::from),
        )
        .env("GOLD_START_BSP", start.as_ref().unwrap_or(&bsp))
        .env("GOLD_EXPLICIT_MAP", if explicit_map { "1" } else { "0" })
        .env(
            "SHADER_DIR",
            engine.join("examples/showcase/gamedir/shaders"),
        );
    if let Some(duel) = duel {
        // The debug profiler otherwise opens the same public port twice.
        let profiler = if duel == Duel::Host {
            "127.0.0.1:8586"
        } else {
            "127.0.0.1:8585"
        };
        process
            .env("PUFFIN_LISTEN", profiler)
            .env("PUFFIN_VIEWER_URL", profiler)
            .env("HL_DUEL", duel.env_value())
            .env("HL_DUEL_ADDR", format!("{DUEL_HOST}:{DUEL_PORT}"));
    }
    run(process
        .arg("--gamedir")
        .arg(runtime)
        .arg("--cllib")
        .arg(lib("client"))
        .arg("--svlib")
        .arg(lib("server"))
        .args(engine_args))
}

/// Validate `--duel-host` / `--duel-join` and turn them into engine defaults.
/// Half-Life only, explicit `+map` required, roles mutually exclusive. The
/// map activation opens UDP only after configuring the two player slots.
fn duel_mode(
    config: &Game,
    map: Option<&str>,
    engine_args: &mut Vec<String>,
) -> Result<Option<Duel>, String> {
    let host = engine_args.iter().any(|a| a == "--duel-host");
    let join = engine_args.iter().any(|a| a == "--duel-join");
    if host && join {
        return Err("--duel-host and --duel-join are mutually exclusive".into());
    }
    let duel = match (host, join) {
        (true, false) => Duel::Host,
        (false, true) => Duel::Join,
        _ => return Ok(None),
    };
    engine_args.retain(|a| a != "--duel-host" && a != "--duel-join");
    if config.package_prefix != "hl" {
        return Err(format!("{} requires the Half-Life launcher", duel.flag()));
    }
    if map.is_none() {
        return Err(format!("{} requires +map NAME", duel.flag()));
    }
    if duel == Duel::Host {
        engine_args.extend(
            [
                "+maxplayers",
                "2",
                "+sv_loopback_only",
                "1",
                "+net_lan_advertise",
                "1",
                "+sv_port",
            ]
            .map(String::from),
        );
        engine_args.push(DUEL_PORT.to_string());
        for flag in ["--headless", "-nosound"] {
            if !engine_args.iter().any(|a| a == flag) {
                engine_args.push(flag.into());
            }
        }
    }
    engine_args.push("--inspector-port".into());
    engine_args.push(if duel == Duel::Host { "9017" } else { "9018" }.into());
    Ok(Some(duel))
}

/// Host-owned runtime state, never copied into the duel host gamedir: the
/// engine recreates these fresh, giving the host an independent player
/// identity and its own transport key without write conflicts with the guest.
const HOST_STATE: [&str; 5] = ["configs", "logs", "screenshots", "saves", "netcode.key"];

/// Persisted runtime gamedir for the headless duel host: a synced copy of the
/// bundled gamedir under `<root>/target/duel-host/<leaf>`. Bundled content is
/// refreshed on every launch; host state is kept across launches. The game
/// mount (`-game` / `GOLD_BSP`) is independent of this runtime and stays
/// shared with the guest.
fn duel_runtime(root: &Path, source: &Path, leaf: &str) -> Result<PathBuf, String> {
    // The engine derives `gamename` from the gamedir leaf and execs
    // `<gamename>.rc`, so the copy must keep the bundled leaf name.
    let target = root.join("target").join("duel-host").join(leaf);
    fs::create_dir_all(&target).map_err(|e| format!("{}: {e}", target.display()))?;
    copy_gamedir(source, &target)?;
    Ok(target)
}

fn copy_gamedir(source: &Path, target: &Path) -> Result<(), String> {
    for entry in fs::read_dir(source).map_err(|e| format!("{}: {e}", source.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        if HOST_STATE.contains(&entry.file_name().to_string_lossy().as_ref()) {
            continue;
        }
        let from = entry.path();
        let to = target.join(entry.file_name());
        if from.is_dir() {
            fs::create_dir_all(&to).map_err(|e| format!("{}: {e}", to.display()))?;
            copy_gamedir(&from, &to)?;
        } else if from.is_file() {
            fs::copy(&from, &to)
                .map_err(|e| format!("{} → {}: {e}", from.display(), to.display()))?;
        }
    }
    Ok(())
}

pub fn run_game(config: Game) -> ExitCode {
    match launch(config) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[gold] {e}");
            ExitCode::FAILURE
        }
    }
}
