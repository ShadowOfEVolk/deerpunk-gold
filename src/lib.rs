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
const USAGE: &str = "cargo run -- [-game NAME|DIRECTORY] [+map NAME] [--headless] [+exec FILE]";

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
    if !dir.join("maps").is_dir() {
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
    if !path.is_file() {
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
            "--headless" | "-nosound" => engine_args.push(arg),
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
    let explicit_map = map.is_some();
    let bsp = select_map(&config, &game, map)?;
    let start = if explicit_map {
        select_map(&config, &game, None).ok()
    } else {
        None
    };
    let root = Path::new(config.root);
    let runtime = root.join("gamedir").join(config.gamedir);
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
    if !host.is_file() {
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
    run(Command::new(host)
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
        )
        .arg("--gamedir")
        .arg(runtime)
        .arg("--cllib")
        .arg(lib("client"))
        .arg("--svlib")
        .arg(lib("server"))
        .args(engine_args))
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
