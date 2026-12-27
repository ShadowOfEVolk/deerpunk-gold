fn main() -> std::process::ExitCode {
    gold::run_game(gold::Game {
        root: env!("CARGO_MANIFEST_DIR"),
        gamedir: "example",
        package_prefix: "gold-ride",
    })
}
