//! Dev tool: dump an .mdl's embedded textures and the GoldSrc render flags
//! the studio path reacts to (`STUDIO_NF_*` in `gold_mdl_common`), plus how
//! many texels would survive a masked cutout (alpha < 255).
//!
//! Usage: `cargo run -p gold-mdl-common --example dumptex -- model.mdl …`
fn main() {
    for p in std::env::args().skip(1) {
        match gold_mdl_common::load(&p) {
            Ok(data) => {
                println!("{p}");
                for (i, t) in data.textures.iter().enumerate() {
                    let cutout = t.rgba.chunks_exact(4).filter(|c| c[3] < 255).count();
                    let total = t.rgba.len() / 4;
                    println!(
                        "  [{i}] '{}' {}x{} flags=0x{:04x} cutout texels {cutout}/{total}",
                        t.name, t.width, t.height, t.flags
                    );
                }
            }
            Err(e) => println!("{p}: ERR {e}"),
        }
    }
}
