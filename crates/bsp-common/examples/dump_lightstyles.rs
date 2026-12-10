//! Dumps the CPU-driven lightstyle "current values" texture for the
//! infographic (`scripts/gen_lightstyle_infographic.py`): N consecutive
//! classic ticks of the 64×1 texture the client re-uploads at 10 Hz.
//!
//! Run: `cargo run -p gold-bsp-common --example dump_lightstyles`
//! Output: `/tmp/lightstyles.bin` — `u32 w, u32 h, u32 ticks`, then
//! `ticks` frames of 64 RGBA texels (256 B each).

use gold_bsp_common::{default_style_curves, values_texture, STYLE_COUNT};

fn main() {
    const TICKS: usize = 30;

    let curves = default_style_curves();
    let mut out = Vec::new();
    out.extend_from_slice(&(STYLE_COUNT as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(TICKS as u32).to_le_bytes());
    for t in 0..TICKS {
        let values: Vec<u8> = curves.iter().map(|c| c[t % c.len()]).collect();
        let img = values_texture(&values);
        out.extend_from_slice(&img.pixels);
    }
    std::fs::write("/tmp/lightstyles.bin", out).unwrap();
}
