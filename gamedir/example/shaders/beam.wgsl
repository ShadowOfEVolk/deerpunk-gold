// GoldSrc `env_beam`: a camera-facing world-space ribbon built on the CPU
// (see `ride-client::effects`), with the beam sprite tiled along the beam
// every 100 world units and scrolled by the `TextureScroll` rate. The
// carrier entity keeps an identity transform; vertex positions are absolute
// world coordinates. Unlit and additive like the reference renderer's beams.

enable wgpu_binding_array;
#@shader pass=mesh_transparent blend=additive filter=linear
#@vertex position float3, normal float3, uv float2

#@prop _BaseColor color [1,1,1,1]
#@prop _Shade float 0
#@prop _BaseMap texture2d white
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
#include "internal://shaders/inc/material_data.wgsl"
#include "internal://shaders/inc/texture_set.wgsl"
#include "internal://shaders/inc/color_space.wgsl"

struct VsIn {
    @location(0) position: vec3<f32>,
    // normal.x carries the normalized 0..1 length coordinate along the beam
    // (the ribbon is unlit; the attribute is repurposed for shading).
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) length_t: f32,
    @location(2) @interpolate(flat) draw_slot: u32,
};

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    var out: VsOut;
    // Camera-relative projection (engine convention, see `mesh_clip.wgsl`).
    out.pos = mesh_view.view_proj * vec4<f32>(in.position - mesh_view.camera_pos, 1.0);
    out.uv = in.uv;
    out.length_t = in.normal.x;
    out.draw_slot = draw_slot;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mu = mesh_mu_slot(in.draw_slot);
    let mat = material_at(mu.material_data.x);
    let tex = sample_albedo(mat.albedo_idx, in.uv);
    // Optional end shading (`_Shade` > 0.5 fades toward the end, < -0.5
    // toward the start); 0 disables the term.
    var shade = 1.0;
    if (mat.custom0.x > 0.5) {
        shade = in.length_t;
    } else if (mat.custom0.x < -0.5) {
        shade = 1.0 - in.length_t;
    }
    let tint = mesh_apply_draw_fx(mu, mat.color.rgb, mat.color.a);
    // The legacy additive pass used palette intensities, not linear albedo.
    // Restore that profile and allow one stop of headroom for the hot core.
    let emission = linear_to_srgb(tex.rgb) * tint.rgb * (2.0 * tint.a * shade);
    return vec4<f32>(emission, 0.0);
}
