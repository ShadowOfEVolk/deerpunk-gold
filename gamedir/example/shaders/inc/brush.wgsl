enable wgpu_binding_array;
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
#include "internal://shaders/inc/mesh_clip.wgsl"
#include "internal://shaders/inc/material_data.wgsl"
#include "internal://shaders/inc/texture_set.wgsl"
// Projector decals (DBuffer) composite into albedo before lighting.
#ifndef DEERPUNK_GBUFFER
#include "internal://shaders/inc/dbuffer.wgsl"
#endif

struct Varying {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) lm: vec2f,
    @location(2) @interpolate(flat) styles: vec4f,
    @location(3) @interpolate(flat) material: u32,
    @location(4) world_normal: vec3f,
};

@vertex fn vs_main(@location(0) p: vec3f, @location(1) normal: vec3f,
                   @location(2) uv: vec2f, @location(3) lm: vec2f, @location(4) styles: vec4f,
                   @builtin(instance_index) slot: u32) -> Varying {
    let mu = mesh_mu_slot(slot);
    let world = mu.model * vec4f(p, 1.0);
    return Varying(mesh_clip_from_world(mu.view_proj, world.xyz, mu.camera_pos),
                   uv, lm, styles, mesh_uniform_slots[slot].material_data.x,
                   (mu.model * vec4f(normal, 0.0)).xyz);
}

// Geometry-prepass variant: the engine compiles the fragment under
// `DEERPUNK_GBUFFER` and draws the opaque stream into the G-buffer targets;
// the receiver bits gate which decal projector layers accept the pixel.
#ifdef DEERPUNK_GBUFFER
#include "internal://shaders/inc/gbuffer.wgsl"

@fragment fn fs_main(v: Varying) -> GbufferOut {
    let m = materials[v.material];
    let base = sample_albedo(m.albedo_idx, v.uv);
    if base.a < 0.5 { discard; }
    var out = gbuffer_out(v.world_normal, 1.0, base.rgb * m.color.rgb, 0.0);
#ifdef MOVABLE_BRUSH
    out.receiver = 2u;
#else
    out.receiver = 1u;
#endif
    return out;
}
#else
@fragment fn fs_main(v: Varying) -> @location(0) vec4f {
    let m = materials[v.material];
    let base = sample_albedo(m.albedo_idx, v.uv);
    if base.a < 0.5 { discard; }
    let lm = tex_index(m.normal_idx);
    let x = v.lm.x * select(1.0, 0.5, m.custom0.x > 0.0);
    var light = vec3f(0.0);
    for (var i = 0u; i < 4u; i++) {
        if i > 0u && v.styles[i] == 63.0 { break; }
        let uv = vec2f(x, v.lm.y + f32(i) * m.params.x);
        let weight = textureLoad(u_textures[tex_index(m.orm_idx)], vec2i(i32(v.styles[i]), 0), 0).r;
        light += weight * textureSampleLevel(u_textures[lm], u_sampler_linear, uv, 0.0).rgb;
    }
    // Decal ink replaces albedo where the DBuffer has coverage (premultiplied).
    let db = decal_sample(v.pos);
    let albedo = db.rgb + base.rgb * m.color.rgb * (1.0 - db.a);
    return vec4f(albedo * max(light * 2.0, vec3f(0.055)), base.a * m.color.a);
}
#endif
