enable wgpu_binding_array;
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
#include "internal://shaders/inc/mesh_clip.wgsl"
#include "internal://shaders/inc/material_data.wgsl"
#include "internal://shaders/inc/texture_set.wgsl"
@group(0) @binding(1) var<uniform> bones: array<mat4x4f, 128>;
struct Varying {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) light: f32,
    @location(2) @interpolate(flat) material: u32,
};
@vertex fn vs_main(@location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f,
                   @location(3) j: vec4u, @location(4) w: vec4f, @builtin(instance_index) slot: u32) -> Varying {
    let mu = mesh_mu_slot(slot);
    let model = mu.model * (bones[j.x]*w.x + bones[j.y]*w.y + bones[j.z]*w.z + bones[j.w]*w.w);
    let world = model * vec4f(p, 1.0);
    let normal = normalize((model * vec4f(n, 0.0)).xyz);
    let light = 0.52 + 0.34 * dot(normal, normalize(vec3f(0.35, 0.3, 1.0)));
    return Varying(mesh_clip_from_world(mu.view_proj, world.xyz, mu.camera_pos),
                   uv, light, mesh_uniform_slots[slot].material_data.x);
}
@fragment fn fs_main(v: Varying) -> @location(0) vec4f {
    let base = sample_albedo(materials[v.material].albedo_idx, v.uv);
    if base.a < 0.5 { discard; }
    return vec4f(base.rgb * v.light, base.a);
}
