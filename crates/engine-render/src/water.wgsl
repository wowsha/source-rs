// M7b water pipeline: same vertex layout and texture/lightmap bind
// group (group 1) as `textured.wgsl`, plus the scene-colour/depth
// copy in group 2 taken after opaque+sky+sun (see `encode_scene` in
// lib.rs; pass ordering matches noclip's indirect pass semantically).
// Composition, in order:
//   refract = copy.sample(screen_uv + ripple) / exposure
//             (pass 1 baked exposure into the copy; divide it back
//             out — noclip's divide-by-ToneMapScale step — then the
//             final multiply below re-applies it exactly once)
//   refract = mix(refract * tint, water_fog, depth_fog_amount)
//             where depth_fog_amount comes from the linearized depth
//             difference between the sampled scene depth and this
//             surface (task simplification of noclip's
//             height-difference water fog; see below)
//   color   = refract + water_fog * pow(1 - dot(N, V), 3) * 0.5
//             (additive reflection term, geometric normal N)
//   out     = apply_fog(color) * exposure     alpha = 0.85
// Alpha testing, when set, still discards first. The shared-layout
// `light` attribute (location 7) is carried but ignored here: water
// is unaffected by chunk tint/vertex light (see `lib.rs`). `tint` is
// the textured/lightmapped albedo weakened to a 0.3 mix toward
// white, so the water texture/lightmap modulate the refraction
// without hiding
// the backdrop. Simplifications vs Source/noclip (documented):
// no normal map (two sine ripple taps from world position/time
// instead), no planar reflection render (flat sky/fog tint instead
// of a reflection texture/cubemap), depth-difference fog instead of
// height-difference fog, and pow3 fresnel instead of noclip's
// Schlick-5-with-0.2-floor. Original shader written for this project.

struct Uniforms {
    view_proj: mat4x4<f32>,
    lightmap_scale: f32,
    lighting_mode: u32,
    fog_start: f32,
    fog_end: f32,
    fog_color: vec3<f32>,
    fog_max_density: f32,
    camera_eye: vec3<f32>,
    zfar: f32,
    exposure: f32,
    znear: f32,
    water_time: f32,
    sun_enabled: f32,
    sun_direction: vec3<f32>,
    sun_cos_outer: f32,
    sun_color: vec3<f32>,
    sun_cos_inner: f32,
    cam_forward: vec3<f32>,
    cam_tan_half_fovy: f32,
    cam_right: vec3<f32>,
    cam_aspect: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

@group(1) @binding(0) var base_texture: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var lightmap_texture: texture_2d<f32>;
@group(1) @binding(3) var lightmap_sampler: sampler;
// Blend-target second texture, same slot as `textured.wgsl` (the base
// view itself when the chunk has no usable texture2). Water chunks
// carry blend 0 in practice, so this is declared for the shared bind
// group layout and mixed exactly like the textured path when set.
@group(1) @binding(4) var base_texture2: texture_2d<f32>;

// M7b scene copy (group 2): colour + depth copied after
// opaque+sky+sun, before water draws, so water never samples itself.
@group(2) @binding(0) var scene_color_texture: texture_2d<f32>;
@group(2) @binding(1) var scene_depth_texture: texture_depth_2d;
@group(2) @binding(2) var scene_copy_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec3<f32>,
    @location(3) lm_uv: vec2<f32>,
    @location(4) lm_enabled: f32,
    @location(5) alpha_test: f32,
    @location(6) blend: f32,
    @location(7) light: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) lm_uv: vec2<f32>,
    @location(3) lm_enabled: f32,
    @location(4) alpha_test: f32,
    @location(5) world_pos: vec3<f32>,
    @location(6) blend: f32,
    @location(7) screen_uv: vec2<f32>,
    @location(8) light: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = uniforms.view_proj * vec4<f32>(input.position, 1.0);
    let ndc = output.clip_position.xy / max(output.clip_position.w, 1e-6);
    output.screen_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    output.color = input.color;
    output.uv = input.uv;
    output.lm_uv = input.lm_uv;
    output.lm_enabled = input.lm_enabled;
    output.alpha_test = input.alpha_test;
    output.world_pos = input.position;
    output.blend = input.blend;
    output.light = input.light;
    return output;
}

// Linear fog in gamma space (see `shader.wgsl`).
fn apply_fog(color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    if (uniforms.fog_max_density <= 0.0) {
        return color;
    }
    let dist = length(world_pos - uniforms.camera_eye);
    let range = uniforms.fog_end - uniforms.fog_start;
    var factor = 1.0;
    if (range > 0.0001) {
        factor = clamp((dist - uniforms.fog_start) / range, 0.0, 1.0);
    } else if (dist < uniforms.fog_end) {
        factor = 0.0;
    }
    factor *= clamp(uniforms.fog_max_density, 0.0, 1.0);
    let color_gamma = pow(max(color, vec3<f32>(0.0)), vec3<f32>(0.45454545));
    let fog_gamma = clamp(uniforms.fog_color, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(mix(color_gamma, fog_gamma, factor), vec3<f32>(2.2));
}

// Geometric normal from screen-space derivatives (the vertex layout
// carries no normals); orientation toward the view happens in fs_main.
fn geometric_normal(v: vec3<f32>) -> vec3<f32> {
    var n = cross(dpdx(v), dpdy(v));
    let len = length(n);
    if (len <= 1e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    n = n / len;
    return n;
}

// Linearize a [0,1] depth value to a view-plane depth for the
// directx-style projection (0 -> znear, 1 -> zfar). CPU mirror
// `linearize_view_depth` in lib.rs.
fn linearize_view_depth(depth01: f32) -> f32 {
    let zn = max(uniforms.znear, 1e-4);
    let zf = max(uniforms.zfar, zn + 1e-3);
    let d = clamp(depth01, 0.0, 1.0);
    let denom = zf - d * (zf - zn);
    return clamp((zn * zf) / max(denom, 1e-6), zn, zf);
}

// Cheap procedural ripple (M7b simplification: no normal map) — two
// travelling sine taps over world XY plus time, amplitude a few
// thousandths of a UV, used to offset the refraction sample.
fn ripple_offset(world_pos: vec3<f32>) -> vec2<f32> {
    let t = uniforms.water_time;
    let a = sin(world_pos.x * 0.31 + t * 1.7) + sin(world_pos.y * 0.23 - t * 1.3);
    let b = sin(world_pos.x * 0.17 - t * 0.9) + sin(world_pos.y * 0.41 + t * 1.1);
    return vec2<f32>(a, b) * 0.0015;
}

fn load_scene_depth(uv: vec2<f32>) -> f32 {
    let dims = vec2<f32>(textureDimensions(scene_depth_texture));
    let coords = vec2<i32>(clamp(uv * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
    return textureLoad(scene_depth_texture, coords, 0);
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let base_texel = textureSample(base_texture, base_sampler, input.uv);
    // Same terrain-blend mix as `textured.wgsl` (blend 0 = base only;
    // absent texture2 is bound as the base view, a no-op mix).
    let blend = clamp(input.blend, 0.0, 1.0);
    var texel = base_texel;
    if (blend > 0.0) {
        let texel2 = textureSample(base_texture2, base_sampler, input.uv);
        texel = mix(base_texel, texel2, blend);
    }
    if (input.alpha_test > 0.0 && texel.a < input.alpha_test) {
        discard;
    }
    let albedo = texel.rgb * input.color;
    var base = albedo;
    if (input.lm_enabled > 0.5) {
        let lm = textureSample(lightmap_texture, lightmap_sampler, input.lm_uv);
        if (uniforms.lighting_mode == 2u) {
            let light = clamp(
                pow(max(lm.rgb, vec3<f32>(0.0)), vec3<f32>(0.45454545)) * uniforms.lightmap_scale,
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            base = albedo * light;
        } else if (uniforms.lighting_mode == 1u) {
            // Same P2 plateau fix as `textured.wgsl`: the GammaSpace
            // light term is unclamped, only the final colour is.
            let albedo_gamma = pow(max(albedo, vec3<f32>(0.0)), vec3<f32>(0.45454545));
            let light_gamma =
                pow(max(lm.rgb, vec3<f32>(0.0)), vec3<f32>(0.45454545)) * uniforms.lightmap_scale;
            base = clamp(
                pow(albedo_gamma * light_gamma, vec3<f32>(2.2)),
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
        } else {
            let light = clamp(lm.rgb * uniforms.lightmap_scale, vec3<f32>(0.0), vec3<f32>(1.0));
            base = albedo * light;
        }
    }

    var n = geometric_normal(input.world_pos);
    let view_vec = uniforms.camera_eye - input.world_pos;
    let view_len = length(view_vec);
    var v = vec3<f32>(0.0, 0.0, 1.0);
    if (view_len > 1e-6) {
        v = view_vec / view_len;
    }
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    let fres = pow(1.0 - ndv, 3.0);
    // Water fog / reflection tint: `fog_color` when a fog is configured,
    // else the uniform's blue-grey default (lib.rs). Display/gamma ->
    // linear for this working-space composition (scene fog below
    // treats it in gamma space like everyone else).
    let water_fog_linear = pow(
        clamp(uniforms.fog_color, vec3<f32>(0.0), vec3<f32>(1.0)),
        vec3<f32>(2.2),
    );
    let exposure = max(uniforms.exposure, 1e-4);
    let water_view_depth = dot(input.world_pos - uniforms.camera_eye, uniforms.cam_forward);
    var refract_uv = clamp(input.screen_uv + ripple_offset(input.world_pos), vec2<f32>(0.0), vec2<f32>(1.0));
    var scene_view_depth = linearize_view_depth(load_scene_depth(refract_uv));
    // In-front guard (noclip semantics): a distorted sample landing in
    // front of the water falls back to the undistorted sample.
    if (scene_view_depth < water_view_depth) {
        refract_uv = clamp(input.screen_uv, vec2<f32>(0.0), vec2<f32>(1.0));
        scene_view_depth = linearize_view_depth(load_scene_depth(refract_uv));
    }
    let depth_diff = max(scene_view_depth - water_view_depth, 0.0);
    let fog_range = select(
        250.0,
        max(uniforms.fog_end - uniforms.fog_start, 1.0),
        uniforms.fog_max_density > 0.0 && uniforms.fog_end > uniforms.fog_start,
    );
    let fog_amount = clamp(depth_diff / fog_range, 0.0, 1.0);
    // Undo the exposure pass 1 baked into the copy, tint weakly by the
    // textured/lightmapped albedo, then fog-mix by depth difference.
    let refract_unexposed = textureSampleLevel(scene_color_texture, scene_copy_sampler, refract_uv, 0.0).rgb / exposure;
    let tint = mix(vec3<f32>(1.0), clamp(base, vec3<f32>(0.0), vec3<f32>(1.0)), 0.3);
    let refracted = mix(refract_unexposed * tint, water_fog_linear, fog_amount);
    // Additive reflection term toward the sky/fog colour (noclip adds
    // reflect*fresnel; we have no reflection render, so the tint
    // stands in for the reflected sky), then scene fog, then exposure.
    let mixed = refracted + water_fog_linear * fres * 0.5;
    return vec4<f32>(apply_fog(mixed, input.world_pos) * uniforms.exposure, 0.85);
}
