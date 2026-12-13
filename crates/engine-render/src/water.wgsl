// M7 water pipeline (approximation — no refraction copy; that is
// M7b): same vertex layout and texture/lightmap bind group as
// `textured.wgsl`, drawn in the translucent pass. The base colour is
// the textured, lightmap-modulated albedo (same lighting modes as
// the opaque textured shader), then a fresnel term from the
// geometric (derivative) normal mixes it toward the fog/sky colour
// and lifts alpha into the 0.65..0.80 band:
//   fres  = pow(1 - dot(N, V), 3)
//   color = mix(base, fog_color, fres)
//   alpha = mix(0.65, 0.80, fres)
// Fog is applied last, in the same gamma-space convention as every
// other fragment. Alpha testing, when set, still discards first.
// Original shader written for this project.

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

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec3<f32>,
    @location(3) lm_uv: vec2<f32>,
    @location(4) lm_enabled: f32,
    @location(5) alpha_test: f32,
    @location(6) blend: f32,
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
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = uniforms.view_proj * vec4<f32>(input.position, 1.0);
    output.color = input.color;
    output.uv = input.uv;
    output.lm_uv = input.lm_uv;
    output.lm_enabled = input.lm_enabled;
    output.alpha_test = input.alpha_test;
    output.world_pos = input.position;
    output.blend = input.blend;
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
            let albedo_gamma = pow(max(albedo, vec3<f32>(0.0)), vec3<f32>(0.45454545));
            let light_gamma = clamp(
                pow(max(lm.rgb, vec3<f32>(0.0)), vec3<f32>(0.45454545)) * uniforms.lightmap_scale,
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            base = pow(albedo_gamma * light_gamma, vec3<f32>(2.2));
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
    // `fog_color` is a display/gamma value; convert the mix target to
    // linear for this working-space blend (fog below treats it in
    // gamma space like everyone else). At fres == 0 this is unused.
    let sky_linear = pow(
        clamp(uniforms.fog_color, vec3<f32>(0.0), vec3<f32>(1.0)),
        vec3<f32>(2.2),
    );
    let mixed = mix(base, sky_linear, fres);
    let alpha = mix(0.65, 0.80, fres);
    return vec4<f32>(apply_fog(mixed, input.world_pos), alpha);
}
