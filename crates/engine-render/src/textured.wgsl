// M2/M3 textured pipeline, with M3-calibration lightmap colour modes:
// same vertex layout and view-projection uniform as the flat pipeline
// (`shader.wgsl`), plus a base texture and a lightmap in bind group 1,
// sampled in the fragment shader. Original shader written for this
// project (no Valve HLSL).
//
// Colour plumbing (all modes): the base texture is uploaded as
// `Rgba8UnormSrgb` (hardware sRGB -> linear on sample), lightmap pages
// as `Rgba8Unorm` (linear luxels, no hardware decode), and the render
// target is `*UnormSrgb` (hardware linear -> sRGB on write).
//
// Lightmap modes (`uniforms.lighting_mode`, see `LightingMode` in
// `lib.rs` for the believed Source DX9 formula and reasoning):
//   0 Linear:        out = A_lin * clamp(L_lin * scale, 0, 1)
//   1 GammaSpace:    out = clamp(pow(pow(A_lin, 1/2.2)
//                              * pow(L_lin, 1/2.2) * scale, 2.2), 0, 1)
//   2 GammaLightmap: out = A_lin * clamp(pow(L_lin, 1/2.2) * scale, 0, 1)
// where A = texel * colour * light: `light` (location 7) is the
// per-vertex lighting multiplier baked on the CPU — matching
// `vertex_light` per-vertex, else the chunk tint, else white (see
// `baked_light` in `lib.rs`; world chunks carry white, so their
// shading is unchanged). Modes 1/2 gamma-encode the *lightmap* as
// well as the albedo: Source's luxel byte was a gamma-space value,
// and omitting that step (applying pow(..., 2.2) to a product that
// contains the linear light) double-gamma darkens shadows. Modes
// 0/2 clamp the light factor to [0, 1] before multiplying. Mode 1
// deliberately does not (P2): clamping `pow(L, 1/2.2) * scale` made
// every `L >= ~0.217` (at scale 2) display at full albedo, erasing
// bright lightmap gradients; only the final colour is clamped now.
//
// Fallback: chunks with no usable lightmap (page index out of range,
// page failed to upload, or empty `lm_uv`) carry `lm_enabled = 0` and
// skip all lightmap maths: `out = A_lin` at full brightness in every
// mode and at any scale (emissive/unlit surfaces are unaffected).
//
// Terrain blend (M7b): `blend` is a per-vertex weight (location 6)
// mixing the base texel toward `$basetexture2` at the same UVs
// (`texture2` binding 4; the base view itself when absent, so the mix
// is a no-op). Blend 0 skips the second sample.
//
// Alpha test (cutout): `alpha_test` is a per-chunk threshold replicated
// per vertex (0 = disabled). When enabled, texels with `a < alpha_test`
// are discarded before shading, so perforated materials (e.g. the
// trainstation gate lattice) show the geometry behind them instead of
// drawing their transparent texels opaque/black. The same entry point
// serves the translucent pipeline variant (M7): texel alpha then
// drives blending, and alpha testing still discards first.
//
// Fog (M7): applied last, in the same gamma-space convention as the
// GammaSpace lightmap mode — see `apply_fog` below.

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
    sky_enabled: f32,
    _sky_pad1: f32,
    _sky_pad2: f32,
    _sky_pad3: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

@group(1) @binding(0) var base_texture: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var lightmap_texture: texture_2d<f32>;
@group(1) @binding(3) var lightmap_sampler: sampler;
// Blend-target second texture (WorldVertexTransition `$basetexture2`),
// sampled with the base sampler at the same UVs. When the chunk has no
// usable texture2 the host binds the base view here, so the mix below
// is a no-op.
@group(1) @binding(4) var base_texture2: texture_2d<f32>;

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
    @location(7) light: vec3<f32>,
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
    output.light = input.light;
    return output;
}

// Linear fog in gamma space (see `shader.wgsl`): factor from the
// world distance to the camera eye, mix in gamma space, convert back
// to linear for the sRGB target. Disabled fog is an exact no-op.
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

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let base_texel = textureSample(base_texture, base_sampler, input.uv);
    // Terrain blend (M7b, WorldVertexTransition): mix toward the
    // second texture by the per-vertex weight. Blend 0 (the common
    // case, including empty producer data baked as 0) skips the
    // second sample entirely; with no usable texture2 the host bound
    // the base view in that slot, so any weight is a no-op. Base
    // textures are mip-0 only, so sampling texture2 under this
    // varying branch loses nothing.
    let blend = clamp(input.blend, 0.0, 1.0);
    var texel = base_texel;
    if (blend > 0.0) {
        let texel2 = textureSample(base_texture2, base_sampler, input.uv);
        texel = mix(base_texel, texel2, blend);
    }
    // Alpha-test cutout, before any shading: discard preserves whatever
    // was drawn behind this fragment (and writes no depth). Tested on
    // the *mixed* texel, so a blend of opaque+transparent texels
    // discards exactly like the blended surface reads.
    if (input.alpha_test > 0.0 && texel.a < input.alpha_test) {
        discard;
    }
    // Linear albedo (hardware-decoded) times the (white, for textured
    // chunks) colour times the per-vertex lighting multiplier:
    // matching `vertex_light`, else the chunk tint, else white —
    // baked on the CPU (`baked_light`), white for world chunks, so
    // this is a no-op there. Unlit chunks (no usable lightmap) keep
    // exactly this product, which is what darkens props/sprites.
    let albedo = texel.rgb * input.color * max(input.light, vec3<f32>(0.0));
    var out_linear = albedo;
    if input.lm_enabled > 0.5 {
        let lm = textureSample(lightmap_texture, lightmap_sampler, input.lm_uv);
        if uniforms.lighting_mode == 2u {
            // GammaLightmap: gamma-encoded light only, linear multiply.
            let light = clamp(
                pow(max(lm.rgb, vec3<f32>(0.0)), vec3<f32>(0.45454545)) * uniforms.lightmap_scale,
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            out_linear = albedo * light;
        } else if uniforms.lighting_mode == 1u {
            // GammaSpace: gamma-space product (Source DX9 form), converted
            // back to linear for the sRGB target's hardware encode. The
            // light term is NOT clamped (P2 plateau fix — clamping it
            // saturated every L >= ~0.217 at scale 2 to full albedo);
            // only the final colour is clamped to [0, 1].
            let albedo_gamma = pow(max(albedo, vec3<f32>(0.0)), vec3<f32>(0.45454545));
            let light_gamma =
                pow(max(lm.rgb, vec3<f32>(0.0)), vec3<f32>(0.45454545)) * uniforms.lightmap_scale;
            out_linear = clamp(
                pow(albedo_gamma * light_gamma, vec3<f32>(2.2)),
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
        } else {
            // Linear (mode 0 and any unknown code): plain linear multiply.
            let light = clamp(lm.rgb * uniforms.lightmap_scale, vec3<f32>(0.0), vec3<f32>(1.0));
            out_linear = albedo * light;
        }
    }
    // M7b tonemap exposure: applied after fog (gamma-space lighting modes
    // above are untouched), before the target's hardware sRGB encode.
    // exposure == 1.0 when no tonemap controller is present.
    return vec4<f32>(apply_fog(out_linear, input.world_pos) * uniforms.exposure, texel.a);
}
