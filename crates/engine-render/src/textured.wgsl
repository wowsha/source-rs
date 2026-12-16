// M2/M3 textured pipeline, with M3-calibration lightmap colour modes:
// same vertex layout and view-projection uniform as the flat pipeline
// (`shader.wgsl`), plus a base texture and a lightmap in bind group 1,
// sampled in the fragment shader. Original shader written for this
// project (no Valve HLSL).
//
// Colour plumbing (all modes): the base texture is uploaded as
// `Rgba8UnormSrgb` (hardware sRGB -> linear on sample), lightmap pages
// as `Rgba8Unorm` holding RGBM-packed luxels (unpacked in
// `scene_common.wgsl` as `rgb * a * 6.0`, range 0..6), and the render
// target is `*UnormSrgb` (hardware linear -> sRGB on write).
//
// Lightmap curve (`uniforms.lighting_mode`, shared with `water.wgsl`
// via `scene_common.wgsl`): 0 Linear (noclip HDR-linear, default),
// 1 GammaSpace (DX9 emulation), 2 GammaLightmap. No upper clamp is
// applied to the light term so HDR luxels/bounce gradients survive;
// only the sRGB target's encode clamps. See `LightingMode` in `lib.rs`.
// A = texel * colour * light: `light` (location 7) is the per-vertex
// lighting multiplier baked on the CPU — matching `vertex_light`
// per-vertex, else the chunk tint, else white (see `baked_light` in
// `lib.rs`; world chunks carry white, so their shading is unchanged).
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
// Fog (M7/P7): applied last in linear light via the shared
// `apply_fog_scene` helper (squared factor, linear mix, `$nofog` and
// additive-black chunk modes at vertex location 8).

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
    // P7 fog policy: 0 normal, 1 $nofog, 2 additive-black.
    @location(8) fog_mode: f32,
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
    @location(8) fog_mode: f32,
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
    output.fog_mode = input.fog_mode;
    return output;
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
        let lm_sample = textureSample(lightmap_texture, lightmap_sampler, input.lm_uv);
        let light_linear = lightmap_unpack(lm_sample);
        out_linear = lightmap_apply_curve(
            albedo,
            light_linear,
            uniforms.lightmap_scale,
            uniforms.lighting_mode,
        );
    }
    // M7b tonemap exposure: applied after fog, before the target's
    // hardware sRGB encode. exposure == 1.0 when no controller is present.
    let fogged = apply_fog_scene(
        out_linear,
        input.world_pos,
        uniforms.camera_eye,
        uniforms.fog_start,
        uniforms.fog_end,
        uniforms.fog_max_density,
        uniforms.fog_color,
        input.fog_mode,
    );
    return vec4<f32>(fogged * uniforms.exposure, texel.a);
}
