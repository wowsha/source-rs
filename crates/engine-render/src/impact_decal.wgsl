// Runtime impact decal pass (bullet holes, crossbow punctures, energy
// burns, explosion scorch marks). Original WGSL for this project. Quads
// are generated on the CPU in world space from the map scene's per-frame
// `ImpactDecal` list, oriented along the hit normal/tangent and lifted a
// small distance off the surface to avoid z-fighting. Drawn after opaque
// and translucent geometry with `LessEqual` depth testing and no depth
// writes; alpha-blended decals use `fs_alpha`, multiplicative scorch
// (`DecalModulate`) decals use `fs_modulate`.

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

@group(1) @binding(0) var decal_texture: texture_2d<f32>;
@group(1) @binding(1) var decal_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = uniforms.view_proj * vec4<f32>(input.position, 1.0);
    output.uv = input.uv;
    output.color = input.color;
    return output;
}

@fragment
fn fs_alpha(input: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(decal_texture, decal_sampler, input.uv);
    let alpha = clamp(texel.a * input.color.a, 0.0, 1.0);
    if (alpha <= 0.003) {
        discard;
    }
    return vec4<f32>(texel.rgb * input.color.rgb, alpha);
}

@fragment
fn fs_modulate(input: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(decal_texture, decal_sampler, input.uv);
    let alpha = clamp(texel.a * input.color.a, 0.0, 1.0);
    if (alpha <= 0.003) {
        discard;
    }
    // Source Material_Modulate: fold the decal alpha into the multiplier;
    // the pipeline multiplies the already-drawn destination by this colour.
    let multiplier = mix(vec3<f32>(0.5), texel.rgb * input.color.rgb, alpha);
    return vec4<f32>(max(multiplier, vec3<f32>(0.0)), 1.0);
}
