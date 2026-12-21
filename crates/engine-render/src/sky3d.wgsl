// 3D skybox geometry pass (P21). Skybox chunks are stored in skybox
// space: world positions translated by -sky_camera.origin (the BSP
// skybox region is already authored at 1/sky_camera.scale, default
// 1/16). The host builds a separate sky camera whose rotation is the
// main camera's rotation and whose eye is main_eye * SkyDesc.scale
// (with SkyDesc.scale == 1/entity_scale), matching the SDK
// CSkyboxView transform: origin_sky = skycam.origin + eye / scale.
// Sky geometry is drawn in a prepass before the main world (so the
// main world's depth clear always wins occlusion, exactly like the
// SDK clearing depth after drawing the skybox view), with the 2D sky
// cube behind it and the sun disc in front of the 2D sky but occluded
// by opaque 3D skybox geometry.
//
// Shading mirrors the world textured/flat paths with the same
// material/lightmap/alpha-test/terrain-blend contract, plus sky fog:
// fog color/max density come from the shared camera uniform, while
// fog start/end and the eye used for distance are in skybox space
// (host-scaled by SkyDesc.scale so the fog factor matches Source's
// uncompressed skybox fog distances). Exposure applies after fog.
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
    // Player HEV flashlight spot light (all-zero w = disabled).
    flashlight_pos_intensity: vec4<f32>,
    flashlight_dir_range: vec4<f32>,
    flashlight_color_spot: vec4<f32>,
    flashlight_params: vec4<f32>,
};

struct Sky3dParams {
    sky_view_proj: mat4x4<f32>,
    sky_camera_eye: vec3<f32>,
    fog_start: f32,
    fog_end: f32,
    _pad0: f32,
    _pad1: vec2<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(2) @binding(0) var<uniform> sky_params: Sky3dParams;

// Same texture/page bind group layout as the world textured pipeline
// (group 1), so app material wiring and scene cache bind groups are
// shared between world and skybox chunks.
@group(1) @binding(0) var base_texture: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var lightmap_texture: texture_2d<f32>;
@group(1) @binding(3) var lightmap_sampler: sampler;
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
    @location(5) sky_pos: vec3<f32>,
    @location(6) blend: f32,
    @location(7) light: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = sky_params.sky_view_proj * vec4<f32>(input.position, 1.0);
    output.color = input.color;
    output.uv = input.uv;
    output.lm_uv = input.lm_uv;
    output.lm_enabled = input.lm_enabled;
    output.alpha_test = input.alpha_test;
    output.sky_pos = input.position;
    output.blend = input.blend;
    output.light = input.light;
    return output;
}

// Scene fog (P7) over skybox-space distances: squared factor, linear
// mix in linear light (uniforms.fog_color is linearised on the CPU),
// matching `apply_fog_scene` in `scene_common.wgsl`. Disabled fog
// (shared max_density == 0) is an exact no-op.
fn apply_sky_fog(color: vec3<f32>, sky_pos: vec3<f32>) -> vec3<f32> {
    if (uniforms.fog_max_density <= 0.0) {
        return color;
    }
    let dist = length(sky_pos - sky_params.sky_camera_eye);
    let range = sky_params.fog_end - sky_params.fog_start;
    var factor = 0.0;
    if (range > 0.0001) {
        factor = clamp((dist - sky_params.fog_start) / range, 0.0, 1.0);
    } else if (dist >= sky_params.fog_end) {
        factor = 1.0;
    }
    factor = min(factor, clamp(uniforms.fog_max_density, 0.0, 1.0));
    factor = factor * factor;
    return mix(color, uniforms.fog_color, factor);
}

@fragment
fn fs_textured(input: VertexOutput) -> @location(0) vec4<f32> {
    let base_texel = textureSample(base_texture, base_sampler, input.uv);
    let blend = clamp(input.blend, 0.0, 1.0);
    var texel = base_texel;
    if (blend > 0.0) {
        let texel2 = textureSample(base_texture2, base_sampler, input.uv);
        texel = mix(base_texel, texel2, blend);
    }
    if (input.alpha_test > 0.0 && texel.a < input.alpha_test) {
        discard;
    }
    let albedo = texel.rgb * input.color * max(input.light, vec3<f32>(0.0));
    var out_linear = albedo;
    if (input.lm_enabled > 0.5) {
        let lm = textureSample(lightmap_texture, lightmap_sampler, input.lm_uv);
        // RGBM-packed linear light, scale 6.0 (P1); no upper clamp.
        let lm_linear = max(lm.rgb, vec3<f32>(0.0)) * max(lm.a, 0.0) * 6.0;
        let scale = max(uniforms.lightmap_scale, 0.0);
        let a = max(albedo, vec3<f32>(0.0));
        if uniforms.lighting_mode == 2u {
            let light = pow(lm_linear, vec3<f32>(0.45454545)) * scale;
            out_linear = a * light;
        } else if uniforms.lighting_mode == 1u {
            let albedo_gamma = pow(a, vec3<f32>(0.45454545));
            let light_gamma = pow(lm_linear, vec3<f32>(0.45454545)) * scale;
            out_linear = max(
                pow(albedo_gamma * light_gamma, vec3<f32>(2.2)),
                vec3<f32>(0.0),
            );
        } else {
            out_linear = a * lm_linear * scale;
        }
    }
    return vec4<f32>(apply_sky_fog(out_linear, input.sky_pos) * uniforms.exposure, texel.a);
}

@fragment
fn fs_flat(input: VertexOutput) -> @location(0) vec4<f32> {
    let surface = input.color * max(input.light, vec3<f32>(0.0));
    return vec4<f32>(apply_sky_fog(surface, input.sky_pos) * uniforms.exposure, 1.0);
}

@fragment
fn fs_flat_translucent(input: VertexOutput) -> @location(0) vec4<f32> {
    let surface = input.color * max(input.light, vec3<f32>(0.0));
    return vec4<f32>(apply_sky_fog(surface, input.sky_pos) * uniforms.exposure, 0.5);
}
