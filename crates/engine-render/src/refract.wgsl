// Refract glass pass (P19; original WGSL for this project, formula mirrors
// noclip Material_Refract.ts / docs/RENDERER.md §A.4):
//   - screen-space refraction from the opaque scene copy, offset by the
//     bump/normal-map XY perturbation * `$refractamount`;
//   - blurred framebuffer: small cross/box tap kernel scaled by
//     `$refractblur` (<= 2 UV pixels);
//   - `$refracttint` (linear) and optional `$refracttinttexture`;
//   - optional envmap add (tint only, no fresnel), mirroring noclip;
//   - scene fog and exposure exactly like the textured pass (the scene
//     copy is stored exposed, so it is divided by exposure first).
// Drawn in the translucent pass with alpha blending and no depth writes.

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

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct MaterialFx {
    envmap_tint_enabled: vec4<f32>,
    envmap_grade: vec4<f32>,
    flags: vec4<f32>,
    phong_tint_boost: vec4<f32>,
    phong_params: vec4<f32>,
    phong_fresnel: vec4<f32>,
    extra: vec4<f32>,
};

struct MaterialExt {
    detail: vec4<f32>,
    detail_tint: vec4<f32>,
    detail_offset: vec4<f32>,
    self_illum: vec4<f32>,
    self_illum_params: vec4<f32>,
    self_illum_flags: vec4<f32>,
    bump: vec4<f32>,
    refract: vec4<f32>,
    refract_tint: vec4<f32>,
    flags: vec4<f32>,
};

@group(1) @binding(0) var base_texture: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(5) var envmap_cube: texture_cube<f32>;
@group(1) @binding(8) var cube_sampler: sampler;
@group(1) @binding(9) var<storage, read> material_fx: array<MaterialFx>;
@group(1) @binding(14) var bump_texture: texture_2d<f32>;
@group(1) @binding(16) var refract_tint_texture: texture_2d<f32>;
@group(1) @binding(17) var<storage, read> material_ext: array<MaterialExt>;

@group(2) @binding(0) var scene_color_texture: texture_2d<f32>;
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
    @location(8) fog_mode: f32,
    @location(9) normal: vec3<f32>,
    @location(10) fx_index: f32,
    @location(11) sprite: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) fog_mode: f32,
    @location(4) normal: vec3<f32>,
    @location(5) @interpolate(flat) fx_index: f32,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = uniforms.view_proj * vec4<f32>(input.position, 1.0);
    output.uv = input.uv;
    output.world_pos = input.position;
    output.color = input.color;
    output.fog_mode = input.fog_mode;
    output.normal = input.normal;
    output.fx_index = input.fx_index;
    return output;
}

fn geometric_normal(world_pos: vec3<f32>) -> vec3<f32> {
    var n = cross(dpdx(world_pos), dpdy(world_pos));
    let len = length(n);
    if (len <= 1e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    n = n / len;
    let view_dir = uniforms.camera_eye - world_pos;
    if (dot(n, view_dir) < 0.0) {
        n = -n;
    }
    return n;
}

fn reflection_dir(normal: vec3<f32>, to_eye: vec3<f32>) -> vec3<f32> {
    let reflected = 2.0 * dot(normal, to_eye) * normal - dot(normal, normal) * to_eye;
    let len = length(reflected);
    if (len <= 1e-6) {
        return normal;
    }
    return reflected / len;
}

fn raw_rgb(color: vec3<f32>) -> vec3<f32> {
    return pow(max(color, vec3<f32>(0.0)), vec3<f32>(0.45454545));
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let fx_count = arrayLength(&material_fx);
    let fx_slot = min(u32(max(input.fx_index, 0.0) + 0.5), fx_count - 1u);
    let fx = material_fx[fx_slot];
    let ext_count = arrayLength(&material_ext);
    let ext_slot = min(u32(max(input.fx_index, 0.0) + 0.5), ext_count - 1u);
    let ext = material_ext[ext_slot];

    let base_texel = textureSample(base_texture, base_sampler, input.uv);
    let dims = vec2<f32>(max(textureDimensions(scene_color_texture), vec2<u32>(1u)));
    let screen_uv = clamp(input.clip_position.xy / dims, vec2<f32>(0.0), vec2<f32>(1.0));
    let amount = ext.refract.y;

    // Distortion from the bump / normal map (or local look-direction
    // warp when `$localrefract` is set).
    var nxy = vec2<f32>(0.0);
    if (ext.bump.x > 0.5) {
        let bump_sample = textureSample(bump_texture, base_sampler, input.uv);
        let raw = raw_rgb(bump_sample.rgb);
        nxy = raw.xy * 2.0 - vec2<f32>(1.0);
        if (ext.bump.y > 0.0) {
            nxy *= ext.bump.y;
        }
    }
    var offset = nxy * amount * 0.05;
    if (ext.refract.w > 0.5) {
        offset += (vec2<f32>(0.5) - input.uv) * amount * 0.05;
    }
    offset = clamp(offset, vec2<f32>(-0.1), vec2<f32>(0.1));
    let refract_uv = clamp(screen_uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));

    // Cross blur kernel around the refracted sample (radius in pixels
    // scaled by `$refractblur`; max 2 -> 3 pixel offset).
    let radius = vec2<f32>(clamp(ext.refract.z, 0.0, 2.0) * 1.5) / dims;
    var acc = textureSampleLevel(scene_color_texture, scene_copy_sampler, refract_uv, 0.0).rgb * 2.0;
    acc += textureSampleLevel(
        scene_color_texture,
        scene_copy_sampler,
        clamp(refract_uv + vec2<f32>(radius.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)),
        0.0,
    ).rgb;
    acc += textureSampleLevel(
        scene_color_texture,
        scene_copy_sampler,
        clamp(refract_uv - vec2<f32>(radius.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)),
        0.0,
    ).rgb;
    acc += textureSampleLevel(
        scene_color_texture,
        scene_copy_sampler,
        clamp(refract_uv + vec2<f32>(0.0, radius.y), vec2<f32>(0.0), vec2<f32>(1.0)),
        0.0,
    ).rgb;
    acc += textureSampleLevel(
        scene_color_texture,
        scene_copy_sampler,
        clamp(refract_uv - vec2<f32>(0.0, radius.y), vec2<f32>(0.0), vec2<f32>(1.0)),
        0.0,
    ).rgb;
    let scene_linear = (acc / 6.0) / max(uniforms.exposure, 1e-4);

    var refracted = scene_linear * clamp(base_texel.rgb, vec3<f32>(0.0), vec3<f32>(4.0));
    let tint = ext.refract_tint.rgb;
    var tint_mul = tint;
    if (ext.refract_tint.w > 0.5) {
        let ts = textureSample(refract_tint_texture, base_sampler, input.uv);
        tint_mul *= ts.rgb;
    }
    refracted *= tint_mul;

    // Optional envmap add (noclip refract adds graded env without fresnel).
    if (fx.envmap_tint_enabled.w > 0.5) {
        var normal = geometric_normal(input.world_pos);
        if (length(input.normal) > 1e-6) {
            normal = normalize(input.normal);
        }
        let to_eye = normalize(uniforms.camera_eye - input.world_pos);
        let refl = reflection_dir(normal, to_eye);
        let env_sample = textureSampleLevel(envmap_cube, cube_sampler, refl, 0.0).rgb;
        var env_color = env_sample * fx.envmap_tint_enabled.rgb;
        env_color = mix(env_color, env_color * env_color, fx.envmap_grade.x);
        let luma = dot(vec3<f32>(0.299, 0.587, 0.114), env_color);
        env_color = mix(vec3<f32>(luma), env_color, fx.envmap_grade.y);
        refracted += env_color;
    }

    let fogged = apply_fog_scene(
        refracted,
        input.world_pos,
        uniforms.camera_eye,
        uniforms.fog_start,
        uniforms.fog_end,
        uniforms.fog_max_density,
        uniforms.fog_color,
        input.fog_mode,
    );
    return vec4<f32>(fogged * uniforms.exposure, clamp(base_texel.a, 0.0, 1.0));
}
