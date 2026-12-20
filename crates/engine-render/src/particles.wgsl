// Dynamic particle / sprite-card pass.
//
// Original WGSL written for this project (no Valve HLSL). Behavioural
// reference: noclip Material_SpriteCard.ts (MIT) for frame blending,
// max-luminance frame selection, dual sequence blending and additive
// premultiplication; the shared uniform block matches textured.wgsl so fog,
// exposure and the camera basis come from the same per-frame uniforms.
//
// Instanced rendering: a static unit quad (corner in [-1,1], base uv 0..1)
// is billboarded around each instance's world centre using the camera right
// and up vectors (or a world-aligned basis for orientation_type 2), rotated
// in-plane by the instance rotation and scaled by its world-space radius.
// The fragment shader samples up to two animation frames for each of two
// sheet sequences, applies the SpriteCard operator chain and writes to the
// sRGB target (hardware sRGB decode on the sprite texture, hardware sRGB
// encode on write), depth-tested against the opaque scene without depth
// writes.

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

struct MaterialParams {
    // x: flag bitmask, y: sequence blend mode, z/w unused.
    flags: vec4<u32>,
    // rgb = VMT modulation colour multiplier (gamma space), a = alpha mul.
    color_mul: vec4<f32>,
    // x = add_base_texture2 factor.
    extra: vec4<f32>,
};

@group(1) @binding(0) var sprite_texture: texture_2d<f32>;
@group(1) @binding(1) var sprite_sampler: sampler;
@group(1) @binding(2) var<uniform> material: MaterialParams;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) base_uv: vec2<f32>,
    @location(1) uv0: vec2<f32>,
    @location(2) uv1: vec2<f32>,
    @location(3) uv2: vec2<f32>,
    @location(4) uv3: vec2<f32>,
    @location(5) uv4: vec2<f32>,
    @location(6) color: vec3<f32>,
    @location(7) alpha: f32,
    @location(8) blend0: f32,
    @location(9) blend1: f32,
    @location(10) world_pos: vec3<f32>,
};

fn apply_uv(base: vec2<f32>, sb: vec4<f32>) -> vec2<f32> {
    return base * sb.xy + sb.zw;
}

@vertex
fn vs_main(
    @location(0) corner: vec2<f32>,
    @location(1) base_uv: vec2<f32>,
    @location(2) center_size: vec4<f32>,
    @location(3) rot_orient_blend: vec4<f32>,
    @location(4) color_alpha: vec4<f32>,
    @location(5) uv0: vec4<f32>,
    @location(6) uv1: vec4<f32>,
    @location(7) uv2: vec4<f32>,
    @location(8) uv3: vec4<f32>,
    @location(9) uv4: vec4<f32>,
) -> VertexOutput {
    var output: VertexOutput;
    let center = center_size.xyz;
    let size = center_size.w;
    let rotation = rot_orient_blend.x;
    let orientation = rot_orient_blend.y;
    let cs = cos(rotation);
    let sn = sin(rotation);
    let rx = corner.x * cs - corner.y * sn;
    let ry = corner.x * sn + corner.y * cs;

    var right = uniforms.cam_right;
    var up = normalize(cross(uniforms.cam_right, uniforms.cam_forward));
    if orientation > 1.5 {
        // World-aligned quad (noclip orientation_type 2, forward +Z).
        right = vec3<f32>(0.0, 0.0, -1.0);
        up = vec3<f32>(0.0, 1.0, 0.0);
    }
    let world = center + right * (rx * size) + up * (ry * size);
    output.clip_position = uniforms.view_proj * vec4<f32>(world, 1.0);
    output.world_pos = world;
    output.base_uv = base_uv;
    output.uv0 = apply_uv(base_uv, uv0);
    output.uv1 = apply_uv(base_uv, uv1);
    output.uv2 = apply_uv(base_uv, uv2);
    output.uv3 = apply_uv(base_uv, uv3);
    output.uv4 = apply_uv(base_uv, uv4);
    output.color = pow(max(color_alpha.rgb * material.color_mul.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
    output.alpha = color_alpha.a * material.color_mul.a;
    output.blend0 = rot_orient_blend.z;
    output.blend1 = rot_orient_blend.w;
    return output;
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(vec3<f32>(0.3, 0.59, 0.11), c);
}

fn frame_blend(sample_a: vec4<f32>, sample_b: vec4<f32>, blend: f32, max_lum: bool) -> vec4<f32> {
    if max_lum {
        let lum_a = luminance(sample_a.rgb * blend);
        let lum_b = luminance(sample_b.rgb * (1.0 - blend));
        if lum_a > lum_b {
            return sample_a;
        }
        return sample_b;
    }
    return mix(sample_a, sample_b, blend);
}

fn apply_fog(color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    if uniforms.fog_max_density <= 0.0 {
        return color;
    }
    let dist = length(world_pos - uniforms.camera_eye);
    let range = uniforms.fog_end - uniforms.fog_start;
    var factor = 1.0;
    if range > 0.0001 {
        factor = clamp((dist - uniforms.fog_start) / range, 0.0, 1.0);
    } else if dist < uniforms.fog_end {
        factor = 0.0;
    }
    factor *= clamp(uniforms.fog_max_density, 0.0, 1.0);
    let color_gamma = pow(max(color, vec3<f32>(0.0)), vec3<f32>(0.45454545));
    let fog_gamma = clamp(uniforms.fog_color, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(mix(color_gamma, fog_gamma, factor), vec3<f32>(2.2));
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let flags = material.flags.x;
    let blend_frames = (flags & 1u) != 0u;
    let max_lum1 = (flags & 2u) != 0u;
    let max_lum2 = (flags & 4u) != 0u;
    let dual_sequence = (flags & 8u) != 0u;
    let has_base_texture2 = (flags & 16u) != 0u;
    let add_self = (flags & 32u) != 0u;
    let extract_green_alpha = (flags & 64u) != 0u;
    let use_alpha_test = (flags & 512u) != 0u;
    let no_fog = (flags & 256u) != 0u;

    let base00 = textureSample(sprite_texture, sprite_sampler, input.uv0);
    var base0 = base00;
    if max_lum1 {
        let base01 = textureSample(sprite_texture, sprite_sampler, input.uv1);
        base0 = frame_blend(base00, base01, input.blend0, true);
    } else if blend_frames {
        let base01 = textureSample(sprite_texture, sprite_sampler, input.uv1);
        base0 = mix(base00, base01, input.blend0);
    }

    var base = base0;
    if dual_sequence {
        let base10 = textureSample(sprite_texture, sprite_sampler, input.uv2);
        let base11 = textureSample(sprite_texture, sprite_sampler, input.uv3);
        let base1 = frame_blend(base10, base11, input.blend1, max_lum2);
        let blend_mode = material.flags.y;
        if blend_mode == 0u {
            base = (base0 + base1) * 0.5;
        } else if blend_mode == 1u {
            base = vec4<f32>(base1.rgb, base.a);
        } else if blend_mode == 2u {
            base = vec4<f32>(mix(base0.rgb, base1.rgb, base1.a), base.a);
        }
    }

    var final_color = base;
    let entity_color = vec4<f32>(input.color, input.alpha);
    let add_factor = material.extra.x;
    if has_base_texture2 {
        let a0 = final_color.a * entity_color.a;
        var rgb0 = final_color.rgb * a0;
        if extract_green_alpha {
            rgb0 = rgb0 + add_factor * entity_color.a * rgb0;
        } else {
            let tex2 = textureSample(sprite_texture, sprite_sampler, input.uv4);
            rgb0 = rgb0 + add_factor * entity_color.a * tex2.rgb;
        }
        final_color = vec4<f32>(rgb0 * entity_color.rgb, a0);
    } else if add_self {
        let a0 = final_color.a * entity_color.a;
        var rgb0 = final_color.rgb * a0;
        rgb0 = rgb0 + add_factor * entity_color.a * rgb0;
        final_color = vec4<f32>(rgb0 * entity_color.rgb, a0);
    } else if ((flags & 128u) != 0u) {
        let scaled = final_color * entity_color;
        final_color = vec4<f32>(scaled.rgb * scaled.a, scaled.a);
    } else {
        final_color = final_color * entity_color;
    }

    if use_alpha_test && final_color.a < (1.0 / 255.0) {
        discard;
    }
    if final_color.a <= 0.0 && ((flags & 128u) == 0u) {
        discard;
    }

    var out_rgb = final_color.rgb;
    if !no_fog && ((flags & 128u) == 0u) {
        out_rgb = apply_fog(out_rgb, input.world_pos);
    }
    return vec4<f32>(out_rgb * uniforms.exposure, final_color.a);
}
