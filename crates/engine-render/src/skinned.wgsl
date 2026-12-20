// Skinned studio-model pass (NPCs and first-person viewmodels). Original
// WGSL written for this project; scene fog/exposure math comes from the
// shared `scene_common.wgsl` helpers and the vertex-lit lighting mirrors
// the project's Source-style VertexLitGeneric approach (ambient tint plus
// wrapped sun diffuse). No Valve HLSL was copied.
//
// Group 0: shared scene camera uniform (same 208-byte block as
//          textured.wgsl; view_proj is unused here because each draw
//          carries its own clip_from_model matrix).
// Group 1: base texture + sampler + iris texture (eyes only).
// Group 2: per-draw uniform (dynamic offset): clip_from_model,
//          world_from_model, tint/sun, params
//          (x = alpha test threshold, y = fog enabled, z = bone array
//          base offset, w = bone count for this draw), eye origin/scale
//          and eye up/zoffset (w = 0 disables the eye path).
// Group 3: bone matrix storage buffer (`array<mat4x4<f32>>`).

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

struct DrawUniform {
    clip_from_model: mat4x4<f32>,
    world_from_model: mat4x4<f32>,
    tint_sun: vec4<f32>,
    params: vec4<f32>,
    // rgb = world-space eyeball center, w = iris scale (0 disables).
    eye_origin_scale: vec4<f32>,
    // rgb = world-space eyeball up, w = gaze horizontal offset.
    eye_up_offset: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(1) @binding(0) var base_texture: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var iris_texture: texture_2d<f32>;
@group(2) @binding(0) var<uniform> draw: DrawUniform;
@group(3) @binding(0) var<storage, read> bones: array<mat4x4<f32>>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) bone_indices: vec4<u32>,
    @location(4) bone_weights: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) world_normal: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let bone_base = u32(draw.params.z + 0.5);
    let bone_count = u32(draw.params.w + 0.5);
    let total_bones = arrayLength(&bones);
    var pos = vec3<f32>(0.0);
    var nrm = vec3<f32>(0.0);
    var total_weight = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let w = input.bone_weights[i];
        if (w > 0.0) {
            let local_bone = u32(input.bone_indices[i]);
            if (local_bone < bone_count) {
                let slot = bone_base + local_bone;
                if (slot < total_bones) {
                    let m = bones[slot];
                    pos += w * (m * vec4<f32>(input.position, 1.0)).xyz;
                    nrm += w * (m * vec4<f32>(input.normal, 0.0)).xyz;
                    total_weight += w;
                }
            }
        }
    }
    // Malformed/empty influences fall back to the bind-space vertex so the
    // draw still produces something finite instead of collapsing to origin.
    if (total_weight <= 1e-6) {
        pos = input.position;
        nrm = input.normal;
    } else if (abs(total_weight - 1.0) > 1e-3) {
        pos = pos / total_weight;
        nrm = nrm / total_weight;
    }
    var out: VertexOutput;
    out.clip_position = draw.clip_from_model * vec4<f32>(pos, 1.0);
    out.uv = input.uv;
    let world4 = draw.world_from_model * vec4<f32>(pos, 1.0);
    out.world_pos = world4.xyz;
    let n4 = draw.world_from_model * vec4<f32>(nrm, 0.0);
    let nlen = length(n4.xyz);
    if (nlen > 1e-6) {
        out.world_normal = n4.xyz / nlen;
    } else {
        out.world_normal = vec3<f32>(0.0, 0.0, 1.0);
    }
    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(base_texture, base_sampler, input.uv);
    if (draw.params.x > 0.0 && texel.a < draw.params.x) {
        discard;
    }
    var surface_rgb = texel.rgb;
    var glint = 0.0;
    let eye_scale = draw.eye_origin_scale.w;
    if (eye_scale > 0.0) {
        // Source-style eye shader: project a view-facing iris disc onto the
        // sclera surface in world space and composite it by iris alpha. The
        // gaze offset shifts the projection horizontally; the eyeball up
        // vector keeps the iris upright as the skinned head turns.
        let eye_origin = draw.eye_origin_scale.xyz;
        var eye_up = draw.eye_up_offset.xyz;
        let eye_up_len = length(eye_up);
        if (eye_up_len > 1e-5) {
            eye_up = eye_up / eye_up_len;
        } else {
            eye_up = vec3<f32>(0.0, 0.0, 1.0);
        }
        let to_camera = uniforms.camera_eye - eye_origin;
        let to_camera_len = length(to_camera);
        var look = vec3<f32>(0.0, 1.0, 0.0);
        if (to_camera_len > 1e-5) {
            look = to_camera / to_camera_len;
        } else {
            let from_surface = eye_origin - input.world_pos;
            let from_len = length(from_surface);
            if (from_len > 1e-5) {
                look = from_surface / from_len;
            }
        }
        var right = cross(look, eye_up);
        let right_len = length(right);
        if (right_len > 1e-5) {
            right = right / right_len;
        } else {
            var alt = cross(eye_up, vec3<f32>(1.0, 0.0, 0.0));
            if (length(alt) < 1e-5) {
                alt = cross(eye_up, vec3<f32>(0.0, 1.0, 0.0));
            }
            right = normalize(alt);
        }
        look = normalize(look + right * (draw.eye_up_offset.w * 2.0));
        right = cross(look, eye_up);
        let right2_len = length(right);
        if (right2_len > 1e-5) {
            right = right / right2_len;
        } else {
            right = vec3<f32>(1.0, 0.0, 0.0);
        }
        var iris_up = cross(right, look);
        let iris_up_len = length(iris_up);
        if (iris_up_len > 1e-5) {
            iris_up = iris_up / iris_up_len;
        } else {
            iris_up = eye_up;
        }
        let iris_uv = vec2<f32>(
            dot(eye_origin - input.world_pos, right) * eye_scale + 0.5,
            dot(eye_origin - input.world_pos, iris_up) * eye_scale + 0.5,
        );
        let iris_texel = textureSample(iris_texture, base_sampler, iris_uv);
        let iris_alpha = clamp(iris_texel.a, 0.0, 1.0);
        surface_rgb = mix(surface_rgb, iris_texel.rgb, iris_alpha);
        // Small additive catchlight (Source model glint is unlit-additive).
        let glint_d = iris_uv - vec2<f32>(0.42, 0.40);
        glint = exp(-dot(glint_d, glint_d) / 0.0018);
    }
    let n = normalize(input.world_normal);
    var light = max(draw.tint_sun.rgb, vec3<f32>(0.0));
    let sun_scale = draw.tint_sun.w;
    if (sun_scale > 0.0 && uniforms.sun_enabled > 0.5) {
        let sun_dir = normalize(uniforms.sun_direction);
        let ndl = dot(n, sun_dir);
        // Wrapped diffuse keeps faces turned away from the sun readable,
        // matching the project's half-Lambert vertex-lit prop path.
        let wrapped = ndl * 0.5 + 0.5;
        light += max(uniforms.sun_color, vec3<f32>(0.0)) * (wrapped * wrapped) * sun_scale;
    }
    var lit = surface_rgb * light;
    lit += vec3<f32>(1.0, 0.97, 0.90) * (glint * 0.55);
    var out_color = lit;
    if (draw.params.y > 0.5) {
        out_color = apply_fog_scene(
            lit,
            input.world_pos,
            uniforms.camera_eye,
            uniforms.fog_start,
            uniforms.fog_end,
            uniforms.fog_max_density,
            uniforms.fog_color,
            0.0,
        );
    }
    return vec4<f32>(out_color * uniforms.exposure, texel.a);
}
