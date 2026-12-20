// Dynamic model pass (NPCs and other movable static meshes).
//
// Original WGSL written for this project. Geometry is a static mesh vertex /
// index buffer (LOD0 studio meshes transformed per instance by a model
// matrix supplied as instanced vertex attributes). Shared camera/fog/sun
// uniforms come from the scene uniform bind group (group 0); group 1 binds
// the mesh material's sRGB base texture, a sampler and a material colour.
// Shading is intentionally simple: ambient + sun diffuse, fog from the
// shared `apply_fog_scene` helper (prepended from `scene_common.wgsl`),
// exposure, sRGB target. Opaque, depth-tested and depth-writing so models
// sort correctly against the static world and each other.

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
    // rgb = mesh/base colour (linear), a = opacity multiplier.
    color: vec4<f32>,
};

@group(1) @binding(0) var base_texture: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var<uniform> material: MaterialParams;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // Instance model matrix columns (world = M * local).
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    // Per-instance tint (rgb, a = alpha multiplier).
    @location(7) tint: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) world_normal: vec3<f32>,
    @location(3) color: vec3<f32>,
    @location(4) alpha: f32,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let model = mat4x4<f32>(input.m0, input.m1, input.m2, input.m3);
    let world = model * vec4<f32>(input.position, 1.0);
    output.clip_position = uniforms.view_proj * world;
    output.world_pos = world.xyz;
    let normal_mat = mat3x3<f32>(
        model[0].xyz,
        model[1].xyz,
        model[2].xyz,
    );
    let raw_normal = normal_mat * input.normal;
    let len = length(raw_normal);
    if (len > 0.0001) {
        output.world_normal = raw_normal / len;
    } else {
        output.world_normal = vec3<f32>(0.0, 0.0, 1.0);
    }
    output.uv = input.uv;
    output.color = input.tint.rgb * material.color.rgb;
    output.alpha = input.tint.a * material.color.a;
    return output;
}

// Screen-space fade overlay (intro fades): fullscreen triangle drawn after
// every world pass, alpha-blended over the frame.
struct FadeParams {
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> fade: FadeParams;

@vertex
fn vs_fade(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

@fragment
fn fs_fade() -> @location(0) vec4<f32> {
    return fade.color;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(base_texture, base_sampler, input.uv);
    if (texel.a < 0.05) {
        discard;
    }
    let albedo = max(texel.rgb * input.color, vec3<f32>(0.0));
    var lit = albedo * 0.55;
    if (uniforms.sun_enabled > 0.5) {
        let ndl = max(dot(normalize(input.world_normal), normalize(uniforms.sun_direction)), 0.0);
        lit = lit + albedo * uniforms.sun_color * (ndl * 0.75);
    } else {
        lit = albedo * 0.85;
    }
    let fog_color = max(uniforms.fog_color, vec3<f32>(0.0));
    let fogged = apply_fog_scene(
        lit,
        input.world_pos,
        uniforms.camera_eye,
        uniforms.fog_start,
        uniforms.fog_end,
        uniforms.fog_max_density,
        fog_color,
        0.0,
    );
    return vec4<f32>(fogged * uniforms.exposure, input.alpha);
}
