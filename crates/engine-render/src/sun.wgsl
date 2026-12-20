// M7b sun disc (`env_sun`): a bufferless fullscreen triangle whose
// fragment shader reconstructs the view ray from the camera basis in
// the shared uniform block and adds a soft disc around
// `sun_direction` (points *toward* the sun). Drawn in the sky pass
// after the 2D sky cube with additive blending, clip z set to w in
// the vertex shader (depth exactly 1.0) and a LessEqual depth test,
// no depth write — so the disc appears only over sky/clear pixels,
// is occluded by opaque geometry, and is never fogged (there is no
// fog term here at all). The disc falloff is a smoothstep between the
// uniform's precomputed inner/outer angular-radius cosines (CPU
// clamps the `SunDesc.size` diameter to 0.1..10 degrees; see
// `sun_uniforms` in lib.rs). No texture asset is involved.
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

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    // Fullscreen triangle: (-1,-1), (3,-1), (-1,3) in clip space.
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let pos = positions[vertex_index];
    var output: VertexOutput;
    // z = w pins depth to exactly 1.0 (the far plane), like the sky.
    output.clip_position = vec4<f32>(pos, 1.0, 1.0);
    output.ndc = pos;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    if (uniforms.sun_enabled <= 0.5) {
        return vec4<f32>(0.0);
    }
    // Physical screen-up for this right-handed basis is right x forward
    // (e.g. forward +X, right -Y gives up +Z).
    let cam_up = normalize(cross(uniforms.cam_right, uniforms.cam_forward));
    let ray = normalize(
        uniforms.cam_forward
            + uniforms.cam_right * (input.ndc.x * uniforms.cam_aspect * uniforms.cam_tan_half_fovy)
            + cam_up * (input.ndc.y * uniforms.cam_tan_half_fovy),
    );
    let cos_angle = dot(ray, normalize(uniforms.sun_direction));
    // sun_cos_inner > sun_cos_outer (inner radius is smaller), so this
    // smoothstep is 1 inside the inner disc, 0 outside the outer disc,
    // and soft across the rim between them.
    let falloff = smoothstep(uniforms.sun_cos_outer, uniforms.sun_cos_inner, cos_angle);
    // Exposure applies like every other fragment (before the target's
    // hardware sRGB encode); blending is additive `One/One`, so the
    // falloff rides in the colour and alpha is unused.
    return vec4<f32>(uniforms.sun_color * falloff * uniforms.exposure, 1.0);
}
