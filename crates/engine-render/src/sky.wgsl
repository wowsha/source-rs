// M7 2D sky cube: a camera-centred unit cube (positions in
// `[-1, 1]^3`, one Float32x3 attribute) drawn after opaque geometry
// with depth test LessEqual and no depth write. The vertex shader
// places each corner at `camera_eye + normalize(pos) * zfar * 0.9`
// and snaps clip z to w (depth exactly 1.0, the `docs/RENDERER.md`
// §10.1 trick), so sky fragments survive only where nothing opaque
// wrote depth. The sky is NEVER fogged and ignores lights.
//
// Face selection by dominant direction axis, with the Source order
// rt/lf/bk/ft/up/dn = +x/-x/+y/-y/+z/-z. Per-face (right, up) screen
// bases seen from inside the cube (looking along the face direction):
//   +x: right -y, up +z      -x: right +y, up +z
//   +y: right +x, up +z      -y: right -x, up +z
//   +z: right -x, up +y      -z: right +x, up +y
// UVs are u = 0.5 + 0.5 * dot(dir, right) / dot(dir, face_dir) and
// v = 0.5 - 0.5 * dot(dir, up) / dot(dir, face_dir) (v grows downward
// in texture space), which keeps every face unmirrored and upright
// for a viewer looking at it with that face's up basis as screen up.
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

@group(1) @binding(0) var rt_texture: texture_2d<f32>;
@group(1) @binding(1) var lf_texture: texture_2d<f32>;
@group(1) @binding(2) var bk_texture: texture_2d<f32>;
@group(1) @binding(3) var ft_texture: texture_2d<f32>;
@group(1) @binding(4) var up_texture: texture_2d<f32>;
@group(1) @binding(5) var dn_texture: texture_2d<f32>;
@group(1) @binding(6) var sky_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) dir: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let dir = normalize(input.position);
    let world = uniforms.camera_eye + dir * (uniforms.zfar * 0.9);
    var clip = uniforms.view_proj * vec4<f32>(world, 1.0);
    clip.z = clip.w;
    output.clip_position = clip;
    output.dir = input.position;
    return output;
}

fn sample_sky(dir: vec3<f32>) -> vec3<f32> {
    let a = abs(dir);
    if (a.x >= a.y && a.x >= a.z) {
        if (dir.x >= 0.0) {
            // rt (+x): right -y, up +z.
            let uv = vec2<f32>(0.5 - 0.5 * dir.y / a.x, 0.5 - 0.5 * dir.z / a.x);
            return textureSampleLevel(rt_texture, sky_sampler, uv, 0.0).rgb;
        }
        // lf (-x): right +y, up +z.
        let uv = vec2<f32>(0.5 + 0.5 * dir.y / a.x, 0.5 - 0.5 * dir.z / a.x);
        return textureSampleLevel(lf_texture, sky_sampler, uv, 0.0).rgb;
    } else if (a.y >= a.z) {
        if (dir.y >= 0.0) {
            // bk (+y): right +x, up +z.
            let uv = vec2<f32>(0.5 + 0.5 * dir.x / a.y, 0.5 - 0.5 * dir.z / a.y);
            return textureSampleLevel(bk_texture, sky_sampler, uv, 0.0).rgb;
        }
        // ft (-y): right -x, up +z.
        let uv = vec2<f32>(0.5 - 0.5 * dir.x / a.y, 0.5 - 0.5 * dir.z / a.y);
        return textureSampleLevel(ft_texture, sky_sampler, uv, 0.0).rgb;
    } else if (dir.z >= 0.0) {
        // up (+z): right -x, up +y.
        let uv = vec2<f32>(0.5 - 0.5 * dir.x / a.z, 0.5 - 0.5 * dir.y / a.z);
        return textureSampleLevel(up_texture, sky_sampler, uv, 0.0).rgb;
    } else {
        // dn (-z): right +x, up +y.
        let uv = vec2<f32>(0.5 + 0.5 * dir.x / a.z, 0.5 - 0.5 * dir.y / a.z);
        return textureSampleLevel(dn_texture, sky_sampler, uv, 0.0).rgb;
    }
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(input.dir);
    return vec4<f32>(sample_sky(dir), 1.0);
}
