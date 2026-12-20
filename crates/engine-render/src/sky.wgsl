// M7 2D sky cube: a camera-centred unit cube (positions in
// `[-1, 1]^3`, one Float32x3 attribute) drawn after opaque geometry
// with depth test LessEqual and no depth write. The vertex shader
// places each corner at `camera_eye + normalize(pos) * zfar * 0.9`
// and snaps clip z to w (depth exactly 1.0, the `docs/RENDERER.md`
// §10.1 trick), so sky fragments survive only where nothing opaque
// wrote depth. The sky is NEVER fogged and ignores lights.
//
// Face selection by dominant direction axis, with the Source order
// rt/lf/bk/ft/up/dn = +x/-x/+y/-y/+z/-z. Per-face (right, up) bases:
//   +x: right -y, up +z      -x: right +y, up +z
//   +y: right +x, up +z      -y: right -x, up +z
//   +z: right -y, up -x      -z: right -y, up +x
// The side faces' bases are the obvious face-centred ones. The up/dn
// bases are NOT the face-centred ones a naive "look straight up"
// derivation gives (+z: right -x, up +y): Source's sky textures are
// authored against the cube-plane encoding noclip's SkyboxRenderer
// uses (per-face plane codes rt 0x503, lf 0x413, bk 0x153, ft 0x043,
// up 0x205, dn 0x304 over axes [-s, s, -t, t, -1, +1] — semantic
// reference, re-derived here): for up that is x=-t, y=-s, z=+1, i.e.
// right -y / up -x; for dn x=+t, y=-s, z=-1, i.e. right -y / up +x.
// The old up/dn bases were rotated 90 degrees from these, so the edge
// shared with the back face sampled the texture's top row instead of
// its left column — the pale band/seam at the top of the sky. With
// the bases above every face is unmirrored (right x up = -face_dir)
// and cube corners correspond (e.g. bk's top-left corner and up's
// top-left corner are the same world direction (-1,+1,+1)).
// UVs are u = 0.5 + 0.5 * dot(dir, right) / dot(dir, face_dir) and
// v = 0.5 - 0.5 * dot(dir, up) / dot(dir, face_dir) (v grows downward
// in texture space). Exposure is applied like every other fragment
// (noclip's sky also goes through OutputLinearColor's tone-map scale);
// the sky is still never fogged. Original shader written for this
// project; face bases cross-checked against noclip (MIT).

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

// Half-texel inset at face edges (noclip's seamClamp semantics): at
// u/v exactly 0 or 1 the bilinear footprint reaches the texel row
// beyond the edge; insetting by half a texel keeps each face sampling
// texels that belong to it at the shared cube edges.
fn inset_uv(uv_in: vec2<f32>, dims: vec2<u32>) -> vec2<f32> {
    let half_texel = vec2<f32>(0.5) / vec2<f32>(max(dims, vec2<u32>(1u)));
    return clamp(uv_in, half_texel, vec2<f32>(1.0) - half_texel);
}

fn sample_sky(dir: vec3<f32>) -> vec3<f32> {
    let a = abs(dir);
    if (a.x >= a.y && a.x >= a.z) {
        if (dir.x >= 0.0) {
            // rt (+x): right -y, up +z.
            let uv = inset_uv(vec2<f32>(0.5 - 0.5 * dir.y / a.x, 0.5 - 0.5 * dir.z / a.x), textureDimensions(rt_texture));
            return textureSampleLevel(rt_texture, sky_sampler, uv, 0.0).rgb;
        }
        // lf (-x): right +y, up +z.
        let uv = inset_uv(vec2<f32>(0.5 + 0.5 * dir.y / a.x, 0.5 - 0.5 * dir.z / a.x), textureDimensions(lf_texture));
        return textureSampleLevel(lf_texture, sky_sampler, uv, 0.0).rgb;
    } else if (a.y >= a.z) {
        if (dir.y >= 0.0) {
            // bk (+y): right +x, up +z.
            let uv = inset_uv(vec2<f32>(0.5 + 0.5 * dir.x / a.y, 0.5 - 0.5 * dir.z / a.y), textureDimensions(bk_texture));
            return textureSampleLevel(bk_texture, sky_sampler, uv, 0.0).rgb;
        }
        // ft (-y): right -x, up +z.
        let uv = inset_uv(vec2<f32>(0.5 - 0.5 * dir.x / a.y, 0.5 - 0.5 * dir.z / a.y), textureDimensions(ft_texture));
        return textureSampleLevel(ft_texture, sky_sampler, uv, 0.0).rgb;
    } else if (dir.z >= 0.0) {
        // up (+z): right -y, up -x (noclip plane 0x205: x=-t, y=-s).
        let uv = inset_uv(vec2<f32>(0.5 - 0.5 * dir.y / a.z, 0.5 + 0.5 * dir.x / a.z), textureDimensions(up_texture));
        return textureSampleLevel(up_texture, sky_sampler, uv, 0.0).rgb;
    } else {
        // dn (-z): right -y, up +x (noclip plane 0x304: x=+t, y=-s).
        let uv = inset_uv(vec2<f32>(0.5 - 0.5 * dir.y / a.z, 0.5 - 0.5 * dir.x / a.z), textureDimensions(dn_texture));
        return textureSampleLevel(dn_texture, sky_sampler, uv, 0.0).rgb;
    }
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(input.dir);
    // Exposure like every other fragment; still never fogged ($nofog).
    // Sky faces carry their material decode colour/HDR scale already
    // (HDR-compressed: rgb * a * $color * 8 decoded to linear Rgba16Float,
    // LDR: sRGB texel * $color), so no extra gain is applied here.
    return vec4<f32>(sample_sky(dir) * uniforms.exposure, 1.0);
}
