// Water pipeline (Source 1 `Water` shader look, original WGSL).
//
// Bind groups (see `lib.rs`):
//   group 0: camera uniform (view-proj, fog, sun, exposure, water_time, ...)
//   group 1: base texture + repeat sampler, lightmap, base_texture2 (or
//            the primary water `$normalmap` in slot 4 for water chunks),
//            envmap cubemap, envmap mask, phong texture, cube sampler,
//            material-fx storage, second normal map (10), flow/DUDV map
//            (11), WaterFx storage (13, indexed by `Vertex::fx_index`
//            from location 10)
//   group 2: scene colour + depth copies taken after opaque+sky+sun
//            (water never samples itself)
//   group 3: 2D sky cube fallback faces (rt/lf/bk/ft/up/dn + sampler)
//
// Shading model:
//   1. Geometric normal from derivatives; tangent frame built from it.
//   2. Procedural world-space ripple (P18 fallback, also mixed at reduced
//      strength under real normal maps).
//   3. Real VMT normal maps (`$normalmap` / `$normalmap2`) sampled in
//      three scrolling layers (base, 0.1x diagonal, 0.45x swapped using
//      `$scroll1` / `$scroll2`, `$scale`), mirroring Source's
//      MULTITEXTURE layout; `$flowmap` / `$bumpmap` DUDV map adds
//      scrolling distortion. Tangent-space normals are decoded from
//      sRGB-uploaded textures via exact sRGB inverse. Normal-map detail
//      fades with cheap-water LOD.
//   4. Refraction samples the scene-copy colour/depth at a UV offset
//      from the water normal and flow map, scaled by `$refractamount`
//      and reduced near the surface; in-front samples fall back to the
//      undistorted coordinate. `$waterblurrefract` averages a 5-tap
//      neighbourhood. `$refracttint` (linear) and a weak base-texture
//      tint color the refraction.
//   5. Depth-aware water fog: refracted world point height below the
//      surface is fogged toward `$fogcolor` over `$fogstart..$fogend`
//      when `$fogenable` is set, else toward the scene fog colour over
//      the scene fog range (P18 behavior).
//   6. Reflection: world-space reflect(-V, N). Parsed above-water Water
//      chunks sample the planar reflection target (mirrored-camera
//      opaque+sky view clipped at the water plane) when the host
//      rendered one, projected through the reflected camera and
//      perturbed by the normal/flow maps. Otherwise (or at invalid
//      projected UVs / `$forceenvmap` / `$forcecheap` / camera
//      underwater) fall back to the high-resolution 2D sky cube, the
//      wired `$envmap` cubemap (tinted by `$envmaptint`/`$reflecttint`),
//      or the fog colour; above-water SSR layers local reflections on
//      the fallback path. `$reflectamount` scales reflection weight and
//      the far cheap-water blend toward fog.
//   7. Fresnel: procedural P18 chunks keep Schlick F0=0.02 with a 0.1
//      floor; parsed Water VMT chunks use HL2 reflectance (0.2 floor
//      looking down, 1.0 at grazing) scaled by `$reflectamount`; the
//      beneath (`$abovewater 0`) side also weakens reflection since the
//      camera is underwater. `env_sun` adds a tight + broad specular
//      glint on the reflected vector.
//   8. Cheap-water LOD: `$cheapwaterstartdistance`..`$cheapwaterenddistance`
//      (default 800..1600 for procedural P18 chunks), `$forcecheap`
//      pins the cheap path (fogged reflection, reduced ripple detail).
//   9. Scene distance fog (`apply_fog_scene`) then exposure, alpha 0.85.
//  10. Paired `$abovewater 1` / `$abovewater 0` (`*_beneath`) chunks on
//      the same plane are split by the renderer on the camera's side of
//      the water surface; the beneath side also dims reflection above.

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

@group(1) @binding(0) var base_texture: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var lightmap_texture: texture_2d<f32>;
@group(1) @binding(3) var lightmap_sampler: sampler;
// Slot 4 is reused as the primary water `$normalmap` (water chunks do
// not use the terrain texture2 blend; keeps sampled textures <= 16).
@group(1) @binding(4) var water_normal_texture: texture_2d<f32>;
@group(1) @binding(5) var envmap_cube: texture_cube<f32>;
@group(1) @binding(8) var cube_sampler: sampler;
@group(1) @binding(10) var water_normal2_texture: texture_2d<f32>;
@group(1) @binding(11) var water_flow_texture: texture_2d<f32>;

// Mirrors `WaterFxUniform` in `water_fx.rs` (ten vec4<f32>).
struct WaterFx {
    scroll_normal: vec4<f32>,
    normal_scale_bump: vec4<f32>,
    refract: vec4<f32>,
    reflect: vec4<f32>,
    fog_color: vec4<f32>,
    fog_range: vec4<f32>,
    cheap: vec4<f32>,
    flags: vec4<f32>,
    flow: vec4<f32>,
    envmap_tint: vec4<f32>,
};

@group(1) @binding(13) var<storage, read> water_fx: array<WaterFx>;

@group(2) @binding(0) var scene_color_texture: texture_2d<f32>;
@group(2) @binding(1) var scene_depth_texture: texture_depth_2d;
@group(2) @binding(2) var scene_copy_sampler: sampler;
// Planar water reflection target (HDR opaque+sky rendered from the
// mirrored camera) and its per-frame reflected view-projection/plane.
@group(2) @binding(3) var scene_reflection_texture: texture_2d<f32>;

struct ReflectionParams {
    reflected_view_proj: mat4x4<f32>,
    plane_z: f32,
    enabled: f32,
    _pad: vec2<f32>,
};

@group(2) @binding(4) var<uniform> reflection_params: ReflectionParams;

@group(3) @binding(0) var sky_rt_texture: texture_2d<f32>;
@group(3) @binding(1) var sky_lf_texture: texture_2d<f32>;
@group(3) @binding(2) var sky_bk_texture: texture_2d<f32>;
@group(3) @binding(3) var sky_ft_texture: texture_2d<f32>;
@group(3) @binding(4) var sky_up_texture: texture_2d<f32>;
@group(3) @binding(5) var sky_dn_texture: texture_2d<f32>;
@group(3) @binding(6) var sky_sampler: sampler;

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
    @location(10) fx_index: f32,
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
    @location(8) light: vec3<f32>,
    @location(9) fog_mode: f32,
    @location(10) @interpolate(flat) fx_index: f32,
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
    output.fx_index = input.fx_index;
    return output;
}

fn geometric_normal(v: vec3<f32>) -> vec3<f32> {
    var n = cross(dpdx(v), dpdy(v));
    let len = length(n);
    if (len <= 1e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    n = n / len;
    return n;
}

fn linearize_view_depth(depth01: f32) -> f32 {
    let zn = max(uniforms.znear, 1e-4);
    let zf = max(uniforms.zfar, zn + 1e-3);
    let d = clamp(depth01, 0.0, 1.0);
    let denom = zf - d * (zf - zn);
    return clamp((zn * zf) / max(denom, 1e-6), zn, zf);
}

fn inset_uv(uv_in: vec2<f32>, dims: vec2<u32>) -> vec2<f32> {
    let half_texel = vec2<f32>(0.5) / vec2<f32>(max(dims, vec2<u32>(1u)));
    return clamp(uv_in, half_texel, vec2<f32>(1.0) - half_texel);
}

fn sample_sky_cube(dir: vec3<f32>) -> vec3<f32> {
    let a = abs(dir);
    if (a.x >= a.y && a.x >= a.z) {
        if (dir.x >= 0.0) {
            let uv = inset_uv(vec2<f32>(0.5 - 0.5 * dir.y / a.x, 0.5 - 0.5 * dir.z / a.x), textureDimensions(sky_rt_texture));
            return textureSampleLevel(sky_rt_texture, sky_sampler, uv, 0.0).rgb;
        }
        let uv = inset_uv(vec2<f32>(0.5 + 0.5 * dir.y / a.x, 0.5 - 0.5 * dir.z / a.x), textureDimensions(sky_lf_texture));
        return textureSampleLevel(sky_lf_texture, sky_sampler, uv, 0.0).rgb;
    } else if (a.y >= a.z) {
        if (dir.y >= 0.0) {
            let uv = inset_uv(vec2<f32>(0.5 + 0.5 * dir.x / a.y, 0.5 - 0.5 * dir.z / a.y), textureDimensions(sky_bk_texture));
            return textureSampleLevel(sky_bk_texture, sky_sampler, uv, 0.0).rgb;
        }
        let uv = inset_uv(vec2<f32>(0.5 - 0.5 * dir.x / a.y, 0.5 - 0.5 * dir.z / a.y), textureDimensions(sky_ft_texture));
        return textureSampleLevel(sky_ft_texture, sky_sampler, uv, 0.0).rgb;
    } else if (dir.z >= 0.0) {
        let uv = inset_uv(vec2<f32>(0.5 - 0.5 * dir.y / a.z, 0.5 + 0.5 * dir.x / a.z), textureDimensions(sky_up_texture));
        return textureSampleLevel(sky_up_texture, sky_sampler, uv, 0.0).rgb;
    } else {
        let uv = inset_uv(vec2<f32>(0.5 - 0.5 * dir.y / a.z, 0.5 - 0.5 * dir.x / a.z), textureDimensions(sky_dn_texture));
        return textureSampleLevel(sky_dn_texture, sky_sampler, uv, 0.0).rgb;
    }
}

// Exact inverse of the hardware sRGB decode applied when textures were
// uploaded as Rgba8UnormSrgb: recovers authored 0..1 data (normal / DUDV
// maps) instead of perceptual colour.
fn raw_rgb(color: vec3<f32>) -> vec3<f32> {
    let c = clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    let lo = c * 12.92;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

struct TangentFrame {
    t: vec3<f32>,
    b: vec3<f32>,
};

fn tangent_frame(geo_n: vec3<f32>) -> TangentFrame {
    var helper = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(geo_n.z) > 0.99) {
        helper = vec3<f32>(1.0, 0.0, 0.0);
    }
    var t = cross(helper, geo_n);
    let tlen = length(t);
    if (tlen > 1e-6) {
        t = t / tlen;
    } else {
        t = vec3<f32>(1.0, 0.0, 0.0);
    }
    let b = cross(geo_n, t);
    return TangentFrame(t, b);
}

// Procedural two-octave ripple slope (P18 fallback / subtle detail under
// normal maps): two 64-unit waves plus one 23-unit wave faded by `lod`.
// CPU mirror `water_ripple_slope` in lib.rs - keep constants in sync.
fn ripple_slope(world_pos: vec3<f32>, lod: f32) -> vec2<f32> {
    let t = uniforms.water_time;
    let p = world_pos.xy;
    let d1 = vec2<f32>(0.94386, 0.33035);
    let d2 = vec2<f32>(-0.41036, 0.91194);
    let d3 = vec2<f32>(0.8, -0.6);
    let s1 = 0.13744;
    let s2 = 0.09817;
    let s3 = 0.15025;
    let ph1 = 0.09817 * dot(d1, p) - t * 0.9;
    let ph2 = 0.09817 * dot(d2, p) - t * 1.3;
    let ph3 = 0.27318 * dot(d3, p) - t * 2.1;
    var grad = d1 * (s1 * cos(ph1)) + d2 * (s2 * cos(ph2)) + d3 * (s3 * lod * cos(ph3));
    let total = s1 + s2 + s3;
    let amp_scale = mix(0.55, 1.0, lod);
    grad *= (0.38 / total) * amp_scale;
    return grad;
}

struct WaterNormal {
    value: vec3<f32>,
    tangent_xy: vec2<f32>,
    flow_xy: vec2<f32>,
};

// Sample the scrolling DUDV / flow map with Source's two-phase flow
// blend (noclip `SampleFlowMap`, `Material_Water.ts:25-48`): the DUDV
// map's RG channels are an unsigned normal decoded to a tangent flow
// vector (0.5 neutral), which displaces two phase-offset samples by
// `$flow_uvscrolldistance`, blended with complementary triangle weights
// over `$flow_timeintervalinseconds`. The lookup UV is aligned to the
// water's `$scale` UV transform; a slow `$scroll1` drift keeps neutral
// DUDV fields moving.
fn sample_flow(fx: WaterFx, uv: vec2<f32>) -> vec2<f32> {
    if (fx.flags.z < 0.5) {
        return vec2<f32>(0.0, 0.0);
    }
    let scale = max(fx.normal_scale_bump.xy, vec2<f32>(0.001, 0.001));
    let base_uv = uv * scale;
    let intervals = uniforms.water_time / (max(fx.flow.y, 0.01) * 2.0);
    let scroll_time1 = fract(intervals);
    let scroll_time2 = fract(intervals + 0.5);
    let phase1 = floor(intervals) * 0.311;
    let phase2 = floor(intervals + 0.5) * 0.311 + 0.5;
    let flow_sample = textureSample(water_flow_texture, base_sampler, base_uv);
    let flow_vector = raw_rgb(flow_sample.rgb).xy * 2.0 - vec2<f32>(1.0, 1.0);
    let displacement = fx.flow.z * flow_vector;
    let drift = fx.scroll_normal.xy * uniforms.water_time * 0.35;
    let sample1 = textureSample(
        water_flow_texture,
        base_sampler,
        base_uv + drift + vec2<f32>(phase1, phase1) + scroll_time1 * displacement,
    );
    let sample2 = textureSample(
        water_flow_texture,
        base_sampler,
        base_uv - drift * 0.7 + vec2<f32>(phase2, phase2)
            + scroll_time2 * displacement,
    );
    let weight1 = abs(scroll_time2 * 2.0 - 1.0);
    let weight2 = abs(scroll_time1 * 2.0 - 1.0);
    let blended = raw_rgb(sample1.rgb) * weight1 + raw_rgb(sample2.rgb) * weight2;
    let raw = blended.xy * 2.0 - vec2<f32>(1.0, 1.0);
    // `$flow_bumpstrength` scales the distortion vector (bounded so a
    // pathological VMT cannot fold the refraction UV across the screen).
    return clamp(raw * clamp(fx.flow.x, 0.0, 4.0), vec2<f32>(-2.0), vec2<f32>(2.0));
}

fn water_normal(
    fx: WaterFx,
    geo_n: vec3<f32>,
    world_pos: vec3<f32>,
    uv: vec2<f32>,
    lod: f32,
) -> WaterNormal {
    let frame = tangent_frame(geo_n);
    let slope = ripple_slope(world_pos, lod);
    let slope_world = vec3<f32>(slope.x, slope.y, 0.0);
    let proc_slope = vec2<f32>(-dot(slope_world, frame.t), -dot(slope_world, frame.b));
    let proc_nts = normalize(vec3<f32>(proc_slope.x, proc_slope.y, 1.0));

    let time = uniforms.water_time;
    let scale = max(fx.normal_scale_bump.xy, vec2<f32>(0.001, 0.001));
    let scroll1 = fx.scroll_normal.xy;
    let scroll2 = fx.scroll_normal.zw;
    let flow = sample_flow(fx, uv);

    if (fx.flags.x < 0.5) {
        var out: WaterNormal;
        out.value = normalize(
            frame.t * proc_nts.x + frame.b * proc_nts.y + geo_n * proc_nts.z
        );
        out.tangent_xy = proc_nts.xy;
        out.flow_xy = flow;
        return out;
    }

    // Three-layer scrolling normal map (Source MULTITEXTURE layout,
    // reimplemented): base uv scaled by `$scale`, a 45-degree small-scale
    // layer (0.1x) and a swapped-axis layer (0.45x), each on its own
    // scroll offset; when `$normalmap2` is authored it supplies layer 3.
    // Detail fades with cheap-water LOD.
    let detail = clamp(lod, 0.0, 1.0);
    let uv0 = uv * scale + scroll1 * time;
    let diag = vec2<f32>(uv.x + uv.y, uv.y - uv.x) * 0.1 * scale + scroll1 * time;
    let cross_uv = vec2<f32>(uv.y, uv.x) * 0.45 * scale + scroll2 * time;
    let s0 = textureSample(water_normal_texture, base_sampler, uv0);
    let n0 = raw_rgb(s0.rgb) * 2.0 - 1.0;
    let s1 = textureSample(water_normal_texture, base_sampler, diag);
    let n1 = raw_rgb(s1.rgb) * 2.0 - 1.0;
    var n2: vec3<f32>;
    if (fx.flags.y > 0.5) {
        let s2 = textureSample(water_normal2_texture, base_sampler, cross_uv);
        n2 = raw_rgb(s2.rgb) * 2.0 - 1.0;
    } else {
        let s2 = textureSample(water_normal_texture, base_sampler, cross_uv);
        n2 = raw_rgb(s2.rgb) * 2.0 - 1.0;
    }
    let normal_strength = 2.2 * fx.normal_scale_bump.z * mix(0.30, 1.0, detail);
    var nxy = (n0.xy + n1.xy + n2.xy) * (1.0 / 3.0) * normal_strength;
    // Bounded tangent slope so the normal stays above the horizon.
    let nlen = length(nxy);
    if (nlen > 0.92) {
        nxy = nxy * (0.92 / nlen);
    }
    let combined = normalize(vec3<f32>(proc_nts.xy * 0.28 + nxy, 1.0));
    let txy = combined.xy;
    let tz = sqrt(max(1.0 - dot(txy, txy), 0.001));
    var out: WaterNormal;
    out.value = normalize(frame.t * txy.x + frame.b * txy.y + geo_n * tz);
    out.tangent_xy = txy;
    out.flow_xy = flow;
    return out;
}

// Schlick fresnel, F0 = 0.02, with a 0.1 floor (P18 pinned; CPU mirror
// `water_fresnel` in lib.rs).
fn schlick_fresnel(ndv: f32) -> f32 {
    let c = clamp(ndv, 0.0, 1.0);
    let f = 0.02 + 0.98 * pow(1.0 - c, 5.0);
    return clamp(max(f, 0.1), 0.0, 1.0);
}

// Procedural P18 height-fog amount (scene fog range scaled by density);
// CPU mirror `water_height_fog_amount` in lib.rs.
fn height_fog_amount(height_depth: f32) -> f32 {
    let use_range = uniforms.fog_max_density > 0.0 && uniforms.fog_end > uniforms.fog_start;
    let start = select(0.0, uniforms.fog_start, use_range);
    let end = select(200.0, uniforms.fog_end, use_range);
    var amt = 0.0;
    if (end > start) {
        amt = clamp((height_depth - start) / (end - start), 0.0, 1.0);
    } else {
        amt = select(0.0, 1.0, height_depth >= end);
    }
    let density = select(1.0, clamp(uniforms.fog_max_density, 0.0, 1.0), use_range);
    return amt * density;
}

// Water-material volume fog (`$fogcolor`, `$fogstart..$fogend`): linear
// ramp over the vertical depth of the refracted point below the surface.
fn water_fog_amount(height_depth: f32, start: f32, end: f32) -> f32 {
    let range = end - start;
    if (range > 0.0001) {
        return clamp((height_depth - start) / range, 0.0, 1.0);
    }
    return select(0.0, 1.0, height_depth >= end);
}

fn reconstruct_scene_world(uv: vec2<f32>, view_depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    var cam_up = cross(uniforms.cam_right, uniforms.cam_forward);
    let ulen = length(cam_up);
    if (ulen > 1e-6) {
        cam_up = cam_up / ulen;
    } else {
        cam_up = vec3<f32>(0.0, 0.0, 1.0);
    }
    let ray = uniforms.cam_forward
        + uniforms.cam_right * (ndc.x * uniforms.cam_aspect * uniforms.cam_tan_half_fovy)
        + cam_up * (ndc.y * uniforms.cam_tan_half_fovy);
    return uniforms.camera_eye + ray * view_depth;
}

fn load_scene_depth(uv: vec2<f32>) -> f32 {
    let dims = vec2<f32>(textureDimensions(scene_depth_texture));
    let coords = vec2<i32>(clamp(uv * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
    return textureLoad(scene_depth_texture, coords, 0);
}

fn sample_scene_color(uv: vec2<f32>, exposure: f32) -> vec3<f32> {
    return textureSampleLevel(scene_color_texture, scene_copy_sampler, uv, 0.0).rgb / exposure;
}

// Screen-space reflection against the pre-water scene colour/depth copy
// (opaque world + sky, captured before any water draws). Marches the
// reflected ray from the water surface in exponentially growing world
// steps and tests each projected sample against the copied depth; a hit
// returns (linear colour, confidence) and misses return alpha 0 so the
// caller falls back to the sky/environment reflection. The confidence
// fades near screen edges and with ray distance.
fn screen_space_reflection(
    origin: vec3<f32>,
    dir: vec3<f32>,
    exposure: f32,
) -> vec4<f32> {
    let zn = max(uniforms.znear, 1e-4);
    let zf = max(uniforms.zfar, zn + 1e-3);
    var t = 4.0;
    for (var i = 0; i < 20; i = i + 1) {
        let p = origin + dir * t;
        let clip = uniforms.view_proj * vec4<f32>(p, 1.0);
        if (clip.w > 0.1) {
            let ndc = clip.xy / clip.w;
            if (ndc.x > -0.98 && ndc.x < 0.98 && ndc.y > -0.98 && ndc.y < 0.98) {
                let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                let depth01 = load_scene_depth(uv);
                let scene_depth = linearize_view_depth(depth01);
                let ray_depth = clip.w;
                if (scene_depth < zf * 0.99 && ray_depth > scene_depth + max(1.5, scene_depth * 0.003)) {
                    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
                    let edge_fade = smoothstep(0.0, 0.12, edge);
                    let dist_fade = 1.0 - smoothstep(1200.0, 3200.0, t);
                    let color = sample_scene_color(uv, exposure);
                    return vec4<f32>(color, clamp(edge_fade * dist_fade, 0.0, 1.0));
                }
            }
        }
        t = t * 1.33 + 2.0;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Resolve this chunk's WaterFx entry (entry 0 is the procedural
    // fallback; chunk i uses i+1 via the baked fx_index attribute).
    let fx_count = arrayLength(&water_fx);
    let fx_slot = min(u32(max(input.fx_index, 0.0) + 0.5), fx_count - 1u);
    let fx = water_fx[fx_slot];

    // Base texture (real Water VMTs carry no $basetexture; the app wires
    // a white 1x1 fallback so the water pipeline is selected anyway).
    let texel = textureSample(base_texture, base_sampler, input.uv);
    if (input.alpha_test > 0.0 && texel.a < input.alpha_test) {
        discard;
    }
    let albedo = texel.rgb * input.color;
    var base = albedo;
    if (input.lm_enabled > 0.5) {
        let lm_sample = textureSample(lightmap_texture, lightmap_sampler, input.lm_uv);
        let light_linear = lightmap_unpack(lm_sample);
        base = lightmap_apply_curve(
            albedo,
            light_linear,
            uniforms.lightmap_scale,
            uniforms.lighting_mode,
        );
    }

    let view_vec = uniforms.camera_eye - input.world_pos;
    let view_len = length(view_vec);
    var v = vec3<f32>(0.0, 0.0, 1.0);
    if (view_len > 1e-6) {
        v = view_vec / view_len;
    }
    var geo_n = geometric_normal(input.world_pos);
    if (dot(geo_n, v) < 0.0) {
        geo_n = -geo_n;
    }

    // Cheap-water factor: 0 near, 1 far (or pinned by $forcecheap);
    // `lod` is 1 near, 0 far and drives ripple/normal-map detail.
    var cheap_factor = 0.0;
    if (fx.cheap.z > 0.5) {
        cheap_factor = 1.0;
    } else if (fx.cheap.y > fx.cheap.x) {
        cheap_factor = smoothstep(fx.cheap.x, fx.cheap.y, view_len);
    } else {
        cheap_factor = select(0.0, 1.0, view_len >= fx.cheap.y);
    }
    let lod = 1.0 - clamp(cheap_factor, 0.0, 1.0);

    let wn = water_normal(fx, geo_n, input.world_pos, input.uv, lod);
    let n = wn.value;
    let ndv = clamp(dot(n, v), 0.0, 1.0);

    // Water fog colour & height-fog amount: VMT fog when $fogenable is
    // set, otherwise the scene fog uniforms (P18 behavior).
    var water_fog_linear = clamp(uniforms.fog_color, vec3<f32>(0.0), vec3<f32>(1.0));
    var fog_amount = 0.0;
    let exposure = max(uniforms.exposure, 1e-4);
    // Screen UV from the rasterized fragment coordinate (`VertexOutput`'s
    // `@builtin(position)` is the framebuffer pixel coord in a fragment
    // shader), not a vertex clip-space varying: large water quads can
    // have corners behind the camera whose negative clip.w would corrupt
    // perspective-interpolated NDC UVs. Dividing by the scene-copy size
    // maps row 0 to the top, matching the copy/depth texel space.
    let screen_dims = vec2<f32>(max(textureDimensions(scene_color_texture), vec2<u32>(1u)));
    let screen_uv = clamp(input.clip_position.xy / screen_dims, vec2<f32>(0.0), vec2<f32>(1.0));
    let water_view_depth = dot(input.world_pos - uniforms.camera_eye, uniforms.cam_forward);
    let base_uv = screen_uv;
    let base_scene_depth = linearize_view_depth(load_scene_depth(base_uv));
    let shallow_factor = smoothstep(0.0, 48.0, max(base_scene_depth - water_view_depth, 0.0));
    let is_material_water = fx.fog_range.z > 0.5;
    let refract_unit = select(0.03, 0.06, is_material_water);
    let refract_strength = clamp(fx.refract.x * refract_unit, 0.0, 0.15);
    let flow_strength = fx.refract.x * 0.008
        * clamp(lod * 0.75 + 0.25, 0.0, 1.0);
    var refract_uv = clamp(
        screen_uv
            + (wn.tangent_xy * refract_strength + wn.flow_xy * flow_strength) * shallow_factor,
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    var scene_view_depth = linearize_view_depth(load_scene_depth(refract_uv));
    // In-front guard (noclip semantics): a distorted sample landing in
    // front of the water falls back to the undistorted sample.
    if (scene_view_depth < water_view_depth) {
        refract_uv = base_uv;
        scene_view_depth = base_scene_depth;
    }
    let scene_world = reconstruct_scene_world(refract_uv, scene_view_depth);
    let height_depth = max(input.world_pos.z - scene_world.z, 0.0);
    if (fx.fog_color.w > 0.5) {
        water_fog_linear = clamp(fx.fog_color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        fog_amount = water_fog_amount(height_depth, fx.fog_range.x, fx.fog_range.y);
    } else {
        fog_amount = height_fog_amount(height_depth);
    }

    // Refraction: copy colour (optionally 5-tap blurred for
    // $waterblurrefract), weakly tinted by base/VMT $refracttint, then
    // depth-fogged toward the water fog colour.
    var refract_color = sample_scene_color(refract_uv, exposure);
    if (fx.cheap.w > 0.5) {
        let dims = vec2<f32>(textureDimensions(scene_color_texture));
        let texel = vec2<f32>(2.5) / max(dims, vec2<f32>(1.0, 1.0));
        let c1 = sample_scene_color(clamp(refract_uv + vec2<f32>(texel.x, texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), exposure);
        let c2 = sample_scene_color(clamp(refract_uv + vec2<f32>(-texel.x, texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), exposure);
        let c3 = sample_scene_color(clamp(refract_uv + vec2<f32>(texel.x, -texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), exposure);
        let c4 = sample_scene_color(clamp(refract_uv + vec2<f32>(-texel.x, -texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), exposure);
        refract_color = (refract_color * 3.0 + c1 + c2 + c3 + c4) / 7.0;
    }
    let base_tint = mix(vec3<f32>(1.0), clamp(base, vec3<f32>(0.0), vec3<f32>(1.0)), 0.3);
    let tint = base_tint * fx.refract.yzw;
    let refracted = mix(refract_color * tint, water_fog_linear, clamp(fog_amount, 0.0, 1.0));

    // Reflection: world-space reflected view vector. The 2D sky cube is
    // high resolution and reflects the sky/horizon cleanly; shipped map
    // cubemaps are only 32x32 (LDR), so the wired `$envmap` cubemap
    // (tinted by `$envmaptint`) is preferred only when `$forceenvmap` is
    // set or no sky cube exists. Above-water parsed water prefers the
    // planar reflection target when available, falling back to the
    // sky/envmap + SSR path.
    let is_abovewater = fx.flow.w > 0.5;
    let force_envmap = fx.envmap_tint.w > 0.5;
    let envmap_available = fx.flags.w > 0.5;
    let r_raw = reflect(-v, n);
    let rlen = length(r_raw);
    var r = vec3<f32>(0.0, 0.0, 1.0);
    if (rlen > 1e-6) {
        r = r_raw / rlen;
    }
    var reflection = water_fog_linear;
    let sky_on = clamp(uniforms.sky_enabled, 0.0, 1.0);
    let use_envmap = envmap_available && (force_envmap || sky_on < 0.5);
    if (use_envmap) {
        let cube = textureSampleLevel(envmap_cube, cube_sampler, r, 0.0).rgb;
        reflection = cube * fx.envmap_tint.rgb;
    } else if (sky_on > 0.5) {
        reflection = sample_sky_cube(r);
    } else {
        reflection = water_fog_linear;
    }
    // Planar reflection target (P18): when the host rendered the mirrored
    // reflection view (opaque world + sky clipped at the water plane), it
    // replaces the sky/envmap/SSR approximation. Project this fragment's
    // world position through the reflected camera and perturb the UV with
    // the water normal/flow; out-of-range samples fall back to the
    // sky/envmap colour above. Camera underwater / forceenvmap/forcecheap /
    // cheap LOD keep the fallback.
    var planar_used = false;
    if (
        reflection_params.enabled > 0.5
        && is_material_water
        && is_abovewater
        && !force_envmap
        && fx.reflect.x > 0.0
        && cheap_factor < 0.75
    ) {
        let clip = reflection_params.reflected_view_proj * vec4<f32>(input.world_pos, 1.0);
        if (clip.w > 0.01) {
            let ndc = clip.xy / clip.w;
            let base_ref_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            let reflect_strength = clamp(fx.reflect.x, 0.0, 2.0);
            let distort =
                wn.tangent_xy * (0.018 * reflect_strength * (1.0 - 0.4 * cheap_factor))
                + wn.flow_xy * (0.004 * reflect_strength);
            let ref_uv = base_ref_uv + vec2<f32>(-distort.x, distort.y);
            if (
                ref_uv.x >= 0.0 && ref_uv.x <= 1.0
                && ref_uv.y >= 0.0 && ref_uv.y <= 1.0
            ) {
                reflection =
                    textureSampleLevel(scene_reflection_texture, scene_copy_sampler, ref_uv, 0.0).rgb
                    / exposure;
                planar_used = true;
            }
        }
    }
    if (
        !planar_used
        && is_material_water
        && is_abovewater
        && !force_envmap
        && cheap_factor < 0.75
    ) {
        let ssr_origin = input.world_pos + geo_n * 2.0;
        let ssr_dir = normalize(r + geo_n * 0.02);
        let ssr = screen_space_reflection(ssr_origin, ssr_dir, exposure);
        let ssr_weight = ssr.a * (1.0 - smoothstep(0.35, 0.75, cheap_factor));
        reflection = mix(reflection, ssr.rgb, ssr_weight * 0.85);
    }
    reflection = reflection * fx.reflect.yzw;
    reflection = mix(reflection, water_fog_linear, cheap_factor * 0.5);

    // Fresnel: procedural P18 chunks keep the pinned Schlick 0.1-floor
    // form; parsed Water VMT chunks use HL2-style reflectance (0.2 floor,
    // 1.0 at grazing, per Material_Water.ts reflectance 0.2) scaled
    // slightly by $reflectamount. `fog_range.z` marks parsed params.
    // The beneath-water (`$abovewater 0`) side dims reflection because
    // the camera is underwater looking up at the surface.
    let water_fresnel = 0.2 + 0.8 * pow(1.0 - ndv, 5.0);
    let fresnel = select(schlick_fresnel(ndv), water_fresnel, is_material_water);
    let reflect_scale = select(
        1.0,
        0.9 + 0.1 * clamp(fx.reflect.x, 0.0, 1.0),
        is_material_water,
    );
    let abovewater_scale = select(0.5, 1.0, is_abovewater);
    let refl_weight = clamp(fresnel * reflect_scale * abovewater_scale, 0.0, 1.0);
    var mixed = mix(refracted, reflection, refl_weight);

    // Sun glint on the reflected vector (env_sun): tight core plus a
    // soft broad sheen.
    if (uniforms.sun_enabled > 0.5) {
        let sun_dir = normalize(uniforms.sun_direction);
        let sun_dot = max(dot(r, sun_dir), 0.0);
        let glint = pow(sun_dot, 240.0) * 1.6 + pow(sun_dot, 24.0) * 0.08;
        mixed += uniforms.sun_color * glint * (0.35 + 0.65 * refl_weight);
    }

    let fogged = apply_fog_scene(
        mixed,
        input.world_pos,
        uniforms.camera_eye,
        uniforms.fog_start,
        uniforms.fog_end,
        uniforms.fog_max_density,
        uniforms.fog_color,
        input.fog_mode,
    );
    return vec4<f32>(fogged * uniforms.exposure, 0.85);
}
