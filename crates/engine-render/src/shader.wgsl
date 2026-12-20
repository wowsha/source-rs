// Flat-colour pipeline: world position, uv (carried but unused by the
// fragment shader, so all pipelines share one vertex layout),
// per-vertex colour (location 2: `tint.unwrap_or(color)` baked on the
// CPU for flat chunks — flat water excepted, it keeps the chunk
// colour) times per-vertex lighting (location 7: matching
// `vertex_light`, else white; see `baked_light` in `lib.rs`) and the
// M3 lightmap / alpha-test attributes (likewise carried and
// unused here — flat chunks are the unlit/debug fallback, never
// sample a lightmap), through the shared camera uniform. M7 adds
// linear-light fog via the shared `scene_common.wgsl` helper
// (`apply_fog_scene`: squared factor, linear mix, `$nofog` and
// additive-black modes from vertex location 8), a translucent entry
// point (`fs_translucent`, constant alpha 0.5 — flat chunks carry no
// texture alpha) and a flat-water entry point (`fs_water`, P18
// ripple/sky-reflection/height-fog water, alpha 0.85; `light` is
// carried but ignored there — water is unaffected by chunk tint/vertex
// light and keeps using the chunk colour, exactly as before). Original
// shader written for this project.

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

// M7b scene copy (flat water only, group 1): copied main colour and
// depth targets taken after opaque+sky+sun, before any water draws
// itself. Declared here (unused by the flat opaque/translucent entry
// points, whose pipeline layout has only group 0).
@group(1) @binding(0) var scene_color_texture: texture_2d<f32>;
@group(1) @binding(1) var scene_depth_texture: texture_depth_2d;
@group(1) @binding(2) var scene_copy_sampler: sampler;

// P18 sky cube for flat water reflections (group 2, flat water only;
// same layout as the sky pass, dummy-bound when the scene has no
// sky and selected away by `sky_enabled`). Unused by the flat
// opaque/translucent entry points, whose layout has only group 0.
@group(2) @binding(0) var sky_rt_texture: texture_2d<f32>;
@group(2) @binding(1) var sky_lf_texture: texture_2d<f32>;
@group(2) @binding(2) var sky_bk_texture: texture_2d<f32>;
@group(2) @binding(3) var sky_ft_texture: texture_2d<f32>;
@group(2) @binding(4) var sky_up_texture: texture_2d<f32>;
@group(2) @binding(5) var sky_dn_texture: texture_2d<f32>;
@group(2) @binding(6) var sky_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec3<f32>,
    @location(3) lm_uv: vec2<f32>,
    @location(4) lm_enabled: f32,
    @location(5) alpha_test: f32,
    // M7b terrain blend weight: carried for the shared vertex layout,
    // ignored here (flat chunks have no textures to mix).
    @location(6) blend: f32,
    // Per-vertex lighting multiplier (location 7): matching
    // `vertex_light`, else white (flat tint already lives in `color`).
    @location(7) light: vec3<f32>,
    // P7 fog policy: 0 normal, 1 $nofog, 2 additive-black.
    @location(8) fog_mode: f32,
    // Detail-sprite billboard descriptor (location 11): (corner_x,
    // corner_y, half_width, height); zero on flat non-sprite vertices.
    // Shares `billboard_vertical_offset` with the textured shader so flat
    // fallback sprites billboard identically.
    @location(11) sprite: vec4<f32>,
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
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    var world_pos = input.position;
    if (input.sprite.z > 0.0 || input.sprite.w > 0.0) {
        world_pos += billboard_vertical_offset(input.sprite, uniforms.cam_right);
    }
    output.clip_position = uniforms.view_proj * vec4<f32>(world_pos, 1.0);
    output.color = input.color;
    output.uv = input.uv;
    output.lm_uv = input.lm_uv;
    output.lm_enabled = input.lm_enabled;
    output.alpha_test = input.alpha_test;
    output.world_pos = world_pos;
    output.blend = input.blend;
    output.light = input.light;
    output.fog_mode = input.fog_mode;
    return output;
}

// Geometric normal from screen-space derivatives (the vertex layout
// carries no normals), oriented toward the camera. Degenerate
// triangles fall back to world up (+Z in Hammer space).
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

fn view_vector(world_pos: vec3<f32>) -> vec3<f32> {
    let v = uniforms.camera_eye - world_pos;
    let len = length(v);
    if (len <= 1e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return v / len;
}

// Linearize a [0,1] depth value to a view-plane depth for the
// directx-style projection (0 -> znear, 1 -> zfar). CPU mirror
// `linearize_view_depth` in lib.rs.
fn linearize_view_depth(depth01: f32) -> f32 {
    let zn = max(uniforms.znear, 1e-4);
    let zf = max(uniforms.zfar, zn + 1e-3);
    let d = clamp(depth01, 0.0, 1.0);
    let denom = zf - d * (zf - zn);
    return clamp((zn * zf) / max(denom, 1e-6), zn, zf);
}

// P18 water helpers (mirrored in `water.wgsl`; keep in sync). See
// that file's header for the full model: two-octave procedural
// ripple normal, sky-cube reflection with Schlick fresnel, height
// fog from the reconstructed refracted point, and >800-unit LOD.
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

fn water_lod_factor(dist: f32) -> f32 {
    return 1.0 - smoothstep(800.0, 1600.0, dist);
}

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
}

fn water_normal(geo_n: vec3<f32>, world_pos: vec3<f32>, lod: f32) -> WaterNormal {
    let slope = ripple_slope(world_pos, lod);
    let slope_world = vec3<f32>(slope.x, slope.y, 0.0);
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
    let nts = normalize(vec3<f32>(-dot(slope_world, t), -dot(slope_world, b), 1.0));
    var out: WaterNormal;
    out.value = normalize(t * nts.x + b * nts.y + geo_n * nts.z);
    out.tangent_xy = nts.xy;
    return out;
}

fn schlick_fresnel(ndv: f32) -> f32 {
    let c = clamp(ndv, 0.0, 1.0);
    let f = 0.02 + 0.98 * pow(1.0 - c, 5.0);
    return clamp(max(f, 0.1), 0.0, 1.0);
}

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

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Surface colour (`color`, already `tint.unwrap_or(color)` from
    // the CPU bake) times per-vertex lighting (`light`: matching
    // `vertex_light`, else white — world chunks unchanged), plus the
    // player HEV flashlight contribution for flat fallback chunks.
    let albedo = input.color * max(input.light, vec3<f32>(0.0));
    let flashlight = flashlight_incident(input.world_pos, geometric_normal(input.world_pos));
    let surface = albedo + input.color * flashlight;
    let fogged = apply_fog_scene(
        surface,
        input.world_pos,
        uniforms.camera_eye,
        uniforms.fog_start,
        uniforms.fog_end,
        uniforms.fog_max_density,
        uniforms.fog_color,
        input.fog_mode,
    );
    // M7b exposure: after fog, before the sRGB encode (1.0 = no-op).
    return vec4<f32>(fogged * uniforms.exposure, 1.0);
}

// Translucent flat chunks (overlays/glass without a texture): no
// texture alpha exists to blend by, so use a constant panel alpha.
@fragment
fn fs_translucent(input: VertexOutput) -> @location(0) vec4<f32> {
    let surface = input.color * max(input.light, vec3<f32>(0.0));
    let fogged = apply_fog_scene(
        surface,
        input.world_pos,
        uniforms.camera_eye,
        uniforms.fog_start,
        uniforms.fog_end,
        uniforms.fog_max_density,
        uniforms.fog_color,
        input.fog_mode,
    );
    return vec4<f32>(fogged * uniforms.exposure, 0.5);
}

// Flat water (P18; see `water.wgsl` header for the full model):
// ripple-perturbed normal, shallow-scaled refraction from the
// scene copy with the in-front guard, height fog from the
// reconstructed refracted point, Schlick-fresnel sky-cube
// reflection (fog-colour fallback, far-LOD softened), then scene
// fog and exposure. Alpha 0.85.
@fragment
fn fs_water(input: VertexOutput) -> @location(0) vec4<f32> {
    // Screen UV from the actual fragment coordinate (`VertexOutput`'s
    // `@builtin(position)` is the framebuffer pixel coord in a fragment
    // shader), not a vertex clip-space varying: water quads are large
    // and their corners can sit behind the camera (negative clip.w),
    // which would poison the interpolated UV and smear refraction.
    let screen_dims = vec2<f32>(max(textureDimensions(scene_color_texture), vec2<u32>(1u)));
    let screen_uv = clamp(input.clip_position.xy / screen_dims, vec2<f32>(0.0), vec2<f32>(1.0));
    let geo_n = geometric_normal(input.world_pos);
    let v = view_vector(input.world_pos);
    let view_len = length(uniforms.camera_eye - input.world_pos);
    let lod = water_lod_factor(view_len);
    let wn = water_normal(geo_n, input.world_pos, lod);
    let n = wn.value;
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    // Water fog colour: fog.color (already linear in the uniform; the
    // CPU linearises display values once, P7) or the uniform's
    // blue-grey default when no fog is configured (lib.rs).
    let water_fog_linear = clamp(uniforms.fog_color, vec3<f32>(0.0), vec3<f32>(1.0));
    let exposure = max(uniforms.exposure, 1e-4);
    let water_view_depth = dot(input.world_pos - uniforms.camera_eye, uniforms.cam_forward);
    let base_uv = screen_uv;
    let base_scene_depth = linearize_view_depth(load_scene_depth(base_uv));
    let shallow_factor = smoothstep(0.0, 48.0, max(base_scene_depth - water_view_depth, 0.0));
    var refract_uv = clamp(
        screen_uv + wn.tangent_xy * 0.06 * shallow_factor,
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    var scene_view_depth = linearize_view_depth(load_scene_depth(refract_uv));
    // In-front guard (noclip semantics): if the distorted sample lands
    // on geometry in front of the water, fall back to the undistorted
    // sample so foreground objects do not smear across the surface.
    if (scene_view_depth < water_view_depth) {
        refract_uv = base_uv;
        scene_view_depth = base_scene_depth;
    }
    let scene_world = reconstruct_scene_world(refract_uv, scene_view_depth);
    let height_depth = max(input.world_pos.z - scene_world.z, 0.0);
    let fog_amount = height_fog_amount(height_depth);
    let refract_unexposed = textureSampleLevel(scene_color_texture, scene_copy_sampler, refract_uv, 0.0).rgb / exposure;
    // The flat chunk colour survives only as a weak tint (white = no-op
    // in the common case), so a coloured flat-water chunk still reads
    // coloured without hiding the refracted backdrop.
    let tint = mix(vec3<f32>(1.0), clamp(input.color, vec3<f32>(0.0), vec3<f32>(1.0)), 0.3);
    let refracted = mix(refract_unexposed * tint, water_fog_linear, fog_amount);
    let r_raw = reflect(-v, n);
    let rlen = length(r_raw);
    var r = vec3<f32>(0.0, 0.0, 1.0);
    if (rlen > 1e-6) {
        r = r_raw / rlen;
    }
    let sky_reflection = sample_sky_cube(r);
    var reflection = mix(water_fog_linear, sky_reflection, clamp(uniforms.sky_enabled, 0.0, 1.0));
    reflection = mix(reflection, water_fog_linear, (1.0 - lod) * 0.5);
    let mixed = mix(refracted, reflection, schlick_fresnel(ndv));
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
