// Flat-colour pipeline: world position, uv (carried but unused by the
// fragment shader, so all pipelines share one vertex layout),
// per-vertex colour (location 2: `tint.unwrap_or(color)` baked on the
// CPU for flat chunks — flat water excepted, it keeps the chunk
// colour) times per-vertex lighting (location 7: matching
// `vertex_light`, else white; see `baked_light` in `lib.rs`) and the
// M3 lightmap / alpha-test attributes (likewise carried and
// unused here — flat chunks are the unlit/debug fallback, never
// sample a lightmap), through the shared camera uniform. M7 adds
// linear fog (below), a translucent entry point (`fs_translucent`,
// constant alpha 0.5 — flat chunks carry no texture alpha) and a
// flat-water entry point (`fs_water`, fresnel toward the fog/sky
// colour, alpha 0.65..0.8; `light` is carried but ignored there —
// water is unaffected by chunk tint/vertex light and keeps using the
// chunk colour, exactly as before). Original shader written for
// this project.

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
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

// M7b scene copy (flat water only, group 1): copied main colour and
// depth targets taken after opaque+sky+sun, before any water draws
// itself. Declared here (unused by the flat opaque/translucent entry
// points, whose pipeline layout has only group 0).
@group(1) @binding(0) var scene_color_texture: texture_2d<f32>;
@group(1) @binding(1) var scene_depth_texture: texture_depth_2d;
@group(1) @binding(2) var scene_copy_sampler: sampler;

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
    // Screen-space UV into the framebuffer copies (M7b water): NDC
    // mapped to [0,1] with y flipped (framebuffer row 0 is the top).
    @location(7) screen_uv: vec2<f32>,
    @location(8) light: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = uniforms.view_proj * vec4<f32>(input.position, 1.0);
    let ndc = output.clip_position.xy / max(output.clip_position.w, 1e-6);
    output.screen_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    output.color = input.color;
    output.uv = input.uv;
    output.lm_uv = input.lm_uv;
    output.lm_enabled = input.lm_enabled;
    output.alpha_test = input.alpha_test;
    output.world_pos = input.position;
    output.blend = input.blend;
    output.light = input.light;
    return output;
}

// Linear fog in the renderer's gamma-space convention (the same one
// the GammaSpace lightmap mode uses): the fragment colour is working-
// space linear, the authored fog colour is a display value, so mix in
// gamma space and convert back to linear for the sRGB target's
// hardware encode:
//   factor = clamp((dist - start) / (end - start), 0, 1) * max_density
//   out    = pow(mix(pow(col, 1/2.2), fog_color, factor), 2.2)
// `dist` is the world-space distance from the camera eye. Disabled
// fog (max_density == 0) is an exact no-op.
fn apply_fog(color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    if (uniforms.fog_max_density <= 0.0) {
        return color;
    }
    let dist = length(world_pos - uniforms.camera_eye);
    let range = uniforms.fog_end - uniforms.fog_start;
    var factor = 1.0;
    if (range > 0.0001) {
        factor = clamp((dist - uniforms.fog_start) / range, 0.0, 1.0);
    } else if (dist < uniforms.fog_end) {
        factor = 0.0;
    }
    factor *= clamp(uniforms.fog_max_density, 0.0, 1.0);
    let color_gamma = pow(max(color, vec3<f32>(0.0)), vec3<f32>(0.45454545));
    let fog_gamma = clamp(uniforms.fog_color, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(mix(color_gamma, fog_gamma, factor), vec3<f32>(2.2));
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

// Cheap procedural ripple (M7b simplification: no normal map) — two
// travelling sine taps over world XY plus time, amplitude a few
// thousandths of a UV, used to offset the refraction sample.
fn ripple_offset(world_pos: vec3<f32>) -> vec2<f32> {
    let t = uniforms.water_time;
    let a = sin(world_pos.x * 0.31 + t * 1.7) + sin(world_pos.y * 0.23 - t * 1.3);
    let b = sin(world_pos.x * 0.17 - t * 0.9) + sin(world_pos.y * 0.41 + t * 1.1);
    return vec2<f32>(a, b) * 0.0015;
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
    // `vertex_light`, else white — world chunks unchanged).
    let surface = input.color * max(input.light, vec3<f32>(0.0));
    // M7b exposure: after fog, before the sRGB encode (1.0 = no-op).
    return vec4<f32>(apply_fog(surface, input.world_pos) * uniforms.exposure, 1.0);
}

// Translucent flat chunks (overlays/glass without a texture): no
// texture alpha exists to blend by, so use a constant panel alpha.
@fragment
fn fs_translucent(input: VertexOutput) -> @location(0) vec4<f32> {
    let surface = input.color * max(input.light, vec3<f32>(0.0));
    return vec4<f32>(apply_fog(surface, input.world_pos) * uniforms.exposure, 0.5);
}

// Flat water (M7b refraction): sample the scene-colour copy at the
// screen UV plus a small procedural ripple, undo the exposure baked
// into the copy (pass 1 already applied it — the noclip
// divide-by-ToneMapScale step, semantically), fog-mix it by the
// linearized depth difference behind the surface, add a fresnel
// sky/fog reflection term, then scene fog and exposure. Alpha 0.85.
@fragment
fn fs_water(input: VertexOutput) -> @location(0) vec4<f32> {
    let n = geometric_normal(input.world_pos);
    let v = view_vector(input.world_pos);
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    let fres = pow(1.0 - ndv, 3.0);
    // Water fog colour: fog.color when a fog is configured, else the
    // uniform's blue-grey default (lib.rs). Display/gamma -> linear.
    let water_fog_linear = pow(
        clamp(uniforms.fog_color, vec3<f32>(0.0), vec3<f32>(1.0)),
        vec3<f32>(2.2),
    );
    let exposure = max(uniforms.exposure, 1e-4);
    let water_view_depth = dot(input.world_pos - uniforms.camera_eye, uniforms.cam_forward);
    var refract_uv = clamp(input.screen_uv + ripple_offset(input.world_pos), vec2<f32>(0.0), vec2<f32>(1.0));
    var scene_view_depth = linearize_view_depth(load_scene_depth(refract_uv));
    // In-front guard (noclip semantics): if the distorted sample lands
    // on geometry in front of the water, fall back to the undistorted
    // sample so foreground objects do not smear across the surface.
    if (scene_view_depth < water_view_depth) {
        refract_uv = clamp(input.screen_uv, vec2<f32>(0.0), vec2<f32>(1.0));
        scene_view_depth = linearize_view_depth(load_scene_depth(refract_uv));
    }
    let depth_diff = max(scene_view_depth - water_view_depth, 0.0);
    let fog_range = select(
        250.0,
        max(uniforms.fog_end - uniforms.fog_start, 1.0),
        uniforms.fog_max_density > 0.0 && uniforms.fog_end > uniforms.fog_start,
    );
    let fog_amount = clamp(depth_diff / fog_range, 0.0, 1.0);
    let refract_unexposed = textureSampleLevel(scene_color_texture, scene_copy_sampler, refract_uv, 0.0).rgb / exposure;
    // The flat chunk colour survives only as a weak tint (white = no-op
    // in the common case), so a coloured flat-water chunk still reads
    // coloured without hiding the refracted backdrop.
    let tint = mix(vec3<f32>(1.0), clamp(input.color, vec3<f32>(0.0), vec3<f32>(1.0)), 0.3);
    let refracted = mix(refract_unexposed * tint, water_fog_linear, fog_amount);
    let mixed = refracted + water_fog_linear * fres * 0.5;
    return vec4<f32>(apply_fog(mixed, input.world_pos) * uniforms.exposure, 0.85);
}
