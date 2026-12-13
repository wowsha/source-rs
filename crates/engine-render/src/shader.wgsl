// Flat-colour pipeline: world position, uv (carried but unused by the
// fragment shader, so all pipelines share one vertex layout),
// per-vertex colour (expanded from the per-chunk colour on the CPU)
// and the M3 lightmap / alpha-test attributes (likewise carried and
// unused here — flat chunks are the unlit/debug fallback, never
// sample a lightmap), through the shared camera uniform. M7 adds
// linear fog (below), a translucent entry point (`fs_translucent`,
// constant alpha 0.5 — flat chunks carry no texture alpha) and a
// flat-water entry point (`fs_water`, fresnel toward the fog/sky
// colour, alpha 0.65..0.8). Original shader written for this project.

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

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(apply_fog(input.color, input.world_pos), 1.0);
}

// Translucent flat chunks (overlays/glass without a texture): no
// texture alpha exists to blend by, so use a constant panel alpha.
@fragment
fn fs_translucent(input: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(apply_fog(input.color, input.world_pos), 0.5);
}

// Flat water (M7 approximation, no refraction copy): fresnel mixes
// the flat colour toward the fog/sky colour and lifts alpha from
// 0.65 (facing) to 0.8 (grazing).
@fragment
fn fs_water(input: VertexOutput) -> @location(0) vec4<f32> {
    let n = geometric_normal(input.world_pos);
    let v = view_vector(input.world_pos);
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    let fres = pow(1.0 - ndv, 3.0);
    // fog_color is a display/gamma value; decode to linear to mix in
    // working space (apply_fog below treats it in gamma space).
    let sky_linear = pow(
        clamp(uniforms.fog_color, vec3<f32>(0.0), vec3<f32>(1.0)),
        vec3<f32>(2.2),
    );
    let mixed = mix(input.color, sky_linear, fres);
    let alpha = mix(0.65, 0.80, fres);
    return vec4<f32>(apply_fog(mixed, input.world_pos), alpha);
}
