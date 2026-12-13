// P18 water pipeline: same vertex layout and texture/lightmap bind
// group (group 1) as `textured.wgsl`, plus the scene-colour/depth
// copy in group 2 taken after opaque+sky+sun (see `encode_scene` in
// lib.rs; pass ordering matches noclip's indirect pass semantically,
// so water never samples itself), plus the 2D sky cube in group 3
// (the same six face textures / clamp sampler layout as the sky
// pass; a 1x1 dummy is bound there when the scene has no usable sky
// and `sky_enabled` selects the fog-colour fallback instead).
// Composition, in order:
//   N       = geometric normal perturbed by a two-octave procedural
//             ripple (see `ripple_slope`): 2-3 directional sine waves
//             in world XY + `water_time`, wavelengths ~64 / ~23 units
//   refract = copy.sample(screen_uv + N.tangent_xy * 0.06 *
//             shallow_factor) / exposure, where shallow_factor
//             ramps the UV offset down near the surface (view-depth
//             difference behind the water), and the in-front guard
//             falls back to the undistorted sample when the shifted
//             sample lands in front of the water
//   fogged  = mix(refract * tint, water_fog, height_fog_amount)
//             where height_fog_amount comes from the vertical depth
//             of the reconstructed refracted scene point below this
//             fragment (world-Z difference, see below)
//   refl    = sample_sky_cube(reflect(-V, N)) (fallback: water_fog)
//   color   = mix(fogged, refl, schlick_fresnel(NdotV))
//   out     = apply_fog(color) * exposure     alpha = 0.85
// Alpha testing, when set, still discards first. The shared-layout
// `light` attribute (location 7) is carried but ignored here: water
// is unaffected by chunk tint/vertex light (see `lib.rs`). `tint` is
// the textured/lightmapped albedo weakened to a 0.3 mix toward
// white, so the water texture/lightmap modulate the refraction
// without hiding the backdrop.
//
// Height fog (P18): the refracted scene point is reconstructed from
// its depth and screen UV (`reconstruct_scene_world`, camera basis
// in the uniform block); `height_depth = max(water_z - scene_z, 0)`
// is fogged over `fog.start..fog.end` (scaled by `fog.max_density`)
// when a fog is configured, else over `0..200` units unscaled. The
// ordinary distance scene fog (`apply_fog`) still runs afterwards.
//
// Cheap-water LOD (P18): beyond 800 units from the eye the 23-unit
// octave fades out by 1600 units (`water_lod_factor`, smoothstep),
// the total ripple amplitude eases to 0.55x, and the reflection is
// blended halfway toward the fog colour, so far water is a stable
// single-octave surface. No planar reflection render target is used
// (documented simplification): reflection is the 2D sky cube along
// the reflected view vector, which reads correct at the horizon
// where HL2 water reflection matters most. Original shader written
// for this project.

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
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

@group(1) @binding(0) var base_texture: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var lightmap_texture: texture_2d<f32>;
@group(1) @binding(3) var lightmap_sampler: sampler;
// Blend-target second texture, same slot as `textured.wgsl` (the base
// view itself when the chunk has no usable texture2). Water chunks
// carry blend 0 in practice, so this is declared for the shared bind
// group layout and mixed exactly like the textured path when set.
@group(1) @binding(4) var base_texture2: texture_2d<f32>;

// P18 scene copy (group 2): colour + depth copied after
// opaque+sky+sun, before water draws, so water never samples itself.
@group(2) @binding(0) var scene_color_texture: texture_2d<f32>;
@group(2) @binding(1) var scene_depth_texture: texture_depth_2d;
@group(2) @binding(2) var scene_copy_sampler: sampler;

// P18 sky cube (group 3): the same six faces as the sky pass
// (rt/lf/bk/ft/up/dn + clamp sampler), sampled along the reflected
// view vector. When the scene has no usable sky the host binds a
// 1x1 dummy here and `sky_enabled == 0` mixes the sample away in
// favour of the fog/default colour.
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

// Linear fog in gamma space (see `shader.wgsl`).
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
// carries no normals); orientation toward the view happens in fs_main.
fn geometric_normal(v: vec3<f32>) -> vec3<f32> {
    var n = cross(dpdx(v), dpdy(v));
    let len = length(n);
    if (len <= 1e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    n = n / len;
    return n;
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

// Half-texel inset at sky face edges (same seam clamp as `sky.wgsl`).
fn inset_uv(uv_in: vec2<f32>, dims: vec2<u32>) -> vec2<f32> {
    let half_texel = vec2<f32>(0.5) / vec2<f32>(max(dims, vec2<u32>(1u)));
    return clamp(uv_in, half_texel, vec2<f32>(1.0) - half_texel);
}

// 2D sky cube sample along `dir` (same face bases as `sky.wgsl`:
// rt/lf/bk/ft/up/dn = +x/-x/+y/-y/+z/-z).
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

// Cheap-water LOD: 1 at/inside 800 units from the eye, 0 beyond
// 1600 (smoothstep between), so far fragments keep only the
// 64-unit octave.
fn water_lod_factor(dist: f32) -> f32 {
    return 1.0 - smoothstep(800.0, 1600.0, dist);
}

// Two-octave procedural ripple slope `(dh/dx, dh/dy)` in world XY:
// two 64-unit waves plus one 23-unit wave (faded by `lod`), phases
// travelling with `water_time`. Slope amplitudes `A*k` are summed
// and the gradient normalised by their total, then scaled to a
// 0.38 maximum slope (0.55x of that far away). CPU mirror
// `water_ripple_slope` in lib.rs — keep the constants in sync.
fn ripple_slope(world_pos: vec3<f32>, lod: f32) -> vec2<f32> {
    let t = uniforms.water_time;
    let p = world_pos.xy;
    // Directions (normalised): (1, 0.35), (-0.45, 1), (0.8, -0.6).
    let d1 = vec2<f32>(0.94386, 0.33035);
    let d2 = vec2<f32>(-0.41036, 0.91194);
    let d3 = vec2<f32>(0.8, -0.6);
    // Slope amplitudes A*k with k = 2*pi/wavelength.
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

// Tangent-space normal from the geometric normal and the ripple
// slope: build an orthonormal tangent frame (T, B, N), project the
// world-XY slope onto it, form `normalize(-slope_s, -slope_t, 1)`
// in tangent space, and rotate back to world space. `tangent_xy`
// (the tangent-space xy) also drives the refraction UV offset.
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

// Schlick fresnel, F0 = 0.02, with a 0.1 floor so even a steep
// look-down keeps a faint sky reflection (HL2 water is never quite
// reflection-free).
fn schlick_fresnel(ndv: f32) -> f32 {
    let c = clamp(ndv, 0.0, 1.0);
    let f = 0.02 + 0.98 * pow(1.0 - c, 5.0);
    return clamp(max(f, 0.1), 0.0, 1.0);
}

// Height fog amount for a vertical depth `height_depth` below the
// water surface: over `fog.start..fog.end` scaled by max density
// when a fog is configured, else over `0..200` unscaled. CPU mirror
// `water_height_fog_amount` in lib.rs.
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

// Reconstruct the world position seen at screen `uv` with the
// given view-plane depth, from the camera basis in the uniform
// block (the unnormalised ray's forward component is 1, so the
// view depth is its parameter directly).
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
    let base_texel = textureSample(base_texture, base_sampler, input.uv);
    // Same terrain-blend mix as `textured.wgsl` (blend 0 = base only;
    // absent texture2 is bound as the base view, a no-op mix).
    let blend = clamp(input.blend, 0.0, 1.0);
    var texel = base_texel;
    if (blend > 0.0) {
        let texel2 = textureSample(base_texture2, base_sampler, input.uv);
        texel = mix(base_texel, texel2, blend);
    }
    if (input.alpha_test > 0.0 && texel.a < input.alpha_test) {
        discard;
    }
    let albedo = texel.rgb * input.color;
    var base = albedo;
    if (input.lm_enabled > 0.5) {
        let lm = textureSample(lightmap_texture, lightmap_sampler, input.lm_uv);
        if (uniforms.lighting_mode == 2u) {
            let light = clamp(
                pow(max(lm.rgb, vec3<f32>(0.0)), vec3<f32>(0.45454545)) * uniforms.lightmap_scale,
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            base = albedo * light;
        } else if (uniforms.lighting_mode == 1u) {
            // Same P2 plateau fix as `textured.wgsl`: the GammaSpace
            // light term is unclamped, only the final colour is.
            let albedo_gamma = pow(max(albedo, vec3<f32>(0.0)), vec3<f32>(0.45454545));
            let light_gamma =
                pow(max(lm.rgb, vec3<f32>(0.0)), vec3<f32>(0.45454545)) * uniforms.lightmap_scale;
            base = clamp(
                pow(albedo_gamma * light_gamma, vec3<f32>(2.2)),
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
        } else {
            let light = clamp(lm.rgb * uniforms.lightmap_scale, vec3<f32>(0.0), vec3<f32>(1.0));
            base = albedo * light;
        }
    }

    var geo_n = geometric_normal(input.world_pos);
    let view_vec = uniforms.camera_eye - input.world_pos;
    let view_len = length(view_vec);
    var v = vec3<f32>(0.0, 0.0, 1.0);
    if (view_len > 1e-6) {
        v = view_vec / view_len;
    }
    if (dot(geo_n, v) < 0.0) {
        geo_n = -geo_n;
    }
    // P18 ripple normal + cheap-water LOD (eye distance drives both).
    let lod = water_lod_factor(view_len);
    let wn = water_normal(geo_n, input.world_pos, lod);
    let n = wn.value;
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    // Water fog / reflection fallback colour: `fog_color` when a fog
    // is configured, else the uniform's blue-grey default (lib.rs).
    // Display/gamma -> linear for this working-space composition
    // (scene fog below treats it in gamma space like everyone else).
    let water_fog_linear = pow(
        clamp(uniforms.fog_color, vec3<f32>(0.0), vec3<f32>(1.0)),
        vec3<f32>(2.2),
    );
    let exposure = max(uniforms.exposure, 1e-4);
    let water_view_depth = dot(input.world_pos - uniforms.camera_eye, uniforms.cam_forward);
    // Undistorted depth first: the shallow/deep factor scales the
    // refraction offset down for a backdrop just behind the surface.
    let base_uv = clamp(input.screen_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let base_scene_depth = linearize_view_depth(load_scene_depth(base_uv));
    let shallow_factor = smoothstep(0.0, 48.0, max(base_scene_depth - water_view_depth, 0.0));
    var refract_uv = clamp(
        input.screen_uv + wn.tangent_xy * 0.06 * shallow_factor,
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    var scene_view_depth = linearize_view_depth(load_scene_depth(refract_uv));
    // In-front guard (noclip semantics): a distorted sample landing
    // in front of the water falls back to the undistorted sample.
    if (scene_view_depth < water_view_depth) {
        refract_uv = base_uv;
        scene_view_depth = base_scene_depth;
    }
    // Height fog: vertical depth of the refracted scene point below
    // this fragment's water surface.
    let scene_world = reconstruct_scene_world(refract_uv, scene_view_depth);
    let height_depth = max(input.world_pos.z - scene_world.z, 0.0);
    let fog_amount = height_fog_amount(height_depth);
    // Undo the exposure pass 1 baked into the copy, tint weakly by
    // the textured/lightmapped albedo, then height-fog-mix.
    let refract_unexposed = textureSampleLevel(scene_color_texture, scene_copy_sampler, refract_uv, 0.0).rgb / exposure;
    let tint = mix(vec3<f32>(1.0), clamp(base, vec3<f32>(0.0), vec3<f32>(1.0)), 0.3);
    let refracted = mix(refract_unexposed * tint, water_fog_linear, fog_amount);
    // Sky reflection along the reflected view vector (no planar
    // reflection target — documented above); fog-colour fallback
    // when the scene has no sky, and a far-LOD blend toward it.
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
    return vec4<f32>(apply_fog(mixed, input.world_pos) * uniforms.exposure, 0.85);
}
