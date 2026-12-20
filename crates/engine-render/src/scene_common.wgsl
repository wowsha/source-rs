// Shared scene shading helpers (prepended to shader.wgsl, textured.wgsl
// and water.wgsl in `lib.rs`). Original WGSL written for this project;
// formulas cross-checked against noclip.website SourceEngine materials
// (`Lightmap.ts`, `MaterialBase.ts`) and reimplemented.
//
// Lightmaps (P1): atlas pages hold RGBM-packed linear luxels, scale
// 6.0 (`packRGBM`: rgb = c/a, a = ceil(max(c)*255)/255). Unpacking
// `rgb * a * 6.0` preserves HDR light up to 6.0. The diffuse curve
// matches `LightingMode` in lib.rs:
//   0 Linear:        A_lin * (L_lin * scale)          (noclip HDR path)
//   1 GammaSpace:    pow(pow(A_lin, 1/2.2)
//                        * (pow(L_lin, 1/2.2) * scale), 2.2)  (DX9 emulation)
//   2 GammaLightmap: A_lin * (pow(L_lin, 1/2.2) * scale)
// No upper clamp is applied to the light term: HDR luxels/bounces stay
// above 1 until the sRGB target's final encode (old clamp created the
// overbright plateau). Negative inputs floor to 0.

const RGBM_SCALE: f32 = 6.0;

fn lightmap_unpack(sample: vec4<f32>) -> vec3<f32> {
    return max(sample.rgb, vec3<f32>(0.0)) * max(sample.a, 0.0) * RGBM_SCALE;
}

fn lightmap_apply_curve(
    albedo: vec3<f32>,
    light_linear: vec3<f32>,
    scale: f32,
    mode: u32,
) -> vec3<f32> {
    let a = max(albedo, vec3<f32>(0.0));
    let l = max(light_linear, vec3<f32>(0.0));
    let s = max(scale, 0.0);
    if (mode == 2u) {
        // GammaLightmap: gamma-encode the light only, linear multiply.
        let light = pow(l, vec3<f32>(0.45454545)) * s;
        return a * light;
    }
    if (mode == 1u) {
        // GammaSpace: Source DX9 gamma-space product; convert back to
        // linear for the sRGB target's hardware encode. Final colour
        // clamp is the render target's job (exposure may still scale).
        let albedo_gamma = pow(a, vec3<f32>(0.45454545));
        let light_gamma = pow(l, vec3<f32>(0.45454545)) * s;
        return max(pow(albedo_gamma * light_gamma, vec3<f32>(2.2)), vec3<f32>(0.0));
    }
    // Linear (mode 0 and any unknown code): noclip HDR-linear multiply.
    return a * (l * s);
}

// Scene fog (P7), matching noclip `MaterialBase.ts:202-213`:
//   f = min(saturate((dist - start) / (end - start)), maxDensity)
//   f = f * f
//   out = mix(color, fog_linear, f)
// `fog_color_linear` is linearised once on the CPU (`pow(display, 2.2)`),
// so the mix happens in linear light before exposure/the sRGB encode.
// `fog_mode` is the per-vertex chunk policy:
//   0 = normal fog, 1 = $nofog (disabled, exact no-op),
//   2 = additive material (fog colour forced to black so glows fade
//       with distance instead of brightening toward the fog colour).
// Disabled fog (max_density <= 0) is an exact no-op. The degenerate
// start == end range keeps the old step-at-end behavior instead of
// dividing by zero.
fn fog_factor_from_distance(dist: f32, start: f32, end: f32, max_density: f32) -> f32 {
    if (max_density <= 0.0) {
        return 0.0;
    }
    let range = end - start;
    var factor = 0.0;
    if (range > 0.0001) {
        factor = clamp((dist - start) / range, 0.0, 1.0);
    } else if (dist >= end) {
        factor = 1.0;
    }
    factor = min(factor, clamp(max_density, 0.0, 1.0));
    return factor * factor;
}

fn apply_fog_scene(
    color: vec3<f32>,
    world_pos: vec3<f32>,
    camera_eye: vec3<f32>,
    fog_start: f32,
    fog_end: f32,
    fog_max_density: f32,
    fog_color_linear: vec3<f32>,
    fog_mode: f32,
) -> vec3<f32> {
    // `$nofog`: USE_FOG undefined in noclip -> leave colour untouched.
    if (fog_mode > 0.5 && fog_mode < 1.5) {
        return color;
    }
    if (fog_max_density <= 0.0) {
        return color;
    }
    let dist = length(world_pos - camera_eye);
    let factor = fog_factor_from_distance(dist, fog_start, fog_end, fog_max_density);
    var fog_target = fog_color_linear;
    // Additive materials fog to black (noclip blackFogParams color).
    if (fog_mode > 1.5) {
        fog_target = vec3<f32>(0.0);
    }
    return mix(color, fog_target, factor);
}

// Player HEV flashlight: a forward-renderer dynamic spot light carried in the
// camera uniform (uniform-only, so toggling never rebuilds scene caches).
// `flashlight_pos_intensity` = world position + intensity (0 disables),
// `flashlight_dir_range` = unit beam direction + range,
// `flashlight_color_spot` = linear colour + outer cone cosine,
// `flashlight_params.x` = inner cone cosine (smooth penumbra between cones).
// Uses the shading normal, N·L, smooth cone falloff and a squared
// (1 - dist/range) window. Returns incident light; multiply by albedo.
fn flashlight_incident(world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let intensity = uniforms.flashlight_pos_intensity.w;
    if (intensity <= 0.0) {
        return vec3<f32>(0.0);
    }
    let to_light = uniforms.flashlight_pos_intensity.xyz - world_pos;
    let dist = length(to_light);
    let range = max(uniforms.flashlight_dir_range.w, 1.0e-3);
    if (dist >= range || dist <= 1.0e-5) {
        return vec3<f32>(0.0);
    }
    let light_dir = to_light / dist;
    let ndl = max(dot(normal, light_dir), 0.0);
    if (ndl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let cos_angle = dot(uniforms.flashlight_dir_range.xyz, -light_dir);
    let outer = uniforms.flashlight_color_spot.w;
    let inner = max(uniforms.flashlight_params.x, outer + 1.0e-4);
    let cone = smoothstep(outer, inner, cos_angle);
    if (cone <= 0.0) {
        return vec3<f32>(0.0);
    }
    let falloff = clamp(1.0 - dist / range, 0.0, 1.0);
    let attenuation = falloff * falloff;
    return uniforms.flashlight_color_spot.rgb * (intensity * ndl * cone * attenuation);
}

// Detail-sprite vertical billboard expansion (SCREEN_ALIGNED_VERTICAL).
// `corner_dims` = (corner_x, corner_y, half_width, height), matching the
// location-11 vertex attribute and `billboards.rs`. The horizontal axis is
// the camera's right vector projected onto the world XY plane and
// normalized (yaw billboard; falls back to world +X when the camera looks
// straight up/down and the projection vanishes), and the vertical axis is
// world +Z so sprites stay upright with no camera pitch. `corner_y = 0`
// keeps the planted base fixed on the terrain. CPU mirror:
// `billboard_vertical_offset` in `billboards.rs`.
fn billboard_vertical_offset(corner_dims: vec4<f32>, cam_right: vec3<f32>) -> vec3<f32> {
    var right = vec2<f32>(cam_right.x, cam_right.y);
    let len_sq = dot(right, right);
    if (len_sq > 1e-8) {
        right = right / sqrt(len_sq);
    } else {
        right = vec2<f32>(1.0, 0.0);
    }
    let horizontal = corner_dims.x * corner_dims.z;
    return vec3<f32>(
        right.x * horizontal,
        right.y * horizontal,
        corner_dims.y * corner_dims.w,
    );
}
