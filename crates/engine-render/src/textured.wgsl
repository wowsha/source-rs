// M2/M3 textured pipeline, with M3-calibration lightmap colour modes and
// the W3/W10 material stages (envmap reflections, phong specular, wrapped /
// normal-lit sun diffuse for vertex-lit props, detail textures, bump /
// ssbump normals, self-illumination, unlit/two-texture and tree sway).
// Original shader written for this project (no Valve HLSL); the material
// formulas are reimplemented from the noclip/SDK reference described in
// `material_fx.rs`, `docs/RENDERER.md` and `docs/SHADER_FIDELITY.md`.
//
// Colour plumbing (all modes): LDR base textures are uploaded as
// `Rgba8UnormSrgb` (hardware sRGB -> linear on sample), HDR textures as
// linear `Rgba16Float` (values above 1.0 preserved), lightmap pages
// as `Rgba8Unorm` holding RGBM-packed luxels (unpacked in
// `scene_common.wgsl` as `rgb * a * 6.0`, range 0..6), and the render
// target is `*UnormSrgb` (hardware linear -> sRGB on write).
//
// Lightmap curve (`uniforms.lighting_mode`, shared with `water.wgsl`
// via `scene_common.wgsl`): 0 Linear (noclip HDR-linear, default),
// 1 GammaSpace (DX9 emulation), 2 GammaLightmap. No upper clamp is
// applied to the light term so HDR luxels/bounce gradients survive;
// only the sRGB target's encode clamps. See `LightingMode` in `lib.rs`.
// Chunks with no usable lightmap (`lm_enabled = 0`) keep `out = A_lin`.
//
// W10 material stages (all additive to the final linear colour, before
// fog/exposure, mirroring noclip `Material_Generic.ts`):
// - Detail textures: `$detailscale` / offset UV, blend modes 0..=12
//   (modulate2x, additive, detail-over-base, fade, base-over-detail,
//   post-light additive/threshold, mod2x-select, multiply, mask, ...).
// - Bump / ssbump: tangent-space normal map perturbed through a
//   derivative cotangent frame; drives vertex-lit sun diffuse, envmap
//   reflection direction, phong specular and a diffuse lightmap
//   modulation term when `$nodiffusebumplighting` is unset.
// - Self-illumination: `$selfillummask` (RGB or alpha), base-alpha mask,
//   `$selfillumtint` and optional `$selfillumfresnel` mixed over diffuse.
// - Unlit (`UnlitGeneric` / `UnlitTwoTexture` / `SolidEnergy`) skips
//   lighting; unlit two-texture multiplies the second texture.
// - Vertex `$treesway` gentle wind displacement driven by `water_time`.
//
// Vertices carry a world-space normal (location 9; zero = derive the
// face normal from screen-space derivatives, world BSP surfaces) and a
// material-fx index (location 10) into the per-scene storage buffers.
// Mask/exponent/normal textures are uploaded through the shared scene
// texture pool as sRGB; raw authored mask values are recovered with a
// `pow(..., 1/2.2)` (the alpha channel is untouched by sRGB).
//
// Terrain blend (M7b): `blend` is a per-vertex weight (location 6)
// mixing the base texel toward `$basetexture2` at the same UVs.
//
// Alpha test (cutout): `alpha_test` is a per-chunk threshold replicated
// per vertex (0 = disabled); texels with `a < alpha_test` are discarded
// before shading. The same entry point serves the translucent variant.
//
// Fog (M7/P7): applied last in linear light via the shared
// `apply_fog_scene` helper (squared factor, linear mix, `\$nofog` and
// additive-black chunk modes at vertex location 8).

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
// Blend-target second texture (WorldVertexTransition `$basetexture2` /
// UnlitTwoTexture `$texture2`).
@group(1) @binding(4) var base_texture2: texture_2d<f32>;
// Environment cubemap, envmap mask and phong exponent textures (dummy
// white views bound when the chunk has none; fx flags gate them).
@group(1) @binding(5) var envmap_cube: texture_cube<f32>;
@group(1) @binding(6) var envmap_mask_texture: texture_2d<f32>;
@group(1) @binding(7) var phong_texture: texture_2d<f32>;
@group(1) @binding(8) var cube_sampler: sampler;

// Per-chunk material-fx parameters (matches
// `MaterialFxUniform` in `material_fx.rs`, seven vec4<f32>).
struct MaterialFx {
    envmap_tint_enabled: vec4<f32>,
    envmap_grade: vec4<f32>,
    flags: vec4<f32>,
    phong_tint_boost: vec4<f32>,
    phong_params: vec4<f32>,
    phong_fresnel: vec4<f32>,
    extra: vec4<f32>,
};

@group(1) @binding(9) var<storage, read> material_fx: array<MaterialFx>;

// Material-fidelity textures (dummy white views bound where absent).
@group(1) @binding(12) var detail_texture: texture_2d<f32>;
@group(1) @binding(14) var bump_texture: texture_2d<f32>;
@group(1) @binding(15) var self_illum_texture: texture_2d<f32>;

// Extended material parameters (matches `MaterialExtUniform` in
// `material_fx.rs`, ten vec4<f32>).
struct MaterialExt {
    detail: vec4<f32>,
    detail_tint: vec4<f32>,
    detail_offset: vec4<f32>,
    self_illum: vec4<f32>,
    self_illum_params: vec4<f32>,
    self_illum_flags: vec4<f32>,
    bump: vec4<f32>,
    refract: vec4<f32>,
    refract_tint: vec4<f32>,
    flags: vec4<f32>,
};

@group(1) @binding(17) var<storage, read> material_ext: array<MaterialExt>;

// P6/P33 top-4 dynamic world lights per prop/entity chunk (matches
// `DynamicLightsUniform` in `material_fx.rs`, 4 x 4 vec4<f32>).
struct WorldLight {
    // xyz = world position, w = type (0 none, 1 point, 2 spot, 3 directional).
    position_kind: vec4<f32>,
    // rgb = linear intensity, w = spot exponent.
    color_exponent: vec4<f32>,
    // xyz = (constant, linear, quadratic) distance attenuation, w = stopdot.
    attenuation_stopdot: vec4<f32>,
    // xyz = direction, w = stopdot2.
    direction_stopdot2: vec4<f32>,
};

struct DynamicLightsUniform {
    lights: array<WorldLight, 4>,
};

@group(1) @binding(18) var<storage, read> dynamic_lights: array<DynamicLightsUniform>;

fn apply_light_attenuation(coeff: vec3<f32>, dist: f32) -> f32 {
    return coeff.x + coeff.y * dist + coeff.z * dist * dist;
}

fn world_light_attenuation(light: WorldLight, world_pos: vec3<f32>) -> f32 {
    let kind = i32(light.position_kind.w + 0.5);
    if (kind != 1 && kind != 2) {
        return 1.0;
    }
    let to_light = light.position_kind.xyz - world_pos;
    let dist = length(to_light);
    let denom = max(apply_light_attenuation(light.attenuation_stopdot.xyz, dist), 1.0e-6);
    var attenuation = 1.0 / denom;
    if (kind == 2) {
        let light_dir = to_light / max(dist, 1.0e-6);
        let angle_dot = dot(light.direction_stopdot2.xyz, -light_dir);
        let stopdot = light.attenuation_stopdot.w;
        let stopdot2 = light.direction_stopdot2.w;
        let range = max(stopdot - stopdot2, 1.0e-4);
        let angle_att = clamp((angle_dot - stopdot2) / range, 0.0, 1.0);
        attenuation *= clamp(pow(max(angle_att, 0.01), light.color_exponent.w), 0.0, 1.0);
    }
    return attenuation;
}

fn world_light_direction(light: WorldLight, world_pos: vec3<f32>) -> vec3<f32> {
    if (i32(light.position_kind.w + 0.5) == 3) {
        return -light.direction_stopdot2.xyz;
    }
    let delta = light.position_kind.xyz - world_pos;
    let len = length(delta);
    if (len <= 1.0e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return delta / len;
}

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
    @location(9) normal: vec3<f32>,
    @location(10) fx_index: f32,
    // Detail-sprite billboard descriptor (location 11):
    // (corner_x, corner_y, half_width, height); all zero on non-sprite
    // vertices. When half_width/height are positive `position` is the
    // planted base anchor and the vertex shader expands the quad
    // camera-facing per frame (see `billboards.rs`).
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
    @location(7) light: vec3<f32>,
    @location(8) fog_mode: f32,
    @location(9) normal: vec3<f32>,
    @location(10) @interpolate(flat) fx_index: f32,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    // Detail sprites expand camera-facing around their planted base anchor
    // per frame; every other vertex uses its world position unchanged.
    var world_pos = input.position;
    if (input.sprite.z > 0.0 || input.sprite.w > 0.0) {
        world_pos += billboard_vertical_offset(input.sprite, uniforms.cam_right);
    }
    let ext_count = arrayLength(&material_ext);
    let ext_slot = min(u32(max(input.fx_index, 0.0) + 0.5), ext_count - 1u);
    let ext = material_ext[ext_slot];
    if (ext.flags.z > 0.5) {
        // $treesway: gentle wind sway (bounded, deterministic in time).
        let t = uniforms.water_time;
        let phase = world_pos.x * 0.021 + world_pos.y * 0.027 + world_pos.z * 0.013;
        let amp = 2.0;
        world_pos.x += sin(t * 1.3 + phase) * amp;
        world_pos.y += cos(t * 1.1 + phase * 1.37) * amp;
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
    output.normal = input.normal;
    output.fx_index = input.fx_index;
    return output;
}

// Geometric normal from screen-space derivatives, oriented toward the
// camera. Degenerate triangles fall back to world up (+Z Hammer space).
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

// Cast a world-space reflection vector (noclip CalcReflection).
fn reflection_dir(normal: vec3<f32>, to_eye: vec3<f32>) -> vec3<f32> {
    let reflected = 2.0 * dot(normal, to_eye) * normal - dot(normal, normal) * to_eye;
    let len = length(reflected);
    if (len <= 1e-6) {
        return normal;
    }
    return reflected / len;
}

// noclip CalcFresnelTerm2: (1 - max(0, NdotV))^2.
fn fresnel_term2(dot_nv: f32) -> f32 {
    let f = max(1.0 - max(dot_nv, 0.0), 0.0);
    return f * f;
}

// Piecewise low/mid/high fresnel ranges (noclip CalcFresnelTerm2Ranges).
fn fresnel_ranges(dot_nv: f32, ranges: vec3<f32>) -> f32 {
    let f = fresnel_term2(dot_nv);
    if (f <= 0.5) {
        return mix(ranges.x, ranges.y, clamp(f / 0.5, 0.0, 1.0));
    }
    return mix(ranges.y, ranges.z, clamp((f - 0.5) / 0.5, 0.0, 1.0));
}

fn half_lambert_visibility(ndl: f32) -> f32 {
    let wrapped = ndl * 0.5 + 0.5;
    return wrapped * wrapped;
}

// Recover authored (raw, non-sRGB) mask values from a texture uploaded
// through the sRGB scene pool.
fn raw_rgb(color: vec3<f32>) -> vec3<f32> {
    return pow(max(color, vec3<f32>(0.0)), vec3<f32>(0.45454545));
}

// Derivative-based cotangent frame: world-normal -> tangent basis for
// tangent-space normal maps without extra vertex attributes. Degenerate
// UVs fall back to an arbitrary perpendicular basis.
fn cotangent_frame(normal: vec3<f32>, world_pos: vec3<f32>, uv: vec2<f32>) -> mat3x3<f32> {
    let dp1 = dpdx(world_pos);
    let dp2 = dpdy(world_pos);
    let du1 = dpdx(uv);
    let du2 = dpdy(uv);
    let det = du1.x * du2.y - du2.x * du1.y;
    var t = vec3<f32>(0.0);
    var b = vec3<f32>(0.0);
    if (abs(det) > 1e-8) {
        t = (dp1 * du2.y - dp2 * du1.y) / det;
        b = (dp2 * du1.x - dp1 * du2.x) / det;
    } else {
        var helper = vec3<f32>(0.0, 0.0, 1.0);
        if (abs(normal.z) > 0.99) {
            helper = vec3<f32>(1.0, 0.0, 0.0);
        }
        t = cross(helper, normal);
        b = cross(normal, t);
    }
    t = t - normal * dot(normal, t);
    let tlen = length(t);
    if (tlen > 1e-6) {
        t = t / tlen;
    } else {
        t = normalize(cross(normal, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-4, 0.0, 0.0));
    }
    // Orient the bitangent toward the derivative-derived b when possible.
    if (dot(b, cross(normal, t)) < 0.0) {
        b = -cross(normal, t);
    } else {
        b = cross(normal, t);
    }
    let blen = length(b);
    if (blen > 1e-6) {
        b = b / blen;
    }
    return mat3x3<f32>(t, b, normal);
}

// Detail blend (docs/RENDERER.md §A.4). Returns blended rgb, alpha and a
// post-lighting additive component for modes 5/6.
struct DetailResult {
    rgb: vec3<f32>,
    alpha: f32,
    post_add: vec3<f32>,
};

fn blend_detail(
    base_rgb: vec3<f32>,
    base_alpha: f32,
    sample: vec4<f32>,
    tint: vec3<f32>,
    factor: f32,
    mode: u32,
) -> DetailResult {
    let d_raw = raw_rgb(sample.rgb) * tint;
    // Mode 1 samples the detail texture as sRGB; the others treat texels
    // as authored (raw).
    let d_srgb = sample.rgb * tint;
    var out: DetailResult;
    out.rgb = base_rgb;
    out.alpha = base_alpha;
    out.post_add = vec3<f32>(0.0);
    let f = clamp(factor, 0.0, 1.0);
    // Branch package: WGSL has no fallthrough; each case assigns once.
    switch mode {
        case 0u: {
            // MulDetail2: B * mix(1, 2*D, f)
            out.rgb = base_rgb * mix(vec3<f32>(1.0), 2.0 * d_raw, vec3<f32>(f));
        }
        case 1u: {
            // RgbAdditive: B + D*f (detail sampled sRGB)
            out.rgb = base_rgb + d_srgb * f;
        }
        case 2u: {
            // DetailOverBase: mix(B, D, f*D.a)
            out.rgb = mix(base_rgb, d_raw, vec3<f32>(clamp(f * sample.a, 0.0, 1.0)));
        }
        case 3u: {
            // Fade: mix(B, D, f)
            out.rgb = mix(base_rgb, d_raw, vec3<f32>(f));
        }
        case 4u: {
            // BaseOverDetail: mix(B, D, f*(1-B.a)), alpha = D.a
            out.rgb = mix(base_rgb, d_raw, vec3<f32>(clamp(f * (1.0 - base_alpha), 0.0, 1.0)));
            out.alpha = sample.a;
        }
        case 5u: {
            // RgbAdditiveSelfIllum (post-light)
            out.post_add = d_raw * f;
        }
        case 6u: {
            // ThresholdFade (post-light remapped add)
            let k = f;
            if (k <= 0.5) {
                out.post_add = max(d_raw - vec3<f32>((1.0 - 2.0 * k) * 2.0), vec3<f32>(0.0)) * k;
            } else {
                out.post_add = max(d_raw - vec3<f32>((k - 0.5) * 2.0), vec3<f32>(0.0)) * k;
            }
        }
        case 7u: {
            // Mod2xSelectTwoPatterns: B * mix(1, 2*mix(D.r, D.a, B.a), f)
            let sel = mix(d_raw.r, sample.a, base_alpha);
            out.rgb = base_rgb * mix(vec3<f32>(1.0), vec3<f32>(2.0 * sel), vec3<f32>(f));
        }
        case 8u: {
            // Multiply: mix(B, B*D, f)
            out.rgb = mix(base_rgb, base_rgb * d_raw, vec3<f32>(f));
        }
        case 9u: {
            // MaskByDetailAlpha: saturate(saturate(2B)*D.a + (1-D.a)) * D.rgb
            let mask = clamp(clamp(base_rgb * 2.0, vec3<f32>(0.0), vec3<f32>(1.0)) * sample.a + (1.0 - sample.a), vec3<f32>(0.0), vec3<f32>(1.0));
            out.rgb = mask * d_raw;
        }
        case 12u: {
            // AlphaMaskBaseTexture: saturate(2B) * D.rgb
            out.rgb = clamp(base_rgb * 2.0, vec3<f32>(0.0), vec3<f32>(1.0)) * d_raw;
        }
        default: {
            out.rgb = mix(base_rgb, base_rgb * d_raw, vec3<f32>(f));
        }
    }
    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let base_texel = textureSample(base_texture, base_sampler, input.uv);
    // Terrain blend (M7b, WorldVertexTransition): mix toward the
    // second texture by the per-vertex weight.
    let blend = clamp(input.blend, 0.0, 1.0);
    var texel = base_texel;
    if (blend > 0.0) {
        let texel2 = textureSample(base_texture2, base_sampler, input.uv);
        texel = mix(base_texel, texel2, blend);
    }
    // Alpha-test cutout, before any shading.
    if (input.alpha_test > 0.0 && texel.a < input.alpha_test) {
        discard;
    }

    // Material fx entry for this chunk (storage buffer always has at
    // least the disabled entry at index 0).
    let fx_count = arrayLength(&material_fx);
    let fx_slot = min(u32(max(input.fx_index, 0.0) + 0.5), fx_count - 1u);
    let fx = material_fx[fx_slot];
    let ext_count = arrayLength(&material_ext);
    let ext_slot = min(u32(max(input.fx_index, 0.0) + 0.5), ext_count - 1u);
    let ext = material_ext[ext_slot];
    let dyn_count = arrayLength(&dynamic_lights);
    let dyn_slot = min(u32(max(input.fx_index, 0.0) + 0.5), dyn_count - 1u);
    let chunk_lights = dynamic_lights[dyn_slot];

    // Detail texture (P9): sampled before shading so lighting multiplies
    // it; post-light modes add `post_detail` below.
    var post_detail = vec3<f32>(0.0);
    if (ext.detail_offset.z > 0.5) {
        let detail_uv = input.uv * ext.detail.xy + ext.detail_offset.xy;
        let detail_sample = textureSample(detail_texture, base_sampler, detail_uv);
        let mixed = blend_detail(
            texel.rgb,
            texel.a,
            detail_sample,
            ext.detail_tint.rgb,
            ext.detail.z,
            u32(ext.detail.w + 0.5),
        );
        texel = vec4<f32>(mixed.rgb, mixed.alpha);
        post_detail = mixed.post_add;
    }

    // Surface normal: authored vertex normal when present (props), else
    // the geometric face normal derived before any non-uniform branch.
    let geo_normal = geometric_normal(input.world_pos);
    var normal = geo_normal;
    if (length(input.normal) > 1e-6) {
        normal = normalize(input.normal);
    }

    // Bump / ssbump normal mapping (P10).
    var shading_normal = normal;
    if (ext.bump.x > 0.5) {
        let bump_sample = textureSample(bump_texture, base_sampler, input.uv);
        let raw = raw_rgb(bump_sample.rgb);
        var tn = raw * 2.0 - vec3<f32>(1.0);
        if (ext.bump.z < 0.5) {
            tn = vec3<f32>(tn.x * ext.bump.y, tn.y * ext.bump.y, tn.z);
        }
        let tn_len = length(tn);
        if (tn_len > 1e-5) {
            tn = tn / tn_len;
            let frame = cotangent_frame(normal, input.world_pos, input.uv);
            let perturbed = frame[0] * tn.x + frame[1] * tn.y + frame[2] * tn.z;
            let perturbed_len = length(perturbed);
            if (perturbed_len > 1e-5) {
                shading_normal = perturbed / perturbed_len;
            }
        }
    }

    let raw_albedo = texel.rgb * input.color;
    let unlit = ext.flags.x > 0.5;
    let unlit_two_texture = ext.flags.y > 0.5;
    var out_linear = vec3<f32>(0.0);
    var diffuse_lighting = max(input.light, vec3<f32>(0.0));
    if (unlit) {
        // UnlitGeneric / UnlitTwoTexture / SolidEnergy: no lightmap or
        // sun shading. Additive volumetric materials (`$additive`, fog
        // policy code 2) are fullbright light/glow volumes and must not
        // be darkened by prop ambient vertex light; other unlit chunks
        // keep the per-vertex tint/light modulation (sprites rely on it).
        let unlit_light = select(
            max(input.light, vec3<f32>(0.0)),
            vec3<f32>(1.0),
            input.fog_mode > 1.5,
        );
        out_linear = raw_albedo * unlit_light;
        if (unlit_two_texture) {
            let second = textureSample(base_texture2, base_sampler, input.uv);
            out_linear *= second.rgb;
        }
    } else {
        let albedo = raw_albedo * max(input.light, vec3<f32>(0.0));
        out_linear = albedo;
        if input.lm_enabled > 0.5 {
            let lm_sample = textureSample(lightmap_texture, lightmap_sampler, input.lm_uv);
            var light_linear = lightmap_unpack(lm_sample);
            if (
                ext.bump.x > 0.5
                && ext.bump.w > 0.5
                && uniforms.sun_enabled > 0.5
            ) {
                // Bumped diffuse response against the sun direction
                // (4-slice lightmap basis not present; modulate the
                // baked light by the perturbed-vs-geometric deviation).
                let sun_dir = normalize(uniforms.sun_direction);
                let delta = dot(shading_normal - normal, sun_dir);
                let factor = clamp(1.0 + 0.5 * delta, 0.25, 1.5);
                light_linear *= factor;
            }
            out_linear = lightmap_apply_curve(
                albedo,
                light_linear,
                uniforms.lightmap_scale,
                uniforms.lighting_mode,
            );
            diffuse_lighting = lightmap_apply_curve(
                vec3<f32>(1.0),
                light_linear,
                uniforms.lightmap_scale,
                uniforms.lighting_mode,
            );
        } else if fx.phong_params.w > 0.5 && uniforms.sun_enabled > 0.5 {
            // Vertex-lit prop: direct sun diffuse with normal·sun (or the
            // wrapped half-Lambert curve when $halflambert / phong is on),
            // using the bump-perturbed normal when present.
            let sun_dir = normalize(uniforms.sun_direction);
            let ndl = dot(shading_normal, sun_dir);
            var visibility = max(ndl, 0.0);
            if (fx.phong_fresnel.w > 0.5 || fx.flags.y > 0.5) {
                visibility = half_lambert_visibility(ndl);
            }
            let sun_light = uniforms.sun_color * visibility;
            out_linear += raw_albedo * sun_light;
            diffuse_lighting += sun_light;
        }
    }
    out_linear += post_detail;

    // Dynamic world lights (P6/P33): top-4 point/spot/directional lights
    // cached at the prop/entity lighting origin. World lightmapped chunks
    // carry an all-zero disabled buffer, so this is a no-op there.
    if (!unlit) {
        var dynamic_diffuse = vec3<f32>(0.0);
        let dynamic_half_lambert = fx.phong_fresnel.w > 0.5 || fx.flags.y > 0.5;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let light = chunk_lights.lights[i];
            if (light.position_kind.w < 0.5) {
                continue;
            }
            let attenuation = world_light_attenuation(light, input.world_pos);
            if (attenuation <= 0.0) {
                continue;
            }
            let light_dir = world_light_direction(light, input.world_pos);
            let ndl = dot(shading_normal, light_dir);
            var visibility = max(ndl, 0.0);
            if (dynamic_half_lambert) {
                visibility = half_lambert_visibility(ndl);
            }
            dynamic_diffuse += light.color_exponent.rgb * attenuation * visibility;
        }
        if (any(dynamic_diffuse > vec3<f32>(0.0))) {
            out_linear += raw_albedo * dynamic_diffuse;
            diffuse_lighting += dynamic_diffuse;
        }
    }

    // Player HEV flashlight (uniform-only dynamic spot): lights world
    // lightmapped walls and vertex-lit props regardless of baked lightmaps or
    // the per-prop top-4 dynamic-light cache. Exact no-op when intensity is 0.
    if (!unlit) {
        let flashlight = flashlight_incident(input.world_pos, shading_normal);
        if (any(flashlight > vec3<f32>(0.0))) {
            out_linear += raw_albedo * flashlight;
            diffuse_lighting += flashlight;
        }
    }

    let to_eye = normalize(uniforms.camera_eye - input.world_pos);
    let ndv = dot(shading_normal, to_eye);
    var fresnel = fresnel_term2(ndv);
    if (fx.flags.y > 0.5) {
        fresnel = fresnel_ranges(ndv, fx.phong_fresnel.xyz);
    }

    // Envmap reflection (noclip Material_Generic.ts:849-876). Uses the
    // bump-perturbed normal.
    if (!unlit && fx.envmap_tint_enabled.w > 0.5) {
        var env_factor = fx.envmap_tint_enabled.rgb;
        let mask_sample = textureSampleLevel(envmap_mask_texture, base_sampler, input.uv, 0.0);
        if (fx.extra.x > 0.5) {
            env_factor *= mask_sample.a;
        } else {
            env_factor *= raw_rgb(mask_sample.rgb);
        }
        if (fx.flags.x > 0.5) {
            env_factor *= 1.0 - base_texel.a;
        }
        let refl = reflection_dir(shading_normal, to_eye);
        var env_color =
            textureSampleLevel(envmap_cube, cube_sampler, refl, 0.0).rgb * env_factor;
        let env_light = clamp(diffuse_lighting, vec3<f32>(0.0), vec3<f32>(1.0));
        env_color *= mix(vec3<f32>(1.0), env_light, fx.envmap_grade.w);
        env_color = mix(env_color, env_color * env_color, fx.envmap_grade.x);
        let luma = dot(vec3<f32>(0.299, 0.587, 0.114), env_color);
        env_color = mix(vec3<f32>(luma), env_color, fx.envmap_grade.y);
        env_color *= mix(fresnel, 1.0, fx.envmap_grade.z);
        out_linear += env_color;
    }

    // Phong specular (noclip WorldLightCalcSpecular / Material_Generic).
    if (!unlit && fx.flags.y > 0.5) {
        var exponent = fx.phong_params.x;
        var exp_texel = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if fx.extra.y > 0.5 {
            let sample = textureSampleLevel(phong_texture, base_sampler, input.uv, 0.0);
            exp_texel = vec4<f32>(raw_rgb(sample.rgb), sample.a);
            exponent = 1.0 + fx.phong_params.x * exp_texel.r;
        }
        var specular = vec3<f32>(0.0);
        if uniforms.sun_enabled > 0.5 {
            let light_dir = normalize(uniforms.sun_direction);
            let refl = reflection_dir(shading_normal, to_eye);
            let nol = clamp(dot(shading_normal, light_dir), 0.0, 1.0);
            let rol = clamp(dot(refl, light_dir), 0.0, 1.0);
            specular = vec3<f32>(pow(rol, max(exponent, 1e-3)))
                * nol
                * uniforms.sun_color
                * fresnel;
        }
        // Dynamic light specular (noclip WorldLightCalcSpecular).
        let spec_refl = reflection_dir(shading_normal, to_eye);
        for (var i = 0u; i < 4u; i = i + 1u) {
            let light = chunk_lights.lights[i];
            if (light.position_kind.w < 0.5) {
                continue;
            }
            let attenuation = world_light_attenuation(light, input.world_pos);
            if (attenuation <= 0.0) {
                continue;
            }
            let light_dir = world_light_direction(light, input.world_pos);
            let nol = clamp(dot(shading_normal, light_dir), 0.0, 1.0);
            let rol = clamp(dot(spec_refl, light_dir), 0.0, 1.0);
            specular += vec3<f32>(pow(rol, max(exponent, 1e-3)))
                * nol
                * light.color_exponent.rgb
                * attenuation
                * fresnel;
        }
        var spec_mask = 1.0;
        if (fx.flags.w > 0.5) {
            spec_mask = base_texel.a;
        }
        if (fx.phong_params.z > 0.5) {
            spec_mask = 1.0 - spec_mask;
        }
        var spec_tint = vec3<f32>(fx.phong_tint_boost.w);
        if (fx.flags.z > 0.5) {
            let albedo_tinted = raw_albedo * fx.phong_params.y;
            spec_tint = mix(spec_tint, albedo_tinted, vec3<f32>(exp_texel.g));
        } else {
            spec_tint *= fx.phong_tint_boost.rgb;
        }
        out_linear += specular * spec_tint * spec_mask;
    }

    // Self-illumination (P14): mixed over diffuse, not added.
    if (ext.self_illum.w > 0.5) {
        var mask = 1.0;
        if (ext.self_illum_flags.z > 0.5) {
            let mask_sample = textureSampleLevel(self_illum_texture, base_sampler, input.uv, 0.0);
            if (ext.self_illum_flags.x > 0.5) {
                mask = mask_sample.a;
            } else {
                mask = dot(raw_rgb(mask_sample.rgb), vec3<f32>(0.299, 0.587, 0.114));
            }
        }
        if (ext.self_illum_flags.y > 0.5) {
            mask *= base_texel.a;
        }
        var fresnel_mul = 1.0;
        if (ext.self_illum_params.x > 0.5) {
            let c = clamp(ndv, 0.0, 1.0);
            fresnel_mul = mix(
                ext.self_illum_params.y,
                ext.self_illum_params.z,
                pow(c, max(ext.self_illum_params.w, 1e-3)),
            );
        }
        let emissive = raw_albedo * ext.self_illum.rgb * fresnel_mul;
        out_linear = mix(out_linear, emissive, vec3<f32>(clamp(mask, 0.0, 1.0)));
    }

    // M7b tonemap exposure: applied after fog, before the target's
    // hardware sRGB encode. exposure == 1.0 when no controller is present.
    let fogged = apply_fog_scene(
        out_linear,
        input.world_pos,
        uniforms.camera_eye,
        uniforms.fog_start,
        uniforms.fog_end,
        uniforms.fog_max_density,
        uniforms.fog_color,
        input.fog_mode,
    );
    return vec4<f32>(fogged * uniforms.exposure, texel.a);
}
