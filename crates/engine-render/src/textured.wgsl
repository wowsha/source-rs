// M2/M3 textured pipeline, with M3-calibration lightmap colour modes and
// the W3 material stages (envmap reflections, phong specular, wrapped /
// normal-lit sun diffuse for vertex-lit props). Original shader written
// for this project (no Valve HLSL); the material formulas are
// reimplemented from the noclip/SDK reference described in
// `material_fx.rs` and `docs/SHADER_FIDELITY.md`.
//
// Colour plumbing (all modes): the base texture is uploaded as
// `Rgba8UnormSrgb` (hardware sRGB -> linear on sample), lightmap pages
// as `Rgba8Unorm` (linear luxels, no hardware decode), and the render
// target is `*UnormSrgb` (hardware linear -> sRGB on write).
//
// Lightmap modes (`uniforms.lighting_mode`, see `LightingMode` in
// `lib.rs`):
//   0 Linear:        out = A_lin * clamp(L_lin * scale, 0, 1)
//   1 GammaSpace:    out = clamp(pow(pow(A_lin, 1/2.2)
//                              * pow(L_lin, 1/2.2) * scale, 2.2), 0, 1)
//   2 GammaLightmap: out = A_lin * clamp(pow(L_lin, 1/2.2) * scale, 0, 1)
// Chunks with no usable lightmap (`lm_enabled = 0`) keep `out = A_lin`.
//
// W3 material stages (all additive to the final linear colour, before
// fog/exposure, mirroring noclip `Material_Generic.ts`):
// - Envmap: reflections sample a cube texture with
//   `R = reflect(-toEye, N)`, scaled by `$envmaptint`, an optional mask
//   texture (`$envmapmask` rgb or bumpmap alpha), `$basealphaenvmapmask`
//   (`1 - base.a`), optional diffuse light scale, contrast (`mix(c,c*c)`),
//   saturation (`mix(luma,c)`) and `mix(fresnel, 1, $fresnelreflection)`.
// - Phong: `pow(saturate(R·L), exponent) * saturate(N·L) * sun * fresnel`
//   with `$phongfresnelranges`, `$phongtint`/`$phongboost`,
//   `$phongalbedotint` (exponent-texture green mask) and base-alpha /
//   inverted specular masks.
// - Vertex-lit sun: chunks with `vertex_lit` (props) add
//   `base_albedo * sun_color * visibility(N·L)` where normal-Lambert is
//   `max(N·L,0)` and `$halflambert` (or phong) uses
//   `(N·L*0.5+0.5)^2`. Lightmapped world chunks already include the sun
//   in their baked lightmap and skip this stage.
//
// Vertices carry a world-space normal (location 8; zero = derive the
// face normal from screen-space derivatives, world BSP surfaces) and a
// material-fx index (location 9) into the per-scene storage buffer.
// Mask/exponent textures are uploaded through the shared scene texture
// pool as sRGB; raw authored mask values are recovered with a
// `pow(..., 1/2.2)` (the alpha channel is untouched by sRGB).
//
// Terrain blend (M7b): `blend` is a per-vertex weight (location 6)
// mixing the base texel toward `$basetexture2` at the same UVs.
//
// Alpha test (cutout): `alpha_test` is a per-chunk threshold replicated
// per vertex (0 = disabled); texels with `a < alpha_test` are discarded
// before shading. The same entry point serves the translucent variant.
//
// Fog (M7): applied last, in the same gamma-space convention as the
// GammaSpace lightmap mode — see `apply_fog` below.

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
// Blend-target second texture (WorldVertexTransition `$basetexture2`).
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

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec3<f32>,
    @location(3) lm_uv: vec2<f32>,
    @location(4) lm_enabled: f32,
    @location(5) alpha_test: f32,
    @location(6) blend: f32,
    @location(7) light: vec3<f32>,
    @location(8) normal: vec3<f32>,
    @location(9) fx_index: f32,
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
    @location(8) normal: vec3<f32>,
    @location(9) @interpolate(flat) fx_index: f32,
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
    output.normal = input.normal;
    output.fx_index = input.fx_index;
    return output;
}

// Linear fog in gamma space (see `shader.wgsl`): factor from the
// world distance to the camera eye, mix in gamma space, convert back
// to linear for the sRGB target. Disabled fog is an exact no-op.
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

    // Surface normal: authored vertex normal when present (props), else
    // the geometric face normal derived before any non-uniform branch.
    let geo_normal = geometric_normal(input.world_pos);
    var normal = geo_normal;
    if (length(input.normal) > 1e-6) {
        normal = normalize(input.normal);
    }

    let raw_albedo = texel.rgb * input.color;
    let albedo = raw_albedo * max(input.light, vec3<f32>(0.0));
    var out_linear = albedo;
    var diffuse_lighting = max(input.light, vec3<f32>(0.0));
    if input.lm_enabled > 0.5 {
        let lm = textureSample(lightmap_texture, lightmap_sampler, input.lm_uv);
        if uniforms.lighting_mode == 2u {
            // GammaLightmap: gamma-encoded light only, linear multiply.
            let light = clamp(
                pow(max(lm.rgb, vec3<f32>(0.0)), vec3<f32>(0.45454545)) * uniforms.lightmap_scale,
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            out_linear = albedo * light;
            diffuse_lighting = light;
        } else if uniforms.lighting_mode == 1u {
            // GammaSpace: gamma-space product (Source DX9 form), converted
            // back to linear for the sRGB target's hardware encode.
            let albedo_gamma = pow(max(albedo, vec3<f32>(0.0)), vec3<f32>(0.45454545));
            let light_gamma =
                pow(max(lm.rgb, vec3<f32>(0.0)), vec3<f32>(0.45454545)) * uniforms.lightmap_scale;
            out_linear = clamp(
                pow(albedo_gamma * light_gamma, vec3<f32>(2.2)),
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            diffuse_lighting = clamp(
                pow(max(light_gamma, vec3<f32>(0.0)), vec3<f32>(2.2)),
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
        } else {
            // Linear (mode 0 and any unknown code): plain linear multiply.
            let light = clamp(lm.rgb * uniforms.lightmap_scale, vec3<f32>(0.0), vec3<f32>(1.0));
            out_linear = albedo * light;
            diffuse_lighting = light;
        }
    } else if fx.phong_params.w > 0.5 && uniforms.sun_enabled > 0.5 {
        // Vertex-lit prop: direct sun diffuse with normal·sun (or the
        // wrapped half-Lambert curve when $halflambert / phong is on).
        let sun_dir = normalize(uniforms.sun_direction);
        let ndl = dot(normal, sun_dir);
        var visibility = max(ndl, 0.0);
        if (fx.phong_fresnel.w > 0.5 || fx.flags.y > 0.5) {
            visibility = half_lambert_visibility(ndl);
        }
        let sun_light = uniforms.sun_color * visibility;
        out_linear += raw_albedo * sun_light;
        diffuse_lighting += sun_light;
    }

    let to_eye = normalize(uniforms.camera_eye - input.world_pos);
    let ndv = dot(normal, to_eye);
    var fresnel = fresnel_term2(ndv);
    if (fx.flags.y > 0.5) {
        fresnel = fresnel_ranges(ndv, fx.phong_fresnel.xyz);
    }

    // Envmap reflection (noclip Material_Generic.ts:849-876).
    if (fx.envmap_tint_enabled.w > 0.5) {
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
        let refl = reflection_dir(normal, to_eye);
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
    if (fx.flags.y > 0.5) {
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
            let refl = reflection_dir(normal, to_eye);
            let nol = clamp(dot(normal, light_dir), 0.0, 1.0);
            let rol = clamp(dot(refl, light_dir), 0.0, 1.0);
            specular = vec3<f32>(pow(rol, max(exponent, 1e-3)))
                * nol
                * uniforms.sun_color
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

    // M7b tonemap exposure: applied after fog, before the target's
    // hardware sRGB encode.
    return vec4<f32>(apply_fog(out_linear, input.world_pos) * uniforms.exposure, texel.a);
}
