// Final HDR post pass (P22/P23/P24): linear HDR scene -> display gamma ->
// bloom add -> weighted 3D colour-correction LUT -> LDR output. Original
// WGSL written for this project.
//
// The scene target is linear `Rgba16Float` (values > 1 preserved). The
// fixed-exposure path is an exact identity when no bloom/LUT is active:
// gamma encode followed by the inverse linearisation for an sRGB output
// target reproduces the previous direct-to-sRGB encode.
//
// Colour correction is applied in display/gamma space after bloom, per
// Source's Engine_Post/ColorCorrection ordering. The LUT cube is
// `Rgba8Unorm` (raw display bytes, no sRGB decode) with clamp-to-edge
// texel-centre coordinate mapping; `lut_weight` mixes toward identity.

struct PostUniforms {
    hdr_size: vec4<f32>,
    bloom_size: vec4<f32>,
    bloom_params: vec4<f32>,
    color_params: vec4<f32>,
    bloom_luma_exp: vec4<f32>,
};

@group(0) @binding(0) var scene_texture: texture_2d<f32>;
@group(0) @binding(1) var bloom_texture: texture_2d<f32>;
@group(0) @binding(2) var lut_texture: texture_3d<f32>;
@group(0) @binding(3) var post_sampler: sampler;
@group(0) @binding(4) var<uniform> uniforms: PostUniforms;

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vertex_index: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[vertex_index];
    var result: VsOut;
    result.clip_position = vec4<f32>(p, 0.0, 1.0);
    result.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return result;
}

@fragment
fn fs_final(input: VsOut) -> @location(0) vec4<f32> {
    let scene = textureSampleLevel(scene_texture, post_sampler, input.uv, 0.0);
    var display = pow(max(scene.rgb, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));

    if (uniforms.bloom_params.w > 0.5) {
        let bloom = textureSampleLevel(bloom_texture, post_sampler, input.uv, 0.0).rgb;
        display += max(bloom, vec3<f32>(0.0)) * uniforms.bloom_params.z;
    }
    display = clamp(display, vec3<f32>(0.0), vec3<f32>(1.0));

    if (uniforms.color_params.z > 0.5 && uniforms.color_params.x > 0.0) {
        let dims = vec3<f32>(textureDimensions(lut_texture));
        let safe_dims = max(dims, vec3<f32>(1.0));
        let coord = display * ((safe_dims - vec3<f32>(1.0)) / safe_dims)
            + (vec3<f32>(0.5) / safe_dims);
        let graded = textureSampleLevel(lut_texture, post_sampler, coord, 0.0).rgb;
        display = mix(display, clamp(graded, vec3<f32>(0.0), vec3<f32>(1.0)),
            clamp(uniforms.color_params.x, 0.0, 1.0));
    }

    // An sRGB output target applies the hardware linear->sRGB encode on
    // write, so convert display-space values back to linear here. A
    // non-sRGB (UNORM) target takes display-space values directly.
    if (uniforms.color_params.y > 0.5) {
        return vec4<f32>(pow(max(display, vec3<f32>(0.0)), vec3<f32>(2.2)), 1.0);
    }
    return vec4<f32>(display, 1.0);
}
