// Bloom downsample + separable Gaussian blur (P23). Original WGSL
// written for this project.
//
// The scene is rendered into a linear HDR target. Downsample takes a
// 4-tap average at 1/4 resolution, gates on the linear HDR luminance
// threshold (so ambient interiors stay clean while sun/metal/emissive
// highlights above 1.0 bleed), converts to display gamma and applies
// Source's bloom colour operator `pow(gamma, exp) * dot(gamma, luma)`.
// Blur X/Y run separably on the quarter-res HDR bloom targets and are
// added to the display-space image in `post.wgsl`.

struct PostUniforms {
    hdr_size: vec4<f32>,
    bloom_size: vec4<f32>,
    bloom_params: vec4<f32>,
    color_params: vec4<f32>,
    bloom_luma_exp: vec4<f32>,
};

@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var<uniform> uniforms: PostUniforms;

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
fn fs_downsample(input: VsOut) -> @location(0) vec4<f32> {
    let texel = uniforms.hdr_size.xy;
    let nw = textureSampleLevel(source_texture, source_sampler, input.uv + vec2<f32>(-texel.x, -texel.y), 0.0).rgb;
    let ne = textureSampleLevel(source_texture, source_sampler, input.uv + vec2<f32>(texel.x, -texel.y), 0.0).rgb;
    let sw = textureSampleLevel(source_texture, source_sampler, input.uv + vec2<f32>(-texel.x, texel.y), 0.0).rgb;
    let se = textureSampleLevel(source_texture, source_sampler, input.uv + vec2<f32>(texel.x, texel.y), 0.0).rgb;
    let average = max((nw + ne + sw + se) * 0.25, vec3<f32>(0.0));

    // HDR-gated: only linear luminance above the threshold contributes.
    let threshold = max(uniforms.bloom_params.x, 0.0);
    let knee = max(uniforms.bloom_params.y, 1e-3);
    let luminance = dot(average, vec3<f32>(0.2125, 0.7154, 0.0721));
    let gate = smoothstep(threshold, threshold + knee, luminance);

    let gamma = pow(average, vec3<f32>(1.0 / 2.2));
    let luma = dot(gamma, uniforms.bloom_luma_exp.rgb);
    let color = pow(gamma, vec3<f32>(max(uniforms.bloom_luma_exp.a, 1e-3))) * luma * gate;
    return vec4<f32>(min(color, vec3<f32>(64.0)), 1.0);
}

fn blur_axis(uv: vec2<f32>, axis: vec2<f32>) -> vec4<f32> {
    let step_uv = uniforms.bloom_size.xy * axis;
    var accum = textureSampleLevel(source_texture, source_sampler, uv, 0.0).rgb * 0.1716;
    accum += textureSampleLevel(source_texture, source_sampler, uv + step_uv * 1.0, 0.0).rgb * 0.1584;
    accum += textureSampleLevel(source_texture, source_sampler, uv - step_uv * 1.0, 0.0).rgb * 0.1584;
    accum += textureSampleLevel(source_texture, source_sampler, uv + step_uv * 2.0, 0.0).rgb * 0.1246;
    accum += textureSampleLevel(source_texture, source_sampler, uv - step_uv * 2.0, 0.0).rgb * 0.1246;
    accum += textureSampleLevel(source_texture, source_sampler, uv + step_uv * 3.0, 0.0).rgb * 0.0835;
    accum += textureSampleLevel(source_texture, source_sampler, uv - step_uv * 3.0, 0.0).rgb * 0.0835;
    accum += textureSampleLevel(source_texture, source_sampler, uv + step_uv * 4.0, 0.0).rgb * 0.0477;
    accum += textureSampleLevel(source_texture, source_sampler, uv - step_uv * 4.0, 0.0).rgb * 0.0477;
    return vec4<f32>(accum, 1.0);
}

@fragment
fn fs_blur_x(input: VsOut) -> @location(0) vec4<f32> {
    return blur_axis(input.uv, vec2<f32>(1.0, 0.0));
}

@fragment
fn fs_blur_y(input: VsOut) -> @location(0) vec4<f32> {
    return blur_axis(input.uv, vec2<f32>(0.0, 1.0));
}
