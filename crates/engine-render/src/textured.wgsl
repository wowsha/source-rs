// M2 textured pipeline: same vertex layout and view-projection uniform
// as the flat pipeline (`shader.wgsl`), plus a base texture in bind
// group 1 sampled in the fragment shader. Original shader written for
// this project (no Valve HLSL).
//
// Colour handling: the texture is uploaded as `Rgba8UnormSrgb`, so the
// hardware decodes sRGB -> linear on sample. The render target is also
// `*UnormSrgb`, so the hardware encodes linear -> sRGB on write. A
// texture texel therefore round-trips unchanged (e.g. 50% grey in,
// ~50% grey out) with no gamma maths in shader code. Vertex colour is
// a tint multiplied over the texel; the CPU side stores white for
// textured chunks so textures show their true colours.

struct Uniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

@group(1) @binding(0) var base_texture: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = uniforms.view_proj * vec4<f32>(input.position, 1.0);
    output.color = input.color;
    output.uv = input.uv;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(base_texture, base_sampler, input.uv);
    return vec4<f32>(texel.rgb * input.color, texel.a);
}
