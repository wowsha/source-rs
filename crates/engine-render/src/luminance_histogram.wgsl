// GPU HDR luminance histogram compute pass (P22). Original WGSL written
// for this project.
//
// One invocation samples one texel of a 64x64 grid over the central
// 90% x 85% of the linear HDR scene target, recovers unexposed scene
// luminance by dividing by the frame exposure, and atomically increments
// one of 256 log2-luminance buckets spanning 2^-8..2^8. The CPU reads
// the 256 counters back and drives the adaptive exposure controller.

struct HistogramParams {
    current_exposure: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: HistogramParams;
@group(0) @binding(1) var<storage, read_write> buckets: array<atomic<u32>, 256>;
@group(0) @binding(2) var hdr_texture: texture_2d<f32>;

const GRID: f32 = 64.0;
const LOG_MIN: f32 = -8.0;
const LOG_MAX: f32 = 8.0;
const BUCKET_COUNT: f32 = 256.0;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if (invocation.x >= 64u || invocation.y >= 64u) {
        return;
    }
    let dims = textureDimensions(hdr_texture);
    let width = max(f32(dims.x), 1.0);
    let height = max(f32(dims.y), 1.0);
    let u = mix(0.05, 0.95, (f32(invocation.x) + 0.5) / GRID);
    let v = mix(0.075, 0.925, (f32(invocation.y) + 0.5) / GRID);
    let max_x = max(dims.x, 1u) - 1u;
    let max_y = max(dims.y, 1u) - 1u;
    let x = min(u32(u * width), max_x);
    let y = min(u32(v * height), max_y);
    let sample = textureLoad(hdr_texture, vec2<u32>(x, y), 0);
    let luminance = dot(
        max(sample.rgb, vec3<f32>(0.0)),
        vec3<f32>(0.2125, 0.7154, 0.0721),
    );
    let exposure = max(params.current_exposure, 1e-4);
    let scene_luminance = max(luminance / exposure, 1e-6);
    let log_luminance = clamp(log2(scene_luminance), LOG_MIN, LOG_MAX);
    let t = (log_luminance - LOG_MIN) / (LOG_MAX - LOG_MIN);
    let bucket = min(u32(t * BUCKET_COUNT), 255u);
    atomicAdd(&buckets[bucket], 1u);
}
