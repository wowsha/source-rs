//! HDR post-processing pass (P22/P23/P24): GPU luminance histogram +
//! auto-exposure adaptation, HDR-gated bloom, tonemap/gamma encode and a
//! weighted colour-correction 3D LUT.
//!
//! Scene passes render linear HDR radiance (fogged, scaled by the frame's
//! effective exposure) into an `Rgba16Float` target. This module then:
//!
//! 1. meters the HDR target with a compute histogram (64×64 central-region
//!    samples, 256 log2 luminance buckets spanning `2^-8..2^8`),
//! 2. adapts the exposure controller over time (CPU-side, using the
//!    `TonemapDesc` `percent_target` / `min_log_lum` / `max_log_lum` /
//!    `rate` fields; deterministic fixed exposure when auto-exposure is
//!    disabled),
//! 3. builds a quarter-resolution bloom chain gated by a linear HDR
//!    luminance threshold (`bloom_scale` from `TonemapDesc`),
//! 4. applies display-space gamma, adds bloom, applies a weighted 3D LUT
//!    (`RenderScene::color_correction`; identity fallback absent/disabled),
//!    and writes the LDR result to the output target (surface or readback
//!    texture; UI is composited afterwards in LDR).
//!
//! Everything here is original WGSL/Rust written for this project.

use std::num::NonZeroU64;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use engine_core::scene::{ColorCorrectionLut, RenderScene, TonemapDesc};
use wgpu::util::DeviceExt;

use crate::exposure_for;

/// Linear HDR scene target format shared by both renderers.
pub(crate) const HDR_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Number of log-luminance histogram buckets.
pub const HISTOGRAM_BUCKETS: usize = 256;
/// Histogram sample grid edge (64×64 = 4,096 GPU samples/frame).
pub(crate) const HISTOGRAM_GRID: u32 = 64;
/// Log2 scene-luminance range covered by the histogram buckets.
pub(crate) const HISTOGRAM_LOG2_MIN: f32 = -8.0;
pub(crate) const HISTOGRAM_LOG2_MAX: f32 = 8.0;
const HISTOGRAM_LOG2_STEP: f32 =
    (HISTOGRAM_LOG2_MAX - HISTOGRAM_LOG2_MIN) / HISTOGRAM_BUCKETS as f32;
/// Top fraction of pixels used for the auto-exposure target percentile
/// (Source `mat_tonemap_percent_bright_pixels` default 2%).
pub(crate) const PERCENT_BRIGHT_PIXELS: f32 = 0.02;
/// Secondary median-luminance floor (Source/noclip `minAvgLum` 0.03).
pub(crate) const MIN_AVG_LUM: f32 = 0.03;
/// Global exposure clamp inherited from the fixed-exposure pipeline.
pub(crate) const EXPOSURE_MIN: f32 = 0.1;
pub(crate) const EXPOSURE_MAX: f32 = 10.0;
/// Moderately high HDR bloom threshold (linear luminance before gamma).
pub(crate) const BLOOM_THRESHOLD: f32 = 1.0;
/// Soft knee above the bloom threshold.
pub(crate) const BLOOM_KNEE: f32 = 0.5;
/// HL2/Source bloom luminance weights and gamma exponent.
pub(crate) const BLOOM_LUMA: [f32; 3] = [0.3, 0.59, 0.11];
pub(crate) const BLOOM_EXPONENT: f32 = 2.2;

const HISTOGRAM_READBACK_BYTES: u64 = (HISTOGRAM_BUCKETS * 4) as u64;
const HISTOGRAM_ZERO: [u8; HISTOGRAM_BUCKETS * 4] = [0; HISTOGRAM_BUCKETS * 4];

/// Uniform block shared by the bloom and final post shaders (5 × vec4 =
/// 80 bytes, std140/WGSL-compatible).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PostUniforms {
    /// xy = 1 / HDR target dimensions.
    hdr_size: [f32; 4],
    /// xy = 1 / quarter-resolution bloom target dimensions.
    bloom_size: [f32; 4],
    /// x threshold, y knee, z bloom scale, w bloom enabled (1/0).
    bloom_params: [f32; 4],
    /// x LUT blend weight, y output target is sRGB (1/0), z LUT enabled
    /// (1/0), w reserved.
    color_params: [f32; 4],
    /// rgb = bloom luminance weights, a = bloom exponent.
    bloom_luma_exp: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HistogramParams {
    current_exposure: f32,
    _pad: [f32; 3],
}

/// Parameters for one post-processing encode.
pub(crate) struct PostFrame<'a> {
    pub scene: &'a RenderScene,
    pub hdr_view: &'a wgpu::TextureView,
    pub output_view: &'a wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    /// Effective exposure the scene was rendered with (used by the
    /// histogram shader to recover unexposed scene luminance).
    pub exposure: f32,
    /// Whether an auto-exposure histogram pass should be encoded this frame.
    pub meter: bool,
}

struct PendingHistogram {
    buffer: wgpu::Buffer,
    receiver: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// Owns the post-processing pipelines, cached bloom/LUT/histogram resources
/// and the auto-exposure controller state for one renderer.
pub(crate) struct PostProcessor {
    output_format: wgpu::TextureFormat,
    sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    bloom_layout: wgpu::BindGroupLayout,
    final_layout: wgpu::BindGroupLayout,
    #[allow(dead_code)]
    bloom_pipeline_layout: wgpu::PipelineLayout,
    #[allow(dead_code)]
    final_pipeline_layout: wgpu::PipelineLayout,
    bloom_downsample_pipeline: wgpu::RenderPipeline,
    bloom_blur_x_pipeline: wgpu::RenderPipeline,
    bloom_blur_y_pipeline: wgpu::RenderPipeline,
    final_pipeline: wgpu::RenderPipeline,
    /// 1×1×1 dummy LUT bound when no colour correction is active.
    #[allow(dead_code)]
    dummy_lut_texture: wgpu::Texture,
    dummy_lut_view: wgpu::TextureView,
    /// Quarter-resolution bloom ping-pong targets, cached per size.
    bloom_extent: (u32, u32),
    bloom_a_texture: Option<wgpu::Texture>,
    bloom_a_view: Option<wgpu::TextureView>,
    bloom_b_texture: Option<wgpu::Texture>,
    bloom_b_view: Option<wgpu::TextureView>,
    /// Uploaded colour-correction LUT (cached by digest).
    lut_texture: Option<wgpu::Texture>,
    lut_view: Option<wgpu::TextureView>,
    lut_digest: Option<(u32, u64)>,
    lut_upload_count: u64,
    /// Auto-exposure compute histogram resources.
    histogram_layout: wgpu::BindGroupLayout,
    #[allow(dead_code)]
    histogram_pipeline_layout: wgpu::PipelineLayout,
    histogram_pipeline: wgpu::ComputePipeline,
    histogram_uniform_buffer: wgpu::Buffer,
    histogram_storage_buffer: wgpu::Buffer,
    pending_histogram: Option<PendingHistogram>,
    current_exposure: f32,
    exposure_initialized: bool,
    auto_was_enabled: bool,
    meter_this_frame: bool,
    last_exposure: f32,
    last_auto_active: bool,
    last_histogram: Option<[u32; HISTOGRAM_BUCKETS]>,
    last_goal_exposure: Option<f32>,
    last_bloom_active: bool,
    last_lut_weight: f32,
}

/// Support-checked free function so unit tests can pin the CPU formula.
pub(crate) fn sanitize_percent_target(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.001, 1.0)
    } else {
        0.5
    }
}

/// Sanitize the `min_log_lum`/`max_log_lum` band: non-finite components
/// fall back to the renderer defaults (-8, -1), values clamp to a safe
/// exponent range and reversed bounds swap.
pub(crate) fn sanitize_log_lum_bounds(min_log_lum: f32, max_log_lum: f32) -> (f32, f32) {
    let min = if min_log_lum.is_finite() {
        min_log_lum.clamp(-16.0, 16.0)
    } else {
        -8.0
    };
    let max = if max_log_lum.is_finite() {
        max_log_lum.clamp(-16.0, 16.0)
    } else {
        -1.0
    };
    if min <= max { (min, max) } else { (max, min) }
}

/// Exposure limits implied by the log-luminance band: the metered scene
/// luminance is clamped to `2^min_log_lum..=2^max_log_lum`, so the goal
/// exposure lies in `percent_target / 2^max_log_lum ..=
/// percent_target / 2^min_log_lum`, intersected with the global
/// `0.1..=10.0` exposure clamp.
pub(crate) fn exposure_bounds(desc: &TonemapDesc) -> (f32, f32) {
    let percent = sanitize_percent_target(desc.percent_target);
    let (min_log, max_log) = sanitize_log_lum_bounds(desc.min_log_lum, desc.max_log_lum);
    let lum_max = 2.0f32.powf(max_log);
    let lum_min = 2.0f32.powf(min_log);
    let lo = (percent / lum_max).clamp(EXPOSURE_MIN, EXPOSURE_MAX);
    let hi = (percent / lum_min).clamp(EXPOSURE_MIN, EXPOSURE_MAX);
    if lo <= hi { (lo, hi) } else { (hi, lo) }
}

/// Estimate the luminance threshold below which `bright_fraction` of
/// histogram samples lie (e.g. 0.02 = 98th percentile, 0.5 = median).
/// Buckets span log2 luminance `HISTOGRAM_LOG2_MIN..=HISTOGRAM_LOG2_MAX`
/// and are interpolated in log2 space from the bright edge.
pub(crate) fn percentile_luminance(
    buckets: &[u32; HISTOGRAM_BUCKETS],
    bright_fraction: f32,
) -> Option<f32> {
    let total: u64 = buckets.iter().map(|&c| u64::from(c)).sum();
    if total == 0 {
        return None;
    }
    let fraction = if bright_fraction.is_finite() {
        bright_fraction.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let target = total as f64 * f64::from(fraction);
    let mut seen = 0.0f64;
    for bucket in (0..HISTOGRAM_BUCKETS).rev() {
        let count = f64::from(buckets[bucket]);
        if count <= 0.0 {
            continue;
        }
        if seen + count >= target {
            let portion = ((target - seen) / count).clamp(0.0, 1.0) as f32;
            let log_max = HISTOGRAM_LOG2_MIN + (bucket as f32 + 1.0) * HISTOGRAM_LOG2_STEP;
            let log_lum = log_max - portion * HISTOGRAM_LOG2_STEP;
            return Some(2.0f32.powf(log_lum));
        }
        seen += count;
    }
    // Rounding only: treat as the darkest bucket.
    Some(2.0f32.powf(HISTOGRAM_LOG2_MIN))
}

/// Compute the absolute auto-exposure goal from the unexposed scene's
/// 98th-percentile and median luminance.
pub(crate) fn auto_exposure_goal(
    desc: &TonemapDesc,
    p98_scene_lum: f32,
    median_scene_lum: f32,
) -> f32 {
    let percent = sanitize_percent_target(desc.percent_target);
    let p98 = if p98_scene_lum.is_finite() && p98_scene_lum > 0.0 {
        p98_scene_lum
    } else {
        percent
    };
    let mut goal = percent / p98.max(1e-6);
    if median_scene_lum.is_finite() && median_scene_lum > 0.0 {
        let floor_goal = MIN_AVG_LUM / median_scene_lum.max(1e-6);
        if floor_goal > goal {
            goal = floor_goal;
        }
    }
    let (lo, hi) = exposure_bounds(desc);
    goal.clamp(lo, hi)
}

/// Advance the adapted exposure toward `goal` in log2 space with a
/// frame-rate-independent exponential rate. `rate <= 0`, non-finite or
/// non-positive `dt` hold the current exposure unchanged.
pub(crate) fn adapt_exposure(current: f32, goal: f32, rate: f32, dt: f32) -> f32 {
    let current = if current.is_finite() {
        current.clamp(EXPOSURE_MIN, EXPOSURE_MAX)
    } else {
        1.0
    };
    let goal = if goal.is_finite() {
        goal.clamp(EXPOSURE_MIN, EXPOSURE_MAX)
    } else {
        current
    };
    let rate = if rate.is_finite() { rate.max(0.0) } else { 1.0 };
    if !dt.is_finite() || dt <= 0.0 || rate <= 0.0 {
        return current;
    }
    let alpha = (1.0 - (-(rate * 2.0) * dt).exp()).clamp(0.0, 1.0);
    let log_next = current.log2() + (goal.log2() - current.log2()) * alpha;
    2.0f32.powf(log_next).clamp(EXPOSURE_MIN, EXPOSURE_MAX)
}

/// Bloom multiplier from a tonemap descriptor (`0` when absent or
/// non-finite, clamped to `0..=16`).
pub(crate) fn bloom_scale_for(tonemap: Option<&TonemapDesc>) -> f32 {
    match tonemap {
        Some(desc) if desc.bloom_scale.is_finite() => desc.bloom_scale.clamp(0.0, 16.0),
        _ => 0.0,
    }
}

fn lut_digest(lut: &ColorCorrectionLut) -> (u32, u64) {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in &lut.rgba8 {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (lut.size, hash)
}

fn upload_lut_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    lut: &ColorCorrectionLut,
) -> (wgpu::Texture, wgpu::TextureView) {
    let size = lut.size;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("engine-render:color-correction-lut"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: size,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let row = size as usize * 4;
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    let padded_row = row.div_ceil(alignment) * alignment;
    let rows_per_image = size as usize;
    let total_rows = rows_per_image.saturating_mul(size as usize);
    let mut padded = vec![0u8; padded_row.saturating_mul(total_rows)];
    for slice in 0..size as usize {
        for y in 0..rows_per_image {
            let src_row = (slice * rows_per_image + y) * row;
            let dst_row = (slice * rows_per_image + y) * padded_row;
            if src_row + row <= lut.rgba8.len() && dst_row + row <= padded.len() {
                padded[dst_row..dst_row + row].copy_from_slice(&lut.rgba8[src_row..src_row + row]);
            }
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &padded,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded_row as u32),
            rows_per_image: Some(rows_per_image as u32),
        },
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: size,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("engine-render:color-correction-lut-view"),
        dimension: Some(wgpu::TextureViewDimension::D3),
        ..Default::default()
    });
    (texture, view)
}

fn create_fullscreen_pipeline(
    device: &wgpu::Device,
    label: &'static str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    fragment_entry: &'static str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_fullscreen"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment_entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Cw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

fn wait_for_map(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<(), ()> {
    let (sender, receiver) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|_| ())?;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match receiver.recv_timeout(Duration::from_millis(10)) {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(_)) => return Err(()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if Instant::now() >= deadline {
                    return Err(());
                }
                let _ = device.poll(wgpu::PollType::Poll);
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(()),
        }
    }
}

fn read_buckets(buffer: &wgpu::Buffer) -> Option<[u32; HISTOGRAM_BUCKETS]> {
    let data = buffer.slice(..).get_mapped_range().ok()?;
    if data.len() < HISTOGRAM_BUCKETS * 4 {
        return None;
    }
    let mut buckets = [0u32; HISTOGRAM_BUCKETS];
    for (index, bucket) in buckets.iter_mut().enumerate() {
        let offset = index * 4;
        *bucket = u32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]);
    }
    Some(buckets)
}

impl PostProcessor {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
    ) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("engine-render:post-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 0.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });

        let uniform_size = NonZeroU64::new(size_of::<PostUniforms>() as u64);
        let bloom_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:bloom-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
            ],
        });
        let final_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:post-final-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
            ],
        });

        let bloom_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("engine-render:bloom-pipeline-layout"),
                bind_group_layouts: &[Some(&bloom_layout)],
                immediate_size: 0,
            });
        let final_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("engine-render:post-final-pipeline-layout"),
                bind_group_layouts: &[Some(&final_layout)],
                immediate_size: 0,
            });

        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine-render:bloom-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("bloom.wgsl").into()),
        });
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine-render:post-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("post.wgsl").into()),
        });
        let bloom_downsample_pipeline = create_fullscreen_pipeline(
            device,
            "engine-render:bloom-downsample-pipeline",
            &bloom_pipeline_layout,
            &bloom_shader,
            HDR_COLOR_FORMAT,
            "fs_downsample",
        );
        let bloom_blur_x_pipeline = create_fullscreen_pipeline(
            device,
            "engine-render:bloom-blur-x-pipeline",
            &bloom_pipeline_layout,
            &bloom_shader,
            HDR_COLOR_FORMAT,
            "fs_blur_x",
        );
        let bloom_blur_y_pipeline = create_fullscreen_pipeline(
            device,
            "engine-render:bloom-blur-y-pipeline",
            &bloom_pipeline_layout,
            &bloom_shader,
            HDR_COLOR_FORMAT,
            "fs_blur_y",
        );
        let final_pipeline = create_fullscreen_pipeline(
            device,
            "engine-render:post-final-pipeline",
            &final_pipeline_layout,
            &post_shader,
            output_format,
            "fs_final",
        );

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:post-uniforms"),
            size: size_of::<PostUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 1x1x1 dummy LUT (white) bound whenever colour correction is off.
        let dummy_lut_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine-render:post-dummy-lut"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mut dummy_lut_bytes = vec![0u8; 256];
        dummy_lut_bytes[..4].copy_from_slice(&[255, 255, 255, 255]);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_lut_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &dummy_lut_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let dummy_lut_view = dummy_lut_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("engine-render:post-dummy-lut-view"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });

        // Auto-exposure histogram compute pipeline.
        let histogram_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:histogram-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<HistogramParams>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(HISTOGRAM_READBACK_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let histogram_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("engine-render:histogram-pipeline-layout"),
                bind_group_layouts: &[Some(&histogram_layout)],
                immediate_size: 0,
            });
        let histogram_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine-render:luminance-histogram-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("luminance_histogram.wgsl").into()),
        });
        let histogram_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("engine-render:luminance-histogram-pipeline"),
            layout: Some(&histogram_pipeline_layout),
            module: &histogram_shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let histogram_uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("engine-render:histogram-params"),
                contents: bytemuck::bytes_of(&HistogramParams {
                    current_exposure: 1.0,
                    _pad: [0.0; 3],
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let histogram_storage_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("engine-render:histogram-buckets"),
                contents: &HISTOGRAM_ZERO,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });

        Self {
            output_format,
            sampler,
            uniform_buffer,
            bloom_layout,
            final_layout,
            bloom_pipeline_layout,
            final_pipeline_layout,
            bloom_downsample_pipeline,
            bloom_blur_x_pipeline,
            bloom_blur_y_pipeline,
            final_pipeline,
            dummy_lut_texture,
            dummy_lut_view,
            bloom_extent: (0, 0),
            bloom_a_texture: None,
            bloom_a_view: None,
            bloom_b_texture: None,
            bloom_b_view: None,
            lut_texture: None,
            lut_view: None,
            lut_digest: None,
            lut_upload_count: 0,
            histogram_layout,
            histogram_pipeline_layout,
            histogram_pipeline,
            histogram_uniform_buffer,
            histogram_storage_buffer,
            pending_histogram: None,
            current_exposure: 1.0,
            exposure_initialized: false,
            auto_was_enabled: false,
            meter_this_frame: false,
            last_exposure: 1.0,
            last_auto_active: false,
            last_histogram: None,
            last_goal_exposure: None,
            last_bloom_active: false,
            last_lut_weight: 0.0,
        }
    }

    /// Output format this post processor was built for (kept for tests).
    #[allow(dead_code)]
    pub(crate) fn output_format(&self) -> wgpu::TextureFormat {
        self.output_format
    }

    pub(crate) fn effective_exposure(&self) -> f32 {
        self.last_exposure
    }

    pub(crate) fn last_histogram(&self) -> Option<[u32; HISTOGRAM_BUCKETS]> {
        self.last_histogram
    }

    pub(crate) fn last_goal_exposure(&self) -> Option<f32> {
        self.last_goal_exposure
    }

    pub(crate) fn lut_upload_count(&self) -> u64 {
        self.lut_upload_count
    }

    pub(crate) fn meter_this_frame(&self) -> bool {
        self.meter_this_frame
    }

    pub(crate) fn reset_exposure_state(&mut self) {
        self.exposure_initialized = false;
        self.auto_was_enabled = false;
        self.pending_histogram = None;
        self.last_histogram = None;
        self.last_goal_exposure = None;
    }

    /// Begin a frame: return the exposure the scene passes should use,
    /// poll any previous async histogram readback, and arm metering.
    pub(crate) fn begin_frame(
        &mut self,
        device: &wgpu::Device,
        tonemap: Option<&TonemapDesc>,
        auto_enabled: bool,
        dt: f32,
    ) -> f32 {
        let auto_active = auto_enabled && tonemap.is_some();
        if !auto_active {
            self.auto_was_enabled = false;
            self.meter_this_frame = false;
            let exposure = exposure_for(tonemap);
            self.last_exposure = exposure;
            self.last_auto_active = false;
            return exposure;
        }
        let desc = tonemap.expect("checked Some above");
        if !self.auto_was_enabled || !self.exposure_initialized {
            self.current_exposure = exposure_for(Some(desc));
            self.exposure_initialized = true;
        }
        self.auto_was_enabled = true;
        if self.pending_histogram.is_some() {
            let _ = device.poll(wgpu::PollType::Poll);
            self.try_finish_pending(dt, Some(desc));
        }
        let (lo, hi) = exposure_bounds(desc);
        self.current_exposure = self.current_exposure.clamp(lo, hi);
        self.last_exposure = self.current_exposure;
        self.last_auto_active = true;
        self.meter_this_frame = self.pending_histogram.is_none();
        self.current_exposure
    }

    fn apply_histogram(
        &mut self,
        buckets: [u32; HISTOGRAM_BUCKETS],
        dt: f32,
        tonemap: Option<&TonemapDesc>,
    ) {
        self.last_histogram = Some(buckets);
        let Some(desc) = tonemap else {
            return;
        };
        let Some(p98) = percentile_luminance(&buckets, PERCENT_BRIGHT_PIXELS) else {
            return;
        };
        let median = percentile_luminance(&buckets, 0.5).unwrap_or(p98);
        let goal = auto_exposure_goal(desc, p98, median);
        self.last_goal_exposure = Some(goal);
        self.current_exposure = adapt_exposure(self.current_exposure, goal, desc.rate, dt);
        let (lo, hi) = exposure_bounds(desc);
        self.current_exposure = self.current_exposure.clamp(lo, hi);
        self.last_exposure = self.current_exposure;
    }

    fn try_finish_pending(&mut self, dt: f32, tonemap: Option<&TonemapDesc>) {
        let Some(pending) = self.pending_histogram.take() else {
            return;
        };
        match pending.receiver.try_recv() {
            Ok(Ok(())) => {
                let buckets = read_buckets(&pending.buffer);
                pending.buffer.unmap();
                if let Some(buckets) = buckets {
                    self.apply_histogram(buckets, dt, tonemap);
                }
            }
            Ok(Err(_)) => {}
            Err(mpsc::TryRecvError::Empty) => {
                self.pending_histogram = Some(pending);
            }
            Err(mpsc::TryRecvError::Disconnected) => {}
        }
    }

    /// Headless/blocking completion of a histogram readback. Updates the
    /// adapted exposure for the next frame and records the last buckets.
    pub(crate) fn finish_histogram_blocking(
        &mut self,
        device: &wgpu::Device,
        buffer: wgpu::Buffer,
        dt: f32,
        tonemap: Option<&TonemapDesc>,
    ) {
        if wait_for_map(device, &buffer).is_err() {
            return;
        }
        let buckets = read_buckets(&buffer);
        buffer.unmap();
        if let Some(buckets) = buckets {
            self.apply_histogram(buckets, dt, tonemap);
        }
    }

    /// Window path: kick off an async map and keep it pending until a
    /// later frame polls the device.
    pub(crate) fn submit_histogram_async(&mut self, device: &wgpu::Device, buffer: wgpu::Buffer) {
        let (sender, receiver) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        let _ = device.poll(wgpu::PollType::Poll);
        self.pending_histogram = Some(PendingHistogram { buffer, receiver });
    }

    fn ensure_bloom_targets(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (u32, u32) {
        let bw = (width / 4).max(1);
        let bh = (height / 4).max(1);
        if self.bloom_extent == (bw, bh)
            && self.bloom_a_texture.is_some()
            && self.bloom_b_texture.is_some()
        {
            return (bw, bh);
        }
        let make = |label: &'static str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: bw,
                    height: bh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let a = make("engine-render:bloom-a");
        let av = a.create_view(&wgpu::TextureViewDescriptor::default());
        let b = make("engine-render:bloom-b");
        let bv = b.create_view(&wgpu::TextureViewDescriptor::default());
        self.bloom_a_texture = Some(a);
        self.bloom_b_texture = Some(b);
        self.bloom_a_view = Some(av);
        self.bloom_b_view = Some(bv);
        self.bloom_extent = (bw, bh);
        (bw, bh)
    }

    fn prepare_lut(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &RenderScene,
    ) -> (f32, bool) {
        let active = scene.color_correction.as_ref().filter(|cc| {
            cc.enabled && cc.weight.is_finite() && cc.weight > 0.0 && cc.lut.is_valid()
        });
        let Some(cc) = active else {
            return (0.0, false);
        };
        let digest = lut_digest(&cc.lut);
        if self.lut_digest != Some(digest) {
            let (texture, view) = upload_lut_texture(device, queue, &cc.lut);
            self.lut_texture = Some(texture);
            self.lut_view = Some(view);
            self.lut_digest = Some(digest);
            self.lut_upload_count += 1;
        }
        (cc.weight.clamp(0.0, 1.0), true)
    }

    /// Encode bloom, colour correction and the final LDR post pass into
    /// `output_view`, plus the metering compute/copy when armed. Returns
    /// the histogram readback buffer to map after submission.
    pub(crate) fn encode_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: PostFrame<'_>,
    ) -> Option<wgpu::Buffer> {
        let (bloom_w, bloom_h) = self.ensure_bloom_targets(device, frame.width, frame.height);
        let bloom_scale = bloom_scale_for(frame.scene.tonemap.as_ref());
        let bloom_active = bloom_scale > 0.0;
        self.last_bloom_active = bloom_active;
        let (lut_weight, lut_active) = self.prepare_lut(device, queue, frame.scene);
        self.last_lut_weight = lut_weight;

        let uniforms = PostUniforms {
            hdr_size: [
                1.0 / frame.width.max(1) as f32,
                1.0 / frame.height.max(1) as f32,
                frame.width as f32,
                frame.height as f32,
            ],
            bloom_size: [
                1.0 / bloom_w.max(1) as f32,
                1.0 / bloom_h.max(1) as f32,
                bloom_w as f32,
                bloom_h as f32,
            ],
            bloom_params: [
                BLOOM_THRESHOLD,
                BLOOM_KNEE,
                bloom_scale,
                if bloom_active { 1.0 } else { 0.0 },
            ],
            color_params: [
                lut_weight,
                if self.output_format.has_srgb_suffix() {
                    1.0
                } else {
                    0.0
                },
                if lut_active { 1.0 } else { 0.0 },
                0.0,
            ],
            bloom_luma_exp: [BLOOM_LUMA[0], BLOOM_LUMA[1], BLOOM_LUMA[2], BLOOM_EXPONENT],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        if bloom_active {
            let bloom_a = self
                .bloom_a_view
                .as_ref()
                .expect("bloom targets created above");
            let bloom_b = self
                .bloom_b_view
                .as_ref()
                .expect("bloom targets created above");
            self.encode_bloom_pass(
                device,
                encoder,
                "engine-render:bloom-downsample",
                &self.bloom_downsample_pipeline,
                frame.hdr_view,
                bloom_a,
            );
            self.encode_bloom_pass(
                device,
                encoder,
                "engine-render:bloom-blur-x",
                &self.bloom_blur_x_pipeline,
                bloom_a,
                bloom_b,
            );
            self.encode_bloom_pass(
                device,
                encoder,
                "engine-render:bloom-blur-y",
                &self.bloom_blur_y_pipeline,
                bloom_b,
                bloom_a,
            );
        }

        let bloom_source = if bloom_active {
            self.bloom_a_view
                .as_ref()
                .expect("bloom targets created above")
        } else {
            frame.hdr_view
        };
        let lut_source = if lut_active {
            self.lut_view.as_ref().expect("LUT uploaded above")
        } else {
            &self.dummy_lut_view
        };
        let final_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-render:post-final"),
            layout: &self.final_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(frame.hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(bloom_source),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(lut_source),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("engine-render:post-final"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.output_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.final_pipeline);
            pass.set_bind_group(0, &final_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        if !frame.meter {
            return None;
        }
        queue.write_buffer(&self.histogram_storage_buffer, 0, &HISTOGRAM_ZERO);
        let histogram_params = HistogramParams {
            current_exposure: frame.exposure,
            _pad: [0.0; 3],
        };
        queue.write_buffer(
            &self.histogram_uniform_buffer,
            0,
            bytemuck::bytes_of(&histogram_params),
        );
        let histogram_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-render:histogram"),
            layout: &self.histogram_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.histogram_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.histogram_storage_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(frame.hdr_view),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("engine-render:histogram-compute"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.histogram_pipeline);
            pass.set_bind_group(0, &histogram_bind_group, &[]);
            pass.dispatch_workgroups(HISTOGRAM_GRID / 8, HISTOGRAM_GRID / 8, 1);
        }
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:histogram-readback"),
            size: HISTOGRAM_READBACK_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(
            &self.histogram_storage_buffer,
            0,
            &readback,
            0,
            HISTOGRAM_READBACK_BYTES,
        );
        Some(readback)
    }

    fn encode_bloom_pass(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        label: &'static str,
        pipeline: &wgpu::RenderPipeline,
        source: &wgpu::TextureView,
        target: &wgpu::TextureView,
    ) {
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bloom_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Create the linear HDR scene render target shared by both renderers.
pub(crate) fn make_hdr_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    label: &'static str,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}
