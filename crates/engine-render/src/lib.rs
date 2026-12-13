//! wgpu renderer: a flat-shaded pipeline plus (M2) a textured pipeline,
//! extended in M3 with baked-lightmap modulation, sharing one vertex
//! layout and one depth buffer. No frame graph yet — that arrives in
//! later milestones (`docs/RENDERER.md`).
//!
//! Pipeline design: two render pipelines, chosen over one pipeline with
//! a dummy-texture bind for flat chunks — the flat path keeps its exact
//! M1 layout (group 0 only), the textured path adds group 1 (bind group
//! 0 = camera uniform, 1 = base texture + lightmap page, each with its
//! own sampler). Both share the vertex layout and vertex shader shape.
//!
//! Upload caching (M3, extended): scene textures, lightmap pages,
//! their bind groups, and per-chunk vertex/index buffers (see
//! [`SceneCache`]) are uploaded once per scene signature instead of on
//! every frame; both entry points share that cache. The camera uniform
//! buffer/bind group and the render pipelines are likewise created
//! once (pipelines keyed by target format) and only their contents /
//! bindings are refreshed per frame.
//!
//! Two entry points are mandatory:
//! - [`Renderer::new_headless`] + [`Renderer::render_rgba`] for tests (no
//!   window, no surface).
//! - [`WindowRenderer::new`] + [`WindowRenderer::render`] for the viewer:
//!   `app` owns winit, this crate owns the `wgpu` surface, and frames are
//!   presented without any readback. Both paths share the WGSL, pipeline
//!   construction and chunk-draw loop below.

use std::collections::HashMap;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use engine_core::scene::{Camera, LightmapPage, MeshChunk, RenderScene, TextureData};
use thiserror::Error;
use wgpu::util::DeviceExt;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("no suitable GPU adapter")]
    NoAdapter,
    #[error("device request failed: {0}")]
    Device(String),
    #[error("surface error: {0}")]
    Surface(String),
    #[error("invalid render dimensions: {0}")]
    InvalidDimensions(String),
    #[error("readback failed: {0}")]
    Readback(String),
}

/// Default multiplier applied to sampled lightmap texels before they
/// modulate the base texture ("overbright", M3).
///
/// Source's LDR path multiplies baked lighting by ~2 before the final
/// gamma encode. In this renderer the final encode is the hardware
/// linear→sRGB conversion of the `*UnormSrgb` target, and the scaled
/// light term is clamped to `[0, 1]` per channel in the fragment shader
/// (see `textured.wgsl`), so the default lifts dark luxels without
/// brightening fully lit ones past white. Chunks with no usable
/// lightmap ignore the scale entirely (their light term is exactly
/// white), which keeps the M2 unlit/textured look unchanged.
///
/// This is a calibration constant, not a claim of bit parity:
/// `docs/RENDERER.md` §7.4 leaves the LDR lightmap interpretation as the
/// main tuning lever (its candidate starting point there is a raw
/// multiplier of 1.0 with gamma decoding). Golden-image tuning can move
/// it at runtime via `set_lightmap_scale` without recompiling shaders.
pub const DEFAULT_LIGHTMAP_SCALE: f32 = 2.0;

/// Colour-curve mode for lightmapped diffuse shading (`lighting_mode`
/// uniform; see `textured.wgsl` for the shader-side formulae).
///
/// Reference point — the believed Source DX9 LDR path: textures were
/// sampled *without* sRGB decode (`A_g = byte/255`), lightmap luxels
/// lived in an 8-bit texture as gamma-encoded bytes (`L_g`, the
/// gamma-space counterpart of the RGBE-decoded linear luxel), and the
/// fragment shader computed the saturating gamma-space product
/// `display = A_g * clamp(L_g * overbright, 0, 1)` directly into the
/// (non-sRGB) framebuffer — no final gamma pass, which is why unlit
/// surfaces show their authored bytes. Our pipeline differs in plumbing
/// only: base textures decode sRGB→linear in hardware, pages hold
/// *linear* luxels, and the target is `*UnormSrgb`, so each mode below
/// converts factors into/out of that working space.
///
/// Measured against the linear M3 pipeline (T = sRGB 128, L = 0.2
/// linear, scale 2): linear displays at 0.33, the gamma-space modes at
/// ~0.48–0.49 — the brighter mid-tones HL2 shows. (The naive gamma
/// emulation `pow(A_g * clamp(L_lin * scale), 2.2)` would instead
/// display ~0.19: it applies the 2.2 power to the light factor too,
/// double-gamma darkening exactly the shadows that need lifting. The
/// lightmap factor must be gamma-encoded, as Source's luxel byte was.)
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LightingMode {
    /// Option A (the M3 behaviour): correct linear multiply,
    /// `A_lin * clamp(L_lin * scale, 0, 1)`. Physically tidy, but reads
    /// dark against HL2 because Source never linearized for LDR.
    Linear,
    /// Option B (corrected): Source DX9 gamma-space emulation,
    /// `pow(pow(A_lin, 1/2.2) * clamp(pow(L_lin, 1/2.2) * scale, 0, 1), 2.2)`
    /// written to the sRGB target, whose hardware encode reproduces the
    /// gamma product on display. Never brighter than the authored
    /// texture (both gamma factors ≤ 1 when the tint is), so fully lit
    /// beams cannot clip past their texel values.
    #[default]
    GammaSpace,
    /// Option C: gamma-encode only the lightmap
    /// (`pow(L, 1/2.2)` — what pre-encoding pages at upload would store),
    /// keep the linear base multiply. Brighter than `GammaSpace` in
    /// dark luxels, less faithful to the DX9 product.
    GammaLightmap,
}

impl LightingMode {
    /// Uniform code written to the GPU (`lighting_mode` in WGSL).
    fn code(self) -> u32 {
        match self {
            LightingMode::Linear => 0,
            LightingMode::GammaSpace => 1,
            LightingMode::GammaLightmap => 2,
        }
    }

    /// Parse a uniform/cvar code (`0`/`1`/`2`); `None` for anything else.
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(LightingMode::Linear),
            1 => Some(LightingMode::GammaSpace),
            2 => Some(LightingMode::GammaLightmap),
            _ => None,
        }
    }
}

/// Default [`LightingMode`] for both renderers: the Source DX9
/// gamma-space emulation above. M7 HDR/tonemap calibration can switch
/// modes at runtime via `set_lighting_mode` without recompiling.
pub const DEFAULT_LIGHTING_MODE: LightingMode = LightingMode::GammaSpace;

/// Upload-cache counters, exposed for tests and diagnostics.
///
/// `uploads` counts scene textures/pages actually written to the GPU
/// (one per successful `queue.write_texture` of scene data; the shared
/// 1x1 dummy lightmap created at renderer construction is not counted).
/// `cache_rebuilds` counts how often the scene signature changed and
/// the cache was rebuilt. `geometry_rebuilds` counts how often the
/// per-chunk GPU geometry was (re)built; it moves together with
/// `cache_rebuilds` because both are rebuilt by the one signature-
/// driven [`SceneCache`] rebuild. `geometry_uploads` counts GPU
/// geometry buffers created (one vertex buffer plus one index buffer
/// per drawable chunk per rebuild; skipped empty/out-of-bounds chunks
/// upload nothing). Identical consecutive renders leave all four
/// unchanged after the first.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub uploads: u64,
    pub cache_rebuilds: u64,
    pub geometry_rebuilds: u64,
    pub geometry_uploads: u64,
}

/// Neutral dark blue-grey clear colour (linear values written to the
/// `Rgba8UnormSrgb` target).
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.10,
    g: 0.12,
    b: 0.16,
    a: 1.0,
};

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Interleaved vertex shared by both pipelines: position (location 0),
/// uv (location 1), colour (location 2), lightmap uv (location 3), a
/// per-chunk 0/1 lightmap-enable flag (location 4, replicated per
/// vertex) and a per-chunk alpha-test threshold (location 5, replicated
/// per vertex; 0 = disabled). Flat chunks carry the uv/lm/alpha-test
/// attributes for layout compatibility only; the flat fragment shader
/// ignores them. A per-vertex attribute (not a uniform + per-draw bind
/// group) is cheapest here under wgpu 31: the value is baked into the
/// cached per-chunk vertex buffer at geometry-build time, the
/// threshold is constant per chunk, so interpolation is exact and no
/// extra bind group/buffer is needed.
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Vertex {
    position: [f32; 3],
    uv: [f32; 2],
    color: [f32; 3],
    lm_uv: [f32; 2],
    lm_enabled: f32,
    alpha_test: f32,
}

/// `std140`-style uniform block: a `mat4x4<f32>` plus the lightmap
/// overbright scale and lighting-mode code, padded to the WGSL uniform
/// struct size (80 bytes, 16-byte aligned). Column-major matrix,
/// matching both `glam::Mat4` and WGSL. Both shaders declare this same
/// block; the flat shader simply never reads the lightmap fields.
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Uniforms {
    // Flat column-major (`Mat4::to_cols_array`); identical memory layout to
    // the WGSL `mat4x4<f32>` declaration.
    view_proj: [f32; 16],
    lightmap_scale: f32,
    lighting_mode: u32,
    _pad: [f32; 2],
}

/// Offscreen renderer: renders a scene to an RGBA8 buffer. Used by tests and
/// by the windowed path.
pub struct Renderer {
    // Held so the instance (and its backends) outlives the device.
    #[allow(dead_code)]
    instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Target format pipelines were built for (headless: fixed).
    color_format: wgpu::TextureFormat,
    /// Pipelines built once per target format; never rebuilt per frame.
    pipelines: PipelineCache,
    /// Camera uniform buffer + bind group, created once; contents are
    /// refreshed per frame via `queue.write_buffer`.
    uniforms: UniformCache,
    sampler: wgpu::Sampler,
    lightmap_sampler: wgpu::Sampler,
    /// Cached scene texture/page/geometry uploads, keyed by signature.
    cache: SceneCache,
    lightmap_scale: f32,
    lighting_mode: LightingMode,
    /// `min(adapter, device)` limit for texture dimensions, so a request is
    /// rejected here with an error instead of a validation panic in wgpu.
    max_texture_dimension_2d: u32,
}

/// Validate a requested readback size without touching the GPU.
///
/// Returns `(bytes_per_row, total_bytes)` for the padded staging buffer.
/// `bytes_per_row` is `width * 4` rounded up to
/// [`wgpu::COPY_BYTES_PER_ROW_ALIGNMENT`] (256), as required for
/// `copy_texture_to_buffer`.
fn validate_dimensions(
    width: u32,
    height: u32,
    max_texture_dimension_2d: u32,
    max_buffer_size: u64,
) -> Result<(u32, u64), RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError::InvalidDimensions(format!(
            "{width}x{height}: dimensions must be non-zero"
        )));
    }
    if width > max_texture_dimension_2d || height > max_texture_dimension_2d {
        return Err(RenderError::InvalidDimensions(format!(
            "{width}x{height}: exceeds max texture dimension {max_texture_dimension_2d}"
        )));
    }
    let unpadded_row = u64::from(width) * 4;
    let alignment = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let padded_row = unpadded_row.div_ceil(alignment) * alignment;
    let total = padded_row.checked_mul(u64::from(height)).ok_or_else(|| {
        RenderError::InvalidDimensions(format!("{width}x{height}: size overflow"))
    })?;
    if total > max_buffer_size {
        return Err(RenderError::InvalidDimensions(format!(
            "{width}x{height}: readback of {total} bytes exceeds max buffer size {max_buffer_size}"
        )));
    }
    // `width <= max_texture_dimension_2d` (a `u32` device limit, 8192 by
    // default) keeps `padded_row` far inside `u32` range.
    let padded_row_u32 = u32::try_from(padded_row).map_err(|_| {
        RenderError::InvalidDimensions(format!("{width}x{height}: row size overflow"))
    })?;
    Ok((padded_row_u32, total))
}

/// The two M2 pipelines plus their bind group layouts.
struct BuiltPipelines {
    bind_group_layout: wgpu::BindGroupLayout,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    flat_pipeline: wgpu::RenderPipeline,
    textured_pipeline: wgpu::RenderPipeline,
}

/// Pipelines keyed by target format, built at most once per format.
/// Headless rendering always targets [`COLOR_FORMAT`] and the windowed
/// path always targets its surface format, so in practice each
/// renderer holds exactly one entry — but keying by format (rather
/// than storing two bare pipelines) keeps the "built once, reused
/// every frame" invariant explicit and makes a future format change
/// (e.g. surface reconfiguration) a cache lookup, not a rebuild.
#[derive(Default)]
struct PipelineCache {
    by_format: HashMap<wgpu::TextureFormat, BuiltPipelines>,
}

impl PipelineCache {
    /// Return the pipelines for `format`, building them on first use.
    fn get_or_build(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &BuiltPipelines {
        self.by_format
            .entry(format)
            .or_insert_with(|| build_pipelines(device, format))
    }

    /// Return the pipelines for `format` if already built.
    fn get(&self, format: wgpu::TextureFormat) -> Option<&BuiltPipelines> {
        self.by_format.get(&format)
    }
}

/// Build the flat and textured pipelines. Two pipelines (not one with a
/// uniform flag / dummy texture): the flat path keeps its M1 group-0-only
/// layout, the textured path adds group 1 (texture + sampler). Both share
/// the vertex layout and depth/primitive state below.
fn build_pipelines(device: &wgpu::Device, color_format: wgpu::TextureFormat) -> BuiltPipelines {
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine-render:uniforms-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            // Vertex reads view_proj; the textured fragment shader reads
            // lightmap_scale, so the shared block is visible to both.
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(size_of::<Uniforms>() as u64),
            },
            count: None,
        }],
    });

    // Group 1 (per textured draw, cached per texture/page pair): base
    // texture + repeat sampler, lightmap page + clamp sampler.
    let texture_bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:texture-layout"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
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
            ],
        });

    let flat_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:flat-pipeline-layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let textured_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:textured-pipeline-layout"),
        bind_group_layouts: &[Some(&bind_group_layout), Some(&texture_bind_group_layout)],
        immediate_size: 0,
    });

    let flat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:flat"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
    });
    let textured_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:textured"),
        source: wgpu::ShaderSource::Wgsl(include_str!("textured.wgsl").into()),
    });

    let flat_pipeline = make_pipeline(
        device,
        "engine-render:flat-pipeline",
        &flat_layout,
        &flat_shader,
        color_format,
    );
    let textured_pipeline = make_pipeline(
        device,
        "engine-render:textured-pipeline",
        &textured_layout,
        &textured_shader,
        color_format,
    );

    BuiltPipelines {
        bind_group_layout,
        texture_bind_group_layout,
        flat_pipeline,
        textured_pipeline,
    }
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &'static str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: size_of::<[f32; 3]>() as wgpu::BufferAddress,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: (size_of::<[f32; 3]>() + size_of::<[f32; 2]>()) as wgpu::BufferAddress,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: (size_of::<[f32; 3]>() + size_of::<[f32; 2]>() + size_of::<[f32; 3]>())
                    as wgpu::BufferAddress,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: (size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()) as wgpu::BufferAddress,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: (size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<f32>()) as wgpu::BufferAddress,
                shader_location: 5,
            },
        ],
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(vertex_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            // Source faces are wound CW from the visible side
            // (`docs/FORMATS.md` §3.2, `engine-world` emits the stored
            // surfedge order unflipped).
            front_face: wgpu::FrontFace::Cw,
            // No culling yet, so winding in hand-built test chunks cannot
            // accidentally cull the geometry under test.
            // TODO(M3): enable `CullMode::Back` once winding is verified
            // on retail maps; double-sided for now.
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            // wgpu 31: both depth fields are `Option`s.
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(color_format.into())],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Shared texture sampler: linear min/mag/mipmap, repeat addressing,
/// anisotropy 4 (wgpu clamps internally; all filters are linear, as
/// anisotropy > 1 requires).
fn make_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("engine-render:texture-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        lod_min_clamp: 0.0,
        lod_max_clamp: 32.0,
        compare: None,
        anisotropy_clamp: 4,
        border_color: None,
    })
}

/// Lightmap sampler: linear filtering, clamp-to-edge addressing (atlas
/// UVs are page-local and must never wrap into a neighbouring region).
/// Pages are mip-0 only, as with base textures in M2.
fn make_lightmap_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("engine-render:lightmap-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        lod_min_clamp: 0.0,
        lod_max_clamp: 32.0,
        compare: None,
        anisotropy_clamp: 1,
        border_color: None,
    })
}

/// Clamp a user-supplied lightmap scale into a sane range; non-finite
/// input (NaN/inf) falls back to [`DEFAULT_LIGHTMAP_SCALE`].
fn sanitize_lightmap_scale(scale: f32) -> f32 {
    if scale.is_finite() {
        scale.clamp(0.0, 16.0)
    } else {
        DEFAULT_LIGHTMAP_SCALE
    }
}

fn make_depth_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("engine-render:depth-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// CPU-side uniform contents for one frame.
fn uniforms_for(camera: &Camera, lightmap_scale: f32, lighting_mode: LightingMode) -> Uniforms {
    Uniforms {
        view_proj: camera.view_proj().to_cols_array(),
        lightmap_scale,
        lighting_mode: lighting_mode.code(),
        _pad: [0.0; 2],
    }
}

/// Camera uniform buffer + bind group, created once per renderer.
/// Per frame only the contents change: [`UniformCache::update`]
/// rewrites the small uniform block with `queue.write_buffer`
/// instead of recreating the buffer and bind group every frame.
struct UniformCache {
    #[allow(dead_code)]
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl UniformCache {
    fn new(device: &wgpu::Device, bind_group_layout: &wgpu::BindGroupLayout) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:uniforms"),
            size: size_of::<Uniforms>() as u64,
            // `COPY_DST` enables `queue.write_buffer` per-frame updates.
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-render:uniforms"),
            layout: bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self { buffer, bind_group }
    }

    /// Refresh the uniform contents for this frame (no recreation).
    fn update(
        &self,
        queue: &wgpu::Queue,
        camera: &Camera,
        lightmap_scale: f32,
        lighting_mode: LightingMode,
    ) {
        let uniforms = uniforms_for(camera, lightmap_scale, lighting_mode);
        queue.write_buffer(
            &self.buffer,
            0,
            bytemuck::cast_slice(std::slice::from_ref(&uniforms)),
        );
    }
}

/// One uploaded scene texture. The `Texture` is kept alongside its view
/// so both outlive the submission that samples it.
struct UploadedTexture {
    #[allow(dead_code)]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// Upload one base texture as `Rgba8UnormSrgb` (mip 0 only; the sampler's
/// LOD clamps to the single level, so hardware decodes sRGB→linear on
/// sample). Malformed entries (zero/oversized dimensions, pixel data
/// whose length is not exactly `width * height * 4`) upload as `None`,
/// and chunks referencing them fall back to the flat pipeline.
fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &TextureData,
) -> Option<UploadedTexture> {
    upload_rgba8(
        device,
        queue,
        tex.width,
        tex.height,
        &tex.rgba8,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        "engine-render:texture",
    )
}

/// Upload one lightmap page as `Rgba8Unorm` — linear, deliberately *not*
/// sRGB: hardware must not gamma-decode baked luxels (the shader applies
/// the overbright scale in linear space instead; `docs/RENDERER.md`
/// §5.5/§7.4). Malformed pages upload as `None` and chunks referencing
/// them take the white lightmap fallback.
fn upload_lightmap_page(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    page: &LightmapPage,
) -> Option<UploadedTexture> {
    upload_rgba8(
        device,
        queue,
        page.width,
        page.height,
        &page.rgba8,
        wgpu::TextureFormat::Rgba8Unorm,
        "engine-render:lightmap-page",
    )
}

#[allow(clippy::too_many_arguments)]
fn upload_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba8: &[u8],
    format: wgpu::TextureFormat,
    label: &'static str,
) -> Option<UploadedTexture> {
    let max_dimension = device.limits().max_texture_dimension_2d;
    if width == 0 || height == 0 || width > max_dimension || height > max_dimension {
        return None;
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if rgba8.len() != expected_len {
        return None;
    }

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    // `queue.write_texture` accepts tight rows, but pad to the 256-byte
    // copy alignment anyway so the layout is valid on every backend/call.
    let unpadded_row = width as usize * 4;
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    let padded_row = unpadded_row.div_ceil(alignment) * alignment;
    let mut padded: Vec<u8> = Vec::new();
    let data: &[u8] = if padded_row == unpadded_row {
        rgba8
    } else {
        padded.resize(padded_row * height as usize, 0);
        for row in 0..height as usize {
            let src = row * unpadded_row;
            let dst = row * padded_row;
            padded[dst..dst + unpadded_row].copy_from_slice(&rgba8[src..src + unpadded_row]);
        }
        &padded
    };
    let bytes_per_row = u32::try_from(padded_row).ok()?;

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Some(UploadedTexture { texture, view })
}

/// Per-draw texture bind group (group 1: base texture + repeat sampler,
/// lightmap page + clamp sampler). Created once per (texture, page)
/// pair by [`SceneCache`] and reused every frame thereafter.
fn make_texture_bind_group(
    device: &wgpu::Device,
    texture_bind_group_layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    lightmap_sampler: &wgpu::Sampler,
    base_view: &wgpu::TextureView,
    lightmap_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine-render:texture"),
        layout: texture_bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(base_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(lightmap_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(lightmap_sampler),
            },
        ],
    })
}

/// Cheap identity of everything the upload cache depends on: texture
/// names/dimensions/pixel lengths, lightmap page dimensions/pixel
/// lengths, and per-chunk routing/geometry shape (texture index,
/// lightmap page index, per-chunk `uv`/`lm_uv`/`positions`/`indices`
/// lengths, alpha-test threshold bits, flat colour bits). The chunk
/// count is the routing list's length (`SceneSignature::chunks`), so
/// adding/removing a chunk invalidates just as surely as changing a
/// per-chunk vertex/index count. Pixel/vertex *contents* are
/// deliberately not hashed: replacing a texture or a chunk's vertices
/// in place must change a length, dims, name, count or routing field
/// to invalidate, which is the producer contract the cache relies on
/// (hashing megabytes of pixels/vertices per frame would defeat the
/// cache's purpose). Colour/threshold *scalars* are included because
/// they are O(1) per chunk and are baked into cached vertex buffers.
/// Fields this renderer does not yet consume (`fog`/`sky` and the
/// translucent/water pass flags) are intentionally absent; they must
/// join this signature when M7 starts consuming them.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SceneSignature {
    textures: Vec<TextureIdentity>,
    lightmap_pages: Vec<PageIdentity>,
    /// One entry per chunk: its length is the chunk count.
    chunks: Vec<ChunkRouting>,
}

/// `(name, width, height, pixel length)` for one base texture.
type TextureIdentity = (String, u32, u32, usize);
/// `(width, height, pixel length)` for one lightmap page.
type PageIdentity = (u32, u32, usize);

/// Per-chunk cache identity: routing plus geometry *shape* (lengths
/// only) plus the baked per-vertex scalars. The alpha-test threshold
/// rides in per-vertex data, but including its sanitized bits keeps
/// the signature honest/conservative: an alpha-test-only change
/// rebuilds the cached geometry rather than relying on anything else.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ChunkRouting {
    texture: Option<u32>,
    lightmap_page: Option<u32>,
    uv_len: usize,
    lm_uv_len: usize,
    /// Vertex count (`positions.len()`; one interleaved vertex each).
    vertex_count: usize,
    /// Index count (`indices.len()`).
    index_count: usize,
    alpha_test_bits: Option<u32>,
    /// Flat colour bits, baked into vertex data for flat chunks.
    color_bits: [u32; 3],
}

fn scene_signature(scene: &RenderScene) -> SceneSignature {
    SceneSignature {
        textures: scene
            .textures
            .iter()
            .map(|tex| (tex.name.clone(), tex.width, tex.height, tex.rgba8.len()))
            .collect(),
        lightmap_pages: scene
            .lightmap_pages
            .iter()
            .map(|page| (page.width, page.height, page.rgba8.len()))
            .collect(),
        chunks: scene
            .chunks
            .iter()
            .map(|chunk| {
                let [red, green, blue] = chunk.color;
                ChunkRouting {
                    texture: chunk.texture,
                    lightmap_page: chunk.lightmap_page,
                    uv_len: chunk.uv.len(),
                    lm_uv_len: chunk.lm_uv.len(),
                    vertex_count: chunk.positions.len(),
                    index_count: chunk.indices.len(),
                    alpha_test_bits: chunk.alpha_test.map(|_| alpha_test_value(chunk).to_bits()),
                    color_bits: [red.to_bits(), green.to_bits(), blue.to_bits()],
                }
            })
            .collect(),
    }
}

/// Per-vertex alpha-test threshold for `chunk`: 0 (disabled) when the
/// chunk is opaque (`alpha_test = None`) or the value is non-finite;
/// otherwise the reference clamped to `[0, 1]` (sampled alpha is in
/// that range). A chunk-level scalar, so no per-vertex data array is
/// needed and missing/short producer data can never panic here.
fn alpha_test_value(chunk: &MeshChunk) -> f32 {
    match chunk.alpha_test {
        Some(reference) if reference.is_finite() => reference.clamp(0.0, 1.0),
        _ => 0.0,
    }
}

/// CPU mirror of the fragment discard (`textured.wgsl`), for tests:
/// discard when testing is enabled (threshold > 0) and the texel alpha
/// is below it.
#[cfg(test)]
fn alpha_discarded(alpha: f32, threshold: f32) -> bool {
    threshold > 0.0 && alpha < threshold
}

/// The lightmap page a chunk actually samples: `Some(index)` only when
/// the chunk carries lightmap UVs *and* names a page that uploaded
/// successfully. Everything else (no page, out-of-range page, malformed
/// page, empty `lm_uv`) takes the white fallback.
fn valid_lightmap_page(chunk: &MeshChunk, pages: &[Option<UploadedTexture>]) -> Option<usize> {
    if chunk.lm_uv.is_empty() {
        return None;
    }
    let index = chunk
        .lightmap_page
        .and_then(|page| usize::try_from(page).ok())?;
    if pages.get(index).is_some_and(Option::is_some) {
        Some(index)
    } else {
        None
    }
}

/// Per-chunk GPU geometry, built once per scene-signature rebuild and
/// reused every frame thereafter. `index_count` is the draw range
/// length, stored so the draw loop never re-derives it from CPU data.
struct ChunkBuffers {
    #[allow(dead_code)]
    vertex: wgpu::Buffer,
    #[allow(dead_code)]
    index: wgpu::Buffer,
    index_count: u32,
}

/// The `(texture index, lightmap page index)` bind-group key for a
/// chunk, or `None` when the chunk takes the flat pipeline (texture
/// index missing/out of range/failed to upload, or no bind group was
/// built for the pair). `page` is `None` exactly when the chunk must
/// sample the dummy white page (see [`valid_lightmap_page`]).
fn texture_key_for_chunk(
    chunk: &MeshChunk,
    textures: &[Option<UploadedTexture>],
    lightmap_pages: &[Option<UploadedTexture>],
    texture_bind_groups: &HashMap<(usize, Option<usize>), wgpu::BindGroup>,
) -> Option<(usize, Option<usize>)> {
    let texture_index = chunk
        .texture
        .and_then(|index| usize::try_from(index).ok())
        .filter(|&index| textures.get(index).is_some_and(Option::is_some))?;
    let page_index = valid_lightmap_page(chunk, lightmap_pages);
    // The cache prebuilds one bind group per used pair; a missing
    // entry cannot happen when called from the draw loop against the
    // matching cache, and is a flat fallback, never a panic.
    texture_bind_groups
        .get(&(texture_index, page_index))
        .map(|_| (texture_index, page_index))
}

/// Build the cached GPU geometry for one chunk, or `None` when the
/// chunk is not drawable (empty positions/indices, index count does
/// not fit `u32`, or any index out of bounds — a producer bug must
/// not become a GPU out-of-bounds read). Vertex contents are exactly
/// what the old per-frame rebuild produced: white tint for textured
/// chunks, debug colour otherwise, `lm_enabled` from page validity,
/// sanitized alpha-test threshold, missing uv/lm_uv entries as 0.
fn build_chunk_buffers(
    device: &wgpu::Device,
    chunk: &MeshChunk,
    textures: &[Option<UploadedTexture>],
    lightmap_pages: &[Option<UploadedTexture>],
    texture_bind_groups: &HashMap<(usize, Option<usize>), wgpu::BindGroup>,
) -> Option<ChunkBuffers> {
    if chunk.positions.is_empty() || chunk.indices.is_empty() {
        return None;
    }
    let index_count = u32::try_from(chunk.indices.len()).ok()?;
    if chunk
        .indices
        .iter()
        .any(|&i| i as usize >= chunk.positions.len())
    {
        return None;
    }

    let textured =
        texture_key_for_chunk(chunk, textures, lightmap_pages, texture_bind_groups).is_some();
    let color = if textured {
        [1.0, 1.0, 1.0]
    } else {
        chunk.color
    };
    let lm_enabled = if valid_lightmap_page(chunk, lightmap_pages).is_some() {
        1.0
    } else {
        0.0
    };
    let alpha_test = alpha_test_value(chunk);

    let vertices: Vec<Vertex> = chunk
        .positions
        .iter()
        .enumerate()
        .map(|(index, &position)| Vertex {
            position,
            uv: chunk.uv.get(index).copied().unwrap_or([0.0, 0.0]),
            color,
            lm_uv: chunk.lm_uv.get(index).copied().unwrap_or([0.0, 0.0]),
            lm_enabled,
            alpha_test,
        })
        .collect();
    let vertex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("engine-render:vertices"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("engine-render:indices"),
        contents: bytemuck::cast_slice(&chunk.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    Some(ChunkBuffers {
        vertex,
        index,
        index_count,
    })
}

/// Cached GPU uploads for one scene: base textures, lightmap pages,
/// one group-1 bind group per (texture, page) pair actually used by a
/// chunk, and one [`ChunkBuffers`] slot per chunk (parallel to
/// `scene.chunks`; `None` = not drawable). Rebuilt only when
/// [`scene_signature`] changes; see [`SceneCache::ensure`]. Shared by
/// both renderers (one instance each).
struct SceneCache {
    signature: Option<SceneSignature>,
    textures: Vec<Option<UploadedTexture>>,
    lightmap_pages: Vec<Option<UploadedTexture>>,
    /// Keyed by `(texture index, lightmap page index)`; `None` page =
    /// the dummy white page (sampled but ignored via `lm_enabled = 0`).
    texture_bind_groups: HashMap<(usize, Option<usize>), wgpu::BindGroup>,
    /// Per-chunk GPU geometry, parallel to the cached scene's chunks.
    geometry: Vec<Option<ChunkBuffers>>,
    dummy_lightmap: UploadedTexture,
    stats: CacheStats,
}

impl SceneCache {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        // 1x1 opaque white page, bound wherever a chunk has no usable
        // lightmap. Not counted in `stats.uploads` (not scene data).
        let dummy_lightmap = upload_rgba8(
            device,
            queue,
            1,
            1,
            &[255, 255, 255, 255],
            wgpu::TextureFormat::Rgba8Unorm,
            "engine-render:lightmap-dummy",
        )
        .expect("1x1 dummy lightmap must upload");
        Self {
            signature: None,
            textures: Vec::new(),
            lightmap_pages: Vec::new(),
            texture_bind_groups: HashMap::new(),
            geometry: Vec::new(),
            dummy_lightmap,
            stats: CacheStats::default(),
        }
    }

    /// Upload `scene`'s textures/pages, build their bind groups and
    /// per-chunk GPU geometry if the scene signature differs from the
    /// cached one; otherwise keep the existing GPU resources untouched
    /// (no uploads, no buffer/bind-group recreation).
    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        scene: &RenderScene,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture_bind_group_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        lightmap_sampler: &wgpu::Sampler,
    ) {
        let signature = scene_signature(scene);
        if self.signature.as_ref() == Some(&signature) {
            return;
        }
        self.signature = Some(signature);
        self.stats.cache_rebuilds += 1;
        self.stats.geometry_rebuilds += 1;

        let mut textures = Vec::with_capacity(scene.textures.len());
        for tex in &scene.textures {
            let uploaded = upload_texture(device, queue, tex);
            if uploaded.is_some() {
                self.stats.uploads += 1;
            }
            textures.push(uploaded);
        }
        self.textures = textures;

        let mut pages = Vec::with_capacity(scene.lightmap_pages.len());
        for page in &scene.lightmap_pages {
            let uploaded = upload_lightmap_page(device, queue, page);
            if uploaded.is_some() {
                self.stats.uploads += 1;
            }
            pages.push(uploaded);
        }
        self.lightmap_pages = pages;

        // One bind group per (texture, page) pair the chunks use.
        self.texture_bind_groups.clear();
        for chunk in &scene.chunks {
            let texture_index = chunk
                .texture
                .and_then(|index| usize::try_from(index).ok())
                .filter(|&index| self.textures.get(index).is_some_and(Option::is_some));
            let Some(texture_index) = texture_index else {
                continue;
            };
            let page_index = valid_lightmap_page(chunk, &self.lightmap_pages);
            let key = (texture_index, page_index);
            if self.texture_bind_groups.contains_key(&key) {
                continue;
            }
            let base_view = self.textures[texture_index]
                .as_ref()
                .expect("filtered above: textured index has an upload")
                .view
                .clone();
            let lightmap_view = match page_index {
                Some(page) => self.lightmap_pages[page]
                    .as_ref()
                    .expect("valid_lightmap_page: page has an upload")
                    .view
                    .clone(),
                None => self.dummy_lightmap.view.clone(),
            };
            let bind_group = make_texture_bind_group(
                device,
                texture_bind_group_layout,
                sampler,
                lightmap_sampler,
                &base_view,
                &lightmap_view,
            );
            self.texture_bind_groups.insert(key, bind_group);
        }

        // Per-chunk GPU geometry, built once per rebuild (after the
        // texture/page uploads it depends on for textured/colour and
        // lightmap-enabled baking) and reused every frame. One slot
        // per chunk, parallel to `scene.chunks`; `None` = skipped.
        let mut geometry = Vec::with_capacity(scene.chunks.len());
        for chunk in &scene.chunks {
            let buffers = build_chunk_buffers(
                device,
                chunk,
                &self.textures,
                &self.lightmap_pages,
                &self.texture_bind_groups,
            );
            if buffers.is_some() {
                // One vertex buffer + one index buffer per drawable chunk.
                self.stats.geometry_uploads += 2;
            }
            geometry.push(buffers);
        }
        self.geometry = geometry;
    }
}

/// Draw every chunk of `scene` into an already-begun render pass. Shared
/// by the headless and windowed paths so both present identical geometry.
///
/// All GPU resources come from caches built once per scene signature:
/// the camera bind group from `uniforms`, pipelines from `pipelines`,
/// and per-chunk vertex/index buffers (plus texture/page bind groups)
/// from `cache`. This function only binds and draws — it creates no
/// buffers or bind groups.
///
/// A chunk takes the textured pipeline only when its `texture` index is
/// in range, that texture uploaded successfully, and the cache built a
/// bind group for its (texture, page) pair; otherwise (index out of
/// range, empty `scene.textures`, malformed texture data) it takes the
/// flat pipeline with its debug colour. Textured chunks store a white
/// vertex colour, so the texture shows its true colours; the textured
/// fragment shader still multiplies by vertex colour.
///
/// Lightmaps: a chunk whose `lightmap_page` is in range, whose page
/// uploaded, and whose `lm_uv` is non-empty samples that page
/// (`lm_enabled = 1`, baked at geometry-build time); every other chunk
/// samples the dummy white page with `lm_enabled = 0`, i.e. a white
/// (1, 1, 1) light term. Flat chunks never sample a lightmap. Alpha
/// test: a textured chunk with `alpha_test = Some(r)` (r > 0 after
/// sanitizing) discards texels with `a < r` in the fragment shader;
/// opaque chunks carry 0 = disabled and flat chunks ignore the
/// attribute. Chunks whose cached geometry slot is `None` (empty or
/// out-of-bounds indices at build time) are skipped.
fn draw_chunks(
    pass: &mut wgpu::RenderPass<'_>,
    scene: &RenderScene,
    uniforms: &UniformCache,
    pipelines: &BuiltPipelines,
    cache: &SceneCache,
) {
    // `zip` pairs each chunk with its cached buffers; the lengths
    // match whenever `ensure` ran against this scene (both render
    // entry points guarantee that before drawing).
    for (chunk, buffers) in scene.chunks.iter().zip(cache.geometry.iter()) {
        let Some(buffers) = buffers else {
            continue;
        };

        // The cache prebuilt one bind group per (texture, page) pair; a
        // missing entry (cannot happen while the signature matches) is
        // a flat fallback, never a panic.
        let texture_bind_group = texture_key_for_chunk(
            chunk,
            &cache.textures,
            &cache.lightmap_pages,
            &cache.texture_bind_groups,
        )
        .and_then(|key| cache.texture_bind_groups.get(&key));

        pass.set_bind_group(0, &uniforms.bind_group, &[]);
        if let Some(bind_group) = texture_bind_group {
            pass.set_pipeline(&pipelines.textured_pipeline);
            pass.set_bind_group(1, bind_group, &[]);
        } else {
            pass.set_pipeline(&pipelines.flat_pipeline);
        }
        pass.set_vertex_buffer(0, buffers.vertex.slice(..));
        pass.set_index_buffer(buffers.index.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..buffers.index_count, 0, 0..1);
    }
}

impl Renderer {
    pub fn new_headless() -> Result<Self, RenderError> {
        // `WGPU_BACKEND` (comma list: vulkan/dx12/metal/gl/…) overrides the
        // default of all backends when set.
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = wgpu::Backends::all().with_env();
        let instance = wgpu::Instance::new(instance_desc);

        let adapter_options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        };
        let adapter = pollster::block_on(instance.request_adapter(&adapter_options))
            .map_err(|_| RenderError::NoAdapter)?;
        let adapter_max_texture_dimension_2d = adapter.limits().max_texture_dimension_2d;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("engine-render headless"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .map_err(|e| RenderError::Device(format!("{e:?}")))?;

        let max_texture_dimension_2d =
            adapter_max_texture_dimension_2d.min(device.limits().max_texture_dimension_2d);

        // Pipelines built once for the headless target format and
        // cached for the renderer's lifetime (never per frame).
        let mut pipelines = PipelineCache::default();
        let uniform_layout = pipelines
            .get_or_build(&device, COLOR_FORMAT)
            .bind_group_layout
            .clone();
        let uniforms = UniformCache::new(&device, &uniform_layout);
        let sampler = make_sampler(&device);
        let lightmap_sampler = make_lightmap_sampler(&device);
        let cache = SceneCache::new(&device, &queue);

        Ok(Self {
            instance,
            device,
            queue,
            color_format: COLOR_FORMAT,
            pipelines,
            uniforms,
            sampler,
            lightmap_sampler,
            cache,
            lightmap_scale: DEFAULT_LIGHTMAP_SCALE,
            lighting_mode: DEFAULT_LIGHTING_MODE,
            max_texture_dimension_2d,
        })
    }

    /// Current lightmap overbright scale (see [`DEFAULT_LIGHTMAP_SCALE`]).
    pub fn lightmap_scale(&self) -> f32 {
        self.lightmap_scale
    }

    /// Set the lightmap overbright scale applied to sampled lightmap
    /// texels of lightmapped chunks. Non-finite values reset to the
    /// default; finite values clamp to `0.0..=16.0`. Chunks without a
    /// usable lightmap are unaffected (white light term, no scaling).
    pub fn set_lightmap_scale(&mut self, scale: f32) {
        self.lightmap_scale = sanitize_lightmap_scale(scale);
    }

    /// Current lightmap colour-curve mode (see [`LightingMode`]).
    pub fn lighting_mode(&self) -> LightingMode {
        self.lighting_mode
    }

    /// Set the lightmap colour-curve mode for subsequent renders.
    /// Uniform-only change: no texture/page re-upload is triggered.
    pub fn set_lighting_mode(&mut self, mode: LightingMode) {
        self.lighting_mode = mode;
    }

    /// Upload-cache counters (see [`CacheStats`]).
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats
    }

    /// Number of scene textures/pages uploaded to the GPU so far.
    pub fn uploads(&self) -> u64 {
        self.cache.stats.uploads
    }

    /// Number of scene-signature changes that rebuilt the upload cache.
    pub fn cache_rebuilds(&self) -> u64 {
        self.cache.stats.cache_rebuilds
    }

    /// Number of times per-chunk GPU geometry was (re)built.
    pub fn geometry_rebuilds(&self) -> u64 {
        self.cache.stats.geometry_rebuilds
    }

    /// Number of GPU geometry buffers created (vertex + index per
    /// drawable chunk per rebuild; see [`CacheStats`]).
    pub fn geometry_uploads(&self) -> u64 {
        self.cache.stats.geometry_uploads
    }

    /// Rebuild the upload cache (textures, pages, bind groups and
    /// per-chunk geometry) iff `scene`'s signature changed.
    fn ensure_scene_cache(&mut self, scene: &RenderScene) {
        let device = self.device.clone();
        let queue = self.queue.clone();
        // Pipelines (and thus this layout) are built once per target
        // format in the constructor; this is a cache lookup + handle
        // clone, never a per-frame rebuild.
        let layout = self
            .pipelines
            .get(self.color_format)
            .expect("pipelines for the target format are built at construction")
            .texture_bind_group_layout
            .clone();
        let sampler = self.sampler.clone();
        let lightmap_sampler = self.lightmap_sampler.clone();
        self.cache
            .ensure(scene, &device, &queue, &layout, &sampler, &lightmap_sampler);
    }

    /// Render `scene` at `width`x`height` and return tightly packed RGBA8.
    pub fn render_rgba(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, RenderError> {
        let (padded_row_bytes, padded_total) = validate_dimensions(
            width,
            height,
            self.max_texture_dimension_2d,
            self.device.limits().max_buffer_size,
        )?;

        let color_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine-render:color-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_texture = make_depth_texture(&self.device, width, height);
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Upload textures/pages/geometry only when the scene signature
        // changed; the cache (and its GPU resources) outlives this call.
        self.ensure_scene_cache(scene);
        // Refresh only the uniform contents; buffer/bind group cached.
        self.uniforms
            .update(&self.queue, camera, self.lightmap_scale, self.lighting_mode);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("engine-render:encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("engine-render:main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            let built_pipelines = self
                .pipelines
                .get(self.color_format)
                .expect("pipelines for the target format are built at construction");
            draw_chunks(
                &mut pass,
                scene,
                &self.uniforms,
                built_pipelines,
                &self.cache,
            );
        }

        let readback_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:readback"),
            size: padded_total,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row_bytes),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let _submission_index = self.queue.submit(std::iter::once(encoder.finish()));

        // wgpu 31 readback is callback-based: `map_async` takes a
        // `FnOnce(Result<…, BufferAsyncError>)`, and `Device::poll` drives
        // the callback. Wait for the submission first, then keep polling
        // briefly in case the map callback lands on a later poll.
        let (sender, receiver) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::Readback(format!("poll failed: {e:?}")))?;

        let deadline = Instant::now() + Duration::from_secs(10);
        let map_result = loop {
            match receiver.recv_timeout(Duration::from_millis(10)) {
                Ok(result) => break result,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if Instant::now() >= deadline {
                        return Err(RenderError::Readback(
                            "timed out waiting for buffer map".to_string(),
                        ));
                    }
                    let _ = self.device.poll(wgpu::PollType::Poll);
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(RenderError::Readback(
                        "map callback was dropped".to_string(),
                    ));
                }
            }
        };
        map_result.map_err(|e| RenderError::Readback(format!("map failed: {e:?}")))?;

        let unpadded_row_bytes = width as usize * 4;
        let mut output = Vec::with_capacity(unpadded_row_bytes * height as usize);
        {
            let data = readback_buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|e| RenderError::Readback(format!("mapped range failed: {e:?}")))?;
            for row in 0..height as usize {
                let row_start = row * padded_row_bytes as usize;
                output.extend_from_slice(&data[row_start..row_start + unpadded_row_bytes]);
            }
        }
        readback_buffer.unmap();

        Ok(output)
    }
}

/// Windowed renderer: presents the same flat/textured pipelines to a
/// winit window surface, with no readback. `app` owns the event loop;
/// this type owns the instance, surface, device and queue.
pub struct WindowRenderer {
    // Held so the instance (and its backends) outlives the device/surface.
    #[allow(dead_code)]
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Surface format pipelines were built for (fixed at construction).
    color_format: wgpu::TextureFormat,
    /// Pipelines built once per target format; never rebuilt per frame.
    pipelines: PipelineCache,
    /// Camera uniform buffer + bind group, created once; contents are
    /// refreshed per frame via `queue.write_buffer`.
    uniforms: UniformCache,
    sampler: wgpu::Sampler,
    lightmap_sampler: wgpu::Sampler,
    cache: SceneCache,
    lightmap_scale: f32,
    lighting_mode: LightingMode,
    config: wgpu::SurfaceConfiguration,
    depth_texture: Option<wgpu::Texture>,
}

impl WindowRenderer {
    /// Create a surface renderer for `window`.
    ///
    /// The initial swap-chain size comes from `window.inner_size()`
    /// (clamped to at least 1x1); call [`Self::resize`] on every winit
    /// `Resized` event afterwards.
    pub fn new(window: std::sync::Arc<winit::window::Window>) -> Result<Self, RenderError> {
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = wgpu::Backends::all().with_env();
        let instance = wgpu::Instance::new(instance_desc);

        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| RenderError::Surface(format!("create_surface failed: {e}")))?;

        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let adapter_options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        };
        let adapter = pollster::block_on(instance.request_adapter(&adapter_options))
            .map_err(|_| RenderError::NoAdapter)?;

        let caps = surface.get_capabilities(&adapter);
        // Prefer an sRGB format (wgpu 31: `has_srgb_suffix()`); fall back
        // to the surface's first choice.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.has_srgb_suffix())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| {
                RenderError::Surface(
                    "surface reports no supported formats for this adapter".to_string(),
                )
            })?;
        // Fifo (vsync) is the only guaranteed present mode; use it when
        // the surface offers it.
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            *caps.present_modes.first().ok_or_else(|| {
                RenderError::Surface(
                    "surface reports no supported present modes for this adapter".to_string(),
                )
            })?
        };
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("engine-render windowed"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .map_err(|e| RenderError::Device(format!("{e:?}")))?;

        surface.configure(&device, &config);

        // Pipelines built once for the surface format (which may
        // differ from the headless format) and cached thereafter.
        let mut pipelines = PipelineCache::default();
        let uniform_layout = pipelines
            .get_or_build(&device, format)
            .bind_group_layout
            .clone();
        let uniforms = UniformCache::new(&device, &uniform_layout);
        let sampler = make_sampler(&device);
        let lightmap_sampler = make_lightmap_sampler(&device);
        let cache = SceneCache::new(&device, &queue);
        let depth_texture = make_depth_texture(&device, width, height);

        Ok(Self {
            instance,
            surface,
            device,
            queue,
            color_format: format,
            pipelines,
            uniforms,
            sampler,
            lightmap_sampler,
            cache,
            lightmap_scale: DEFAULT_LIGHTMAP_SCALE,
            lighting_mode: DEFAULT_LIGHTING_MODE,
            config,
            depth_texture: Some(depth_texture),
        })
    }

    /// Current lightmap overbright scale (see [`DEFAULT_LIGHTMAP_SCALE`]).
    pub fn lightmap_scale(&self) -> f32 {
        self.lightmap_scale
    }

    /// Set the lightmap overbright scale; see [`Renderer::set_lightmap_scale`].
    pub fn set_lightmap_scale(&mut self, scale: f32) {
        self.lightmap_scale = sanitize_lightmap_scale(scale);
    }

    /// Current lightmap colour-curve mode (see [`LightingMode`]).
    pub fn lighting_mode(&self) -> LightingMode {
        self.lighting_mode
    }

    /// Set the lightmap colour-curve mode; see [`Renderer::set_lighting_mode`].
    pub fn set_lighting_mode(&mut self, mode: LightingMode) {
        self.lighting_mode = mode;
    }

    /// Upload-cache counters (see [`CacheStats`]).
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats
    }

    /// Number of scene textures/pages uploaded to the GPU so far.
    pub fn uploads(&self) -> u64 {
        self.cache.stats.uploads
    }

    /// Number of scene-signature changes that rebuilt the upload cache.
    pub fn cache_rebuilds(&self) -> u64 {
        self.cache.stats.cache_rebuilds
    }

    /// Number of times per-chunk GPU geometry was (re)built.
    pub fn geometry_rebuilds(&self) -> u64 {
        self.cache.stats.geometry_rebuilds
    }

    /// Number of GPU geometry buffers created (vertex + index per
    /// drawable chunk per rebuild; see [`CacheStats`]).
    pub fn geometry_uploads(&self) -> u64 {
        self.cache.stats.geometry_uploads
    }

    /// Rebuild the upload cache (textures, pages, bind groups and
    /// per-chunk geometry) iff `scene`'s signature changed.
    fn ensure_scene_cache(&mut self, scene: &RenderScene) {
        let device = self.device.clone();
        let queue = self.queue.clone();
        // Pipelines (and thus this layout) are built once per target
        // format in the constructor; this is a cache lookup + handle
        // clone, never a per-frame rebuild.
        let layout = self
            .pipelines
            .get(self.color_format)
            .expect("pipelines for the target format are built at construction")
            .texture_bind_group_layout
            .clone();
        let sampler = self.sampler.clone();
        let lightmap_sampler = self.lightmap_sampler.clone();
        self.cache
            .ensure(scene, &device, &queue, &layout, &sampler, &lightmap_sampler);
    }

    /// Current swap-chain size `(width, height)`.
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Reconfigure the surface (and recreate the depth texture) for a new
    /// window size. Zero-sized requests (e.g. a minimised window) are
    /// ignored.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if width == self.config.width
            && height == self.config.height
            && self.depth_texture.is_some()
        {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_texture = Some(make_depth_texture(&self.device, width, height));
    }

    fn ensure_depth_texture(&mut self) {
        let stale = match &self.depth_texture {
            Some(tex) => {
                let s = tex.size();
                s.width != self.config.width || s.height != self.config.height
            }
            None => true,
        };
        if stale {
            self.depth_texture = Some(make_depth_texture(
                &self.device,
                self.config.width.max(1),
                self.config.height.max(1),
            ));
        }
    }

    /// Render `scene` from `camera` into the next surface texture and
    /// present it. Does not read back.
    ///
    /// `Lost`/`Outdated` surfaces are reconfigured once and the acquire
    /// retried once. `Timeout`/`Occluded` (minimised window) skip the
    /// frame and return `Ok(())`.
    pub fn render(&mut self, scene: &RenderScene, camera: &Camera) -> Result<(), RenderError> {
        if self.config.width == 0 || self.config.height == 0 {
            return Err(RenderError::InvalidDimensions(format!(
                "{}x{}: surface is not configured with a non-zero size",
                self.config.width, self.config.height
            )));
        }
        self.ensure_depth_texture();

        // wgpu 31: `get_current_texture` returns `CurrentSurfaceTexture`,
        // not `Result<SurfaceTexture, SurfaceError>`.
        let (frame, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                // Reconfigure once and retry the acquire once.
                self.surface.configure(&self.device, &self.config);
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
                    wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
                    wgpu::CurrentSurfaceTexture::Timeout
                    | wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
                    other => {
                        return Err(RenderError::Surface(format!(
                            "surface acquire failed after reconfigure: {other:?}"
                        )));
                    }
                }
            }
            other => {
                return Err(RenderError::Surface(format!(
                    "surface acquire failed: {other:?}"
                )));
            }
        };

        let color_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        // `ensure_depth_texture` above guarantees this exists; a missing
        // texture here is a surface-size mismatch, reported not panicked.
        let depth_texture = self.depth_texture.as_ref().ok_or_else(|| {
            RenderError::Surface("depth texture missing after resize handling".to_string())
        })?;
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Upload textures/pages/geometry only when the scene signature
        // changed; the cache (and its GPU resources) outlives this call.
        self.ensure_scene_cache(scene);
        // Refresh only the uniform contents; buffer/bind group cached.
        self.uniforms
            .update(&self.queue, camera, self.lightmap_scale, self.lighting_mode);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("engine-render:encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("engine-render:main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            let built_pipelines = self
                .pipelines
                .get(self.color_format)
                .expect("pipelines for the target format are built at construction");
            draw_chunks(
                &mut pass,
                scene,
                &self.uniforms,
                built_pipelines,
                &self.cache,
            );
        }

        let _submission_index = self.queue.submit(std::iter::once(encoder.finish()));
        // wgpu 31: presenting is `Queue::present(SurfaceTexture)`.
        self.queue.present(frame);

        if suboptimal {
            // The texture rendered was slightly off-spec; reconfigure so
            // the next acquire matches the window exactly.
            self.surface.configure(&self.device, &self.config);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::scene::{Camera, LightmapPage, MeshChunk, RenderScene, TextureData};
    use glam::Vec3;

    const SIZE: u32 = 64;

    /// GPU-less CI has no adapter: skip (pass) instead of failing.
    fn try_renderer() -> Option<Renderer> {
        match Renderer::new_headless() {
            Ok(renderer) => Some(renderer),
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                None
            }
            Err(e) => panic!("renderer creation failed unexpectedly: {e:?}"),
        }
    }

    fn test_camera(forward: Vec3) -> Camera {
        Camera {
            eye: Vec3::ZERO,
            forward,
            up: Vec3::Z,
            fov_y_deg: 60.0,
            aspect: 1.0,
            znear: 0.1,
            zfar: 1000.0,
        }
    }

    fn camera_looking_plus_x() -> Camera {
        test_camera(Vec3::X)
    }

    /// Triangle in the plane `x = distance`, centred on the +X axis.
    /// `half` scales it so it covers the screen centre (and only the
    /// centre) from a camera at the origin looking down +X.
    fn triangle_at(distance: f32, half: f32, color: [f32; 3]) -> MeshChunk {
        MeshChunk {
            positions: vec![
                [distance, -half, -half * 0.66],
                [distance, half, -half * 0.66],
                [distance, 0.0, half],
            ],
            indices: vec![0, 1, 2],
            color,
            ..Default::default()
        }
    }

    /// Axis-aligned quad in the plane `x = distance`, centred on +X.
    /// Vertex order: 0 = screen bottom-right, 1 = bottom-left,
    /// 2 = top-left, 3 = top-right for [`camera_looking_plus_x`]
    /// (world +Y maps to screen-left, +Z to screen-up). UVs assign
    /// texture row 0 (v = 0/1 texel row) to the top edge and column 0
    /// (u = 0) to world -Y (screen-right): bottom-right (0,1),
    /// bottom-left (1,1), top-left (1,0), top-right (0,0).
    fn quad_at(
        distance: f32,
        half: f32,
        color: [f32; 3],
        uv: Vec<[f32; 2]>,
        texture: Option<u32>,
    ) -> MeshChunk {
        MeshChunk {
            positions: vec![
                [distance, -half, -half],
                [distance, half, -half],
                [distance, half, half],
                [distance, -half, half],
            ],
            uv,
            indices: vec![0, 1, 2, 0, 2, 3],
            color,
            texture,
            ..Default::default()
        }
    }

    fn quad_uvs() -> Vec<[f32; 2]> {
        vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
    }

    /// 2x2 texture, rows top-to-bottom as uploaded:
    /// row 0 = red, green; row 1 = blue, white.
    fn texture_2x2() -> TextureData {
        TextureData {
            name: "test-2x2".to_string(),
            width: 2,
            height: 2,
            rgba8: vec![
                255, 0, 0, 255, 0, 255, 0, 255, //
                0, 0, 255, 255, 255, 255, 255, 255,
            ],
        }
    }

    /// 1x1 solid-grey base texture.
    fn solid_texture(name: &str, value: u8) -> TextureData {
        TextureData {
            name: name.to_string(),
            width: 1,
            height: 1,
            rgba8: vec![value, value, value, 255],
        }
    }

    /// 1x1 solid-grey lightmap page (linear bytes; alpha unused).
    fn solid_lightmap_page(value: u8) -> LightmapPage {
        LightmapPage {
            width: 1,
            height: 1,
            rgba8: vec![value, value, value, 255],
        }
    }

    /// Textured quad (texture 0, white base tint) with configurable
    /// lightmap routing. LM UVs sit at the page centre so any page size
    /// samples the intended texel(s).
    fn lightmapped_quad(lightmap_page: Option<u32>, with_lm_uv: bool) -> MeshChunk {
        let mut chunk = quad_at(10.0, 5.0, [1.0, 0.0, 0.0], quad_uvs(), Some(0));
        chunk.lightmap_page = lightmap_page;
        if with_lm_uv {
            chunk.lm_uv = vec![[0.5, 0.5]; 4];
        }
        chunk
    }

    /// sRGB byte back to linear intensity (for brightness-ratio checks
    /// that must hold in linear space, not in encoded bytes).
    fn srgb_to_linear(byte: u8) -> f32 {
        let c = f32::from(byte) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }

    /// Mean linear intensity of the centre pixel's RGB channels.
    fn centre_linear(image: &[u8]) -> f32 {
        let px = center(image);
        (srgb_to_linear(px[0]) + srgb_to_linear(px[1]) + srgb_to_linear(px[2])) / 3.0
    }

    fn assert_dominant(pixel: [u8; 4], channel: usize, label: &str) {
        for other in 0..3 {
            if other == channel {
                assert!(
                    pixel[other] > 180,
                    "{label}: dominant channel {channel} should be >180, got {pixel:?}"
                );
            } else {
                assert!(
                    pixel[other] < 80,
                    "{label}: channel {other} should be <80, got {pixel:?}"
                );
            }
        }
    }

    fn pixel(image: &[u8], x: u32, y: u32) -> [u8; 4] {
        let offset = ((y * SIZE + x) * 4) as usize;
        [
            image[offset],
            image[offset + 1],
            image[offset + 2],
            image[offset + 3],
        ]
    }

    fn center(image: &[u8]) -> [u8; 4] {
        pixel(image, SIZE / 2, SIZE / 2)
    }

    #[test]
    fn dimension_validation_rejects_zero_and_absurd_sizes() {
        // Pure-CPU validation: runnable even without a GPU.
        assert!(validate_dimensions(0, 10, 8192, u64::MAX).is_err());
        assert!(validate_dimensions(10, 0, 8192, u64::MAX).is_err());
        assert!(validate_dimensions(8193, 10, 8192, u64::MAX).is_err());
        assert!(validate_dimensions(10, 8193, 8192, u64::MAX).is_err());
        assert!(validate_dimensions(10, 10, 8192, 1).is_err());

        let (row, total) = validate_dimensions(10, 3, 8192, u64::MAX).expect("valid size");
        assert_eq!(row, 256, "40 unpadded bytes must pad to one 256-byte row");
        assert_eq!(total, 256 * 3);

        let (row, total) = validate_dimensions(64, 2, 8192, u64::MAX).expect("valid size");
        assert_eq!(row, 256, "64*4 = 256 is already aligned");
        assert_eq!(total, 512);
    }

    #[test]
    fn invalid_dimensions_return_error_instead_of_panicking() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene::default();
        let camera = camera_looking_plus_x();
        assert!(renderer.render_rgba(&scene, &camera, 0, SIZE).is_err());
        assert!(renderer.render_rgba(&scene, &camera, SIZE, 0).is_err());
    }

    #[test]
    fn triangle_covers_centre_but_not_corners() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene {
            chunks: vec![triangle_at(10.0, 3.0, [1.0, 0.0, 0.0])],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        assert_eq!(image.len(), (SIZE * SIZE * 4) as usize);

        let background = pixel(&image, 0, 0);
        let centre = center(&image);
        assert_ne!(centre, background, "centre pixel must be drawn");
        assert!(
            centre[0] > 180 && centre[1] < 80 && centre[2] < 80,
            "centre should be (near-)pure red, got {centre:?}"
        );
        for &(x, y) in &[(0, 0), (SIZE - 1, 0), (0, SIZE - 1), (SIZE - 1, SIZE - 1)] {
            assert_eq!(
                pixel(&image, x, y),
                background,
                "corner ({x},{y}) should stay at the clear colour"
            );
        }
    }

    #[test]
    fn nearer_triangle_wins_depth_test() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Draw the near (red) triangle *first*: a painter's algorithm would
        // let the far (blue) one overwrite it, so red at the centre can
        // only come from a working Less depth test.
        let scene = RenderScene {
            chunks: vec![
                triangle_at(5.0, 3.0, [1.0, 0.0, 0.0]),
                triangle_at(10.0, 6.0, [0.0, 0.0, 1.0]),
            ],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[0] > 180 && centre[2] < 80,
            "near red triangle should win over far blue one, centre = {centre:?}"
        );
    }

    #[test]
    fn empty_scene_is_uniform_clear_colour() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let image = renderer
            .render_rgba(
                &RenderScene::default(),
                &camera_looking_plus_x(),
                SIZE,
                SIZE,
            )
            .expect("render should succeed");
        assert_eq!(image.len(), (SIZE * SIZE * 4) as usize);
        let expected = pixel(&image, 0, 0);
        assert_eq!(expected[3], 255, "clear colour alpha must be opaque");
        for y in 0..SIZE {
            for x in 0..SIZE {
                assert_eq!(pixel(&image, x, y), expected, "pixel ({x},{y}) differs");
            }
        }
    }

    #[test]
    fn camera_looking_down_plus_x_sees_plus_x_triangle() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Same centred triangle on both axes: green toward +X, blue toward
        // -X. The view-projection must pick the one in front of the camera.
        let plus_x = triangle_at(10.0, 3.0, [0.0, 1.0, 0.0]);
        let mut minus_x = triangle_at(10.0, 3.0, [0.0, 0.0, 1.0]);
        for position in &mut minus_x.positions {
            position[0] = -position[0];
        }
        let scene = RenderScene {
            chunks: vec![plus_x, minus_x],
            ..Default::default()
        };

        let image = renderer
            .render_rgba(&scene, &test_camera(Vec3::X), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[1] > 180 && centre[2] < 80,
            "looking down +X should show the green +X triangle, centre = {centre:?}"
        );

        // Flipping the camera must flip the result on the same renderer.
        let image = renderer
            .render_rgba(&scene, &test_camera(Vec3::NEG_X), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[2] > 180 && centre[1] < 80,
            "looking down -X should show the blue -X triangle, centre = {centre:?}"
        );
    }

    #[test]
    fn textured_2x2_quad_shows_four_quadrant_colours() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Texture rows: [red, green] / [blue, white]. With `quad_at`'s
        // UVs and the +X camera (world +Y = screen-left, +Z = up):
        // top-left = green, top-right = red, bottom-left = white,
        // bottom-right = blue. The chunk colour is deliberately not
        // white: textured chunks must tint white, not the debug colour.
        let scene = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0))],
            textures: vec![texture_2x2()],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");

        // Sample at the texel centres, not the image quarters: with a
        // 2x2 texture and linear filtering only the texel centres
        // (u/v = 0.25 / 0.75) are pure colours. Half = 5 at distance 10
        // with a 60-degree fov spans NDC +/-0.866, so the texel centres
        // land at NDC +/-0.433, i.e. pixels ~18 and ~46 of 64.
        let quarter_lo = 18;
        let quarter_hi = 46;
        assert_dominant(
            pixel(&image, quarter_lo, quarter_lo),
            1,
            "top-left should be green",
        );
        let px = pixel(&image, quarter_hi, quarter_lo);
        assert!(
            px[0] > 180 && px[1] < 80 && px[2] < 80,
            "top-right should be (near-)pure red, got {px:?}"
        );
        let px = pixel(&image, quarter_lo, quarter_hi);
        assert!(
            px[0] > 180 && px[1] > 180 && px[2] > 180,
            "bottom-left should be white, got {px:?}"
        );
        let px = pixel(&image, quarter_hi, quarter_hi);
        assert!(
            px[2] > 180 && px[0] < 80 && px[1] < 80,
            "bottom-right should be blue, got {px:?}"
        );
    }

    #[test]
    fn grey_texture_roundtrips_through_srgb() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // 50% grey in an `Rgba8UnormSrgb` texture sampled into an sRGB
        // target must come back ~128, not crushed dark (double gamma)
        // or washed out.
        let grey = TextureData {
            name: "test-grey".to_string(),
            width: 1,
            height: 1,
            rgba8: vec![128, 128, 128, 255],
        };
        let scene = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [1.0, 0.0, 0.0], quad_uvs(), Some(0))],
            textures: vec![grey],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        for &(x, y) in &[
            (SIZE / 2, SIZE / 2),
            (SIZE / 4, SIZE / 4),
            (3 * SIZE / 4, SIZE / 4),
            (SIZE / 4, 3 * SIZE / 4),
            (3 * SIZE / 4, 3 * SIZE / 4),
        ] {
            let px = pixel(&image, x, y);
            for (channel, value) in px.iter().enumerate().take(3) {
                assert!(
                    (100..=160).contains(value),
                    "50% grey texel at ({x},{y}) channel {channel} = {value}, want ~128"
                );
            }
        }
    }

    #[test]
    fn missing_texture_index_falls_back_to_flat_colour() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Out-of-range index with no scene textures at all.
        let mut chunk = triangle_at(10.0, 3.0, [1.0, 0.0, 0.0]);
        chunk.texture = Some(99);
        let scene = RenderScene {
            chunks: vec![chunk],
            textures: Vec::new(),
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[0] > 180 && centre[1] < 80 && centre[2] < 80,
            "out-of-range texture index should fall back to flat red, got {centre:?}"
        );

        // Out-of-range index with a present (valid) texture list.
        let mut chunk = triangle_at(10.0, 3.0, [0.0, 1.0, 0.0]);
        chunk.texture = Some(7);
        let scene = RenderScene {
            chunks: vec![chunk],
            textures: vec![texture_2x2()],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[1] > 180 && centre[0] < 80 && centre[2] < 80,
            "out-of-range texture index (textures present) should be flat green, got {centre:?}"
        );

        // Malformed texture data (short pixel buffer) also falls back.
        let mut chunk = triangle_at(10.0, 3.0, [0.0, 0.0, 1.0]);
        chunk.texture = Some(0);
        let scene = RenderScene {
            chunks: vec![chunk],
            textures: vec![TextureData {
                name: "test-malformed".to_string(),
                width: 2,
                height: 2,
                rgba8: vec![255, 0, 0],
            }],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[2] > 180 && centre[0] < 80,
            "malformed texture should fall back to flat blue, got {centre:?}"
        );
    }

    #[test]
    fn uv_length_mismatch_does_not_panic_and_renders() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Short uv (2 entries for 4 positions) on a textured quad: a
        // 1x1 solid-red texture makes the result independent of which
        // missing entries were zero-filled.
        let red = TextureData {
            name: "test-red".to_string(),
            width: 1,
            height: 1,
            rgba8: vec![255, 0, 0, 255],
        };
        let scene = RenderScene {
            chunks: vec![quad_at(
                10.0,
                5.0,
                [0.0, 1.0, 0.0],
                vec![[0.0, 0.0], [1.0, 0.0]],
                Some(0),
            )],
            textures: vec![red],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("short uv render should succeed");
        let centre = center(&image);
        assert!(
            centre[0] > 180 && centre[1] < 80,
            "short-uv textured quad should still render (red), got {centre:?}"
        );

        // Oversized uv (5 entries for 3 positions) on a flat triangle.
        let mut chunk = triangle_at(10.0, 3.0, [0.0, 1.0, 0.0]);
        chunk.uv = vec![[0.0, 0.0]; 5];
        let scene = RenderScene {
            chunks: vec![chunk],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("oversized uv render should succeed");
        let centre = center(&image);
        assert!(
            centre[1] > 180 && centre[0] < 80,
            "oversized-uv flat triangle should still render (green), got {centre:?}"
        );
    }

    #[test]
    fn scene_signature_tracks_lengths_counts_and_routing() {
        // Pure-CPU: runnable even without a GPU.
        let scene = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("test-sig", 128)],
            lightmap_pages: vec![solid_lightmap_page(255)],
            ..Default::default()
        };
        let signature = scene_signature(&scene);
        assert_eq!(signature, scene_signature(&scene.clone()));

        // Texture pixel-length change (the cache test's mutation).
        let mut mutated = scene.clone();
        mutated.textures[0].rgba8.pop();
        assert_ne!(signature, scene_signature(&mutated));

        // Lightmap page-count change. Pixel *contents* at equal length
        // are intentionally not part of the identity (see signature doc).
        let mut mutated = scene.clone();
        mutated.lightmap_pages.push(solid_lightmap_page(0));
        assert_ne!(signature, scene_signature(&mutated));

        // Chunk lightmap routing change.
        let mut mutated = scene.clone();
        mutated.chunks[0].lightmap_page = Some(7);
        assert_ne!(signature, scene_signature(&mutated));

        // Chunk alpha-test change (per-vertex data, kept in the signature).
        let mut mutated = scene.clone();
        mutated.chunks[0].alpha_test = Some(0.5);
        assert_ne!(signature, scene_signature(&mutated));

        // Geometry shape: chunk count, per-chunk vertex/index counts
        // and uv length all invalidate the cached geometry.
        let mut mutated = scene.clone();
        mutated.chunks.push(lightmapped_quad(Some(0), true));
        assert_ne!(signature, scene_signature(&mutated), "chunk count");

        let mut mutated = scene.clone();
        mutated.chunks[0].indices.push(0);
        assert_ne!(signature, scene_signature(&mutated), "index count");

        let mut mutated = scene.clone();
        mutated.chunks[0].positions.push([10.0, 0.0, 0.0]);
        assert_ne!(signature, scene_signature(&mutated), "vertex count");

        let mut mutated = scene.clone();
        mutated.chunks[0].uv.pop();
        assert_ne!(signature, scene_signature(&mutated), "uv length");

        // Flat colour bits (baked into cached vertex data).
        let mut mutated = scene.clone();
        mutated.chunks[0].color = [0.0, 1.0, 0.0];
        assert_ne!(signature, scene_signature(&mutated), "chunk colour");
    }

    /// CPU mirror of the discard: sanitizing defaults to disabled (0)
    /// and the comparison matches the fragment shader's `a < reference`.
    #[test]
    fn alpha_test_threshold_sanitizes_and_discards_like_the_shader() {
        // Pure-CPU: runnable even without a GPU.
        let chunk_with = |alpha_test| MeshChunk {
            alpha_test,
            ..Default::default()
        };
        assert_eq!(alpha_test_value(&chunk_with(None)), 0.0);
        assert_eq!(alpha_test_value(&chunk_with(Some(0.5))), 0.5);
        assert_eq!(alpha_test_value(&chunk_with(Some(0.0))), 0.0);
        assert_eq!(alpha_test_value(&chunk_with(Some(-1.0))), 0.0);
        assert_eq!(alpha_test_value(&chunk_with(Some(2.0))), 1.0);
        assert_eq!(alpha_test_value(&chunk_with(Some(f32::NAN))), 0.0);
        assert_eq!(alpha_test_value(&chunk_with(Some(f32::INFINITY))), 0.0);

        assert!(alpha_discarded(0.0, 0.5));
        assert!(alpha_discarded(127.0 / 255.0, 0.5));
        assert!(!alpha_discarded(0.5, 0.5), "a == reference is kept");
        assert!(!alpha_discarded(1.0, 0.5));
        assert!(!alpha_discarded(0.0, 0.0), "threshold 0 disables the test");
    }

    /// 2x2 alpha-test texture, rows top-to-bottom as uploaded:
    /// row 0 = opaque red, opaque green; row 1 = transparent magenta,
    /// transparent yellow. With `quad_at`'s UVs and the +X camera (as in
    /// the 2x2 quadrant test: screen-left samples texture column 1) the
    /// quadrants are: top-left green, top-right red (both opaque),
    /// bottom-left yellow, bottom-right magenta (both alpha 0).
    fn alpha_texture_2x2() -> TextureData {
        TextureData {
            name: "test-alpha-2x2".to_string(),
            width: 2,
            height: 2,
            rgba8: vec![
                255, 0, 0, 255, 0, 255, 0, 255, //
                255, 0, 255, 0, 255, 255, 0, 0,
            ],
        }
    }

    #[test]
    fn alpha_test_discards_transparent_texels_and_none_renders_all() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Solid (flat, blue) quad behind, same angular size as the front
        // quad: discarded front texels must reveal it.
        let make_scene = |alpha_test: Option<f32>| {
            let mut front = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
            front.alpha_test = alpha_test;
            RenderScene {
                chunks: vec![
                    quad_at(20.0, 10.0, [0.0, 0.0, 1.0], Vec::new(), None),
                    front,
                ],
                textures: vec![alpha_texture_2x2()],
                ..Default::default()
            }
        };
        let camera = camera_looking_plus_x();
        // Texel centres (see textured_2x2 test): lo = left/top, hi = right/bottom.
        let (lo, hi) = (18, 46);

        let image = renderer
            .render_rgba(&make_scene(Some(0.5)), &camera, SIZE, SIZE)
            .expect("alpha-tested render should succeed");
        assert_dominant(
            pixel(&image, lo, lo),
            1,
            "top-left opaque texel stays green",
        );
        let px = pixel(&image, hi, lo);
        assert!(
            px[0] > 180 && px[1] < 80 && px[2] < 80,
            "top-right opaque texel should stay red, got {px:?}"
        );
        for &(x, y) in &[(lo, hi), (hi, hi)] {
            let px = pixel(&image, x, y);
            assert!(
                px[2] > 180 && px[0] < 80 && px[1] < 80,
                "transparent texel at ({x},{y}) should discard and show the blue quad behind, got {px:?}"
            );
        }

        // Same scene/chunk without alpha testing: transparent texels
        // render opaque (yellow bottom-left, magenta bottom-right).
        let image = renderer
            .render_rgba(&make_scene(None), &camera, SIZE, SIZE)
            .expect("unflagged render should succeed");
        let px = pixel(&image, lo, hi);
        assert!(
            px[0] > 180 && px[1] > 180 && px[2] < 80,
            "bottom-left without alpha test should be yellow, got {px:?}"
        );
        let px = pixel(&image, hi, hi);
        assert!(
            px[0] > 180 && px[2] > 180 && px[1] < 80,
            "bottom-right without alpha test should be magenta, got {px:?}"
        );
        let px = pixel(&image, lo, lo);
        assert!(
            px[1] > 180 && px[0] < 80,
            "top-left stays green, got {px:?}"
        );
    }

    #[test]
    fn white_lightmap_page_leaves_textured_surface_unchanged() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Mid-grey base (not white) so the test distinguishes clamping
        // the scaled *light* term (white page stays white) from
        // clamping only the final output (which would brighten the
        // grey base under the default scale of 2.0).
        let grey_base = || solid_texture("test-lm-white-base", 128);
        let unlit = RenderScene {
            chunks: vec![lightmapped_quad(None, false)],
            textures: vec![grey_base()],
            ..Default::default()
        };
        let lit = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![grey_base()],
            lightmap_pages: vec![solid_lightmap_page(255)],
            ..Default::default()
        };
        let camera = camera_looking_plus_x();
        let unlit_image = renderer
            .render_rgba(&unlit, &camera, SIZE, SIZE)
            .expect("render should succeed");
        let lit_image = renderer
            .render_rgba(&lit, &camera, SIZE, SIZE)
            .expect("render should succeed");
        let unlit_centre = center(&unlit_image);
        let lit_centre = center(&lit_image);
        for (channel, (&unlit_value, &lit_value)) in unlit_centre
            .iter()
            .zip(lit_centre.iter())
            .enumerate()
            .take(3)
        {
            assert!(
                (100..=160).contains(&unlit_value),
                "unlit grey base channel {channel} = {unlit_value}, want ~128"
            );
            let diff = (i32::from(lit_value) - i32::from(unlit_value)).abs();
            assert!(
                diff <= 3,
                "white lightmap must not change channel {channel}: unlit {unlit_centre:?} vs lit {lit_centre:?}"
            );
        }
    }

    #[test]
    fn fifty_percent_grey_lightmap_halves_brightness_at_unit_scale() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Pin the overbright scale to 1.0 to isolate the multiply: at
        // the default 2.0 a 0.5 luxel saturates `clamp(0.5 * 2) = 1`
        // and is (correctly, by design) no longer half. Mode is pinned
        // to Linear because this test measures the linear multiply; the
        // default GammaSpace curve is pinned by its own test below.
        renderer.set_lightmap_scale(1.0);
        renderer.set_lighting_mode(LightingMode::Linear);

        let camera = camera_looking_plus_x();
        let unlit = RenderScene {
            chunks: vec![lightmapped_quad(None, false)],
            textures: vec![solid_texture("test-lm-grey-base", 255)],
            ..Default::default()
        };
        let grey_lit = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("test-lm-grey-base", 255)],
            lightmap_pages: vec![solid_lightmap_page(128)],
            ..Default::default()
        };
        let unlit_image = renderer
            .render_rgba(&unlit, &camera, SIZE, SIZE)
            .expect("render should succeed");
        let grey_image = renderer
            .render_rgba(&grey_lit, &camera, SIZE, SIZE)
            .expect("render should succeed");

        let unlit_linear = centre_linear(&unlit_image);
        let grey_linear = centre_linear(&grey_image);
        assert!(
            unlit_linear > 0.9,
            "white base without lightmap should be ~1.0 linear, got {unlit_linear}"
        );
        let ratio = grey_linear / unlit_linear;
        assert!(
            (0.38..=0.62).contains(&ratio),
            "50% grey lightmap at scale 1.0 should give ~0.5x brightness (linear), got ratio {ratio} \
             (unlit {unlit_linear}, grey {grey_linear}, centre {:?})",
            center(&grey_image)
        );
        // Encoded-byte sanity: sRGB(0.5 linear) is ~188, well below 255
        // and well above the double-gamma mistake (~128).
        let px = center(&grey_image);
        for (channel, &value) in px.iter().enumerate().take(3) {
            assert!(
                (165..=215).contains(&value),
                "grey-lit channel {channel} = {value}, want sRGB-encoded ~188"
            );
        }
    }

    #[test]
    fn default_overbright_scale_doubles_dark_lightmap_and_clamps_white() {
        let Some(renderer) = try_renderer() else {
            return;
        };
        assert_eq!(
            renderer.lightmap_scale(),
            DEFAULT_LIGHTMAP_SCALE,
            "fresh renderer must default to the overbright scale"
        );
        assert_eq!(DEFAULT_LIGHTMAP_SCALE, 2.0);

        let camera = camera_looking_plus_x();
        // Each case uses a fresh renderer: swapping page *contents* at
        // equal length/dims is outside the cache signature's identity
        // contract (see `scene_signature`), so a same-renderer second
        // render would correctly reuse the first page's upload. The
        // producer contract is: changed pixels arrive with a changed
        // length, dims, name or count.
        let render_with_page = |page_value: u8| -> Option<f32> {
            let mut fresh_renderer = try_renderer()?;
            // This test pins the Linear-mode overbright arithmetic; the
            // default GammaSpace mode has its own numeric test below.
            fresh_renderer.set_lighting_mode(LightingMode::Linear);
            let scene = RenderScene {
                chunks: vec![lightmapped_quad(Some(0), true)],
                textures: vec![solid_texture("test-lm-overbright-base", 255)],
                lightmap_pages: vec![solid_lightmap_page(page_value)],
                ..Default::default()
            };
            let image = fresh_renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("render should succeed");
            Some(centre_linear(&image))
        };

        // White page: clamp(1.0 * 2.0) = 1.0, so still fully lit.
        let Some(white_linear) = render_with_page(255) else {
            return;
        };
        assert!(
            white_linear > 0.95,
            "white page at default scale should stay ~1.0 linear, got {white_linear}"
        );
        // Quarter-grey page: clamp((64/255) * 2.0) ~= 0.5 linear.
        let Some(quarter_linear) = render_with_page(64) else {
            return;
        };
        let ratio = quarter_linear / white_linear;
        assert!(
            (0.38..=0.62).contains(&ratio),
            "quarter-grey page at default scale 2.0 should give ~0.5x the white-page brightness, got ratio {ratio}"
        );
    }

    #[test]
    fn lightmap_page_out_of_range_and_empty_lm_uv_fall_back_to_white() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // A black page is present in every scene: if any case below
        // wrongly sampled it, the centre would go black instead of
        // staying at the white fallback.
        let cases: [(&str, MeshChunk); 3] = [
            ("page index out of range", lightmapped_quad(Some(99), true)),
            (
                "empty lm_uv with a valid page",
                lightmapped_quad(Some(0), false),
            ),
            ("no page selected", lightmapped_quad(None, true)),
        ];
        let camera = camera_looking_plus_x();
        for (label, chunk) in cases {
            let scene = RenderScene {
                chunks: vec![chunk],
                textures: vec![solid_texture("test-lm-fallback-base", 255)],
                lightmap_pages: vec![solid_lightmap_page(0)],
                ..Default::default()
            };
            let image = renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .unwrap_or_else(|e| panic!("{label}: render should succeed, got {e:?}"));
            let centre = center(&image);
            assert!(
                centre[0] > 250 && centre[1] > 250 && centre[2] > 250,
                "{label}: should fall back to white light (no panic, no black page), got {centre:?}"
            );
        }
    }

    #[test]
    fn upload_cache_reuses_textures_across_identical_renders() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("test-cache", 255)],
            lightmap_pages: vec![solid_lightmap_page(255)],
            ..Default::default()
        };
        let camera = camera_looking_plus_x();

        renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("first render should succeed");
        // One base texture + one lightmap page, uploaded once; the
        // single chunk's geometry is one vertex + one index buffer.
        assert_eq!(
            renderer.cache_stats(),
            CacheStats {
                uploads: 2,
                cache_rebuilds: 1,
                geometry_rebuilds: 1,
                geometry_uploads: 2,
            },
            "first render uploads each texture/page and the chunk geometry exactly once"
        );

        renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("second render should succeed");
        assert_eq!(
            renderer.cache_rebuilds(),
            1,
            "identical scene must not rebuild"
        );
        assert_eq!(renderer.uploads(), 2, "identical scene must not re-upload");
        assert_eq!(
            renderer.geometry_rebuilds(),
            1,
            "identical scene must not rebuild geometry"
        );
        assert_eq!(
            renderer.geometry_uploads(),
            2,
            "identical scene must not re-upload geometry"
        );
        assert_eq!(
            renderer.cache_stats().uploads,
            renderer.uploads(),
            "accessor and stats struct must agree"
        );
        assert_eq!(
            renderer.cache_stats().geometry_uploads,
            renderer.geometry_uploads(),
            "geometry accessor and stats struct must agree"
        );

        // Mutating a texture's pixel length changes the signature.
        let mut malformed = scene.clone();
        malformed.textures[0].rgba8.pop();
        renderer
            .render_rgba(&malformed, &camera, SIZE, SIZE)
            .expect("malformed-texture render should still succeed (flat fallback)");
        assert_eq!(
            renderer.cache_rebuilds(),
            2,
            "texture length mutation must rebuild the cache"
        );
        assert_eq!(
            renderer.uploads(),
            3,
            "rebuild re-uploads the still-valid page (+1); the malformed texture uploads nothing"
        );
        assert_eq!(
            renderer.geometry_rebuilds(),
            2,
            "texture mutation rebuilds geometry too (textured/flat baking may change)"
        );
        assert_eq!(
            renderer.geometry_uploads(),
            4,
            "rebuild re-creates the chunk's vertex+index buffers (+2)"
        );

        // Mutating the lightmap page count changes the signature and
        // re-uploads the whole scene (1 texture + 2 pages).
        let mut more_pages = scene.clone();
        more_pages.lightmap_pages.push(solid_lightmap_page(255));
        renderer
            .render_rgba(&more_pages, &camera, SIZE, SIZE)
            .expect("extra-page render should succeed");
        assert_eq!(
            renderer.cache_rebuilds(),
            3,
            "page-count mutation must rebuild the cache"
        );
        assert_eq!(
            renderer.uploads(),
            6,
            "rebuild re-uploads every texture/page (1 texture + 2 pages on top of the previous 3)"
        );
        assert_eq!(renderer.geometry_rebuilds(), 3);
        assert_eq!(
            renderer.geometry_uploads(),
            6,
            "third rebuild re-creates the chunk's vertex+index buffers (+2)"
        );
    }

    #[test]
    fn lighting_mode_codes_roundtrip_and_default_is_gamma_space() {
        // Pure-CPU: runnable even without a GPU.
        assert_eq!(LightingMode::from_code(0), Some(LightingMode::Linear));
        assert_eq!(LightingMode::from_code(1), Some(LightingMode::GammaSpace));
        assert_eq!(
            LightingMode::from_code(2),
            Some(LightingMode::GammaLightmap)
        );
        assert_eq!(LightingMode::from_code(3), None);
        assert_eq!(DEFAULT_LIGHTING_MODE, LightingMode::GammaSpace);
        assert_eq!(LightingMode::default(), DEFAULT_LIGHTING_MODE);
    }

    /// Pins the default GammaSpace (Source DX9 gamma-space) curve with
    /// known inputs. Expected values computed offline from the shader
    /// formula (sRGB decode/encode are the hardware piecewise curves;
    /// the 2.2 exponents are the DX9 gamma approximations):
    ///
    /// - T = sRGB 128 (A_lin ≈ 0.2159, A_g ≈ 0.4977), L = 0.502 linear
    ///   (page byte 128; L_g ≈ 0.731), scale 2.0: light saturates to 1,
    ///   display = A_g = 0.4977 → byte ≈ 128. Band ±6 for the
    ///   2.2-vs-sRGB curve mismatch and filtering.
    /// - Unlit (no lightmap) at any mode/scale: byte 128 (full
    ///   brightness, no gamma maths applied).
    /// - T = 128, L = 0.2 (page byte 51, L_g ≈ 0.4809): scales
    ///   0.5/1.0/2.0 display at ≈ 24 / 59 / 123 — strictly increasing.
    #[test]
    fn gamma_space_mode_pins_source_curve_and_scale_is_monotonic() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        assert_eq!(renderer.lighting_mode(), LightingMode::GammaSpace);
        let camera = camera_looking_plus_x();

        let assert_centre_in = |image: &[u8], lo: u8, hi: u8, label: &str| {
            let px = center(image);
            for (channel, &value) in px.iter().enumerate().take(3) {
                assert!(
                    (lo..=hi).contains(&value),
                    "{label}: channel {channel} = {value}, want {lo}..={hi} (centre {px:?})"
                );
            }
        };

        // Unlit fallback: full authored brightness in the default mode.
        let unlit = RenderScene {
            chunks: vec![lightmapped_quad(None, false)],
            textures: vec![solid_texture("test-gammaspace-base", 128)],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&unlit, &camera, SIZE, SIZE)
            .expect("unlit render should succeed");
        assert_centre_in(&image, 122, 134, "unlit mid-grey at default mode");

        // L = 0.5 (page byte 128) at the default scale 2.0: saturates.
        let half_lit = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("test-gammaspace-base", 128)],
            lightmap_pages: vec![solid_lightmap_page(128)],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&half_lit, &camera, SIZE, SIZE)
            .expect("half-lit render should succeed");
        assert_centre_in(&image, 122, 134, "L=0.5 gamma-space at scale 2.0");

        // Monotonicity in lightmap_scale at L = 0.2 (page byte 51) on a
        // fresh renderer (same-length page content swaps are outside
        // the upload-cache signature, per its documented contract).
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("test-gammaspace-base", 128)],
            lightmap_pages: vec![solid_lightmap_page(51)],
            ..Default::default()
        };
        let mut previous: i32 = -1;
        for (scale, lo, hi) in [(0.5f32, 19u8, 30u8), (1.0, 52, 66), (2.0, 117, 129)] {
            renderer.set_lightmap_scale(scale);
            let image = renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("monotonic render should succeed");
            assert_centre_in(&image, lo, hi, "L=0.2 gamma-space scale sweep");
            let value = i32::from(center(&image)[0]);
            assert!(
                value > previous,
                "output must increase with lightmap_scale: scale {scale} gave {value}, previous {previous}"
            );
            previous = value;
        }
    }

    /// 50-chunk synthetic scene: geometry (and texture) uploads happen
    /// on the first render only; identical re-renders reuse the cached
    /// buffers, and a chunk-shape mutation rebuilds exactly once.
    #[test]
    fn geometry_cache_reuses_buffers_and_rebuilds_once_on_shape_change() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        assert_eq!(renderer.geometry_rebuilds(), 0);
        assert_eq!(renderer.geometry_uploads(), 0);

        // Nearest chunk (i = 0, red) wins the depth test at the centre.
        let scene = RenderScene {
            chunks: (0..50)
                .map(|i| {
                    let color = if i % 2 == 0 {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    triangle_at(10.0 + (i as f32) * 0.01, 3.0, color)
                })
                .collect(),
            ..Default::default()
        };
        let camera = camera_looking_plus_x();

        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("first render should succeed");
        let centre = center(&image);
        assert!(
            centre[0] > 180 && centre[1] < 80 && centre[2] < 80,
            "nearest (red) chunk should win at the centre, got {centre:?}"
        );
        assert_eq!(renderer.geometry_rebuilds(), 1, "first render builds");
        assert_eq!(renderer.cache_rebuilds(), 1);
        assert_eq!(
            renderer.geometry_uploads(),
            100,
            "50 drawable chunks x (vertex + index) buffers"
        );
        assert_eq!(renderer.uploads(), 0, "no textures in this scene");

        for _ in 0..3 {
            renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("identical re-render should succeed");
        }
        assert_eq!(renderer.geometry_rebuilds(), 1, "re-renders reuse geometry");
        assert_eq!(renderer.cache_rebuilds(), 1);
        assert_eq!(
            renderer.geometry_uploads(),
            100,
            "re-renders must not re-upload geometry"
        );
        assert_eq!(renderer.uploads(), 0);

        // Index-count mutation: one extra triangle in chunk 0.
        let mut mutated = scene.clone();
        mutated.chunks[0].indices.extend([0, 1, 2]);
        renderer
            .render_rgba(&mutated, &camera, SIZE, SIZE)
            .expect("index-mutated render should succeed");
        assert_eq!(
            renderer.geometry_rebuilds(),
            2,
            "index-count change rebuilds exactly once"
        );
        assert_eq!(renderer.geometry_uploads(), 200);
        renderer
            .render_rgba(&mutated, &camera, SIZE, SIZE)
            .expect("mutated re-render should succeed");
        assert_eq!(renderer.geometry_rebuilds(), 2, "mutated scene then caches");
        assert_eq!(renderer.geometry_uploads(), 200);

        // Chunk-count mutation: one more chunk.
        let mut more = mutated.clone();
        more.chunks.push(triangle_at(10.0, 3.0, [0.0, 0.0, 1.0]));
        renderer
            .render_rgba(&more, &camera, SIZE, SIZE)
            .expect("chunk-count-mutated render should succeed");
        assert_eq!(
            renderer.geometry_rebuilds(),
            3,
            "chunk-count change rebuilds exactly once"
        );
        assert_eq!(
            renderer.geometry_uploads(),
            302,
            "51 drawable chunks x 2 buffers on top of the previous 200"
        );
        renderer
            .render_rgba(&more, &camera, SIZE, SIZE)
            .expect("more-chunks re-render should succeed");
        assert_eq!(renderer.geometry_rebuilds(), 3);
        assert_eq!(renderer.geometry_uploads(), 302);
    }

    /// 300-chunk timing evidence (no threshold assertion): prints the
    /// build-inclusive first frame against the cached-frame average.
    /// Run with `--nocapture` to see the numbers. Before geometry
    /// caching this scene rebuilt 600 buffers + bind groups every
    /// frame (~9.5 ms/frame at 64x64 in a debug build); after caching
    /// only the first frame pays the build cost.
    #[test]
    fn three_hundred_chunks_reuses_geometry_and_reports_timing() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene {
            chunks: (0..300)
                .map(|i| {
                    let shade = (i % 2) as f32;
                    quad_at(10.0, 5.0, [shade, 0.5, 1.0 - shade], Vec::new(), None)
                })
                .collect(),
            ..Default::default()
        };
        let camera = camera_looking_plus_x();

        let first_start = Instant::now();
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("first render should succeed");
        let first_frame = first_start.elapsed();
        assert!(
            center(&image)[2] > 180,
            "first-drawn (blue) quad should win at the centre, got {:?}",
            center(&image)
        );

        let cached_start = Instant::now();
        for _ in 0..9 {
            renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("cached render should succeed");
        }
        let cached_nine = cached_start.elapsed();

        println!(
            "300 chunks x10 headless: first frame (incl. geometry build) {:?}, \
             next 9 cached frames {:?} ({:?} avg/frame), geometry_rebuilds={} geometry_uploads={}",
            first_frame,
            cached_nine,
            cached_nine / 9,
            renderer.geometry_rebuilds(),
            renderer.geometry_uploads(),
        );
        assert_eq!(renderer.geometry_rebuilds(), 1);
        assert_eq!(renderer.geometry_uploads(), 600, "300 chunks x 2 buffers");
    }
}
