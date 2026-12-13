//! wgpu renderer: a flat-shaded pipeline plus (M2) a textured pipeline
//! sharing one vertex layout and one depth buffer. No frame graph yet —
//! that arrives in M2/M3 (`docs/RENDERER.md`).
//!
//! Pipeline design (M2): two render pipelines, chosen over one pipeline
//! with a dummy-texture bind for flat chunks — the flat path keeps its
//! exact M1 layout (group 0 only), the textured path adds group 1
//! (texture + sampler, bind group 0 = camera uniform, 1 = texture).
//! Both share the vertex layout and the vertex shader shape.
//!
//! Two entry points are mandatory:
//! - [`Renderer::new_headless`] + [`Renderer::render_rgba`] for tests (no
//!   window, no surface).
//! - [`WindowRenderer::new`] + [`WindowRenderer::render`] for the viewer:
//!   `app` owns winit, this crate owns the `wgpu` surface, and frames are
//!   presented without any readback. Both paths share the WGSL, pipeline
//!   construction and chunk-draw loop below.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use engine_core::scene::{Camera, RenderScene, TextureData};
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
/// uv (location 1), colour (location 2). Flat chunks carry uv for layout
/// compatibility only; the flat fragment shader ignores it.
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Vertex {
    position: [f32; 3],
    uv: [f32; 2],
    color: [f32; 3],
}

/// `std140`-style uniform block: a single `mat4x4<f32>` (64 bytes, naturally
/// 16-byte aligned). Column-major, matching both `glam::Mat4` and WGSL.
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Uniforms {
    // Flat column-major (`Mat4::to_cols_array`); identical memory layout to
    // the WGSL `mat4x4<f32>` declaration.
    view_proj: [f32; 16],
}

/// Offscreen renderer: renders a scene to an RGBA8 buffer. Used by tests and
/// by the windowed path.
pub struct Renderer {
    // Held so the instance (and its backends) outlives the device.
    #[allow(dead_code)]
    instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    flat_pipeline: wgpu::RenderPipeline,
    textured_pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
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

/// Build the flat and textured pipelines. Two pipelines (not one with a
/// uniform flag / dummy texture): the flat path keeps its M1 group-0-only
/// layout, the textured path adds group 1 (texture + sampler). Both share
/// the vertex layout and depth/primitive state below.
fn build_pipelines(device: &wgpu::Device, color_format: wgpu::TextureFormat) -> BuiltPipelines {
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine-render:uniforms-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(size_of::<Uniforms>() as u64),
            },
            count: None,
        }],
    });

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

/// Per-frame uniform buffer + bind group for `camera`. The buffer is
/// returned alongside the bind group so it outlives the submission.
fn make_uniform_bind_group(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    camera: &Camera,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let uniforms = Uniforms {
        view_proj: camera.view_proj().to_cols_array(),
    };
    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("engine-render:uniforms"),
        contents: bytemuck::cast_slice(&[uniforms]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine-render:uniforms"),
        layout: bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform_buffer.as_entire_binding(),
        }],
    });
    (uniform_buffer, bind_group)
}

/// One uploaded scene texture. The `Texture` is kept alongside its view
/// so both outlive the submission that samples it.
struct UploadedTexture {
    #[allow(dead_code)]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// Upload every entry of `scene.textures` as an `Rgba8UnormSrgb` texture
/// (mip 0 only in M2; the sampler's LOD clamps to the single level).
/// Malformed entries (zero/oversized dimensions, pixel data whose length
/// is not exactly `width * height * 4`) upload as `None`, and chunks
/// referencing them fall back to the flat pipeline.
///
/// TODO(M2b): cache uploads across frames keyed by texture identity;
/// per-call upload here is acceptable for M2 correctness but re-uploads
/// every texture on every `render` / `render_rgba` call.
fn upload_textures(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &RenderScene,
) -> Vec<Option<UploadedTexture>> {
    scene
        .textures
        .iter()
        .map(|tex| upload_texture(device, queue, tex))
        .collect()
}

fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &TextureData,
) -> Option<UploadedTexture> {
    let max_dimension = device.limits().max_texture_dimension_2d;
    if tex.width == 0 || tex.height == 0 || tex.width > max_dimension || tex.height > max_dimension
    {
        return None;
    }
    let expected_len = (tex.width as usize)
        .checked_mul(tex.height as usize)?
        .checked_mul(4)?;
    if tex.rgba8.len() != expected_len {
        return None;
    }

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("engine-render:texture"),
        size: wgpu::Extent3d {
            width: tex.width,
            height: tex.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    // `queue.write_texture` accepts tight rows, but pad to the 256-byte
    // copy alignment anyway so the layout is valid on every backend/call.
    let unpadded_row = tex.width as usize * 4;
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    let padded_row = unpadded_row.div_ceil(alignment) * alignment;
    let mut padded: Vec<u8> = Vec::new();
    let data: &[u8] = if padded_row == unpadded_row {
        &tex.rgba8
    } else {
        padded.resize(padded_row * tex.height as usize, 0);
        for row in 0..tex.height as usize {
            let src = row * unpadded_row;
            let dst = row * padded_row;
            padded[dst..dst + unpadded_row].copy_from_slice(&tex.rgba8[src..src + unpadded_row]);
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
            rows_per_image: Some(tex.height),
        },
        wgpu::Extent3d {
            width: tex.width,
            height: tex.height,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Some(UploadedTexture { texture, view })
}

/// Per-draw texture bind group (group 1: texture view + shared sampler).
///
/// TODO(M2b): cache one bind group per texture instead of creating one
/// per textured chunk draw.
fn make_texture_bind_group(
    device: &wgpu::Device,
    texture_bind_group_layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    uploaded: &UploadedTexture,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine-render:texture"),
        layout: texture_bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&uploaded.view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// Draw every chunk of `scene` into an already-begun render pass. Shared
/// by the headless and windowed paths so both present identical geometry.
///
/// A chunk takes the textured pipeline only when its `texture` index is
/// in range *and* that texture uploaded successfully; otherwise (index
/// out of range, empty `scene.textures`, malformed texture data) it takes
/// the flat pipeline with its debug colour. Textured chunks store a white
/// vertex colour, so the texture shows its true colours; the textured
/// fragment shader still multiplies by vertex colour.
///
/// TODO(M2b): buffers and texture bind groups are recreated per call (and
/// per chunk). Cache them keyed by scene/chunk/texture identity once
/// per-frame uploads are profiled.
#[allow(clippy::too_many_arguments)]
fn draw_chunks(
    pass: &mut wgpu::RenderPass<'_>,
    device: &wgpu::Device,
    scene: &RenderScene,
    uniform_bind_group: &wgpu::BindGroup,
    flat_pipeline: &wgpu::RenderPipeline,
    textured_pipeline: &wgpu::RenderPipeline,
    texture_bind_group_layout: &wgpu::BindGroupLayout,
    uploaded_textures: &[Option<UploadedTexture>],
    sampler: &wgpu::Sampler,
) {
    for chunk in &scene.chunks {
        if chunk.positions.is_empty() || chunk.indices.is_empty() {
            continue;
        }
        // A producer bug must not become a GPU out-of-bounds read.
        if chunk
            .indices
            .iter()
            .any(|&i| i as usize >= chunk.positions.len())
        {
            continue;
        }

        let texture_index = chunk
            .texture
            .and_then(|index| usize::try_from(index).ok())
            .filter(|&index| uploaded_textures.get(index).is_some_and(Option::is_some));
        let textured = texture_index.is_some();
        // Textured chunks show true texture colours (white tint); flat
        // chunks keep their debug colour.
        let color = if textured {
            [1.0, 1.0, 1.0]
        } else {
            chunk.color
        };

        // Missing/short uv data must not panic: absent entries become
        // (0, 0), extra entries are ignored.
        let vertices: Vec<Vertex> = chunk
            .positions
            .iter()
            .enumerate()
            .map(|(index, &position)| Vertex {
                position,
                uv: chunk.uv.get(index).copied().unwrap_or([0.0, 0.0]),
                color,
            })
            .collect();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("engine-render:vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("engine-render:indices"),
            contents: bytemuck::cast_slice(&chunk.indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        pass.set_bind_group(0, uniform_bind_group, &[]);
        if let Some(index) = texture_index {
            let uploaded = uploaded_textures[index]
                .as_ref()
                .expect("filtered above: textured index has an upload");
            let texture_bind_group =
                make_texture_bind_group(device, texture_bind_group_layout, sampler, uploaded);
            pass.set_pipeline(textured_pipeline);
            pass.set_bind_group(1, &texture_bind_group, &[]);
        } else {
            pass.set_pipeline(flat_pipeline);
        }
        pass.set_vertex_buffer(0, vertex_buffer.slice(..));
        pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..chunk.indices.len() as u32, 0, 0..1);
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

        let pipelines = build_pipelines(&device, COLOR_FORMAT);
        let sampler = make_sampler(&device);

        Ok(Self {
            instance,
            device,
            queue,
            flat_pipeline: pipelines.flat_pipeline,
            textured_pipeline: pipelines.textured_pipeline,
            bind_group_layout: pipelines.bind_group_layout,
            texture_bind_group_layout: pipelines.texture_bind_group_layout,
            sampler,
            max_texture_dimension_2d,
        })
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

        let (_uniform_buffer, bind_group) =
            make_uniform_bind_group(&self.device, &self.bind_group_layout, camera);
        // Per-call upload for M2 (see `upload_textures` TODO). Kept alive
        // until after the submission below.
        let uploaded_textures = upload_textures(&self.device, &self.queue, scene);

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

            draw_chunks(
                &mut pass,
                &self.device,
                scene,
                &bind_group,
                &self.flat_pipeline,
                &self.textured_pipeline,
                &self.texture_bind_group_layout,
                &uploaded_textures,
                &self.sampler,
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
    flat_pipeline: wgpu::RenderPipeline,
    textured_pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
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

        let pipelines = build_pipelines(&device, format);
        let sampler = make_sampler(&device);
        let depth_texture = make_depth_texture(&device, width, height);

        Ok(Self {
            instance,
            surface,
            device,
            queue,
            flat_pipeline: pipelines.flat_pipeline,
            textured_pipeline: pipelines.textured_pipeline,
            bind_group_layout: pipelines.bind_group_layout,
            texture_bind_group_layout: pipelines.texture_bind_group_layout,
            sampler,
            config,
            depth_texture: Some(depth_texture),
        })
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

        let (_uniform_buffer, bind_group) =
            make_uniform_bind_group(&self.device, &self.bind_group_layout, camera);
        // Per-call upload for M2 (see `upload_textures` TODO). Kept alive
        // until after the submission below.
        let uploaded_textures = upload_textures(&self.device, &self.queue, scene);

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

            draw_chunks(
                &mut pass,
                &self.device,
                scene,
                &bind_group,
                &self.flat_pipeline,
                &self.textured_pipeline,
                &self.texture_bind_group_layout,
                &uploaded_textures,
                &self.sampler,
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
    use engine_core::scene::{Camera, MeshChunk, RenderScene, TextureData};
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
}
