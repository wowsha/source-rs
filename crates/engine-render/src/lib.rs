//! wgpu renderer for M1: one flat-shaded pipeline, one depth buffer.
//!
//! No frame graph yet — that arrives in M2/M3 (`docs/RENDERER.md`).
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

use engine_core::scene::{Camera, RenderScene};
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

/// Interleaved M1 vertex: position followed by the chunk colour.
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Vertex {
    position: [f32; 3],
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
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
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

fn build_pipeline(
    device: &wgpu::Device,
    color_format: wgpu::TextureFormat,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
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

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:pipeline-layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:flat"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
    });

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
                format: wgpu::VertexFormat::Float32x3,
                offset: size_of::<[f32; 3]>() as wgpu::BufferAddress,
                shader_location: 1,
            },
        ],
    };

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("engine-render:flat-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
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
            // M1: no culling, so winding in hand-built test chunks cannot
            // accidentally cull the geometry under test.
            // TODO(M2): enable `CullMode::Back` once winding is verified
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
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(color_format.into())],
        }),
        multiview_mask: None,
        cache: None,
    });

    (bind_group_layout, pipeline)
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

/// Draw every chunk of `scene` into an already-begun render pass whose
/// pipeline and bind group have been set. Shared by the headless and
/// windowed paths so both present identical geometry.
///
/// TODO(M1): buffers are recreated per call (and per chunk). Cache them
/// keyed by scene/chunk identity once per-frame uploads are profiled.
fn draw_chunks(pass: &mut wgpu::RenderPass<'_>, device: &wgpu::Device, scene: &RenderScene) {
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

        let vertices: Vec<Vertex> = chunk
            .positions
            .iter()
            .map(|&position| Vertex {
                position,
                color: chunk.color,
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

        let (bind_group_layout, pipeline) = build_pipeline(&device, COLOR_FORMAT);

        Ok(Self {
            instance,
            device,
            queue,
            pipeline,
            bind_group_layout,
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

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            draw_chunks(&mut pass, &self.device, scene);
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

/// Windowed renderer: presents the same flat-shaded pipeline to a winit
/// window surface, with no readback. `app` owns the event loop; this type
/// owns the instance, surface, device and queue.
pub struct WindowRenderer {
    // Held so the instance (and its backends) outlives the device/surface.
    #[allow(dead_code)]
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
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

        let (bind_group_layout, pipeline) = build_pipeline(&device, format);
        let depth_texture = make_depth_texture(&device, width, height);

        Ok(Self {
            instance,
            surface,
            device,
            queue,
            pipeline,
            bind_group_layout,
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

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            draw_chunks(&mut pass, &self.device, scene);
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
    use engine_core::scene::{Camera, MeshChunk, RenderScene};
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
}
