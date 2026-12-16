//! Dynamic sprite-card / particle pass.
//!
//! Kept in its own module (with `particles.wgsl`) so the static scene cache
//! in `lib.rs` stays untouched apart from constructing one [`ParticleRenderer`]
//! and calling [`prepare_frame`] / [`encode_particle_pass`]. The pass renders
//! instanced camera-facing quads from a per-frame dynamic instance buffer,
//! using the shared scene uniform bind group (group 0) and per-material bind
//! groups (group 1: sRGB sprite texture, clamp sampler, material parameters).

use std::collections::HashMap;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use engine_core::scene::{Camera, TextureData};
pub use engine_particles::SpriteCardInstance;
use wgpu::util::DeviceExt;

/// Fixed-function / shader flags for a sprite-card material, derived by the
/// host from the VMT (`SpriteCard`, `UnlitGeneric`, `Sprite`) and entity
/// render mode. Mirrors the defines of Source's SpriteCard shader.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteCardParams {
    pub blend_frames: bool,
    pub max_lum_blend1: bool,
    pub max_lum_blend2: bool,
    pub dual_sequence: bool,
    /// 0 = average, 1 = use first as alpha mask on second, 2 = first over second.
    pub sequence_blend_mode: u32,
    /// `$addbasetexture2` factor; > 0 enables the base-texture2 path.
    pub add_base_texture2: f32,
    pub add_self: bool,
    pub extract_green_alpha: bool,
    pub additive: bool,
    pub nofog: bool,
    pub alpha_test: bool,
    /// VMT modulation colour multiplier (`$color`/`$color2`/`$srgbtint`), gamma space.
    pub color_mul: [f32; 3],
    /// VMT `$alpha` multiplier (applied to the per-instance alpha).
    pub alpha_mul: f32,
}

impl Default for SpriteCardParams {
    fn default() -> Self {
        Self {
            blend_frames: true,
            max_lum_blend1: false,
            max_lum_blend2: false,
            dual_sequence: false,
            sequence_blend_mode: 0,
            add_base_texture2: 0.0,
            add_self: false,
            extract_green_alpha: false,
            additive: false,
            nofog: false,
            alpha_test: false,
            color_mul: [1.0, 1.0, 1.0],
            alpha_mul: 1.0,
        }
    }
}

/// One sprite-card material (texture + shader parameters).
#[derive(Debug, Clone)]
pub struct SpriteCardMaterial {
    pub name: String,
    pub texture: TextureData,
    pub params: SpriteCardParams,
}

/// All dynamic sprite-card content for one frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleFrame<'a> {
    pub materials: &'a [SpriteCardMaterial],
    pub draws: &'a [SpriteCardInstance],
}

const QUAD_STRIDE: u64 = 4 * 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuadVertex {
    corner: [f32; 2],
    base_uv: [f32; 2],
}

const QUAD_VERTICES: [QuadVertex; 6] = [
    QuadVertex {
        corner: [-1.0, 1.0],
        base_uv: [0.0, 0.0],
    },
    QuadVertex {
        corner: [1.0, 1.0],
        base_uv: [1.0, 0.0],
    },
    QuadVertex {
        corner: [-1.0, -1.0],
        base_uv: [0.0, 1.0],
    },
    QuadVertex {
        corner: [-1.0, -1.0],
        base_uv: [0.0, 1.0],
    },
    QuadVertex {
        corner: [1.0, 1.0],
        base_uv: [1.0, 0.0],
    },
    QuadVertex {
        corner: [1.0, -1.0],
        base_uv: [1.0, 1.0],
    },
];

/// Per-instance vertex data (128 bytes, matches `particles.wgsl` locations 2..9).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpriteInstanceGpu {
    center_size: [f32; 4],
    rot_orient_blend: [f32; 4],
    color_alpha: [f32; 4],
    uv0: [f32; 4],
    uv1: [f32; 4],
    uv2: [f32; 4],
    uv3: [f32; 4],
    uv4: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    flags: [u32; 4],
    color_mul: [f32; 4],
    extra: [f32; 4],
}

struct UploadedMaterial {
    bind_group: wgpu::BindGroup,
    params: SpriteCardParams,
    #[allow(dead_code)]
    uniform: wgpu::Buffer,
    #[allow(dead_code)]
    texture: super::UploadedTexture,
}

#[derive(Clone, PartialEq)]
struct MaterialSignature {
    name: String,
    width: u32,
    height: u32,
    len: usize,
    params: SpriteCardParams,
}

#[derive(Clone, Copy)]
struct DrawBatch {
    material: usize,
    start: u32,
    count: u32,
}

/// The particle renderer's GPU state (pipelines, material cache, dynamic
/// instance buffer). Owned by [`super::Renderer`] / [`super::WindowRenderer`].
pub struct ParticleRenderer {
    material_layout: wgpu::BindGroupLayout,
    alpha_pipeline: wgpu::RenderPipeline,
    additive_pipeline: wgpu::RenderPipeline,
    quad_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    sampler: wgpu::Sampler,
    signature: Option<Vec<MaterialSignature>>,
    materials: Vec<Option<UploadedMaterial>>,
    batches: Vec<DrawBatch>,
    instances_gpu: Vec<SpriteInstanceGpu>,
    stats_draws: usize,
}

fn material_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine-render:particle-material-layout"),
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
                // Read by both stages (vertex colour/uv inputs use the
                // material modulation colour).
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<MaterialUniform>() as u64),
                },
                count: None,
            },
        ],
    })
}

fn blend_state(additive: bool) -> wgpu::BlendState {
    if additive {
        wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::Zero,
                operation: wgpu::BlendOperation::Add,
            },
        }
    } else {
        wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        }
    }
}

fn build_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    label: &'static str,
    additive: bool,
) -> wgpu::RenderPipeline {
    let quad_layout = wgpu::VertexBufferLayout {
        array_stride: QUAD_STRIDE,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 8,
                shader_location: 1,
            },
        ],
    };
    const INSTANCE_ATTRS: [wgpu::VertexAttribute; 8] = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 0,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 16,
            shader_location: 3,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 32,
            shader_location: 4,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 48,
            shader_location: 5,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 64,
            shader_location: 6,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 80,
            shader_location: 7,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 96,
            shader_location: 8,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 112,
            shader_location: 9,
        },
    ];
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<SpriteInstanceGpu>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRS,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(quad_layout), Some(instance_layout)],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(blend_state(additive)),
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
        depth_stencil: Some(wgpu::DepthStencilState {
            format: super::DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

fn material_uniform(params: &SpriteCardParams) -> MaterialUniform {
    let mut flags = 0u32;
    if params.blend_frames {
        flags |= 1;
    }
    if params.max_lum_blend1 {
        flags |= 2;
    }
    if params.max_lum_blend2 {
        flags |= 4;
    }
    if params.dual_sequence {
        flags |= 8;
    }
    if params.add_base_texture2 > 0.0 {
        flags |= 16;
    }
    if params.add_self {
        flags |= 32;
    }
    if params.extract_green_alpha {
        flags |= 64;
    }
    if params.additive {
        flags |= 128;
    }
    if params.nofog {
        flags |= 256;
    }
    if params.alpha_test || params.add_self || params.add_base_texture2 > 0.0 {
        flags |= 512;
    }
    MaterialUniform {
        flags: [flags, params.sequence_blend_mode, 0, 0],
        color_mul: [
            params.color_mul[0],
            params.color_mul[1],
            params.color_mul[2],
            params.alpha_mul,
        ],
        extra: [params.add_base_texture2, 0.0, 0.0, 0.0],
    }
}

impl ParticleRenderer {
    pub(crate) fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        uniform_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let layout = material_layout(device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("engine-render:particle-pipeline-layout"),
            bind_group_layouts: &[Some(uniform_layout), Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine-render:particles"),
            source: wgpu::ShaderSource::Wgsl(include_str!("particles.wgsl").into()),
        });
        let alpha_pipeline = build_pipeline(
            device,
            &pipeline_layout,
            &shader,
            color_format,
            "engine-render:particle-alpha-pipeline",
            false,
        );
        let additive_pipeline = build_pipeline(
            device,
            &pipeline_layout,
            &shader,
            color_format,
            "engine-render:particle-additive-pipeline",
            true,
        );
        let quad_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("engine-render:particle-quad"),
            contents: bytemuck::cast_slice(&QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let instance_capacity = 64usize;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:particle-instances"),
            size: (instance_capacity * size_of::<SpriteInstanceGpu>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("engine-render:particle-sampler"),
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
        Self {
            material_layout: layout,
            alpha_pipeline,
            additive_pipeline,
            quad_buffer,
            instance_buffer,
            instance_capacity,
            sampler,
            signature: None,
            materials: Vec::new(),
            batches: Vec::new(),
            instances_gpu: Vec::new(),
            stats_draws: 0,
        }
    }

    /// Number of sprite instances submitted in the last prepared frame.
    pub fn instance_count(&self) -> usize {
        self.stats_draws
    }

    /// Number of draw batches submitted in the last prepared frame.
    pub fn batch_count(&self) -> usize {
        self.batches.len()
    }

    fn sync_materials(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        materials: &[SpriteCardMaterial],
    ) {
        let signature: Vec<MaterialSignature> = materials
            .iter()
            .map(|m| MaterialSignature {
                name: m.name.clone(),
                width: m.texture.width,
                height: m.texture.height,
                len: m.texture.rgba8.len(),
                params: m.params,
            })
            .collect();
        if self.signature.as_ref() == Some(&signature) {
            return;
        }
        self.signature = Some(signature);
        self.materials.clear();
        for material in materials {
            let uploaded = super::upload_rgba8(
                device,
                queue,
                material.texture.width,
                material.texture.height,
                &material.texture.rgba8,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                "engine-render:sprite-card-texture",
            );
            let Some(texture) = uploaded else {
                self.materials.push(None);
                continue;
            };
            let uniform_data = material_uniform(&material.params);
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("engine-render:particle-material"),
                contents: bytemuck::bytes_of(&uniform_data),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("engine-render:particle-material-bind-group"),
                layout: &self.material_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&texture.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            });
            self.materials.push(Some(UploadedMaterial {
                bind_group,
                params: material.params,
                uniform,
                texture,
            }));
        }
    }

    /// Upload materials if changed and rebuild the per-frame dynamic instance
    /// buffer for `frame`. Must be called before encoding the frame.
    pub fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &ParticleFrame<'_>,
        camera: &Camera,
    ) {
        self.sync_materials(device, queue, frame.materials);
        self.batches.clear();
        self.instances_gpu.clear();
        self.stats_draws = 0;
        if frame.draws.is_empty() || frame.materials.is_empty() {
            return;
        }
        let eye = camera.eye;
        let mut order: Vec<(u32, f32, usize)> = Vec::with_capacity(frame.draws.len());
        for (idx, draw) in frame.draws.iter().enumerate() {
            if draw.size <= 0.0
                || !draw.size.is_finite()
                || !draw.pos.iter().all(|v| v.is_finite())
                || draw.alpha <= 0.0
            {
                continue;
            }
            let material = draw.material as usize;
            if material >= frame.materials.len()
                || self
                    .materials
                    .get(material)
                    .and_then(Option::as_ref)
                    .is_none()
            {
                continue;
            }
            let dx = draw.pos[0] - eye.x;
            let dy = draw.pos[1] - eye.y;
            let dz = draw.pos[2] - eye.z;
            let depth2 = dx * dx + dy * dy + dz * dz;
            order.push((
                draw.material,
                if depth2.is_finite() { depth2 } else { 0.0 },
                idx,
            ));
        }
        if order.is_empty() {
            return;
        }
        // Group by material, back-to-front within each material bucket.
        order.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        self.instances_gpu.reserve(order.len());
        for (_, _, idx) in order {
            let draw = &frame.draws[idx];
            let start = self.instances_gpu.len() as u32;
            let material = draw.material as usize;
            let orientation = draw.orientation_type as f32;
            self.instances_gpu.push(SpriteInstanceGpu {
                center_size: [draw.pos[0], draw.pos[1], draw.pos[2], draw.size],
                rot_orient_blend: [draw.rotation, orientation, draw.blend0, draw.blend1],
                color_alpha: [draw.color[0], draw.color[1], draw.color[2], draw.alpha],
                uv0: draw.uv[0],
                uv1: draw.uv[1],
                uv2: draw.uv[2],
                uv3: draw.uv[3],
                uv4: draw.uv[4],
            });
            match self.batches.last_mut() {
                Some(batch) if batch.material == material && batch.start + batch.count == start => {
                    batch.count += 1;
                }
                _ => self.batches.push(DrawBatch {
                    material,
                    start,
                    count: 1,
                }),
            }
        }
        self.stats_draws = self.instances_gpu.len();
        if self.instances_gpu.is_empty() {
            return;
        }
        if self.instances_gpu.len() > self.instance_capacity {
            let capacity = self.instances_gpu.len().next_power_of_two().max(64);
            self.instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("engine-render:particle-instances"),
                size: (capacity * size_of::<SpriteInstanceGpu>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.instance_capacity = capacity;
        }
        queue.write_buffer(
            &self.instance_buffer,
            0,
            bytemuck::cast_slice(&self.instances_gpu),
        );
    }

    /// Draw the prepared frame into `pass` (assumes the shared uniform bind
    /// group is group 0; this method binds it itself).
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        uniform_bind_group: &'a wgpu::BindGroup,
    ) {
        if self.batches.is_empty() {
            return;
        }
        pass.set_bind_group(0, uniform_bind_group, &[]);
        pass.set_vertex_buffer(0, self.quad_buffer.slice(..));
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        let mut last_additive: Option<bool> = None;
        for batch in &self.batches {
            let Some(material) = self.materials.get(batch.material).and_then(Option::as_ref) else {
                continue;
            };
            let additive = material.params.additive;
            if last_additive != Some(additive) {
                pass.set_pipeline(if additive {
                    &self.additive_pipeline
                } else {
                    &self.alpha_pipeline
                });
                last_additive = Some(additive);
            }
            pass.set_bind_group(1, &material.bind_group, &[]);
            pass.draw(0..6, batch.start..batch.start + batch.count);
        }
    }
}

/// Begin and encode the particle render pass (color/depth loaded, depth
/// tested, no depth write) if the prepared frame has any draws.
pub(crate) fn encode_particle_pass(
    encoder: &mut wgpu::CommandEncoder,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    uniform_bind_group: &wgpu::BindGroup,
    particles: &ParticleRenderer,
) {
    if particles.batches.is_empty() {
        return;
    }
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("engine-render:particles"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    particles.draw(&mut pass, uniform_bind_group);
}

/// Convenience list of materials keyed by normalized name (helpers for the
/// host to deduplicate particle and entity-sprite materials).
#[derive(Debug, Default)]
pub struct SpriteCardMaterialSet {
    pub materials: Vec<SpriteCardMaterial>,
    index: HashMap<String, u32>,
}

impl SpriteCardMaterialSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert (or fetch existing) material for `name`.
    pub fn insert(&mut self, name: &str, texture: TextureData, params: SpriteCardParams) -> u32 {
        let key = format!(
            "{}|{:?}",
            name.to_ascii_lowercase().replace('\\', "/"),
            params
        );
        if let Some(&idx) = self.index.get(&key) {
            return idx;
        }
        let idx = self.materials.len() as u32;
        self.index.insert(key, idx);
        self.materials.push(SpriteCardMaterial {
            name: name.to_string(),
            texture,
            params,
        });
        idx
    }

    pub fn len(&self) -> usize {
        self.materials.len()
    }

    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }
}
