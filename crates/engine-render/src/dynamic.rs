//! Dynamic model pass: movable static meshes (NPCs, runtime-spawned props).
//!
//! Kept in its own module (with `dynamic_model.wgsl`) so the static scene
//! cache in `lib.rs` stays untouched apart from constructing one
//! [`DynamicModelRenderer`] and calling its prepare / encode helpers. Each
//! model's geometry is uploaded once (cached by signature); per frame only a
//! small instance buffer (model matrix + tint per instance) is uploaded and
//! drawn instanced. A separate opaque render pass loads the depth buffer
//! after the static world pass, so models are occluded by world geometry
//! and sort among themselves by depth.

use bytemuck::{Pod, Zeroable};
use engine_core::scene::{DynamicLights, TextureData};
use glam::Mat4;
use wgpu::util::DeviceExt;

use super::material_fx::DynamicLightsUniform;

/// One material submesh of a dynamic model.
#[derive(Debug, Clone)]
pub struct DynamicModelMesh {
    pub material: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Upload-ready sRGB base texture; `None` renders a flat white texel
    /// multiplied by `color`.
    pub texture: Option<TextureData>,
    /// Linear RGB mesh colour multiplied with the texture and instance tint.
    pub color: [f32; 3],
}

/// One cacheable dynamic model (e.g. a zombie LOD0 mesh set).
#[derive(Debug, Clone)]
pub struct DynamicModel {
    /// Stable cache key (model path or placeholder name).
    pub key: String,
    /// Bump when mesh/texture content changes for the same key.
    pub revision: u64,
    pub meshes: Vec<DynamicModelMesh>,
}

/// One instance to draw this frame.
#[derive(Debug, Clone, Copy)]
pub struct DynamicModelInstance {
    /// Index into [`DynamicModelFrame::models`].
    pub model: u32,
    pub transform: Mat4,
    /// Per-instance linear RGB tint (white = unmodified; useful for debug
    /// highlight / damage flash).
    pub tint: [f32; 3],
}

impl Default for DynamicModelInstance {
    fn default() -> Self {
        Self {
            model: 0,
            transform: Mat4::IDENTITY,
            tint: [1.0, 1.0, 1.0],
        }
    }
}

/// Map-sampled per-instance lighting for one dynamic model instance.
///
/// Matches the static-prop lighting path: `ambient` is the leaf ambient
/// light cube in face order `+x, -x, +y, -y, +z, -z` (evaluated per
/// fragment along the model normal with the same squared-weight blend as
/// `engine_world::lighting::AmbientCube::directional`), `dynamic_lights`
/// is the top-4 P6 world-light cache at the instance origin, and
/// `sun_scale` scales direct `env_sun` diffuse (callers fold a rough
/// interior/occlusion factor into it from the ambient cube). `emissive`
/// adds `albedo * emissive` after lighting for self-lit effect props
/// (projectiles, etc.). `Default` is a zero-light (black) entry; frames
/// with an empty `lighting` slice keep the legacy shader fallback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicModelLighting {
    pub ambient: [[f32; 3]; 6],
    pub dynamic_lights: DynamicLights,
    pub sun_scale: f32,
    pub half_lambert: bool,
    pub emissive: f32,
}

impl Default for DynamicModelLighting {
    fn default() -> Self {
        Self {
            ambient: [[0.0; 3]; 6],
            dynamic_lights: DynamicLights::default(),
            sun_scale: 0.0,
            half_lambert: false,
            emissive: 0.0,
        }
    }
}

impl DynamicModelLighting {
    /// Uniform emissive lighting for projectiles / explosion effect props
    /// that must stay visible regardless of the ambient level.
    pub fn emissive(scale: f32) -> Self {
        Self {
            emissive: if scale.is_finite() {
                scale.clamp(0.0, 4.0)
            } else {
                1.0
            },
            ..Self::default()
        }
    }
}

/// All dynamic model content for one frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct DynamicModelFrame<'a> {
    pub models: &'a [DynamicModel],
    pub instances: &'a [DynamicModelInstance],
    /// Optional per-instance lighting parallel to `instances`. Empty (or
    /// missing entries) keeps the legacy ambient-constant shader path for
    /// that instance; entries enable map ambient-cube + P6 light shading.
    pub lighting: &'a [DynamicModelLighting],
    /// Black fade overlay alpha (`0.0` = none, `1.0` = full black), drawn
    /// after all scene/particle passes. Used by intro/cinematic sequences.
    pub fade: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FadeParams {
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ModelVertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceGpu {
    /// Model matrix columns.
    cols: [[f32; 4]; 4],
    /// RGB tint, A alpha multiplier.
    tint: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    color: [f32; 4],
}

/// Per-instance map lighting GPU record (matches the WGSL `InstanceLight`
/// struct in `dynamic_model.wgsl`, group 2 binding 0): 6 ambient faces,
/// the top-4 P6 world lights and `params = (has_lighting, sun_scale,
/// half_lambert, emissive)`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceLightGpu {
    ambient: [[f32; 4]; 6],
    lights: DynamicLightsUniform,
    params: [f32; 4],
}

const INSTANCE_LIGHT_BYTES: u64 = size_of::<InstanceLightGpu>() as u64;

struct UploadedMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    bind_group: wgpu::BindGroup,
    _uniform: wgpu::Buffer,
    _texture: super::UploadedTexture,
}

struct UploadedModel {
    meshes: Vec<UploadedMesh>,
}

struct DrawBatch {
    model: usize,
    mesh: usize,
    start: u32,
    count: u32,
}

fn hash_bytes(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn hash_u64(hash: &mut u64, value: u64) {
    hash_bytes(hash, &value.to_le_bytes());
}

/// Allocation-free structural digest for the per-frame dynamic model
/// palette (avoids cloning every model/mesh/texture key string each frame).
fn model_signature_hash(models: &[DynamicModel]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    hash_u64(&mut hash, models.len() as u64);
    for model in models {
        hash_bytes(&mut hash, model.key.as_bytes());
        hash_u64(&mut hash, model.revision);
        hash_u64(&mut hash, model.meshes.len() as u64);
        for mesh in &model.meshes {
            hash_bytes(&mut hash, mesh.material.as_bytes());
            hash_u64(&mut hash, mesh.positions.len() as u64);
            hash_u64(&mut hash, mesh.normals.len() as u64);
            hash_u64(&mut hash, mesh.uv.len() as u64);
            hash_u64(&mut hash, mesh.indices.len() as u64);
            if let Some(texture) = &mesh.texture {
                hash_bytes(&mut hash, texture.name.as_bytes());
                hash_u64(&mut hash, u64::from(texture.width));
                hash_u64(&mut hash, u64::from(texture.height));
                hash_u64(&mut hash, texture.rgba8.len() as u64);
                hash_u64(&mut hash, texture.mips.len() as u64);
            } else {
                hash_u64(&mut hash, u64::MAX);
            }
            for channel in mesh.color {
                hash_u64(&mut hash, u64::from(channel.to_bits()));
            }
        }
    }
    hash
}

pub struct DynamicModelRenderer {
    material_layout: wgpu::BindGroupLayout,
    lighting_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    fade_pipeline: wgpu::RenderPipeline,
    fade_uniform: wgpu::Buffer,
    fade_bind_group: wgpu::BindGroup,
    fade_alpha: f32,
    sampler: wgpu::Sampler,
    signature_hash: Option<u64>,
    models: Vec<UploadedModel>,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    instances_gpu: Vec<InstanceGpu>,
    lighting_buffer: wgpu::Buffer,
    lighting_bind_group: wgpu::BindGroup,
    lighting_capacity: usize,
    batches: Vec<DrawBatch>,
    white_texture: TextureData,
}

impl DynamicModelRenderer {
    pub(crate) fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        uniform_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:dynamic-material-layout"),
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
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let lighting_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:dynamic-lighting-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("engine-render:dynamic-pipeline-layout"),
            bind_group_layouts: &[
                Some(uniform_layout),
                Some(&material_layout),
                Some(&lighting_layout),
            ],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine-render:dynamic-model"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("scene_common.wgsl"),
                    "\n",
                    include_str!("dynamic_model.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("engine-render:dynamic-model-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ModelVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 12,
                                shader_location: 1,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 24,
                                shader_location: 2,
                            },
                        ],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<InstanceGpu>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x4,
                                offset: 0,
                                shader_location: 3,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x4,
                                offset: 16,
                                shader_location: 4,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x4,
                                offset: 32,
                                shader_location: 5,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x4,
                                offset: 48,
                                shader_location: 6,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x4,
                                offset: 64,
                                shader_location: 7,
                            },
                        ],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: super::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let fade_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:fade-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let fade_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("engine-render:fade-pipeline-layout"),
            bind_group_layouts: &[Some(&fade_layout)],
            immediate_size: 0,
        });
        let fade_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("engine-render:fade-pipeline"),
            layout: Some(&fade_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fade"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_fade"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState {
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
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let fade_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:fade-uniform"),
            size: size_of::<FadeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fade_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-render:fade-bind-group"),
            layout: &fade_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: fade_uniform.as_entire_binding(),
            }],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("engine-render:dynamic-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        let instance_capacity = 64usize;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:dynamic-instances"),
            size: (instance_capacity * size_of::<InstanceGpu>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lighting_capacity = 64usize;
        let lighting_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:dynamic-lighting"),
            size: lighting_capacity as u64 * INSTANCE_LIGHT_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lighting_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-render:dynamic-lighting-bind-group"),
            layout: &lighting_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: lighting_buffer.as_entire_binding(),
            }],
        });
        Self {
            material_layout,
            lighting_layout,
            pipeline,
            fade_pipeline,
            fade_uniform,
            fade_bind_group,
            fade_alpha: 0.0,
            sampler,
            signature_hash: None,
            models: Vec::new(),
            instance_buffer,
            instance_capacity,
            instances_gpu: Vec::new(),
            lighting_buffer,
            lighting_bind_group,
            lighting_capacity,
            batches: Vec::new(),
            white_texture: TextureData {
                name: "dynamic-white".to_string(),
                width: 1,
                height: 1,
                rgba8: vec![255, 255, 255, 255],
                mips: Vec::new(),
            },
        }
    }

    fn instance_light_gpu(lighting: Option<&DynamicModelLighting>) -> InstanceLightGpu {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let Some(lighting) = lighting else {
            return InstanceLightGpu {
                ambient: [[0.0; 4]; 6],
                lights: DynamicLightsUniform::disabled(),
                params: [0.0; 4],
            };
        };
        let mut ambient = [[0.0f32; 4]; 6];
        for (dst, face) in ambient.iter_mut().zip(lighting.ambient.iter()) {
            *dst = [
                finite(face[0], 0.0).max(0.0),
                finite(face[1], 0.0).max(0.0),
                finite(face[2], 0.0).max(0.0),
                0.0,
            ];
        }
        InstanceLightGpu {
            ambient,
            lights: DynamicLightsUniform::from_lights(Some(&lighting.dynamic_lights)),
            params: [
                1.0,
                finite(lighting.sun_scale, 0.0).clamp(0.0, 8.0),
                if lighting.half_lambert { 1.0 } else { 0.0 },
                finite(lighting.emissive, 0.0).clamp(0.0, 8.0),
            ],
        }
    }

    /// Number of model instances submitted in the last prepared frame.
    pub fn instance_count(&self) -> usize {
        self.instances_gpu.len()
    }

    /// Number of draw batches submitted in the last prepared frame.
    pub fn batch_count(&self) -> usize {
        self.batches.len()
    }

    fn sync_models(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, models: &[DynamicModel]) {
        let signature = model_signature_hash(models);
        if self.signature_hash == Some(signature) {
            return;
        }
        self.signature_hash = Some(signature);
        self.models.clear();
        for model in models {
            let mut uploaded_meshes = Vec::new();
            for mesh in &model.meshes {
                if mesh.positions.is_empty() || mesh.indices.is_empty() {
                    continue;
                }
                let vertex_count = mesh.positions.len();
                let mut vertices = Vec::with_capacity(vertex_count);
                for (i, position) in mesh.positions.iter().enumerate() {
                    let normal = mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 0.0]);
                    let uv = mesh.uv.get(i).copied().unwrap_or([0.0, 0.0]);
                    let position = if position.iter().all(|v| v.is_finite()) {
                        *position
                    } else {
                        [0.0, 0.0, 0.0]
                    };
                    let normal = if normal.iter().all(|v| v.is_finite()) {
                        normal
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    let uv = if uv.iter().all(|v| v.is_finite()) {
                        uv
                    } else {
                        [0.0, 0.0]
                    };
                    vertices.push(ModelVertex {
                        position,
                        normal,
                        uv,
                    });
                }
                let indices: Vec<u32> = mesh
                    .indices
                    .iter()
                    .copied()
                    .filter(|&i| (i as usize) < vertex_count)
                    .collect();
                if indices.len() < 3 {
                    continue;
                }
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("engine-render:dynamic-vertices"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("engine-render:dynamic-indices"),
                    contents: bytemuck::cast_slice(&indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                let texture_data = mesh.texture.as_ref().unwrap_or(&self.white_texture);
                let texture = match super::upload_rgba8(
                    device,
                    queue,
                    texture_data.width,
                    texture_data.height,
                    &texture_data.rgba8,
                    wgpu::TextureFormat::Rgba8UnormSrgb,
                    "engine-render:dynamic-texture",
                ) {
                    Some(texture) => texture,
                    None => continue,
                };
                let color = [
                    mesh.color[0].clamp(0.0, 4.0),
                    mesh.color[1].clamp(0.0, 4.0),
                    mesh.color[2].clamp(0.0, 4.0),
                    1.0,
                ];
                let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("engine-render:dynamic-material"),
                    contents: bytemuck::bytes_of(&MaterialUniform { color }),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("engine-render:dynamic-material-bind-group"),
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
                uploaded_meshes.push(UploadedMesh {
                    vertex_buffer,
                    index_buffer,
                    index_count: indices.len() as u32,
                    bind_group,
                    _uniform: uniform,
                    _texture: texture,
                });
            }
            self.models.push(UploadedModel {
                meshes: uploaded_meshes,
            });
        }
    }

    /// Upload changed models and build the per-frame instance buffer.
    /// Must be called before encoding the frame.
    pub fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &DynamicModelFrame<'_>,
    ) {
        let fade = if frame.fade.is_finite() {
            frame.fade.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.fade_alpha = fade;
        if fade > 0.0 {
            let params = FadeParams {
                color: [0.0, 0.0, 0.0, fade],
            };
            queue.write_buffer(&self.fade_uniform, 0, bytemuck::bytes_of(&params));
        }
        self.sync_models(device, queue, frame.models);
        self.instances_gpu.clear();
        self.batches.clear();
        if frame.instances.is_empty() || self.models.is_empty() {
            return;
        }
        // Group instances by model, preserving instance order for determinism.
        let mut order: Vec<Vec<usize>> = vec![Vec::new(); self.models.len()];
        for (index, instance) in frame.instances.iter().enumerate() {
            let model_index = instance.model as usize;
            if model_index >= self.models.len() || self.models[model_index].meshes.is_empty() {
                continue;
            }
            if !instance
                .transform
                .to_cols_array()
                .iter()
                .all(|v| v.is_finite())
            {
                continue;
            }
            order[model_index].push(index);
        }
        let mut lighting_gpu: Vec<InstanceLightGpu> = Vec::new();
        for (model_index, indices) in order.iter().enumerate() {
            if indices.is_empty() {
                continue;
            }
            let mesh_count = self.models[model_index].meshes.len();
            for mesh_index in 0..mesh_count {
                let start = self.instances_gpu.len() as u32;
                for &instance_index in indices {
                    let instance = &frame.instances[instance_index];
                    // `to_cols_array_2d` is [column][row]; WGSL `mat4x4`
                    // constructs from four column vec4s in the same order.
                    let matrix_cols = instance.transform.to_cols_array_2d();
                    let tint = [
                        instance.tint[0].clamp(0.0, 4.0),
                        instance.tint[1].clamp(0.0, 4.0),
                        instance.tint[2].clamp(0.0, 4.0),
                        1.0,
                    ];
                    self.instances_gpu.push(InstanceGpu {
                        cols: matrix_cols,
                        tint,
                    });
                    lighting_gpu.push(Self::instance_light_gpu(frame.lighting.get(instance_index)));
                }
                let count = self.instances_gpu.len() as u32 - start;
                if count > 0 {
                    self.batches.push(DrawBatch {
                        model: model_index,
                        mesh: mesh_index,
                        start,
                        count,
                    });
                }
            }
        }
        if self.instances_gpu.is_empty() {
            return;
        }
        if self.instances_gpu.len() > self.instance_capacity {
            let capacity = self.instances_gpu.len().next_power_of_two().max(64);
            self.instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("engine-render:dynamic-instances"),
                size: (capacity * size_of::<InstanceGpu>()) as u64,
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
        if lighting_gpu.len() > self.lighting_capacity {
            let capacity = lighting_gpu.len().next_power_of_two().max(64);
            self.lighting_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("engine-render:dynamic-lighting"),
                size: capacity as u64 * INSTANCE_LIGHT_BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.lighting_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("engine-render:dynamic-lighting-bind-group"),
                layout: &self.lighting_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.lighting_buffer.as_entire_binding(),
                }],
            });
            self.lighting_capacity = capacity;
        }
        queue.write_buffer(
            &self.lighting_buffer,
            0,
            bytemuck::cast_slice(&lighting_gpu),
        );
    }

    fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        uniform_bind_group: &'a wgpu::BindGroup,
    ) {
        if self.batches.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, uniform_bind_group, &[]);
        pass.set_bind_group(2, &self.lighting_bind_group, &[]);
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        for batch in &self.batches {
            let Some(model) = self.models.get(batch.model) else {
                continue;
            };
            let Some(mesh) = model.meshes.get(batch.mesh) else {
                continue;
            };
            pass.set_bind_group(1, &mesh.bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(
                0..mesh.index_count,
                0,
                batch.start..batch.start + batch.count,
            );
        }
    }
}

/// Encode the screen-space fade overlay if `fade_alpha > 0`. Called after
/// all world/particle passes so the black overlay covers everything.
pub(crate) fn encode_fade_pass(
    encoder: &mut wgpu::CommandEncoder,
    color_view: &wgpu::TextureView,
    dynamic: &DynamicModelRenderer,
) {
    if dynamic.fade_alpha <= 0.001 {
        return;
    }
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("engine-render:fade-overlay"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&dynamic.fade_pipeline);
    pass.set_bind_group(0, &dynamic.fade_bind_group, &[]);
    pass.draw(0..3, 0..1);
}

/// Encode the dynamic model pass (color/depth loaded, depth tested and
/// written) if the prepared frame has any draws.
pub(crate) fn encode_dynamic_pass(
    encoder: &mut wgpu::CommandEncoder,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    uniform_bind_group: &wgpu::BindGroup,
    dynamic: &DynamicModelRenderer,
) {
    if dynamic.batches.is_empty() {
        return;
    }
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("engine-render:dynamic-models"),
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
    dynamic.draw(&mut pass, uniform_bind_group);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_signature_tracks_content_changes() {
        let texture = TextureData {
            name: "t".to_string(),
            width: 1,
            height: 1,
            rgba8: vec![255, 255, 255, 255],
            mips: Vec::new(),
        };
        let model = DynamicModel {
            key: "m".to_string(),
            revision: 1,
            meshes: vec![DynamicModelMesh {
                material: "mat".to_string(),
                positions: vec![[0.0; 3]; 3],
                normals: vec![[0.0, 0.0, 1.0]; 3],
                uv: vec![[0.0, 0.0]; 3],
                indices: vec![0, 1, 2],
                texture: Some(texture),
                color: [1.0, 1.0, 1.0],
            }],
        };
        let sig1 = model_signature_hash(std::slice::from_ref(&model));
        assert_eq!(sig1, model_signature_hash(std::slice::from_ref(&model)));
        let mut changed = model.clone();
        changed.revision = 2;
        assert_ne!(sig1, model_signature_hash(&[changed]));
    }
}
