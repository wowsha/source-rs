//! Runtime impact decal pass (bullet holes / scorch marks).
//!
//! Kept in its own module so the static scene cache in `lib.rs` only grows
//! one renderer field and one pass call. The CPU expands each world-space
//! [`engine_core::scene::ImpactDecal`] into a surface-oriented quad lifted
//! along its normal, selects a tile of a small procedural decal atlas and
//! uploads a single dynamic vertex buffer per frame. Two pipelines share
//! the shader: alpha blending for holes/punctures/burns and multiplicative
//! `DecalModulate` blending for scorch marks. Both depth-test (`LessEqual`)
//! without depth writes.

use bytemuck::{Pod, Zeroable};
use engine_core::scene::{
    ImpactDecal, ImpactDecalAtlas, ImpactDecalBlend, ImpactDecalKind, RenderScene,
};
use glam::Vec3;

use super::{ALPHA_BLEND, MODULATE_BLEND};

const ATLAS_TILE: u32 = 64;
const ATLAS_COLS: u32 = 4;
const ATLAS_ROWS: u32 = 2;
const DECAL_NORMAL_OFFSET: f32 = 0.35;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DecalVertex {
    position: [f32; 3],
    uv: [f32; 2],
    color: [f32; 4],
}

/// GPU/CPU state for one renderer's runtime impact decals.
pub struct ImpactDecalRenderer {
    alpha_pipeline: wgpu::RenderPipeline,
    modulate_pipeline: wgpu::RenderPipeline,
    texture_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    texture_bind_group: wgpu::BindGroup,
    #[allow(dead_code)]
    texture: super::UploadedTexture,
    /// Content revision of the shipped atlas currently uploaded; `None` means
    /// the procedural fallback atlas is bound.
    atlas_revision: Option<u64>,
    /// UV rects for the uploaded shipped atlas (indexed by kind + variant).
    atlas_uv_rects: [Vec<[f32; 4]>; ImpactDecalKind::COUNT],
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    modulate_count: u32,
    alpha_count: u32,
}

impl ImpactDecalRenderer {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
        uniform_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:impact-decal-texture-layout"),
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("engine-render:impact-decal-pipeline-layout"),
            bind_group_layouts: &[Some(uniform_layout), Some(&texture_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine-render:impact-decal"),
            source: wgpu::ShaderSource::Wgsl(include_str!("impact_decal.wgsl").into()),
        });
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<DecalVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 20,
                    shader_location: 2,
                },
            ],
        };
        let make_decal_pipeline =
            |label: &'static str, entry: &'static str, blend: wgpu::BlendState| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[Some(vertex_layout.clone())],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: color_format,
                            blend: Some(blend),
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
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };
        let alpha_pipeline =
            make_decal_pipeline("engine-render:impact-decal-alpha", "fs_alpha", ALPHA_BLEND);
        let modulate_pipeline = make_decal_pipeline(
            "engine-render:impact-decal-modulate",
            "fs_modulate",
            MODULATE_BLEND,
        );
        let texture = super::upload_rgba8(
            device,
            queue,
            ATLAS_TILE * ATLAS_COLS,
            ATLAS_TILE * ATLAS_ROWS,
            &decal_atlas_rgba8(),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "engine-render:impact-decal-atlas",
        )
        .expect("procedural decal atlas uploads");
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("engine-render:impact-decal-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 0.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        let texture_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-render:impact-decal-bind-group"),
            layout: &texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let vertex_capacity = 256usize;
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:impact-decals"),
            size: (vertex_capacity * size_of::<DecalVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            alpha_pipeline,
            modulate_pipeline,
            texture_layout,
            sampler,
            texture_bind_group,
            texture,
            atlas_revision: None,
            atlas_uv_rects: Default::default(),
            vertex_buffer,
            vertex_capacity,
            modulate_count: 0,
            alpha_count: 0,
        }
    }

    fn bind_texture(&mut self, device: &wgpu::Device, texture: super::UploadedTexture) {
        self.texture_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-render:impact-decal-bind-group"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.texture = texture;
    }

    /// Upload the packed real decal atlas when the scene carries one (or
    /// restore the procedural fallback when it does not) and expand the
    /// scene's decals into world-space quads. Called once per frame.
    pub fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &RenderScene,
    ) {
        if let Some(atlas) = scene.impact_decal_atlas.as_ref() {
            if self.atlas_revision != Some(atlas.revision) {
                self.upload_atlas(device, queue, atlas);
            }
        } else if self.atlas_revision.is_some()
            && let Some(fallback) = super::upload_rgba8(
                device,
                queue,
                ATLAS_TILE * ATLAS_COLS,
                ATLAS_TILE * ATLAS_ROWS,
                &decal_atlas_rgba8(),
                wgpu::TextureFormat::Rgba8UnormSrgb,
                "engine-render:impact-decal-fallback-atlas",
            )
        {
            self.bind_texture(device, fallback);
            self.atlas_revision = None;
            self.atlas_uv_rects = Default::default();
        }
        let use_atlas = self.atlas_revision.is_some();
        let mut modulate = Vec::new();
        let mut alpha = Vec::new();
        for decal in &scene.impact_decals {
            append_decal_vertices(
                decal,
                use_atlas.then_some(&self.atlas_uv_rects),
                &mut modulate,
                &mut alpha,
            );
        }
        self.modulate_count = modulate.len() as u32;
        self.alpha_count = alpha.len() as u32;
        if modulate.is_empty() && alpha.is_empty() {
            return;
        }
        let total = modulate.len() + alpha.len();
        let mut vertices = Vec::with_capacity(total);
        vertices.extend_from_slice(&modulate);
        vertices.extend_from_slice(&alpha);
        if total > self.vertex_capacity {
            let capacity = total.next_power_of_two().max(256);
            self.vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("engine-render:impact-decals"),
                size: (capacity * size_of::<DecalVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vertex_capacity = capacity;
        }
        queue.write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&vertices));
    }

    fn upload_atlas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas: &ImpactDecalAtlas,
    ) {
        let tex = &atlas.texture;
        let Some(uploaded) = super::upload_rgba8(
            device,
            queue,
            tex.width,
            tex.height,
            &tex.rgba8,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "engine-render:impact-decal-atlas-shipped",
        ) else {
            return;
        };
        self.bind_texture(device, uploaded);
        self.atlas_revision = Some(atlas.revision);
        self.atlas_uv_rects = atlas.uv_rects.clone();
    }

    #[cfg(test)]
    pub fn using_shipped_atlas(&self) -> bool {
        self.atlas_revision.is_some()
    }

    pub fn draw_count(&self) -> u32 {
        (self.modulate_count + self.alpha_count) / 6
    }

    fn encode<'a>(
        &'a self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        uniforms: &'a wgpu::BindGroup,
    ) {
        let total = self.modulate_count + self.alpha_count;
        if total == 0 || total % 6 != 0 {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("engine-render:impact-decals"),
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
        pass.set_bind_group(0, uniforms, &[]);
        pass.set_bind_group(1, &self.texture_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        if self.modulate_count > 0 {
            pass.set_pipeline(&self.modulate_pipeline);
            pass.draw(0..self.modulate_count, 0..1);
        }
        if self.alpha_count > 0 {
            pass.set_pipeline(&self.alpha_pipeline);
            pass.draw(self.modulate_count..total, 0..1);
        }
    }
}

/// Encode the impact decal pass after the scene/translucent/skinned passes
/// and before particles when the prepared frame has any quads.
pub(crate) fn encode_decal_pass(
    encoder: &mut wgpu::CommandEncoder,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    uniform_bind_group: &wgpu::BindGroup,
    renderer: &ImpactDecalRenderer,
) {
    renderer.encode(encoder, color_view, depth_view, uniform_bind_group);
}

fn append_decal_vertices(
    decal: &ImpactDecal,
    atlas_uv_rects: Option<&[Vec<[f32; 4]>; ImpactDecalKind::COUNT]>,
    modulate: &mut Vec<DecalVertex>,
    alpha: &mut Vec<DecalVertex>,
) {
    if !decal.position.iter().all(|v| v.is_finite())
        || !decal.normal.iter().all(|v| v.is_finite())
        || !decal.color.iter().all(|v| v.is_finite())
        || !decal.size.is_finite()
        || !decal.alpha.is_finite()
        || decal.size <= 0.0
        || decal.alpha <= 0.0
    {
        return;
    }
    let normal = Vec3::from_array(decal.normal);
    let nlen = normal.length();
    if nlen <= 1e-6 {
        return;
    }
    let normal = normal / nlen;
    let mut tangent = Vec3::from_array(decal.tangent);
    tangent -= normal * normal.dot(tangent);
    if tangent.length() <= 1e-5 {
        let helper = if normal.z.abs() > 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        tangent = normal.cross(helper);
    }
    let tlen = tangent.length();
    if tlen <= 1e-6 {
        return;
    }
    let tangent = tangent / tlen;
    let bitangent = normal.cross(tangent);
    let (sin_r, cos_r) = decal.rotation.sin_cos();
    let axis_u = tangent * cos_r + bitangent * sin_r;
    let axis_v = tangent * -sin_r + bitangent * cos_r;
    let center = Vec3::from_array(decal.position) + normal * DECAL_NORMAL_OFFSET;
    let size = decal.size.clamp(0.05, 512.0);
    let corners = [
        center - axis_u * size - axis_v * size,
        center + axis_u * size - axis_v * size,
        center + axis_u * size + axis_v * size,
        center - axis_u * size + axis_v * size,
    ];
    let local_uv = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let uv_rect = if let Some(kind_rects) = atlas_uv_rects {
        let rects = &kind_rects[decal.kind.index()];
        if rects.is_empty() {
            return;
        }
        let variant = (decal.variant as usize).min(rects.len() - 1);
        Some(rects[variant])
    } else {
        let (col, row) = atlas_cell(decal.kind);
        let u0 = col as f32 / ATLAS_COLS as f32;
        let v0 = row as f32 / ATLAS_ROWS as f32;
        let du = 1.0 / ATLAS_COLS as f32;
        let dv = 1.0 / ATLAS_ROWS as f32;
        Some([u0, v0, u0 + du, v0 + dv])
    };
    let Some([u0, v0, u1, v1]) = uv_rect else {
        return;
    };
    let color = [
        decal.color[0].clamp(0.0, 4.0),
        decal.color[1].clamp(0.0, 4.0),
        decal.color[2].clamp(0.0, 4.0),
        decal.alpha.clamp(0.0, 1.0),
    ];
    let order = [0usize, 1, 2, 0, 2, 3];
    let out = match decal.blend {
        ImpactDecalBlend::Alpha => alpha,
        ImpactDecalBlend::Modulate => modulate,
    };
    for &i in &order {
        let suv = local_uv[i];
        out.push(DecalVertex {
            position: corners[i].to_array(),
            uv: [u0 + suv[0] * (u1 - u0), v0 + suv[1] * (v1 - v0)],
            color,
        });
    }
}

fn atlas_cell(kind: ImpactDecalKind) -> (u32, u32) {
    match kind {
        ImpactDecalKind::Bullet => (0, 0),
        ImpactDecalKind::Shotgun => (1, 0),
        ImpactDecalKind::Crossbow => (2, 0),
        ImpactDecalKind::Energy => (3, 0),
        ImpactDecalKind::Scorch => (0, 1),
    }
}

/// Deterministic procedural 4x2 atlas: bullet hole, shotgun pellet cluster,
/// crossbow puncture/cracks, AR2 energy burn and explosion scorch.
fn decal_atlas_rgba8() -> Vec<u8> {
    let width = ATLAS_TILE * ATLAS_COLS;
    let height = ATLAS_TILE * ATLAS_ROWS;
    let mut out = vec![0u8; (width * height * 4) as usize];
    for kind in [
        ImpactDecalKind::Bullet,
        ImpactDecalKind::Shotgun,
        ImpactDecalKind::Crossbow,
        ImpactDecalKind::Energy,
        ImpactDecalKind::Scorch,
    ] {
        let (col, row) = atlas_cell(kind);
        for y in 0..ATLAS_TILE {
            for x in 0..ATLAS_TILE {
                let u = (x as f32 + 0.5) / ATLAS_TILE as f32 * 2.0 - 1.0;
                let v = (y as f32 + 0.5) / ATLAS_TILE as f32 * 2.0 - 1.0;
                let rgba = decal_pixel(kind, u, v);
                let px = col * ATLAS_TILE + x;
                let py = row * ATLAS_TILE + y;
                let idx = ((py * width + px) * 4) as usize;
                out[idx..idx + 4].copy_from_slice(&rgba);
            }
        }
    }
    out
}

fn decal_pixel(kind: ImpactDecalKind, u: f32, v: f32) -> [u8; 4] {
    let r = (u * u + v * v).sqrt();
    let theta = v.atan2(u);
    match kind {
        ImpactDecalKind::Bullet => {
            let edge = 0.33 + 0.035 * (theta * 5.0).sin() + 0.02 * (theta * 11.0 + 1.3).sin();
            if r < edge {
                let shade = (18.0 + 14.0 * (r / edge)).clamp(0.0, 255.0) as u8;
                [shade, shade.saturating_sub(2), shade.saturating_sub(4), 255]
            } else if r < edge * 1.45 {
                let t = 1.0 - (r - edge) / (edge * 0.45);
                let a = (t * 0.45 * 255.0).clamp(0.0, 255.0) as u8;
                [54, 50, 46, a]
            } else {
                [0, 0, 0, 0]
            }
        }
        ImpactDecalKind::Shotgun => {
            let centers = [
                (0.0, 0.0, 0.13),
                (-0.34, 0.18, 0.10),
                (0.31, 0.23, 0.09),
                (-0.22, -0.34, 0.11),
                (0.28, -0.30, 0.10),
            ];
            let mut best_alpha = 0u8;
            let mut shade = 0u8;
            for (cx, cy, radius) in centers {
                let d = ((u - cx).powi(2) + (v - cy).powi(2)).sqrt();
                if d < radius {
                    let val = (20.0 + 25.0 * (d / radius)).clamp(0.0, 255.0) as u8;
                    if 255 > best_alpha || val < shade {
                        best_alpha = 255;
                        shade = val;
                    }
                } else if d < radius * 1.5 {
                    let a = ((1.0 - (d - radius) / (radius * 0.5)) * 0.4 * 255.0).clamp(0.0, 255.0)
                        as u8;
                    if a > best_alpha {
                        best_alpha = a;
                        shade = 60;
                    }
                }
            }
            [shade, shade, shade, best_alpha]
        }
        ImpactDecalKind::Crossbow => {
            let crack = {
                let n = (theta * 4.0 + 0.7).sin().abs();
                let line = (n - 0.12).max(0.0);
                (1.0 - (line / 0.22).min(1.0)) * (1.0 - (r / 0.85).min(1.0))
            };
            if r < 0.17 {
                let shade = (14.0 + 20.0 * (r / 0.17)).clamp(0.0, 255.0) as u8;
                [shade, shade, shade, 255]
            } else if crack > 0.05 && r < 0.8 {
                [36, 32, 28, (crack * 230.0).clamp(0.0, 255.0) as u8]
            } else {
                [0, 0, 0, 0]
            }
        }
        ImpactDecalKind::Energy => {
            let edge = 0.42 + 0.06 * (theta * 6.0).sin();
            if r < edge * 0.35 {
                [
                    150 + (105.0 * (1.0 - r / (edge * 0.35))) as u8,
                    220,
                    255,
                    235,
                ]
            } else if r < edge {
                let t = (1.0 - (r - edge * 0.35) / (edge * 0.65)).clamp(0.0, 1.0);
                [30, (90.0 + 110.0 * t) as u8, 150, (220.0 * t + 30.0) as u8]
            } else if r < edge * 1.35 {
                let t = 1.0 - (r - edge) / (edge * 0.35);
                [18, 20, 26, (t * 0.55 * 255.0) as u8]
            } else {
                [0, 0, 0, 0]
            }
        }
        ImpactDecalKind::Scorch => {
            let edge = 0.78 + 0.08 * (theta * 3.0).sin() + 0.045 * (theta * 7.0 + 0.4).sin();
            if r < edge {
                let t = (r / edge).clamp(0.0, 1.0);
                let shade = (40.0 + 90.0 * t).clamp(0.0, 255.0) as u8;
                let alpha = if r < edge * 0.35 {
                    0.92
                } else {
                    (0.92 * (1.0 - (r - edge * 0.35) / (edge * 0.65))).clamp(0.0, 1.0)
                };
                [
                    shade,
                    (shade as f32 * 0.94) as u8,
                    (shade as f32 * 0.88) as u8,
                    (alpha * 255.0) as u8,
                ]
            } else {
                [0, 0, 0, 0]
            }
        }
    }
}
