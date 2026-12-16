//! CPU draw list + wgpu 2D UI renderer.
//!
//! [`DrawList`] collects coloured quads and bitmap text in pixel coordinates
//! (origin top-left, y down). [`UiRenderer`] owns the UI pipeline, the
//! embedded glyph atlas and a growable dynamic vertex buffer, and encodes one
//! alpha-blended pass over the current colour target (no depth) so the UI
//! composites over the 3D frame.

use bytemuck::{Pod, Zeroable};

use crate::font::{
    ATLAS_HEIGHT, ATLAS_WIDTH, CELL_HEIGHT, CELL_WIDTH, build_atlas_rgba8, glyph_uv, solid_uv,
};

/// sRGB colour with straight alpha in `0.0..=1.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    /// Build a colour from 8-bit sRGB channels.
    pub const fn rgba8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: a as f32 / 255.0,
        }
    }

    /// Opaque 8-bit sRGB colour.
    pub const fn rgb8(r: u8, g: u8, b: u8) -> Self {
        Self::rgba8(r, g, b, 255)
    }

    /// Same colour with a different alpha.
    pub const fn with_alpha(self, a: f32) -> Self {
        Self { a, ..self }
    }

    /// Multiply alpha by `factor` (clamped to `0..=1`).
    pub fn fade(self, factor: f32) -> Self {
        Self {
            a: self.a * factor.clamp(0.0, 1.0),
            ..self
        }
    }

    /// Convert sRGB channels to linear for an sRGB render target.
    fn to_linear(self) -> [f32; 4] {
        fn curve(c: f32) -> f32 {
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        }
        [curve(self.r), curve(self.g), curve(self.b), self.a]
    }
}

/// Axis-aligned rectangle in UI pixels (top-left origin).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn right(&self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }

    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }

    pub fn inset(&self, amount: f32) -> Self {
        Self::new(
            self.x + amount,
            self.y + amount,
            (self.w - 2.0 * amount).max(0.0),
            (self.h - 2.0 * amount).max(0.0),
        )
    }
}

/// One UI vertex (pixel position, atlas UV, sRGB colour).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct UiVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

/// A list of 2D UI triangles in pixel coordinates.
#[derive(Debug, Clone, Default)]
pub struct DrawList {
    pub vertices: Vec<UiVertex>,
}

impl DrawList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.vertices.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    fn push_quad(&mut self, rect: Rect, uv: [f32; 4], color: Color) {
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a <= 0.0 {
            return;
        }
        let c = [color.r, color.g, color.b, color.a];
        let [u0, v0, u1, v1] = uv;
        let x0 = rect.x;
        let y0 = rect.y;
        let x1 = rect.x + rect.w;
        let y1 = rect.y + rect.h;
        let tl = UiVertex {
            pos: [x0, y0],
            uv: [u0, v0],
            color: c,
        };
        let tr = UiVertex {
            pos: [x1, y0],
            uv: [u1, v0],
            color: c,
        };
        let bl = UiVertex {
            pos: [x0, y1],
            uv: [u0, v1],
            color: c,
        };
        let br = UiVertex {
            pos: [x1, y1],
            uv: [u1, v1],
            color: c,
        };
        self.vertices.extend_from_slice(&[tl, tr, bl, bl, tr, br]);
    }

    /// Filled rectangle.
    pub fn rect(&mut self, rect: Rect, color: Color) {
        self.push_quad(rect, solid_uv(), color);
    }

    /// Rectangle outline of `thickness` pixels, drawn inside `rect`.
    pub fn rect_outline(&mut self, rect: Rect, thickness: f32, color: Color) {
        let t = thickness.max(1.0).min(rect.w * 0.5).min(rect.h * 0.5);
        self.rect(Rect::new(rect.x, rect.y, rect.w, t), color);
        self.rect(Rect::new(rect.x, rect.bottom() - t, rect.w, t), color);
        self.rect(Rect::new(rect.x, rect.y + t, t, rect.h - 2.0 * t), color);
        self.rect(
            Rect::new(rect.right() - t, rect.y + t, t, rect.h - 2.0 * t),
            color,
        );
    }

    /// Advance in pixels per character for a monospace font at `scale`.
    pub fn char_advance(scale: u32) -> f32 {
        (CELL_WIDTH as f32) * scale.max(1) as f32
    }

    /// Rendered glyph cell height in pixels at `scale`.
    pub fn text_height(scale: u32) -> f32 {
        (CELL_HEIGHT as f32) * scale.max(1) as f32
    }

    /// Width in pixels of `text` at `scale`.
    pub fn text_width(text: &str, scale: u32) -> f32 {
        text.chars().count() as f32 * Self::char_advance(scale)
    }

    /// Draw `text` with its top-left at `(x, y)`; returns the end x.
    pub fn text(&mut self, x: f32, y: f32, scale: u32, text: &str, color: Color) -> f32 {
        let scale = scale.max(1);
        let adv = Self::char_advance(scale);
        let w = (CELL_WIDTH as f32) * scale as f32;
        let h = (CELL_HEIGHT as f32) * scale as f32;
        let mut cx = x;
        for ch in text.chars() {
            if ch == '\n' || ch == '\r' {
                continue;
            }
            if ch != ' ' {
                self.push_quad(Rect::new(cx, y, w, h), glyph_uv(ch), color);
            }
            cx += adv;
        }
        cx
    }

    /// Draw `text` clipped to `max_width` pixels; returns the end x.
    pub fn text_clipped(
        &mut self,
        x: f32,
        y: f32,
        scale: u32,
        text: &str,
        color: Color,
        max_width: f32,
    ) -> f32 {
        let adv = Self::char_advance(scale);
        let mut cx = x;
        for ch in text.chars() {
            if cx + adv - x > max_width + 0.01 {
                break;
            }
            if ch != '\n' && ch != '\r' {
                self.text(cx, y, scale, &ch.to_string(), color);
            }
            cx += adv;
        }
        cx
    }

    /// Draw `text` with a hard drop shadow offset by `offset` pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn text_shadowed(
        &mut self,
        x: f32,
        y: f32,
        scale: u32,
        text: &str,
        color: Color,
        offset: f32,
        shadow: Color,
    ) -> f32 {
        self.text(x + offset, y + offset, scale, text, shadow);
        self.text(x, y, scale, text, color)
    }

    /// Shadowed text clipped to `max_width` (shadow stays inside the clip).
    #[allow(clippy::too_many_arguments)]
    pub fn text_shadowed_clipped(
        &mut self,
        x: f32,
        y: f32,
        scale: u32,
        text: &str,
        color: Color,
        offset: f32,
        shadow: Color,
        max_width: f32,
    ) -> f32 {
        self.text_clipped(x + offset, y + offset, scale, text, shadow, max_width);
        self.text_clipped(x, y, scale, text, color, max_width)
    }

    /// Draw shadowed text horizontally centred on `center_x`.
    #[allow(clippy::too_many_arguments)]
    pub fn text_centered_shadowed(
        &mut self,
        center_x: f32,
        y: f32,
        scale: u32,
        text: &str,
        color: Color,
        offset: f32,
        shadow: Color,
    ) {
        let w = Self::text_width(text, scale);
        self.text_shadowed(center_x - w * 0.5, y, scale, text, color, offset, shadow);
    }

    /// Draw right-aligned shadowed text ending at `right_x`.
    #[allow(clippy::too_many_arguments)]
    pub fn text_right_shadowed(
        &mut self,
        right_x: f32,
        y: f32,
        scale: u32,
        text: &str,
        color: Color,
        offset: f32,
        shadow: Color,
    ) {
        let w = Self::text_width(text, scale);
        self.text_shadowed(right_x - w, y, scale, text, color, offset, shadow);
    }
}

/// Width of the UI pipeline's vertex buffer in bytes at a given vertex
/// capacity.
const VERTEX_STRIDE: u64 = std::mem::size_of::<UiVertex>() as u64;
const INITIAL_VERTEX_CAPACITY: usize = 2048;

/// GPU-side state of the 2D UI pass.
pub struct UiRenderer {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    #[allow(dead_code)]
    atlas: wgpu::Texture,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    srgb_target: bool,
    gpu_vertices: Vec<UiVertex>,
    last_vertex_count: usize,
}

impl UiRenderer {
    /// Build the UI pipeline, upload the embedded font atlas and allocate the
    /// initial dynamic vertex buffer for `color_format`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let atlas_bytes = build_atlas_rgba8();
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine-ui:font-atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_WIDTH,
                height: ATLAS_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        // Pad rows to the 256-byte copy alignment like the scene uploader.
        let unpadded_row = ATLAS_WIDTH as usize * 4;
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let padded_row = unpadded_row.div_ceil(alignment) * alignment;
        let mut padded = vec![0u8; padded_row * ATLAS_HEIGHT as usize];
        for row in 0..ATLAS_HEIGHT as usize {
            let src = row * unpadded_row;
            let dst = row * padded_row;
            padded[dst..dst + unpadded_row].copy_from_slice(&atlas_bytes[src..src + unpadded_row]);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &atlas,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row as u32),
                rows_per_image: Some(ATLAS_HEIGHT),
            },
            wgpu::Extent3d {
                width: ATLAS_WIDTH,
                height: ATLAS_HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        let atlas_view = atlas.create_view(&wgpu::TextureViewDescriptor::default());

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-ui:atlas-layout"),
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
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("engine-ui:atlas-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 0.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-ui:atlas-bind-group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("engine-ui:pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine-ui:ui.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ui.wgsl").into()),
        });
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: VERTEX_STRIDE,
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
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 16,
                    shader_location: 2,
                },
            ],
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("engine-ui:pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(vertex_layout)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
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
        });

        let vertex_buffer = make_vertex_buffer(device, INITIAL_VERTEX_CAPACITY);
        Self {
            pipeline,
            bind_group,
            atlas,
            vertex_buffer,
            vertex_capacity: INITIAL_VERTEX_CAPACITY,
            srgb_target: color_format.has_srgb_suffix(),
            gpu_vertices: Vec::new(),
            last_vertex_count: 0,
        }
    }

    /// Vertices submitted in the most recent [`Self::encode`] call.
    pub fn last_vertex_count(&self) -> usize {
        self.last_vertex_count
    }

    /// Encode the UI pass over `color_view` (loads existing contents, no
    /// depth attachment). A no-op when `draw_list` is empty or the target
    /// size is zero.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        draw_list: &DrawList,
    ) {
        self.gpu_vertices.clear();
        self.last_vertex_count = 0;
        if draw_list.vertices.is_empty() || width == 0 || height == 0 {
            return;
        }
        let w = width as f32;
        let h = height as f32;
        self.gpu_vertices.reserve(draw_list.vertices.len());
        for vertex in &draw_list.vertices {
            let ndc_x = (vertex.pos[0] / w) * 2.0 - 1.0;
            let ndc_y = 1.0 - (vertex.pos[1] / h) * 2.0;
            let color = if self.srgb_target {
                Color {
                    r: vertex.color[0],
                    g: vertex.color[1],
                    b: vertex.color[2],
                    a: vertex.color[3],
                }
                .to_linear()
            } else {
                vertex.color
            };
            self.gpu_vertices.push(UiVertex {
                pos: [ndc_x, ndc_y],
                uv: vertex.uv,
                color,
            });
        }
        if self.gpu_vertices.len() > self.vertex_capacity {
            let mut capacity = self.vertex_capacity.max(1);
            while capacity < self.gpu_vertices.len() {
                capacity *= 2;
            }
            self.vertex_buffer = make_vertex_buffer(device, capacity);
            self.vertex_capacity = capacity;
        }
        queue.write_buffer(
            &self.vertex_buffer,
            0,
            bytemuck::cast_slice(&self.gpu_vertices),
        );
        let count = self.gpu_vertices.len() as u32;
        self.last_vertex_count = self.gpu_vertices.len();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("engine-ui:pass"),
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
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..count, 0..1);
    }
}

fn make_vertex_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("engine-ui:vertices"),
        size: (capacity as u64 * VERTEX_STRIDE).max(VERTEX_STRIDE),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draw_list_builds_rect_text_and_outline_vertices() {
        let mut list = DrawList::new();
        assert!(list.is_empty());
        list.rect(Rect::new(10.0, 20.0, 100.0, 50.0), Color::rgb8(255, 0, 0));
        assert_eq!(list.vertex_count(), 6);
        list.rect_outline(Rect::new(0.0, 0.0, 10.0, 10.0), 1.0, Color::rgb8(0, 255, 0));
        assert_eq!(list.vertex_count(), 6 * 5);
        let before = list.vertex_count();
        let end = list.text(5.0, 6.0, 2, "AB", Color::rgb8(255, 255, 255));
        assert_eq!(list.vertex_count(), before + 12, "two glyph quads");
        assert_eq!(end, 5.0 + 2.0 * DrawList::char_advance(2));
        // Spaces and newlines advance/consume nothing.
        let before = list.vertex_count();
        let end = list.text(0.0, 0.0, 1, "A B", Color::rgb8(255, 255, 255));
        assert_eq!(list.vertex_count(), before + 12);
        assert_eq!(end, 3.0 * DrawList::char_advance(1));
        assert_eq!(DrawList::text_width("hello", 1), 5.0 * 6.0);
        assert_eq!(DrawList::text_height(2), 16.0);
        list.clear();
        assert!(list.is_empty());
    }

    #[test]
    fn clipped_text_stops_at_pixel_budget() {
        let mut list = DrawList::new();
        let end = list.text_clipped(0.0, 0.0, 2, "ABCDEFGH", Color::rgb8(255, 255, 255), 40.0);
        // Each char is 12 px wide; 40 px fits 3 chars (36 px).
        assert_eq!(end, 36.0);
        assert_eq!(list.vertex_count(), 3 * 6);
        let mut list2 = DrawList::new();
        list2.text_clipped(0.0, 0.0, 2, "ABCDEFGH", Color::rgb8(255, 255, 255), 0.0);
        assert!(list2.is_empty());
    }

    #[test]
    fn rect_hit_testing() {
        let r = Rect::new(10.0, 20.0, 100.0, 50.0);
        assert!(r.contains(10.0, 20.0));
        assert!(r.contains(109.9, 69.9));
        assert!(!r.contains(110.0, 30.0));
        assert!(!r.contains(10.0, 70.0));
        assert_eq!(r.right(), 110.0);
        assert_eq!(r.bottom(), 70.0);
        let inner = r.inset(5.0);
        assert_eq!(inner, Rect::new(15.0, 25.0, 90.0, 40.0));
    }
}
