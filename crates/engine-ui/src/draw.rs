//! CPU draw list + wgpu 2D UI renderer.
//!
//! [`DrawList`] collects coloured quads, textured quads and bitmap text in
//! pixel coordinates (origin top-left, y down). It supports per-quad vertex
//! colours (gradients), arbitrary quad corners (rotated/scaled quads), a
//! clip-rectangle stack and a set of CPU RGBA8 textures referenced by id.
//! [`UiRenderer`] owns the UI pipeline, the embedded glyph atlas, a growable
//! dynamic vertex buffer and a GPU texture cache, and encodes one alpha-blended
//! pass over the current colour target (no depth) so the UI composites over
//! the 3D frame.

use std::collections::HashMap;
use std::sync::Arc;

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

    /// Multiply RGB channels by a scalar factor (alpha kept).
    pub fn scale_rgb(self, factor: f32) -> Self {
        Self {
            r: (self.r * factor).clamp(0.0, 1.0),
            g: (self.g * factor).clamp(0.0, 1.0),
            b: (self.b * factor).clamp(0.0, 1.0),
            a: self.a,
        }
    }

    /// Linear interpolation between two colours.
    pub fn mix(self, other: Color, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            r: self.r + (other.r - self.r) * t,
            g: self.g + (other.g - self.g) * t,
            b: self.b + (other.b - self.b) * t,
            a: self.a + (other.a - self.a) * t,
        }
    }

    /// Convert sRGB channels to linear for an sRGB render target.
    pub(crate) fn to_linear(self) -> [f32; 4] {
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

    pub fn center_x(&self) -> f32 {
        self.x + self.w * 0.5
    }

    pub fn center_y(&self) -> f32 {
        self.y + self.h * 0.5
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

    pub fn inset_xy(&self, x: f32, y: f32) -> Self {
        Self::new(
            self.x + x,
            self.y + y,
            (self.w - 2.0 * x).max(0.0),
            (self.h - 2.0 * y).max(0.0),
        )
    }

    /// Intersection of two rectangles (zero-sized when disjoint).
    pub fn intersect(&self, other: Rect) -> Rect {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        if x1 <= x0 || y1 <= y0 {
            Rect::new(x0, y0, 0.0, 0.0)
        } else {
            Rect::new(x0, y0, x1 - x0, y1 - y0)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.w <= 0.0 || self.h <= 0.0
    }

    /// Translate the rectangle by `(dx, dy)`.
    pub fn translate(&self, dx: f32, dy: f32) -> Self {
        Self::new(self.x + dx, self.y + dy, self.w, self.h)
    }
}

/// Texture sampling mode used by UI quads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureFilter {
    Nearest,
    Linear,
}

/// A CPU-side RGBA8 texture referenced by [`DrawList`] quads.
///
/// Texture id `0` is reserved for the embedded font/solid atlas built into
/// [`UiRenderer`]; asset and baked-font textures use ids `>= 1`.
#[derive(Debug, Clone)]
pub struct UiTexture {
    pub id: u32,
    pub width: u32,
    pub height: u32,
    pub pixels: Arc<[u8]>,
    pub filter: TextureFilter,
    hash: u64,
}

impl UiTexture {
    /// Build a texture from tightly packed RGBA8 pixels. Mismatched pixel
    /// lengths are padded/truncated with transparent black so rendering stays
    /// safe for malformed content.
    pub fn new(id: u32, width: u32, height: u32, pixels: Vec<u8>) -> Self {
        let expected = width as usize * height as usize * 4;
        let mut data = pixels;
        if data.len() != expected {
            data.resize(expected, 0);
        }
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in width
            .to_le_bytes()
            .into_iter()
            .chain(height.to_le_bytes())
            .chain(data.iter().copied())
        {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Self {
            id,
            width,
            height,
            pixels: Arc::from(data),
            filter: TextureFilter::Linear,
            hash,
        }
    }

    pub fn with_filter(mut self, filter: TextureFilter) -> Self {
        self.filter = filter;
        self
    }

    pub fn hash(&self) -> u64 {
        self.hash
    }

    /// Cache key including filter mode.
    pub fn cache_key(&self) -> u64 {
        self.hash
            ^ match self.filter {
                TextureFilter::Nearest => 0,
                TextureFilter::Linear => 0x9e37_79b9_7f4a_7c15,
            }
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        if x >= self.width || y >= self.height {
            return [0, 0, 0, 0];
        }
        let idx = ((y * self.width + x) * 4) as usize;
        let p = &self.pixels[idx..idx + 4];
        [p[0], p[1], p[2], p[3]]
    }
}

/// One UI vertex (pixel position, atlas/texture UV, sRGB colour, texture id).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct UiVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub tex: u32,
}

/// A list of 2D UI triangles in pixel coordinates.
#[derive(Debug, Clone, Default)]
pub struct DrawList {
    pub vertices: Vec<UiVertex>,
    /// Textures referenced by vertices in this list (id >= 1).
    pub textures: Vec<UiTexture>,
    clip_stack: Vec<Rect>,
}

impl DrawList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.vertices.clear();
        self.textures.clear();
        self.clip_stack.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Current intersection of all pushed clip rectangles.
    pub fn current_clip(&self) -> Option<Rect> {
        self.clip_stack.last().copied()
    }

    /// Push a clip rectangle intersected with any enclosing clip.
    pub fn push_clip(&mut self, rect: Rect) {
        let clip = match self.current_clip() {
            Some(cur) => {
                if rect.w <= 0.0 || rect.h <= 0.0 {
                    Rect::new(cur.x, cur.y, 0.0, 0.0)
                } else {
                    cur.intersect(rect)
                }
            }
            None => rect,
        };
        self.clip_stack.push(clip);
    }

    /// Pop the innermost clip rectangle.
    pub fn pop_clip(&mut self) {
        self.clip_stack.pop();
    }

    /// Register a texture for this frame (deduplicated by id).
    pub fn register_texture(&mut self, texture: &UiTexture) {
        if self.textures.iter().any(|t| t.id == texture.id) {
            return;
        }
        self.textures.push(texture.clone());
    }

    fn push_vertices(&mut self, quad: [UiVertex; 4]) {
        let [tl, tr, bl, br] = quad;
        self.vertices.extend_from_slice(&[tl, tr, bl, bl, tr, br]);
    }

    fn vertex(pos: [f32; 2], uv: [f32; 2], color: Color, tex: u32) -> UiVertex {
        UiVertex {
            pos,
            uv,
            color: [color.r, color.g, color.b, color.a],
            tex,
        }
    }

    fn push_quad(&mut self, rect: Rect, uv: [f32; 4], color: Color, tex: u32) {
        let corners = [
            [rect.x, rect.y],
            [rect.right(), rect.y],
            [rect.x, rect.bottom()],
            [rect.right(), rect.bottom()],
        ];
        let uvs = [
            [uv[0], uv[1]],
            [uv[2], uv[1]],
            [uv[0], uv[3]],
            [uv[2], uv[3]],
        ];
        self.push_quad_colored(corners, uvs, [color; 4], tex);
    }

    fn push_quad_colored(
        &mut self,
        corners: [[f32; 2]; 4],
        uvs: [[f32; 2]; 4],
        colors: [Color; 4],
        tex: u32,
    ) {
        let quad = [
            Self::vertex(corners[0], uvs[0], colors[0], tex),
            Self::vertex(corners[1], uvs[1], colors[1], tex),
            Self::vertex(corners[2], uvs[2], colors[2], tex),
            Self::vertex(corners[3], uvs[3], colors[3], tex),
        ];
        match self.current_clip() {
            None => self.push_vertices(quad),
            Some(clip) => {
                if clip.w <= 0.0 || clip.h <= 0.0 {
                    return;
                }
                let min_x = corners.iter().map(|c| c[0]).fold(f32::INFINITY, f32::min);
                let max_x = corners
                    .iter()
                    .map(|c| c[0])
                    .fold(f32::NEG_INFINITY, f32::max);
                let min_y = corners.iter().map(|c| c[1]).fold(f32::INFINITY, f32::min);
                let max_y = corners
                    .iter()
                    .map(|c| c[1])
                    .fold(f32::NEG_INFINITY, f32::max);
                if max_x <= clip.x
                    || min_x >= clip.right()
                    || max_y <= clip.y
                    || min_y >= clip.bottom()
                {
                    return;
                }
                if min_x >= clip.x
                    && max_x <= clip.right()
                    && min_y >= clip.y
                    && max_y <= clip.bottom()
                {
                    self.push_vertices(quad);
                    return;
                }
                self.clip_polygon(&[quad[0], quad[1], quad[2]], clip);
                self.clip_polygon(&[quad[2], quad[1], quad[3]], clip);
            }
        }
    }

    fn clip_polygon(&mut self, tri: &[UiVertex; 3], clip: Rect) {
        let mut poly: Vec<UiVertex> = tri.to_vec();
        for edge in 0..4 {
            let mut out: Vec<UiVertex> = Vec::with_capacity(poly.len() + 1);
            if poly.is_empty() {
                return;
            }
            for i in 0..poly.len() {
                let a = poly[i];
                let b = poly[(i + 1) % poly.len()];
                let (a_in, b_in) = match edge {
                    0 => (a.pos[0] >= clip.x, b.pos[0] >= clip.x),
                    1 => (a.pos[0] <= clip.right(), b.pos[0] <= clip.right()),
                    2 => (a.pos[1] >= clip.y, b.pos[1] >= clip.y),
                    _ => (a.pos[1] <= clip.bottom(), b.pos[1] <= clip.bottom()),
                };
                if a_in {
                    out.push(a);
                }
                if a_in != b_in {
                    let denom = match edge {
                        0 | 1 => b.pos[0] - a.pos[0],
                        _ => b.pos[1] - a.pos[1],
                    };
                    let t = if denom.abs() < 1e-6 {
                        0.0
                    } else {
                        match edge {
                            0 => (clip.x - a.pos[0]) / denom,
                            1 => (clip.right() - a.pos[0]) / denom,
                            2 => (clip.y - a.pos[1]) / denom,
                            _ => (clip.bottom() - a.pos[1]) / denom,
                        }
                    };
                    let t = t.clamp(0.0, 1.0);
                    out.push(UiVertex {
                        pos: [
                            a.pos[0] + (b.pos[0] - a.pos[0]) * t,
                            a.pos[1] + (b.pos[1] - a.pos[1]) * t,
                        ],
                        uv: [
                            a.uv[0] + (b.uv[0] - a.uv[0]) * t,
                            a.uv[1] + (b.uv[1] - a.uv[1]) * t,
                        ],
                        color: [
                            a.color[0] + (b.color[0] - a.color[0]) * t,
                            a.color[1] + (b.color[1] - a.color[1]) * t,
                            a.color[2] + (b.color[2] - a.color[2]) * t,
                            a.color[3] + (b.color[3] - a.color[3]) * t,
                        ],
                        tex: a.tex,
                    });
                }
            }
            poly = out;
            if poly.len() < 3 {
                return;
            }
        }
        for i in 1..poly.len().saturating_sub(1) {
            self.vertices
                .extend_from_slice(&[poly[0], poly[i], poly[i + 1]]);
        }
    }

    /// Filled rectangle (solid colour through the embedded white cell).
    pub fn rect(&mut self, rect: Rect, color: Color) {
        self.push_quad(rect, solid_uv(), color, 0);
    }

    /// Filled rectangle with a vertical colour gradient (`top` -> `bottom`).
    pub fn rect_gradient(&mut self, rect: Rect, top: Color, bottom: Color) {
        let corners = [
            [rect.x, rect.y],
            [rect.right(), rect.y],
            [rect.x, rect.bottom()],
            [rect.right(), rect.bottom()],
        ];
        let solid = solid_uv();
        let uvs = [
            [solid[0], solid[1]],
            [solid[2], solid[1]],
            [solid[0], solid[3]],
            [solid[2], solid[3]],
        ];
        self.push_quad_colored(corners, uvs, [top, top, bottom, bottom], 0);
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

    /// Draw a registered texture into `rect` tinted by `color`.
    pub fn draw_texture(&mut self, texture: &UiTexture, rect: Rect, color: Color) {
        self.draw_texture_uv(texture, rect, [0.0, 0.0, 1.0, 1.0], color);
    }

    /// Draw a sub-rectangle of `texture` (`uv = [u0,v0,u1,v1]`) into `rect`.
    pub fn draw_texture_uv(&mut self, texture: &UiTexture, rect: Rect, uv: [f32; 4], color: Color) {
        self.register_texture(texture);
        self.push_quad(rect, uv, color, texture.id);
    }

    /// Draw a texture with a vertical tint gradient.
    pub fn draw_texture_gradient(
        &mut self,
        texture: &UiTexture,
        rect: Rect,
        uv: [f32; 4],
        top: Color,
        bottom: Color,
    ) {
        self.register_texture(texture);
        let corners = [
            [rect.x, rect.y],
            [rect.right(), rect.y],
            [rect.x, rect.bottom()],
            [rect.right(), rect.bottom()],
        ];
        let uvs = [
            [uv[0], uv[1]],
            [uv[2], uv[1]],
            [uv[0], uv[3]],
            [uv[2], uv[3]],
        ];
        self.push_quad_colored(corners, uvs, [top, top, bottom, bottom], texture.id);
    }

    /// Draw an arbitrary quad (corners in clockwise order: tl, tr, bl, br)
    /// with per-corner UVs and colours, optionally sampling `texture`.
    pub fn quad_corners(
        &mut self,
        corners: [[f32; 2]; 4],
        uvs: [[f32; 2]; 4],
        colors: [Color; 4],
        texture: Option<&UiTexture>,
    ) {
        let tex = if let Some(texture) = texture {
            self.register_texture(texture);
            texture.id
        } else {
            0
        };
        let uvs = if texture.is_some() {
            uvs
        } else {
            let s = solid_uv();
            [[s[0], s[1]]; 4]
        };
        self.push_quad_colored(corners, uvs, colors, tex);
    }

    /// Draw a line segment as a rotated thin quad.
    pub fn line(&mut self, from: (f32, f32), to: (f32, f32), thickness: f32, color: Color) {
        let dx = to.0 - from.0;
        let dy = to.1 - from.1;
        let len = (dx * dx + dy * dy).sqrt();
        if len <= 1e-4 || thickness <= 0.0 {
            return;
        }
        let nx = -dy / len * thickness * 0.5;
        let ny = dx / len * thickness * 0.5;
        let corners = [
            [from.0 + nx, from.1 + ny],
            [to.0 + nx, to.1 + ny],
            [from.0 - nx, from.1 - ny],
            [to.0 - nx, to.1 - ny],
        ];
        let s = solid_uv();
        let uv = [s[0], s[1]];
        self.push_quad_colored(corners, [uv; 4], [color; 4], 0);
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
                self.push_quad(Rect::new(cx, y, w, h), glyph_uv(ch), color, 0);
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

struct CachedTexture {
    _texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

/// GPU-side state of the 2D UI pass.
pub struct UiRenderer {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    atlas_bind_group: wgpu::BindGroup,
    nearest_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    texture_cache: HashMap<u64, CachedTexture>,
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
        let make_sampler = |label: &str, filter: wgpu::FilterMode| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                lod_min_clamp: 0.0,
                lod_max_clamp: 0.0,
                compare: None,
                anisotropy_clamp: 1,
                border_color: None,
            })
        };
        let nearest_sampler = make_sampler("engine-ui:atlas-sampler", wgpu::FilterMode::Nearest);
        let linear_sampler = make_sampler("engine-ui:linear-sampler", wgpu::FilterMode::Linear);
        let atlas_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-ui:atlas-bind-group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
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
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint32,
                    offset: 32,
                    shader_location: 3,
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
            bind_group_layout,
            atlas_bind_group,
            nearest_sampler,
            linear_sampler,
            texture_cache: HashMap::new(),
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

    fn upload_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &UiTexture,
    ) -> u64 {
        let key = texture.cache_key();
        if self.texture_cache.contains_key(&key) {
            return key;
        }
        let width = texture.width.max(1);
        let height = texture.height.max(1);
        let gpu_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine-ui:texture"),
            size: wgpu::Extent3d {
                width,
                height,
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
        let unpadded_row = width as usize * 4;
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let padded_row = unpadded_row.div_ceil(alignment) * alignment;
        let mut padded = vec![0u8; padded_row * height as usize];
        for row in 0..height as usize {
            let src = row * unpadded_row;
            let dst = row * padded_row;
            if src + unpadded_row <= texture.pixels.len() {
                padded[dst..dst + unpadded_row]
                    .copy_from_slice(&texture.pixels[src..src + unpadded_row]);
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &gpu_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row as u32),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = gpu_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = match texture.filter {
            TextureFilter::Nearest => &self.nearest_sampler,
            TextureFilter::Linear => &self.linear_sampler,
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-ui:texture-bind-group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        self.texture_cache.insert(
            key,
            CachedTexture {
                _texture: gpu_texture,
                bind_group,
            },
        );
        key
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
        if self.texture_cache.len() > 256 {
            self.texture_cache.clear();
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
                tex: vertex.tex,
            });
        }
        // Upload any new textures and resolve ids to GPU cache keys.
        let mut cache_keys = HashMap::new();
        cache_keys.insert(0u32, 0u64);
        for texture in &draw_list.textures {
            let key = self.upload_texture(device, queue, texture);
            cache_keys.insert(texture.id, key);
        }
        // Split the vertex stream into contiguous runs sharing a texture.
        let mut batches: Vec<(u32, u32, u64)> = Vec::new();
        let mut start = 0usize;
        while start < self.gpu_vertices.len() {
            let tex = self.gpu_vertices[start].tex;
            let key = cache_keys.get(&tex).copied().unwrap_or(0);
            let mut end = start + 1;
            while end < self.gpu_vertices.len()
                && self.gpu_vertices[end].tex == tex
                && cache_keys
                    .get(&self.gpu_vertices[end].tex)
                    .copied()
                    .unwrap_or(0)
                    == key
            {
                end += 1;
            }
            batches.push((start as u32, (end - start) as u32, key));
            start = end;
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
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        for (start, count, key) in batches {
            let bind_group = if key == 0 {
                &self.atlas_bind_group
            } else {
                match self.texture_cache.get(&key) {
                    Some(cached) => &cached.bind_group,
                    None => &self.atlas_bind_group,
                }
            };
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(start..start + count, 0..1);
        }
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

    #[test]
    fn clip_stack_clips_rect_and_rotated_quads() {
        let mut list = DrawList::new();
        list.push_clip(Rect::new(0.0, 0.0, 50.0, 50.0));
        list.rect(Rect::new(-10.0, 10.0, 100.0, 20.0), Color::rgb8(255, 0, 0));
        assert!(list.vertex_count() > 0);
        for v in &list.vertices {
            assert!(v.pos[0] >= -0.01 && v.pos[0] <= 50.01);
            assert!(v.pos[1] >= 9.99 && v.pos[1] <= 30.01);
        }
        // Fully clipped quads emit nothing.
        let before = list.vertex_count();
        list.rect(Rect::new(100.0, 100.0, 10.0, 10.0), Color::rgb8(255, 0, 0));
        assert_eq!(list.vertex_count(), before);
        // Diagonal quad larger than the clip gets polygon-clipped.
        list.line((0.0, 0.0), (120.0, 45.0), 14.0, Color::rgb8(0, 255, 0));
        assert!(list.vertex_count() > before);
        for v in &list.vertices[before..] {
            assert!(v.pos[0] <= 50.01 && v.pos[1] <= 50.01);
            assert!(v.pos[0] >= -0.01 && v.pos[1] >= -0.01);
        }
        let before_pop = list.vertex_count();
        list.pop_clip();
        assert!(list.current_clip().is_none());
        list.rect(Rect::new(-10.0, 0.0, 20.0, 10.0), Color::rgb8(0, 255, 0));
        assert_eq!(list.vertex_count(), before_pop + 6);
    }

    #[test]
    fn textures_gradients_and_corners_register_and_sample() {
        let mut list = DrawList::new();
        let tex = UiTexture::new(7, 2, 2, vec![255; 16]);
        list.draw_texture(
            &tex,
            Rect::new(0.0, 0.0, 10.0, 10.0),
            Color::rgb8(255, 255, 255),
        );
        assert_eq!(list.vertex_count(), 6);
        assert_eq!(list.textures.len(), 1);
        assert_eq!(list.vertices[0].tex, 7);
        // Registering the same texture twice dedupes.
        list.draw_texture(
            &tex,
            Rect::new(0.0, 0.0, 10.0, 10.0),
            Color::rgb8(255, 255, 255),
        );
        assert_eq!(list.textures.len(), 1);
        let before = list.vertex_count();
        list.rect_gradient(
            Rect::new(0.0, 0.0, 10.0, 10.0),
            Color::rgb8(255, 0, 0),
            Color::rgb8(0, 0, 255),
        );
        assert_eq!(list.vertex_count(), before + 6);
        assert_eq!(list.vertices[before].color[0], 1.0);
        assert_eq!(list.vertices[before + 2].color[2], 1.0);
        // Rotated quad corners keep the vertex count and per-corner uv.
        let mut rotated = DrawList::new();
        rotated.quad_corners(
            [[10.0, 0.0], [20.0, 10.0], [0.0, 10.0], [10.0, 20.0]],
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            [Color::rgb8(255, 255, 255); 4],
            Some(&tex),
        );
        assert_eq!(rotated.vertex_count(), 6);
        assert_eq!(rotated.vertices[1].pos, [20.0, 10.0]);
        // Texture pixel safety.
        assert_eq!(tex.pixel(0, 0), [255, 255, 255, 255]);
        assert_eq!(tex.pixel(9, 9), [0, 0, 0, 0]);
        let short = UiTexture::new(8, 2, 2, vec![1, 2, 3]);
        assert_eq!(short.pixels.len(), 16);
    }
}
