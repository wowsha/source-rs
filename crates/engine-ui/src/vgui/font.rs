//! VGUI font atlases: real TrueType rasterisation via `ab_glyph` for shipped
//! content fonts, with the embedded bitmap font as a deterministic fallback.
//!
//! Each [`FontAtlas`] owns a white RGB / coverage-alpha [`UiTexture`] and a
//! glyph table; drawing emits textured quads into the shared [`DrawList`].

use std::collections::HashMap;
use std::sync::Arc;

use ab_glyph::{Font, FontArc, PxScale, ScaleFont};

use crate::draw::{Color, DrawList, Rect, TextureFilter, UiTexture};
use crate::font::{ATLAS_HEIGHT, ATLAS_WIDTH, build_atlas_rgba8, glyph_uv};
use crate::vgui::scheme::FontSpec;

#[derive(Debug, Clone, Copy)]
pub struct GlyphMetric {
    pub uv: [f32; 4],
    pub x_offset: f32,
    pub y_offset: f32,
    pub width: f32,
    pub height: f32,
    pub advance: f32,
}

/// Baked glyph atlas for one font at one pixel size.
#[derive(Debug)]
pub struct FontAtlas {
    pub id: String,
    pub spec: FontSpec,
    pub px: f32,
    pub line_height: f32,
    pub ascent: f32,
    pub texture: UiTexture,
    glyphs: HashMap<char, GlyphMetric>,
    fallback: bool,
}

impl FontAtlas {
    /// Rasterise `bytes` (TTF/OTF) into an atlas. Returns `None` if the font
    /// bytes cannot be parsed or no glyphs rasterise.
    pub fn from_ttf(id: String, texture_id: u32, bytes: &[u8], spec: &FontSpec) -> Option<Self> {
        let font = FontArc::try_from_vec(bytes.to_vec()).ok()?;
        let px = (spec.tall * 1.25).clamp(6.0, 256.0);
        let scale = PxScale::from(px);
        let scaled = font.as_scaled(scale);
        let ascent = scaled.ascent();
        let descent = (-scaled.descent()).max(0.0);
        let line_height = (ascent + descent + scaled.line_gap()).max(px);

        struct Raster {
            ch: char,
            data: Vec<f32>,
            rw: u32,
            rh: u32,
            min_x: f32,
            min_y: f32,
            advance: f32,
        }
        let mut rasters = Vec::new();
        let mut glyphs: HashMap<char, GlyphMetric> = HashMap::new();
        for code in 0x20u32..=0x7e {
            let Some(ch) = char::from_u32(code) else {
                continue;
            };
            let glyph_id = font.glyph_id(ch);
            let advance = scaled.h_advance(glyph_id);
            let glyph = glyph_id.with_scale(scale);
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                let rw = bounds.width().max(0.0).ceil() as u32;
                let rh = bounds.height().max(0.0).ceil() as u32;
                if rw > 0 && rh > 0 && rw <= 512 && rh <= 512 {
                    let mut data = vec![0.0f32; (rw * rh) as usize];
                    outlined.draw(|x, y, c| {
                        if x < rw && y < rh {
                            let idx = (y * rw + x) as usize;
                            data[idx] = data[idx].max(c.clamp(0.0, 1.0));
                        }
                    });
                    let has_ink = data.iter().any(|&v| v > 0.01);
                    if has_ink {
                        rasters.push(Raster {
                            ch,
                            data,
                            rw,
                            rh,
                            min_x: bounds.min.x,
                            min_y: bounds.min.y,
                            advance,
                        });
                        continue;
                    }
                }
            }
            // Whitespace / empty glyphs: advance only.
            glyphs.insert(
                ch,
                GlyphMetric {
                    uv: [0.0; 4],
                    x_offset: 0.0,
                    y_offset: 0.0,
                    width: 0.0,
                    height: 0.0,
                    advance,
                },
            );
        }
        if rasters.is_empty() {
            return None;
        }
        let max_w = rasters.iter().map(|r| r.rw).max().unwrap_or(1) + 2;
        let mut atlas_w = 256u32.max(max_w.next_power_of_two());
        while atlas_w < max_w {
            atlas_w *= 2;
        }
        let pad = 1u32;
        let mut cursor_x = pad;
        let mut cursor_y = pad;
        let mut row_h = 0u32;
        let mut placements: Vec<(usize, u32, u32)> = Vec::with_capacity(rasters.len());
        for (i, r) in rasters.iter().enumerate() {
            let w = r.rw + 1;
            let h = r.rh + 2;
            if cursor_x + w + pad > atlas_w {
                cursor_x = pad;
                cursor_y += row_h;
                row_h = 0;
            }
            placements.push((i, cursor_x, cursor_y));
            cursor_x += w;
            row_h = row_h.max(h);
        }
        let atlas_h = (cursor_y + row_h + pad).next_power_of_two().max(16);
        let mut pixels = vec![0u8; (atlas_w * atlas_h * 4) as usize];
        for (i, px_off, py_off) in placements {
            let r = &rasters[i];
            for y in 0..r.rh {
                for x in 0..r.rw {
                    let v = r.data[(y * r.rw + x) as usize];
                    if v <= 0.0 {
                        continue;
                    }
                    let idx = (((py_off + y) * atlas_w + px_off + x) * 4) as usize;
                    pixels[idx] = 255;
                    pixels[idx + 1] = 255;
                    pixels[idx + 2] = 255;
                    pixels[idx + 3] = (v * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
            let u0 = px_off as f32 / atlas_w as f32;
            let v0 = py_off as f32 / atlas_h as f32;
            let u1 = (px_off + r.rw) as f32 / atlas_w as f32;
            let v1 = (py_off + r.rh) as f32 / atlas_h as f32;
            glyphs.insert(
                r.ch,
                GlyphMetric {
                    uv: [u0, v0, u1, v1],
                    x_offset: r.min_x,
                    y_offset: r.min_y,
                    width: r.rw as f32,
                    height: r.rh as f32,
                    advance: r.advance,
                },
            );
        }
        let mut texture = UiTexture::new(texture_id, atlas_w, atlas_h, pixels);
        texture.filter = TextureFilter::Linear;
        Some(Self {
            id,
            spec: spec.clone(),
            px,
            line_height: line_height.ceil(),
            ascent,
            texture,
            glyphs,
            fallback: false,
        })
    }

    /// Build an atlas from the embedded 5x7 bitmap glyph set, scaled to the
    /// requested font tall. Always available (no content required).
    pub fn bitmap_fallback(id: String, texture_id: u32, spec: &FontSpec) -> Self {
        let tall = spec.tall.clamp(8.0, 96.0);
        let unit = tall * 0.86 / 8.0;
        let mut texture =
            UiTexture::new(texture_id, ATLAS_WIDTH, ATLAS_HEIGHT, build_atlas_rgba8());
        texture.filter = TextureFilter::Nearest;
        let advance = 6.0 * unit;
        let mut glyphs = HashMap::new();
        for ch in ' '..='~' {
            glyphs.insert(
                ch,
                GlyphMetric {
                    uv: glyph_uv(ch),
                    x_offset: 0.0,
                    y_offset: 0.0,
                    width: advance,
                    height: 8.0 * unit,
                    advance,
                },
            );
        }
        Self {
            id,
            spec: spec.clone(),
            px: tall,
            line_height: (8.0 * unit).ceil(),
            ascent: 0.0,
            texture,
            glyphs,
            fallback: true,
        }
    }

    pub fn is_fallback(&self) -> bool {
        self.fallback
    }

    fn glyph(&self, ch: char) -> GlyphMetric {
        let ch = if ch == '\t' { ' ' } else { ch };
        self.glyphs
            .get(&ch)
            .or_else(|| self.glyphs.get(&'?'))
            .copied()
            .unwrap_or(GlyphMetric {
                uv: [0.0; 4],
                x_offset: 0.0,
                y_offset: 0.0,
                width: 0.0,
                height: 0.0,
                advance: self.px * 0.5,
            })
    }

    /// Pixel width of a single line of text.
    pub fn measure(&self, text: &str) -> f32 {
        text.chars()
            .filter(|&c| c != '\n' && c != '\r')
            .map(|c| self.glyph(c).advance)
            .sum()
    }

    /// Draw text with the top-left of the line box at `(x, y)`; returns the
    /// end pen position. Newlines reset the pen to `x` and add `line_height`.
    pub fn draw(&self, draw: &mut DrawList, x: f32, y: f32, text: &str, color: Color) -> f32 {
        let mut pen_x = x;
        let mut line_y = y;
        for ch in text.chars() {
            match ch {
                '\n' => {
                    pen_x = x;
                    line_y += self.line_height;
                }
                '\r' => {}
                _ => {
                    let g = self.glyph(ch);
                    if g.width > 0.0 && g.height > 0.0 && color.a > 0.0 {
                        let dst = Rect::new(
                            pen_x + g.x_offset,
                            line_y + self.ascent + g.y_offset,
                            g.width,
                            g.height,
                        );
                        draw.draw_texture_uv(&self.texture, dst, g.uv, color);
                    }
                    pen_x += g.advance;
                }
            }
        }
        pen_x
    }

    /// Draw text clipped to `max_width` pixels (glyph-level budget).
    pub fn draw_clipped(
        &self,
        draw: &mut DrawList,
        x: f32,
        y: f32,
        text: &str,
        color: Color,
        max_width: f32,
    ) -> f32 {
        let mut pen_x = x;
        let mut started = 0.0f32;
        for ch in text.chars() {
            if ch == '\n' || ch == '\r' {
                continue;
            }
            let g = self.glyph(ch);
            if pen_x - x - started + g.advance > max_width + 0.01 {
                // Try squeezing at least the first glyph.
                if pen_x == x && g.width > 0.0 && g.height > 0.0 {
                    let dst = Rect::new(
                        pen_x + g.x_offset,
                        y + self.ascent + g.y_offset,
                        g.width,
                        g.height,
                    );
                    draw.draw_texture_uv(&self.texture, dst, g.uv, color);
                }
                break;
            }
            if g.width > 0.0 && g.height > 0.0 && color.a > 0.0 {
                let dst = Rect::new(
                    pen_x + g.x_offset,
                    y + self.ascent + g.y_offset,
                    g.width,
                    g.height,
                );
                draw.draw_texture_uv(&self.texture, dst, g.uv, color);
            }
            pen_x += g.advance;
            let _ = &mut started;
        }
        pen_x
    }

    /// Greedy word-wrap into lines no wider than `max_width`.
    pub fn wrap(&self, text: &str, max_width: f32) -> Vec<String> {
        if max_width <= 0.0 {
            return vec![String::new()];
        }
        let mut lines = Vec::new();
        for paragraph in text.split('\n') {
            let mut line = String::new();
            let mut line_w = 0.0f32;
            for word in paragraph.split_whitespace() {
                let word_w = self.measure(word);
                let space_w = if line.is_empty() {
                    0.0
                } else {
                    self.measure(" ")
                };
                if !line.is_empty() && line_w + space_w + word_w > max_width {
                    lines.push(std::mem::take(&mut line));
                    line_w = 0.0;
                }
                if line.is_empty() {
                    // Hard-break a single overlong word by characters.
                    if word_w > max_width {
                        let mut chunk = String::new();
                        let mut chunk_w = 0.0f32;
                        for ch in word.chars() {
                            let cw = self.glyph(ch).advance;
                            if chunk_w + cw > max_width && !chunk.is_empty() {
                                lines.push(std::mem::take(&mut chunk));
                                chunk_w = 0.0;
                            }
                            chunk.push(ch);
                            chunk_w += cw;
                        }
                        line = chunk;
                        line_w = chunk_w;
                        continue;
                    }
                    line.push_str(word);
                    line_w = word_w;
                } else {
                    line.push(' ');
                    line.push_str(word);
                    line_w += space_w + word_w;
                }
            }
            lines.push(line);
        }
        lines
    }
}

#[derive(Default)]
struct FontBookState {
    raw: HashMap<String, Arc<Vec<u8>>>,
    atlases: HashMap<(String, u32), Arc<FontAtlas>>,
    next_id: u32,
    next_texture_id: u32,
    next_fallback_id: u32,
}

/// Cache of baked font atlases plus raw TTF bytes registered by the app.
/// Interior mutability keeps drawing functions taking `&VguiSkin`.
#[derive(Default)]
pub struct FontBook {
    state: std::sync::Mutex<FontBookState>,
}

impl FontBook {
    pub fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(FontBookState {
                raw: HashMap::new(),
                atlases: HashMap::new(),
                next_id: 1,
                next_texture_id: 0x8000_0000,
                next_fallback_id: 1,
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, FontBookState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Register TTF/OTF bytes under one or more aliases (case-insensitive).
    pub fn register_font(&self, aliases: &[&str], bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        let mut state = self.lock();
        let shared = Arc::new(bytes);
        for alias in aliases {
            state
                .raw
                .insert(alias.trim().to_ascii_lowercase(), shared.clone());
        }
        state.atlases.clear();
    }

    pub fn has_raw_font(&self, alias: &str) -> bool {
        self.lock()
            .raw
            .contains_key(&alias.trim().to_ascii_lowercase())
    }

    pub fn clear_atlases(&self) {
        self.lock().atlases.clear();
    }

    fn find_raw_key(state: &FontBookState, spec: &FontSpec) -> Option<String> {
        let family = spec.family.trim().to_ascii_lowercase();
        if state.raw.contains_key(&family) {
            if spec.weight >= 650 && !spec.custom {
                let bold = format!("{family} bold");
                if state.raw.contains_key(&bold) {
                    return Some(bold);
                }
            }
            return Some(family);
        }
        // Custom Source fonts (HalfLife2 etc.) use the shipped HL2 face.
        if spec.custom && state.raw.contains_key("halflife2") {
            return Some("halflife2".to_string());
        }
        // Generic families fall back to a registered sans face (e.g. the
        // DejaVu face shipped under platform/resource/linux_fonts).
        for alias in ["verdana", "tahoma", "trebuchet ms", "arial", "sans"] {
            if state.raw.contains_key(alias) {
                if spec.weight >= 650 && !spec.custom {
                    let bold = format!("{alias} bold");
                    if state.raw.contains_key(&bold) {
                        return Some(bold);
                    }
                }
                return Some(alias.to_string());
            }
        }
        None
    }

    /// Resolve/cache an atlas for a scheme font name at `screen_height`.
    pub fn resolve(
        &self,
        scheme: &crate::vgui::scheme::Scheme,
        font_name: &str,
        screen_height: u32,
    ) -> Arc<FontAtlas> {
        let spec = scheme.resolve_font(font_name, screen_height);
        self.atlas_for_spec(font_name, &spec)
    }

    pub fn atlas_for_spec(&self, key_hint: &str, spec: &FontSpec) -> Arc<FontAtlas> {
        let mut state = self.lock();
        let px_key = (spec.tall.clamp(4.0, 256.0) * 2.0).round() as u32;
        let cache_key = (key_hint.trim().to_ascii_lowercase(), px_key);
        if let Some(atlas) = state.atlases.get(&cache_key) {
            return atlas.clone();
        }
        let texture_id = state.next_texture_id;
        state.next_texture_id = state.next_texture_id.wrapping_add(1);
        if state.next_texture_id < 0x8000_0000 {
            state.next_texture_id = 0x8000_0001;
        }
        let raw = FontBook::find_raw_key(&state, spec);
        let atlas = if let Some(raw_key) = raw {
            let bytes = state.raw.get(&raw_key).cloned().unwrap_or_default();
            let id = format!("{raw_key}@{px_key}");
            FontAtlas::from_ttf(id, texture_id, &bytes, spec).unwrap_or_else(|| {
                FontAtlas::bitmap_fallback(format!("fallback@{px_key}"), texture_id, spec)
            })
        } else {
            FontAtlas::bitmap_fallback(format!("fallback@{px_key}"), texture_id, spec)
        };
        let arc = Arc::new(atlas);
        state.atlases.insert(cache_key, arc.clone());
        state.next_id = state.next_id.wrapping_add(1);
        state.next_fallback_id = state.next_fallback_id.wrapping_add(1);
        arc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vgui::scheme::Scheme;

    #[test]
    fn bitmap_fallback_measures_and_draws_text() {
        let spec = FontSpec::new("Verdana", 16.0);
        let atlas = FontAtlas::bitmap_fallback("test".into(), 0x8000_0001, &spec);
        assert!(atlas.is_fallback());
        let w = atlas.measure("HELLO");
        assert!(w > 20.0);
        assert_eq!(atlas.measure(" "), atlas.glyph(' ').advance);
        let mut draw = DrawList::new();
        let end = atlas.draw(&mut draw, 10.0, 10.0, "AB\nC", Color::rgb8(255, 255, 255));
        assert!(end > 10.0);
        assert!(draw.vertex_count() >= 18);
        assert_eq!(draw.textures.len(), 1);
        assert_eq!(draw.textures[0].id, 0x8000_0001);
        // Wrapping splits long lines at words.
        let lines = atlas.wrap("ONE TWO THREE FOUR FIVE SIX", 80.0);
        assert!(lines.len() >= 2);
        for line in &lines {
            assert!(atlas.measure(line) <= 80.0 + 1.0, "{line:?} too wide");
        }
        // Unknown characters map to '?' without panicking.
        let _ = atlas.measure("\u{2603}");
    }

    #[test]
    fn font_book_caches_atlases_per_height() {
        let scheme = Scheme::fallback();
        let book = FontBook::new();
        let a = book.resolve(&scheme, "Default", 720);
        let b = book.resolve(&scheme, "Default", 720);
        assert!(Arc::ptr_eq(&a, &b));
        let c = book.resolve(&scheme, "HudNumbers", 720);
        assert!(!Arc::ptr_eq(&a, &c));
        assert!(a.texture.id >= 0x8000_0000);
        // Distinct atlases get distinct texture ids.
        assert_ne!(a.texture.id, c.texture.id);
    }

    #[test]
    fn ttf_font_probe_when_content_present() {
        let Some(root) = std::env::var_os("HL2_DIR") else {
            return;
        };
        let dir = std::path::PathBuf::from(root).join("hl2").join("resource");
        let Ok(bytes) = std::fs::read(dir.join("halflife2.ttf")) else {
            return;
        };
        let scheme = Scheme::fallback();
        let spec = scheme.resolve_font("HudNumbers", 720);
        let atlas = FontAtlas::from_ttf("halflife2".into(), 0x8000_0100, &bytes, &spec)
            .expect("shipped HalfLife2 TTF rasterises");
        assert!(!atlas.is_fallback());
        assert!(atlas.measure("0123456789") > 40.0);
        let mut draw = DrawList::new();
        let end = atlas.draw(&mut draw, 0.0, 0.0, "100", Color::rgb8(255, 208, 64));
        assert!(end > 20.0);
        assert!(draw.vertex_count() >= 12);
        // Registered aliases resolve through FontBook.
        let book = FontBook::new();
        book.register_font(&["halflife2"], bytes);
        assert!(book.has_raw_font("HalfLife2"));
        let resolved = book.resolve(&scheme, "HudNumbers", 720);
        assert!(!resolved.is_fallback());
    }
}
