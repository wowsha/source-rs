//! Face lightmap atlas build (M3 + P1): decode `ColorRGBExp32` luxels
//! from the BSP lighting lump, accumulate all light styles × style
//! intensities, RGBM-pack them into 1024x1024 RGBA8 atlas pages and
//! compute per-vertex lightmap UVs in atlas space.
//!
//! Format facts (verified against shipped HL2 bytes, SDK vrad, and
//! noclip; `docs/FORMATS.md` §2.1/§3.4/§6):
//! - Each luxel is 4 bytes: R,G,B mantissas + a **shared signed
//!   exponent** (the 4th byte sign-extended). Linear channel value is
//!   `byte * 2^exp / 255`, **not** clamped: HDR luxels legitimately
//!   exceed 1 (sunlight/bounce). BOTH LDR (lump 8) and HDR (lump 53)
//!   use this encoding in shipped v20 maps — there is no luxel normal
//!   and no RGB16F variant. `geometry.rs` prefers HDR lump 53 over LDR
//!   lump 8 (noclip `BSPFile.ts:1123`; HDR carries linear-light values),
//!   with LDR as fallback.
//! - `lightmap_size` stored on the face is the sample **count minus
//!   one** per axis (SDK vrad: `width = size[0] + 1` uniformly), so a
//!   face's luxel block is `(size[0]+1) * (size[1]+1)` luxels starting
//!   at `lightofs`, row-major (s fastest). A stored `[0,0]` is 1x1.
//! - Faces may carry up to four light styles (`DFace::styles()`,
//!   255-terminated). The lighting lump stores one full block per
//!   style, back to back; each style contributes
//!   `style_intensity[style] * decoded_luxel` to the face (noclip
//!   `Lightmap.ts:280-286`). BUMPLIGHT faces (`SURF_BUMPLIGHT`,
//!   texinfo flag 0x800) store four sample slices per style (primary +
//!   three directional basis slices, `BSPFile.ts:1504-1506`), so the
//!   per-style stride is 4× the primary block. This module reads the
//!   primary slice of every style and advances over the extra slices
//!   correctly; bumped-lightmap shading itself is P10 (needs normals).
//! - Pages are **RGBM-packed** (noclip `Lightmap.ts:11,133-150`,
//!   `RGBM_SCALE = 6.0`): `c = saturate(linear / 6)`,
//!   `a = ceil(max(c) * 255) / 255`, `rgb = c / a`, stored as RGBA8.
//!   The shader unpacks `rgb * a * 6.0`, preserving linear light up to
//!   6.0 without the old clamp-to-1 plateau. No scene-format change is
//!   needed (`LightmapPage` stays RGBA8). Quantisation matches noclip's
//!   packing exactly (including Uint8Array-style truncation).
//! - Per-vertex luxel coordinates use the texinfo lightmap vectors
//!   *including* the `+w` offset term, exactly as texture UVs do:
//!   `luxel = dot(pos, lmS.xyz) + lmS.w - mins.x` (and T/y), then the
//!   texel-centre `+0.5` is added when mapping into the atlas:
//!   `atlas_uv = (page_pos + luxel + 0.5) / page_size`. This matches
//!   noclip's `calcLightmapTexcoords` (their luxel coord already
//!   includes the +0.5) and `docs/FORMATS.md` §3.4. Verified on
//!   trainstation: 45,252 of 45,254 lit model-0..all face vertices
//!   land inside `[-0.5, size+0.5]` with this formula (the 2 outliers
//!   are displacement corners — see the clamp below).
//! - Coordinates are clamped to the rect's **texel-centre range**
//!   `[0.5, count-0.5]` in continuous texel space before atlas
//!   mapping, so a stray vertex (displacement corners whose corners
//!   fall outside their face's luxel extents, slightly-out-of-range
//!   extents) samples the edge texel centre instead of landing on
//!   padding texels or leaving `[0,1]`. Normal vertices already lie
//!   in `[0.5, count-0.5]` (extents are floor/ceil of the vertex
//!   range), so the clamp is a no-op for them.
//!
//! Packing is a simple shelf/row packer per page with 1 luxel of
//! padding *between* rects (right and below). The padding texels are
//! filled by **edge replication** (right column = last content
//! column, bottom row = last content row, corner = corner luxel),
//! so linear filtering at a rect edge blends into the face's own
//! edge colour, never into black padding or a neighbouring rect.
//! Pages are created lazily; a rect larger than a page (impossible
//! for shipped faces, max ~128 luxels) fails and the caller counts
//! it missing instead of panicking.
//!
//! Style accumulation is done at load time with the supplied intensity
//! table (default `1.0` for every style, matching the authored lump
//! state and noclip's default `'m'` patterns for HL2's animated style
//! ids 32–37). Runtime flicker would repack only changed faces; the
//! `StyleIntensities` table keeps that path open.

use asset_bsp::DFace;
use engine_core::scene::LightmapPage;

/// Atlas page edge length in luxels. Const for now; configurable later.
pub const LIGHTMAP_PAGE_SIZE: u32 = 1024;
/// Luxels of padding reserved after (right of / below) each rect.
pub const LIGHTMAP_PADDING: u32 = 1;
/// RGBM lightmap range: stored luxels cover `[0, 6]` linear.
pub const RGBM_SCALE: f32 = 6.0;
/// Source maximum light style count (`MAX_LIGHTSTYLES`).
pub const MAX_LIGHTSTYLES: usize = 64;

/// Per-style intensity table (`style id -> multiplier`), matching
/// `WorldLightingState.styleIntensities` in noclip. Index 0 is the
/// static style; HL2 animated styles (32–37) default to `1.0`.
pub type StyleIntensities = [f32; MAX_LIGHTSTYLES];

/// Default style intensities: every style at full intensity (the
/// authored lump snapshot). Shipped HL2 maps only use style 0 and
/// animated ids ≥ 32 whose noclip patterns are `'m'` (1.0), so this is
/// exact for static captures; `build_scene_with_stats_and_style_intensities`
/// accepts a live table for flicker.
pub fn default_style_intensities() -> StyleIntensities {
    [1.0; MAX_LIGHTSTYLES]
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PackedRect {
    pub page: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy)]
struct Shelf {
    x: u32,
    y: u32,
    row_height: u32,
}

/// Shelf packer + page pixel storage.
#[derive(Debug)]
pub(crate) struct LightmapAtlas {
    page_size: u32,
    pages: Vec<LightmapPage>,
    shelves: Vec<Shelf>,
}

impl Default for LightmapAtlas {
    fn default() -> Self {
        Self::new(LIGHTMAP_PAGE_SIZE)
    }
}

impl LightmapAtlas {
    pub(crate) fn new(page_size: u32) -> Self {
        LightmapAtlas {
            page_size,
            pages: Vec::new(),
            shelves: Vec::new(),
        }
    }

    pub(crate) fn page_size(&self) -> u32 {
        self.page_size
    }

    /// Linear RGB (RGBM-unpacked, range 0..6) of texel (`tx`, `ty`)
    /// inside `rect` (atlas coordinates `rect.x + tx`, `rect.y + ty`),
    /// for sampling a packed face's lightmap at an arbitrary point
    /// (detail-sprite tinting). `None` for out-of-rect texels or a
    /// missing page.
    pub(crate) fn texel_linear(&self, rect: PackedRect, tx: u32, ty: u32) -> Option<[f32; 3]> {
        if tx >= rect.width || ty >= rect.height {
            return None;
        }
        let page = self.pages.get(rect.page as usize)?;
        let x = (rect.x + tx) as usize;
        let y = (rect.y + ty) as usize;
        let stride = self.page_size as usize;
        let o = (y * stride + x) * 4;
        let px = page.rgba8.get(o..o + 4)?;
        Some(unpack_rgbm([px[0], px[1], px[2], px[3]]))
    }

    pub(crate) fn into_pages(self) -> Vec<LightmapPage> {
        self.pages
    }

    fn new_page(&mut self) -> u32 {
        let page = LightmapPage {
            width: self.page_size,
            height: self.page_size,
            rgba8: vec![0u8; (self.page_size as usize) * (self.page_size as usize) * 4],
        };
        self.pages.push(page);
        self.shelves.push(Shelf {
            x: 0,
            y: 0,
            row_height: 0,
        });
        (self.pages.len() - 1) as u32
    }

    /// Allocate a `width`x`height` luxel rect (no padding inside the
    /// rect; padding is reserved after it). Grows to a new row, then
    /// a new page, as needed. `None` only if the rect cannot fit a
    /// page at all.
    pub(crate) fn allocate(&mut self, width: u32, height: u32) -> Option<PackedRect> {
        let page_size = self.page_size;
        if width == 0 || height == 0 || width > page_size || height > page_size {
            return None;
        }
        if self.pages.is_empty() {
            self.new_page();
        }
        loop {
            let last = self.pages.len() - 1;
            let shelf = &mut self.shelves[last];
            // Both axes must fit: a tall rect can fit horizontally in
            // a bottom row while overflowing the page vertically.
            let fits_row = shelf
                .x
                .checked_add(width)
                .is_some_and(|end| end <= page_size)
                && shelf
                    .y
                    .checked_add(height)
                    .is_some_and(|end| end <= page_size);
            if fits_row {
                let rect = PackedRect {
                    page: last as u32,
                    x: shelf.x,
                    y: shelf.y,
                    width,
                    height,
                };
                shelf.x = shelf
                    .x
                    .saturating_add(width)
                    .saturating_add(LIGHTMAP_PADDING);
                shelf.row_height = shelf
                    .row_height
                    .max(height.saturating_add(LIGHTMAP_PADDING));
                return Some(rect);
            }
            // Doesn't fit the current row: start a new row on this page
            // (only when a row is actually in progress; at a fresh row
            // a non-fitting rect must mean the page itself is full).
            if shelf.row_height == 0 {
                self.new_page();
                continue;
            }
            let new_y = shelf.y.checked_add(shelf.row_height);
            if new_y.is_some_and(|y| y.checked_add(height).is_some_and(|e| e <= page_size)) {
                shelf.y = new_y.expect("checked above");
                shelf.x = 0;
                shelf.row_height = 0;
                continue;
            }
            // Page full: grow to the next page.
            self.new_page();
        }
    }

    /// RGBM-pack accumulated linear luxels (`width*height` entries, row
    /// major) into the page's RGBA8 storage.
    fn write_rect_linear(&mut self, rect: PackedRect, src: &[[f32; 3]]) {
        write_rect_linear_page(
            &mut self.pages[rect.page as usize],
            self.page_size,
            rect,
            src,
        );
    }
}

/// RGBM-pack accumulated linear luxels into `page` at `rect`, including
/// edge-replicated right/bottom padding (right column, bottom row,
/// corner) so linear filtering at rect edges never blends into stale or
/// zeroed padding. Shared by initial atlas packing and runtime
/// light-style repacks.
pub(crate) fn write_rect_linear_page(
    page: &mut LightmapPage,
    page_size: u32,
    rect: PackedRect,
    src: &[[f32; 3]],
) {
    let stride = page_size as usize;
    let x = rect.x as usize;
    let y = rect.y as usize;
    let w = rect.width as usize;
    let h = rect.height as usize;
    if src.len() < w.saturating_mul(h)
        || x.saturating_add(w) > stride
        || y.saturating_add(h) > stride
    {
        return;
    }
    for row in 0..h {
        let dst_row = (y + row) * stride + x;
        for col in 0..w {
            let [r, g, b, a] = pack_rgbm(src[row * w + col]);
            let d = (dst_row + col) * 4;
            page.rgba8[d] = r;
            page.rgba8[d + 1] = g;
            page.rgba8[d + 2] = b;
            page.rgba8[d + 3] = a;
        }
    }
    let texel = |page: &LightmapPage, tx: usize, ty: usize| -> [u8; 4] {
        let o = (ty * stride + tx) * 4;
        [
            page.rgba8[o],
            page.rgba8[o + 1],
            page.rgba8[o + 2],
            page.rgba8[o + 3],
        ]
    };
    let has_right = x + w < stride;
    let has_bottom = y + h < stride;
    if has_right {
        for row in 0..h {
            let v = texel(page, x + w - 1, y + row);
            let d = ((y + row) * stride + x + w) * 4;
            page.rgba8[d..d + 4].copy_from_slice(&v);
        }
    }
    if has_bottom {
        for col in 0..w {
            let v = texel(page, x + col, y + h - 1);
            let d = ((y + h) * stride + x + col) * 4;
            page.rgba8[d..d + 4].copy_from_slice(&v);
        }
    }
    if has_right && has_bottom {
        let v = texel(page, x + w - 1, y + h - 1);
        let d = ((y + h) * stride + x + w) * 4;
        page.rgba8[d..d + 4].copy_from_slice(&v);
    }
}

/// Decode one `ColorRGBExp32` luxel to linear RGB:
/// `byte * 2^(signed exp) / 255` per channel (noclip
/// `unpackColorRGBExp32`, `Lightmap.ts:114-119`), unclamped above 1 so
/// HDR luxels survive to RGBM packing. NaN becomes 0; huge positive
/// exponents clamp to `f32::MAX` (RGBM packing saturates at 6.0).
pub(crate) fn decode_luxel_linear(luxel: [u8; 4]) -> [f32; 3] {
    let exp = i32::from(luxel[3] as i8);
    let scale = 2f32.powi(exp) / 255.0;
    let channel = |byte: u8| -> f32 {
        let linear = f32::from(byte) * scale;
        if linear.is_finite() {
            linear.max(0.0)
        } else if linear > 0.0 {
            f32::MAX
        } else {
            0.0
        }
    };
    [channel(luxel[0]), channel(luxel[1]), channel(luxel[2])]
}

/// `saturate` with NaN mapped to 0 (noclip `saturate`).
fn saturate_unit(value: f32) -> f32 {
    if value.is_nan() || value <= 0.0 {
        0.0
    } else if value >= 1.0 {
        1.0
    } else {
        value
    }
}

/// RGBM-pack linear RGB (`range 0..RGBM_SCALE`) exactly like noclip's
/// `packRGBM` (`Lightmap.ts:133-150`): `c = saturate(rgb / 6)`,
/// `a = ceil(max(c) * 255) / 255`, `rgb = c / a`, stored 8-bit with
/// Uint8Array truncation. Alpha is always ≥1 so black unpacks to 0
/// rather than relying on zero alpha being special-cased.
pub(crate) fn pack_rgbm(rgb: [f32; 3]) -> [u8; 4] {
    let scale = 1.0 / RGBM_SCALE;
    let r = saturate_unit(rgb[0] * scale);
    let g = saturate_unit(rgb[1] * scale);
    let b = saturate_unit(rgb[2] * scale);
    let max_c = r.max(g).max(b).max(1.0e-6);
    let alpha = (max_c * 255.0).ceil().clamp(1.0, 255.0) as u8;
    let mul = f32::from(alpha) / 255.0;
    let inv = 1.0 / mul;
    let byte = |c: f32| (saturate_unit(c * inv) * 255.0) as u8;
    [byte(r), byte(g), byte(b), alpha]
}

/// RGBM-unpack stored RGBA8 back to linear RGB (`rgb * a * 6.0`).
pub(crate) fn unpack_rgbm(px: [u8; 4]) -> [f32; 3] {
    let a = f32::from(px[3]) / 255.0;
    let scale = a * RGBM_SCALE / 255.0;
    [
        f32::from(px[0]) * scale,
        f32::from(px[1]) * scale,
        f32::from(px[2]) * scale,
    ]
}

/// Try to pack `face`'s samples out of `lighting` into the atlas,
/// accumulating every style block × `style_intensities[style_id]`.
/// Returns the packed rect, or `None` when the face should count as
/// lightmap-missing: no styles (first style is the 255 terminator),
/// negative stored size, any style block outside the lighting lump, or
/// a rect that fits no page. Unlit faces (`lightofs < 0`) are the
/// caller's case to skip *without* counting missing — this helper
/// assumes `lightofs >= 0`.
///
/// `has_bumpmap_samples` must be true for faces with
/// `SURF_BUMPLIGHT` (texinfo flag 0x800): their per-style block is four
/// sample slices (primary + 3 basis slices), so styles 1+ are read
/// after skipping the extra slices; only the primary slice is packed
/// (bumped-lightmap shading is P10).
pub(crate) fn pack_face_with_style(
    atlas: &mut LightmapAtlas,
    face: &DFace,
    lighting: &[u8],
    style_intensities: &StyleIntensities,
    has_bumpmap_samples: bool,
) -> Option<PackedRect> {
    let styles = face.styles();
    if styles.is_empty() {
        return None;
    }
    let [width, height] = face.lightmap_sample_count()?;
    let start = usize::try_from(face.lightofs()).ok()?;
    let accum = accumulate_face_style_blocks(
        lighting,
        styles,
        start,
        width,
        height,
        has_bumpmap_samples,
        style_intensities,
    )?;
    let rect = atlas.allocate(width, height)?;
    atlas.write_rect_linear(rect, &accum);
    Some(rect)
}

/// Accumulate every style block of one face into linear RGB luxels
/// (`width * height`, row-major), validating all style blocks lie inside
/// `lighting`. Shared by initial packing and runtime light-style repacks.
#[allow(clippy::too_many_arguments)]
fn accumulate_face_style_blocks(
    lighting: &[u8],
    styles: &[u8],
    start: usize,
    width: u32,
    height: u32,
    has_bumpmap_samples: bool,
    style_intensities: &StyleIntensities,
) -> Option<Vec<[f32; 3]>> {
    if styles.is_empty() {
        return None;
    }
    let luxels = (width as usize).checked_mul(height as usize)?;
    let primary_bytes = luxels.checked_mul(4)?;
    let slices = if has_bumpmap_samples { 4usize } else { 1usize };
    let style_stride = primary_bytes.checked_mul(slices)?;
    let total = style_stride.checked_mul(styles.len())?;
    let end = start.checked_add(total)?;
    if end > lighting.len() {
        return None;
    }
    let mut accum = vec![[0.0f32; 3]; luxels];
    for (slot, &style_id) in styles.iter().enumerate() {
        let Some(&intensity) = style_intensities.get(style_id as usize) else {
            continue;
        };
        if !intensity.is_finite() || intensity <= 0.0 {
            continue;
        }
        let style_primary = start + slot * style_stride;
        let primary = lighting.get(style_primary..style_primary + primary_bytes)?;
        for (dst, px) in accum.iter_mut().zip(primary.chunks_exact(4)) {
            let lin = decode_luxel_linear([px[0], px[1], px[2], px[3]]);
            dst[0] += lin[0] * intensity;
            dst[1] += lin[1] * intensity;
            dst[2] += lin[2] * intensity;
        }
    }
    Some(accum)
}

/// One packed face tracked for runtime light-style repacking: its atlas
/// rect and the raw light-block location/style list in the lighting lump.
#[derive(Debug, Clone)]
pub(crate) struct AnimatedLightmapFace {
    rect: PackedRect,
    styles: Vec<u8>,
    start: usize,
    width: u32,
    height: u32,
    has_bumpmap_samples: bool,
}

/// Record a successfully packed face for runtime style repacking.
pub(crate) fn record_animated_face(
    face: &DFace,
    rect: PackedRect,
    has_bumpmap_samples: bool,
) -> Option<AnimatedLightmapFace> {
    let start = usize::try_from(face.lightofs()).ok()?;
    let [width, height] = face.lightmap_sample_count()?;
    let styles = face.styles();
    if styles.is_empty() {
        return None;
    }
    Some(AnimatedLightmapFace {
        rect,
        styles: styles.to_vec(),
        start,
        width,
        height,
        has_bumpmap_samples,
    })
}

/// Runtime light-style repacker (P1): keeps the face light blocks and
/// atlas rects produced by [`build_scene_impl`] so [`Self::repack`] can
/// re-accumulate only faces whose styles changed and write their packed
/// RGBM rects back into the existing [`LightmapPage`] buffers. The
/// renderer re-uploads the changed pages without rebuilding geometry.
#[derive(Debug, Clone)]
pub struct LightmapStyleAnimator {
    lighting: Vec<u8>,
    faces: Vec<AnimatedLightmapFace>,
    current: StyleIntensities,
}

impl LightmapStyleAnimator {
    /// Empty animator for a placeholder (boot/loading) scene with no map yet.
    pub fn empty() -> Self {
        Self::new(Vec::new(), Vec::new(), default_style_intensities())
    }

    pub(crate) fn new(
        lighting: Vec<u8>,
        faces: Vec<AnimatedLightmapFace>,
        initial: StyleIntensities,
    ) -> Self {
        Self {
            lighting,
            faces,
            current: initial,
        }
    }

    /// Number of packed faces whose styles can be repacked at runtime.
    pub fn face_count(&self) -> usize {
        if self.lighting.is_empty() {
            0
        } else {
            self.faces.len()
        }
    }

    /// Current intensity table this animator's pages were packed with.
    pub fn intensities(&self) -> &StyleIntensities {
        &self.current
    }

    /// Repack pages for `intensities`. Returns true when at least one
    /// face actually changed (a style on that face changed) and pages
    /// were rewritten; false means pages are untouched and need no
    /// re-upload. Faces whose styles did not change keep their bytes.
    pub fn repack(&mut self, intensities: &StyleIntensities, pages: &mut [LightmapPage]) -> bool {
        let mut changed_styles = [false; MAX_LIGHTSTYLES];
        let mut any_style_changed = false;
        for (style, changed) in changed_styles.iter_mut().enumerate() {
            let new_value = intensities.get(style).copied().unwrap_or(1.0);
            let old_value = self.current[style];
            if (new_value - old_value).abs() > 1.0e-6
                || (new_value.is_finite() != old_value.is_finite())
            {
                *changed = true;
                any_style_changed = true;
            }
        }
        if !any_style_changed {
            return false;
        }
        let mut touched = false;
        for face in &self.faces {
            let affects_face = face.styles.iter().any(|&style_id| {
                changed_styles
                    .get(style_id as usize)
                    .copied()
                    .unwrap_or(false)
            });
            if !affects_face {
                continue;
            }
            let Some(accum) = accumulate_face_style_blocks(
                &self.lighting,
                &face.styles,
                face.start,
                face.width,
                face.height,
                face.has_bumpmap_samples,
                intensities,
            ) else {
                continue;
            };
            let Some(page) = pages.get_mut(face.rect.page as usize) else {
                continue;
            };
            let page_size = page.width;
            write_rect_linear_page(page, page_size, face.rect, &accum);
            touched = true;
        }
        self.current = *intensities;
        touched
    }
}

/// [`pack_face_with_style`] with default (all-1.0) style intensities
/// and no bumpmap slice stride. Convenience for tests.
#[cfg(test)]
pub(crate) fn pack_face(
    atlas: &mut LightmapAtlas,
    face: &DFace,
    lighting: &[u8],
) -> Option<PackedRect> {
    pack_face_with_style(atlas, face, lighting, &default_style_intensities(), false)
}

/// Per-vertex lightmap UVs (atlas space) for one packed face.
/// `luxel = dot(pos, vec.xyz) + vec.w - mins` per axis (the `+w`
/// term matters: 2,728 of 2,873 trainstation texinfos have `w != 0`
/// on the texture axes), texel-centre `+0.5`, clamped to the rect's
/// texel-centre range `[0.5, count-0.5]`,
/// then `(page_pos + coord) / page_size`.
pub(crate) fn face_lm_uvs(
    positions: &[[f32; 3]],
    lightmap_s: [f32; 4],
    lightmap_t: [f32; 4],
    face: &DFace,
    rect: PackedRect,
    page_size: u32,
) -> Vec<[f32; 2]> {
    let mins = face.lightmap_mins();
    // Clamp to texel centres [0.5, count-0.5]: an outlier vertex
    // (e.g. a displacement corner outside its face extents) then
    // samples the edge texel, never padding texels beyond the rect.
    let clamp_coord = |raw: f32, count: u32| -> f32 {
        if !raw.is_finite() {
            0.5
        } else {
            raw.clamp(0.5, (count as f32 - 0.5).max(0.5))
        }
    };
    let page = page_size as f32;
    positions
        .iter()
        .map(|pos| {
            let luxel_x = pos[0] * lightmap_s[0]
                + pos[1] * lightmap_s[1]
                + pos[2] * lightmap_s[2]
                + lightmap_s[3]
                - mins[0] as f32
                + 0.5;
            let luxel_y = pos[0] * lightmap_t[0]
                + pos[1] * lightmap_t[1]
                + pos[2] * lightmap_t[2]
                + lightmap_t[3]
                - mins[1] as f32
                + 0.5;
            [
                (rect.x as f32 + clamp_coord(luxel_x, rect.width)) / page,
                (rect.y as f32 + clamp_coord(luxel_y, rect.height)) / page,
            ]
        })
        .collect()
}

/// Per-vertex lightmap UVs (atlas space) for one packed
/// *displacement* face, from grid fractions `(tx, ty)` in `[0, 1]`
/// (row-major over the `2^power + 1` grid).
///
/// This is the noclip/`docs/FORMATS.md` §4.3 approximation:
/// continuous luxel coord = `fraction * stored_size + 0.5`, where
/// `stored_size = count - 1` is the face's
/// `m_LightmapTextureSizeInLuxels` — equivalently
/// `fraction * (rect.width - 1) + 0.5` with the packed rect's sample
/// counts. The result is clamped to the same texel-centre range
/// `[0.5, count - 0.5]` as [`face_lm_uvs`] before atlas mapping.
///
/// Deliberately *not* the texinfo projection of the (displaced)
/// positions used for flat faces, and deliberately ignoring lump 34
/// barycentric sample positions and lump 32 lightmap alphas (alphas
/// are blend weights between lightmap samples, not placement —
/// exact per-sample positions/alphas are M7/M8 work). The grid
/// fraction mapping keeps every grid vertex inside the face's own
/// rect instead of clamping corners that texinfo projection places
/// slightly outside the luxel extents.
pub(crate) fn disp_face_lm_uvs(
    grid_fractions: &[[f32; 2]],
    rect: PackedRect,
    page_size: u32,
) -> Vec<[f32; 2]> {
    let clamp_coord = |raw: f32, count: u32| -> f32 {
        if !raw.is_finite() {
            0.5
        } else {
            raw.clamp(0.5, (count as f32 - 0.5).max(0.5))
        }
    };
    let page = page_size as f32;
    let size_x = (rect.width as f32 - 1.0).max(0.0);
    let size_y = (rect.height as f32 - 1.0).max(0.0);
    grid_fractions
        .iter()
        .map(|&[tx, ty]| {
            [
                (rect.x as f32 + clamp_coord(tx * size_x + 0.5, rect.width)) / page,
                (rect.y as f32 + clamp_coord(ty * size_y + 0.5, rect.height)) / page,
            ]
            .map(|v| if v.is_finite() { v } else { 0.0 })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(styles: [u8; 4], lightofs: i32, size: [i32; 2]) -> DFace {
        DFace {
            planenum: 0,
            side: 0,
            on_node: 0,
            firstedge: 0,
            numedges: 4,
            texinfo: 0,
            dispinfo: -1,
            surface_fog_volume_id: -1,
            styles,
            lightofs,
            area: 0.0,
            lightmap_texture_mins_in_luxels: [0, 0],
            lightmap_texture_size_in_luxels: size,
            orig_face: 0,
            num_prims: 0,
            first_prim_id: 0,
            smoothing_groups: 0,
        }
    }

    #[test]
    fn decode_luxel_rgb_exp32_linear() {
        // exp 0: values pass through the byte range / 255.
        let [r, g, b] = decode_luxel_linear([255, 128, 0, 0]);
        assert!((r - 1.0).abs() < 1e-6);
        assert!((g - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(b, 0.0);
        // exp -1 (byte 255 signed): halved.
        let [r, g, _] = decode_luxel_linear([255, 128, 0, 255]);
        assert!((r - 0.5).abs() < 1e-6);
        assert!((g - 64.0 / 255.0).abs() < 1e-6);
        // exp +1: values above 1 are preserved (HDR!).
        let [r, g, _] = decode_luxel_linear([128, 32, 0, 1]);
        assert!((r - 256.0 / 255.0).abs() < 1e-6);
        assert!((g - 64.0 / 255.0).abs() < 1e-6);
        assert!(r > 1.0, "HDR luxel must not clamp at decode");
        // exp +2 on 255 -> ~4.0; exp +3 -> ~8.0 (RGBM saturates later).
        let [r, _, _] = decode_luxel_linear([255, 0, 0, 2]);
        assert!((r - 4.0).abs() < 1e-5);
        let [r, _, _] = decode_luxel_linear([255, 0, 0, 3]);
        assert!((r - 8.0).abs() < 1e-4);
        // Large negative exp (seen in shipped padding luxels): ~0.
        let tiny = decode_luxel_linear([183, 189, 193, 235]);
        assert!(tiny.iter().all(|v| *v >= 0.0 && *v < 1e-6), "{tiny:?}");
        // exp byte 0x80 = -128: still no panic, effectively zero.
        let smallest = decode_luxel_linear([255, 255, 255, 128]);
        assert!(
            smallest
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0 && *v < 1e-6)
        );
    }

    #[test]
    fn rgbm_pack_roundtrip_and_saturation() {
        // Exact packed bytes for linear red 1.0 (noclip RGBM_SCALE=6):
        // c = 1/6, ceil((1/6)*255)=43, mul=43/255, rgb=trunc((1/6)/(43/255)*255)=252.
        assert_eq!(pack_rgbm([1.0, 0.0, 0.0]), [252, 0, 0, 43]);
        // Black still gets alpha 1 (no zero-alpha special case).
        assert_eq!(pack_rgbm([0.0, 0.0, 0.0]), [0, 0, 0, 1]);
        // 2.0 round-trips within ~1% (old 8-bit linear pages clamped to 1).
        let packed = pack_rgbm([2.0, 2.0, 2.0]);
        let unpacked = unpack_rgbm(packed);
        assert!(
            (1.9..=2.1).contains(&unpacked[0]),
            "2.0 RGBM roundtrip got {unpacked:?}"
        );
        // Range up to 6.0 preserved; above 6 saturates at 6 (RGBM cap).
        let six = unpack_rgbm(pack_rgbm([6.0, 6.0, 6.0]));
        assert!((six[0] - 6.0).abs() < 0.05, "6.0 roundtrip got {six:?}");
        let sat = unpack_rgbm(pack_rgbm([10.0, 10.0, 10.0]));
        assert!(
            (sat[0] - 6.0).abs() < 0.05,
            ">6 saturates at 6, got {sat:?}"
        );
        // Chromatic values keep relative channels; small values survive.
        let c = unpack_rgbm(pack_rgbm([0.5, 0.25, 0.125]));
        assert!((c[0] - 0.5).abs() < 0.025);
        assert!((c[1] - 0.25).abs() < 0.025);
        assert!((c[2] - 0.125).abs() < 0.02);
        let tiny = unpack_rgbm(pack_rgbm([0.001, 0.001, 0.001]));
        assert!((tiny[0] - 0.001).abs() < 0.001 && tiny[0] > 0.0);
        // NaN channel -> 0, inf -> saturated 6.
        let nan = unpack_rgbm(pack_rgbm([f32::NAN, 1.0, 0.0]));
        assert_eq!(nan[0], 0.0);
        assert!((nan[1] - 1.0).abs() < 0.05);
        assert!((unpack_rgbm(pack_rgbm([f32::INFINITY, 0.0, 0.0]))[0] - 6.0).abs() < 0.05);
    }

    #[test]
    fn pack_face_bounds_and_styles() {
        let lighting = [200u8; 16]; // one 2x2 block
        let mut atlas = LightmapAtlas::new(64);
        // Happy path: size [1,1] is a 2x2 block at offset 0.
        let f = face([0, 255, 255, 255], 0, [1, 1]);
        let rect = pack_face(&mut atlas, &f, &lighting).expect("packs");
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (0, 0, 2, 2));
        // Empty styles (first byte 255) -> missing even with lightofs.
        let f = face([255, 255, 255, 255], 0, [1, 1]);
        assert!(pack_face(&mut atlas, &f, &lighting).is_none());
        // Negative stored size -> missing.
        let f = face([0, 255, 255, 255], 0, [-1, 1]);
        assert!(pack_face(&mut atlas, &f, &lighting).is_none());
        // Block running past the lump -> missing, no panic.
        let f = face([0, 255, 255, 255], 8, [1, 1]);
        assert!(pack_face(&mut atlas, &f, &lighting).is_none());
        // Multi-style face whose later block runs past the lump -> missing.
        let f = face([0, 37, 255, 255], 0, [1, 1]);
        assert!(pack_face(&mut atlas, &f, &lighting).is_none());
        // Negative lightofs passed here by mistake -> still no panic.
        let f = face([0, 255, 255, 255], -1, [1, 1]);
        assert!(pack_face(&mut atlas, &f, &lighting).is_none());
    }

    #[test]
    fn pack_face_accumulates_all_styles_with_intensities() {
        // 1x1 face, two styles (0 and 37): style0 red 1.0, style 37 green 0.5.
        // Each style block is 1 luxel * 4 bytes (no bumpmap slices).
        let lighting = [
            255, 0, 0, 0, // style 0: linear (1, 0, 0)
            0, 128, 0, 255, // style 37: exp -1 -> linear (0, 0.5, 0)
        ];
        let f = face([0, 37, 255, 255], 0, [0, 0]);
        // Default intensities (all 1.0): sum = (1.0, 0.5, 0.0).
        let mut atlas = LightmapAtlas::new(64);
        let rect = pack_face(&mut atlas, &f, &lighting).expect("packs both styles");
        let v = atlas.texel_linear(rect, 0, 0).expect("texel");
        assert!((v[0] - 1.0).abs() < 0.01, "red {v:?}");
        assert!(
            (v[1] - 128.0 / 255.0 / 2.0).abs() < 0.01,
            "green from style 37 exp -1: {v:?}"
        );
        assert!(v[2].abs() < 1e-6, "blue {v:?}");

        // Explicit intensities: style37 at 0.5 -> (1.0, ~0.125, 0.0).
        let mut styles = default_style_intensities();
        styles[37] = 0.5;
        let mut atlas = LightmapAtlas::new(64);
        let rect = pack_face_with_style(&mut atlas, &f, &lighting, &styles, false).expect("packs");
        let v = atlas.texel_linear(rect, 0, 0).expect("texel");
        assert!((v[0] - 1.0).abs() < 0.01, "red {v:?}");
        assert!((v[1] - 128.0 / 255.0 / 4.0).abs() < 0.01, "green {v:?}");

        // Style 37 off (intensity 0): only style 0 remains.
        styles[37] = 0.0;
        let mut atlas = LightmapAtlas::new(64);
        let rect = pack_face_with_style(&mut atlas, &f, &lighting, &styles, false).expect("packs");
        let v = atlas.texel_linear(rect, 0, 0).expect("texel");
        assert!((v[0] - 1.0).abs() < 0.01);
        assert!(
            v[1].abs() < 1e-6,
            "zero-intensity style must not contribute: {v:?}"
        );

        // Four styles accumulate with HDR values preserved (sum 2.5 keeps >1).
        let hdr = [
            128, 0, 0, 1, // 256/255 ~ 1.004
            128, 0, 0, 0, // 128/255 ~ 0.502
            128, 0, 0, 0, 128, 0, 0, 0,
        ];
        let f4 = face([0, 32, 33, 34], 0, [0, 0]);
        let mut atlas = LightmapAtlas::new(64);
        let rect = pack_face(&mut atlas, &f4, &hdr).expect("packs 4 styles");
        let v = atlas.texel_linear(rect, 0, 0).expect("texel");
        assert!(v[0] > 2.0 && v[0] < 2.7, "HDR style sum preserved: {v:?}");
    }

    #[test]
    fn pack_face_skips_bumpmap_slices_between_styles() {
        // BUMPLIGHT face: each style occupies 4 slices of 1x1 luxels.
        // style0 primary red; its 3 basis slices are poison green.
        // style 37 primary blue must be read 16 bytes later, not at offset 4.
        let lighting = [
            255, 0, 0, 0, // style0 slice0: red
            0, 255, 0, 0, // style0 slice1 (basis)
            0, 255, 0, 0, // style0 slice2 (basis)
            0, 255, 0, 0, // style0 slice3 (basis)
            0, 0, 255, 0, // style 37 slice0: blue
            0, 255, 0, 0, // style 37 slice1
            0, 255, 0, 0, 0, 255, 0, 0,
        ];
        let f = face([0, 37, 255, 255], 0, [0, 0]);
        let mut atlas = LightmapAtlas::new(64);
        let rect = pack_face_with_style(
            &mut atlas,
            &f,
            &lighting,
            &default_style_intensities(),
            true,
        )
        .expect("packs bumpmap face");
        let v = atlas.texel_linear(rect, 0, 0).expect("texel");
        assert!((v[0] - 1.0).abs() < 0.01, "red {v:?}");
        assert!((v[2] - 1.0).abs() < 0.01, "blue from second style {v:?}");
        assert!(
            v[1].abs() < 1e-6,
            "basis slices must not leak into primary: {v:?}"
        );
    }

    #[test]
    fn shelf_packer_pages_and_padding() {
        // 8x8 pages, 3x3 rects + 1 padding: 2 per row (x=0,4;
        // next x=8 wraps), 2 rows (y=0,4) -> 4 per page.
        let mut atlas = LightmapAtlas::new(8);
        let mut rects = Vec::new();
        for _ in 0..9 {
            rects.push(atlas.allocate(3, 3).expect("fits"));
        }
        assert_eq!(rects[0].page, 0);
        assert_eq!((rects[1].x, rects[1].y), (4, 0));
        assert_eq!((rects[2].x, rects[2].y), (0, 4));
        assert_eq!((rects[4].x, rects[4].y), (0, 0));
        assert_eq!(rects[4].page, 1);
        assert_eq!(rects[8].page, 2);
        let pages = atlas.into_pages();
        assert_eq!(pages.len(), 3);
        // Rects larger than a page never pack.
        let mut atlas = LightmapAtlas::new(8);
        assert!(atlas.allocate(9, 1).is_none());
        assert!(atlas.allocate(0, 1).is_none());

        // Tall rect in a short bottom row: fits horizontally at y=7
        // only if height is ignored (7+2 > 8) — must go to a new page
        // instead of writing past the page bottom.
        let mut atlas = LightmapAtlas::new(8);
        atlas.allocate(8, 6).expect("packs");
        let short = atlas.allocate(3, 1).expect("packs");
        assert_eq!((short.page, short.y), (0, 7));
        let tall = atlas.allocate(3, 2).expect("packs");
        assert_eq!(tall.page, 1);
        assert_eq!((tall.x, tall.y), (0, 0));
    }

    #[test]
    fn lm_uvs_clamp_to_texel_centres_and_padding_is_edge_replicated() {
        // 2x2 rect at the origin of a 64px page; identity lightmap
        // vecs, mins [0,0]. Outlier positions far outside the rect
        // must land on edge texel centres (0.5 / 1.5), never on the
        // padding texels at continuous coords 2.0+.
        let f = face([0, 255, 255, 255], 0, [1, 1]);
        let rect = PackedRect {
            page: 0,
            x: 0,
            y: 0,
            width: 2,
            height: 2,
        };
        let positions = [[-100.0, 100.0, 0.0], [100.0, -100.0, 0.0]];
        let uvs = face_lm_uvs(
            &positions,
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            &f,
            rect,
            64,
        );
        assert_eq!(uvs[0], [0.5 / 64.0, 1.5 / 64.0]);
        assert_eq!(uvs[1], [1.5 / 64.0, 0.5 / 64.0]);

        // Padding texels replicate the rect edge (right/bottom/corner).
        let lighting: [u8; 16] = [
            255, 0, 0, 0, 0, 255, 0, 0, // row0: red, green
            0, 0, 255, 0, 128, 64, 32, 0, // row1: blue, (128,64,32)
        ];
        let mut atlas = LightmapAtlas::new(64);
        let rect = pack_face(&mut atlas, &f, &lighting).expect("packs");
        assert_eq!((rect.x, rect.y), (0, 0));
        let pages = atlas.into_pages();
        let px = |x: usize, y: usize| -> [u8; 4] {
            let o = (y * 64 + x) * 4;
            pages[0].rgba8[o..o + 4].try_into().expect("texel")
        };
        assert_eq!(px(2, 0), px(1, 0), "right pad = right edge");
        assert_eq!(px(0, 2), px(0, 1), "bottom pad = bottom edge");
        assert_eq!(px(2, 2), px(1, 1), "corner pad = corner luxel");
        assert_eq!(px(3, 0), [0, 0, 0, 0], "beyond the 1px pad: untouched");
        assert_eq!(px(0, 3), [0, 0, 0, 0]);
        // Content texels decode to the expected linear colours.
        let lin = |p: [u8; 4]| unpack_rgbm(p);
        let red = lin(px(0, 0));
        assert!((red[0] - 1.0).abs() < 0.01 && red[1] < 0.01);
        let green = lin(px(1, 0));
        assert!((green[1] - 1.0).abs() < 0.01);
        let blue = lin(px(0, 1));
        assert!((blue[2] - 1.0).abs() < 0.01);
        let mix = lin(px(1, 1));
        assert!((mix[0] - 128.0 / 255.0).abs() < 0.01);
        assert!((mix[1] - 64.0 / 255.0).abs() < 0.01);
        assert!((mix[2] - 32.0 / 255.0).abs() < 0.01);
    }

    #[test]
    fn disp_lm_uvs_use_grid_fractions_over_the_rect() {
        // 5x5 luxel rect (stored size 4) at page (10, 20) of a 100px
        // page. Continuous coords: fraction * 4 + 0.5, so 0 -> 0.5
        // and 1 -> 4.5 (the texel-centre range), 0.25 -> 1.5.
        let rect = PackedRect {
            page: 0,
            x: 10,
            y: 20,
            width: 5,
            height: 5,
        };
        let fractions = [[0.0, 0.0], [1.0, 0.0], [0.25, 0.5], [1.0, 1.0]];
        let uvs = disp_face_lm_uvs(&fractions, rect, 100);
        let p = 100.0f32;
        assert_eq!(
            uvs,
            vec![
                [(10.0 + 0.5) / p, (20.0 + 0.5) / p],
                [(10.0 + 4.5) / p, (20.0 + 0.5) / p],
                [(10.0 + 1.5) / p, (20.0 + 2.5) / p],
                [(10.0 + 4.5) / p, (20.0 + 4.5) / p],
            ]
        );
        // Out-of-range fractions clamp to the texel-centre range.
        let clamped = disp_face_lm_uvs(&[[-1.0, 2.0]], rect, 100);
        assert_eq!(clamped, vec![[(10.0 + 0.5) / p, (20.0 + 4.5) / p]]);
    }

    #[test]
    fn lightmap_style_animator_repacks_only_changed_faces_and_padding() {
        // Two 1x1 faces: A style 0 red at offset 0; B styles 0 red and
        // style 1 green at offset 4. Default intensities all 1.0.
        let lighting = [
            255, 0, 0, 0, // face A style 0: linear red 1.0
            255, 0, 0, 0, // face B style 0: linear red 1.0
            0, 255, 0, 0, // face B style 1: linear green 1.0
        ];
        let face_a = face([0, 255, 255, 255], 0, [0, 0]);
        let face_b = face([0, 1, 255, 255], 4, [0, 0]);
        let initial = default_style_intensities();
        let mut atlas = LightmapAtlas::new(64);
        let rect_a =
            pack_face_with_style(&mut atlas, &face_a, &lighting, &initial, false).expect("pack A");
        let rect_b =
            pack_face_with_style(&mut atlas, &face_b, &lighting, &initial, false).expect("pack B");
        let mut pages = atlas.into_pages();
        let record_a = record_animated_face(&face_a, rect_a, false).expect("record A");
        let record_b = record_animated_face(&face_b, rect_b, false).expect("record B");
        let mut animator =
            LightmapStyleAnimator::new(lighting.to_vec(), vec![record_a, record_b], initial);
        assert_eq!(animator.face_count(), 2);

        let page = &pages[0];
        let stride = page.width as usize;
        let texel = |page: &LightmapPage, x: u32, y: u32| -> [u8; 4] {
            let o = ((y as usize) * stride + x as usize) * 4;
            page.rgba8[o..o + 4].try_into().expect("4-byte texel")
        };
        let uncompressed_red_green = |px: [u8; 4]| unpack_rgbm(px);
        let b_before = texel(page, rect_b.x, rect_b.y);
        let lin_b = uncompressed_red_green(b_before);
        assert!((lin_b[0] - 1.0).abs() < 0.02, "B red {lin_b:?}");
        assert!((lin_b[1] - 1.0).abs() < 0.02, "B green {lin_b:?}");
        let a_before = texel(page, rect_a.x, rect_a.y);

        // Turning only style 1 off changes only face B; A's bytes and
        // padding stay untouched, and B's right/bottom padding tracks
        // the new edge colour (red only).
        let mut intensities = default_style_intensities();
        intensities[1] = 0.0;
        assert!(animator.repack(&intensities, &mut pages));
        let page = &pages[0];
        assert_eq!(texel(page, rect_a.x, rect_a.y), a_before, "A untouched");
        let lin_b = uncompressed_red_green(texel(page, rect_b.x, rect_b.y));
        assert!((lin_b[0] - 1.0).abs() < 0.02, "B red kept {lin_b:?}");
        assert!(lin_b[1] < 0.02, "B green removed {lin_b:?}");
        assert_eq!(
            texel(page, rect_b.x + rect_b.width, rect_b.y),
            texel(page, rect_b.x + rect_b.width - 1, rect_b.y),
            "right padding replicates new edge"
        );
        assert_eq!(
            texel(page, rect_b.x, rect_b.y + rect_b.height),
            texel(page, rect_b.x, rect_b.y + rect_b.height - 1),
            "bottom padding replicates new edge"
        );
        let pixels_after_first = pages[0].rgba8.clone();

        // Re-applying identical intensities reports no change and leaves
        // the page bytes untouched.
        assert!(!animator.repack(&intensities, &mut pages));
        assert_eq!(pages[0].rgba8, pixels_after_first);

        // Turning style 0 off changes both faces (black + padding).
        intensities[0] = 0.0;
        assert!(animator.repack(&intensities, &mut pages));
        let page = &pages[0];
        for rect in [rect_a, rect_b] {
            for dy in 0..=1u32 {
                for dx in 0..=1u32 {
                    let lin = unpack_rgbm(texel(page, rect.x + dx, rect.y + dy));
                    assert!(lin.iter().all(|c| *c < 1e-4), "{lin:?} must be black");
                }
            }
        }

        // No faces / no lighting => face_count 0 and repack is a no-op.
        let mut empty =
            LightmapStyleAnimator::new(Vec::new(), Vec::new(), default_style_intensities());
        assert_eq!(empty.face_count(), 0);
        let mut changed = default_style_intensities();
        changed[1] = 0.5;
        assert!(!empty.repack(&changed, &mut pages));
    }
}
