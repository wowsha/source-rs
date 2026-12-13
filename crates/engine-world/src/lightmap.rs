//! Face lightmap atlas build (M3): decode `ColorRGBExp32` luxels
//! from the BSP lighting lump into 1024x1024 RGBA8 atlas pages and
//! compute per-vertex lightmap UVs in atlas space.
//!
//! Format facts (verified against shipped HL2 bytes, SDK vrad, and
//! noclip; `docs/FORMATS.md` §2.1/§3.4/§6):
//! - Each luxel is 4 bytes: R,G,B mantissas + a **shared signed
//!   exponent** (the 4th byte sign-extended). Linear channel value is
//!   `byte * 2^exp / 255`. BOTH LDR (lump 8) and HDR (lump 53) use
//!   this encoding in shipped v20 maps — there is no luxel normal and
//!   no RGB16F variant. Same first-face samples decode with exp -1
//!   (byte 255) to ~0.45 in both lumps; the lumps differ elsewhere
//!   (trainstation: 74% of bytes differ, HDR carries the wider range).
//!   Which lump to decode is the caller's choice (`geometry.rs`
//!   currently prefers LDR lump 8, HDR as fallback, while M3 has no
//!   HDR tonemap); this module is lump-agnostic.
//! - `lightmap_size` stored on the face is the sample **count minus
//!   one** per axis (SDK vrad: `width = size[0] + 1` uniformly), so a
//!   face's luxel block is `(size[0]+1) * (size[1]+1)` luxels starting
//!   at `lightofs`, row-major (s fastest). A stored `[0,0]` is 1x1.
//! - Only style 0 (the first entry of `DFace::styles()`) is packed.
//!   Animated/switchable styles (37, 35, ...) and BUMPLIGHT's three
//!   extra sample sets (which follow style 0's block, x4 total) are
//!   out of scope for M3 — later milestones may accumulate styles.
//!   Displacement faces (M6) reuse the same packed rect with
//!   grid-fraction UVs ([`disp_face_lm_uvs`]); exact lump-34 sample
//!   positions arrive in M7/M8.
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

use asset_bsp::DFace;
use engine_core::scene::LightmapPage;

/// Atlas page edge length in luxels. Const for now; configurable later.
pub const LIGHTMAP_PAGE_SIZE: u32 = 1024;
/// Luxels of padding reserved after (right of / below) each rect.
pub const LIGHTMAP_PADDING: u32 = 1;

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

    /// Linear (0..1) RGB of texel (`tx`, `ty`) inside `rect`
    /// (atlas coordinates `rect.x + tx`, `rect.y + ty`), for
    /// sampling a packed face's lightmap at an arbitrary point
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
        let px = page.rgba8.get(o..o + 3)?;
        Some([
            f32::from(px[0]) / 255.0,
            f32::from(px[1]) / 255.0,
            f32::from(px[2]) / 255.0,
        ])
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

    /// Decode `src` (row-major luxels for `rect`, exactly
    /// `width*height` samples) into the page's RGBA8 storage.
    pub(crate) fn write_rect(&mut self, rect: PackedRect, src: &[u8]) {
        debug_assert_eq!(
            src.len(),
            (rect.width as usize) * (rect.height as usize) * 4
        );
        let stride = self.page_size as usize;
        let page = &mut self.pages[rect.page as usize];
        for row in 0..rect.height as usize {
            let dst_row = (rect.y as usize + row) * stride + rect.x as usize;
            for col in 0..rect.width as usize {
                let s = (row * rect.width as usize + col) * 4;
                let d = (dst_row + col) * 4;
                let [r, g, b, a] = decode_luxel([src[s], src[s + 1], src[s + 2], src[s + 3]]);
                page.rgba8[d] = r;
                page.rgba8[d + 1] = g;
                page.rgba8[d + 2] = b;
                page.rgba8[d + 3] = a;
            }
        }
        // Edge-replication padding (right column, bottom row, corner):
        // linear filtering at a rect edge then blends into this face's
        // own edge colour instead of zeroed padding. The allocator
        // reserves exactly these texels, so writes never touch a
        // neighbouring rect's content. At a page edge there is no
        // padding texel to fill (the texel-centre clamp in
        // `face_lm_uvs` keeps samples off the edge there).
        let (x, y, w, h) = (
            rect.x as usize,
            rect.y as usize,
            rect.width as usize,
            rect.height as usize,
        );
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
}

/// Decode one `ColorRGBExp32` luxel to RGBA8: linear
/// `byte * 2^(signed exp) / 255` per channel, clamped to `[0,1]`,
/// alpha 255.
pub(crate) fn decode_luxel(luxel: [u8; 4]) -> [u8; 4] {
    let scale = 2f32.powi(i32::from(luxel[3] as i8)) / 255.0;
    let channel = |byte: u8| -> u8 {
        let linear = f32::from(byte) * scale;
        let clamped = if linear.is_finite() {
            linear.clamp(0.0, 1.0)
        } else if linear > 0.0 {
            1.0
        } else {
            0.0
        };
        (clamped * 255.0).round() as u8
    };
    [channel(luxel[0]), channel(luxel[1]), channel(luxel[2]), 255]
}

/// Try to pack `face`'s style-0 block out of `lighting` into the
/// atlas. Returns the packed rect, or `None` when the face should
/// count as lightmap-missing: no styles (first style is the 255
/// terminator), negative stored size, block outside the lighting
/// lump, or a rect that fits no page. Unlit faces (`lightofs < 0`)
/// are the caller's case to skip *without* counting missing — this
/// helper assumes `lightofs >= 0`.
pub(crate) fn pack_face(
    atlas: &mut LightmapAtlas,
    face: &DFace,
    lighting: &[u8],
) -> Option<PackedRect> {
    face.styles().first()?;
    let [width, height] = face.lightmap_sample_count()?;
    let start = usize::try_from(face.lightofs()).ok()?;
    let luxels = (width as usize).checked_mul(height as usize)?;
    let bytes = luxels.checked_mul(4)?;
    let end = start.checked_add(bytes)?;
    let src = lighting.get(start..end)?;
    let rect = atlas.allocate(width, height)?;
    atlas.write_rect(rect, src);
    Some(rect)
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
    fn decode_luxel_rgb_exp32() {
        // exp 0: values pass through the byte range unchanged.
        assert_eq!(decode_luxel([255, 128, 0, 0]), [255, 128, 0, 255]);
        // exp -1 (byte 255 signed): halved; 127.5 rounds to 128.
        assert_eq!(decode_luxel([255, 128, 0, 255]), [128, 64, 0, 255]);
        // exp +1: doubled, clamped at 1.0 (128*2/255 > 1 -> 255).
        assert_eq!(decode_luxel([128, 32, 0, 1]), [255, 64, 0, 255]);
        // Large negative exp (seen in shipped padding luxels): ~0.
        assert_eq!(decode_luxel([183, 189, 193, 235]), [0, 0, 0, 255]);
        // exp byte 0x80 = -128: still no panic, decodes to 0.
        assert_eq!(decode_luxel([255, 255, 255, 128]), [0, 0, 0, 255]);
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
        // Negative lightofs passed here by mistake -> still no panic.
        let f = face([0, 255, 255, 255], -1, [1, 1]);
        assert!(pack_face(&mut atlas, &f, &lighting).is_none());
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
        assert_eq!(px(2, 0), [0, 255, 0, 255], "right pad = right edge");
        assert_eq!(px(0, 2), [0, 0, 255, 255], "bottom pad = bottom edge");
        assert_eq!(px(2, 2), [128, 64, 32, 255], "corner pad = corner luxel");
        assert_eq!(px(3, 0), [0, 0, 0, 0], "beyond the 1px pad: untouched");
        assert_eq!(px(0, 3), [0, 0, 0, 0]);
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
}
