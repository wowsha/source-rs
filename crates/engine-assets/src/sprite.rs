//! Valve sprite (`.spr`) decoder.
//!
//! Reads the 40-byte `IDST` header, optional v1 palette and animation
//! frames (RGBA8888 / RGB888 / 8-bit paletted), then flattens the frames
//! into an upload-ready [`TextureData`] atlas plus per-frame UV transforms
//! (`[scale_u, scale_v, bias_u, bias_v]`) for `env_sprite` playback.

use engine_core::scene::{TextureData, TextureLevel};

/// One decoded sprite frame, tightly packed RGBA8.
#[derive(Debug, Clone, PartialEq)]
pub struct SpriteFrame {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// A decoded `.spr` animation (all frames flattened in playback order).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpriteSheet {
    pub width: u32,
    pub height: u32,
    pub frames: Vec<SpriteFrame>,
}

fn i32_le(bytes: &[u8], off: usize) -> Option<i32> {
    Some(i32::from_le_bytes(
        bytes.get(off..off + 4)?.try_into().ok()?,
    ))
}

fn f32_le(bytes: &[u8], off: usize) -> Option<f32> {
    Some(f32::from_le_bytes(
        bytes.get(off..off + 4)?.try_into().ok()?,
    ))
}

fn bytes_per_pixel(version: i32, format: i32) -> Option<usize> {
    match (version, format) {
        // v1 uses a 256-entry RGB palette after the header.
        (1, 1) => Some(1),
        (1, 0) => Some(4),
        // v2 formats: 0 = RGBA8888, 1 = RGB888.
        (2, 0) => Some(4),
        (2, 1) => Some(3),
        _ => None,
    }
}

fn decode_pixels(
    raw: &[u8],
    width: u32,
    height: u32,
    version: i32,
    format: i32,
    palette: Option<&[u8]>,
) -> Option<Vec<u8>> {
    let count = (width as usize).checked_mul(height as usize)?;
    let bpp = bytes_per_pixel(version, format)?;
    let need = count.checked_mul(bpp)?;
    let raw = raw.get(..need)?;
    let mut out = Vec::with_capacity(count * 4);
    match (version, format) {
        (1, 1) => {
            let palette = palette?;
            for &index in raw {
                let p = usize::from(index) * 3;
                let rgb = palette.get(p..p + 3)?;
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        (_, 0) => out.extend_from_slice(raw),
        (_, 1) => {
            for px in raw.chunks_exact(3) {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Try one frame-stream encoding: with (`frame_type` prefix) or without.
fn parse_frame_stream(
    data: &[u8],
    frame_count: usize,
    version: i32,
    format: i32,
    palette: Option<&[u8]>,
    with_frame_header: bool,
) -> Option<Vec<SpriteFrame>> {
    let mut frames = Vec::with_capacity(frame_count);
    let mut off = 0usize;
    let bpp = bytes_per_pixel(version, format)?;
    // Guard against absurd dimensions in malformed files.
    const MAX_DIM: i32 = 8192;

    while frames.len() < frame_count {
        if with_frame_header {
            let frame_type = i32_le(data, off)?;
            off += 4;
            if frame_type == 0 {
                // Single frame: origin follows.
            } else if frame_type == 1 {
                // Frame group: origin and dimensions belong to the group;
                // individual sub-frames live inline. We decode the group's
                // canvas as one frame to stay bounds-safe on shipped files
                // (env_sprite playback rarely uses grouped sprites).
            } else {
                return None;
            }
        }
        let _origin_x = i32_le(data, off)?;
        let _origin_y = i32_le(data, off + 4)?;
        let width = i32_le(data, off + 8)?;
        let height = i32_le(data, off + 12)?;
        off += 16;
        if !(0..=MAX_DIM).contains(&width) || !(0..=MAX_DIM).contains(&height) {
            return None;
        }
        let (width, height) = (width as u32, height as u32);
        if width == 0 || height == 0 {
            return None;
        }
        let need = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(bpp)?;
        let raw = data.get(off..off.checked_add(need)?)?;
        off += need;
        let rgba8 = decode_pixels(raw, width, height, version, format, palette)?;
        frames.push(SpriteFrame {
            width,
            height,
            rgba8,
        });
    }
    // Require the stream to account for the whole remaining payload (some
    // shipped files carry a 4-byte zero trailer; tolerate up to 4 bytes).
    if off != data.len() && data.len().saturating_sub(off) > 4 {
        return None;
    }
    Some(frames)
}

/// Parse a Valve `.spr` sprite. Returns `None` on malformed/unsupported
/// input (never panics).
pub fn parse_spr(bytes: &[u8]) -> Option<SpriteSheet> {
    if bytes.len() < 40 || &bytes[0..4] != b"IDST" {
        return None;
    }
    let version = i32_le(bytes, 4)?;
    if !(1..=2).contains(&version) {
        return None;
    }
    let _sprite_type = i32_le(bytes, 8)?;
    let format = i32_le(bytes, 12)?;
    let _bounding_radius = f32_le(bytes, 16)?;
    let width = i32_le(bytes, 20)?;
    let height = i32_le(bytes, 24)?;
    let frame_count = i32_le(bytes, 28)?;
    let _beam_length = f32_le(bytes, 32)?;
    let _sync_type = i32_le(bytes, 36)?;
    if !(1..=1024).contains(&frame_count) || !(1..=8192).contains(&width) {
        return None;
    }
    if !(1..=8192).contains(&height) {
        return None;
    }
    let mut off = 40usize;
    let palette = if version == 1 && format == 1 {
        let pal = bytes.get(off..off + 768)?;
        off += 768;
        Some(pal)
    } else {
        None
    };
    let body = bytes.get(off..)?;
    let frames = parse_frame_stream(body, frame_count as usize, version, format, palette, true)
        .or_else(|| {
            parse_frame_stream(body, frame_count as usize, version, format, palette, false)
        })?;
    Some(SpriteSheet {
        width: width as u32,
        height: height as u32,
        frames,
    })
}

impl SpriteSheet {
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Flatten the frames into a horizontal atlas [`TextureData`] with
    /// full mip chain and return each frame's UV transform
    /// `[scale_u, scale_v, bias_u, bias_v]`.
    pub fn to_atlas_texture(&self, name: &str) -> Option<(TextureData, Vec<[f32; 4]>)> {
        build_frame_atlas(name, &self.frames)
    }
}

/// Flatten equally sized-or-varying RGBA8 frames into a horizontal atlas
/// texture with a generated mip chain plus per-frame UV transforms
/// `[scale_u, scale_v, bias_u, bias_v]`.
pub(crate) fn build_frame_atlas(
    name: &str,
    frames: &[SpriteFrame],
) -> Option<(TextureData, Vec<[f32; 4]>)> {
    if frames.is_empty() {
        return None;
    }
    let atlas_height = frames.iter().map(|f| f.height).max()?.max(1);
    let atlas_width: u32 = frames
        .iter()
        .try_fold(0u32, |acc, f| acc.checked_add(f.width))?;
    if atlas_width == 0 || atlas_width > 16384 || atlas_height > 16384 {
        return None;
    }
    let mut atlas = vec![
        0u8;
        (atlas_width as usize)
            .checked_mul(atlas_height as usize)?
            .checked_mul(4)?
    ];
    let mut rects = Vec::with_capacity(frames.len());
    let mut x = 0u32;
    for frame in frames {
        if frame.rgba8.len() != frame.width as usize * frame.height as usize * 4 {
            return None;
        }
        let row_bytes = frame.width as usize * 4;
        for y in 0..frame.height as usize {
            let src = y * row_bytes;
            let dst = (y * atlas_width as usize + x as usize) * 4;
            atlas[dst..dst + row_bytes].copy_from_slice(&frame.rgba8[src..src + row_bytes]);
        }
        let u0 = x as f32 / atlas_width as f32;
        let u1 = (x + frame.width) as f32 / atlas_width as f32;
        let v0 = 0.0f32;
        let v1 = frame.height as f32 / atlas_height as f32;
        rects.push([u1 - u0, v1 - v0, u0, v0]);
        x += frame.width;
    }
    let mut mips = Vec::new();
    let mut mip_w = atlas_width;
    let mut mip_h = atlas_height;
    let mut level_data = atlas.clone();
    loop {
        mips.push(TextureLevel::rgba8(mip_w, mip_h, level_data.clone()));
        if mip_w == 1 && mip_h == 1 {
            break;
        }
        let next_w = (mip_w / 2).max(1);
        let next_h = (mip_h / 2).max(1);
        let mut next = vec![0u8; next_w as usize * next_h as usize * 4];
        for y in 0..next_h as usize {
            for x in 0..next_w as usize {
                let mut sum = [0u32; 4];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(mip_w as usize - 1);
                        let sy = (y * 2 + dy).min(mip_h as usize - 1);
                        let src = (sy * mip_w as usize + sx) * 4;
                        for (c, slot) in sum.iter_mut().enumerate() {
                            *slot += u32::from(level_data[src + c]);
                        }
                    }
                }
                let dst = (y * next_w as usize + x) * 4;
                for (c, slot) in sum.iter().enumerate() {
                    next[dst + c] = ((slot + 2) / 4) as u8;
                }
            }
        }
        mip_w = next_w;
        mip_h = next_h;
        level_data = next;
    }
    let texture = TextureData {
        name: name.to_string(),
        width: atlas_width,
        height: atlas_height,
        rgba8: atlas,
        mips,
    };
    Some((texture, rects))
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::scene::TextureLevelData;

    fn build_spr_v2_rgba(width: i32, height: i32, frames: &[Vec<u8>]) -> Vec<u8> {
        let frame_count = frames.len() as i32;
        let mut out = Vec::new();
        out.extend_from_slice(b"IDST");
        out.extend_from_slice(&2i32.to_le_bytes()); // version
        out.extend_from_slice(&0i32.to_le_bytes()); // type
        out.extend_from_slice(&0i32.to_le_bytes()); // RGBA8888
        out.extend_from_slice(&1.0f32.to_le_bytes()); // bounding radius
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&frame_count.to_le_bytes());
        out.extend_from_slice(&0.0f32.to_le_bytes()); // beam length
        out.extend_from_slice(&0i32.to_le_bytes()); // synctype
        for pixels in frames {
            out.extend_from_slice(&0i32.to_le_bytes()); // frame type single
            out.extend_from_slice(&0i32.to_le_bytes()); // origin x
            out.extend_from_slice(&0i32.to_le_bytes()); // origin y
            out.extend_from_slice(&width.to_le_bytes());
            out.extend_from_slice(&height.to_le_bytes());
            out.extend_from_slice(pixels);
        }
        out
    }

    #[test]
    fn parses_rgba_frame_sequence_and_builds_atlas() {
        let bytes = build_spr_v2_rgba(
            2,
            1,
            &[
                vec![255, 0, 0, 255, 0, 255, 0, 255],
                vec![255, 0, 0, 255, 255, 0, 0, 255],
            ],
        );
        let sheet = parse_spr(&bytes).expect("parse spr");
        assert_eq!(sheet.frame_count(), 2);
        assert_eq!(sheet.frames[0].rgba8, vec![255, 0, 0, 255, 0, 255, 0, 255]);
        assert_eq!(sheet.frames[1].rgba8, vec![255, 0, 0, 255, 255, 0, 0, 255]);
        let (tex, rects) = sheet.to_atlas_texture("test.spr").expect("atlas");
        assert_eq!((tex.width, tex.height), (4, 1));
        assert_eq!(rects.len(), 2);
        assert!((rects[0][0] - 0.5).abs() < 1e-5);
        assert!((rects[1][2] - 0.5).abs() < 1e-5);
        assert!(tex.mips.len() >= 2, "atlas carries generated mips");
        assert_eq!(
            tex.mips[0].data,
            TextureLevelData::Rgba8(vec![
                255, 0, 0, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255
            ])
        );
    }

    #[test]
    fn rejects_malformed_sprites_without_panicking() {
        assert!(parse_spr(&[]).is_none());
        assert!(parse_spr(b"NOPE").is_none());
        let mut bad = build_spr_v2_rgba(1, 1, &[vec![1, 2, 3, 4]]);
        bad.truncate(60);
        assert!(parse_spr(&bad).is_none());
        let mut huge = build_spr_v2_rgba(1, 1, &[vec![1, 2, 3, 4]]);
        huge[20..24].copy_from_slice(&999_999i32.to_le_bytes());
        assert!(parse_spr(&huge).is_none());
    }
}
