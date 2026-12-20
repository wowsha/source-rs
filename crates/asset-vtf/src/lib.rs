//! VTF texture decoder (Valve Texture Format 7.0–7.5).
//!
//! M2 needs the base colour path: DXT1/3/5, BGR888, BGRA8888, paletted, plus
//! HDR variants encountered in shipped HL2 content. Normative details:
//! `docs/FORMATS.md` §9. Implemented by the `vtf` agent.
//!
//! # Layout handled here
//!
//! - 64-byte base header (`VTF\0`, version as two LE `u32`s at +4/+8,
//!   `headerSize` at +12, width/height/flags/frames at +16.., reflectivity
//!   at +32, bump scale at +48, high-res format at +52, mip count at +56,
//!   low-res format at +57 (unaligned), low-res size at +61/+62). For
//!   version >= 7.2 the depth `u16` sits at +63 in shipped files (the
//!   packed struct field following `lowResHeight` at +62); versions < 7.2
//!   have no depth field.
//! - For 7.3+ the resource table starts at byte 80 (PC files; the packed
//!   struct counts to 72 but compiler padding pushes the infos to 0x50).
//!   `numResources` is the `u32` at +68. Each entry is 8 bytes: a 4-byte
//!   type plus a LE data offset. The 4th type byte carries flags; bit
//!   `0x02` there means "no data chunk", so the offset field is garbage
//!   and must be skipped. Legacy entries are `\x01\0\0\0` (low-res image)
//!   and `\x30\0\0\0` (high-res image data) per `vtf.h` / shipped bytes.
//! - For <= 7.2 the low-res image (if its format is not -1) follows the
//!   header, then the high-res image data.
//! - Image data order on disk: for each mip level from smallest to
//!   largest, for each frame, for each face, one tightly packed block
//!   (BC blocks are 4x4, rounded up). The output reverses the mip order
//!   (largest first).
//! - Cubemaps (ENVMAP flag) store 6 faces in file order
//!   right/left/back/front/up/down, plus a 7th spheremap face in most
//!   pre-7.5 files. The spheremap is skipped, not exposed; where the
//!   file size matches exactly 6 faces (two shipped 7.0 cubemaps do
//!   this) it is treated as having no spheremap face.
//! - [`decode`] decodes only frame 0 and bounds-checks/skips the blocks of
//!   later frames; [`decode_all_frames`] additionally decodes every frame
//!   of regular multi-frame textures into [`VtfImage::frame_mips`] (used
//!   for animated sprites). Volume textures (depth > 1) are rejected.
//!
//! # Formats
//!
//! DXT1 (BC1), DXT3 (BC2), DXT5 (BC3), BGR888, RGB888, BGRA8888,
//! RGBA8888, BGRX8888, A8, UV88 and paletted (P8) decode to RGBA8.
//! RGBA16161616F decodes half floats to linear `f32`. RGB888 normally
//! decodes to RGBA8; with the crate-defined [`FLAG_HDR_RGB888`] bit set
//! it decodes to linear `f32` (`byte / 255`) — the SDK flag enum has no
//! HDR bit (the bit used here is `TEXTUREFLAGS_UNUSED_00400000`), and no
//! shipped HL2 texture uses RGB888 at all, so this path exists for the
//! HDR-RGB888 fixtures the contract calls for. Any other format id is a
//! [`VtfError::Corrupt`] naming the id, never a panic.
//!
//! Paletted (P8) layout: a single 256-entry BGR888 palette (768 bytes)
//! at the start of the high-res image block, followed by one index byte
//! per texel per mip/frame/face in the normal file order. (No shipped
//! HL2 texture is paletted; this is the layout `docs/FORMATS.md` §9 /
//! the task contract describe.)
//!
//! # Performance
//!
//! DXT decoding is a simple safe block loop writing directly into the
//! output `Vec` — no per-pixel allocation. SIMD/lookup-table BC decode
//! is a later optimization if profiling on large texture sets demands
//! it; no `unsafe` is needed for correctness here.

#![forbid(unsafe_code)]

use thiserror::Error;

/// `TEXTUREFLAGS_POINTSAMPLE`
pub const FLAG_POINT_SAMPLE: u32 = 0x0000_0001;
/// `TEXTUREFLAGS_TRILINEAR`
pub const FLAG_TRILINEAR: u32 = 0x0000_0002;
/// `TEXTUREFLAGS_CLAMPS`
pub const FLAG_CLAMP_S: u32 = 0x0000_0004;
/// `TEXTUREFLAGS_CLAMPT`
pub const FLAG_CLAMP_T: u32 = 0x0000_0008;
/// `TEXTUREFLAGS_ANISOTROPIC`
pub const FLAG_ANISOTROPIC: u32 = 0x0000_0010;
/// `TEXTUREFLAGS_SRGB` (note: shipped files' SRGB bit is not trusted by
/// the engine; colour space is a material-slot property)
pub const FLAG_SRGB: u32 = 0x0000_0040;
/// `TEXTUREFLAGS_NORMAL`
pub const FLAG_NORMAL: u32 = 0x0000_0080;
/// `TEXTUREFLAGS_NOMIP`
pub const FLAG_NO_MIP: u32 = 0x0000_0100;
/// `TEXTUREFLAGS_ONEBITALPHA`
pub const FLAG_ONE_BIT_ALPHA: u32 = 0x0000_1000;
/// `TEXTUREFLAGS_EIGHTBITALPHA`
pub const FLAG_EIGHT_BIT_ALPHA: u32 = 0x0000_2000;
/// `TEXTUREFLAGS_ENVMAP` — cubemap (6 faces + optional spheremap)
pub const FLAG_ENVMAP: u32 = 0x0000_4000;
/// Crate-defined HDR marker for RGB888 (see module docs). The bit is
/// `TEXTUREFLAGS_UNUSED_00400000` in the SDK enum, i.e. unused on disk.
pub const FLAG_HDR_RGB888: u32 = 0x0040_0000;

const MAGIC: u32 = 0x0046_5456;
const BASE_HEADER_SIZE: usize = 64;
const RESOURCE_TABLE_OFFSET: usize = 80;
const MAX_RESOURCES: u32 = 1024;
const PALETTE_BYTES: usize = 256 * 3;
/// Resource type bytes for the legacy high-res image block (`0x30`).
const RSRC_IMAGE: [u8; 4] = [0x30, 0, 0, 0];
/// Resource type bytes for the legacy low-res image block (`0x01`).
const RSRC_LOW_RES: [u8; 4] = [0x01, 0, 0, 0];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Dxt1,
    Dxt3,
    Dxt5,
    Bgr888,
    Rgb888,
    Bgra8888,
    Rgba8888,
    Bgrx8888,
    A8,
    Uv88,
    Paletted,
    Rgba16161616F,
    Unknown(u32),
}

impl PixelFormat {
    /// On-disk `ImageFormat` enum value (`public/bitmap/imageformat.h`).
    pub fn id(self) -> u32 {
        match self {
            PixelFormat::Rgba8888 => 0,
            PixelFormat::Rgb888 => 2,
            PixelFormat::Bgr888 => 3,
            PixelFormat::Paletted => 7,
            PixelFormat::A8 => 8,
            PixelFormat::Bgra8888 => 12,
            PixelFormat::Dxt1 => 13,
            PixelFormat::Dxt3 => 14,
            PixelFormat::Dxt5 => 15,
            PixelFormat::Bgrx8888 => 16,
            PixelFormat::Uv88 => 22,
            PixelFormat::Rgba16161616F => 24,
            PixelFormat::Unknown(id) => id,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MipData {
    /// Tightly packed RGBA8, `width * height * 4` bytes.
    Rgba8(Vec<u8>),
    /// Tightly packed linear RGBA f32, `width * height * 4` values.
    Rgba32F(Vec<f32>),
}

#[derive(Debug, Clone)]
pub struct Mip {
    pub width: u32,
    pub height: u32,
    pub data: MipData,
}

#[derive(Debug, Clone)]
pub struct VtfImage {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    /// Raw header flags word (see the `FLAG_*` constants).
    pub flags: u32,
    /// Effective mip count (>= 1); `mips`/`faces` chains have this length.
    pub mip_count: u8,
    /// Effective frame count (>= 1). Only frame 0 is decoded.
    pub frame_count: u16,
    pub is_cubemap: bool,
    /// Reflectivity as stored on disk: `[blue, green, red]` per the SDK
    /// header comment. Not used by the renderer in M2.
    pub reflectivity: [f32; 3],
    /// Bump scale from the header (1.0 in most shipped files).
    pub bump_scale: f32,
    /// Largest first (index 0 = full size). Frame 0, face 0 — the same
    /// chain as `faces[0]` (kept as a field for the original contract;
    /// for cubemaps it is the RIGHT face).
    pub mips: Vec<Mip>,
    /// Frame 0 faces, each a largest-first mip chain: `faces[face][mip]`.
    /// Length 1 for a regular texture, 6 for a cubemap
    /// (right, left, back, front, up, down — file order). A stored 7th
    /// spheremap face is skipped and not exposed.
    pub faces: Vec<Vec<Mip>>,
    /// Decoded animation frames for multi-frame regular textures: one
    /// largest-first mip chain per frame (`frame_mips[0]` equals `mips`).
    /// Empty for single-frame textures and cubemaps (only frame 0 is
    /// decoded there).
    pub frame_mips: Vec<Vec<Mip>>,
}

#[derive(Debug, Error)]
pub enum VtfError {
    #[error("file too short")]
    TooShort,
    #[error("bad signature 0x{0:08x}")]
    BadSignature(u32),
    #[error("unsupported version {0}.{1}")]
    UnsupportedVersion(u32, u32),
    #[error("corrupt VTF: {0}")]
    Corrupt(String),
}

fn corrupt(message: String) -> VtfError {
    VtfError::Corrupt(message)
}

fn u16_at(bytes: &[u8], offset: usize, what: &str) -> Result<u16, VtfError> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| corrupt(format!("truncated reading {what} at byte {offset}")))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn u32_at(bytes: &[u8], offset: usize, what: &str) -> Result<u32, VtfError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| corrupt(format!("truncated reading {what} at byte {offset}")))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn f32_at(bytes: &[u8], offset: usize, what: &str) -> Result<f32, VtfError> {
    Ok(f32::from_bits(u32_at(bytes, offset, what)?))
}

/// Major/minor are LE `u32`s at +4/+8 in shipped files. A byte-encoded
/// form (`[major, minor, 0, 0]` at +4) is also accepted so hand-built
/// fixtures following the "bytes at +4/+5" shorthand decode too.
fn parse_version(bytes: &[u8]) -> Result<(u32, u32), VtfError> {
    let major32 = u32_at(bytes, 4, "version major")?;
    let minor32 = u32_at(bytes, 8, "version minor")?;
    if major32 == 7 && minor32 <= 5 {
        return Ok((7, minor32));
    }
    // Byte form: bytes[4] == 7, bytes[5] == minor (nonzero here; the
    // zero case is already handled by the u32 form above, and accepting
    // it here would misread a genuine 7.6+ u32 minor as 7.0).
    if bytes.get(4) == Some(&7)
        && matches!(bytes.get(5), Some(&minor) if (1..=5).contains(&minor))
        && bytes.get(6) == Some(&0)
        && bytes.get(7) == Some(&0)
    {
        return Ok((7, u32::from(bytes[5])));
    }
    Err(VtfError::UnsupportedVersion(major32, minor32))
}

fn format_from_id(id: u32) -> Result<PixelFormat, VtfError> {
    Ok(match id {
        0 => PixelFormat::Rgba8888,
        2 => PixelFormat::Rgb888,
        3 => PixelFormat::Bgr888,
        7 => PixelFormat::Paletted,
        8 => PixelFormat::A8,
        12 => PixelFormat::Bgra8888,
        13 => PixelFormat::Dxt1,
        14 => PixelFormat::Dxt3,
        15 => PixelFormat::Dxt5,
        16 => PixelFormat::Bgrx8888,
        22 => PixelFormat::Uv88,
        24 => PixelFormat::Rgba16161616F,
        other => {
            return Err(corrupt(format!(
                "unsupported image format {other} (0x{other:02x})"
            )));
        }
    })
}

/// On-disk size of one mip block (one frame, one face, no depth),
/// excluding the one-off paletted palette. `w`/`h` are already >= 1.
fn raw_level_size(format_id: u32, w: u32, h: u32) -> Result<usize, VtfError> {
    let (w, h) = (u64::from(w), u64::from(h));
    let bytes: u64 = match format_id {
        // BC1: 8 bytes per 4x4 block, dimensions rounded up to blocks.
        13 => (w.max(4).div_ceil(4) * h.max(4).div_ceil(4)).checked_mul(8),
        // BC2 / BC3: 16 bytes per 4x4 block.
        14 | 15 => (w.max(4).div_ceil(4) * h.max(4).div_ceil(4)).checked_mul(16),
        2 | 3 => w.checked_mul(h).and_then(|px| px.checked_mul(3)),
        0 | 12 | 16 => w.checked_mul(h).and_then(|px| px.checked_mul(4)),
        7 | 8 => w.checked_mul(h),
        22 => w.checked_mul(h).and_then(|px| px.checked_mul(2)),
        24 => w.checked_mul(h).and_then(|px| px.checked_mul(8)),
        other => {
            return Err(corrupt(format!(
                "unsupported image format {other} (0x{other:02x})"
            )));
        }
    }
    .ok_or_else(|| corrupt(format!("mip size overflow for format {format_id} {w}x{h}")))?;
    usize::try_from(bytes)
        .map_err(|_| corrupt(format!("mip size overflow for format {format_id} {w}x{h}")))
}

/// Size of a single standalone block (used for the low-res image, whose
/// paletted form includes its own palette).
fn raw_standalone_size(format_id: u32, w: u32, h: u32) -> Result<usize, VtfError> {
    let base = raw_level_size(format_id, w.max(1), h.max(1))?;
    if format_id == 7 {
        base.checked_add(PALETTE_BYTES)
            .ok_or_else(|| corrupt("low-res paletted size overflow".to_string()))
    } else {
        Ok(base)
    }
}

fn mip_dimensions(width: u32, height: u32, level: u32) -> (u32, u32) {
    if level >= 32 {
        (1, 1)
    } else {
        ((width >> level).max(1), (height >> level).max(1))
    }
}

/// Total on-disk bytes of the high-res image block for `faces_in_file`
/// faces (including the one-off palette for P8). `None` on overflow.
fn total_image_bytes(
    format_id: u32,
    width: u32,
    height: u32,
    mip_count: u32,
    frames: usize,
    faces_in_file: usize,
) -> Option<usize> {
    let mut total: usize = if format_id == 7 { PALETTE_BYTES } else { 0 };
    for level in 0..mip_count {
        let (mw, mh) = mip_dimensions(width, height, level);
        let block = raw_level_size(format_id, mw, mh).ok()?;
        let count = frames.checked_mul(faces_in_file)?;
        total = total.checked_add(block.checked_mul(count)?)?;
    }
    Some(total)
}

fn locate_image_data(
    bytes: &[u8],
    minor: u32,
    header_size: u32,
    low_format: i32,
    low_width: u32,
    low_height: u32,
) -> Result<usize, VtfError> {
    if minor >= 3 && bytes.len() >= RESOURCE_TABLE_OFFSET {
        let num_resources = u32_at(bytes, 68, "resource count")?;
        if num_resources > MAX_RESOURCES {
            return Err(corrupt(format!(
                "resource count {num_resources} exceeds sane maximum {MAX_RESOURCES}"
            )));
        }
        if num_resources > 0 {
            let table_end = RESOURCE_TABLE_OFFSET
                .checked_add(
                    (num_resources as usize)
                        .checked_mul(8)
                        .ok_or_else(|| corrupt("resource table size overflow".to_string()))?,
                )
                .ok_or_else(|| corrupt("resource table size overflow".to_string()))?;
            if table_end > bytes.len() {
                return Err(corrupt(format!(
                    "resource table ends at byte {table_end} but file is {} bytes",
                    bytes.len()
                )));
            }
            for i in 0..num_resources as usize {
                let entry = RESOURCE_TABLE_OFFSET + i * 8;
                let type_bytes: [u8; 4] = [
                    bytes[entry],
                    bytes[entry + 1],
                    bytes[entry + 2],
                    bytes[entry + 3],
                ];
                // 4th type byte: RSRCF_HAS_NO_DATA_CHUNK (0x02) — the
                // offset field is not a data offset, skip the entry.
                if type_bytes[3] & 0x02 != 0 {
                    continue;
                }
                if type_bytes == RSRC_LOW_RES {
                    // Low-res block location is irrelevant to decoding
                    // the high-res image; the \x30 entry locates it.
                    continue;
                }
                if type_bytes == RSRC_IMAGE {
                    let offset = u32_at(bytes, entry + 4, "image resource offset")?;
                    return Ok(offset as usize);
                }
            }
            return Err(corrupt(
                "no high-res image resource entry (\\x30\\0\\0\\0) in 7.3+ resource table"
                    .to_string(),
            ));
        }
        // num_resources == 0: fall through to the legacy sequential layout.
    }

    // Legacy (<= 7.2, or 7.3+ with an empty table): header, then the
    // low-res image if present, then the high-res image data.
    let mut start: usize = if header_size as usize >= BASE_HEADER_SIZE {
        header_size as usize
    } else if minor >= 2 {
        RESOURCE_TABLE_OFFSET
    } else {
        BASE_HEADER_SIZE
    };
    if low_format != -1 {
        if low_format < 0 {
            return Err(corrupt(format!(
                "invalid low-res image format {low_format}"
            )));
        }
        let low_size = raw_standalone_size(low_format as u32, low_width, low_height)
            .map_err(|_| corrupt(format!("unsupported low-res image format {low_format}")))?;
        start = start
            .checked_add(low_size)
            .ok_or_else(|| corrupt("image data offset overflow".to_string()))?;
    }
    Ok(start)
}

fn expand_565(value: u16) -> [u8; 3] {
    let r = ((value >> 11) & 0x1F) as u8;
    let g = ((value >> 5) & 0x3F) as u8;
    let b = (value & 0x1F) as u8;
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    ]
}

/// The four BC colour entries for a colour block. With `force_four`
/// (BC2/BC3 colour blocks) the 4-colour ramp is always used; otherwise
/// (BC1) `c0 <= c1` selects 3 colours + transparent black.
fn bc_colours(c0: u16, c1: u16, force_four: bool) -> [[u8; 4]; 4] {
    let a = expand_565(c0);
    let b = expand_565(c1);
    let mut colours = [[0u8; 4]; 4];
    colours[0] = [a[0], a[1], a[2], 255];
    colours[1] = [b[0], b[1], b[2], 255];
    if force_four || c0 > c1 {
        for ch in 0..3 {
            let (x, y) = (u32::from(a[ch]), u32::from(b[ch]));
            colours[2][ch] = ((2 * x + y) / 3) as u8;
            colours[3][ch] = ((x + 2 * y) / 3) as u8;
        }
        colours[2][3] = 255;
        colours[3][3] = 255;
    } else {
        for ch in 0..3 {
            colours[2][ch] = ((u32::from(a[ch]) + u32::from(b[ch])) / 2) as u8;
        }
        colours[2][3] = 255;
        colours[3] = [0, 0, 0, 0];
    }
    colours
}

fn bc_colour_block(block: &[u8], force_four: bool) -> ([[u8; 4]; 4], u32) {
    // Caller guarantees block.len() >= 8.
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    (bc_colours(c0, c1, force_four), indices)
}

fn decode_dxt1(src: &[u8], width: u32, height: u32) -> Result<MipData, VtfError> {
    let mut out = vec![0u8; (width as usize) * (height as usize) * 4];
    let blocks_w = (width.div_ceil(4)) as usize;
    let blocks_h = (height.div_ceil(4)) as usize;
    for by in 0..blocks_h {
        for bx in 0..blocks_w {
            let block_start = (by * blocks_w + bx) * 8;
            let block = &src[block_start..block_start + 8];
            let (colours, indices) = bc_colour_block(block, false);
            for i in 0..16usize {
                let x = bx * 4 + (i % 4);
                let y = by * 4 + (i / 4);
                if x >= width as usize || y >= height as usize {
                    continue;
                }
                let px = colours[((indices >> (2 * i)) & 3) as usize];
                let dst = (y * width as usize + x) * 4;
                out[dst..dst + 4].copy_from_slice(&px);
            }
        }
    }
    Ok(MipData::Rgba8(out))
}

fn decode_dxt3(src: &[u8], width: u32, height: u32) -> Result<MipData, VtfError> {
    let mut out = vec![0u8; (width as usize) * (height as usize) * 4];
    let blocks_w = (width.div_ceil(4)) as usize;
    let blocks_h = (height.div_ceil(4)) as usize;
    for by in 0..blocks_h {
        for bx in 0..blocks_w {
            let block_start = (by * blocks_w + bx) * 16;
            let block = &src[block_start..block_start + 16];
            let (colours, indices) = bc_colour_block(&block[8..16], true);
            for i in 0..16usize {
                let nibble = (block[i / 2] >> (4 * (i % 2))) & 0x0F;
                let alpha = (nibble << 4) | nibble;
                let x = bx * 4 + (i % 4);
                let y = by * 4 + (i / 4);
                if x >= width as usize || y >= height as usize {
                    continue;
                }
                let mut px = colours[((indices >> (2 * i)) & 3) as usize];
                px[3] = alpha;
                let dst = (y * width as usize + x) * 4;
                out[dst..dst + 4].copy_from_slice(&px);
            }
        }
    }
    Ok(MipData::Rgba8(out))
}

fn bc3_alpha_ramp(block: &[u8]) -> [u8; 16] {
    // block: a0, a1, then 48 bits of 3-bit indices (LE).
    let a0 = u32::from(block[0]);
    let a1 = u32::from(block[1]);
    let mut ramp = [0u8; 8];
    ramp[0] = block[0];
    ramp[1] = block[1];
    if a0 > a1 {
        for i in 0..6u32 {
            ramp[2 + i as usize] = (((6 - i) * a0 + (i + 1) * a1) / 7) as u8;
        }
    } else {
        for i in 0..4u32 {
            ramp[2 + i as usize] = (((4 - i) * a0 + (i + 1) * a1) / 5) as u8;
        }
        ramp[6] = 0;
        ramp[7] = 255;
    }
    let mut bits: u64 = 0;
    for (i, &byte) in block[2..8].iter().enumerate() {
        bits |= u64::from(byte) << (8 * i);
    }
    let mut alphas = [0u8; 16];
    for (i, alpha) in alphas.iter_mut().enumerate() {
        *alpha = ramp[((bits >> (3 * i)) & 7) as usize];
    }
    alphas
}

fn decode_dxt5(src: &[u8], width: u32, height: u32) -> Result<MipData, VtfError> {
    let mut out = vec![0u8; (width as usize) * (height as usize) * 4];
    let blocks_w = (width.div_ceil(4)) as usize;
    let blocks_h = (height.div_ceil(4)) as usize;
    for by in 0..blocks_h {
        for bx in 0..blocks_w {
            let block = &src[(by * blocks_w + bx) * 16..(by * blocks_w + bx) * 16 + 16];
            let alphas = bc3_alpha_ramp(&block[0..8]);
            let (colours, indices) = bc_colour_block(&block[8..16], true);
            for i in 0..16usize {
                let x = bx * 4 + (i % 4);
                let y = by * 4 + (i / 4);
                if x >= width as usize || y >= height as usize {
                    continue;
                }
                let mut px = colours[((indices >> (2 * i)) & 3) as usize];
                px[3] = alphas[i];
                let dst = (y * width as usize + x) * 4;
                out[dst..dst + 4].copy_from_slice(&px);
            }
        }
    }
    Ok(MipData::Rgba8(out))
}

fn half_to_f32(value: u16) -> f32 {
    let sign = u32::from((value >> 15) & 1);
    let exp = i32::from((value >> 10) & 0x1F);
    let frac = u32::from(value & 0x3FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        // Subnormal half: (frac / 1024) * 2^-14 == frac * 2^-24.
        let magnitude = frac as f32 * f32::powi(2.0, -24);
        return if sign == 1 { -magnitude } else { magnitude };
    }
    if exp == 31 {
        return f32::from_bits((sign << 31) | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits((sign << 31) | (((exp + 112) as u32) << 23) | (frac << 13))
}

fn decode_block(
    format: PixelFormat,
    src: &[u8],
    width: u32,
    height: u32,
    flags: u32,
    palette: Option<&[u8]>,
) -> Result<MipData, VtfError> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| corrupt("pixel count overflow".to_string()))?;
    let need = raw_level_size(format.id(), width, height)?;
    if src.len() < need {
        return Err(corrupt(format!(
            "truncated {:?} block: need {need} bytes, have {}",
            format,
            src.len()
        )));
    }
    match format {
        PixelFormat::Dxt1 => decode_dxt1(src, width, height),
        PixelFormat::Dxt3 => decode_dxt3(src, width, height),
        PixelFormat::Dxt5 => decode_dxt5(src, width, height),
        PixelFormat::Rgb888 if flags & FLAG_HDR_RGB888 != 0 => {
            let mut out = Vec::with_capacity(pixels * 4);
            for px in src[..pixels * 3].chunks_exact(3) {
                out.push(f32::from(px[0]) / 255.0);
                out.push(f32::from(px[1]) / 255.0);
                out.push(f32::from(px[2]) / 255.0);
                out.push(1.0);
            }
            Ok(MipData::Rgba32F(out))
        }
        PixelFormat::Bgr888 => {
            let mut out = Vec::with_capacity(pixels * 4);
            for px in src[..pixels * 3].chunks_exact(3) {
                out.extend_from_slice(&[px[2], px[1], px[0], 255]);
            }
            Ok(MipData::Rgba8(out))
        }
        PixelFormat::Rgb888 => {
            let mut out = Vec::with_capacity(pixels * 4);
            for px in src[..pixels * 3].chunks_exact(3) {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            Ok(MipData::Rgba8(out))
        }
        PixelFormat::Bgra8888 => {
            let mut out = Vec::with_capacity(pixels * 4);
            for px in src[..pixels * 4].chunks_exact(4) {
                out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
            Ok(MipData::Rgba8(out))
        }
        PixelFormat::Rgba8888 => Ok(MipData::Rgba8(src[..pixels * 4].to_vec())),
        PixelFormat::Bgrx8888 => {
            let mut out = Vec::with_capacity(pixels * 4);
            for px in src[..pixels * 4].chunks_exact(4) {
                out.extend_from_slice(&[px[2], px[1], px[0], 255]);
            }
            Ok(MipData::Rgba8(out))
        }
        PixelFormat::A8 => {
            // Alpha only (SDK pixelwriter masks RGB to zero for A8).
            let mut out = Vec::with_capacity(pixels * 4);
            for &a in &src[..pixels] {
                out.extend_from_slice(&[0, 0, 0, a]);
            }
            Ok(MipData::Rgba8(out))
        }
        PixelFormat::Uv88 => {
            // Raw U,V bytes preserved in R,G (DUDV data; not colour).
            let mut out = Vec::with_capacity(pixels * 4);
            for px in src[..pixels * 2].chunks_exact(2) {
                out.extend_from_slice(&[px[0], px[1], 0, 255]);
            }
            Ok(MipData::Rgba8(out))
        }
        PixelFormat::Paletted => {
            let palette = palette
                .ok_or_else(|| corrupt("paletted image without a palette block".to_string()))?;
            if palette.len() < PALETTE_BYTES {
                return Err(corrupt(format!(
                    "paletted palette truncated: need {PALETTE_BYTES} bytes, have {}",
                    palette.len()
                )));
            }
            let mut out = Vec::with_capacity(pixels * 4);
            for &index in &src[..pixels] {
                let base = usize::from(index) * 3;
                out.extend_from_slice(&[palette[base + 2], palette[base + 1], palette[base], 255]);
            }
            Ok(MipData::Rgba8(out))
        }
        PixelFormat::Rgba16161616F => {
            let mut out = Vec::with_capacity(pixels * 4);
            for px in src[..pixels * 8].chunks_exact(8) {
                for ch in 0..4 {
                    let half = u16::from_le_bytes([px[ch * 2], px[ch * 2 + 1]]);
                    out.push(half_to_f32(half));
                }
            }
            Ok(MipData::Rgba32F(out))
        }
        PixelFormat::Unknown(id) => Err(corrupt(format!(
            "unsupported image format {id} (0x{id:02x})"
        ))),
    }
}

/// Decode a VTF texture (frame 0 only; later frames are bounds-checked
/// and skipped).
pub fn decode(bytes: &[u8]) -> Result<VtfImage, VtfError> {
    decode_impl(bytes, false)
}

/// Decode a VTF texture including every animation frame of regular
/// multi-frame textures into [`VtfImage::frame_mips`].
pub fn decode_all_frames(bytes: &[u8]) -> Result<VtfImage, VtfError> {
    decode_impl(bytes, true)
}

#[allow(clippy::needless_range_loop)]
fn decode_impl(bytes: &[u8], all_frames: bool) -> Result<VtfImage, VtfError> {
    if bytes.len() < 4 {
        return Err(VtfError::TooShort);
    }
    let magic = u32_at(bytes, 0, "signature")?;
    if magic != MAGIC {
        return Err(VtfError::BadSignature(magic));
    }
    if bytes.len() < 12 {
        return Err(VtfError::TooShort);
    }
    let (major, minor) = parse_version(bytes)?;
    if major != 7 || minor > 5 {
        return Err(VtfError::UnsupportedVersion(major, minor));
    }
    if bytes.len() < BASE_HEADER_SIZE {
        return Err(VtfError::TooShort);
    }

    let header_size = u32_at(bytes, 12, "header size")?;
    let width = u32::from(u16_at(bytes, 16, "width")?);
    let height = u32::from(u16_at(bytes, 18, "height")?);
    if width == 0 || height == 0 {
        return Err(corrupt(format!("zero-sized texture {width}x{height}")));
    }
    let flags = u32_at(bytes, 20, "flags")?;
    let frames_raw = u16_at(bytes, 24, "frame count")?;
    let reflectivity = [
        f32_at(bytes, 32, "reflectivity[0]")?,
        f32_at(bytes, 36, "reflectivity[1]")?,
        f32_at(bytes, 40, "reflectivity[2]")?,
    ];
    let bump_scale = f32_at(bytes, 48, "bump scale")?;
    let format_id = u32_at(bytes, 52, "image format")?;
    let format = format_from_id(format_id)?;
    let mip_count_raw = bytes[56];
    let low_format = u32_at(bytes, 57, "low-res format")? as i32;
    let low_width = u32::from(bytes[61]);
    let low_height = u32::from(bytes[62]);

    // Depth (>= 7.2): shipped files have the u16 at +63 (FORMATS §9.1
    // says +64, noclip reads +65). The two candidate reads overlap at
    // byte 64, so byte 63 decides: nonzero means the +63 layout,
    // zero means the +64 layout (whose low byte sits at +64). 0 means 1.
    let depth = if minor >= 2 {
        if bytes[63] != 0 {
            u32::from(u16_at(bytes, 63, "depth")?)
        } else {
            u32::from(u16_at(bytes, 64, "depth")?).max(1)
        }
    } else {
        1
    };
    if depth > 1 {
        return Err(corrupt(format!(
            "volume textures unsupported (depth {depth})"
        )));
    }

    let frame_count = usize::from(frames_raw.max(1));
    let mip_count = u32::from(mip_count_raw.max(1));
    let is_cubemap = flags & FLAG_ENVMAP != 0;

    let image_start =
        locate_image_data(bytes, minor, header_size, low_format, low_width, low_height)?;

    // Faces actually stored in the file: 6 (+ spheremap) for cubemaps
    // before 7.5, else 6 / 1. A file whose size matches exactly six
    // faces is taken to have no spheremap (two shipped 7.0 cubemaps).
    let faces_in_file: usize = if !is_cubemap {
        1
    } else if minor >= 5 {
        6
    } else {
        let remaining = bytes.len().saturating_sub(image_start);
        match total_image_bytes(format_id, width, height, mip_count, frame_count, 6) {
            Some(six) if six == remaining => 6,
            _ => 7,
        }
    };
    let exposed_faces: usize = if is_cubemap { 6 } else { 1 };

    // Paletted: one shared palette at the head of the image block.
    let palette: Option<&[u8]> =
        if format == PixelFormat::Paletted {
            let slice = bytes.get(image_start..image_start + PALETTE_BYTES).ok_or_else(|| {
            corrupt(format!(
                "truncated paletted palette at byte {image_start} (need {PALETTE_BYTES} bytes)"
            ))
        })?;
            Some(slice)
        } else {
            None
        };
    let palette_bytes = if format == PixelFormat::Paletted {
        PALETTE_BYTES
    } else {
        0
    };

    // Decode all frames only when requested for regular (non-cubemap)
    // multi-frame textures; cubemaps and frame-0 decodes skip later frames.
    let decode_all_frames = all_frames && !is_cubemap && frame_count > 1;
    let decoded_frames = if decode_all_frames { frame_count } else { 1 };
    let mut storage: Vec<Vec<Vec<Option<Mip>>>> = (0..decoded_frames)
        .map(|_| {
            (0..exposed_faces)
                .map(|_| vec![None; mip_count as usize])
                .collect()
        })
        .collect();

    let mut cursor = image_start
        .checked_add(palette_bytes)
        .ok_or_else(|| corrupt("image data offset overflow".to_string()))?;
    // File order: smallest mip first, then frame, then face.
    for file_level in 0..mip_count {
        let level = mip_count - 1 - file_level;
        let (mw, mh) = mip_dimensions(width, height, level);
        let block_size = raw_level_size(format_id, mw, mh)?;
        for frame in 0..frame_count {
            for face in 0..faces_in_file {
                let end = cursor
                    .checked_add(block_size)
                    .ok_or_else(|| corrupt("image data offset overflow".to_string()))?;
                let block = bytes.get(cursor..end).ok_or_else(|| {
                    corrupt(format!(
                        "truncated image data: mip {level} frame {frame} face {face} \
                         needs bytes [{cursor}, {end}) but file is {} bytes",
                        bytes.len()
                    ))
                })?;
                if frame < decoded_frames && face < exposed_faces {
                    let data = decode_block(format, block, mw, mh, flags, palette)?;
                    storage[frame][face][level as usize] = Some(Mip {
                        width: mw,
                        height: mh,
                        data,
                    });
                }
                cursor = end;
            }
        }
    }

    let finish_chain = |chain: Vec<Option<Mip>>, label: &str| -> Result<Vec<Mip>, VtfError> {
        let mut mips = Vec::with_capacity(chain.len());
        for (level, mip) in chain.into_iter().enumerate() {
            mips.push(mip.ok_or_else(|| {
                corrupt(format!("internal: missing decoded mip {level} for {label}"))
            })?);
        }
        Ok(mips)
    };
    let mut frame_chains: Vec<Vec<Vec<Mip>>> = Vec::with_capacity(decoded_frames);
    for (frame, frame_storage) in storage.into_iter().enumerate() {
        let mut face_chains = Vec::with_capacity(exposed_faces);
        for (face, chain) in frame_storage.into_iter().enumerate() {
            face_chains.push(finish_chain(chain, &format!("frame {frame} face {face}"))?);
        }
        frame_chains.push(face_chains);
    }
    let mut mips = Vec::new();
    let mut faces: Vec<Vec<Mip>> = Vec::new();
    if let Some(first) = frame_chains.first() {
        faces = first.clone();
        mips = faces.first().cloned().unwrap_or_default();
    }
    let frame_mips = if decode_all_frames {
        frame_chains
            .into_iter()
            .map(|faces| faces.into_iter().next().unwrap_or_default())
            .collect()
    } else {
        Vec::new()
    };

    Ok(VtfImage {
        width,
        height,
        format,
        flags,
        mip_count: mip_count as u8,
        frame_count: frame_count as u16,
        is_cubemap,
        reflectivity,
        bump_scale,
        mips,
        faces,
        frame_mips,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[derive(Clone)]
    struct Spec {
        minor: u32,
        width: u16,
        height: u16,
        flags: u32,
        frames: u16,
        format_id: u32,
        mip_count: u8,
        low_format: i32,
        low_width: u8,
        low_height: u8,
        low_data: Vec<u8>,
        image_data: Vec<u8>,
        gap_after_low: usize,
    }

    fn spec(format_id: u32, width: u16, height: u16, image_data: Vec<u8>) -> Spec {
        Spec {
            minor: 2,
            width,
            height,
            flags: 0,
            frames: 1,
            format_id,
            mip_count: 1,
            low_format: -1,
            low_width: 0,
            low_height: 0,
            low_data: Vec::new(),
            image_data,
            gap_after_low: 0,
        }
    }

    fn put_u16(buf: &mut Vec<u8>, offset: usize, value: u16) {
        if buf.len() < offset + 2 {
            buf.resize(offset + 2, 0);
        }
        buf[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u32(buf: &mut Vec<u8>, offset: usize, value: u32) {
        if buf.len() < offset + 4 {
            buf.resize(offset + 4, 0);
        }
        buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_f32(buf: &mut Vec<u8>, offset: usize, value: f32) {
        put_u32(buf, offset, value.to_bits());
    }

    fn build(s: &Spec) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"VTF\0");
        put_u32(&mut buf, 4, 7);
        put_u32(&mut buf, 8, s.minor);
        // headerSize patched below.
        put_u16(&mut buf, 16, s.width);
        put_u16(&mut buf, 18, s.height);
        put_u32(&mut buf, 20, s.flags);
        put_u16(&mut buf, 24, s.frames);
        put_u16(&mut buf, 26, 0);
        put_f32(&mut buf, 32, 0.25);
        put_f32(&mut buf, 36, 0.5);
        put_f32(&mut buf, 40, 0.75);
        put_f32(&mut buf, 48, 1.0);
        put_u32(&mut buf, 52, s.format_id);
        if buf.len() < 64 {
            buf.resize(64, 0);
        }
        buf[56] = s.mip_count;
        put_u32(&mut buf, 57, s.low_format as u32);
        buf[61] = s.low_width;
        buf[62] = s.low_height;
        if s.minor >= 2 {
            put_u16(&mut buf, 63, 1); // depth, shipped offset
        }

        if s.minor >= 3 {
            let has_low = s.low_format != -1;
            let num_resources: u32 = 2 + u32::from(has_low);
            let header_size = 80 + 8 * num_resources as usize;
            put_u32(&mut buf, 12, header_size as u32);
            put_u32(&mut buf, 68, num_resources);
            buf.resize(header_size, 0);
            let low_offset = header_size as u32;
            let image_offset = (header_size + s.low_data.len() + s.gap_after_low) as u32;
            let mut entry = 80usize;
            if has_low {
                buf[entry] = 0x01;
                put_u32(&mut buf, entry + 4, low_offset);
                entry += 8;
            }
            buf[entry] = 0x30;
            put_u32(&mut buf, entry + 4, image_offset);
            entry += 8;
            // CRC entry with the no-data flag: offset is garbage on purpose.
            buf[entry] = b'C';
            buf[entry + 1] = b'R';
            buf[entry + 2] = b'C';
            buf[entry + 3] = 0x02;
            put_u32(&mut buf, entry + 4, 0xDEAD_BEEF);
            buf.extend_from_slice(&s.low_data);
            buf.resize(image_offset as usize, 0);
            buf.extend_from_slice(&s.image_data);
        } else {
            let header_size: usize = if s.minor >= 2 { 80 } else { 64 };
            put_u32(&mut buf, 12, header_size as u32);
            buf.resize(header_size, 0);
            buf.extend_from_slice(&s.low_data);
            buf.resize(buf.len() + s.gap_after_low, 0);
            buf.extend_from_slice(&s.image_data);
        }
        buf
    }

    fn rgba8(mip: &Mip) -> &[u8] {
        match &mip.data {
            MipData::Rgba8(data) => data,
            MipData::Rgba32F(_) => panic!("expected Rgba8, got Rgba32F"),
        }
    }

    fn rgba32f(mip: &Mip) -> &[f32] {
        match &mip.data {
            MipData::Rgba32F(data) => data,
            MipData::Rgba8(_) => panic!("expected Rgba32F, got Rgba8"),
        }
    }

    #[test]
    fn bgr888_2x2() {
        // BGR pixels: (B,G,R) triples, row-major.
        let image = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let bytes = build(&spec(3, 2, 2, image));
        let img = decode(&bytes).expect("decode 2x2 BGR888");
        assert_eq!(img.format, PixelFormat::Bgr888);
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(img.mip_count, 1);
        assert_eq!(img.reflectivity, [0.25, 0.5, 0.75]);
        assert_eq!(img.bump_scale, 1.0);
        let expected: Vec<u8> = vec![
            30, 20, 10, 255, //
            60, 50, 40, 255, //
            90, 80, 70, 255, //
            120, 110, 100, 255,
        ];
        assert_eq!(rgba8(&img.mips[0]), expected.as_slice());
        assert_eq!(img.faces.len(), 1);
        assert!(!img.is_cubemap);
    }

    #[test]
    fn bgra8888_and_rgba8888_swaps() {
        let img = decode(&build(&spec(12, 1, 1, vec![1, 2, 3, 4]))).expect("bgra");
        assert_eq!(rgba8(&img.mips[0]), &[3, 2, 1, 4]);
        let img = decode(&build(&spec(0, 1, 1, vec![1, 2, 3, 4]))).expect("rgba");
        assert_eq!(rgba8(&img.mips[0]), &[1, 2, 3, 4]);
        let img = decode(&build(&spec(16, 1, 1, vec![1, 2, 3, 99]))).expect("bgrx");
        assert_eq!(rgba8(&img.mips[0]), &[3, 2, 1, 255]);
        let img = decode(&build(&spec(8, 1, 1, vec![77]))).expect("a8");
        assert_eq!(rgba8(&img.mips[0]), &[0, 0, 0, 77]);
    }

    #[test]
    fn dxt1_4x4_solid_colour() {
        // c0 = red (565 0xF800), c1 = green (0x07E0), all indices 0.
        let mut block = Vec::new();
        block.extend_from_slice(&0xF800u16.to_le_bytes());
        block.extend_from_slice(&0x07E0u16.to_le_bytes());
        block.extend_from_slice(&0u32.to_le_bytes());
        let img = decode(&build(&spec(13, 4, 4, block))).expect("dxt1");
        assert_eq!(img.format, PixelFormat::Dxt1);
        for px in rgba8(&img.mips[0]).chunks_exact(4) {
            assert_eq!(px, &[255, 0, 0, 255]);
        }
    }

    #[test]
    fn dxt1_three_colour_transparent() {
        // c0 (blue 0x001F) <= c1 (red 0xF800): index 3 is transparent.
        let mut block = Vec::new();
        block.extend_from_slice(&0x001Fu16.to_le_bytes());
        block.extend_from_slice(&0xF800u16.to_le_bytes());
        // Pixel i pattern 0,1,2,3 repeating: bits 0b11_10_01_00 per row.
        let mut indices: u32 = 0;
        for i in 0..16u32 {
            indices |= (i % 4) << (2 * i);
        }
        block.extend_from_slice(&indices.to_le_bytes());
        let img = decode(&build(&spec(13, 4, 4, block))).expect("dxt1 3col");
        let data = rgba8(&img.mips[0]);
        assert_eq!(&data[0..4], &[0, 0, 255, 255]); // blue
        assert_eq!(&data[4..8], &[255, 0, 0, 255]); // red
        assert_eq!(&data[8..12], &[127, 0, 127, 255]); // midpoint
        assert_eq!(&data[12..16], &[0, 0, 0, 0]); // transparent
    }

    #[test]
    fn dxt5_4x4_with_alpha() {
        // Alpha block: a0=255, a1=0, every alpha index = 2 ->
        // (6*255 + 0)/7 = 218. Colour block: all index 0 = red.
        let mut block = vec![255u8, 0];
        let mut bits: u64 = 0;
        for i in 0..16u64 {
            bits |= 2u64 << (3 * i);
        }
        block.extend_from_slice(&bits.to_le_bytes()[..6]);
        block.extend_from_slice(&0xF800u16.to_le_bytes());
        block.extend_from_slice(&0x07E0u16.to_le_bytes());
        block.extend_from_slice(&0u32.to_le_bytes());
        let img = decode(&build(&spec(15, 4, 4, block))).expect("dxt5");
        for px in rgba8(&img.mips[0]).chunks_exact(4) {
            assert_eq!(px, &[255, 0, 0, 218]);
        }
    }

    #[test]
    fn dxt3_4x4_with_alpha() {
        // Nibbles all 0x8 -> alpha 0x88 = 136; colour all index 0 = red.
        let mut block = vec![0x88u8; 8];
        block.extend_from_slice(&0xF800u16.to_le_bytes());
        block.extend_from_slice(&0x07E0u16.to_le_bytes());
        block.extend_from_slice(&0u32.to_le_bytes());
        let img = decode(&build(&spec(14, 4, 4, block))).expect("dxt3");
        for px in rgba8(&img.mips[0]).chunks_exact(4) {
            assert_eq!(px, &[255, 0, 0, 136]);
        }
    }

    #[test]
    fn paletted_2x2() {
        let mut image = vec![0u8; PALETTE_BYTES];
        // Palette entries are BGR888.
        image[0..3].copy_from_slice(&[10, 20, 30]);
        image[3..6].copy_from_slice(&[40, 50, 60]);
        image[6..9].copy_from_slice(&[70, 80, 90]);
        image.extend_from_slice(&[0, 1, 2, 1]);
        let img = decode(&build(&spec(7, 2, 2, image))).expect("paletted");
        assert_eq!(img.format, PixelFormat::Paletted);
        let expected: Vec<u8> = vec![
            30, 20, 10, 255, //
            60, 50, 40, 255, //
            90, 80, 70, 255, //
            60, 50, 40, 255,
        ];
        assert_eq!(rgba8(&img.mips[0]), expected.as_slice());
    }

    #[test]
    fn rgba16161616f_4x4() {
        // Half bits: 1.0, 0.5, 0.25, 2.0 repeated for every pixel.
        let mut image = Vec::new();
        for _ in 0..16 {
            for half in [0x3C00u16, 0x3800, 0x3400, 0x4000] {
                image.extend_from_slice(&half.to_le_bytes());
            }
        }
        let img = decode(&build(&spec(24, 4, 4, image))).expect("f16");
        assert_eq!(img.format, PixelFormat::Rgba16161616F);
        let data = rgba32f(&img.mips[0]);
        assert_eq!(data.len(), 16 * 4);
        for px in data.chunks_exact(4) {
            assert_eq!(px, &[1.0f32, 0.5, 0.25, 2.0]);
        }
        // Half-decoder edge cases.
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(half_to_f32(0x8000), -0.0);
        assert_eq!(half_to_f32(0xC000), -2.0);
        assert_eq!(half_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(half_to_f32(0x0001), f32::powi(2.0, -24));
    }

    #[test]
    fn rgb888_hdr_flag_uses_linear_f32() {
        let mut s = spec(2, 2, 1, vec![255, 128, 0, 0, 64, 32]);
        let ldr = decode(&build(&s)).expect("rgb888 ldr");
        assert_eq!(rgba8(&ldr.mips[0]), &[255, 128, 0, 255, 0, 64, 32, 255]);
        s.flags = FLAG_HDR_RGB888;
        let hdr = decode(&build(&s)).expect("rgb888 hdr");
        let data = rgba32f(&hdr.mips[0]);
        assert_eq!(data[0], 1.0);
        assert_eq!(data[1], 128.0 / 255.0);
        assert_eq!(data[2], 0.0);
        assert_eq!(data[3], 1.0);
        assert_eq!(data[5], 64.0 / 255.0);
    }

    #[test]
    fn mip_ordering_largest_first() {
        // 4x4 BGR888, 3 mips. File order is smallest first:
        // 1x1 (colour A), 2x2 (colour B), 4x4 (colour C patterns).
        let mut image = Vec::new();
        image.extend_from_slice(&[1, 2, 3]); // 1x1 BGR
        for _ in 0..4 {
            image.extend_from_slice(&[4, 5, 6]); // 2x2
        }
        for i in 0..16u8 {
            image.extend_from_slice(&[i, i, i]);
        }
        let mut s = spec(3, 4, 4, image);
        s.mip_count = 3;
        let img = decode(&build(&s)).expect("mips");
        assert_eq!(img.mip_count, 3);
        assert_eq!(img.mips.len(), 3);
        assert_eq!((img.mips[0].width, img.mips[0].height), (4, 4));
        assert_eq!((img.mips[1].width, img.mips[1].height), (2, 2));
        assert_eq!((img.mips[2].width, img.mips[2].height), (1, 1));
        assert_eq!(&rgba8(&img.mips[2])[0..4], &[3, 2, 1, 255]);
        assert_eq!(&rgba8(&img.mips[1])[0..4], &[6, 5, 4, 255]);
        assert_eq!(&rgba8(&img.mips[0])[0..4], &[0, 0, 0, 255]);
        assert_eq!(&rgba8(&img.mips[0])[60..64], &[15, 15, 15, 255]);
    }

    #[test]
    fn non_square_and_single_mip_edge_cases() {
        // 6x2 with 2 mips (6x2 then 3x1), plus a 1x1 DXT1 (one block).
        let mut s = spec(3, 6, 2, vec![9u8; 3 * 3 + 12 * 3]);
        s.mip_count = 2;
        // File order: 3x1 first (3 px = 9 B), then 6x2 (12 px = 36 B).
        let img = decode(&build(&s)).expect("6x2");
        assert_eq!((img.mips[0].width, img.mips[0].height), (6, 2));
        assert_eq!((img.mips[1].width, img.mips[1].height), (3, 1));

        let mut block = Vec::new();
        block.extend_from_slice(&0xFFFFu16.to_le_bytes());
        block.extend_from_slice(&0x0000u16.to_le_bytes());
        block.extend_from_slice(&0u32.to_le_bytes());
        let img = decode(&build(&spec(13, 1, 1, block))).expect("1x1 dxt1");
        assert_eq!(rgba8(&img.mips[0]), &[255, 255, 255, 255]);

        // NPOT DXT1 5x5: 2x2 blocks = 32 bytes, corners clipped.
        let block = vec![0u8; 32];
        // Make block (0,0) solid red via indices 0 and c0 red.
        let mut block = block;
        block[0..2].copy_from_slice(&0xF800u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x07E0u16.to_le_bytes());
        let img = decode(&build(&spec(13, 5, 5, block))).expect("5x5 dxt1");
        assert_eq!(rgba8(&img.mips[0]).len(), 5 * 5 * 4);
        assert_eq!(&rgba8(&img.mips[0])[0..4], &[255, 0, 0, 255]);

        // mip_count == 0 behaves as 1.
        let mut s = spec(3, 2, 2, vec![1u8; 12]);
        s.mip_count = 0;
        let img = decode(&build(&s)).expect("zero mips");
        assert_eq!(img.mip_count, 1);
        assert_eq!(img.mips.len(), 1);
    }

    #[test]
    fn cubemap_faces() {
        // 2x2 BGR888, 7.5 (no spheremap), 6 faces, each solid.
        let mut image = Vec::new();
        for face in 0..6u8 {
            for _ in 0..4 {
                image.extend_from_slice(&[face, face, face]);
            }
        }
        let mut s = spec(3, 2, 2, image);
        s.minor = 5;
        s.flags = FLAG_ENVMAP;
        let img = decode(&build(&s)).expect("cubemap");
        assert!(img.is_cubemap);
        assert_eq!(img.faces.len(), 6);
        for (face, chain) in img.faces.iter().enumerate() {
            let v = face as u8;
            assert_eq!(
                rgba8(&chain[0]),
                &[v, v, v, 255, v, v, v, 255, v, v, v, 255, v, v, v, 255]
            );
        }
        // Convenience chain is face 0 (RIGHT).
        assert_eq!(rgba8(&img.mips[0]), rgba8(&img.faces[0][0]));
    }

    #[test]
    fn cubemap_spheremap_face_is_skipped() {
        // 7.4 file storing 7 faces (6 + spheremap): faces exposes 6.
        let mut image = Vec::new();
        for face in 0..7u8 {
            for _ in 0..4 {
                image.extend_from_slice(&[face, face, face]);
            }
        }
        let mut s = spec(3, 2, 2, image);
        s.minor = 4;
        s.flags = FLAG_ENVMAP;
        let img = decode(&build(&s)).expect("cubemap+sph");
        assert_eq!(img.faces.len(), 6);
        assert_eq!(rgba8(&img.faces[5][0])[0], 5);
    }

    #[test]
    fn resource_table_7_4_with_lowres_and_gap() {
        // 7.4: low-res DXT1 4x4 (8 bytes) via its resource entry, a
        // 3-byte gap, then the image block via the \x30 entry. The CRC
        // entry carries the no-data flag with a garbage offset.
        let mut s = spec(
            3,
            2,
            2,
            vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
        );
        s.minor = 4;
        s.low_format = 13;
        s.low_width = 4;
        s.low_height = 4;
        s.low_data = vec![0xABu8; 8];
        s.gap_after_low = 3;
        let img = decode(&build(&s)).expect("7.4 resources");
        assert_eq!(&rgba8(&img.mips[0])[0..4], &[30, 20, 10, 255]);
    }

    #[test]
    fn legacy_lowres_is_skipped() {
        // 7.2: low-res DXT1 16x16 (128 bytes) sits after the 80-byte
        // header, before the image data.
        let mut s = spec(
            3,
            2,
            2,
            vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
        );
        s.low_format = 13;
        s.low_width = 16;
        s.low_height = 16;
        s.low_data = vec![0xCDu8; 128];
        let img = decode(&build(&s)).expect("legacy lowres");
        assert_eq!(&rgba8(&img.mips[0])[0..4], &[30, 20, 10, 255]);
    }

    #[test]
    fn multi_frame_bounds_checked_frame0_only() {
        // 2 frames of 1x1 BGR888: frame 0 red-ish, frame 1 different.
        let mut s = spec(3, 1, 1, vec![1, 2, 3, 9, 9, 9]);
        s.frames = 2;
        let bytes = build(&s);
        let img = decode(&bytes).expect("2 frames");
        assert_eq!(img.frame_count, 2);
        assert_eq!(rgba8(&img.mips[0]), &[3, 2, 1, 255]);
        assert!(img.frame_mips.is_empty(), "plain decode stays frame-0 only");
        // Explicit animated decode materializes every frame chain.
        let anim = decode_all_frames(&bytes).expect("2 animation frames");
        assert_eq!(anim.frame_mips.len(), 2);
        assert_eq!(rgba8(&anim.frame_mips[0][0]), &[3, 2, 1, 255]);
        assert_eq!(rgba8(&anim.frame_mips[1][0]), &[9, 9, 9, 255]);
    }

    #[test]
    fn unknown_format_is_corrupt_naming_id() {
        let bytes = build(&spec(99, 2, 2, vec![0u8; 64]));
        match decode(&bytes) {
            Err(VtfError::Corrupt(msg)) => {
                assert!(msg.contains("99"), "message names format id: {msg}");
            }
            other => panic!("expected Corrupt naming 99, got {other:?}"),
        }
    }

    #[test]
    fn bad_magic_short_and_version() {
        assert!(matches!(decode(&[]), Err(VtfError::TooShort)));
        assert!(matches!(decode(b"VT"), Err(VtfError::TooShort)));
        let mut bad = build(&spec(3, 2, 2, vec![0u8; 12]));
        bad[0] = b'X';
        assert!(matches!(decode(&bad), Err(VtfError::BadSignature(_))));
        // Unsupported major version.
        let mut future = build(&spec(3, 2, 2, vec![0u8; 12]));
        put_u32(&mut future, 4, 8);
        assert!(matches!(
            decode(&future),
            Err(VtfError::UnsupportedVersion(8, _))
        ));
    }

    #[test]
    fn byte_form_version_and_depth_at_64_tolerated() {
        // Hand-built fixtures sometimes encode the version as bytes
        // [7, minor, 0, 0] at +4 and depth at +64 (FORMATS §9.1);
        // shipped files use u32s at +4/+8 and depth at +63.
        let mut bytes = build(&spec(
            3,
            2,
            2,
            vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
        ));
        bytes[4] = 7;
        bytes[5] = 2;
        bytes[6] = 0;
        bytes[7] = 0;
        bytes[8..12].copy_from_slice(&0u32.to_le_bytes());
        put_u16(&mut bytes, 63, 0);
        put_u16(&mut bytes, 64, 1);
        let img = decode(&bytes).expect("byte-form version + depth@64");
        assert_eq!(&rgba8(&img.mips[0])[0..4], &[30, 20, 10, 255]);
    }

    #[test]
    fn truncation_never_panics() {
        // A spread of synthetic files: every proper prefix must be a
        // clean error, never a panic; the full file must decode.
        let mut files: Vec<Vec<u8>> = Vec::new();
        files.push(build(&spec(3, 2, 2, vec![1u8; 12])));
        files.push(build(&spec(13, 4, 4, vec![0u8; 8])));
        files.push(build(&spec(15, 4, 4, vec![0u8; 16])));
        let mut pal = vec![0u8; PALETTE_BYTES];
        pal[0..3].copy_from_slice(&[10, 20, 30]);
        pal.extend_from_slice(&[0, 0, 0, 0]);
        files.push(build(&spec(7, 2, 2, pal)));
        let mut res = spec(3, 2, 2, vec![1u8; 12]);
        res.minor = 4;
        res.low_format = 13;
        res.low_width = 4;
        res.low_height = 4;
        res.low_data = vec![0u8; 8];
        files.push(build(&res));

        for file in &files {
            assert!(
                decode(file).is_ok(),
                "full file decodes ({} bytes)",
                file.len()
            );
            for len in 0..file.len() {
                assert!(
                    decode(&file[..len]).is_err(),
                    "prefix of {len} bytes (of {}) must error",
                    file.len()
                );
            }
        }
    }

    #[test]
    fn hl2_real_texture_if_env_set() {
        let Ok(hl2_dir) = std::env::var("HL2_DIR") else {
            return;
        };
        let dir_vpk = Path::new(&hl2_dir).join("hl2").join("hl2_textures_dir.vpk");
        if !dir_vpk.is_file() {
            eprintln!("skipping HL2 test: {} not present", dir_vpk.display());
            return;
        }
        let archive = asset_vpk::VpkArchive::open(&dir_vpk).expect("open hl2_textures_dir.vpk");
        let mut attempts = 0usize;
        for entry in archive.entries() {
            if !(entry.path.starts_with("materials/") && entry.path.ends_with(".vtf")) {
                continue;
            }
            attempts += 1;
            if attempts > 64 {
                break;
            }
            let Ok(bytes) = archive.read(entry) else {
                continue;
            };
            let Ok(img) = decode(&bytes) else {
                continue;
            };
            if img.width == 0 || img.height == 0 || img.mips.is_empty() {
                continue;
            }
            let non_uniform = match &img.mips[0].data {
                MipData::Rgba8(data) => data.chunks_exact(4).any(|px| px != &data[0..4]),
                MipData::Rgba32F(data) => data.chunks_exact(4).any(|px| px != &data[0..4]),
            };
            if non_uniform {
                println!(
                    "HL2 VTF: {} format={:?} id={} {}x{} mips={} bytes={}",
                    entry.path,
                    img.format,
                    img.format.id(),
                    img.width,
                    img.height,
                    img.mip_count,
                    bytes.len()
                );
                return;
            }
        }
        panic!("no non-uniform decodable materials/*.vtf found in {dir_vpk:?}");
    }
}
