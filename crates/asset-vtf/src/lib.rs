//! VTF texture decoder (Valve Texture Format 7.2–7.5).
//!
//! M2 needs the base colour path: DXT1/3/5, BGR888, BGRA8888, paletted, plus
//! HDR variants encountered in shipped HL2 content. Normative details:
//! `docs/FORMATS.md` §9. Implemented by the `vtf` agent.

use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Dxt1,
    Dxt3,
    Dxt5,
    Bgr888,
    Bgra8888,
    Rgba8888,
    Paletted,
    Rgba16161616F,
    Unknown(u32),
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
    pub mip_count: u8,
    pub frame_count: u16,
    pub is_cubemap: bool,
    /// Largest first (index 0 = full size).
    pub mips: Vec<Mip>,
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

pub fn decode(_bytes: &[u8]) -> Result<VtfImage, VtfError> {
    todo!("implemented by the vtf agent")
}
