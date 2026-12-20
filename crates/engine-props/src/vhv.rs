//! `.vhv` static-prop baked hardware vertex lighting (SDL/noclip
//! `HardwareVertData`, version 2).
//!
//! Layout (verified against noclip `Studio.ts:HardwareVertData`):
//! - header 0x28 bytes: `version u32 = 2`, `checksum u32`,
//!   `vertex_flags u32` (`0x04` COLOR, BGRA8), `vertex_size u32`,
//!   `vertex_count u32`, `num_meshes u32`, 16 bytes padding;
//! - `num_meshes` mesh headers of 0x1C bytes: `lod u32`,
//!   `vertex_count u32`, `byte_offset u32` (absolute file offset),
//!   16 bytes padding;
//! - vertex bytes at each mesh offset: BGRA8 colour, linearised as
//!   `GammaToLinear(channel / 255 * 2)` (HL2 stores 128 = full bright;
//!   inputs above 1 are clamped, matching the reference gamma table).
//!
//! Maps without a `.vhv` file fall back to the leaf ambient cube.

/// One LOD mesh slice of baked vertex colours (linear RGB).
#[derive(Debug, Clone, PartialEq)]
pub struct VhvMesh {
    pub lod: u32,
    pub colors: Vec<[f32; 3]>,
}

/// Parsed `.vhv` file.
#[derive(Debug, Clone, PartialEq)]
pub struct VhvData {
    pub checksum: u32,
    pub vertex_flags: u32,
    pub vertex_size: u32,
    pub meshes: Vec<VhvMesh>,
}

fn u32_at(data: &[u8], off: usize, what: &str) -> Result<u32, String> {
    let b = data
        .get(off..off + 4)
        .ok_or_else(|| format!("vhv: truncated {what} at {off}"))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// sRGB -> linear for a normalised channel.
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// `GammaToLinear(channel / 255 * 2)` static-light colour conversion.
pub fn baked_channel_to_linear(byte: u8) -> f32 {
    srgb_to_linear(f32::from(byte) / 255.0 * 2.0)
}

/// Parse `.vhv` bytes. Only `vertex_flags == 0x04` (COLOR, BGRA8, 4
/// bytes per vertex) is accepted; other variants return `Err` so callers
/// fall back to leaf ambient lighting.
pub fn parse_vhv(bytes: &[u8]) -> Result<VhvData, String> {
    if bytes.len() < 0x28 {
        return Err("vhv: file shorter than 0x28 header".to_string());
    }
    let version = u32_at(bytes, 0x00, "version")?;
    if version != 2 {
        return Err(format!("vhv: unsupported version {version}"));
    }
    let checksum = u32_at(bytes, 0x04, "checksum")?;
    let vertex_flags = u32_at(bytes, 0x08, "vertex_flags")?;
    let vertex_size = u32_at(bytes, 0x0C, "vertex_size")?;
    let _vertex_count = u32_at(bytes, 0x10, "vertex_count")?;
    let num_meshes = u32_at(bytes, 0x14, "num_meshes")? as usize;
    if vertex_flags != 0x04 || vertex_size != 4 {
        return Err(format!(
            "vhv: unsupported vertex layout flags={vertex_flags:#x} size={vertex_size}"
        ));
    }
    let headers_end = 0x28usize
        .checked_add(
            num_meshes
                .checked_mul(0x1C)
                .ok_or("vhv: mesh header count overflow")?,
        )
        .ok_or("vhv: mesh header table overflow")?;
    if headers_end > bytes.len() {
        return Err(format!(
            "vhv: {num_meshes} mesh headers exceed {} bytes",
            bytes.len()
        ));
    }
    let mut meshes = Vec::with_capacity(num_meshes.min(4096));
    for i in 0..num_meshes {
        let hdr = 0x28 + i * 0x1C;
        let lod = u32_at(bytes, hdr, "mesh lod")?;
        let count = u32_at(bytes, hdr + 4, "mesh vertex_count")? as usize;
        let offset = u32_at(bytes, hdr + 8, "mesh offset")? as usize;
        let byte_len = count
            .checked_mul(4)
            .ok_or("vhv: mesh byte length overflow")?;
        let end = offset
            .checked_add(byte_len)
            .ok_or("vhv: mesh range overflow")?;
        if end > bytes.len() {
            return Err(format!(
                "vhv: mesh {i} range {offset}..{end} outside {} bytes",
                bytes.len()
            ));
        }
        let mut colors = Vec::with_capacity(count.min(1 << 20));
        for chunk in bytes[offset..end].chunks_exact(4) {
            let b = chunk[0];
            let g = chunk[1];
            let r = chunk[2];
            colors.push([
                baked_channel_to_linear(r),
                baked_channel_to_linear(g),
                baked_channel_to_linear(b),
            ]);
        }
        meshes.push(VhvMesh { lod, colors });
    }
    Ok(VhvData {
        checksum,
        vertex_flags,
        vertex_size,
        meshes,
    })
}

impl VhvData {
    /// Concatenated colours for one LOD (in mesh-header order).
    pub fn colors_for_lod(&self, lod: u32) -> Vec<[f32; 3]> {
        let mut out = Vec::new();
        for mesh in &self.meshes {
            if mesh.lod == lod {
                out.extend_from_slice(&mesh.colors);
            }
        }
        out
    }

    /// Total number of colour vertices across all LODs.
    pub fn vertex_count(&self) -> usize {
        self.meshes.iter().map(|m| m.colors.len()).sum()
    }
}

/// Find and parse `sp_hdr_<index>.vhv` / `sp_<index>.vhv` via a loader
/// callback (pakfile first, then content db). Returns `None` when neither
/// file exists or parsing fails.
pub fn load_static_prop_vhv<F>(index: usize, hdr: bool, mut read: F) -> Option<VhvData>
where
    F: FnMut(&str) -> Option<Vec<u8>>,
{
    let candidates: [String; 2] = if hdr {
        [format!("sp_hdr_{index}.vhv"), format!("sp_{index}.vhv")]
    } else {
        [format!("sp_{index}.vhv"), format!("sp_hdr_{index}.vhv")]
    };
    for name in candidates {
        if let Some(bytes) = read(&name)
            && let Ok(parsed) = parse_vhv(&bytes)
        {
            return Some(parsed);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_vhv(lod: u32, bgra: [[u8; 4]; 2]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(bgra.len() as u32).to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        let data_offset = (0x28 + 0x1C) as u32;
        out.extend_from_slice(&lod.to_le_bytes());
        out.extend_from_slice(&(bgra.len() as u32).to_le_bytes());
        out.extend_from_slice(&data_offset.to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        for px in bgra {
            out.extend_from_slice(&px);
        }
        out
    }

    #[test]
    fn parses_bgra_colors_and_linearizes() {
        // White-ish (128 = full bright -> 1.0), mid grey, black.
        let data = synthetic_vhv(0, [[128, 128, 128, 255], [64, 0, 128, 255]]);
        let vhv = parse_vhv(&data).expect("vhv parses");
        assert_eq!(vhv.checksum, 0xDEAD_BEEF);
        assert_eq!(vhv.meshes.len(), 1);
        let colors = vhv.colors_for_lod(0);
        assert_eq!(colors.len(), 2);
        assert!((colors[0][0] - 1.0).abs() < 1e-4);
        assert!((colors[0][1] - 1.0).abs() < 1e-4);
        assert!((colors[0][2] - 1.0).abs() < 1e-4);
        // BGRA [64,0,128] -> R=128 (1.0), G=0 (0.0), B=64 (0.5*srgb).
        assert!((colors[1][0] - 1.0).abs() < 1e-4);
        assert!(colors[1][1].abs() < 1e-6);
        assert!((colors[1][2] - srgb_to_linear(128.0 / 255.0)).abs() < 1e-4);
        // Above 128 clamps to 1.0.
        assert!((baked_channel_to_linear(255) - 1.0).abs() < 1e-4);
        assert!(parse_vhv(&[0u8; 16]).is_err());
        assert!(parse_vhv(&[0u8; 0x28]).is_err());
    }

    #[test]
    fn loader_tries_hdr_then_ldr_fallback() {
        let data = synthetic_vhv(0, [[128, 128, 128, 255], [128, 128, 128, 255]]);
        let vhv = load_static_prop_vhv(3, true, |name| (name == "sp_3.vhv").then(|| data.clone()))
            .expect("fallback loaded");
        assert_eq!(vhv.vertex_count(), 2);
        assert!(load_static_prop_vhv(3, true, |_| None).is_none());
    }
}
