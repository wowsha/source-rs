//! Source colour-correction lookup-table (`.raw`) decoding (P24).
//!
//! # File format
//!
//! Source `color_correction` entities reference a `.raw` LUT (normally
//! `materials/correction/<name>.raw`). The file is a flat 32×32×32 RGB888
//! cube: 98,304 bytes, three bytes per entry (R, G, B), indexed with red
//! varying fastest, then green, then blue:
//!
//! ```text
//! entry_index = r + (g + b * 32) * 32
//! byte_offset = entry_index * 3
//! ```
//!
//! The decoder expands each entry to RGBA8 (alpha 255) matching the
//! `ColorCorrectionLut` scene type (`((b * size + g) * size + r) * 4`).
//! Values are display/gamma-space bytes used directly by the post pass's
//! 3D LUT sample (no sRGB decode).
//!
//! # Shipped-content survey
//!
//! A survey of the installed 20th-anniversary HL2 content root (`HL2_DIR`)
//! found 83 `.bsp` maps with zero `color_correction` entities and no
//! `materials/correction/*.raw` entries in any loose directory or VPK
//! directory tree (the only `correction` strings are shader/material
//! names). The format and dimensions above therefore come from the
//! documented Source LUT spec and are pinned by synthetic unit/GPU tests.
//!
//! # Weighted application
//!
//! The renderer blends the sampled LUT toward identity by the entity's
//! clamped weight in display space, so an absent/disabled LUT is an exact
//! identity pass. Multiple active entities are combined by the host by
//! selecting the highest-weight enabled layer (shipped content has none).

use engine_core::scene::ColorCorrectionLut;
use thiserror::Error;

use crate::{AssetDb, AssetError};

/// Edge length of a Source colour-correction LUT cube.
pub const COLOR_CORRECTION_LUT_SIZE: u32 = 32;
/// Number of RGB888 entries in a Source `.raw` LUT.
pub const COLOR_CORRECTION_LUT_ENTRIES: usize = (COLOR_CORRECTION_LUT_SIZE as usize).pow(3);
/// Expected byte length of a Source `.raw` LUT (`32^3 * 3` = 98,304).
pub const COLOR_CORRECTION_RAW_LEN: usize = COLOR_CORRECTION_LUT_ENTRIES * 3;

/// Errors returned while decoding a Source colour-correction LUT.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ColorCorrectionError {
    #[error(
        "invalid color-correction LUT size: got {got} bytes, expected {expected} (32x32x32 RGB888)"
    )]
    InvalidLength { got: usize, expected: usize },
}

/// Decode a Source `.raw` colour-correction LUT into an upload-ready
/// 32×32×32 RGBA8 cube.
///
/// Entry ordering follows the Source `.raw` layout: red varies fastest,
/// then green, then blue; each entry's RGB bytes are copied and alpha is
/// set to 255.
pub fn decode_color_correction_lut(
    bytes: &[u8],
) -> Result<ColorCorrectionLut, ColorCorrectionError> {
    if bytes.len() != COLOR_CORRECTION_RAW_LEN {
        return Err(ColorCorrectionError::InvalidLength {
            got: bytes.len(),
            expected: COLOR_CORRECTION_RAW_LEN,
        });
    }
    let mut rgba8 = Vec::with_capacity(COLOR_CORRECTION_LUT_ENTRIES * 4);
    for entry in bytes.chunks_exact(3) {
        rgba8.extend_from_slice(&[entry[0], entry[1], entry[2], 255]);
    }
    Ok(ColorCorrectionLut {
        size: COLOR_CORRECTION_LUT_SIZE,
        rgba8,
    })
}

impl AssetDb {
    /// Resolve and decode a Source colour-correction LUT.
    ///
    /// `filename` accepts the authored entity spelling
    /// (`materials/correction/<name>.raw`), a `materials/`-relative path,
    /// or a bare name (tried under `materials/correction/`). Returns
    /// `Ok(None)` when no candidate exists in the mounted content; a
    /// present but malformed file returns [`AssetError::ColorCorrection`].
    pub fn color_correction_lut(
        &self,
        filename: &str,
    ) -> Result<Option<ColorCorrectionLut>, AssetError> {
        let Some(filename) = super::normalize_path(filename) else {
            return Ok(None);
        };
        let with_ext = if filename.ends_with(".raw") {
            filename.clone()
        } else {
            format!("{filename}.raw")
        };
        let mut candidates = Vec::with_capacity(4);
        let mut push = |path: String| {
            if !candidates.contains(&path) {
                candidates.push(path);
            }
        };
        push(filename);
        push(with_ext.clone());
        if !with_ext.starts_with("materials/") {
            push(format!("materials/{with_ext}"));
        }
        if !with_ext.contains('/') {
            push(format!("materials/correction/{with_ext}"));
        }
        for candidate in candidates {
            if let Some(bytes) = self.read_optional(&candidate)? {
                return Ok(Some(decode_color_correction_lut(&bytes)?));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    /// Synthetic 32³ RGB888 LUT where each entry encodes
    /// `(r * 4 + 1, g * 4 + 2, b * 4 + 3)` so index ordering mistakes are
    /// visible on every axis.
    fn synthetic_raw() -> Vec<u8> {
        let mut bytes = Vec::with_capacity(COLOR_CORRECTION_RAW_LEN);
        for b in 0..32u32 {
            for g in 0..32u32 {
                for r in 0..32u32 {
                    bytes.push((r * 4 + 1) as u8);
                    bytes.push((g * 4 + 2) as u8);
                    bytes.push((b * 4 + 3) as u8);
                }
            }
        }
        bytes
    }

    struct TempRoot(PathBuf);

    impl TempRoot {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "source-rs-assets-cc-{name}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(path.join("hl2/materials/correction")).expect("temp root");
            Self(path)
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn decodes_source_rgb888_layout_and_expands_alpha() {
        let raw = synthetic_raw();
        let lut = decode_color_correction_lut(&raw).expect("decode synthetic LUT");
        assert_eq!(lut.size, 32);
        assert!(lut.is_valid());
        assert_eq!(lut.rgba8.len(), 32 * 32 * 32 * 4);
        let texel = |r: usize, g: usize, b: usize| {
            let offset = ((b * 32 + g) * 32 + r) * 4;
            [
                lut.rgba8[offset],
                lut.rgba8[offset + 1],
                lut.rgba8[offset + 2],
                lut.rgba8[offset + 3],
            ]
        };
        assert_eq!(texel(0, 0, 0), [1, 2, 3, 255]);
        assert_eq!(texel(1, 0, 0), [5, 2, 3, 255], "red varies fastest");
        assert_eq!(texel(0, 1, 0), [1, 6, 3, 255], "green next");
        assert_eq!(texel(0, 0, 1), [1, 2, 7, 255], "blue slowest");
        assert_eq!(texel(31, 31, 31), [125, 126, 127, 255]);
    }

    #[test]
    fn rejects_wrong_length_without_panicking() {
        assert_eq!(
            decode_color_correction_lut(&[]),
            Err(ColorCorrectionError::InvalidLength {
                got: 0,
                expected: COLOR_CORRECTION_RAW_LEN
            })
        );
        let mut short = synthetic_raw();
        short.pop();
        assert!(decode_color_correction_lut(&short).is_err());
        let mut long = synthetic_raw();
        long.push(0);
        assert!(decode_color_correction_lut(&long).is_err());
    }

    #[test]
    fn identity_lut_roundtrips_through_decoded_coordinates() {
        let mut raw = Vec::with_capacity(COLOR_CORRECTION_RAW_LEN);
        let scale = |i: u32| (i as f32 * 255.0 / 31.0).round() as u8;
        for b in 0..32 {
            for g in 0..32 {
                for r in 0..32 {
                    raw.extend_from_slice(&[scale(r), scale(g), scale(b)]);
                }
            }
        }
        let decoded = decode_color_correction_lut(&raw).expect("decode identity");
        assert_eq!(decoded, ColorCorrectionLut::identity(32));
    }

    #[test]
    fn asset_db_resolves_authored_relative_and_bare_lut_names() {
        let root = TempRoot::new("resolve");
        let raw = synthetic_raw();
        fs::write(root.0.join("hl2/materials/correction/test.raw"), &raw).expect("write raw");
        let db = AssetDb::open(&root.0).expect("open temp content");
        for name in [
            "materials/correction/test.raw",
            "Materials\\Correction\\TEST.RAW",
            "correction/test.raw",
            "correction/test",
            "test",
            "test.raw",
        ] {
            let lut = db
                .color_correction_lut(name)
                .unwrap_or_else(|e| panic!("{name}: {e}"))
                .unwrap_or_else(|| panic!("{name} should resolve"));
            assert_eq!(lut.size, 32, "{name}");
            assert_eq!(lut.rgba8.len(), 32 * 32 * 32 * 4, "{name}");
            assert_eq!(&lut.rgba8[..4], &[1, 2, 3, 255], "{name}");
        }
        assert!(
            db.color_correction_lut("materials/correction/missing.raw")
                .expect("missing is ok")
                .is_none()
        );
    }

    #[test]
    fn asset_db_reports_malformed_lut_instead_of_none() {
        let root = TempRoot::new("malformed");
        fs::write(root.0.join("hl2/materials/correction/bad.raw"), b"nope").expect("write bad");
        let db = AssetDb::open(&root.0).expect("open temp content");
        assert!(matches!(
            db.color_correction_lut("materials/correction/bad.raw"),
            Err(AssetError::ColorCorrection(_))
        ));
    }
}
