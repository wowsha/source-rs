//! PNG encode/decode over RGBA8 [`Image`]s, plus magic-based image reading.
//!
//! Decision (see `crates/testkit/Cargo.toml`): PPM stays the golden storage
//! format; PNG exists so `xtask golden view` can emit portable side-by-side
//! and diff images a human can open anywhere. Encoding always writes 8-bit
//! RGBA. Decoding accepts any PNG the `png` crate can expand to 8-bit
//! samples (`EXPAND | STRIP_16`): palette, low-bit-depth grayscale, and
//! 16-bit images are normalized, then mapped to RGBA8 (grayscale replicated
//! into RGB; missing alpha becomes 255). Anything else is a typed error,
//! never a panic.

use std::fmt;
use std::io::Cursor;
use std::path::Path;

use crate::ppm::{Image, PpmError, parse_ppm};

/// PNG file signature.
pub const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Why a PNG encode/decode or unified image read failed.
#[derive(Debug)]
pub enum PngError {
    /// Filesystem failure while reading or writing.
    Io(std::io::Error),
    /// The `png` crate rejected the byte stream while decoding.
    Decoding(String),
    /// The `png` crate rejected the stream while encoding.
    Encoding(String),
    /// Decoded color type cannot be mapped to RGBA8 by this module.
    UnsupportedColorType(String),
    /// Decoded bit depth was not 8 after `EXPAND | STRIP_16`.
    UnsupportedBitDepth(u8),
    /// `width * height * 4` overflowed `usize`, or a decoded buffer disagrees.
    DimensionOverflow {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },
    /// RGBA8 buffer length does not match `width * height * 4`.
    LengthMismatch {
        /// Expected byte length.
        expected: usize,
        /// Byte length supplied.
        got: usize,
    },
    /// Unified-read failure from the PPM side (see [`read_image`]).
    Ppm(PpmError),
}

impl fmt::Display for PngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "io error: {err}"),
            Self::Decoding(msg) => write!(f, "PNG decode error: {msg}"),
            Self::Encoding(msg) => write!(f, "PNG encode error: {msg}"),
            Self::UnsupportedColorType(ct) => {
                write!(f, "unsupported PNG color type `{ct}` (cannot map to RGBA8)")
            }
            Self::UnsupportedBitDepth(depth) => {
                write!(f, "unsupported PNG bit depth {depth} (only 8-bit output)")
            }
            Self::DimensionOverflow { width, height } => {
                write!(f, "image dimensions {width}x{height} overflow usize")
            }
            Self::LengthMismatch { expected, got } => {
                write!(f, "expected {expected} RGBA bytes, got {got}")
            }
            Self::Ppm(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for PngError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Ppm(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for PngError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<PpmError> for PngError {
    fn from(err: PpmError) -> Self {
        match err {
            PpmError::Io(io) => Self::Io(io),
            other => Self::Ppm(other),
        }
    }
}

fn expected_len(width: u32, height: u32) -> Result<usize, PngError> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(PngError::DimensionOverflow { width, height })
}

/// Encode an RGBA8 image as PNG bytes (8-bit RGBA).
///
/// # Errors
///
/// [`PngError::DimensionOverflow`] / [`PngError::LengthMismatch`] if the
/// image dimensions and RGBA8 buffer disagree, [`PngError::Encoding`] if
/// the `png` crate rejects the stream.
pub fn encode_png(image: &Image) -> Result<Vec<u8>, PngError> {
    let expected = expected_len(image.width, image.height)?;
    if image.rgba8.len() != expected {
        return Err(PngError::LengthMismatch {
            expected,
            got: image.rgba8.len(),
        });
    }
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut encoder = png::Encoder::new(&mut cursor, image.width, image.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| PngError::Encoding(err.to_string()))?;
        writer
            .write_image_data(&image.rgba8)
            .map_err(|err| PngError::Encoding(err.to_string()))?;
        writer
            .finish()
            .map_err(|err| PngError::Encoding(err.to_string()))?;
    }
    Ok(cursor.into_inner())
}

/// Decode PNG bytes to an RGBA8 [`Image`]. See the module docs for the
/// normalization rules.
///
/// # Errors
///
/// [`PngError::Decoding`] for malformed PNG bytes,
/// [`PngError::UnsupportedColorType`] / [`PngError::UnsupportedBitDepth`]
/// for valid PNGs that cannot be mapped to 8-bit RGBA.
pub fn decode_png(bytes: &[u8]) -> Result<Image, PngError> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|err| PngError::Decoding(err.to_string()))?;
    let buf_size = reader.output_buffer_size().ok_or(PngError::Decoding(
        "decoded PNG buffer size overflows addressable memory".to_string(),
    ))?;
    let mut buf = vec![0u8; buf_size];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|err| PngError::Decoding(err.to_string()))?;
    if info.bit_depth != png::BitDepth::Eight {
        return Err(PngError::UnsupportedBitDepth(info.bit_depth as u8));
    }
    let pixels = (info.width as usize)
        .checked_mul(info.height as usize)
        .ok_or(PngError::DimensionOverflow {
            width: info.width,
            height: info.height,
        })?;
    let mut rgba8 =
        Vec::with_capacity(pixels.checked_mul(4).ok_or(PngError::DimensionOverflow {
            width: info.width,
            height: info.height,
        })?);
    match info.color_type {
        png::ColorType::Rgba => {
            rgba8.extend_from_slice(&buf[..buf_size]);
        }
        png::ColorType::Rgb => {
            for px in buf[..buf_size].chunks_exact(3) {
                rgba8.extend_from_slice(px);
                rgba8.push(255);
            }
        }
        png::ColorType::Grayscale => {
            for &gray in &buf[..buf_size] {
                rgba8.extend_from_slice(&[gray, gray, gray, 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for px in buf[..buf_size].chunks_exact(2) {
                rgba8.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        other => {
            return Err(PngError::UnsupportedColorType(format!("{other:?}")));
        }
    }
    if rgba8.len() != pixels * 4 {
        return Err(PngError::LengthMismatch {
            expected: pixels * 4,
            got: rgba8.len(),
        });
    }
    Ok(Image {
        width: info.width,
        height: info.height,
        rgba8,
    })
}

/// Read and decode a PNG file. See [`decode_png`].
///
/// # Errors
///
/// [`PngError::Io`] if the file cannot be read, plus every [`decode_png`] error.
pub fn read_png(path: &Path) -> Result<Image, PngError> {
    let bytes = std::fs::read(path)?;
    decode_png(&bytes)
}

/// Write an image as a PNG file. See [`encode_png`].
///
/// # Errors
///
/// [`PngError::Io`] if the file cannot be written, plus every [`encode_png`] error.
pub fn write_png(path: &Path, image: &Image) -> Result<(), PngError> {
    let bytes = encode_png(image)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// True when `bytes` starts with the PNG signature.
pub fn is_png(bytes: &[u8]) -> bool {
    bytes.starts_with(&PNG_SIGNATURE)
}

/// Read an image file by magic bytes: PNG when the PNG signature is present,
/// binary PPM (P6) otherwise. Extension is ignored, so `golden compare` and
/// `golden view` accept both golden storage (PPM) and exported views (PNG).
///
/// # Errors
///
/// [`PngError::Io`] for unreadable files; PPM failures surface as
/// [`PngError::Ppm`] (or [`PngError::Io`] for the read itself), PNG failures
/// as [`PngError::Decoding`] and friends.
pub fn read_image(path: &Path) -> Result<Image, PngError> {
    let bytes = std::fs::read(path)?;
    if is_png(&bytes) {
        decode_png(&bytes)
    } else {
        Ok(parse_ppm(&bytes)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn known_2x2() -> Image {
        Image {
            width: 2,
            height: 2,
            rgba8: vec![
                255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255, 10, 20, 30, 40,
            ],
        }
    }

    fn temp_png_path(tag: &str) -> std::path::PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let unique = format!(
            "testkit-png-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        );
        std::env::temp_dir().join(unique).with_extension("png")
    }

    #[test]
    fn encode_has_png_signature_and_round_trips() {
        let image = known_2x2();
        let bytes = encode_png(&image).expect("encodes");
        assert!(is_png(&bytes), "PNG signature present");
        assert!(bytes.starts_with(&PNG_SIGNATURE));
        let back = decode_png(&bytes).expect("decodes");
        assert_eq!(back, image, "RGBA round-trip is lossless (incl. alpha)");
    }

    #[test]
    fn write_and_read_png_file_round_trip() {
        let image = known_2x2();
        let via_bytes = encode_png(&image).expect("bytes");
        let decoded = decode_png(&via_bytes).expect("decode");
        assert_eq!(decoded, image);
        let path = temp_png_path("wrapper");
        write_png(&path, &image).expect("write_png");
        let back = read_png(&path).expect("read_png");
        let _ = std::fs::remove_file(&path);
        assert_eq!(back, image);
    }

    #[test]
    fn grayscale_png_decodes_to_replicated_rgba() {
        // Build a grayscale PNG directly with the png crate.
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut encoder = png::Encoder::new(&mut cursor, 2, 1);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("header");
            writer.write_image_data(&[7, 200]).expect("data");
            writer.finish().expect("finish");
        }
        let image = decode_png(&cursor.into_inner()).expect("grayscale decodes");
        assert_eq!(
            image,
            Image {
                width: 2,
                height: 1,
                rgba8: vec![7, 7, 7, 255, 200, 200, 200, 255],
            }
        );
    }

    #[test]
    fn rgb_png_decodes_with_alpha_255() {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut encoder = png::Encoder::new(&mut cursor, 1, 1);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("header");
            writer.write_image_data(&[1, 2, 3]).expect("data");
            writer.finish().expect("finish");
        }
        let image = decode_png(&cursor.into_inner()).expect("rgb decodes");
        assert_eq!(image.rgba8, vec![1, 2, 3, 255]);
    }

    #[test]
    fn garbage_and_truncated_png_error_without_panic() {
        assert!(decode_png(b"not a png at all").is_err());
        let bytes = encode_png(&known_2x2()).expect("encodes");
        let truncated = &bytes[..bytes.len() / 2];
        assert!(decode_png(truncated).is_err());
        assert!(decode_png(&[]).is_err());
    }

    #[test]
    fn encode_validates_length() {
        let bad = Image {
            width: 2,
            height: 2,
            rgba8: vec![0u8; 4],
        };
        let err = encode_png(&bad).expect_err("wrong length");
        assert!(
            matches!(
                err,
                PngError::LengthMismatch {
                    expected: 16,
                    got: 4
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn read_image_dispatches_on_magic_not_extension() {
        let image = known_2x2();
        let png_path = temp_png_path("dispatch-png");
        // Deliberately misleading .ppm extension on PNG bytes, and vice versa.
        let png_as_ppm = png_path.with_extension("ppm");
        write_png(&png_as_ppm, &image).expect("write png bytes");
        assert_eq!(read_image(&png_as_ppm).expect("png dispatch"), image);
        let _ = std::fs::remove_file(&png_as_ppm);

        let ppm_path = temp_png_path("dispatch-ppm");
        crate::ppm::write_ppm(&ppm_path, &image).expect("write ppm");
        let back = read_image(&ppm_path).expect("ppm dispatch");
        let _ = std::fs::remove_file(&ppm_path);
        // PPM drops alpha: first pixel alpha 128 reads back as 255.
        let mut expected = known_2x2();
        expected.rgba8[7] = 255;
        expected.rgba8[15] = 255;
        assert_eq!(back, expected);

        assert!(matches!(
            read_image(&temp_png_path("missing")),
            Err(PngError::Io(_))
        ));
    }
}
