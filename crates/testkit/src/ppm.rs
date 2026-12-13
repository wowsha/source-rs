//! Binary PPM (P6) reading/writing over RGBA8 images.
//!
//! Format contract (stable, deliberately narrow):
//!
//! - Magic `P6` only (binary RGB). ASCII `P3`, grayscale `P5`/`P2`, and
//!   every other magic are errors.
//! - Header tokens are whitespace-separated; `#` comments run to end of
//!   line and may appear between header tokens. Exactly one whitespace
//!   byte (`\n`, `\r`, or `\r\n`) separates `maxval` from the payload.
//! - Only 8-bit samples: `maxval` must be exactly `255`, else
//!   [`PpmError::UnsupportedMaxval`].
//! - The payload must be exactly `width * height * 3` bytes (RGB): a
//!   shorter payload is [`PpmError::Truncated`], trailing bytes are
//!   [`PpmError::TrailingData`].
//! - In memory an [`Image`] is RGBA8; alpha is dropped on write and set
//!   to `255` on read (the `app --screenshot` writer does the same).
//!
//! The writer emits exactly the header `app` emits
//! (`P6\n<width> <height>\n255\n`), so golden files are byte-identical
//! to screenshot output.

use std::fmt;
use std::path::Path;

/// An RGBA8 image: tightly packed `width * height * 4` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Tightly packed RGBA8 pixels, alpha last.
    pub rgba8: Vec<u8>,
}

impl Image {
    /// Create an image, validating the RGBA8 buffer length.
    ///
    /// # Errors
    ///
    /// [`PpmError::DimensionOverflow`] if `width * height * 4` overflows
    /// `usize`, [`PpmError::LengthMismatch`] if `rgba8` has the wrong length.
    pub fn new(width: u32, height: u32, rgba8: Vec<u8>) -> Result<Self, PpmError> {
        let expected = rgba_len(width, height)?;
        if rgba8.len() != expected {
            return Err(PpmError::LengthMismatch {
                expected,
                got: rgba8.len(),
            });
        }
        Ok(Self {
            width,
            height,
            rgba8,
        })
    }

    /// Number of pixels (`width * height`).
    pub fn pixel_count(&self) -> u32 {
        self.width.saturating_mul(self.height)
    }
}

fn rgba_len(width: u32, height: u32) -> Result<usize, PpmError> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or(PpmError::DimensionOverflow { width, height })?;
    pixels
        .checked_mul(4)
        .ok_or(PpmError::DimensionOverflow { width, height })
}

fn rgb_len(width: u32, height: u32) -> Result<usize, PpmError> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or(PpmError::DimensionOverflow { width, height })?;
    pixels
        .checked_mul(3)
        .ok_or(PpmError::DimensionOverflow { width, height })
}

/// Why a PPM read/write/validation failed.
#[derive(Debug)]
pub enum PpmError {
    /// Filesystem failure while reading or writing.
    Io(std::io::Error),
    /// First header token was not `P6` (carries the token found).
    BadMagic(String),
    /// A header token was missing or not a valid unsigned number.
    InvalidHeader(String),
    /// `maxval` was not `255` (only 8-bit samples are supported;
    /// e.g. 16-bit `65535` files land here).
    UnsupportedMaxval(u32),
    /// Payload shorter than `width * height * 3` bytes.
    Truncated {
        /// Expected payload bytes.
        expected: usize,
        /// Payload bytes actually present.
        got: usize,
    },
    /// Extra bytes after the expected payload.
    TrailingData {
        /// Expected payload bytes.
        expected: usize,
        /// Payload bytes actually present.
        got: usize,
    },
    /// `width * height * <bytes-per-pixel>` overflowed `usize`.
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
}

impl fmt::Display for PpmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "io error: {err}"),
            Self::BadMagic(got) => write!(f, "expected P6 magic, got `{got}`"),
            Self::InvalidHeader(msg) => write!(f, "invalid PPM header: {msg}"),
            Self::UnsupportedMaxval(maxval) => {
                write!(f, "unsupported maxval {maxval} (only 255 is supported)")
            }
            Self::Truncated { expected, got } => {
                write!(
                    f,
                    "truncated PPM payload: expected {expected} bytes, got {got}"
                )
            }
            Self::TrailingData { expected, got } => {
                write!(
                    f,
                    "trailing PPM data: expected {expected} payload bytes, got {got}"
                )
            }
            Self::DimensionOverflow { width, height } => {
                write!(f, "image dimensions {width}x{height} overflow usize")
            }
            Self::LengthMismatch { expected, got } => {
                write!(f, "expected {expected} RGBA bytes, got {got}")
            }
        }
    }
}

impl std::error::Error for PpmError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for PpmError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

fn is_header_ws(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c)
}

/// Cursor over header bytes for token scanning.
struct Scanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Scanner<'a> {
    fn skip_ws_and_comments(&mut self) {
        loop {
            match self.bytes.get(self.pos) {
                Some(&b) if is_header_ws(b) => self.pos += 1,
                Some(b'#') => {
                    while let Some(&b) = self.bytes.get(self.pos) {
                        self.pos += 1;
                        if b == b'\n' {
                            break;
                        }
                    }
                }
                _ => return,
            }
        }
    }

    fn next_token(&mut self) -> Option<&'a [u8]> {
        self.skip_ws_and_comments();
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if is_header_ws(b) || b == b'#' {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            None
        } else {
            Some(&self.bytes[start..self.pos])
        }
    }

    /// Consume the single whitespace byte separating `maxval` from the
    /// payload. `\r\n` counts as one separator. Returns the payload start.
    fn consume_separator(&mut self, what: &str) -> Result<usize, PpmError> {
        match self.bytes.get(self.pos) {
            Some(b'\r') => {
                self.pos += 1;
                if self.bytes.get(self.pos) == Some(&b'\n') {
                    self.pos += 1;
                }
                Ok(self.pos)
            }
            Some(&b) if is_header_ws(b) => {
                self.pos += 1;
                Ok(self.pos)
            }
            Some(_) => Err(PpmError::InvalidHeader(format!(
                "expected whitespace after {what}"
            ))),
            None => Err(PpmError::InvalidHeader(format!(
                "unexpected end of file after {what}"
            ))),
        }
    }
}

fn parse_u32_token(token: &[u8], what: &str) -> Result<u32, PpmError> {
    let text = std::str::from_utf8(token)
        .map_err(|_| PpmError::InvalidHeader(format!("{what} is not valid UTF-8")))?;
    text.parse::<u32>()
        .map_err(|_| PpmError::InvalidHeader(format!("{what} `{text}` is not a number")))
}

fn header_number(scanner: &mut Scanner<'_>, what: &str) -> Result<u32, PpmError> {
    let token = scanner
        .next_token()
        .ok_or_else(|| PpmError::InvalidHeader(format!("missing {what}")))?;
    parse_u32_token(token, what)
}

/// Parse a binary PPM (P6) from memory. See the module docs for the
/// exact contract.
///
/// # Errors
///
/// [`PpmError::BadMagic`] for a non-`P6` magic,
/// [`PpmError::UnsupportedMaxval`] for `maxval != 255`,
/// [`PpmError::Truncated`] / [`PpmError::TrailingData`] for payloads of
/// the wrong length, and [`PpmError::InvalidHeader`] /
/// [`PpmError::DimensionOverflow`] for malformed dimensions.
pub fn parse_ppm(bytes: &[u8]) -> Result<Image, PpmError> {
    let mut scanner = Scanner { bytes, pos: 0 };
    let magic = scanner.next_token().unwrap_or_default();
    if magic != b"P6" {
        return Err(PpmError::BadMagic(
            String::from_utf8_lossy(magic).into_owned(),
        ));
    }
    let width = header_number(&mut scanner, "width")?;
    let height = header_number(&mut scanner, "height")?;
    let maxval = header_number(&mut scanner, "maxval")?;
    if maxval != 255 {
        return Err(PpmError::UnsupportedMaxval(maxval));
    }
    let payload_start = scanner.consume_separator("maxval")?;
    let expected = rgb_len(width, height)?;
    let payload = &bytes[payload_start..];
    if payload.len() < expected {
        return Err(PpmError::Truncated {
            expected,
            got: payload.len(),
        });
    }
    if payload.len() > expected {
        return Err(PpmError::TrailingData {
            expected,
            got: payload.len(),
        });
    }

    let mut rgba8 = Vec::with_capacity(expected / 3 * 4);
    for px in payload.chunks_exact(3) {
        rgba8.extend_from_slice(px);
        rgba8.push(255);
    }
    Ok(Image {
        width,
        height,
        rgba8,
    })
}

/// Read and parse a binary PPM (P6) file. See [`parse_ppm`].
///
/// # Errors
///
/// [`PpmError::Io`] if the file cannot be read, plus every
/// [`parse_ppm`] error.
pub fn read_ppm(path: &Path) -> Result<Image, PpmError> {
    let bytes = std::fs::read(path)?;
    parse_ppm(&bytes)
}

/// Encode an image as binary PPM bytes (header `P6\n<W> <H>\n255\n`,
/// alpha dropped), byte-identical to `app --screenshot` output.
///
/// # Errors
///
/// [`PpmError::DimensionOverflow`] / [`PpmError::LengthMismatch`] if the
/// image dimensions and RGBA8 buffer disagree.
pub fn encode_ppm(image: &Image) -> Result<Vec<u8>, PpmError> {
    let expected = rgba_len(image.width, image.height)?;
    if image.rgba8.len() != expected {
        return Err(PpmError::LengthMismatch {
            expected,
            got: image.rgba8.len(),
        });
    }
    let header = format!("P6\n{} {}\n255\n", image.width, image.height);
    let mut out = Vec::with_capacity(header.len() + expected / 4 * 3);
    out.extend_from_slice(header.as_bytes());
    for px in image.rgba8.chunks_exact(4) {
        out.extend_from_slice(&px[..3]);
    }
    Ok(out)
}

/// Write an image as a binary PPM (P6) file. See [`encode_ppm`].
///
/// # Errors
///
/// [`PpmError::Io`] if the file cannot be written, plus every
/// [`encode_ppm`] error.
pub fn write_ppm(path: &Path, image: &Image) -> Result<(), PpmError> {
    let bytes = encode_ppm(image)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// 3x1 known image: red, green, blue (alpha 255).
    fn known_3x1() -> Image {
        Image {
            width: 3,
            height: 1,
            rgba8: vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255],
        }
    }

    fn known_3x1_bytes() -> Vec<u8> {
        let mut bytes = b"P6\n3 1\n255\n".to_vec();
        bytes.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255]);
        bytes
    }

    fn temp_ppm_path(tag: &str) -> std::path::PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let unique = format!(
            "testkit-ppm-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        );
        std::env::temp_dir().join(unique).with_extension("ppm")
    }

    #[test]
    fn parse_known_3x1_image() {
        let image = parse_ppm(&known_3x1_bytes()).expect("known 3x1 parses");
        assert_eq!(image, known_3x1());
    }

    #[test]
    fn encode_known_3x1_matches_app_bytes() {
        assert_eq!(
            encode_ppm(&known_3x1()).expect("encodes"),
            known_3x1_bytes(),
            "writer must match the app --screenshot byte layout"
        );
    }

    #[test]
    fn file_round_trip_preserves_rgb_and_sets_alpha_255() {
        let path = temp_ppm_path("roundtrip");
        // Non-255 alpha is dropped on write and read back as 255.
        let mut image = known_3x1();
        image.rgba8[3] = 7;
        image.rgba8[7] = 128;
        write_ppm(&path, &image).expect("write_ppm");
        let back = read_ppm(&path).expect("read_ppm");
        let _ = std::fs::remove_file(&path);
        assert_eq!(back, known_3x1());
    }

    #[test]
    fn comments_and_crlf_header_parse() {
        let mut bytes = b"P6\r\n# a comment\r\n3 1 # trailing\r\n255\n".to_vec();
        bytes.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255]);
        assert_eq!(parse_ppm(&bytes).expect("comment header"), known_3x1());
    }

    #[test]
    fn bad_magic_errors() {
        for bytes in [
            b"P3\n1 1\n255\n\x00\x00\x00".as_slice(),
            b"P5\n1 1\n255\n\x00".as_slice(),
            b"XX\n1 1\n255\n".as_slice(),
            b"".as_slice(),
        ] {
            let err = parse_ppm(bytes).expect_err("bad magic must error");
            assert!(
                matches!(err, PpmError::BadMagic(_)),
                "expected BadMagic, got {err:?} for {bytes:?}"
            );
        }
    }

    #[test]
    fn maxval_65535_errors_as_unsupported() {
        let mut bytes = b"P6\n1 1\n65535\n".to_vec();
        bytes.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        let err = parse_ppm(&bytes).expect_err("16-bit maxval must error");
        assert_eq!(
            err.to_string(),
            "unsupported maxval 65535 (only 255 is supported)"
        );
        assert!(matches!(err, PpmError::UnsupportedMaxval(65535)), "{err:?}");

        let mut bytes = b"P6\n1 1\n254\n".to_vec();
        bytes.extend_from_slice(&[0, 0, 0]);
        assert!(matches!(
            parse_ppm(&bytes),
            Err(PpmError::UnsupportedMaxval(254))
        ));
    }

    #[test]
    fn truncated_payload_errors() {
        // 3x1 needs 9 payload bytes; only 3 present.
        let mut bytes = b"P6\n3 1\n255\n".to_vec();
        bytes.extend_from_slice(&[255, 0, 0]);
        let err = parse_ppm(&bytes).expect_err("truncated payload must error");
        assert!(
            matches!(
                err,
                PpmError::Truncated {
                    expected: 9,
                    got: 3
                }
            ),
            "{err:?}"
        );
        // Header truncated before maxval separator.
        assert!(parse_ppm(b"P6\n3 1\n255").is_err());
        // Missing height token.
        assert!(parse_ppm(b"P6\n3\n").is_err());
    }

    #[test]
    fn trailing_data_and_bad_numbers_error() {
        let mut bytes = known_3x1_bytes();
        bytes.push(0);
        assert!(matches!(
            parse_ppm(&bytes),
            Err(PpmError::TrailingData {
                expected: 9,
                got: 10
            })
        ));
        assert!(parse_ppm(b"P6\nthree 1\n255\n\x00\x00\x00").is_err());
        assert!(parse_ppm(b"P6\n-1 1\n255\n").is_err());
    }

    #[test]
    fn overflowing_dimensions_error_without_panic() {
        let err = parse_ppm(b"P6\n4294967295 4294967295\n255\n").expect_err("overflow");
        assert!(matches!(err, PpmError::DimensionOverflow { .. }), "{err:?}");
    }

    #[test]
    fn image_new_and_encode_validate_lengths() {
        assert!(Image::new(2, 2, vec![0u8; 16]).is_ok());
        let err = Image::new(2, 2, vec![0u8; 15]).expect_err("wrong length");
        assert!(
            matches!(
                err,
                PpmError::LengthMismatch {
                    expected: 16,
                    got: 15
                }
            ),
            "{err:?}"
        );
        let bad = Image {
            width: 2,
            height: 2,
            rgba8: vec![0u8; 4],
        };
        assert!(encode_ppm(&bad).is_err());
        assert!(write_ppm(&temp_ppm_path("badlen"), &bad).is_err());
    }

    #[test]
    fn missing_file_is_io_error_not_panic() {
        let path = temp_ppm_path("definitely-missing");
        let err = read_ppm(&path).expect_err("missing file must error");
        assert!(matches!(err, PpmError::Io(_)), "{err:?}");
    }
}
