//! Dependency-free golden-image comparison over raw RGBA8 buffers.
//!
//! No image codec lives here by design: callers decode PNGs (in `xtask` or a
//! test) into RGBA8 and compare bytes. The tolerance model matches
//! `docs/CRATE_MAP.md` §9.3 / `docs/RISKS.md` R-20: a small, documented
//! fraction of pixels may exceed a per-channel delta threshold, absorbing
//! driver/AA jitter instead of demanding bit-exact renders.

use std::fmt;

/// Aggregate difference between two same-sized RGBA8 images.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffStats {
    /// Mean absolute error across all channels of all pixels (0..=255 scale).
    pub mean_abs: f32,
    /// Percent of pixels (0..=100) with at least one channel's absolute
    /// delta strictly greater than the caller's threshold.
    pub pct_over: f32,
}

/// Why a golden comparison could not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoldenError {
    /// `width * height * 4` overflowed `usize`.
    DimensionOverflow {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },
    /// The two buffers have different lengths.
    LengthMismatch {
        /// Length of the first buffer, in bytes.
        a_len: usize,
        /// Length of the second buffer, in bytes.
        b_len: usize,
    },
    /// Buffer lengths agree with each other but not with `4 * width * height`.
    UnexpectedLength {
        /// Expected byte length, `4 * width * height`.
        expected: usize,
        /// Length of the first buffer, in bytes.
        a_len: usize,
        /// Length of the second buffer, in bytes.
        b_len: usize,
    },
}

impl fmt::Display for GoldenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionOverflow { width, height } => {
                write!(f, "image dimensions {width}x{height} overflow usize")
            }
            Self::LengthMismatch { a_len, b_len } => {
                write!(f, "buffer length mismatch: {a_len} vs {b_len} bytes")
            }
            Self::UnexpectedLength {
                expected,
                a_len,
                b_len,
            } => write!(
                f,
                "expected {expected} RGBA bytes for the given dimensions, got {a_len} and {b_len}"
            ),
        }
    }
}

impl std::error::Error for GoldenError {}

/// Compare two RGBA8 buffers of `width` × `height` pixels.
///
/// `mean_abs` is the mean absolute error per channel; `pct_over` is the
/// percent of pixels with any channel delta `> threshold` (strictly greater,
/// so a delta equal to `threshold` still passes). A zero-sized image compares
/// equal trivially (both stats 0).
///
/// # Errors
///
/// [`GoldenError::DimensionOverflow`] if `4 * width * height` overflows,
/// [`GoldenError::LengthMismatch`] if `a` and `b` differ in length, and
/// [`GoldenError::UnexpectedLength`] if their shared length is not exactly
/// `4 * width * height`.
///
/// # Examples
///
/// ```
/// use testkit::golden::compare_rgba;
///
/// let img = [10, 20, 30, 255];
/// let stats = compare_rgba(&img, &img, 1, 1, 8).expect("same size");
/// assert_eq!(stats.mean_abs, 0.0);
/// assert_eq!(stats.pct_over, 0.0);
/// ```
pub fn compare_rgba(
    a: &[u8],
    b: &[u8],
    width: u32,
    height: u32,
    threshold: u8,
) -> Result<DiffStats, GoldenError> {
    let expected_pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(GoldenError::DimensionOverflow { width, height })?;
    let expected_len = expected_pixel_count
        .checked_mul(4)
        .ok_or(GoldenError::DimensionOverflow { width, height })?;

    if a.len() != b.len() {
        return Err(GoldenError::LengthMismatch {
            a_len: a.len(),
            b_len: b.len(),
        });
    }
    if a.len() != expected_len {
        return Err(GoldenError::UnexpectedLength {
            expected: expected_len,
            a_len: a.len(),
            b_len: b.len(),
        });
    }
    if expected_pixel_count == 0 {
        return Ok(DiffStats {
            mean_abs: 0.0,
            pct_over: 0.0,
        });
    }

    // u64 sum cannot overflow for any buffer that fits in memory
    // (max 255 per byte; overflow would need > 2^56 bytes).
    let mut abs_sum: u64 = 0;
    let mut pixels_over: usize = 0;
    for pixel in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let (pa, pb) = pixel;
        let mut over = false;
        for channel in 0..4 {
            let delta = pa[channel].abs_diff(pb[channel]);
            abs_sum += u64::from(delta);
            over |= delta > threshold;
        }
        pixels_over += usize::from(over);
    }

    Ok(DiffStats {
        mean_abs: (abs_sum as f64 / expected_len as f64) as f32,
        pct_over: (pixels_over as f64 / expected_pixel_count as f64 * 100.0) as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_buffers_compare_to_zero() {
        let img: Vec<u8> = (0..16).collect();
        let stats = compare_rgba(&img, &img, 2, 2, 8).expect("same size");
        assert_eq!(
            stats,
            DiffStats {
                mean_abs: 0.0,
                pct_over: 0.0
            }
        );
    }

    #[test]
    fn one_channel_off_by_n() {
        // 2 pixels; one channel of one pixel differs by 10.
        let a = [100, 100, 100, 255, 100, 100, 100, 255];
        let mut b = a;
        b[0] = 110;

        // Mean over all 8 channels: 10 / 8 = 1.25. One of two pixels over a
        // threshold of 8: 50%.
        let stats = compare_rgba(&a, &b, 2, 1, 8).expect("same size");
        assert!((stats.mean_abs - 1.25).abs() < 1e-6, "{stats:?}");
        assert!((stats.pct_over - 50.0).abs() < 1e-6, "{stats:?}");

        // Delta == threshold is not "over" (strictly greater), but the mean
        // absolute error is unchanged.
        let stats = compare_rgba(&a, &b, 2, 1, 10).expect("same size");
        assert!((stats.mean_abs - 1.25).abs() < 1e-6, "{stats:?}");
        assert_eq!(stats.pct_over, 0.0);
    }

    #[test]
    fn all_channels_contribute_to_mean() {
        // 1 pixel, every channel off by 255: mean saturates at 255, 100% over.
        let stats = compare_rgba(&[0, 0, 0, 0], &[255, 255, 255, 255], 1, 1, 8).expect("same size");
        assert_eq!(stats.mean_abs, 255.0);
        assert_eq!(stats.pct_over, 100.0);
    }

    #[test]
    fn empty_image_is_trivially_equal() {
        let stats = compare_rgba(&[], &[], 0, 0, 8).expect("zero size");
        assert_eq!(
            stats,
            DiffStats {
                mean_abs: 0.0,
                pct_over: 0.0
            }
        );
    }

    #[test]
    fn mismatched_buffer_lengths_error() {
        let err = compare_rgba(&[0; 4], &[0; 8], 1, 1, 8).expect_err("length mismatch");
        assert_eq!(err, GoldenError::LengthMismatch { a_len: 4, b_len: 8 });
    }

    #[test]
    fn wrong_length_for_dimensions_errors() {
        // 2x2 RGBA needs 16 bytes; both buffers agree on 4.
        let err = compare_rgba(&[0; 4], &[0; 4], 2, 2, 8).expect_err("wrong length");
        assert_eq!(
            err,
            GoldenError::UnexpectedLength {
                expected: 16,
                a_len: 4,
                b_len: 4
            }
        );
    }

    #[test]
    fn overflowing_dimensions_error() {
        let err = compare_rgba(&[], &[], u32::MAX, u32::MAX, 8).expect_err("overflow");
        assert_eq!(
            err,
            GoldenError::DimensionOverflow {
                width: u32::MAX,
                height: u32::MAX
            }
        );
    }

    #[test]
    fn error_display_mentions_lengths() {
        let msg = GoldenError::LengthMismatch { a_len: 4, b_len: 8 }.to_string();
        assert!(msg.contains("4 vs 8"), "{msg}");
    }
}
