//! Dependency-free golden-image comparison over raw RGBA8 buffers.
//!
//! No image codec lives here by design: callers decode PNGs (in `xtask` or a
//! test) into RGBA8 and compare bytes. The tolerance model matches
//! `docs/CRATE_MAP.md` §9.3 / `docs/RISKS.md` R-20: a small, documented
//! fraction of pixels may exceed a per-channel delta threshold, absorbing
//! driver/AA jitter instead of demanding bit-exact renders.

use std::fmt;

use crate::ppm::Image;

/// Aggregate difference between two same-sized RGBA8 images.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffStats {
    /// Mean absolute error across all channels of all pixels (0..=255 scale).
    pub mean_abs: f32,
    /// Percent of pixels (0..=100) with at least one channel's absolute
    /// delta strictly greater than the caller's threshold.
    pub pct_over: f32,
}

impl DiffStats {
    /// Pass/fail against the two golden limits (both inclusive):
    /// `pct_over <= max_pct_over` and `mean_abs <= max_mean_abs`.
    /// Non-finite stats or limits never pass.
    pub fn passes(self, max_pct_over: f32, max_mean_abs: f32) -> bool {
        self.pct_over.is_finite()
            && self.mean_abs.is_finite()
            && self.pct_over <= max_pct_over
            && self.mean_abs <= max_mean_abs
    }

    /// Stable multi-line report for one comparison:
    ///
    /// ```text
    /// threshold: 8
    /// mean_abs_error: 1.250
    /// percent_over_threshold: 50.00%
    /// max_mean_abs: 4.000
    /// max_pct_over: 2.00%
    /// result: FAIL
    /// ```
    ///
    /// (ends with a newline; `result` is `PASS` iff
    /// [`DiffStats::passes`] with the same limits).
    pub fn report(self, threshold: u8, max_pct_over: f32, max_mean_abs: f32) -> String {
        format!(
            "threshold: {threshold}\nmean_abs_error: {:.3}\npercent_over_threshold: {:.2}%\nmax_mean_abs: {:.3}\nmax_pct_over: {:.2}%\nresult: {}\n",
            self.mean_abs,
            self.pct_over,
            max_mean_abs,
            max_pct_over,
            if self.passes(max_pct_over, max_mean_abs) {
                "PASS"
            } else {
                "FAIL"
            },
        )
    }
}

/// Free-function form of [`DiffStats::passes`], for callers that hold a
/// `&DiffStats` from [`compare_images`]/[`compare_rgba`].
pub fn passes(stats: &DiffStats, max_pct_over: f32, max_mean_abs: f32) -> bool {
    (*stats).passes(max_pct_over, max_mean_abs)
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
    /// The two images have different dimensions.
    DimensionMismatch {
        /// Width of the first image.
        a_width: u32,
        /// Height of the first image.
        a_height: u32,
        /// Width of the second image.
        b_width: u32,
        /// Height of the second image.
        b_height: u32,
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
            Self::DimensionMismatch {
                a_width,
                a_height,
                b_width,
                b_height,
            } => write!(
                f,
                "image dimension mismatch: {a_width}x{a_height} vs {b_width}x{b_height}"
            ),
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

/// Compare two [`Image`]s (PPM-decoded RGBA8) via [`compare_rgba`].
///
/// # Errors
///
/// [`GoldenError::DimensionMismatch`] if the dimensions differ; otherwise
/// any [`compare_rgba`] error (an [`Image`] built by value instead of
/// [`Image::new`](crate::ppm::Image::new) could carry a wrong-length buffer).
pub fn compare_images(a: &Image, b: &Image, threshold: u8) -> Result<DiffStats, GoldenError> {
    if a.width != b.width || a.height != b.height {
        return Err(GoldenError::DimensionMismatch {
            a_width: a.width,
            a_height: a.height,
            b_width: b.width,
            b_height: b.height,
        });
    }
    compare_rgba(&a.rgba8, &b.rgba8, a.width, a.height, threshold)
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

    fn image(width: u32, height: u32, rgba8: Vec<u8>) -> Image {
        Image {
            width,
            height,
            rgba8,
        }
    }

    #[test]
    fn identical_images_compare_to_zero_and_pass() {
        let a = image(2, 1, vec![10, 20, 30, 255, 200, 210, 220, 255]);
        let stats = compare_images(&a, &a, 8).expect("same size");
        assert_eq!(
            stats,
            DiffStats {
                mean_abs: 0.0,
                pct_over: 0.0
            }
        );
        assert!(stats.passes(0.0, 0.0));
        assert!(passes(&stats, 2.0, 4.0));
        let report = stats.report(8, 2.0, 4.0);
        assert!(report.contains("result: PASS"), "{report}");
        assert!(report.contains("mean_abs_error: 0.000"), "{report}");
        assert!(report.contains("percent_over_threshold: 0.00%"), "{report}");
    }

    #[test]
    fn one_pixel_change_stats_and_limits() {
        // 2 pixels; second pixel's red channel off by 10 (alpha equal).
        let a = image(2, 1, vec![100, 100, 100, 255, 100, 100, 100, 255]);
        let mut b = a.clone();
        b.rgba8[4] = 110;
        let stats = compare_images(&a, &b, 8).expect("same size");
        // Mean over 8 channels: 10/8 = 1.25; 1 of 2 pixels over: 50%.
        assert!((stats.mean_abs - 1.25).abs() < 1e-6, "{stats:?}");
        assert!((stats.pct_over - 50.0).abs() < 1e-6, "{stats:?}");
        // Fails the usual limits on pct_over but not the loosened ones;
        // boundary values are inclusive (pass).
        assert!(!stats.passes(2.0, 4.0));
        assert!(stats.passes(50.0, 1.25));
        assert!(!passes(&stats, 50.0, 1.24));
        let report = stats.report(8, 50.0, 1.25);
        assert!(report.contains("threshold: 8"), "{report}");
        assert!(report.contains("mean_abs_error: 1.250"), "{report}");
        assert!(
            report.contains("percent_over_threshold: 50.00%"),
            "{report}"
        );
        assert!(report.contains("result: PASS"), "{report}");
        assert!(stats.report(8, 2.0, 4.0).contains("result: FAIL"));
    }

    #[test]
    fn dimension_mismatch_errors() {
        let a = image(2, 1, vec![0u8; 8]);
        let b = image(1, 2, vec![0u8; 8]);
        let err = compare_images(&a, &b, 8).expect_err("dimension mismatch");
        assert_eq!(
            err,
            GoldenError::DimensionMismatch {
                a_width: 2,
                a_height: 1,
                b_width: 1,
                b_height: 2,
            }
        );
        assert!(err.to_string().contains("2x1 vs 1x2"), "{err}");
    }
}
