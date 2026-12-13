//! Golden-image comparison over raw RGBA8 buffers: full-image stats,
//! per-region stats (`--rect`), a ×4 amplified diff heatmap, and row/column
//! error profiles. Codecs live in [`crate::ppm`] (storage) and
//! [`crate::png`] (view/export); this module only compares decoded pixels.
//! The tolerance model matches `docs/CRATE_MAP.md` §9.3 /
//! `docs/RISKS.md` R-20: a small, documented fraction of pixels may exceed
//! a per-channel delta threshold, absorbing driver/AA jitter instead of
//! demanding bit-exact renders.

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
    /// A region rectangle is empty (`width == 0` or `height == 0`).
    EmptyRect {
        /// Rectangle width in pixels.
        width: u32,
        /// Rectangle height in pixels.
        height: u32,
    },
    /// A region rectangle extends outside the image.
    RectOutOfBounds {
        /// Rectangle origin and size.
        rect: Rect,
        /// Image width in pixels.
        image_width: u32,
        /// Image height in pixels.
        image_height: u32,
    },
}

/// A rectangular pixel region (`x,y,width,height`), used for per-region
/// metrics such as “sky” vs “props” (`xtask golden compare --rect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    /// Left edge in pixels (0-based).
    pub x: u32,
    /// Top edge in pixels (0-based).
    pub y: u32,
    /// Width in pixels (must be > 0).
    pub width: u32,
    /// Height in pixels (must be > 0).
    pub height: u32,
}

impl Rect {
    /// Construct a rect, rejecting empty rectangles.
    ///
    /// # Errors
    ///
    /// [`GoldenError::EmptyRect`] if `width == 0` or `height == 0`.
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> Result<Self, GoldenError> {
        if width == 0 || height == 0 {
            return Err(GoldenError::EmptyRect { width, height });
        }
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }

    /// Exclusive right edge (`x + width`), `None` on `u32` overflow.
    pub fn end_x(self) -> Option<u32> {
        self.x.checked_add(self.width)
    }

    /// Exclusive bottom edge (`y + height`), `None` on `u32` overflow.
    pub fn end_y(self) -> Option<u32> {
        self.y.checked_add(self.height)
    }

    /// Number of pixels in the rect.
    pub fn pixel_count(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// Parse `x,y,w,h` (whitespace around components allowed).
    ///
    /// # Errors
    ///
    /// [`RectParseError`] for the wrong component count, non-numeric or
    /// negative components, a zero width/height, or `x + width` /
    /// `y + height` overflowing `u32`.
    pub fn parse(text: &str) -> Result<Self, RectParseError> {
        let fail = |message: String| RectParseError {
            input: text.to_string(),
            message,
        };
        let parts: Vec<&str> = text.split(',').collect();
        if parts.len() != 4 {
            return Err(fail(format!(
                "expected 4 comma-separated values `x,y,w,h`, got {}",
                parts.len()
            )));
        }
        let mut values = [0u32; 4];
        for (index, part) in parts.iter().enumerate() {
            let part = part.trim();
            values[index] = part
                .parse::<u32>()
                .map_err(|_| fail(format!("component {part:?} is not a non-negative integer")))?;
        }
        let (x, y, width, height) = (values[0], values[1], values[2], values[3]);
        if width == 0 || height == 0 {
            return Err(fail(format!(
                "width and height must be > 0, got {width}x{height}"
            )));
        }
        if x.checked_add(width).is_none() || y.checked_add(height).is_none() {
            return Err(fail(format!(
                "rect {x},{y},{width},{height} overflows u32 coordinates"
            )));
        }
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }
}

impl fmt::Display for Rect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{},{},{},{}", self.x, self.y, self.width, self.height)
    }
}

/// Why a `--rect x,y,w,h` argument could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RectParseError {
    /// The argument as supplied.
    pub input: String,
    /// Human-readable description (without the input prefix).
    pub message: String,
}

impl fmt::Display for RectParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid rect `{}`: {}", self.input, self.message)
    }
}

impl std::error::Error for RectParseError {}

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
            Self::EmptyRect { width, height } => {
                write!(
                    f,
                    "rect {width}x{height} is empty (width/height must be > 0)"
                )
            }
            Self::RectOutOfBounds {
                rect,
                image_width,
                image_height,
            } => write!(
                f,
                "rect {rect} is outside image {image_width}x{image_height}"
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

/// Validate that two images share dimensions and expected RGBA lengths.
fn validate_pair(a: &Image, b: &Image) -> Result<(), GoldenError> {
    if a.width != b.width || a.height != b.height {
        return Err(GoldenError::DimensionMismatch {
            a_width: a.width,
            a_height: a.height,
            b_width: b.width,
            b_height: b.height,
        });
    }
    // Reuse compare_rgba's length validation without caring about stats.
    compare_rgba(&a.rgba8, &b.rgba8, a.width, a.height, 0)?;
    Ok(())
}

/// Compare only the `rect` region of two images.
///
/// `mean_abs` is the mean absolute error per channel over the region's
/// pixels (all four channels, like [`compare_rgba`]); `pct_over` is the
/// percent of the region's pixels with any channel delta `> threshold`.
/// This is how “sky looks right” is judged separately from “props look
/// right”: pass one rect per region and compare the [`DiffStats`]s.
///
/// # Errors
///
/// [`GoldenError::DimensionMismatch`] if the images differ,
/// [`GoldenError::EmptyRect`] for a zero-size rect,
/// [`GoldenError::RectOutOfBounds`] if the rect leaves the image, plus the
/// [`compare_rgba`] length errors.
pub fn compare_region(
    a: &Image,
    b: &Image,
    rect: Rect,
    threshold: u8,
) -> Result<DiffStats, GoldenError> {
    validate_pair(a, b)?;
    if rect.width == 0 || rect.height == 0 {
        return Err(GoldenError::EmptyRect {
            width: rect.width,
            height: rect.height,
        });
    }
    let (end_x, end_y) = match (rect.end_x(), rect.end_y()) {
        (Some(end_x), Some(end_y)) => (end_x, end_y),
        _ => {
            return Err(GoldenError::RectOutOfBounds {
                rect,
                image_width: a.width,
                image_height: a.height,
            });
        }
    };
    if end_x > a.width || end_y > a.height {
        return Err(GoldenError::RectOutOfBounds {
            rect,
            image_width: a.width,
            image_height: a.height,
        });
    }
    let stride = a.width as usize * 4;
    let mut abs_sum: u64 = 0;
    let mut pixels_over: usize = 0;
    for y in rect.y..end_y {
        let row = y as usize * stride;
        for x in rect.x..end_x {
            let at = row + x as usize * 4;
            let mut over = false;
            for channel in 0..4 {
                let delta = a.rgba8[at + channel].abs_diff(b.rgba8[at + channel]);
                abs_sum += u64::from(delta);
                over |= delta > threshold;
            }
            pixels_over += usize::from(over);
        }
    }
    let pixels = rect.pixel_count();
    Ok(DiffStats {
        mean_abs: (abs_sum as f64 / (pixels * 4) as f64) as f32,
        pct_over: (pixels_over as f64 / pixels as f64 * 100.0) as f32,
    })
}

/// Amplification applied by [`diff_heatmap`].
pub const HEATMAP_AMPLIFICATION: u32 = 4;

fn amplified(delta: u8) -> u8 {
    (u32::from(delta) * HEATMAP_AMPLIFICATION).min(255) as u8
}

/// Build the ×4 amplified diff heatmap of two same-sized images.
///
/// Per pixel, with `dr/dg/db` the absolute R/G/B deltas and
/// `m = max(dr, dg, db)`: output is `(4·m, 4·dg, 4·db, 255)`, each channel
/// saturating at 255. Red emphasis: the strongest channel always drives
/// the red channel, so *any* difference is visible in red; identical
/// pixels are black `(0, 0, 0)`. Alpha is ignored (PPM goldens carry no
/// alpha; PNG inputs are compared on RGB by design here).
///
/// # Errors
///
/// [`GoldenError::DimensionMismatch`] if the images differ, plus the
/// [`compare_rgba`] length errors.
pub fn diff_heatmap(a: &Image, b: &Image) -> Result<Image, GoldenError> {
    validate_pair(a, b)?;
    let mut rgba8 = Vec::with_capacity(a.rgba8.len());
    for (pa, pb) in a.rgba8.chunks_exact(4).zip(b.rgba8.chunks_exact(4)) {
        let dr = pa[0].abs_diff(pb[0]);
        let dg = pa[1].abs_diff(pb[1]);
        let db = pa[2].abs_diff(pb[2]);
        let strongest = dr.max(dg).max(db);
        rgba8.extend_from_slice(&[amplified(strongest), amplified(dg), amplified(db), 255]);
    }
    Ok(Image {
        width: a.width,
        height: a.height,
        rgba8,
    })
}

/// Per-row mean absolute error (all channels), one entry per row.
///
/// # Errors
///
/// Same validation as [`diff_heatmap`].
pub fn row_profiles(a: &Image, b: &Image) -> Result<Vec<f32>, GoldenError> {
    validate_pair(a, b)?;
    let width = a.width as usize;
    let mut profiles = vec![0f32; a.height as usize];
    if width == 0 {
        return Ok(profiles);
    }
    let stride = width * 4;
    for (y, profile) in profiles.iter_mut().enumerate() {
        let row = y * stride;
        let mut sum: u64 = 0;
        for channel in 0..stride {
            sum += u64::from(a.rgba8[row + channel].abs_diff(b.rgba8[row + channel]));
        }
        *profile = (sum as f64 / stride as f64) as f32;
    }
    Ok(profiles)
}

/// Per-column mean absolute error (all channels), one entry per column.
///
/// # Errors
///
/// Same validation as [`diff_heatmap`].
pub fn column_profiles(a: &Image, b: &Image) -> Result<Vec<f32>, GoldenError> {
    validate_pair(a, b)?;
    let height = a.height as usize;
    let mut profiles = vec![0f32; a.width as usize];
    if height == 0 {
        return Ok(profiles);
    }
    let stride = a.width as usize * 4;
    for (x, profile) in profiles.iter_mut().enumerate() {
        let mut sum: u64 = 0;
        for y in 0..height {
            let at = y * stride + x * 4;
            for channel in 0..4 {
                sum += u64::from(a.rgba8[at + channel].abs_diff(b.rgba8[at + channel]));
            }
        }
        *profile = (sum as f64 / (height * 4) as f64) as f32;
    }
    Ok(profiles)
}

fn worst_of(profiles: &[f32], limit: usize) -> Vec<(u32, f32)> {
    let mut ranked: Vec<(u32, f32)> = profiles
        .iter()
        .enumerate()
        .map(|(index, &mean)| (index as u32, mean))
        .collect();
    ranked.sort_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.0.cmp(&right.0))
    });
    ranked.truncate(limit);
    ranked
}

/// The `limit` worst rows by mean absolute error, worst first
/// (ties broken by ascending row index).
///
/// # Errors
///
/// Same validation as [`diff_heatmap`].
pub fn worst_rows(a: &Image, b: &Image, limit: usize) -> Result<Vec<(u32, f32)>, GoldenError> {
    Ok(worst_of(&row_profiles(a, b)?, limit))
}

/// The `limit` worst columns by mean absolute error, worst first
/// (ties broken by ascending column index).
///
/// # Errors
///
/// Same validation as [`diff_heatmap`].
pub fn worst_columns(a: &Image, b: &Image, limit: usize) -> Result<Vec<(u32, f32)>, GoldenError> {
    Ok(worst_of(&column_profiles(a, b)?, limit))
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

    // ---------- heatmap ----------

    #[test]
    fn heatmap_identical_is_black() {
        let a = image(2, 1, vec![10, 20, 30, 255, 200, 210, 220, 255]);
        let heat = diff_heatmap(&a, &a).expect("heatmap");
        assert_eq!(heat.rgba8, vec![0, 0, 0, 255, 0, 0, 0, 255]);
    }

    #[test]
    fn heatmap_amplifies_x4_with_red_emphasis() {
        // Pixel 0: every channel off by 10 -> (40,40,40).
        // Pixel 1: only green off by 10 -> red driven by max: (40,40,0).
        // Pixel 2: only red off by 100 -> saturates: (255,0,0).
        // Pixel 3: only blue off by 5 -> (20,0,20).
        let a = image(
            4,
            1,
            vec![10, 20, 30, 255, 0, 0, 0, 255, 0, 0, 0, 255, 50, 50, 50, 255],
        );
        let b = image(
            4,
            1,
            vec![
                20, 10, 20, 255, 0, 10, 0, 255, 100, 0, 0, 255, 50, 50, 55, 255,
            ],
        );
        let heat = diff_heatmap(&a, &b).expect("heatmap");
        assert_eq!(
            heat.rgba8,
            vec![
                40, 40, 40, 255, 40, 40, 0, 255, 255, 0, 0, 255, 20, 0, 20, 255,
            ]
        );
        assert_eq!(HEATMAP_AMPLIFICATION, 4);
    }

    #[test]
    fn heatmap_dimension_mismatch_errors() {
        let a = image(2, 1, vec![0u8; 8]);
        let b = image(1, 1, vec![0u8; 4]);
        assert!(diff_heatmap(&a, &b).is_err());
        assert!(row_profiles(&a, &b).is_err());
        assert!(worst_columns(&a, &b, 10).is_err());
    }

    // ---------- regions ----------

    /// 4x2: `b` differs from `a` only in the right half (red +10).
    fn region_pair() -> (Image, Image) {
        let a = image(4, 2, [100, 100, 100, 255].repeat(8));
        let mut b = a.clone();
        for y in 0..2 {
            for x in 2..4 {
                b.rgba8[(y * 4 + x) * 4] = 110;
            }
        }
        (a, b)
    }

    #[test]
    fn region_metrics_isolate_the_changed_half() {
        let (a, b) = region_pair();
        let left = Rect::parse("0,0,2,2").expect("left rect");
        let right = Rect::parse("2,0,2,2").expect("right rect");
        let left_stats = compare_region(&a, &b, left, 8).expect("left region");
        assert_eq!(left_stats.mean_abs, 0.0);
        assert_eq!(left_stats.pct_over, 0.0);
        // Right: 4 pixels, one channel off by 10: mean 40/(4*4)=2.5, 100% over.
        let right_stats = compare_region(&a, &b, right, 8).expect("right region");
        assert!((right_stats.mean_abs - 2.5).abs() < 1e-6, "{right_stats:?}");
        assert_eq!(right_stats.pct_over, 100.0);
        // Full-image stats blend both halves (sanity: region is not full).
        let full = compare_images(&a, &b, 8).expect("full");
        assert!((full.mean_abs - 1.25).abs() < 1e-6, "{full:?}");
        assert!((full.pct_over - 50.0).abs() < 1e-6, "{full:?}");
    }

    #[test]
    fn region_out_of_bounds_and_empty_error() {
        let (a, b) = region_pair();
        let wide = Rect::parse("3,0,2,2").expect("parses, out of bounds vs image");
        let err = compare_region(&a, &b, wide, 8).expect_err("out of bounds");
        assert!(
            matches!(err, GoldenError::RectOutOfBounds { .. }),
            "{err:?}"
        );
        assert!(err.to_string().contains("outside image 4x2"), "{err}");

        let empty = Rect {
            x: 0,
            y: 0,
            width: 0,
            height: 2,
        };
        assert!(matches!(
            compare_region(&a, &b, empty, 8),
            Err(GoldenError::EmptyRect { .. })
        ));
        assert!(matches!(
            Rect::new(0, 0, 0, 1),
            Err(GoldenError::EmptyRect { .. })
        ));
    }

    #[test]
    fn rect_parse_accepts_and_rejects() {
        assert_eq!(
            Rect::parse("0,0,800,200").expect("plain"),
            Rect {
                x: 0,
                y: 0,
                width: 800,
                height: 200
            }
        );
        assert_eq!(
            Rect::parse(" 1 , 2 , 3 , 4 ").expect("spaces"),
            Rect {
                x: 1,
                y: 2,
                width: 3,
                height: 4
            }
        );
        assert_eq!(
            Rect::parse("1,2,3,4").expect("display").to_string(),
            "1,2,3,4"
        );
        for bad in [
            "1,2,3",
            "1,2,3,4,5",
            "-1,0,3,4",
            "a,b,c,d",
            "0,0,0,4",
            "0,0,4,0",
            "4294967295,0,2,1",
            "",
            "1,2,,4",
        ] {
            let err = Rect::parse(bad).expect_err("must reject");
            assert!(err.to_string().contains("invalid rect"), "{bad}: {err}");
            assert_eq!(err.input, bad);
        }
    }

    // ---------- row/column profiles ----------

    #[test]
    fn row_and_column_profiles_and_worst_ranking() {
        let (a, b) = region_pair();
        // Rows: each row has 2 changed pixels: 20/(4*4) = 1.25; tie -> index order.
        let rows = row_profiles(&a, &b).expect("rows");
        assert_eq!(rows.len(), 2);
        assert!(
            (rows[0] - 1.25).abs() < 1e-6 && (rows[1] - 1.25).abs() < 1e-6,
            "{rows:?}"
        );
        assert_eq!(worst_rows(&a, &b, 10).expect("worst rows").len(), 2);
        let worst_rows = worst_rows(&a, &b, 1).expect("worst rows");
        assert_eq!(worst_rows[0].0, 0, "tie broken by ascending index");

        // Columns: cols 0,1 unchanged; cols 2,3 mean 20/(2*4)=2.5.
        let cols = column_profiles(&a, &b).expect("cols");
        assert_eq!(cols.len(), 4);
        assert_eq!(cols[0], 0.0);
        assert_eq!(cols[1], 0.0);
        assert!(
            (cols[2] - 2.5).abs() < 1e-6 && (cols[3] - 2.5).abs() < 1e-6,
            "{cols:?}"
        );
        let worst_cols = worst_columns(&a, &b, 2).expect("worst cols");
        assert_eq!(
            worst_cols
                .iter()
                .map(|(index, _)| *index)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        // Limit larger than the profile and limit 0 both behave.
        assert_eq!(worst_columns(&a, &b, 99).expect("all").len(), 4);
        assert!(worst_columns(&a, &b, 0).expect("none").is_empty());
    }

    #[test]
    fn profiles_of_identical_images_are_zero() {
        let a = image(3, 2, vec![42u8; 24]);
        assert!(
            row_profiles(&a, &a)
                .expect("rows")
                .iter()
                .all(|v| *v == 0.0)
        );
        assert!(
            column_profiles(&a, &a)
                .expect("cols")
                .iter()
                .all(|v| *v == 0.0)
        );
    }
}
