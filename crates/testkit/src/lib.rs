#![warn(unsafe_code)]
//! Test-support helpers shared by integration tests and `xtask` golden runs:
//! `HL2_DIR` environment gating, dependency-free RGBA golden comparison,
//! binary PPM (P6) image I/O, and the text golden-pose format.
//!
//! # Legal rule (R-12, `docs/RISKS.md` §5)
//!
//! This crate never reads content from inside the repository: no Valve-owned
//! bytes (`.bsp`, `.vpk`, `.vtf`, `.vmt`, `.mdl`, …) are fixtures, and no file
//! is loaded from a repo-relative path. Tests may read game content **only**
//! under the directory named by the `HL2_DIR` environment variable, which must
//! point at the developer's own licensed install. When `HL2_DIR` is unset or
//! missing, gated tests print a one-line `SKIP: …` note and pass, so CI (which
//! never sets `HL2_DIR`) stays green without any game assets.
//!
//! # Dev-only
//!
//! Consume `testkit` as a `[dev-dependencies]` entry (or from `xtask`); it
//! must never appear in the shipped binary's dependency graph. The `unsafe`
//! allowance above covers exactly one serialized `HL2_DIR` mutation in a unit
//! test; everything else is safe code over pure helpers.
//!
//! # Golden workflow (M3 leftover / M8 tooling)
//!
//! `xtask golden record --pose <file> --out <dir>` prints the exact
//! `source-rs --screenshot` command for a [`PoseFile`]; the developer
//! runs it; `xtask golden compare <golden.ppm> <actual.ppm>` re-reads
//! both images ([`read_image`]: PPM storage or PNG view, dispatched by
//! magic bytes) and reports [`DiffStats`] with
//! [`DiffStats::passes`]/[`DiffStats::report`] limits (percent-of-pixels
//! and mean-absolute tolerances, per R-20 determinism: percentile
//! tolerance, never bit-exact equality). `golden view` additionally
//! writes PNG side-by-sides plus a ×4 [`diff_heatmap`] and row/column
//! profiles to `report.txt`; `golden run` batches every pose in a
//! directory against its golden, honoring per-pose tolerance/provenance
//! overrides from `goldens/manifest.toml` ([`GoldenManifest`]).
//!
//! # Image-format decision
//!
//! PPM (P6) remains the golden *storage* format (byte-identical to
//! `app --screenshot`; goldens stay local per R-12). PNG — via the `png`
//! crate, confined to this dev-only crate — is a *view/export* format
//! only, so humans can open `a.png`/`b.png`/`diff.png` anywhere. See the
//! [`png`] module docs.

pub mod env;
pub mod golden;
pub mod manifest;
pub mod png;
pub mod pose;
pub mod ppm;

pub use env::{content_path, hl2_dir, maps_dir, require_hl2_dir, skip_note};
pub use golden::{
    DiffStats, GoldenError, HEATMAP_AMPLIFICATION, Rect, RectParseError, column_profiles,
    compare_images, compare_region, compare_rgba, diff_heatmap, passes, row_profiles,
    worst_columns, worst_rows,
};
pub use manifest::{
    DEFAULT_MAX_MEAN, DEFAULT_MAX_PCT, DEFAULT_THRESHOLD, GoldenManifest, ManifestEntry,
    ManifestError, ReferenceSource,
};
pub use png::{
    PNG_SIGNATURE, PngError, decode_png, encode_png, is_png, read_image, read_png, write_png,
};
pub use pose::{PoseError, PoseFile, PoseMode, format_number};
pub use ppm::{Image, PpmError, encode_ppm, parse_ppm, read_ppm, write_ppm};
