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
//! both PPMs ([`read_ppm`]) and reports [`DiffStats`] with
//! [`DiffStats::passes`]/[`DiffStats::report`] limits (percent-of-pixels
//! and mean-absolute tolerances, per R-20 determinism: percentile
//! tolerance, never bit-exact equality).

pub mod env;
pub mod golden;
pub mod pose;
pub mod ppm;

pub use env::{content_path, hl2_dir, maps_dir, require_hl2_dir, skip_note};
pub use golden::{DiffStats, GoldenError, compare_images, compare_rgba, passes};
pub use pose::{PoseError, PoseFile, PoseMode, format_number};
pub use ppm::{Image, PpmError, encode_ppm, parse_ppm, read_ppm, write_ppm};
