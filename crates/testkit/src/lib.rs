#![warn(unsafe_code)]
//! Test-support helpers shared by integration tests and `xtask` golden runs:
//! `HL2_DIR` environment gating and dependency-free RGBA golden comparison.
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

pub mod env;
pub mod golden;

pub use env::{content_path, hl2_dir, maps_dir, require_hl2_dir, skip_note};
pub use golden::{DiffStats, GoldenError, compare_rgba};
