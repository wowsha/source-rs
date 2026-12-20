//! Source 1 PCF particle systems: DMX parsing, definitions, VTF sprite sheets
//! and deterministic per-instance simulation.
//!
//! This crate is pure CPU data (no `wgpu`, no file I/O): the host (`app`)
//! reads PCF/VTF bytes through the asset database, registers sprite-card
//! materials, spawns [`sim::ParticleSystemInstance`]s and advances them each
//! frame. [`sim::ParticleSystemInstance::collect_draws`] yields
//! renderer-friendly [`sim::SpriteCardInstance`]s for the renderer's dynamic
//! sprite-card pass.
//!
//! Semantic references (read-only specifications, no code copied):
//! - Source SDK 2013 `public/particles/particles.h` for attribute names and
//!   defaults.
//! - noclip.website `ParticleSystem.ts` / `DMX.ts` (MIT) for the simulation
//!   pipeline, sheet playback and DMX binary layout.

#![forbid(unsafe_code)]

pub mod dmx;
pub mod pcf;
pub mod sheet;
pub mod sim;

use thiserror::Error;

pub use dmx::{DmxElement, DmxFile, DmxValue};
pub use pcf::{
    ChildSystem, EmitterModule, InitializerModule, OperatorModule, ParticleDatabase,
    ParticleSystemDef, RendererModule,
};
pub use sheet::{Sheet, SheetFrame, SheetSequence, parse_particles_manifest};
pub use sim::{ControlPoints, ParticleSystemInstance, SpriteCardInstance, SystemResources};

/// Errors surfaced while parsing particle content.
#[derive(Debug, Error)]
pub enum ParticleError {
    #[error("DMX parse error: {0}")]
    Dmx(#[from] dmx::DmxError),
    #[error("PCF parse error: {0}")]
    Pcf(String),
}

/// Parse a PCF document into a fresh database containing its definitions.
pub fn parse_pcf(bytes: &[u8]) -> Result<ParticleDatabase, ParticleError> {
    let mut db = ParticleDatabase::new();
    db.parse_pcf(bytes)?;
    Ok(db)
}
