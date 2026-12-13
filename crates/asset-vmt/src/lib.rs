//! VMT material parser: shader name + parameters, plus the accessors the
//! renderer/world need for M2 (base texture, bump map, surface flags).
//!
//! Built on `asset-kv`. Normative parameter list: `docs/FORMATS.md` §10.
//! Implemented by the `vmt` agent.

use asset_kv::KvObject;
use thiserror::Error;

#[derive(Debug, Clone)]
pub struct VmtMaterial {
    /// Shader name as written, e.g. `LightmappedGeneric`.
    pub shader: String,
    pub params: KvObject,
}

impl VmtMaterial {
    pub fn parse(_source: &str) -> Result<Self, VmtError> {
        todo!("implemented by the vmt agent")
    }

    pub fn base_texture(&self) -> Option<&str> {
        todo!("implemented by the vmt agent")
    }

    pub fn bump_map(&self) -> Option<&str> {
        todo!("implemented by the vmt agent")
    }
}

#[derive(Debug, Error)]
pub enum VmtError {
    #[error("keyvalues error: {0}")]
    Kv(#[from] asset_kv::KvError),
    #[error("no shader block found")]
    NoShader,
    #[error("unexpected shader block shape: {0}")]
    BadShape(String),
}
