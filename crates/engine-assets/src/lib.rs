//! Asset layer: mount a content root, resolve material/texture names through
//! VPK search paths, and cache decoded results. No GPU types, no `wgpu`.
//!
//! M2 scope: `materials/<name>.vmt` -> `VmtMaterial`; `$basetexture` ->
//! `materials/<tex>.vtf` -> decoded `VtfImage`; map bytes. Implemented by the
//! `assets` agent.

use std::path::{Path, PathBuf};

use asset_vmt::VmtMaterial;
use asset_vtf::VtfImage;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AssetError {
    #[error("content root not found: {0}")]
    NoContent(PathBuf),
    #[error("vpk error: {0}")]
    Vpk(#[from] asset_vpk::VpkError),
    #[error("vmt error: {0}")]
    Vmt(#[from] asset_vmt::VmtError),
    #[error("vtf error: {0}")]
    Vtf(#[from] asset_vtf::VtfError),
    #[error("asset not found: {0}")]
    NotFound(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Mounted content: loose files + VPK packs in Source precedence order.
pub struct AssetDb {
    _private: (),
}

impl AssetDb {
    /// `content_root` is e.g. `.../common/Half-Life 2`; the game dir (`hl2`),
    /// `platform`, `episodic`/`ep2` mounts are discovered from the layout.
    pub fn open(_content_root: impl AsRef<Path>) -> Result<Self, AssetError> {
        todo!("implemented by the assets agent")
    }

    /// Read a raw asset by normalized path (e.g. `materials/foo.vmt`).
    pub fn read(&self, _path: &str) -> Result<Vec<u8>, AssetError> {
        todo!("implemented by the assets agent")
    }

    /// Parse `materials/<name>.vmt`; `None` if absent.
    pub fn material(&self, _name: &str) -> Result<Option<VmtMaterial>, AssetError> {
        todo!("implemented by the assets agent")
    }

    /// Decode `materials/<path>.vtf`; `None` if absent.
    pub fn texture(&self, _path: &str) -> Result<Option<VtfImage>, AssetError> {
        todo!("implemented by the assets agent")
    }
}
