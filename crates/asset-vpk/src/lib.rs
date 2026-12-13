//! Read-only VPK v1 support: `_dir.vpk` tree, multi-chunk archives, preload bytes.
//!
//! Format notes live in `docs/FORMATS.md` (VPK section). Implemented by the `vpk`
//! agent. Public surface is a contract: extend, do not rename.

use std::path::{Path, PathBuf};

use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VpkEntry {
    /// Normalized, lowercase, `/`-separated path including extension, e.g. `materials/foo.vmt`.
    pub path: String,
    pub crc: u32,
    pub preload: Vec<u8>,
    pub archive_index: u16,
    pub offset: u32,
    pub length: u32,
}

#[derive(Debug, Error)]
pub enum VpkError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a VPK (bad magic 0x{0:08x})")]
    BadMagic(u32),
    #[error("unsupported VPK version {0}")]
    UnsupportedVersion(u32),
    #[error("corrupt VPK: {0}")]
    Corrupt(String),
    #[error("entry not found: {0}")]
    NotFound(String),
}

/// One opened `_dir.vpk` plus its sibling chunk files.
#[derive(Debug)]
pub struct VpkArchive {
    pub dir_path: PathBuf,
    pub entries: Vec<VpkEntry>,
    chunk_paths: Vec<PathBuf>,
}

impl VpkArchive {
    pub fn open(_dir_vpk: impl AsRef<Path>) -> Result<Self, VpkError> {
        todo!("implemented by the vpk agent")
    }

    pub fn entries(&self) -> impl Iterator<Item = &VpkEntry> {
        self.entries.iter()
    }

    pub fn find(&self, _path: &str) -> Option<&VpkEntry> {
        todo!("implemented by the vpk agent")
    }

    /// Read an entry's full bytes (preload + archive payload).
    pub fn read(&self, _entry: &VpkEntry) -> Result<Vec<u8>, VpkError> {
        todo!("implemented by the vpk agent")
    }

    pub fn read_path(&self, path: &str) -> Result<Vec<u8>, VpkError> {
        match self.find(path) {
            Some(entry) => self.read(entry),
            None => Err(VpkError::NotFound(path.to_string())),
        }
    }
}
