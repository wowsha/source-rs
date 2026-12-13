//! StudioMDL reader for static props (MDL v44/48/49 + VVD + VTX).
//!
//! M5 scope: LOD0 meshes, positions/normals/UVs, per-material split, no
//! animation, no bones beyond applying the model's static pose. Normative
//! layout: `docs/FORMATS.md` §11. Implemented by the `mdl` agent.

use thiserror::Error;

#[derive(Debug, Clone, Default)]
pub struct ModelMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Material name as stored (e.g. `models/props_c17/oildrum001`).
    pub material: String,
}

#[derive(Debug, Error)]
pub enum MdlError {
    #[error("file too short")]
    TooShort,
    #[error("bad magic {0:?}")]
    BadMagic([u8; 4]),
    #[error("unsupported MDL version {0}")]
    UnsupportedVersion(i32),
    #[error("corrupt model: {0}")]
    Corrupt(String),
}

/// Parse MDL + VVD + VTX bytes into LOD0 meshes (one per material).
pub fn load_meshes(
    _mdl: &[u8],
    _vvd: &[u8],
    _vtx: &[u8],
) -> Result<Vec<ModelMesh>, MdlError> {
    todo!("implemented by the mdl agent")
}
