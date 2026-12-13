//! Brush-face -> triangle construction for M1 (flat shaded).
//!
//! Algorithm (normative: `docs/WORLD.md` §3.1):
//! - walk each face's `surfedge` list, resolving signed edge indices
//! - `edge = surfedge`; `abs(edge)` indexes the edge lump, sign selects direction
//! - positions come from `dvertex` via the edge's vertex indices
//! - triangulate the (convex) face as a fan from the first vertex
//! - group faces into chunks by material (texinfo index) for M1

use engine_core::scene::RenderScene;

use crate::WorldError;

/// Build a flat-shaded scene from BSP bytes.
///
/// `data` is the whole `.bsp` file. Returns chunks with one colour per
/// texinfo so faces from different materials are visually distinguishable.
pub fn build_scene(_data: &[u8]) -> Result<RenderScene, WorldError> {
    todo!("implemented by the world agent")
}
