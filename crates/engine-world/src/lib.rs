//! CPU-side world: BSP bytes -> chunks for the renderer.
//!
//! M1 scope: brush faces -> triangles, grouped into chunks, flat colour.
//! PVS, materials, props, lightmaps and collision arrive later
//! (`docs/WORLD.md`). Implemented by the `world` agent.

use thiserror::Error;

pub mod collision;
pub mod dynamic;
pub mod geometry;
pub mod ladder;
pub mod lighting;
pub mod lightmap;
pub mod lightstyle;
pub mod transform;
pub mod visibility;

#[derive(Debug, Error)]
pub enum WorldError {
    #[error("bsp error: {0}")]
    Bsp(#[from] asset_bsp::BspError),
    #[error("malformed geometry: {0}")]
    Geometry(String),
}

pub use collision::{
    CollisionStats, CollisionWorld, PhysicsBrushExport, PhysicsCollisionExport, PhysicsObbExport,
    brush_model_is_player_solid, brush_model_is_player_solid_from_bytes, sweep_oriented_box,
};
pub use dynamic::{dynamic_brush_model_indices, dynamic_brush_model_indices_from_bytes};
pub use geometry::{
    BreakableChunkOwners, SkyRegion, WorldStats, build_brush_model_meshes, build_scene,
    build_scene_with_culling, build_scene_with_culling_excluding,
    build_scene_with_culling_excluding_with_breakable_chunks,
    build_scene_with_culling_excluding_with_breakable_chunks_and_lightmap,
    build_scene_with_culling_excluding_with_lightmap, build_scene_with_stats,
    build_scene_with_stats_and_style_intensities,
    build_scene_with_stats_and_style_intensities_excluding, build_scene_with_stats_excluding,
    build_scene_with_stats_excluding_with_breakable_chunks,
    build_scene_with_stats_excluding_with_breakable_chunks_and_lightmap,
    build_scene_with_stats_excluding_with_lightmap, build_scene_with_style_intensities, sky_region,
    sky_region_contains,
};
pub use ladder::{
    LADDER_DEFAULT_HALF_WIDTH, LADDER_DISMOUNT_RADIUS, ladders_from_bytes, parse_ladders,
};
pub use lightmap::{
    LIGHTMAP_PADDING, LIGHTMAP_PAGE_SIZE, LightmapStyleAnimator, MAX_LIGHTSTYLES, RGBM_SCALE,
    StyleIntensities, default_style_intensities,
};
pub use lightstyle::{
    LIGHTSTYLE_FRAMERATE, LightStyleState, pattern_intensity, pattern_letter_intensity,
};
pub use transform::{entity_angle_matrix, entity_transform};
pub use visibility::{
    ChunkCull, CullFrameStats, Frustum, PvsView, SceneCull, VisibilityWorld, parse_visibility,
};
