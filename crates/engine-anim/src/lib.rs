//! Headless HL2 studio animation runtime (Phase 2 / P2).
//!
//! This crate owns the CPU side of animated studio models:
//!
//! * [`StudioModel::load`] parses shipped v44–v48 MDL/VVD/VTX data through
//!   `asset-mdl`, merges include models (e.g. `combine_soldier.mdl` +
//!   `combine_soldier_anims.mdl` with bone remapping) and resolves external
//!   `.ani` animation blocks. Files are fetched through a caller-supplied
//!   resolver so the crate stays filesystem-agnostic and headless-testable.
//! * Compressed bone tracks (RLE value streams, raw Quaternion48/64 and
//!   Vector48 samples, euler rotation tracks, sectioned animations) are
//!   validated at load and sampled with Source `ExtractAnimValue` semantics.
//! * [`StudioModel::sample_sequence`] evaluates a sequence at a cycle
//!   (blend grid over pose parameters, pose-key interpolation, weight-list
//!   masks, bind-pose fallback), computes world-from-bone and skinning
//!   matrices and attachment transforms.
//! * [`AnimInstance`] adds playback state: activity/sequence lookup,
//!   weighted activity selection, crossfades, playback rate, looping,
//!   event draining across loop wraps, and model-space skinning matrices.
//!
//! Layout: model space is Z-up; animated humanoid/weapon poses face +X
//! (bind pose is authored facing -Y in ValveBiped skeletons). Skinning
//! matrices are `world_from_bone * pose_to_bone`; multiply by the entity
//! model→world matrix (or the camera-local basis for viewmodels) in the
//! renderer.
//!
//! The crate has no GPU or window dependency; `engine-render::skinned`
//! consumes the matrices/meshes through plain data.

#![forbid(unsafe_code)]

pub mod instance;
pub mod model;
pub mod pose;

pub use instance::{AnimEvent, AnimInstance};
pub use model::{
    AnimError, AnimationClip, EvaluatedPose, EyeballBindPose, ModelStats, StudioModel,
    load_standalone, normalize_asset_path,
};
pub use pose::{
    BoneTransform, align_quat, blend_quat, bone_bind_quat, decode_quat48, decode_quat64,
    decode_vec48, half_to_f32, mat4_from_matrix3x4, normalize_quat, quat_from_radian_euler,
};
