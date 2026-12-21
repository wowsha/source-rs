//! Parsed HL2 studio model: skeleton, decoded animation clips, sequences
//! and CPU pose evaluation.
//!
//! [`StudioModel::load`] reads the MDL/VVD/VTX trio through `asset-mdl`,
//! resolves include models and external `.ani` animation blocks through a
//! caller-supplied file resolver, and validates every compressed bone
//! track up front. Sampling follows Source semantics (`ExtractAnimValue`,
//! `CalcBoneQuaternion`/`CalcBonePosition`, blend grids via pose
//! parameters, pose-key interpolation, weight-list masking); all code is
//! original Rust.

use std::collections::{HashMap, HashSet, VecDeque};

use asset_mdl::studio::{
    ANIM_FLAG_DELTA, AnimBlock, Attachment, Bone, BoneController, Eyeball, FlexController,
    FlexDesc, FlexRule, HitboxSet, IkChain, PoseParam, SequenceDesc, SkinnedMesh, StudioError,
    StudioTables, load_studio_meshes, parse_tables,
};
use glam::{Mat4, Quat, Vec3};
use thiserror::Error;

use crate::pose::{
    BONE_FIXED_ALIGNMENT, BoneTransform, align_quat, blend_quat, bone_bind_quat, decode_quat48,
    decode_quat64, decode_vec48, mat4_from_matrix3x4, normalize_quat, quat_from_radian_euler,
};

#[derive(Debug, Error)]
pub enum AnimError {
    #[error("studio data error: {0}")]
    Studio(#[from] StudioError),
    #[error("invalid model: {0}")]
    Invalid(String),
}

/// Per-bone compressed track flags (`STUDIO_ANIM_*`).
pub const TRACK_RAWPOS: u8 = 0x01;
pub const TRACK_RAWROT: u8 = 0x02;
pub const TRACK_ANIMPOS: u8 = 0x04;
pub const TRACK_ANIMROT: u8 = 0x08;
pub const TRACK_DELTA: u8 = 0x10;
pub const TRACK_RAWROT2: u8 = 0x20;

/// Diagnostics collected while loading/resolving animations.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelStats {
    pub num_bones: usize,
    pub num_sequences: usize,
    pub num_animations: usize,
    pub num_meshes: usize,
    pub includes_loaded: usize,
    pub missing_includes: usize,
    pub missing_anim_blocks: usize,
    pub bad_tracks: usize,
    pub clips_without_data: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrackRef {
    buffer: u32,
    offset: u32,
    flags: u8,
    /// Index into `StudioModel::source_bones`: the animation source model's
    /// bone record supplying base pos/quat/scales/alignment. Include model
    /// animations are decoded relative to their own bone tables (Source
    /// `CalcVirtualAnimation` uses the animation group's bone records),
    /// while the track output targets the master bone slot.
    source_bone: u32,
}

#[derive(Debug, Clone)]
struct ClipSectionData {
    tracks: Vec<Option<TrackRef>>,
}

/// One resolved animation clip (main model or include model). `tracks`
/// are stored per section because sectioned animations have separate
/// compressed streams (each section's own bone chain and RLE blocks).
#[derive(Debug, Clone)]
pub struct AnimationClip {
    pub name: String,
    pub fps: f32,
    pub flags: i32,
    pub num_frames: u32,
    section_frames: u32,
    sections: Vec<Option<ClipSectionData>>,
}

impl AnimationClip {
    pub fn is_delta(&self) -> bool {
        self.flags & ANIM_FLAG_DELTA != 0
    }

    /// Whether any section resolved to usable track data.
    pub fn has_data(&self) -> bool {
        self.sections.iter().any(Option::is_some)
    }

    pub fn section_count(&self) -> usize {
        self.sections.len()
    }
}

/// Evaluated pose of one sequence sample.
#[derive(Debug, Clone, Default)]
pub struct EvaluatedPose {
    pub local: Vec<BoneTransform>,
    pub world: Vec<Mat4>,
    /// Model-space skinning matrices (`world_from_bone * pose_to_bone`).
    pub skinning: Vec<Mat4>,
}

/// Eyeball transform data resolved into model bind-pose space so a
/// skinned draw can transform it with the owning bone's skinning matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeballBindPose {
    /// Bone whose skinning matrix carries the eyeball.
    pub bone: usize,
    /// Eye center in model bind space.
    pub origin: Vec3,
    /// Normalized up direction in model bind space (fallback +Z).
    pub up: Vec3,
    /// Normalized forward direction in model bind space (fallback +X).
    pub forward: Vec3,
    /// Positive finite Source `iris_scale` (fallback 1).
    pub iris_scale: f32,
    /// Finite Source `zoffset` (fallback 0).
    pub z_offset: f32,
    /// Positive finite eyeball radius (fallback 0.5).
    pub radius: f32,
}

/// A loaded studio model ready for CPU animation evaluation.
pub struct StudioModel {
    pub name: String,
    pub checksum: u32,
    pub flags: u32,
    pub eye_position: [f32; 3],
    pub illum_position: [f32; 3],
    pub hull_min: [f32; 3],
    pub hull_max: [f32; 3],
    pub view_bb_min: [f32; 3],
    pub view_bb_max: [f32; 3],
    /// Master studio tables. `sequences` and `pose_params` include the
    /// merged include-model data (include sequences come after the master
    /// sequences; their anim indices and pose-parameter indices are
    /// already rebased).
    pub tables: StudioTables,
    pub animations: Vec<AnimationClip>,
    pub meshes: Vec<SkinnedMesh>,
    /// Resolved material names per texture-table id, with LOD0 VTX
    /// material replacements applied.
    pub materials: Vec<String>,
    /// Candidate content paths per texture-table id: each `$cdmaterials`
    /// search directory joined with the raw texture name (plus any VTX
    /// material replacement first). Engines search these directories in
    /// order for `<dir>/<name>.vmt`; hosts resolve the first existing one.
    pub material_candidates: Vec<Vec<String>>,
    pub stats: ModelStats,
    buffers: Vec<Vec<u8>>,
    /// Bone records of every loaded source model (main model first, then
    /// include models) used as base data when sampling their tracks.
    source_bones: Vec<Bone>,
    pose_to_bone: Vec<Mat4>,
    activity_index: HashMap<String, Vec<usize>>,
}

impl std::fmt::Debug for StudioModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StudioModel")
            .field("name", &self.name)
            .field("bones", &self.tables.bones.len())
            .field("sequences", &self.tables.sequences.len())
            .field("animations", &self.animations.len())
            .field("meshes", &self.meshes.len())
            .finish()
    }
}

/// Normalize a content path for the resolver: `/` separators, lowercase,
/// no leading slash.
pub fn normalize_asset_path(path: &str) -> String {
    path.replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

/// Load a model without resolving include models or external `.ani`
/// files (missing data degrades to bind pose and is counted in stats).
pub fn load_standalone(mdl: &[u8], vvd: &[u8], vtx: &[u8]) -> Result<StudioModel, AnimError> {
    let mut no_files = |_path: &str| None;
    StudioModel::load(mdl, vvd, vtx, &mut no_files)
}

impl StudioModel {
    /// Load MDL + VVD + VTX. `read` resolves content paths (normalized
    /// lowercase with `/` separators, e.g. `models/combine_soldier_anims.mdl`
    /// or `models/zombie/classic.ani`) to raw file bytes.
    pub fn load(
        mdl: &[u8],
        vvd: &[u8],
        vtx: &[u8],
        read: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    ) -> Result<Self, AnimError> {
        let mut tables = parse_tables(mdl)?;
        let mesh_set = load_studio_meshes(mdl, vvd, vtx)?;
        let mut materials = tables.materials.clone();
        for (texture_id, name) in &mesh_set.material_replacements {
            if let Some(slot) = materials.get_mut(usize::from(*texture_id)) {
                *slot = name.clone();
            }
        }
        let num_bones = tables.bones.len();
        let mut source_bones: Vec<Bone> = tables.bones.clone();
        let pose_to_bone: Vec<Mat4> = tables
            .bones
            .iter()
            .map(|b| mat4_from_matrix3x4(&b.pose_to_bone))
            .collect();

        let mut buffers: Vec<Vec<u8>> = vec![mdl.to_vec()];
        let mut animations: Vec<AnimationClip> = Vec::new();
        let mut stats = ModelStats {
            num_bones,
            num_meshes: mesh_set.meshes.len(),
            ..ModelStats::default()
        };

        // Main model animations (bone indices already master indices).
        load_source_anims(
            &tables,
            0,
            &mut buffers,
            read,
            &mut animations,
            None,
            0,
            num_bones,
            &mut stats,
        );

        // Merge include models (e.g. combine_soldier.mdl includes
        // combine_soldier_anims.mdl with the full sequence/animation set).
        let mut queue: VecDeque<(String, usize)> = tables
            .include_models
            .iter()
            .cloned()
            .map(|p| (p, 0usize))
            .collect();
        let mut seen: HashSet<String> = tables
            .include_models
            .iter()
            .map(|p| normalize_asset_path(p))
            .collect();
        while let Some((path, depth)) = queue.pop_front() {
            if depth >= 4 {
                tracing::warn!("engine-anim: include model nesting too deep: {path}");
                stats.missing_includes += 1;
                continue;
            }
            let key = normalize_asset_path(&path);
            let Some(bytes) = read(&key) else {
                tracing::warn!("engine-anim: include model not found: {key}");
                stats.missing_includes += 1;
                continue;
            };
            let src = match parse_tables(&bytes) {
                Ok(src) => src,
                Err(error) => {
                    tracing::warn!("engine-anim: include model {key} failed to parse: {error}");
                    stats.missing_includes += 1;
                    continue;
                }
            };
            let bone_map: Vec<Option<usize>> = src
                .bones
                .iter()
                .map(|b| tables.bones.iter().position(|mb| mb.name == b.name))
                .collect();
            let mdl_buffer = buffers.len() as u32;
            buffers.push(bytes);
            let anim_base = animations.len();
            let arena_base = source_bones.len() as u32;
            source_bones.extend(src.bones.iter().cloned());
            load_source_anims(
                &src,
                mdl_buffer,
                &mut buffers,
                read,
                &mut animations,
                Some(&bone_map),
                arena_base,
                num_bones,
                &mut stats,
            );
            let pose_offset = tables.pose_params.len();
            tables.pose_params.extend(src.pose_params.iter().cloned());
            let master_bone_count = tables.bones.len();
            for mut seq in src.sequences.iter().cloned() {
                for anim in &mut seq.anim_indices {
                    if *anim >= 0 {
                        *anim += anim_base as i32;
                    }
                }
                if pose_offset > 0 {
                    for param in &mut seq.param_index {
                        if *param >= 0 {
                            *param += pose_offset as i32;
                        }
                    }
                }
                if !seq.weight_list.is_empty() && seq.weight_list.len() == src.bones.len() {
                    let mut remapped = vec![0.0f32; master_bone_count];
                    for (src_i, weight) in seq.weight_list.iter().enumerate() {
                        if let Some(Some(master_i)) = bone_map.get(src_i) {
                            remapped[*master_i] = *weight;
                        }
                    }
                    seq.weight_list = remapped;
                }
                tables.sequences.push(seq);
            }
            stats.includes_loaded += 1;
            for inc in &src.include_models {
                let inc_key = normalize_asset_path(inc);
                if seen.insert(inc_key) {
                    queue.push_back((inc.clone(), depth + 1));
                }
            }
        }

        // Activity index (lowercase activity name → sequence indices).
        let mut activity_index: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, seq) in tables.sequences.iter().enumerate() {
            let key = normalize_activity(&seq.activity_name);
            if !key.is_empty() {
                activity_index.entry(key).or_default().push(idx);
            }
        }
        stats.num_sequences = tables.sequences.len();
        stats.num_animations = animations.len();
        let material_candidates: Vec<Vec<String>> = (0..tables.materials.len())
            .map(|tex_id| {
                let raw = tables
                    .raw_texture_names
                    .get(tex_id)
                    .map(String::as_str)
                    .unwrap_or("");
                build_material_candidates(
                    raw,
                    &tables.cd_materials,
                    &tables.materials[tex_id],
                    &materials[tex_id],
                )
            })
            .collect();

        Ok(Self {
            name: tables.name.clone(),
            checksum: tables.checksum,
            flags: tables.flags,
            eye_position: tables.eye_position,
            illum_position: tables.illum_position,
            hull_min: tables.hull_min,
            hull_max: tables.hull_max,
            view_bb_min: tables.view_bb_min,
            view_bb_max: tables.view_bb_max,
            tables,
            animations,
            meshes: mesh_set.meshes,
            materials,
            material_candidates,
            stats,
            buffers,
            source_bones,
            pose_to_bone,
            activity_index,
        })
    }

    // ------------------------------------------------------------------
    // Metadata / lookup
    // ------------------------------------------------------------------

    pub fn bones(&self) -> &[Bone] {
        &self.tables.bones
    }

    pub fn sequences(&self) -> &[SequenceDesc] {
        &self.tables.sequences
    }

    pub fn attachments(&self) -> &[Attachment] {
        &self.tables.attachments
    }

    pub fn pose_params(&self) -> &[PoseParam] {
        &self.tables.pose_params
    }

    pub fn bone_controllers(&self) -> &[BoneController] {
        &self.tables.bone_controllers
    }

    pub fn flex_descs(&self) -> &[FlexDesc] {
        &self.tables.flex_descs
    }

    pub fn flex_controllers(&self) -> &[FlexController] {
        &self.tables.flex_controllers
    }

    pub fn flex_rules(&self) -> &[FlexRule] {
        &self.tables.flex_rules
    }

    pub fn hitbox_sets(&self) -> &[HitboxSet] {
        &self.tables.hitbox_sets
    }

    pub fn ik_chains(&self) -> &[IkChain] {
        &self.tables.ik_chains
    }

    pub fn anim_blocks(&self) -> &[AnimBlock] {
        &self.tables.anim_blocks
    }

    pub fn eyeballs(&self) -> &[Eyeball] {
        &self.tables.eyeballs
    }

    /// Resolve every parsed eyeball into model bind-pose space. The result
    /// aligns by index with [`Self::eyeballs`]; entries are `None` when the
    /// eyeball references an invalid bone or non-finite data.
    pub fn eyeball_bind_poses(&self) -> Vec<Option<EyeballBindPose>> {
        if self.tables.eyeballs.is_empty() {
            return Vec::new();
        }
        let local = self.bind_pose();
        let mut world = Vec::new();
        self.compute_world_bones(&local, &mut world);
        self.tables
            .eyeballs
            .iter()
            .map(|eye| {
                let bone = usize::try_from(eye.bone).ok()?;
                let bone_world = *world.get(bone)?;
                let origin = bone_world.transform_point3(Vec3::from_array(eye.origin));
                let up_raw = bone_world.transform_vector3(Vec3::from_array(eye.up));
                let forward_raw = bone_world.transform_vector3(Vec3::from_array(eye.forward));
                if !origin.is_finite() || !up_raw.is_finite() || !forward_raw.is_finite() {
                    return None;
                }
                let up = if up_raw.length_squared() > 1e-12 {
                    up_raw.normalize()
                } else {
                    Vec3::Z
                };
                let forward = if forward_raw.length_squared() > 1e-12 {
                    forward_raw.normalize()
                } else {
                    Vec3::X
                };
                let iris_scale = if eye.iris_scale.is_finite() && eye.iris_scale > 0.0 {
                    eye.iris_scale
                } else {
                    1.0
                };
                let z_offset = if eye.z_offset.is_finite() {
                    eye.z_offset
                } else {
                    0.0
                };
                let radius = if eye.radius.is_finite() && eye.radius > 0.0 {
                    eye.radius
                } else {
                    0.5
                };
                Some(EyeballBindPose {
                    bone,
                    origin,
                    up,
                    forward,
                    iris_scale,
                    z_offset,
                    radius,
                })
            })
            .collect()
    }

    pub fn pose_to_bone_matrices(&self) -> &[Mat4] {
        &self.pose_to_bone
    }

    pub fn bone_index(&self, name: &str) -> Option<usize> {
        self.tables.bone_index(name)
    }

    /// Number of skin families (at least 1 for models with a skin table).
    pub fn skin_family_count(&self) -> usize {
        self.tables.skin_family_count().max(1)
    }

    /// Resolve a mesh's material name for skin family `skin`, applying
    /// VTX LOD0 material replacements.
    pub fn mesh_material(&self, mesh_idx: usize, skin: usize) -> Option<&str> {
        let mesh = self.meshes.get(mesh_idx)?;
        let skin_ref = usize::from(mesh.skin_ref);
        let tex_id = if self.tables.num_skin_ref > 0 && self.tables.num_skin_families > 0 {
            if skin_ref >= self.tables.num_skin_ref {
                return None;
            }
            let family = skin.min(self.tables.num_skin_families - 1);
            let idx = family * self.tables.num_skin_ref + skin_ref;
            usize::from(*self.tables.skin_table.get(idx)?)
        } else {
            skin_ref
        };
        self.materials.get(tex_id).map(String::as_str)
    }

    /// All skin-family material names for a mesh (index = skin family).
    pub fn mesh_materials(&self, mesh_idx: usize) -> Vec<String> {
        (0..self.skin_family_count())
            .filter_map(|skin| self.mesh_material(mesh_idx, skin).map(str::to_string))
            .collect()
    }

    /// Texture-table id selected by a mesh's skinref for skin family
    /// `skin`.
    pub fn mesh_texture_id(&self, mesh_idx: usize, skin: usize) -> Option<usize> {
        let mesh = self.meshes.get(mesh_idx)?;
        let skin_ref = usize::from(mesh.skin_ref);
        if self.tables.num_skin_ref > 0 && self.tables.num_skin_families > 0 {
            if skin_ref >= self.tables.num_skin_ref {
                return None;
            }
            let family = skin.min(self.tables.num_skin_families - 1);
            let idx = family * self.tables.num_skin_ref + skin_ref;
            Some(usize::from(*self.tables.skin_table.get(idx)?))
        } else {
            Some(skin_ref)
        }
    }

    /// Search-path candidates for a mesh material (see
    /// [`Self::material_candidates`]).
    pub fn mesh_material_candidates(&self, mesh_idx: usize, skin: usize) -> Option<&[String]> {
        let tex_id = self.mesh_texture_id(mesh_idx, skin)?;
        self.material_candidates.get(tex_id).map(Vec::as_slice)
    }

    pub fn sequence_by_name(&self, name: &str) -> Option<usize> {
        self.tables
            .sequences
            .iter()
            .position(|s| s.label.eq_ignore_ascii_case(name))
    }

    /// Indices of sequences matching an activity name (case-insensitive;
    /// the `ACT_` prefix is optional on either side).
    pub fn sequences_for_activity(&self, activity: &str) -> Vec<usize> {
        let key = normalize_activity(activity);
        if key.is_empty() {
            return Vec::new();
        }
        self.activity_index.get(&key).cloned().unwrap_or_default()
    }

    /// Deterministic best sequence for an activity: highest `actweight`
    /// (ties keep the earliest sequence). Falls back to weight-0 matches
    /// when no weighted sequence exists.
    pub fn sequence_by_activity(&self, activity: &str) -> Option<usize> {
        let candidates = self.sequences_for_activity(activity);
        let mut best: Option<(i32, usize)> = None;
        let mut fallback: Option<usize> = None;
        for idx in candidates {
            let weight = self.tables.sequences[idx].act_weight;
            if weight > 0 {
                match best {
                    Some((best_w, _)) if best_w >= weight => {}
                    _ => best = Some((weight, idx)),
                }
            } else if fallback.is_none() {
                fallback = Some(idx);
            }
        }
        best.map(|(_, idx)| idx).or(fallback)
    }

    /// First matching sequence across an ordered list of candidate
    /// activity names (useful for class-specific activities such as
    /// `ACT_RUN_RIFLE` with a generic `ACT_RUN` fallback).
    pub fn sequence_by_any_activity(&self, activities: &[&str]) -> Option<usize> {
        activities
            .iter()
            .find_map(|activity| self.sequence_by_activity(activity))
    }

    /// Weighted activity selection (`actweight` weights, excluding the
    /// current sequence when alternatives exist). `roll` is a
    /// deterministic value in `[0, 1)` (e.g. from the caller's RNG).
    pub fn select_weighted_sequence(
        &self,
        activity: &str,
        current: Option<usize>,
        roll: f32,
    ) -> Option<usize> {
        let candidates = self.sequences_for_activity(activity);
        let mut weighted: Vec<(usize, i32)> = candidates
            .iter()
            .copied()
            .filter(|&idx| self.tables.sequences[idx].act_weight > 0)
            .map(|idx| (idx, self.tables.sequences[idx].act_weight))
            .collect();
        if weighted.is_empty() {
            weighted = candidates.iter().copied().map(|idx| (idx, 1)).collect();
        }
        if weighted.is_empty() {
            return None;
        }
        if weighted.len() > 1
            && let Some(cur) = current
        {
            weighted.retain(|(idx, _)| *idx != cur);
        }
        let total: i32 = weighted.iter().map(|(_, w)| *w).sum();
        if total <= 0 {
            return Some(weighted[0].0);
        }
        let roll = if roll.is_finite() {
            roll.clamp(0.0, 0.999_999)
        } else {
            0.0
        };
        let mut target = roll * total as f32;
        for (idx, weight) in &weighted {
            if target < *weight as f32 {
                return Some(*idx);
            }
            target -= *weight as f32;
        }
        Some(weighted[weighted.len() - 1].0)
    }

    /// Duration of one cycle of a sequence in seconds (`numframes / fps`).
    pub fn sequence_duration(&self, seq_idx: usize) -> f32 {
        let Some(seq) = self.tables.sequences.get(seq_idx) else {
            return 1.0;
        };
        let anim = seq.anim_at(0, 0);
        if anim >= 0
            && let Some(clip) = self.animations.get(anim as usize)
        {
            let fps = if clip.fps.is_finite() && clip.fps > 0.0 {
                clip.fps
            } else {
                30.0
            };
            return (clip.num_frames.max(1) as f32) / fps;
        }
        1.0
    }

    pub fn attachment_index(&self, name: &str) -> Option<usize> {
        self.tables.attachment_index(name)
    }

    pub fn clip(&self, anim_idx: usize) -> Option<&AnimationClip> {
        self.animations.get(anim_idx)
    }

    // ------------------------------------------------------------------
    // Sampling (pure CPU evaluation)
    // ------------------------------------------------------------------

    /// Bind pose local transforms (pos, quat) for every bone.
    pub fn bind_pose(&self) -> Vec<BoneTransform> {
        let mut out = Vec::with_capacity(self.tables.bones.len());
        self.bind_pose_into(&mut out);
        out
    }

    /// Fill `out` with the bind pose, reusing its allocation when possible.
    pub fn bind_pose_into(&self, out: &mut Vec<BoneTransform>) {
        out.clear();
        out.reserve(self.tables.bones.len());
        for b in &self.tables.bones {
            out.push(BoneTransform {
                pos: Vec3::from_array(b.pos),
                rot: bone_bind_quat(b.quat, b.rot),
            });
        }
    }

    /// Sample one raw animation clip at `cycle` in `[0, 1]` into local
    /// bone transforms (one per master bone).
    pub fn sample_animation(
        &self,
        anim_idx: usize,
        cycle: f32,
        out: &mut Vec<BoneTransform>,
    ) -> bool {
        let num_bones = self.tables.bones.len();
        out.clear();
        out.resize(num_bones, BoneTransform::IDENTITY);
        let Some(clip) = self.animations.get(anim_idx) else {
            self.fill_bind(out);
            return false;
        };
        let delta_anim = clip.is_delta();
        for (i, slot) in out.iter_mut().enumerate() {
            let bone = &self.tables.bones[i];
            *slot = if delta_anim {
                BoneTransform::IDENTITY
            } else {
                BoneTransform {
                    pos: Vec3::from_array(bone.pos),
                    rot: bone_bind_quat(bone.quat, bone.rot),
                }
            };
        }
        if clip.num_frames == 0 {
            return false;
        }
        let cycle = if cycle.is_finite() {
            cycle.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let frame_f = cycle * (clip.num_frames - 1) as f32;
        let frame_idx = (frame_f.floor() as usize).min((clip.num_frames - 1) as usize);
        let s = (frame_f - frame_idx as f32).clamp(0.0, 1.0);
        let sf = clip.section_frames as usize;
        let (section_idx, local_frame) = if sf > 0 {
            let nf = clip.num_frames as usize;
            if nf > sf && frame_idx == nf - 1 {
                (nf / sf + 1, 0usize)
            } else {
                (frame_idx / sf, frame_idx % sf)
            }
        } else {
            (0usize, frame_idx)
        };
        let Some(section) = clip.sections.get(section_idx).and_then(Option::as_ref) else {
            return false;
        };
        for (bone_idx, slot) in out.iter_mut().enumerate() {
            let Some(track) = section.tracks.get(bone_idx).and_then(|t| *t) else {
                continue;
            };
            let Some(buffer) = self.buffers.get(track.buffer as usize) else {
                continue;
            };
            let source_bone = self
                .source_bones
                .get(track.source_bone as usize)
                .unwrap_or(&self.tables.bones[bone_idx]);
            if let Some((pos, rot)) = evaluate_track(source_bone, buffer, track, local_frame, s) {
                *slot = BoneTransform { pos, rot };
            }
        }
        true
    }

    fn fill_bind(&self, out: &mut [BoneTransform]) {
        for (slot, bone) in out.iter_mut().zip(&self.tables.bones) {
            *slot = BoneTransform {
                pos: Vec3::from_array(bone.pos),
                rot: bone_bind_quat(bone.quat, bone.rot),
            };
        }
    }

    /// Local pose-parameter blend coordinates (axis 0 = X, axis 1 = Y):
    /// returns `(fractional_cell, cell_index)` like Source
    /// `Studio_LocalPoseParameter`.
    fn local_pose_param(&self, seq: &SequenceDesc, pose_params: &[f32], axis: usize) -> (f32, i32) {
        let pi = seq.param_index[axis];
        if pi < 0 {
            return (0.0, 0);
        }
        let Some(param) = self.tables.pose_params.get(pi as usize) else {
            return (0.0, 0);
        };
        let raw = pose_params
            .get(pi as usize)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let mut value = raw;
        if param.looping_range != 0.0 && param.looping_range.is_finite() {
            let wrap = (param.start + param.end) * 0.5 + param.looping_range * 0.5;
            let shift = param.looping_range - wrap;
            value -= param.looping_range * ((value + shift) / param.looping_range).floor();
        }
        let group = seq.group_size[axis].max(1);
        if seq.pose_keys.is_empty() {
            let range = param.end - param.start;
            if range.abs() < 1e-9 {
                return (0.0, 0);
            }
            let local_start = (seq.param_start[axis] - param.start) / range;
            let local_end = (seq.param_end[axis] - param.start) / range;
            let local_range = local_end - local_start;
            let mut setting = if local_range.abs() < 1e-9 {
                0.0
            } else {
                (value - local_start) / local_range
            };
            setting = setting.clamp(0.0, 1.0);
            let mut index = 0i32;
            if group > 2 {
                index = (setting * (group - 1) as f32) as i32;
                if index >= group - 1 {
                    index = group - 2;
                }
                setting = setting * (group - 1) as f32 - index as f32;
            }
            (setting, index)
        } else {
            // Pose-key interpolation (Source path when posekeyindex != 0).
            let mapped = value * (param.end - param.start) + param.start;
            let gx = seq.group_size[0].max(1) as usize;
            let key = |anim: usize| -> f32 {
                seq.pose_keys
                    .get(axis * gx + anim.min(gx.saturating_sub(1)))
                    .copied()
                    .unwrap_or(0.0)
            };
            let mut index = 0i32;
            let max_index = (group - 2).max(0);
            let mut setting = 0.0f32;
            for _ in 0..=max_index {
                let k0 = key(index as usize);
                let k1 = key((index + 1) as usize);
                let denom = k1 - k0;
                setting = if denom.abs() < 1e-9 {
                    0.0
                } else {
                    (mapped - k0) / denom
                };
                if index < max_index && setting > 1.0 {
                    index += 1;
                } else {
                    break;
                }
            }
            (setting.clamp(0.0, 1.0), index)
        }
    }

    /// Sample a sequence (blend grid, weight-list mask, looping) into
    /// local bone transforms. Returns `false` when the sequence index is
    /// invalid or has no animation data (output is then the bind pose).
    pub fn sample_sequence(
        &self,
        seq_idx: usize,
        cycle: f32,
        pose_params: &[f32],
        out: &mut Vec<BoneTransform>,
    ) -> bool {
        let mut scratch = Vec::new();
        self.sample_sequence_with_scratch(seq_idx, cycle, pose_params, out, &mut scratch)
    }

    /// Sample a sequence into `out` reusing both `out` and `scratch` buffers
    /// (no per-frame Vec allocation once warmed up; used by `AnimInstance`).
    pub fn sample_sequence_with_scratch(
        &self,
        seq_idx: usize,
        cycle: f32,
        pose_params: &[f32],
        out: &mut Vec<BoneTransform>,
        scratch: &mut Vec<BoneTransform>,
    ) -> bool {
        let num_bones = self.tables.bones.len();
        out.clear();
        out.resize(num_bones, BoneTransform::IDENTITY);
        self.fill_bind(out);
        let Some(seq) = self.tables.sequences.get(seq_idx) else {
            return false;
        };
        let cycle = if !cycle.is_finite() {
            0.0
        } else if seq.is_looping() {
            cycle - cycle.floor()
        } else {
            cycle.clamp(0.0, 1.0)
        };
        let (s0, i0) = self.local_pose_param(seq, pose_params, 0);
        let (s1, i1) = self.local_pose_param(seq, pose_params, 1);
        let mut accumulated = false;
        let mut total_weight = 0.0f32;
        for dy in 0..2 {
            for dx in 0..2 {
                let wx = if dx == 0 { 1.0 - s0 } else { s0 };
                let wy = if dy == 0 { 1.0 - s1 } else { s1 };
                let weight = wx * wy;
                if weight <= 1e-5 {
                    continue;
                }
                let anim_idx = seq.anim_at(i0 + dx, i1 + dy);
                if anim_idx < 0 || anim_idx as usize >= self.animations.len() {
                    continue;
                }
                if !self.sample_animation(anim_idx as usize, cycle, scratch) {
                    continue;
                }
                // Weight-list mask: bones with weight <= 0 keep bind pose.
                if !seq.weight_list.is_empty() {
                    for (i, slot) in scratch.iter_mut().enumerate() {
                        let w = seq.weight_list.get(i).copied().unwrap_or(1.0);
                        if w <= 0.0 {
                            let bone = &self.tables.bones[i];
                            *slot = BoneTransform {
                                pos: Vec3::from_array(bone.pos),
                                rot: bone_bind_quat(bone.quat, bone.rot),
                            };
                        }
                    }
                }
                if !accumulated {
                    if out.len() != scratch.len() {
                        out.resize(scratch.len(), BoneTransform::IDENTITY);
                    }
                    for (dst, src) in out.iter_mut().zip(scratch.iter()) {
                        dst.pos = src.pos;
                        dst.rot = src.rot;
                    }
                    total_weight = weight;
                    accumulated = true;
                } else {
                    total_weight += weight;
                    let t = weight / total_weight;
                    for (dst, src) in out.iter_mut().zip(scratch.iter()) {
                        dst.pos = dst.pos.lerp(src.pos, t);
                        dst.rot = blend_quat(dst.rot, src.rot, t);
                    }
                }
            }
        }
        accumulated
    }

    /// Convenience: sample a sequence and compute local/world/skinning
    /// matrices in one call.
    pub fn evaluate_sequence(
        &self,
        seq_idx: usize,
        cycle: f32,
        pose_params: &[f32],
    ) -> EvaluatedPose {
        let mut local = Vec::new();
        self.sample_sequence(seq_idx, cycle, pose_params, &mut local);
        let mut world = Vec::new();
        self.compute_world_bones(&local, &mut world);
        let mut skinning = Vec::new();
        self.compute_skinning_matrices(&world, &mut skinning);
        EvaluatedPose {
            local,
            world,
            skinning,
        }
    }

    /// Compose local bone transforms into model-space world matrices.
    pub fn compute_world_bones(&self, local: &[BoneTransform], world: &mut Vec<Mat4>) {
        let num_bones = self.tables.bones.len();
        world.clear();
        world.resize(num_bones, Mat4::IDENTITY);
        for i in 0..num_bones {
            let Some(transform) = local.get(i).copied() else {
                break;
            };
            let local_matrix = transform.matrix();
            let parent = self.tables.bones[i].parent;
            world[i] = if parent >= 0 && (parent as usize) < i {
                world[parent as usize] * local_matrix
            } else {
                local_matrix
            };
        }
    }

    /// Model-space skinning matrices: `world_from_bone * pose_to_bone`.
    pub fn compute_skinning_matrices(&self, world: &[Mat4], out: &mut Vec<Mat4>) {
        let num_bones = self.tables.bones.len();
        out.clear();
        out.reserve(num_bones);
        for i in 0..num_bones {
            let world_m = world.get(i).copied().unwrap_or(Mat4::IDENTITY);
            let p2b = self.pose_to_bone.get(i).copied().unwrap_or(Mat4::IDENTITY);
            out.push(world_m * p2b);
        }
    }

    /// Attachment matrix in model space: `world[local_bone] * local`.
    pub fn attachment_matrix(&self, attachment_idx: usize, world_bones: &[Mat4]) -> Option<Mat4> {
        let attach = self.tables.attachments.get(attachment_idx)?;
        let bone = usize::try_from(attach.local_bone).ok()?;
        let bone_world = *world_bones.get(bone)?;
        Some(bone_world * mat4_from_matrix3x4(&attach.local))
    }

    /// Attachment matrix by attachment name (case-insensitive).
    pub fn attachment_matrix_named(&self, name: &str, world_bones: &[Mat4]) -> Option<Mat4> {
        let idx = self.tables.attachment_index(name)?;
        self.attachment_matrix(idx, world_bones)
    }
}

fn join_material_dir(cd: &str, raw: &str) -> String {
    let cd_n = cd.replace('\\', "/");
    let cd_n = cd_n.trim_matches('/');
    let raw_n = raw.replace('\\', "/");
    let raw_n = raw_n.trim_start_matches('/');
    if raw_n.is_empty() {
        return String::new();
    }
    if cd_n.is_empty() {
        return strip_materials_prefix(raw_n);
    }
    let already = raw_n.len() >= cd_n.len()
        && raw_n
            .get(..cd_n.len())
            .is_some_and(|pre| pre.eq_ignore_ascii_case(cd_n));
    let joined = if already {
        raw_n.to_string()
    } else {
        format!("{cd_n}/{raw_n}")
    };
    strip_materials_prefix(&joined)
}

fn strip_materials_prefix(path: &str) -> String {
    let stripped = match path.get(..10) {
        Some(pre) if pre.eq_ignore_ascii_case("materials/") => &path[10..],
        _ => path,
    };
    stripped.trim_start_matches('/').to_string()
}

fn build_material_candidates(
    raw: &str,
    cd_materials: &[String],
    base_resolved: &str,
    resolved: &str,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |candidate: String| {
        if !candidate.is_empty() && !out.iter().any(|c| c.eq_ignore_ascii_case(&candidate)) {
            out.push(candidate);
        }
    };
    // A LOD0 VTX material replacement changes `resolved` away from the
    // base first-dir join; prefer it first.
    if resolved != base_resolved {
        push(resolved.to_string());
    }
    for cd in cd_materials {
        push(join_material_dir(cd, raw));
    }
    push(base_resolved.to_string());
    push(join_material_dir("", raw));
    out
}

fn normalize_activity(activity: &str) -> String {
    let trimmed = activity.trim();
    let stripped = trimmed
        .strip_prefix("ACT_")
        .or_else(|| trimmed.strip_prefix("act_"))
        .unwrap_or(trimmed);
    stripped.to_ascii_lowercase()
}

/// Resolve + validate one animation section's track chain. Returns `None`
/// when the data location is missing/invalid.
#[allow(clippy::too_many_arguments)]
fn resolve_section(
    source: &StudioTables,
    block: i32,
    index: i32,
    mdl_buffer: u32,
    ani_buffer: Option<u32>,
    mdl_offset: usize,
    buffers: &[Vec<u8>],
    bone_map: Option<&[Option<usize>]>,
    source_bone_base: u32,
    master_bone_count: usize,
    frames: usize,
    require_blend_next: bool,
    stats: &mut ModelStats,
) -> Option<ClipSectionData> {
    if block == -1 {
        return None;
    }
    let (buffer_idx, base) = if block == 0 {
        if index < 0 {
            return None;
        }
        let base = mdl_offset.checked_add(index as usize)?;
        (mdl_buffer, base)
    } else {
        let ani_buf = ani_buffer?;
        let anim_block = source.anim_blocks.get(block as usize)?;
        if index < 0 {
            return None;
        }
        let base = (anim_block.data_start as usize).checked_add(index as usize)?;
        (ani_buf, base)
    };
    let buf = buffers.get(buffer_idx as usize)?;
    if base.checked_add(4)? > buf.len() {
        return None;
    }
    if frames == 0 {
        return None;
    }
    let num_source_bones = source.bones.len();
    let mut tracks: Vec<Option<TrackRef>> = vec![None; master_bone_count];
    let mut cursor = base;
    let mut guard = 0usize;
    while guard <= num_source_bones + 8 {
        guard += 1;
        if cursor.checked_add(4)? > buf.len() {
            stats.bad_tracks += 1;
            break;
        }
        let bone = buf[cursor] as usize;
        let flags = buf[cursor + 1];
        let next = i16::from_le_bytes([buf[cursor + 2], buf[cursor + 3]]);
        // Bone index 255 (or any out-of-range index) is studiomdl's
        // sentinel for "no animation data" (seen on zeroed gesture clips);
        // it terminates the track chain without counting as corruption.
        if bone >= num_source_bones {
            break;
        }
        let info = validate_track(buf, cursor + 4, flags, frames, require_blend_next);
        let mapped = match bone_map {
            Some(map) => map.get(bone).copied().flatten(),
            None => Some(bone),
        };
        if !info {
            stats.bad_tracks += 1;
        } else if let Some(master) = mapped {
            tracks[master] = Some(TrackRef {
                buffer: buffer_idx,
                offset: cursor as u32,
                flags,
                source_bone: source_bone_base + bone as u32,
            });
        }
        if next <= 0 {
            break;
        }
        let Some(next_cursor) = cursor.checked_add(next as usize) else {
            stats.bad_tracks += 1;
            break;
        };
        if next_cursor <= cursor || next_cursor >= buf.len() {
            stats.bad_tracks += 1;
            break;
        }
        cursor = next_cursor;
    }
    if guard > num_source_bones + 8 {
        stats.bad_tracks += 1;
    }
    Some(ClipSectionData { tracks })
}

/// Load all clips of one source model into `clips`, resolving external
/// `.ani` blocks through `read`.
#[allow(clippy::too_many_arguments)]
fn load_source_anims(
    source: &StudioTables,
    mdl_buffer: u32,
    buffers: &mut Vec<Vec<u8>>,
    read: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    clips: &mut Vec<AnimationClip>,
    bone_map: Option<&[Option<usize>]>,
    source_bone_base: u32,
    master_bone_count: usize,
    stats: &mut ModelStats,
) {
    // Resolve the external animation block file lazily (only if referenced).
    let needs_ani = source
        .anims
        .iter()
        .any(|d| d.anim_block > 0 || d.sections.iter().any(|s| s.anim_block > 0))
        || source.anims.iter().any(|d| d.section_frames > 0);
    let mut ani_buffer: Option<u32> = None;
    if needs_ani && !source.anim_block_name.trim().is_empty() {
        let key = normalize_asset_path(&source.anim_block_name);
        match read(&key) {
            Some(bytes) => {
                let idx = buffers.len() as u32;
                buffers.push(bytes);
                ani_buffer = Some(idx);
            }
            None => {
                tracing::warn!("engine-anim: animation block file not found: {key}");
                stats.missing_anim_blocks += 1;
            }
        }
    }
    for desc in &source.anims {
        let num_frames = desc.num_frames.max(0) as u32;
        let section_frames = desc.section_frames.max(0) as u32;
        let mut clip = AnimationClip {
            name: desc.name.clone(),
            fps: desc.fps,
            flags: desc.flags,
            num_frames,
            section_frames,
            sections: Vec::new(),
        };
        if num_frames > 0 {
            if section_frames > 0 {
                let nf = num_frames as usize;
                let sf = section_frames as usize;
                let special_idx = nf / sf + 1;
                let mut sections = Vec::with_capacity(desc.sections.len());
                for (si, section) in desc.sections.iter().enumerate() {
                    // Source samples a sectioned clip in local frames of at
                    // most `section_frames`; the final global frame is
                    // stored in its own one-frame section at `special_idx`
                    // (index `nf/sf + 1`). Determine how many local frames
                    // this section actually serves so validation matches
                    // what the sampler can request.
                    let (frames, require_blend_next) = if si == special_idx {
                        (if nf > sf { 1 } else { 0 }, false)
                    } else {
                        let first = si * sf;
                        if first >= nf {
                            (0, false)
                        } else {
                            let mut end = (first + sf).min(nf);
                            if nf > sf && nf > first && nf - 1 < end {
                                end -= 1;
                            }
                            (end - first, true)
                        }
                    };
                    let resolved = resolve_section(
                        source,
                        section.anim_block,
                        section.anim_index,
                        mdl_buffer,
                        ani_buffer,
                        desc.record_offset,
                        buffers,
                        bone_map,
                        source_bone_base,
                        master_bone_count,
                        frames,
                        require_blend_next,
                        stats,
                    );
                    sections.push(resolved);
                }
                clip.sections = sections;
            } else {
                let resolved = resolve_section(
                    source,
                    desc.anim_block,
                    desc.anim_index,
                    mdl_buffer,
                    ani_buffer,
                    desc.record_offset,
                    buffers,
                    bone_map,
                    source_bone_base,
                    master_bone_count,
                    num_frames as usize,
                    false,
                    stats,
                );
                clip.sections = vec![resolved];
            }
            if !clip.has_data() {
                stats.clips_without_data += 1;
            }
        }
        // All-zero clips carry no tracks by design; not counted as bad.
        clips.push(clip);
    }
}

/// Validate that a track's compressed payload is complete for `frames`
/// local frames. Returns `false` if any offset/stream runs out of bounds.
fn validate_track(
    buf: &[u8],
    data_start: usize,
    flags: u8,
    frames: usize,
    require_blend_next: bool,
) -> bool {
    let mut cursor = data_start;
    // Rotation data.
    if flags & TRACK_RAWROT != 0 {
        if cursor.checked_add(6).is_none_or(|e| e > buf.len()) {
            return false;
        }
        cursor += 6;
    } else if flags & TRACK_RAWROT2 != 0 {
        if cursor.checked_add(8).is_none_or(|e| e > buf.len()) {
            return false;
        }
        cursor += 8;
    } else if flags & TRACK_ANIMROT != 0 {
        if !validate_valueptr(buf, cursor, frames, require_blend_next) {
            return false;
        }
        cursor += 6;
    }
    // Position data.
    if flags & TRACK_RAWPOS != 0 {
        if cursor.checked_add(6).is_none_or(|e| e > buf.len()) {
            return false;
        }
    } else if flags & TRACK_ANIMPOS != 0
        && !validate_valueptr(buf, cursor, frames, require_blend_next)
    {
        return false;
    }
    true
}

fn validate_valueptr(buf: &[u8], ptr_off: usize, frames: usize, require_blend_next: bool) -> bool {
    if ptr_off.checked_add(6).is_none_or(|e| e > buf.len()) {
        return false;
    }
    for axis in 0..3 {
        let rel = i16::from_le_bytes([buf[ptr_off + axis * 2], buf[ptr_off + axis * 2 + 1]]);
        if rel <= 0 {
            continue;
        }
        let Some(start) = ptr_off.checked_add(rel as usize) else {
            return false;
        };
        let last = frames.saturating_sub(1);
        for frame in 0..frames {
            if frame == last && !require_blend_next {
                if extract1_checked(buf, start, frame).is_none() {
                    return false;
                }
            } else if extract2_checked(buf, start, frame).is_none() {
                return false;
            }
        }
    }
    true
}

fn read_i16(buf: &[u8], off: usize) -> Option<i16> {
    let lo = *buf.get(off)?;
    let hi = *buf.get(off + 1)?;
    Some(i16::from_le_bytes([lo, hi]))
}

/// Source `ExtractAnimValue(frame, value, scale, v1, v2)` over a validated
/// RLE stream starting at `start`. Returns scaled `(v1, v2)`; `None` if
/// the stream is out of bounds or terminates early.
fn extract2_checked(buf: &[u8], start: usize, frame: usize) -> Option<(f32, f32)> {
    let mut cursor = start;
    let mut k = frame;
    for _ in 0..512 {
        let valid = usize::from(*buf.get(cursor)?);
        let total = usize::from(*buf.get(cursor + 1)?);
        if total == 0 {
            return None;
        }
        if k < total {
            let value_at =
                |idx: usize| -> Option<f32> { read_i16(buf, cursor + 2 + idx * 2).map(f32::from) };
            let next_block_first = |cursor: usize, valid: usize| -> Option<f32> {
                // Next block starts after header (2) + valid values (2*valid);
                // its first value is 2 bytes after that.
                let next_start = cursor.checked_add(2 + valid * 2)?;
                if next_start.checked_add(2).is_none_or(|e| e > buf.len()) {
                    return None;
                }
                read_i16(buf, next_start + 2).map(f32::from)
            };
            let (v1, v2) = if valid > k {
                let v1 = value_at(k)?;
                if valid > k + 1 {
                    (v1, value_at(k + 1)?)
                } else if total > k + 1 {
                    (v1, v1)
                } else {
                    (v1, next_block_first(cursor, valid)?)
                }
            } else {
                if valid == 0 {
                    return None;
                }
                let v1 = value_at(valid - 1)?;
                if total > k + 1 {
                    (v1, v1)
                } else {
                    (v1, next_block_first(cursor, valid)?)
                }
            };
            return Some((v1, v2));
        }
        k -= total;
        cursor = cursor.checked_add(2 + valid * 2)?;
        if cursor >= buf.len() {
            return None;
        }
    }
    None
}

/// Source single-value `ExtractAnimValue`.
fn extract1_checked(buf: &[u8], start: usize, frame: usize) -> Option<f32> {
    let mut cursor = start;
    let mut k = frame;
    for _ in 0..512 {
        let valid = usize::from(*buf.get(cursor)?);
        let total = usize::from(*buf.get(cursor + 1)?);
        if total == 0 {
            return None;
        }
        if k < total {
            let idx = if valid > k {
                k
            } else if valid > 0 {
                valid - 1
            } else {
                return None;
            };
            let v = read_i16(buf, cursor + 2 + idx * 2)?;
            return Some(f32::from(v));
        }
        k -= total;
        cursor = cursor.checked_add(2 + valid * 2)?;
        if cursor >= buf.len() {
            return None;
        }
    }
    None
}

fn extract_axis(buf: &[u8], ptr_off: usize, rel: i16, frame: usize, scale: f32) -> (f32, f32) {
    if rel <= 0 {
        return (0.0, 0.0);
    }
    let Some(start) = ptr_off.checked_add(rel as usize) else {
        return (0.0, 0.0);
    };
    match extract2_checked(buf, start, frame) {
        Some((v1, v2)) => (v1 * scale, v2 * scale),
        None => (0.0, 0.0),
    }
}

/// Evaluate one bone track at `local_frame` with sub-frame fraction `s`.
/// Returns `None` for malformed data (caller keeps the default pose).
fn evaluate_track(
    bone: &Bone,
    buf: &[u8],
    track: TrackRef,
    local_frame: usize,
    s: f32,
) -> Option<(Vec3, Quat)> {
    let base = track.offset as usize;
    let flags = track.flags;
    let delta = flags & TRACK_DELTA != 0;
    let mut cursor = base.checked_add(4)?;

    // ---- rotation ----
    let raw_rot: Quat = if flags & TRACK_RAWROT != 0 {
        let xs = u16::from_le_bytes([*buf.get(cursor)?, *buf.get(cursor + 1)?]);
        let ys = u16::from_le_bytes([*buf.get(cursor + 2)?, *buf.get(cursor + 3)?]);
        let zsb = u16::from_le_bytes([*buf.get(cursor + 4)?, *buf.get(cursor + 5)?]);
        cursor = cursor.checked_add(6)?;
        decode_quat48(xs, ys, zsb)
    } else if flags & TRACK_RAWROT2 != 0 {
        let b0 = u32::from_le_bytes([
            *buf.get(cursor)?,
            *buf.get(cursor + 1)?,
            *buf.get(cursor + 2)?,
            *buf.get(cursor + 3)?,
        ]);
        let b1 = u32::from_le_bytes([
            *buf.get(cursor + 4)?,
            *buf.get(cursor + 5)?,
            *buf.get(cursor + 6)?,
            *buf.get(cursor + 7)?,
        ]);
        cursor = cursor.checked_add(8)?;
        decode_quat64(b0, b1)
    } else if flags & TRACK_ANIMROT != 0 {
        let ptr = cursor;
        if ptr.checked_add(6).is_none_or(|e| e > buf.len()) {
            return None;
        }
        let mut angles1 = [0.0f32; 3];
        let mut angles2 = [0.0f32; 3];
        for axis in 0..3 {
            let rel = read_i16(buf, ptr + axis * 2)?;
            let scale = bone.rot_scale[axis];
            let (v1, v2) = extract_axis(buf, ptr, rel, local_frame, scale);
            angles1[axis] = if delta { v1 } else { v1 + bone.rot[axis] };
            angles2[axis] = if delta { v2 } else { v2 + bone.rot[axis] };
        }
        cursor = cursor.checked_add(6)?;
        if s > 0.001 {
            if angles1 != angles2 {
                let q1 = quat_from_radian_euler(angles1);
                let q2 = quat_from_radian_euler(angles2);
                blend_quat(q1, q2, s)
            } else {
                quat_from_radian_euler(angles1)
            }
        } else {
            quat_from_radian_euler(angles1)
        }
    } else if delta {
        Quat::IDENTITY
    } else {
        bone_bind_quat(bone.quat, bone.rot)
    };

    // ---- position ----
    let pos: Vec3 = if flags & TRACK_RAWPOS != 0 {
        let bits = [
            u16::from_le_bytes([*buf.get(cursor)?, *buf.get(cursor + 1)?]),
            u16::from_le_bytes([*buf.get(cursor + 2)?, *buf.get(cursor + 3)?]),
            u16::from_le_bytes([*buf.get(cursor + 4)?, *buf.get(cursor + 5)?]),
        ];
        decode_vec48(bits)
    } else if flags & TRACK_ANIMPOS != 0 {
        let ptr = cursor;
        if ptr.checked_add(6).is_none_or(|e| e > buf.len()) {
            return None;
        }
        let mut p = [0.0f32; 3];
        for (axis, slot) in p.iter_mut().enumerate() {
            let rel = read_i16(buf, ptr + axis * 2)?;
            let scale = bone.pos_scale[axis];
            let (v1, v2) = extract_axis(buf, ptr, rel, local_frame, scale);
            let mut value = if s > 0.001 {
                v1 * (1.0 - s) + v2 * s
            } else {
                v1
            };
            if !delta {
                value += bone.pos[axis];
            }
            *slot = value;
        }
        Vec3::from_array(p)
    } else if delta {
        Vec3::ZERO
    } else {
        Vec3::from_array(bone.pos)
    };

    let mut q = normalize_quat(raw_rot);
    if !delta && (bone.flags & BONE_FIXED_ALIGNMENT) != 0 {
        let a = Quat::from_xyzw(
            bone.q_alignment[0],
            bone.q_alignment[1],
            bone.q_alignment[2],
            bone.q_alignment[3],
        );
        if a.length_squared() > 1e-12 {
            q = align_quat(a.normalize(), q);
        }
    }
    Some((pos, q))
}
