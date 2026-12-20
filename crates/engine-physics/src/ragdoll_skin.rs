//! Physics→skeleton rigid skinning bridge for ragdolled NPCs.
//!
//! The physics ragdoll is a small set of rigid bodies (pelvis, chest, head,
//! arms, legs) while a studio model has many animated bones. This module
//! provides the canonical ragdoll part kinds, snapshots of rest/current part
//! transforms from a [`Ragdoll`], and a [`RagdollSkinRig`] that binds model
//! bones to ragdoll parts and produces world-space skinning matrices for each
//! frame.
//!
//! Bone-to-part assignment is model-specific and lives with the animation
//! model cache. The bridge only needs a part index per bone plus the
//! model-space reference bone transforms and `pose_to_bone` matrices. At bind
//! time each bone's rigid attachment is computed from the ragdoll's rest
//! transforms and the reference pose:
//!
//! `attachment_i = rest_part_i^-1 * model_rest * reference_bone_i * pose_to_bone_i`
//!
//! and per frame the world-space skinning matrix is
//!
//! `current_part_i * attachment_i`.
//!
//! All transforms are normalized to rigid (unit-scale rotation + finite
//! translation) so malformed or scaled physics/pose inputs cannot explode the
//! mesh. Parts missing from a ragdoll (e.g. legs of a torso-only ragdoll) fall
//! back along the part hierarchy (limb → parent → pelvis).

use glam::{Mat4, Quat, Vec3};

use crate::ragdoll::Ragdoll;
use crate::world::PhysicsWorld;

/// Number of canonical ragdoll part kinds.
pub const RAGDOLL_PART_COUNT: usize = 11;

/// Canonical body-part slots of the physics ragdoll (ordered for indexing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RagdollPartKind {
    Pelvis = 0,
    Chest,
    Head,
    UpperArmL,
    LowerArmL,
    UpperArmR,
    LowerArmR,
    UpperLegL,
    LowerLegL,
    UpperLegR,
    LowerLegR,
}

impl RagdollPartKind {
    pub const ALL: [Self; RAGDOLL_PART_COUNT] = [
        Self::Pelvis,
        Self::Chest,
        Self::Head,
        Self::UpperArmL,
        Self::LowerArmL,
        Self::UpperArmR,
        Self::LowerArmR,
        Self::UpperLegL,
        Self::LowerLegL,
        Self::UpperLegR,
        Self::LowerLegR,
    ];

    /// Physics part name (`RagdollPart::name`) → canonical kind.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "pelvis" => Some(Self::Pelvis),
            "chest" => Some(Self::Chest),
            "head" => Some(Self::Head),
            "upper_arm_l" => Some(Self::UpperArmL),
            "lower_arm_l" => Some(Self::LowerArmL),
            "upper_arm_r" => Some(Self::UpperArmR),
            "lower_arm_r" => Some(Self::LowerArmR),
            "upper_leg_l" => Some(Self::UpperLegL),
            "lower_leg_l" => Some(Self::LowerLegL),
            "upper_leg_r" => Some(Self::UpperLegR),
            "lower_leg_r" => Some(Self::LowerLegR),
            _ => None,
        }
    }

    pub fn from_index(index: usize) -> Option<Self> {
        Self::ALL.get(index).copied()
    }

    pub fn index(self) -> usize {
        self as usize
    }

    /// Canonical physics part name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Pelvis => "pelvis",
            Self::Chest => "chest",
            Self::Head => "head",
            Self::UpperArmL => "upper_arm_l",
            Self::LowerArmL => "lower_arm_l",
            Self::UpperArmR => "upper_arm_r",
            Self::LowerArmR => "lower_arm_r",
            Self::UpperLegL => "upper_leg_l",
            Self::LowerLegL => "lower_leg_l",
            Self::UpperLegR => "upper_leg_r",
            Self::LowerLegR => "lower_leg_r",
        }
    }

    /// Parent slot used when this part has no physics body for a ragdoll
    /// (e.g. torso-only ragdolls have no legs).
    pub fn fallback_parent(self) -> Option<Self> {
        match self {
            Self::Pelvis => None,
            Self::Chest | Self::Head => Some(Self::Pelvis),
            Self::UpperArmL | Self::LowerArmL => Some(Self::Chest),
            Self::UpperArmR | Self::LowerArmR => Some(Self::Chest),
            Self::UpperLegL | Self::LowerLegL => Some(Self::Pelvis),
            Self::UpperLegR | Self::LowerLegR => Some(Self::Pelvis),
        }
    }
}

/// Rest (spawn) and current (simulated) world transform of one ragdoll part.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RagdollPartPose {
    pub rest_world: Mat4,
    pub current_world: Mat4,
}

/// Snapshot of all canonical ragdoll parts for one ragdoll.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RagdollPose {
    pub parts: [Option<RagdollPartPose>; RAGDOLL_PART_COUNT],
}

impl Default for RagdollPose {
    fn default() -> Self {
        Self {
            parts: [None; RAGDOLL_PART_COUNT],
        }
    }
}

fn vec3_is_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn quat_is_finite(q: Quat) -> bool {
    q.x.is_finite() && q.y.is_finite() && q.z.is_finite() && q.w.is_finite()
}

fn mat4_is_finite(m: Mat4) -> bool {
    m.to_cols_array().iter().all(|v| v.is_finite())
}

/// Rigid transform from a physics body position/rotation, normalizing the
/// quaternion and rejecting non-finite values.
pub fn rigid_transform(position: Vec3, rotation: Quat) -> Mat4 {
    let position = if vec3_is_finite(position) {
        position
    } else {
        Vec3::ZERO
    };
    let rotation = if quat_is_finite(rotation) && rotation.length_squared() > 1e-12 {
        rotation.normalize()
    } else {
        Quat::IDENTITY
    };
    Mat4::from_rotation_translation(rotation, position)
}

/// Strip scale/shear from a transform, keeping a finite translation and an
/// orthonormal right-handed rotation basis. Non-finite matrices become
/// identity. All-zero/parallel bases collapse to a translation-only matrix.
pub fn normalize_rigid_transform(m: Mat4) -> Mat4 {
    if !mat4_is_finite(m) {
        return Mat4::IDENTITY;
    }
    let t = m.w_axis.truncate();
    let t = if vec3_is_finite(t) { t } else { Vec3::ZERO };
    let x_raw = m.x_axis.truncate();
    let y_raw = m.y_axis.truncate();
    if x_raw.length_squared() <= 1e-12 || y_raw.length_squared() <= 1e-12 {
        return Mat4::from_translation(t);
    }
    let x = x_raw.normalize();
    let mut y = y_raw - x * x.dot(y_raw);
    if y.length_squared() <= 1e-12 {
        let alt = if x.dot(Vec3::Z).abs() < 0.9 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        y = alt - x * x.dot(alt);
    }
    if y.length_squared() <= 1e-12 {
        return Mat4::from_translation(t);
    }
    let y = y.normalize();
    let z = x.cross(y).normalize_or_zero();
    if !vec3_is_finite(z) || z.length_squared() <= 1e-12 {
        return Mat4::from_translation(t);
    }
    Mat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), t.extend(1.0))
}

impl Ragdoll {
    /// Snapshot the rest and current world transforms of all canonical parts.
    /// Parts without a matching canonical name are ignored; missing body
    /// states fall back to the rest transform so the pose stays finite.
    pub fn pose(&self, world: &PhysicsWorld) -> RagdollPose {
        let mut pose = RagdollPose::default();
        for part in &self.parts {
            let Some(kind) = RagdollPartKind::from_name(part.name) else {
                continue;
            };
            let rest_world = normalize_rigid_transform(part.rest_transform);
            let current_world = world
                .body_state(part.body)
                .map(|state| rigid_transform(state.position, state.rotation))
                .unwrap_or(rest_world);
            pose.parts[kind.index()] = Some(RagdollPartPose {
                rest_world,
                current_world,
            });
        }
        pose
    }
}

/// Per-bone rigid attachments binding every model bone to a ragdoll part.
#[derive(Debug, Clone)]
pub struct RagdollSkinRig {
    /// Resolved canonical part index per bone (after missing-part fallback).
    bone_parts: Vec<u8>,
    /// Rigid bind-space→part-local transform per bone (already includes
    /// `pose_to_bone`), normalized to unit scale.
    bone_attachments: Vec<Mat4>,
}

impl RagdollSkinRig {
    /// Build rigid bone attachments.
    ///
    /// * `bone_parts` — canonical [`RagdollPartKind`] index per model bone.
    /// * `reference_model_bones` — model-space reference-pose world-from-bone
    ///   matrices (for example the model's `ACT_DIERAGDOLL` pose).
    /// * `pose_to_bone` — inverse bind matrices per bone (`StudioModel`).
    /// * `model_rest_transform` — model→world matrix at ragdoll spawn.
    /// * `rest_parts` — ragdoll pose snapshot (only `rest_world` is read).
    ///
    /// Returns `None` when there are no bones or no usable pelvis part.
    pub fn bind(
        bone_parts: &[u8],
        reference_model_bones: &[Mat4],
        pose_to_bone: &[Mat4],
        model_rest_transform: Mat4,
        rest_parts: &RagdollPose,
    ) -> Option<Self> {
        if bone_parts.is_empty() {
            return None;
        }
        let model_rest = normalize_rigid_transform(model_rest_transform);
        let mut resolved_parts = Vec::with_capacity(bone_parts.len());
        let mut attachments = Vec::with_capacity(bone_parts.len());
        for (index, &raw_part) in bone_parts.iter().enumerate() {
            let mut kind = RagdollPartKind::from_index(usize::from(raw_part))
                .unwrap_or(RagdollPartKind::Pelvis);
            // Resolve to a part present in this ragdoll (limb → parent → pelvis).
            let mut guard = 0usize;
            while rest_parts
                .parts
                .get(kind.index())
                .and_then(|part| *part)
                .is_none()
            {
                kind = kind.fallback_parent()?;
                guard += 1;
                if guard > RAGDOLL_PART_COUNT {
                    return None;
                }
            }
            let rest_part = rest_parts.parts.get(kind.index()).and_then(|part| *part)?;
            let rest_world = normalize_rigid_transform(rest_part.rest_world);
            if !mat4_is_finite(rest_world) {
                return None;
            }
            let rest_inverse = rest_world.inverse();
            if !mat4_is_finite(rest_inverse) {
                return None;
            }
            let reference = reference_model_bones
                .get(index)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let p2b = pose_to_bone.get(index).copied().unwrap_or(Mat4::IDENTITY);
            let reference = normalize_rigid_transform(reference);
            let p2b = normalize_rigid_transform(p2b);
            let attachment = normalize_rigid_transform(rest_inverse * model_rest * reference * p2b);
            resolved_parts.push(kind.index() as u8);
            attachments.push(attachment);
        }
        Some(Self {
            bone_parts: resolved_parts,
            bone_attachments: attachments,
        })
    }

    pub fn bone_count(&self) -> usize {
        self.bone_parts.len()
    }

    /// Compute current world-space skinning matrices into `out` (cleared
    /// first). Every produced matrix is finite and unit-scale.
    pub fn skinning_matrices(&self, current_parts: &RagdollPose, out: &mut Vec<Mat4>) {
        out.clear();
        out.reserve(self.bone_parts.len());
        for (index, &part_index) in self.bone_parts.iter().enumerate() {
            let current = current_parts
                .parts
                .get(usize::from(part_index))
                .and_then(|part| *part)
                .map(|part| part.current_world)
                .unwrap_or(Mat4::IDENTITY);
            let current = normalize_rigid_transform(current);
            let attachment = self
                .bone_attachments
                .get(index)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            out.push(normalize_rigid_transform(current * attachment));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose_with(parts: &[(RagdollPartKind, Mat4, Mat4)]) -> RagdollPose {
        let mut pose = RagdollPose::default();
        for &(kind, rest_world, current_world) in parts {
            pose.parts[kind.index()] = Some(RagdollPartPose {
                rest_world,
                current_world,
            });
        }
        pose
    }

    #[test]
    fn part_names_roundtrip_and_missing_limbs_fall_back_to_pelvis() {
        for kind in RagdollPartKind::ALL {
            assert_eq!(RagdollPartKind::from_name(kind.name()), Some(kind));
            assert_eq!(RagdollPartKind::from_index(kind.index()), Some(kind));
        }
        assert_eq!(RagdollPartKind::from_name("nope"), None);
        assert_eq!(RagdollPartKind::from_index(RAGDOLL_PART_COUNT), None);

        // Torso-only pose: only torso/head/arms exist; legs resolve to pelvis.
        let rest = pose_with(&[
            (RagdollPartKind::Pelvis, Mat4::IDENTITY, Mat4::IDENTITY),
            (RagdollPartKind::Chest, Mat4::IDENTITY, Mat4::IDENTITY),
            (RagdollPartKind::Head, Mat4::IDENTITY, Mat4::IDENTITY),
        ]);
        let bones = [
            RagdollPartKind::Pelvis.index() as u8,
            RagdollPartKind::Chest.index() as u8,
            RagdollPartKind::UpperLegL.index() as u8,
            RagdollPartKind::LowerLegR.index() as u8,
        ];
        let references = [
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::Z * 10.0),
            Mat4::from_translation(Vec3::new(3.0, 3.0, 0.0)),
            Mat4::from_translation(Vec3::new(-3.0, -3.0, 0.0)),
        ];
        let p2b = [Mat4::IDENTITY; 4];
        let rig =
            RagdollSkinRig::bind(&bones, &references, &p2b, Mat4::IDENTITY, &rest).expect("bind");
        assert_eq!(rig.bone_count(), 4);
        // Move only the pelvis: every fallback leg bone follows it while
        // preserving its reference offset.
        let current = pose_with(&[(
            RagdollPartKind::Pelvis,
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(7.0, 0.0, 0.0)),
        )]);
        let mut matrices = Vec::new();
        rig.skinning_matrices(&current, &mut matrices);
        assert_eq!(matrices.len(), 4);
        assert!(
            matrices
                .iter()
                .all(|m| mat4_is_finite(*m) && m.to_cols_array().iter().all(|v| v.is_finite()))
        );
        let moved = matrices[2].transform_point3(Vec3::ZERO);
        assert!(
            (moved - Vec3::new(10.0, 3.0, 0.0)).length() < 1e-4,
            "{moved:?}"
        );
    }

    #[test]
    fn rigid_bind_matches_reference_at_rest_and_follows_part_motion() {
        // Reference skeleton has a pelvis bone at the model origin and a chest
        // bone at model (0, 0, 10). The chest bone's inverse bind matrix maps
        // model space back to the bone, so skinning matrices move vertices.
        let rest_parts = pose_with(&[
            (RagdollPartKind::Pelvis, Mat4::IDENTITY, Mat4::IDENTITY),
            (
                RagdollPartKind::Chest,
                Mat4::from_translation(Vec3::Z * 10.0),
                Mat4::from_translation(Vec3::Z * 10.0),
            ),
        ]);
        let references = [Mat4::IDENTITY, Mat4::from_translation(Vec3::Z * 10.0)];
        let p2b = [Mat4::IDENTITY, Mat4::from_translation(-Vec3::Z * 10.0)];
        let parts = [0u8, RagdollPartKind::Chest.index() as u8];
        let rig = RagdollSkinRig::bind(&parts, &references, &p2b, Mat4::IDENTITY, &rest_parts)
            .expect("bind");
        let mut matrices = Vec::new();
        rig.skinning_matrices(&rest_parts, &mut matrices);
        assert_eq!(matrices.len(), 2);
        // At rest the chest skinning matrix is identity (bind pose preserved).
        let p = matrices[1].transform_point3(Vec3::new(0.0, 0.0, 10.0));
        assert!((p - Vec3::new(0.0, 0.0, 10.0)).length() < 1e-4, "{p:?}");

        // Translate the chest part +5 X while leaving the rest transform as-is.
        let current = pose_with(&[
            (RagdollPartKind::Pelvis, Mat4::IDENTITY, Mat4::IDENTITY),
            (
                RagdollPartKind::Chest,
                Mat4::from_translation(Vec3::Z * 10.0),
                Mat4::from_translation(Vec3::new(5.0, 0.0, 10.0)),
            ),
        ]);
        rig.skinning_matrices(&current, &mut matrices);
        let p = matrices[1].transform_point3(Vec3::new(0.0, 0.0, 10.0));
        assert!((p - Vec3::new(5.0, 0.0, 10.0)).length() < 1e-4, "{p:?}");
        for m in &matrices {
            let cols = m.to_cols_array();
            assert!(cols.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn normalization_strips_scale_rejects_nonfinite_and_keeps_finite_skinning() {
        let scaled = Mat4::from_translation(Vec3::new(4.0, -2.0, 9.0))
            * Mat4::from_rotation_z(0.4)
            * Mat4::from_scale(Vec3::new(25.0, 3.0, 100.0));
        let normalized = normalize_rigid_transform(scaled);
        for axis in [normalized.x_axis, normalized.y_axis, normalized.z_axis] {
            let v = axis.truncate();
            assert!((v.length() - 1.0).abs() < 1e-4, "not unit scale: {v:?}");
        }
        assert!((normalized.w_axis.truncate() - Vec3::new(4.0, -2.0, 9.0)).length() < 1e-4);
        let bad = Mat4::from_cols_array(&[f32::NAN; 16]);
        assert_eq!(normalize_rigid_transform(bad), Mat4::IDENTITY);

        // A scaled/NaN current part pose still yields unit-scale finite bone
        // matrices instead of exploding the mesh.
        let rest_parts = pose_with(&[
            (RagdollPartKind::Pelvis, Mat4::IDENTITY, Mat4::IDENTITY),
            (
                RagdollPartKind::Chest,
                Mat4::from_translation(Vec3::Z * 10.0),
                Mat4::from_translation(Vec3::Z * 10.0),
            ),
        ]);
        let references = [Mat4::IDENTITY, Mat4::from_translation(Vec3::Z * 10.0)];
        let p2b = [Mat4::IDENTITY, Mat4::from_translation(-Vec3::Z * 10.0)];
        let rig = RagdollSkinRig::bind(
            &[0, RagdollPartKind::Chest.index() as u8],
            &references,
            &p2b,
            Mat4::IDENTITY,
            &rest_parts,
        )
        .expect("bind");
        let current = pose_with(&[
            (RagdollPartKind::Pelvis, Mat4::IDENTITY, Mat4::IDENTITY),
            (
                RagdollPartKind::Chest,
                Mat4::from_translation(Vec3::Z * 10.0),
                scaled,
            ),
        ]);
        let mut matrices = Vec::new();
        rig.skinning_matrices(&current, &mut matrices);
        assert_eq!(matrices.len(), 2);
        for m in &matrices {
            assert!(mat4_is_finite(*m));
            for axis in [m.x_axis, m.y_axis, m.z_axis] {
                let v = axis.truncate();
                assert!((v.length() - 1.0).abs() < 1e-4, "scale leaked: {v:?}");
            }
        }
        let current_bad = pose_with(&[(
            RagdollPartKind::Pelvis,
            Mat4::IDENTITY,
            Mat4::from_cols_array(&[f32::NAN; 16]),
        )]);
        rig.skinning_matrices(&current_bad, &mut matrices);
        assert!(matrices.iter().all(|m| mat4_is_finite(*m)));
        assert!(
            rigid_transform(
                Vec3::new(f32::NAN, 0.0, 0.0),
                Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0)
            )
            .to_cols_array()
            .iter()
            .all(|v| v.is_finite())
        );
    }
}
