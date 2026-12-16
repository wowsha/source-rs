//! Skeleton pose math shared by sampling and runtime instances.
//!
//! Conventions (validated against shipped HL2 MDLs and the Source SDK
//! `matrix3x4_t`/`Quaternion` layouts):
//!
//! * Model space is Hammer Z-up. After animation, HL2 humanoid and
//!   weapon models face **+X** (the sequence poses orient the skeleton;
//!   their bind pose is authored facing -Y, so bind-pose fallback is only
//!   used when an animation is unavailable).
//! * A local bone transform is `translation(pos) * rotation(quat)`
//!   (column vectors). World-from-bone composes parent * local.
//! * Skinning matrices are `world_from_bone * pose_to_bone`, mapping
//!   model-space (bind-pose) VVD vertices into animated model space.
//!   `pose_to_bone` is stored row-major 3x4 in the file and equals the
//!   inverse bind-pose world matrix.

use glam::{Mat4, Quat, Vec3};

/// Flags on `mstudiobone_t.flags`.
pub const BONE_FIXED_ALIGNMENT: i32 = 0x0010_0000;

/// Local bone pose (translation + rotation; Source bones carry no scale).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoneTransform {
    pub pos: Vec3,
    pub rot: Quat,
}

impl BoneTransform {
    pub const IDENTITY: Self = Self {
        pos: Vec3::ZERO,
        rot: Quat::IDENTITY,
    };

    pub fn new(pos: [f32; 3], rot: Quat) -> Self {
        Self {
            pos: Vec3::from_array(pos),
            rot,
        }
    }

    pub fn matrix(self) -> Mat4 {
        Mat4::from_rotation_translation(self.rot, self.pos)
    }

    /// Blend from `self` toward `other` by `t` (positions lerp, rotations
    /// shortest-arc slerp).
    pub fn blend(self, other: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            pos: self.pos.lerp(other.pos, t),
            rot: self.rot.slerp(other.rot, t),
        }
    }
}

/// Radian Euler `(roll, pitch, yaw)` → quaternion (Source `AngleQuaternion`
/// ordering: roll = x, pitch = y, yaw = z).
pub fn quat_from_radian_euler(rot: [f32; 3]) -> Quat {
    let (roll, pitch, yaw) = (rot[0] * 0.5, rot[1] * 0.5, rot[2] * 0.5);
    let (sr, cr) = (roll.sin(), roll.cos());
    let (sp, cp) = (pitch.sin(), pitch.cos());
    let (sy, cy) = (yaw.sin(), yaw.cos());
    let q = Quat::from_xyzw(
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    );
    normalize_quat(q)
}

/// Normalize a quaternion, falling back to identity for degenerate input.
pub fn normalize_quat(q: Quat) -> Quat {
    if q.length_squared().is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Source `QuaternionAlign` + `QuaternionBlend`: hemisphere-align `to`
/// against `from` and normalized-lerp.
pub fn blend_quat(from: Quat, to: Quat, t: f32) -> Quat {
    let mut to = to;
    if from.dot(to) < 0.0 {
        to = Quat::from_xyzw(-to.x, -to.y, -to.z, -to.w);
    }
    normalize_quat(from.lerp(to, t.clamp(0.0, 1.0)))
}

/// Source `QuaternionAlign(base, q)`.
pub fn align_quat(base: Quat, q: Quat) -> Quat {
    if base.dot(q) < 0.0 {
        Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w)
    } else {
        q
    }
}

/// Build a column-vector `Mat4` from a file `matrix3x4_t` (row-major 12
/// floats: three rows of `[r0 r1 r2 tx]`).
pub fn mat4_from_matrix3x4(v: &[f32; 12]) -> Mat4 {
    Mat4::from_cols_array(&[
        v[0], v[4], v[8], 0.0, // column 0
        v[1], v[5], v[9], 0.0, // column 1
        v[2], v[6], v[10], 0.0, // column 2
        v[3], v[7], v[11], 1.0, // translation
    ])
}

/// Bind-pose quaternion from a bone's `quat` field with euler-quaternion
/// fallback when the stored quaternion is degenerate.
pub fn bone_bind_quat(quat: [f32; 4], rot: [f32; 3]) -> Quat {
    let q = Quat::from_xyzw(quat[0], quat[1], quat[2], quat[3]);
    if q.length_squared().is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        quat_from_radian_euler(rot)
    }
}

/// Half-float (IEEE 754 binary16) → f32.
pub fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: value = mant * 2^-24.
            let mut m = mant;
            let mut e = 127u32 - 14;
            while m & 0x0400 == 0 {
                m <<= 1;
                e = e.wrapping_sub(1);
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// Decode a 48-bit quaternion (`Quaternion48`): x/y/z fixed-point plus a
/// reconstructed w with a sign bit.
pub fn decode_quat48(xs: u16, ys: u16, zsb: u16) -> Quat {
    let x = (f32::from(xs) - 32768.0) / 32768.0;
    let y = (f32::from(ys) - 32768.0) / 32768.0;
    let z = (f32::from(zsb & 0x7fff) - 16384.0) / 16384.0;
    let mut w = (1.0 - x * x - y * y - z * z).max(0.0).sqrt();
    if zsb & 0x8000 != 0 {
        w = -w;
    }
    normalize_quat(Quat::from_xyzw(x, y, z, w))
}

/// Decode a 64-bit quaternion (`Quaternion64`): three 21-bit signed
/// components plus a sign bit for w.
pub fn decode_quat64(b0: u32, b1: u32) -> Quat {
    const MASK: u32 = 0x1f_ffff;
    let xs = b0 & MASK;
    let ys = (((b1 & 0x03ff) << 11) | (b0 >> 21)) & MASK;
    let zs = (b1 >> 10) & MASK;
    let sign = if b1 & 0x8000_0000 != 0 { -1.0 } else { 1.0 };
    let scale = 1.0 / 1_048_576.0;
    let x = (xs as f32 - 1_048_576.0) * scale;
    let y = (ys as f32 - 1_048_576.0) * scale;
    let z = (zs as f32 - 1_048_576.0) * scale;
    let w = sign * (1.0 - x * x - y * y - z * z).max(0.0).sqrt();
    normalize_quat(Quat::from_xyzw(x, y, z, w))
}

/// Decode a `Vector48` (three half floats).
pub fn decode_vec48(bits: [u16; 3]) -> Vec3 {
    Vec3::new(
        half_to_f32(bits[0]),
        half_to_f32(bits[1]),
        half_to_f32(bits[2]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quat_from_euler_matches_axis_rotations() {
        // 90 degrees around Z (yaw) maps +X → +Y.
        let q = quat_from_radian_euler([0.0, 0.0, std::f32::consts::FRAC_PI_2]);
        let v = q * Vec3::X;
        assert!((v - Vec3::Y).length() < 1e-5, "{v:?}");
        // 90 degrees around X (roll) maps +Y → +Z.
        let q = quat_from_radian_euler([std::f32::consts::FRAC_PI_2, 0.0, 0.0]);
        let v = q * Vec3::Y;
        assert!((v - Vec3::Z).length() < 1e-5, "{v:?}");
        // 90 degrees around Y (pitch) maps +Z → +X.
        let q = quat_from_radian_euler([0.0, std::f32::consts::FRAC_PI_2, 0.0]);
        let v = q * Vec3::Z;
        assert!((v - Vec3::X).length() < 1e-5, "{v:?}");
    }

    #[test]
    fn matrix3x4_row_major_matches_translation_and_rotation() {
        // Identity rotation with translation (1,2,3).
        let m = mat4_from_matrix3x4(&[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0]);
        let p = m.transform_point3(Vec3::new(4.0, 5.0, 6.0));
        assert!((p - Vec3::new(5.0, 7.0, 9.0)).length() < 1e-6);
        // 90° about Z as rows [0,-1,0; 1,0,0; 0,0,1].
        let m = mat4_from_matrix3x4(&[0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let p = m.transform_point3(Vec3::X);
        assert!((p - Vec3::Y).length() < 1e-6, "{p:?}");
    }

    #[test]
    fn half_and_quat_decoders() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xbc00), -1.0);
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert!((half_to_f32(0x3800) - 0.5).abs() < 1e-6);
        assert!((half_to_f32(0xc000) + 2.0).abs() < 1e-6);
        assert!((half_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);

        // Quaternion48 identity: x = 0x8000, y = 0x8000, z = 0x4000, w positive.
        let q = decode_quat48(0x8000, 0x8000, 0x4000);
        assert!((q - Quat::IDENTITY).length() < 1e-5, "{q:?}");
        // Quaternion64 identity: x = y = z = 0x100000.
        let b0 = 0x10_0000u32;
        let b1 = ((0x10_0000u32 >> 11) & 0x03ff) | ((0x10_0000u32) << 10);
        let q = decode_quat64(b0, b1);
        assert!((q.length() - 1.0).abs() < 1e-5);
        assert!((q - Quat::IDENTITY).length() < 1e-4, "{q:?}");
        let p = decode_vec48([0x3c00, 0x3800, 0xc000]);
        assert!((p - Vec3::new(1.0, 0.5, -2.0)).length() < 1e-6);
    }
}
