//! Source entity spawn transforms: the SDK `AngleMatrix` convention.
//!
//! Entity `angles` keys are QAngle degrees `(pitch, yaw, roll)`. The
//! rotation is `R = Rz(yaw) · Ry(pitch) · Rx(roll)` — right-handed
//! rotations about the Source axes (+X forward, +Y left, +Z up),
//! applied roll first, then pitch, then yaw (the SDK comment in
//! `AngleMatrix` reads `matrix = (YAW * PITCH) * ROLL`). Roll is about
//! the forward (+X) axis, pitch about the post-yaw left (+Y) axis
//! with the Source sign: positive pitch looks *down*, so pitch +90
//! maps +X to -Z. Yaw is about +Z: yaw +90 maps +X to +Y.
//!
//! Formulas are the SDK's, from `AngleMatrix` in
//! `ref/source-sdk-2013/src/mathlib/mathlib_base.cpp`: with
//! `sp/cp`, `sy/cy`, `sr/cr` the sin/cos of pitch/yaw/roll, the
//! columns of R (the images of +X/+Y/+Z, i.e. forward/left/up) are
//! those listed in [`entity_angle_matrix`]. Verified by the tests
//! below, including composition-order discriminators that a wrong
//! multiplication order fails.

use glam::{Mat3, Mat4, Vec3};

/// Source `AngleMatrix` rotation for QAngle `pitch_yaw_roll` =
/// `[pitch, yaw, roll]` in degrees, as a [`Mat4`] with zero
/// translation. Columns are the images of the +X/+Y/+Z axes:
/// `R = Rz(yaw) · Ry(pitch) · Rx(roll)` (see module docs).
pub fn entity_angle_matrix(pitch_yaw_roll: [f32; 3]) -> Mat4 {
    Mat4::from_mat3(entity_rotation(pitch_yaw_roll))
}

/// Rotation part of [`entity_angle_matrix`] as a [`Mat3`].
pub(crate) fn entity_rotation(pitch_yaw_roll: [f32; 3]) -> Mat3 {
    let (sp, cp) = pitch_yaw_roll[0].to_radians().sin_cos();
    let (sy, cy) = pitch_yaw_roll[1].to_radians().sin_cos();
    let (sr, cr) = pitch_yaw_roll[2].to_radians().sin_cos();
    Mat3::from_cols(
        Vec3::new(cp * cy, cp * sy, -sp),
        Vec3::new(sp * sr * cy - cr * sy, sp * sr * sy + cr * cy, sr * cp),
        Vec3::new(sp * cr * cy + sr * sy, sp * cr * sy - sr * cy, cr * cp),
    )
}

/// Full spawn transform `T(origin) · R(pitch_yaw_roll)`: local point
/// `x` maps to `R·x + origin`, the placement Source applies to brush
/// model geometry (`x_local` is model space, e.g. a `func_*` model's
/// stored vertices) and to entity-attached geometry generally.
pub fn entity_transform(origin: [f32; 3], pitch_yaw_roll: [f32; 3]) -> Mat4 {
    let mut mat = entity_angle_matrix(pitch_yaw_roll);
    mat.w_axis = Vec3::from_array(origin).extend(1.0);
    mat
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(pitch_yaw_roll: [f32; 3], v: Vec3) -> Vec3 {
        entity_angle_matrix(pitch_yaw_roll).transform_vector3(v)
    }

    #[test]
    fn identity_angles_are_identity() {
        let m = entity_angle_matrix([0.0, 0.0, 0.0]);
        assert_eq!(m, Mat4::IDENTITY);
        let t = entity_transform([10.0, 20.0, 30.0], [0.0, 0.0, 0.0]);
        assert_eq!(
            t.transform_point3(Vec3::new(1.0, 2.0, 3.0)),
            Vec3::new(11.0, 22.0, 33.0)
        );
    }

    #[test]
    fn yaw90_pitch90_roll90_axis_images() {
        // Yaw about +Z: +X -> +Y, +Y -> -X, +Z unchanged.
        assert!((image([0.0, 90.0, 0.0], Vec3::X) - Vec3::Y).length() < 1e-6);
        assert!((image([0.0, 90.0, 0.0], Vec3::Y) + Vec3::X).length() < 1e-6);
        assert!((image([0.0, 90.0, 0.0], Vec3::Z) - Vec3::Z).length() < 1e-6);
        // Pitch +90 looks down: +X -> -Z, +Z -> +X.
        assert!((image([90.0, 0.0, 0.0], Vec3::X) + Vec3::Z).length() < 1e-6);
        assert!((image([90.0, 0.0, 0.0], Vec3::Z) - Vec3::X).length() < 1e-6);
        // Roll about +X: +Y -> +Z, +Z -> -Y.
        assert!((image([0.0, 0.0, 90.0], Vec3::Y) - Vec3::Z).length() < 1e-6);
        assert!((image([0.0, 0.0, 90.0], Vec3::Z) + Vec3::Y).length() < 1e-6);
    }

    #[test]
    fn composition_order_is_yaw_pitch_roll() {
        // R = Rz(yaw)·Ry(pitch)·Rx(roll): with yaw=pitch=90, +X first
        // pitches to -Z, which yaw (about Z) leaves alone -> -Z. The
        // opposite order (pitch applied last) would give Ry90·(0,1,0)
        // = +Y instead.
        assert!(
            (image([90.0, 90.0, 0.0], Vec3::X) + Vec3::Z).length() < 1e-6,
            "yaw90·pitch90 must map +X to -Z"
        );
        // With yaw=roll=90, +Y first rolls to +Z, yaw leaves it -> +Z.
        // Roll-last order would give Rx90·(-1,0,0) = -X.
        assert!(
            (image([0.0, 90.0, 90.0], Vec3::Y) - Vec3::Z).length() < 1e-6,
            "yaw90·roll90 must map +Y to +Z"
        );
    }

    #[test]
    fn mixed_rotation_is_rigid_and_matches_hand_computation() {
        // Hand-computed from the SDK column formulas for
        // pitch=30, yaw=40, roll=50 (degrees):
        // col0 = (cp·cy, cp·sy, -sp).
        let (sp, cp) = 30f32.to_radians().sin_cos();
        let (sy, cy) = 40f32.to_radians().sin_cos();
        let (sr, cr) = 50f32.to_radians().sin_cos();
        let expect_x = Vec3::new(cp * cy, cp * sy, -sp);
        let got = image([30.0, 40.0, 50.0], Vec3::X);
        assert!(
            (got - expect_x).length() < 1e-6,
            "col0 {got:?} vs {expect_x:?}"
        );
        let m = entity_rotation([30.0, 40.0, 50.0]);
        assert!(
            (m.determinant() - 1.0).abs() < 1e-5,
            "det {}",
            m.determinant()
        );
        assert!(
            ((m * Vec3::X).length() - 1.0).abs() < 1e-6,
            "col0 must stay unit length"
        );
        let _ = (sr, cr);
    }

    #[test]
    fn transform_applies_rotation_then_translation() {
        // Yaw 90 about origin (10,20,30): (1,0,0) -> +Y offset.
        let t = entity_transform([10.0, 20.0, 30.0], [0.0, 90.0, 0.0]);
        let got = t.transform_point3(Vec3::new(1.0, 0.0, 0.0));
        assert!(
            (got - Vec3::new(10.0, 21.0, 30.0)).length() < 1e-5,
            "got {got:?}"
        );
        // The origin itself is fixed by the rotation part.
        assert_eq!(t.transform_point3(Vec3::ZERO), Vec3::new(10.0, 20.0, 30.0));
    }
}
