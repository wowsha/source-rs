//! Source entity angle conventions (`pitch, yaw, roll` QAngle degrees).
//!
//! Same convention as `engine-world::transform` (SDK `AngleMatrix`):
//! `R = Rz(yaw) * Ry(pitch) * Rx(roll)` in a Z-up, +X-forward right-handed
//! world. Kept local so `engine-entities` stays independent of the world
//! crates (it only needs `asset-bsp` for map parsing).

use glam::{Mat3, Mat4, Vec3};

pub fn entity_rotation(pitch_yaw_roll: [f32; 3]) -> Mat3 {
    let (sp, cp) = pitch_yaw_roll[0].to_radians().sin_cos();
    let (sy, cy) = pitch_yaw_roll[1].to_radians().sin_cos();
    let (sr, cr) = pitch_yaw_roll[2].to_radians().sin_cos();
    Mat3::from_cols(
        Vec3::new(cp * cy, cp * sy, -sp),
        Vec3::new(sp * sr * cy - cr * sy, sp * sr * sy + cr * cy, sr * cp),
        Vec3::new(sp * cr * cy + sr * sy, sp * cr * sy - sr * cy, cr * cp),
    )
}

/// Forward (+X) image of a QAngle, i.e. `AngleVectors` forward vector.
pub fn angle_forward(pitch_yaw_roll: [f32; 3]) -> Vec3 {
    entity_rotation(pitch_yaw_roll).x_axis
}

/// Full spawn transform `T(origin) * R(pitch, yaw, roll)`.
pub fn entity_transform(origin: [f32; 3], pitch_yaw_roll: [f32; 3]) -> Mat4 {
    let mut mat = Mat4::from_mat3(entity_rotation(pitch_yaw_roll));
    mat.w_axis = Vec3::from_array(origin).extend(1.0);
    mat
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaw_90_maps_forward_to_plus_y() {
        let f = angle_forward([0.0, 90.0, 0.0]);
        assert!((f - Vec3::Y).length() < 1e-5, "{f:?}");
        let m = entity_transform([10.0, 20.0, 30.0], [0.0, 90.0, 0.0]);
        let p = m.transform_point3(Vec3::X);
        assert!((p - Vec3::new(10.0, 21.0, 30.0)).length() < 1e-4);
    }

    #[test]
    fn movedir_angles_match_forward() {
        // (0,180,0) -> -X, the common "movedir" encoding on HL2 doors.
        let d = angle_forward([0.0, 180.0, 0.0]);
        assert!((d + Vec3::X).length() < 1e-5, "{d:?}");
    }
}
