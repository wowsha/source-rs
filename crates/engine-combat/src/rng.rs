//! Deterministic RNG + spread sampling for combat.
//!
//! Combat must be reproducible in headless tests: every random spread,
//! recoil yaw kick and pellet direction comes from one seeded generator
//! owned by `CombatState`. No `rand` dependency, no OS entropy.

use glam::Vec3;

/// SplitMix64-based generator. Small, fast, deterministic across platforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CombatRng {
    state: u64,
}

impl CombatRng {
    /// Default seed used by [`CombatRng::default`] / `CombatState::new`.
    pub const DEFAULT_SEED: u64 = 0x51A7_2026_1216_C0DE;

    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        // Top 24 bits -> exact dyadic steps in [0, 1).
        ((self.next_u64() >> 40) as u32 as f32) / ((1u32 << 24) as f32)
    }

    /// Uniform `f32` in `[-1, 1)`.
    pub fn sym_f32(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    /// Uniform point inside the unit disk `x^2 + y^2 <= 1`.
    pub fn unit_disk(&mut self) -> [f32; 2] {
        let radius = self.next_f32().sqrt();
        let theta = self.next_f32() * std::f32::consts::TAU;
        [radius * theta.cos(), radius * theta.sin()]
    }
}

impl Default for CombatRng {
    fn default() -> Self {
        Self::new(Self::DEFAULT_SEED)
    }
}

/// Build an orthonormal basis (right, up) for a view direction.
///
/// Uses world +Z as the up hint; falls back to +Y when looking straight
/// up/down. `right` is the player's screen-right: at yaw 0 facing +X,
/// right is -Y (matching the viewer camera convention).
pub fn view_basis(forward: Vec3) -> (Vec3, Vec3) {
    let f = forward.normalize_or_zero();
    let f = if f.length_squared() < 0.5 { Vec3::X } else { f };
    let mut right = f.cross(Vec3::Z);
    if right.length_squared() < 1e-8 {
        right = f.cross(Vec3::Y);
    }
    let right = right.normalize();
    let up = right.cross(f).normalize();
    (right, up)
}

/// Apply a cone spread to `forward`.
///
/// `half_angle_deg` is the cone half-angle: the direction is nudged by a
/// uniformly random point inside the disk of radius `tan(half_angle)` in
/// the plane perpendicular to `forward`. Zero / non-finite spread returns
/// the normalized forward unchanged and consumes no RNG state.
pub fn spread_direction(forward: Vec3, half_angle_deg: f32, rng: &mut CombatRng) -> Vec3 {
    let f = forward.normalize_or_zero();
    let f = if f.length_squared() < 0.5 { Vec3::X } else { f };
    if !(half_angle_deg.is_finite() && half_angle_deg > 0.0) {
        return f;
    }
    let (right, up) = view_basis(f);
    let tan = half_angle_deg.to_radians().tan();
    let [dx, dy] = rng.unit_disk();
    (f + right * (tan * dx) + up * (tan * dy)).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_in_range() {
        let mut a = CombatRng::new(42);
        let mut b = CombatRng::new(42);
        for _ in 0..64 {
            let x = a.next_f32();
            assert_eq!(x.to_bits(), b.next_f32().to_bits());
            assert!((0.0..1.0).contains(&x));
        }
        let mut c = CombatRng::new(43);
        assert_ne!(a.next_u64(), c.next_u64());
        for _ in 0..64 {
            let [x, y] = a.unit_disk();
            assert!(x * x + y * y <= 1.0001);
        }
    }

    #[test]
    fn spread_zero_is_forward_and_nonzero_stays_in_cone() {
        let mut rng = CombatRng::new(7);
        let f = Vec3::new(1.0, 0.0, 0.0);
        assert_eq!(spread_direction(f, 0.0, &mut rng), f);
        let half = 5.0f32;
        let cos_limit = half.to_radians().cos() - 1e-4;
        for _ in 0..200 {
            let d = spread_direction(f, half, &mut rng);
            assert!((d.length() - 1.0).abs() < 1e-5);
            assert!(d.dot(f) >= cos_limit, "dot {} < {}", d.dot(f), cos_limit);
            assert!(d.y.abs() < 0.2 && d.z.abs() < 0.2);
        }
    }

    #[test]
    fn view_basis_is_right_handed_and_handles_vertical() {
        let (right, up) = view_basis(Vec3::X);
        assert!((right - Vec3::NEG_Y).length() < 1e-6);
        assert!((up - Vec3::Z).length() < 1e-6);
        let (r2, u2) = view_basis(Vec3::Z);
        assert!(r2.is_normalized() && u2.is_normalized());
        assert!(r2.dot(u2).abs() < 1e-6);
    }
}
