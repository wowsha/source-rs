//! Deterministic lifetime + view-visibility despawning helpers.
//!
//! Destroyed objects, debris and ragdolls should not clutter the map forever.
//! [`DespawnTracker`] advances a deterministic age/unseen timer and reports
//! when an object should be removed: either after its maximum lifetime, or
//! once it has been out of the player's view for `unseen_grace` seconds after
//! a minimum lifetime. Visibility is checked against a [`ViewCull`] frustum
//! cone with hysteresis (an object currently considered visible must leave a
//! slightly wider cone before it starts counting as unseen), so objects do
//! not pop out while still clearly on screen.

use glam::Vec3;

/// Extra angular scale applied while an object is already latched visible.
pub const VIEW_HYSTERESIS_MARGIN: f32 = 1.15;

/// Deterministic view frustum for despawning checks (world-space eye/axes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewCull {
    pub eye: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub half_tan_v: f32,
    pub half_tan_h: f32,
    pub far: f32,
}

impl ViewCull {
    /// Build a perspective view cone from an eye, look direction, vertical FOV
    /// and aspect ratio. Invalid inputs fall back to a safe unit cone.
    pub fn from_eye_forward(eye: Vec3, forward: Vec3, fov_y_deg: f32, aspect: f32) -> Self {
        let eye = if eye.is_finite() { eye } else { Vec3::ZERO };
        let raw = if forward.is_finite() {
            forward.normalize_or_zero()
        } else {
            Vec3::ZERO
        };
        let forward = if raw.length_squared() > 0.5 {
            raw
        } else {
            Vec3::X
        };
        let right_seed = forward.cross(Vec3::Z).normalize_or_zero();
        let right = if right_seed.length_squared() > 0.5 {
            right_seed
        } else {
            Vec3::Y
        };
        let up = right.cross(forward).normalize_or_zero();
        let fov = if fov_y_deg.is_finite() {
            fov_y_deg.clamp(1.0, 179.0)
        } else {
            90.0
        };
        let half_tan_v = (fov.to_radians() * 0.5).tan().max(1e-4);
        let aspect = if aspect.is_finite() && aspect > 0.0 {
            aspect.clamp(0.1, 10.0)
        } else {
            1.0
        };
        Self {
            eye,
            forward,
            right,
            up,
            half_tan_v,
            half_tan_h: half_tan_v * aspect,
            far: 30_000.0,
        }
    }

    /// Whether the bounding sphere `(point, radius)` intersects the view
    /// frustum, with `margin` multiplying the angular extents (use
    /// [`VIEW_HYSTERESIS_MARGIN`] for latched-visible hysteresis).
    pub fn in_view(&self, point: Vec3, radius: f32, margin: f32) -> bool {
        if !point.is_finite() {
            return false;
        }
        let radius = if radius.is_finite() {
            radius.max(0.0)
        } else {
            0.0
        };
        let margin = if margin.is_finite() {
            margin.clamp(1.0, 4.0)
        } else {
            1.0
        };
        let delta = point - self.eye;
        let z = delta.dot(self.forward);
        if z + radius < 0.0 || z - radius > self.far {
            return false;
        }
        let x = delta.dot(self.right).abs();
        let y = delta.dot(self.up).abs();
        let z_eff = z.max(0.0) + radius;
        x <= z_eff * self.half_tan_h * margin + radius
            && y <= z_eff * self.half_tan_v * margin + radius
    }
}

/// Lifetime thresholds for one despawnable category.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DespawnPolicy {
    /// Hard maximum lifetime regardless of visibility.
    pub max_lifetime: f32,
    /// Minimum age before look-away despawning may trigger.
    pub min_lifetime: f32,
    /// Continuous unseen time after `min_lifetime` before despawning.
    pub unseen_grace: f32,
}

impl DespawnPolicy {
    /// Placeholder/broken debris chunks (their own `life` timer still applies
    /// as the hard cap).
    pub const DEBRIS: Self = Self {
        max_lifetime: f32::INFINITY,
        min_lifetime: 2.0,
        unseen_grace: 1.5,
    };
    /// Destroyed breakable prop remains (broken crate shell, barricade
    /// stump, etc.).
    pub const REMAIN: Self = Self {
        max_lifetime: 20.0,
        min_lifetime: 5.0,
        unseen_grace: 1.5,
    };
    /// Dead ragdoll bodies.
    pub const RAGDOLL: Self = Self {
        max_lifetime: 20.0,
        min_lifetime: 5.0,
        unseen_grace: 1.5,
    };
}

/// Per-object age + unseen timer with visibility hysteresis latch.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DespawnTracker {
    age: f32,
    unseen: f32,
    was_visible: bool,
}

impl DespawnTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn age(&self) -> f32 {
        self.age
    }

    pub fn unseen_time(&self) -> f32 {
        self.unseen
    }

    pub fn was_visible(&self) -> bool {
        self.was_visible
    }

    /// Advance the tracker by `dt` and return `true` when the object should
    /// despawn. `view = None` preserves timer-only behavior (treated as
    /// visible, used by headless tests/callers without a camera).
    ///
    /// Visibility uses [`VIEW_HYSTERESIS_MARGIN`] while latched visible and
    /// the nominal cone otherwise; being visible resets the unseen timer.
    pub fn tick(
        &mut self,
        dt: f32,
        view: Option<&ViewCull>,
        center: Vec3,
        radius: f32,
        policy: DespawnPolicy,
    ) -> bool {
        if !dt.is_finite() || dt <= 0.0 {
            return false;
        }
        self.age += dt;
        let visible = match view {
            Some(view) => {
                let margin = if self.was_visible {
                    VIEW_HYSTERESIS_MARGIN
                } else {
                    1.0
                };
                let visible = view.in_view(center, radius, margin);
                self.was_visible = visible;
                if visible {
                    self.unseen = 0.0;
                } else {
                    self.unseen += dt;
                }
                visible
            }
            None => {
                self.was_visible = true;
                self.unseen = 0.0;
                true
            }
        };
        let maxed = policy.max_lifetime.is_finite() && self.age >= policy.max_lifetime;
        let unseen_expired = policy.min_lifetime.is_finite()
            && self.age >= policy.min_lifetime
            && !visible
            && self.unseen >= policy.unseen_grace;
        maxed || unseen_expired
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view() -> ViewCull {
        ViewCull::from_eye_forward(Vec3::ZERO, Vec3::X, 90.0, 16.0 / 9.0)
    }

    #[test]
    fn view_cull_cone_handles_front_behind_sides_and_far() {
        let view = view();
        assert!(view.in_view(Vec3::new(100.0, 0.0, 0.0), 4.0, 1.1));
        // Slightly off-axis but still inside horizontal FOV.
        assert!(view.in_view(Vec3::new(100.0, 40.0, 0.0), 4.0, 1.0));
        // Behind the camera is never visible.
        assert!(!view.in_view(Vec3::new(-100.0, 0.0, 0.0), 4.0, 1.15));
        // Lateral beyond the horizontal half-angle is outside.
        assert!(!view.in_view(Vec3::new(10.0, 500.0, 0.0), 1.0, 1.0));
        // A sphere touching the near side of the camera isn't culled behind.
        assert!(view.in_view(Vec3::new(0.0, 0.0, 0.0), 16.0, 1.0));
        // Invalid points are never visible.
        assert!(!view.in_view(Vec3::new(f32::NAN, 0.0, 0.0), 1.0, 1.0));
    }

    #[test]
    fn tracker_waits_for_min_lifetime_and_unseen_grace() {
        let view = view();
        let policy = DespawnPolicy::RAGDOLL;
        let mut tracker = DespawnTracker::new();
        let visible_point = Vec3::new(100.0, 0.0, 0.0);
        let unseen_point = Vec3::new(-100.0, 0.0, 0.0);
        // Visible for the whole minimum lifetime: never despawns early.
        let mut t = 0.0;
        while t < policy.min_lifetime - 0.01 {
            assert!(!tracker.tick(0.5, Some(&view), visible_point, 16.0, policy));
            t += 0.5;
        }
        // Turning away starts the unseen timer; brief look-away resets it.
        assert!(!tracker.tick(0.5, Some(&view), unseen_point, 16.0, policy));
        assert!(tracker.unseen_time() > 0.0);
        assert!(!tracker.tick(0.5, Some(&view), visible_point, 16.0, policy));
        assert_eq!(tracker.unseen_time(), 0.0);
        // Continuous unseen time beyond grace despawns deterministically.
        let mut unseen_elapsed = 0.0;
        let mut despawned = false;
        while unseen_elapsed < policy.unseen_grace + 0.6 {
            if tracker.tick(0.5, Some(&view), unseen_point, 16.0, policy) {
                despawned = true;
                break;
            }
            unseen_elapsed += 0.5;
        }
        assert!(despawned, "look-away must despawn after unseen grace");
    }

    #[test]
    fn tracker_max_lifetime_despawns_even_when_visible_and_none_is_timer_only() {
        let view = view();
        let policy = DespawnPolicy::REMAIN;
        let mut tracker = DespawnTracker::new();
        let point = Vec3::new(100.0, 0.0, 0.0);
        let mut t = 0.0;
        let mut despawned = false;
        while t < policy.max_lifetime + 1.0 {
            if tracker.tick(0.5, Some(&view), point, 16.0, policy) {
                despawned = true;
                break;
            }
            t += 0.5;
        }
        assert!(despawned, "max lifetime must despawn even in view");

        // `None` view is timer-only: no look-away expiry before max lifetime.
        let mut timer_only = DespawnTracker::new();
        for _ in 0..20 {
            assert!(!timer_only.tick(
                0.5,
                None,
                Vec3::new(-100.0, 0.0, 0.0),
                16.0,
                DespawnPolicy::DEBRIS
            ));
        }
        assert_eq!(timer_only.unseen_time(), 0.0);
    }

    #[test]
    fn tracker_hysteresis_keeps_barely_outside_object_visible_when_latched() {
        let view = ViewCull::from_eye_forward(Vec3::ZERO, Vec3::X, 90.0, 1.0);
        // 47 degrees off-axis: outside the 45 degree nominal half-angle but
        // inside the latched hysteresis margin (atan(1.15) ~= 49 degrees).
        let angle = 47.0f32.to_radians();
        let point = Vec3::new(angle.cos(), angle.sin(), 0.0) * 100.0;
        assert!(!view.in_view(point, 0.0, 1.0));
        assert!(view.in_view(point, 0.0, VIEW_HYSTERESIS_MARGIN));

        let policy = DespawnPolicy {
            max_lifetime: 100.0,
            min_lifetime: 1.0,
            unseen_grace: 1.0,
        };
        let mut tracker = DespawnTracker::new();
        // First tick sees nominal cone -> unseen starts.
        assert!(!tracker.tick(0.5, Some(&view), point, 0.0, policy));
        assert!(!tracker.was_visible());
        // Note the 0.5s unseen tick is below min_lifetime=1.0, so no despawn.
        // Latch visible inside the cone, then remain visible in margin.
        assert!(!tracker.tick(0.25, Some(&view), Vec3::new(100.0, 0.0, 0.0), 0.0, policy));
        assert!(tracker.was_visible());
        assert!(!tracker.tick(0.9, Some(&view), point, 0.0, policy));
        assert!(tracker.was_visible(), "margin keeps latched object visible");
        assert_eq!(tracker.unseen_time(), 0.0);
    }
}
