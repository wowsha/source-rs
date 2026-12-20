//! Jointed multi-body ragdolls built from capsules/boxes (Source ragdoll
//! proxy in place of MDL bone-collider parsing). Each ragdoll is a chain of
//! dynamic bodies linked by spherical joints: pelvis → chest → head,
//! chest → upper arm → lower arm (both sides), pelvis → upper leg → lower
//! leg. Parts collide with the world and other props, react to impulses
//! and explosions, and can be removed when the corpse fades.

use glam::{Quat, Vec3};

use crate::world::{BodyDesc, BodyHandle, JointDesc, JointHandle, PhysicsWorld, ShapeDesc};

/// Parameters for building a ragdoll.
#[derive(Debug, Clone, Copy)]
pub struct RagdollSpec {
    /// Feet origin (ragdoll is built standing here).
    pub origin: Vec3,
    /// Facing yaw in degrees (Source: 0 = +X).
    pub yaw: f32,
    /// Total height in Hammer units.
    pub height: f32,
    /// Shoulder/hip width in Hammer units.
    pub width: f32,
    /// Total mass distributed over all parts.
    pub mass: f32,
    /// Initial linear velocity applied to every part (e.g. NPC velocity
    /// at death).
    pub velocity: Vec3,
    /// Impulse applied at death (e.g. from the killing shot / explosion).
    pub impulse: Vec3,
    /// World-space application point for `impulse` (defaults to the chest).
    pub impulse_point: Option<Vec3>,
    /// Include legs (false for torso-only zombies / small gibs).
    pub include_legs: bool,
    /// Multiplier on limb capsule radii.
    pub limb_radius_scale: f32,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    /// Contact-force threshold for events (defaults to 40k).
    pub contact_force_threshold: f32,
}

impl Default for RagdollSpec {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            yaw: 0.0,
            height: 72.0,
            width: 26.0,
            mass: 70.0,
            velocity: Vec3::ZERO,
            impulse: Vec3::ZERO,
            impulse_point: None,
            include_legs: true,
            limb_radius_scale: 1.0,
            friction: 0.75,
            restitution: 0.1,
            linear_damping: 0.15,
            angular_damping: 0.9,
            gravity_scale: 1.0,
            contact_force_threshold: 40_000.0,
        }
    }
}

/// One body of a ragdoll.
#[derive(Debug, Clone)]
pub struct RagdollPart {
    pub name: &'static str,
    pub body: BodyHandle,
    /// Box proxy half extents for placeholder rendering.
    pub proxy_half: Vec3,
    /// Rough radius (for aim/impact queries).
    pub radius: f32,
    pub mass: f32,
}

/// Handle set for a built ragdoll.
#[derive(Debug, Clone)]
pub struct Ragdoll {
    pub parts: Vec<RagdollPart>,
    pub joints: Vec<JointHandle>,
    pub root: BodyHandle,
    pub chest: BodyHandle,
    pub head: BodyHandle,
    pub total_mass: f32,
    pub origin: Vec3,
    pub yaw: f32,
}

struct PartPlan {
    name: &'static str,
    a: Vec3,
    b: Option<Vec3>,
    radius: f32,
    box_half: Option<Vec3>,
    weight: f32,
    parent: Option<&'static str>,
    joint_anchor: Option<Vec3>,
}

/// Builder for [`Ragdoll`].
#[derive(Debug, Clone)]
pub struct RagdollBuilder {
    pub spec: RagdollSpec,
}

impl RagdollBuilder {
    pub fn new(spec: RagdollSpec) -> Self {
        Self { spec }
    }

    pub fn build(self, world: &mut PhysicsWorld) -> Option<Ragdoll> {
        let spec = self.spec;
        if !spec.origin.is_finite()
            || !spec.height.is_finite()
            || spec.height < 16.0
            || !spec.width.is_finite()
            || spec.width < 4.0
            || !spec.mass.is_finite()
            || spec.mass <= 0.0
        {
            return None;
        }
        let h = spec.height;
        let w = spec.width;
        let rscale = spec.limb_radius_scale.clamp(0.3, 3.0);
        let yaw = if spec.yaw.is_finite() {
            spec.yaw.to_radians()
        } else {
            0.0
        };
        let rot = Quat::from_rotation_z(yaw);
        let to_world = |local: Vec3| spec.origin + rot * local;

        let (pelvis_z, chest_z, head_z, shoulder_z, elbow_z, hand_z, hip_z, knee_z) =
            if spec.include_legs {
                (
                    h * 0.50,
                    h * 0.72,
                    h * 0.93,
                    h * 0.83,
                    h * 0.63,
                    h * 0.44,
                    h * 0.46,
                    h * 0.25,
                )
            } else {
                (
                    h * 0.22,
                    h * 0.58,
                    h * 0.88,
                    h * 0.72,
                    h * 0.52,
                    h * 0.34,
                    0.0,
                    0.0,
                )
            };
        let arm_x = w * 0.34;
        let leg_y = w * 0.16;
        let arm_r = (w * 0.075).max(2.5) * rscale;
        let leg_r = (w * 0.10).max(3.0) * rscale;
        let head_r = (w * 0.15).max(h * 0.06).min(h * 0.11);

        let mut plans: Vec<PartPlan> = Vec::new();
        // Torso + head.
        plans.push(PartPlan {
            name: "pelvis",
            a: Vec3::new(0.0, 0.0, pelvis_z),
            b: None,
            radius: 0.0,
            box_half: Some(Vec3::new(w * 0.20, w * 0.17, h * 0.085)),
            weight: 0.22,
            parent: None,
            joint_anchor: None,
        });
        plans.push(PartPlan {
            name: "chest",
            a: Vec3::new(0.0, 0.0, chest_z),
            b: None,
            radius: 0.0,
            box_half: Some(Vec3::new(w * 0.25, w * 0.19, h * 0.12)),
            weight: 0.30,
            parent: Some("pelvis"),
            joint_anchor: Some(Vec3::new(0.0, 0.0, (pelvis_z + chest_z) * 0.5 + h * 0.01)),
        });
        plans.push(PartPlan {
            name: "head",
            a: Vec3::new(0.0, 0.0, head_z),
            b: None,
            radius: head_r,
            box_half: None,
            weight: 0.10,
            parent: Some("chest"),
            joint_anchor: Some(Vec3::new(0.0, 0.0, chest_z + h * 0.13)),
        });
        // Arms.
        for (side, sign) in [("l", -1.0f32), ("r", 1.0f32)] {
            let upper_name: &'static str = if sign < 0.0 {
                "upper_arm_l"
            } else {
                "upper_arm_r"
            };
            let lower_name: &'static str = if sign < 0.0 {
                "lower_arm_l"
            } else {
                "lower_arm_r"
            };
            let shoulder = Vec3::new(0.0, sign * arm_x, shoulder_z);
            let elbow = Vec3::new(0.0, sign * (arm_x + w * 0.03), elbow_z);
            let hand = Vec3::new(0.0, sign * (arm_x - w * 0.02), hand_z);
            plans.push(PartPlan {
                name: upper_name,
                a: shoulder,
                b: Some(elbow),
                radius: arm_r,
                box_half: None,
                weight: 0.06,
                parent: Some("chest"),
                joint_anchor: Some(shoulder),
            });
            plans.push(PartPlan {
                name: lower_name,
                a: elbow,
                b: Some(hand),
                radius: arm_r * 0.85,
                box_half: None,
                weight: 0.05,
                parent: Some(upper_name),
                joint_anchor: Some(elbow),
            });
            let _ = side;
        }
        // Legs.
        if spec.include_legs {
            for sign in [-1.0f32, 1.0f32] {
                let upper_name: &'static str = if sign < 0.0 {
                    "upper_leg_l"
                } else {
                    "upper_leg_r"
                };
                let lower_name: &'static str = if sign < 0.0 {
                    "lower_leg_l"
                } else {
                    "lower_leg_r"
                };
                let hip = Vec3::new(0.0, sign * leg_y, hip_z);
                let knee = Vec3::new(0.0, sign * (leg_y + w * 0.01), knee_z);
                let ankle = Vec3::new(0.0, sign * leg_y, h * 0.05);
                plans.push(PartPlan {
                    name: upper_name,
                    a: hip,
                    b: Some(knee),
                    radius: leg_r,
                    box_half: None,
                    weight: 0.09,
                    parent: Some("pelvis"),
                    joint_anchor: Some(hip),
                });
                plans.push(PartPlan {
                    name: lower_name,
                    a: knee,
                    b: Some(ankle),
                    radius: leg_r * 0.85,
                    box_half: None,
                    weight: 0.08,
                    parent: Some(upper_name),
                    joint_anchor: Some(knee),
                });
            }
        }
        let weight_sum: f32 = plans.iter().map(|p| p.weight).sum();
        let mass_scale = spec.mass / weight_sum.max(1e-3);

        let mut parts: Vec<RagdollPart> = Vec::with_capacity(plans.len());
        let mut joints: Vec<JointHandle> = Vec::new();
        let mut anchor_world: Vec<(Option<&'static str>, Option<Vec3>)> = Vec::new();
        for plan in &plans {
            let (shape, center_local, proxy_half) = match plan.box_half {
                Some(half) => (ShapeDesc::Box { half_extents: half }, plan.a, half),
                None => match plan.b {
                    Some(b) => {
                        let mid = (plan.a + b) * 0.5;
                        let half_height = (b - plan.a).length() * 0.5;
                        (
                            ShapeDesc::Capsule {
                                half_height: half_height.max(0.5),
                                radius: plan.radius.max(0.5),
                            },
                            mid,
                            Vec3::new(plan.radius, plan.radius, half_height + plan.radius),
                        )
                    }
                    None => (
                        ShapeDesc::Ball {
                            radius: plan.radius.max(0.5),
                        },
                        plan.a,
                        Vec3::splat(plan.radius.max(0.5)),
                    ),
                },
            };
            let mass = (plan.weight * mass_scale).max(0.5);
            let desc = BodyDesc::dynamic(shape, to_world(center_local))
                .with_rotation(rot)
                .with_mass(mass)
                .with_friction(spec.friction)
                .with_restitution(spec.restitution)
                .with_damping(spec.linear_damping, spec.angular_damping)
                .with_gravity_scale(spec.gravity_scale)
                .with_velocity(spec.velocity, Vec3::ZERO)
                .with_events(true);
            let mut desc = desc;
            desc.contact_force_threshold = spec.contact_force_threshold;
            let body = world.add_body(&desc)?;
            parts.push(RagdollPart {
                name: plan.name,
                body,
                proxy_half,
                radius: proxy_half.max_element(),
                mass,
            });
            anchor_world.push((plan.parent, plan.joint_anchor.map(&to_world)));
        }
        // Joints (parent must already exist because plans are ordered).
        for (index, plan) in plans.iter().enumerate() {
            let Some(parent_name) = plan.parent else {
                continue;
            };
            let Some(parent_index) = parts.iter().position(|p| p.name == parent_name) else {
                continue;
            };
            let Some(anchor) = anchor_world[index].1 else {
                continue;
            };
            let joint = JointDesc::Spherical {
                a: parts[parent_index].body,
                b: parts[index].body,
                anchor,
            };
            if let Some(handle) = world.add_joint(&joint) {
                joints.push(handle);
            }
        }
        let pelvis = parts.iter().find(|p| p.name == "pelvis")?.body;
        let chest = parts.iter().find(|p| p.name == "chest")?.body;
        let head = parts.iter().find(|p| p.name == "head")?.body;
        let ragdoll = Ragdoll {
            parts,
            joints,
            root: pelvis,
            chest,
            head,
            total_mass: spec.mass,
            origin: spec.origin,
            yaw: spec.yaw,
        };
        if spec.impulse.length_squared() > 1e-6 {
            let point = spec
                .impulse_point
                .filter(|p| p.is_finite())
                .unwrap_or_else(|| to_world(Vec3::new(0.0, 0.0, chest_z)));
            ragdoll.apply_impulse(world, spec.impulse, Some(point));
        }
        Some(ragdoll)
    }
}

impl Ragdoll {
    /// Build a ragdoll from a spec.
    pub fn build(world: &mut PhysicsWorld, spec: RagdollSpec) -> Option<Ragdoll> {
        RagdollBuilder::new(spec).build(world)
    }

    pub fn part(&self, name: &str) -> Option<&RagdollPart> {
        self.parts.iter().find(|p| p.name == name)
    }

    pub fn part_body(&self, name: &str) -> Option<BodyHandle> {
        self.part(name).map(|p| p.body)
    }

    pub fn contains_body(&self, body: BodyHandle) -> bool {
        self.parts.iter().any(|p| p.body == body)
    }

    /// Apply an impulse at `point` (defaults to the chest) distributed to the
    /// part nearest the point plus a portion to the whole body.
    pub fn apply_impulse(&self, world: &mut PhysicsWorld, impulse: Vec3, point: Option<Vec3>) {
        if !impulse.is_finite() {
            return;
        }
        let target = point.filter(|p| p.is_finite());
        let mut applied = false;
        for part in &self.parts {
            let Some(state) = world.body_state(part.body) else {
                continue;
            };
            match target {
                Some(point) if state.position.distance(point) <= part.radius * 2.5 + 6.0 => {
                    world.apply_impulse(part.body, impulse, Some(point));
                    applied = true;
                }
                _ => {}
            }
        }
        if !applied {
            if let Some(state) = world.body_state(self.chest) {
                // Apply at the chest center to avoid wild torque when the
                // requested point is far from the body.
                world.apply_impulse(self.chest, impulse, Some(state.position));
            }
        }
        // Share part of the impulse with the remaining parts so the whole
        // corpse launches coherently.
        let light_share = 0.35 / self.parts.len().max(1) as f32;
        for part in &self.parts {
            if part.body != self.chest {
                world.apply_impulse(part.body, impulse * light_share, None);
            }
        }
    }

    /// Median/all-parts average position.
    pub fn center(&self, world: &PhysicsWorld) -> Option<Vec3> {
        let mut sum = Vec3::ZERO;
        let mut count = 0;
        for part in &self.parts {
            if let Some(state) = world.body_state(part.body) {
                sum += state.position;
                count += 1;
            }
        }
        (count > 0).then_some(sum / count as f32)
    }

    /// Highest and lowest Z across all parts (AABB helper).
    pub fn bounds(&self, world: &PhysicsWorld) -> Option<(Vec3, Vec3)> {
        let mut mins = Vec3::splat(f32::INFINITY);
        let mut maxs = Vec3::splat(f32::NEG_INFINITY);
        let mut any = false;
        for part in &self.parts {
            if let Some((a, b)) = world.body_aabb(part.body) {
                mins = mins.min(a);
                maxs = maxs.max(b);
                any = true;
            }
        }
        any.then_some((mins, maxs))
    }

    /// True while every part still exists in the world.
    pub fn is_alive(&self, world: &PhysicsWorld) -> bool {
        self.parts.iter().all(|p| world.contains_body(p.body))
    }

    /// Remove the ragdoll's joints and bodies from the world.
    pub fn remove(&self, world: &mut PhysicsWorld) {
        for joint in &self.joints {
            world.remove_joint(*joint);
        }
        for part in &self.parts {
            world.remove_body(part.body);
        }
    }
}
