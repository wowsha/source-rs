//! HL2-feel first-person movement. Constants and formulas: `docs/PLAYER.md`.
//!
//! Scope: walk/air movement, jump, crouch, stair stepping, ladder climbing
//! (`CollisionQuery::ladders`: mount, vertical climb, lateral slide,
//! jump-off and endpoint dismount transit) and ground collision response
//! against `engine_core::collision::CollisionQuery`. No weapons, water, or
//! base velocity yet (PLAYER.md §11).
//!
//! # Anchor convention (read this before spawning)
//!
//! `PlayerState.position` is the **feet origin**: the bottom-centre of the
//! player hull, exactly Source's player origin (PLAYER.md §1: hull
//! (0..72) standing / (0..36) ducked above the origin, eye +64/+28).
//! `info_player_start` origins are feet origins, so spawn needs no offset.
//!
//! `engine_core`'s `Hull` constants are centred (±36 / ±18), and
//! `CollisionQuery::sweep` treats `start`/`end` as hull-centre positions
//! (the hull box is `start + hull.mins .. start + hull.maxs`). All sweeps
//! here therefore translate feet -> centre (`+36`/`+18` in z only, x/y are
//! already centred) before calling `sweep` and translate `trace.end` back.
//!
//! # Step order (per `step()` call, after `PlayerMove`/`FullWalkMove`)
//!
//! CategorizePosition -> Duck (instant hull swap, see below) ->
//! StartGravity (half) -> CheckJumpButton (set when ducked, add otherwise,
//! plus the HL2 SP forward boost, then another gravity half exactly as
//! Source's in-jump `FinishGravity`) -> Friction (ground only) ->
//! WalkMove (horizontal + StepMove + StayOnGround) or AirMove
//! (TryPlayerMove slide) -> FinishGravity (half) -> CategorizePosition.
//!
//! Deliberate simplifications vs. the SDK, all documented at the site:
//! instant duck/unduck with a fixed feet anchor (Source eases the eye over
//! 0.4 s/0.2 s, shifts the origin in air, and blocks jumps while unducking;
//! PLAYER.md §1 keeps the eye lag as a feel feature to restore later),
//! single-box ground probe instead of the quadrant fallback, and a
//! unit-input model (`forward`/`side` in -1..=1) instead of
//! `cl_forwardspeed`-scaled amounts (identical for digital keys).

#![forbid(unsafe_code)]

pub mod constants;

use constants::*;
use engine_core::collision::{CollisionQuery, Hull, Ladder, Trace};
use glam::{Vec3, Vec3Swizzles};
use std::f32::consts::FRAC_1_SQRT_2;

/// Per-step movement intent. `forward`/`side` are unit inputs in -1..=1
/// (+forward / +right strafe), sampled by the caller each fixed step
/// (callers use dt = 1/120; see `PlayerController::step`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MoveInput {
    pub forward: f32,
    pub side: f32,
    pub jump: bool,
    pub crouch: bool,
    /// IN_SPEED tier: sprint speed (320) when true. Ignored while ducked
    /// for the jump-boost percentage only; the tier speed still applies.
    pub sprint: bool,
    /// IN_WALK tier: walk speed (150) when true and not sprinting.
    pub walk: bool,
}

impl MoveInput {
    /// Apply HL2 HEV-suit speed-tier gating without coupling the movement
    /// controller to combat state:
    /// - Without the suit, sprint is unavailable and walking speed (150) is
    ///   forced (`HandleSpeedChanges`: `bWantWalking = true` when suitless).
    /// - With the suit, sprint only applies when the caller's suit/aux state
    ///   reports `sprint_active` (Shift held with aux available); otherwise
    ///   the normal/walk tiers apply unchanged.
    pub fn gate_for_suit(mut self, has_suit: bool, sprint_active: bool) -> Self {
        if !has_suit {
            self.sprint = false;
            self.walk = true;
        } else {
            self.sprint = self.sprint && sprint_active;
            if self.sprint {
                self.walk = false;
            }
        }
        self
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PlayerState {
    /// Feet origin: bottom-centre of the hull (Source player origin).
    /// Standing hull occupies z+0..72, ducked z+0..36; eye is at +64/+28.
    pub position: Vec3,
    pub velocity: Vec3,
    pub on_ground: bool,
    pub ducked: bool,
}

impl Default for PlayerState {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            on_ground: false,
            ducked: false,
        }
    }
}

impl PlayerState {
    /// Centred hull for `CollisionQuery::sweep` (engine-core convention).
    /// Note the hull is centred on `position` in x/y but the sweep
    /// translation in this crate keeps `position` at the hull bottom;
    /// see the crate-level anchor docs.
    pub fn hull(&self) -> Hull {
        if self.ducked {
            Hull::PLAYER_DUCKED
        } else {
            Hull::PLAYER_STANDING
        }
    }

    pub fn eye_position(&self) -> Vec3 {
        self.position + Vec3::Z * constants::eye_height(self.ducked)
    }
}

/// Active ladder climb state (feet origin rides the ladder line).
#[derive(Debug, Clone, Copy, PartialEq)]
struct LadderRide {
    ladder_id: u32,
    bottom: Vec3,
    top: Vec3,
    /// Horizontal unit normal pointing away from the ladder face toward
    /// the climber (the side the ladder was mounted from).
    normal: Vec3,
    /// Horizontal unit axis to the climber's right across the ladder face.
    lateral: Vec3,
    /// Current lateral offset from the mounting line (`-half_width..=half_width`).
    lateral_offset: f32,
    half_width: f32,
}

/// Smooth forced dismount interpolation (HL2 `StartForcedMove`) so moving
/// from a ladder endpoint to an `info_ladder_dismount` node keeps camera
/// continuity instead of snapping the eye.
#[derive(Debug, Clone, Copy, PartialEq)]
struct LadderTransit {
    from: Vec3,
    to: Vec3,
    elapsed: f32,
    duration: f32,
}

pub struct PlayerController {
    pub state: PlayerState,
    /// Yaw/pitch in degrees, Source conventions (yaw 0 = +X, positive yaw
    /// turns left/CCW from above; pitch positive = looking down).
    pub yaw: f32,
    pub pitch: f32,
    /// Currently attached ladder (MOVETYPE_LADDER equivalent).
    ladder_ride: Option<LadderRide>,
    /// Active smooth endpoint-to-dismount-node transit.
    ladder_transit: Option<LadderTransit>,
    /// Seconds remaining before auto-mounting is allowed again after a
    /// jump-off or dismount.
    ladder_cooldown: f32,
    /// Previous step's jump button, for Source's no-autojump latch edge.
    prev_jump: bool,
    /// Consecutive steps spent embedded in solid while airborne; recovery
    /// waits a couple of frames so momentary contact at takeoff/landing on
    /// inclusive test worlds is not mistaken for being stuck.
    stuck_frames: u8,
    /// Last accepted feet position that was neither embedded nor
    /// startsolid, with the ducked state it was tracked under. Restored
    /// when no unstuck probe finds a free spot (or when a move would
    /// otherwise end embedded), so the player can never hang forever.
    last_good: Vec3,
    last_good_ducked: bool,
}

impl PlayerController {
    /// Spawn at a feet origin (e.g. an `info_player_start` origin).
    pub fn new(position: Vec3) -> Self {
        Self {
            state: PlayerState {
                position,
                ..PlayerState::default()
            },
            yaw: 0.0,
            pitch: 0.0,
            ladder_ride: None,
            ladder_transit: None,
            ladder_cooldown: 0.0,
            prev_jump: false,
            stuck_frames: 0,
            last_good: position,
            last_good_ducked: false,
        }
    }

    /// True while attached to a ladder (`MOVETYPE_LADDER` equivalent).
    pub fn is_on_ladder(&self) -> bool {
        self.ladder_ride.is_some()
    }

    /// Source entity id of the attached ladder, if any.
    pub fn ladder_id(&self) -> Option<u32> {
        self.ladder_ride.map(|ride| ride.ladder_id)
    }

    /// Horizontal outward normal of the attached ladder, if any.
    pub fn ladder_normal(&self) -> Option<Vec3> {
        self.ladder_ride.map(|ride| ride.normal)
    }

    /// True while smoothly transiting to a ladder dismount node.
    pub fn in_ladder_transit(&self) -> bool {
        self.ladder_transit.is_some()
    }

    /// Detach from any ladder/transit (respawn, teleport, camera-mode switch,
    /// entering a vehicle). View angles are preserved.
    pub fn detach_ladder(&mut self) {
        self.ladder_ride = None;
        self.ladder_transit = None;
        self.ladder_cooldown = 0.0;
    }

    /// Advance one fixed simulation step. `dt` is clamped to [0, 0.05];
    /// zero/non-finite dt is a no-op (state untouched, jump latch not
    /// consumed). Non-finite inputs are sanitized to 0 rather than
    /// panicking. Returns the trace that ended the move, with `end`
    /// converted back to feet-origin coordinates (`end == position`
    /// when the move was unobstructed).
    pub fn step<W: CollisionQuery>(&mut self, input: &MoveInput, dt: f32, world: &W) -> Trace {
        // --- sanitize -------------------------------------------------
        if !dt.is_finite() || dt <= 0.0 {
            return Trace {
                fraction: 1.0,
                end: self.state.position,
                normal: Vec3::ZERO,
                startsolid: false,
                allsolid: false,
            };
        }
        let dt = dt.min(MAX_DT);
        if !self.yaw.is_finite() {
            self.yaw = 0.0;
        }
        if !self.pitch.is_finite() {
            self.pitch = 0.0;
        }
        self.pitch = self.pitch.clamp(-89.0, 89.0);
        let mut pos = sanitize_vec(self.state.position);
        let mut vel = sanitize_vec(self.state.velocity);
        let mut ducked = self.state.ducked;
        let fmove_in = sanitize_scalar(input.forward).clamp(-1.0, 1.0);
        let smove_in = sanitize_scalar(input.side).clamp(-1.0, 1.0);

        // Basis from yaw only (pitch zeroed, as WalkMove/AirMove do after
        // AngleVectors). forward=(cosY, sinY), right=(sinY, -cosY) at
        // roll 0 (mathlib AngleVectors, roll=0 branch).
        let (sy, cy) = self.yaw.to_radians().sin_cos();
        let forward2d = Vec3::new(cy, sy, 0.0);
        let right2d = Vec3::new(sy, -cy, 0.0);
        let (sp, cp) = self.pitch.to_radians().sin_cos();
        let view_forward = Vec3::new(cp * cy, cp * sy, -sp);

        // --- Ladder dismount transit -----------------------------------
        // HL2 `StartForcedMove` slides the player from a ladder endpoint to
        // a validated `info_ladder_dismount` node over a short interval;
        // view angles stay untouched so the camera never snaps.
        if let Some(mut transit) = self.ladder_transit {
            transit.elapsed += dt;
            let fraction = if transit.duration > 0.0 {
                (transit.elapsed / transit.duration).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let pos = transit.from.lerp(transit.to, fraction);
            self.state.position = pos;
            self.state.velocity = Vec3::ZERO;
            self.state.on_ground = false;
            if fraction >= 1.0 {
                self.ladder_transit = None;
                self.last_good = pos;
                self.last_good_ducked = self.state.ducked;
            } else {
                self.ladder_transit = Some(transit);
            }
            self.prev_jump = input.jump;
            return Trace {
                fraction: 1.0,
                end: pos,
                normal: Vec3::ZERO,
                startsolid: false,
                allsolid: false,
            };
        }

        // --- CategorizePosition (start) -------------------------------
        let mut on_ground = categorize(world, hull_for(ducked), pos, vel);

        // --- Unstuck (Source CheckStuck equivalent) -------------------
        // A jump into a tall brush (fence/wall) can leave the hull embedded;
        // every later sweep then reports startsolid and the player hangs in
        // mid-air with gravity half-applied. Detection is a full-hull test,
        // not a point test at the hull centre: a 1-2 u fence can overlap the
        // hull edge while the centre is outside, which a point test misses
        // forever. Embedded = full-hull zero sweep startsolid AND a
        // full-hull sweep up 1 u also startsolid (resting on a floor has
        // "up free": contact, not embedded). Stuck recovery only runs while
        // airborne: a hull resting on a floor legitimately touches it.
        let hull_start = hull_for(ducked);
        let start_solid = startsolid_at(world, hull_start, pos);
        let embedded_at_start = is_embedded(world, hull_start, pos);
        if !embedded_at_start && !start_solid {
            self.last_good = pos;
            self.last_good_ducked = ducked;
        }
        // Embedded recovery is not gated on `on_ground`: a grounded player
        // can still be pushed into a wall/thin fence by a prop or mover, and
        // resting floor contact alone is never `is_embedded` (up-sweep free).
        if embedded_at_start {
            self.stuck_frames = self.stuck_frames.saturating_add(1);
        } else {
            self.stuck_frames = 0;
        }
        if self.stuck_frames >= 2 {
            match unstick(hull_start, pos, world) {
                Some(freed) => {
                    pos = freed;
                    vel = Vec3::ZERO;
                    on_ground = false;
                    self.stuck_frames = 0;
                    self.last_good = pos;
                    self.last_good_ducked = ducked;
                }
                None => {
                    // No probe found a free spot: never hang embedded.
                    pos = self.last_good;
                    ducked = self.last_good_ducked;
                    vel = Vec3::ZERO;
                    on_ground = false;
                    self.stuck_frames = 0;
                }
            }
        }

        // --- Duck ------------------------------------------------------
        // Instant hull swap with a fixed feet anchor. Source eases the
        // eye (TIME_TO_DUCK 0.4 s / TIME_TO_UNDUCK 0.2 s) and shifts the
        // origin while airborne; the feet-fixed swap keeps feet
        // trajectories (jump apex) continuous — deviation noted at crate
        // level. Unduck is gated by a standing-hull trace at the feet
        // (Source CanUnduck; on the ground Source's trace is likewise
        // origin->origin because duck/stand hull mins coincide).
        if input.crouch {
            ducked = true;
        } else if ducked && can_unduck(world, pos) {
            ducked = false;
        }
        let hull = hull_for(ducked);

        // --- Ladder mount / climb / jump-off ---------------------------
        // HL2 `MOVETYPE_LADDER` behaviour on `func_useableladder` /
        // `func_ladderendpoint` / `func_ladder` data exposed by the world:
        // attach while moving toward a nearby ladder the player is looking
        // at, W/S climb vertically (200 u/s), A/D slide laterally, Jump
        // detaches and pushes away along the face normal, and reaching an
        // endpoint dismounts to a validated `info_ladder_dismount` node (or
        // simply releases at the endpoint when none exists).
        if self.ladder_cooldown > 0.0 {
            self.ladder_cooldown = (self.ladder_cooldown - dt).max(0.0);
        }
        let was_on_ladder = self.ladder_ride.is_some();
        if self.ladder_ride.is_none() && self.ladder_cooldown <= 0.0 {
            if let Some(ride) = find_ladder_mount(world, pos, forward2d, view_forward, input) {
                self.ladder_ride = Some(ride);
            }
        }
        if let Some(mut ride) = self.ladder_ride {
            let ladder_alive = world
                .ladders()
                .iter()
                .find(|ladder| ladder.id == ride.ladder_id)
                .filter(|ladder| ladder.is_climbable());
            let too_far = point_segment_distance(pos, ride.bottom, ride.top) > 80.0;
            if ladder_alive.is_none() || too_far {
                self.ladder_ride = None;
            } else if was_on_ladder && input.jump && !self.prev_jump {
                // Jump off: HL2 pushes 270 u/s along the ladder face normal
                // and adds +50 Z unless looking downward. Fall through to
                // the normal air-move path with this velocity.
                self.ladder_ride = None;
                self.ladder_cooldown = LADDER_REATTACH_COOLDOWN;
                let mut jump_velocity = ride.normal * LADDER_JUMP_OFF_SPEED;
                if view_forward.z >= 0.0 {
                    jump_velocity.z += LADDER_JUMP_UP_BONUS;
                }
                vel = clamp_velocity(jump_velocity);
                on_ground = false;
            } else {
                let axis = (ride.top - ride.bottom).normalize_or_zero();
                let length = (ride.top - ride.bottom).length();
                let along = (pos - ride.bottom).dot(axis);
                let raw_along = along + fmove_in * LADDER_CLIMB_SPEED * dt;
                // Roll smoothly onto the ladder when mounted slightly below
                // the bottom endpoint (floor below `point1`), then clamp at
                // the endpoints so climbing cannot leave the segment.
                let target_along = if fmove_in <= 0.0 && along < 0.0 {
                    along
                } else if raw_along < 0.0 && along >= 0.0 {
                    0.0
                } else if raw_along > length && along <= length {
                    length
                } else {
                    raw_along
                };
                let target_offset = (ride.lateral_offset + smove_in * LADDER_LATERAL_SPEED * dt)
                    .clamp(-ride.half_width, ride.half_width);
                let lateral_delta = target_offset - ride.lateral_offset;
                let delta = axis * (target_along - along) + ride.lateral * lateral_delta;
                let old_pos = pos;
                let old_lateral_offset = ride.lateral_offset;
                let mut ladder_trace = Trace {
                    fraction: 1.0,
                    end: pos,
                    normal: Vec3::ZERO,
                    startsolid: false,
                    allsolid: false,
                };
                if delta.length_squared() > 1e-12 {
                    let result = try_player_move(world, hull, pos, delta / dt, dt);
                    let moved = result.pos - pos;
                    pos = result.pos;
                    vel = moved / dt;
                    ladder_trace = result.trace;
                    ride.lateral_offset = (old_lateral_offset + moved.dot(ride.lateral))
                        .clamp(-ride.half_width, ride.half_width);
                } else {
                    vel = Vec3::ZERO;
                }
                if is_embedded(world, hull, pos) {
                    pos = old_pos;
                    vel = Vec3::ZERO;
                    ride.lateral_offset = old_lateral_offset;
                }
                let new_along = (pos - ride.bottom).dot(axis);
                let at_top = fmove_in > 0.05 && new_along >= length - 0.5;
                let at_bottom = fmove_in < -0.05 && new_along <= 0.5;
                if at_top || at_bottom {
                    let dismount_spot = ladder_alive.and_then(|ladder| {
                        find_ladder_dismount(world, ladder, hull, pos, forward2d, axis, at_top)
                    });
                    if let Some(spot) = dismount_spot {
                        let distance = (spot - pos).length();
                        if distance > 0.5 {
                            let duration = (distance / NORM_SPEED.max(100.0)).clamp(0.08, 0.5);
                            self.ladder_transit = Some(LadderTransit {
                                from: pos,
                                to: spot,
                                elapsed: 0.0,
                                duration,
                            });
                        } else {
                            pos = spot;
                        }
                    }
                    self.ladder_ride = None;
                    self.ladder_cooldown = LADDER_REATTACH_COOLDOWN;
                } else {
                    self.ladder_ride = Some(ride);
                }
                self.state.position = pos;
                self.state.velocity = vel;
                self.state.on_ground = false;
                self.state.ducked = ducked;
                self.prev_jump = input.jump;
                if !startsolid_at(world, hull, pos) && !is_embedded(world, hull, pos) {
                    self.last_good = pos;
                    self.last_good_ducked = ducked;
                }
                ladder_trace.end = pos;
                return ladder_trace;
            }
        }

        // --- Wish direction / speed (CheckParameters + Walk/Air) -------
        // Duck crop: ground-ducked input amounts *= 1/3
        // (HandleDuckingSpeedCrop); airborne ducked input is uncropped.
        let crop = if ducked && on_ground {
            DUCK_SPEED_CROP
        } else {
            1.0
        };
        let fmove = fmove_in * crop;
        let smove = smove_in * crop;
        // Tier selection (M4 has no suit state; sprint flag optional):
        // sprint 320 / walk 150 / normal 190, capped by sv_maxspeed.
        let tier = if input.sprint {
            SPRINT_SPEED
        } else if input.walk {
            WALK_SPEED
        } else {
            NORM_SPEED
        }
        .min(MAX_SPEED);
        let wishvel = forward2d * fmove + right2d * smove;
        let wishmag = wishvel.length();
        let (wishdir, wishspeed, fmove_units) = if wishmag > 1e-6 {
            let clamped = wishmag.min(1.0);
            // Post-clamp forwardmove in u/s (for the jump boost): the
            // (f,s) vector magnitude-clamped to the tier, per component.
            let f_units = fmove * (clamped / wishmag) * tier;
            (wishvel / wishmag, clamped * tier, f_units)
        } else {
            (Vec3::ZERO, 0.0, 0.0)
        };

        // --- StartGravity (half step) + CheckVelocity ------------------
        vel.z -= GRAVITY * dt * 0.5;
        vel = clamp_velocity(vel);

        // --- Jump (CheckJumpButton) ------------------------------------
        let mut jumped = false;
        let mut floor_hit = false;
        if input.jump && !self.prev_jump && on_ground {
            // Ducked: SET (discards the half-gravity above); standing:
            // ADD. Both then get Source's in-jump FinishGravity half.
            if ducked {
                vel.z = JUMP_IMPULSE;
            } else {
                vel.z += JUMP_IMPULSE;
            }
            // HL2 SP boost (maxClients == 1): pct of the post-clamp
            // forwardmove added along view forward, capped so that
            // |vel2d| + addition <= maxspeed * (1 + pct); sign follows
            // the forward input (negative = backward jump).
            let pct = if !input.sprint && !ducked {
                JUMP_BOOST_NORMAL
            } else {
                JUMP_BOOST_SPRINT_OR_DUCK
            };
            let mut addition = fmove_units.abs() * pct;
            let new_speed = addition + vel.xy().length();
            let max_boost_speed = tier * (1.0 + pct);
            if new_speed > max_boost_speed {
                addition -= new_speed - max_boost_speed;
            }
            if fmove_units < 0.0 {
                addition = -addition;
            }
            vel += forward2d * addition;
            vel.z -= GRAVITY * dt * 0.5; // FinishGravity inside the jump
            vel = clamp_velocity(vel);
            on_ground = false;
            jumped = true;
        }

        let mut last_trace = Trace {
            fraction: 1.0,
            end: pos,
            normal: Vec3::ZERO,
            startsolid: false,
            allsolid: false,
        };

        if on_ground && !jumped {
            // --- Friction (ground only, before accelerating) -----------
            // speed<0.1: none; control=max(speed,100);
            // drop=control*4*dt; newspeed=max(speed-drop,0); vel*=n/speed.
            vel.z = 0.0;
            friction(&mut vel, dt);
            // --- Ground accelerate (WalkMove zeroes vel.z around it) ---
            accelerate(&mut vel, wishdir, wishspeed, ACCELERATE, dt);
            vel.z = 0.0;
            if vel.length() < 1.0 {
                // WalkMove: sub-1 u/s ground speed is zeroed, no move.
                // Still StayOnGround so a probe-grounded hover (feet up
                // to 2 u above the surface after a landing) snaps down.
                vel = Vec3::ZERO;
                stay_on_ground(world, hull, &mut pos);
            } else {
                let dest = pos + Vec3::new(vel.x, vel.y, 0.0) * dt;
                let trace = sweep_feet(world, hull, pos, dest);
                if trace.fraction >= 1.0 {
                    pos = trace.end;
                    last_trace = trace;
                } else {
                    // Blocked horizontally: Source StepMove sequence.
                    let (npos, nvel, ntrace) = step_move(world, hull, pos, vel, dt, trace);
                    pos = npos;
                    vel = nvel;
                    last_trace = ntrace;
                }
                stay_on_ground(world, hull, &mut pos);
            }
        } else {
            // --- AirMove ------------------------------------------------
            air_accelerate(&mut vel, wishdir, wishspeed, dt);
            let result = try_player_move(world, hull, pos, vel, dt);
            pos = result.pos;
            vel = result.vel;
            floor_hit = result.floor_hit;
            last_trace = result.trace;
        }

        // --- FinishGravity (half step) + CheckVelocity -----------------
        vel.z -= GRAVITY * dt * 0.5;
        vel = clamp_velocity(vel);

        // --- CategorizePosition (end) ----------------------------------
        // Grounded via the 2 u down-probe (normal.z >= 0.7, vel.z <= 140),
        // or via a floor hit during the move with vel.z <= 0.
        let grounded = categorize(world, hull, pos, vel) || (floor_hit && vel.z <= 0.0);
        on_ground = grounded;
        if on_ground {
            vel.z = 0.0;
        }

        // --- Terrain heightfield safety net ----------------------------
        // Sweep collision against displacement terrain has holes at
        // cliff edges; if the feet ended below the walkable surface at
        // this XY, clamp up onto it. Guards: finite height, and the
        // surface at most 200u above the feet (further than that is a
        // tunnel/overhead surface, not the ground being stood on).
        if let Some(h) = world.terrain_height(pos.x, pos.y) {
            if h.is_finite() && h - pos.z < 200.0 && pos.z < h - 0.05 {
                pos.z = h;
                if vel.z < 0.0 {
                    vel.z = 0.0;
                }
                on_ground = true;
            }
        }

        // --- Post-move validation --------------------------------------
        // Never accept an embedded end position (e.g. a move that slips
        // into a thin fence): restore the last good position instead.
        // `stuck_frames` is deliberately preserved so a player spawned
        // already embedded (last_good == spawn) still reaches the
        // start-of-step unstuck probes on the next step.
        let end_solid = startsolid_at(world, hull, pos);
        if is_embedded(world, hull, pos) {
            pos = self.last_good;
            ducked = self.last_good_ducked;
            vel = Vec3::ZERO;
            on_ground = false;
        } else if !end_solid {
            self.last_good = pos;
            self.last_good_ducked = ducked;
        }

        self.state.position = pos;
        self.state.velocity = vel;
        self.state.on_ground = on_ground;
        self.state.ducked = ducked;
        self.prev_jump = input.jump;
        last_trace.end = pos;
        last_trace
    }

    /// Apply a look delta in degrees: yaw += dyaw (turn left positive),
    /// wrapped to (-180, 180]; pitch += dpitch (down positive), clamped
    /// to ±89. Non-finite deltas are ignored.
    pub fn look(&mut self, delta_yaw: f32, delta_pitch: f32) {
        if delta_yaw.is_finite() && self.yaw.is_finite() {
            self.yaw = wrap_degrees(self.yaw + delta_yaw);
        }
        if delta_pitch.is_finite() && self.pitch.is_finite() {
            self.pitch = (self.pitch + delta_pitch).clamp(-89.0, 89.0);
        }
    }
}

/// Horizontal (XY) unit direction of `v`, or `None` when degenerate/non-finite.
fn horizontal_dir(v: Vec3) -> Option<Vec3> {
    let h = Vec3::new(v.x, v.y, 0.0);
    let len = h.length();
    if len.is_finite() && len > 1e-5 {
        Some(h / len)
    } else {
        None
    }
}

/// Distance from `point` to line segment `a..b`.
fn point_segment_distance(point: Vec3, a: Vec3, b: Vec3) -> f32 {
    let delta = b - a;
    let len_sq = delta.length_squared();
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return (point - a).length();
    }
    let t = ((point - a).dot(delta) / len_sq).clamp(0.0, 1.0);
    (point - (a + delta * t)).length()
}

/// Clear line of sight from the player's chest (or feet fallback) to the
/// ladder line, matching HL2 `Findladder`'s visibility trace.
fn ladder_line_of_sight<W: CollisionQuery>(world: &W, pos: Vec3, closest: Vec3) -> bool {
    for offset in [36.0f32, 0.0] {
        let from = pos + Vec3::Z * offset;
        let to = closest + Vec3::Z * offset;
        let trace = world.sweep(Hull::POINT, from, to);
        if trace.startsolid || trace.allsolid {
            continue;
        }
        if trace.fraction >= 0.999 || (trace.end - to).length() <= 0.5 {
            return true;
        }
    }
    false
}

/// Build the climb ride state for `ladder` from the player's side of the
/// ladder line. `normal` points from the ladder toward the climber (away
/// from the wall face), and `lateral` is the horizontal right axis when
/// facing the ladder.
fn make_ladder_ride(ladder: &Ladder, pos: Vec3, closest: Vec3, forward2d: Vec3) -> LadderRide {
    let offset = Vec3::new(pos.x - closest.x, pos.y - closest.y, 0.0);
    let dist = offset.length();
    let offset_hat = if dist > 1e-4 {
        Some(offset / dist)
    } else {
        None
    };
    let back = horizontal_dir(-forward2d);
    let normal = match (offset_hat, back) {
        (Some(off), Some(_)) if dist >= 6.0 && forward2d.dot(off) < 0.0 => off,
        (_, Some(back)) => back,
        (Some(off), None) => off,
        _ => Vec3::X,
    };
    let lateral_raw = ladder.axis().cross(normal);
    let lateral = if lateral_raw.length() > 1e-5 {
        lateral_raw.normalize()
    } else {
        horizontal_dir(Vec3::new(-normal.y, normal.x, 0.0)).unwrap_or(Vec3::Y)
    };
    let half_width = match ladder.volume_bounds {
        Some((mins, maxs)) => {
            let half = (maxs - mins).abs() * 0.5;
            (lateral.x.abs() * half.x + lateral.y.abs() * half.y).max(8.0)
        }
        None => ladder.half_width.max(8.0),
    };
    LadderRide {
        ladder_id: ladder.id,
        bottom: ladder.bottom,
        top: ladder.top,
        normal,
        lateral,
        lateral_offset: 0.0,
        half_width,
    }
}

/// Find a ladder to auto-mount from the current position and movement input.
///
/// Follows HL2's usable-ladder auto-mount conditions: moving forward while
/// looking toward a climbable ladder within 32 u (with an 8 u pull-back so
/// standing right at the face still reads as facing it), or nearly aligned
/// within the 64 u `Findladder` radius, or looking along the ladder axis
/// within 16 u of an endpoint. A point trace must be clear to the line.
fn find_ladder_mount<W: CollisionQuery>(
    world: &W,
    pos: Vec3,
    forward2d: Vec3,
    view_forward: Vec3,
    input: &MoveInput,
) -> Option<LadderRide> {
    if sanitize_scalar(input.forward) <= 0.05
        || !pos.is_finite()
        || !forward2d.is_finite()
        || !view_forward.is_finite()
    {
        return None;
    }
    let ladders = world.ladders();
    if ladders.is_empty() {
        return None;
    }
    let forward2d = horizontal_dir(forward2d)?;
    let adjusted = pos - forward2d * 8.0;
    let mut best: Option<(f32, u32, LadderRide)> = None;
    for ladder in ladders {
        if !ladder.is_climbable() {
            continue;
        }
        let len = ladder.length();
        // Upward-only mount: never re-attach from the top platform.
        if ladder.along(pos) > len - 1.0 {
            continue;
        }
        let closest = ladder.closest_point(pos);
        let distance = (closest - pos).length();
        if !distance.is_finite() || distance > LADDER_MAX_MOUNT_DISTANCE {
            continue;
        }
        let axis = ladder.axis();
        let near_bottom = (pos - ladder.bottom).length() <= 16.0;
        let near_top = (pos - ladder.top).length() <= 16.0;
        let endpoint_mount = (near_bottom && view_forward.dot(axis) > LADDER_AUTO_MOUNT_DOT)
            || (near_top && view_forward.dot(-axis) > LADDER_AUTO_MOUNT_DOT);
        let facing_dot = horizontal_dir(closest - adjusted).map_or(0.0, |dir| forward2d.dot(dir));
        let cone_mount = distance <= LADDER_AUTO_MOUNT_DISTANCE && facing_dot > 0.35;
        let far_aligned = distance <= LADDER_MAX_MOUNT_DISTANCE && facing_dot > 0.9;
        if !(cone_mount || far_aligned || endpoint_mount) {
            continue;
        }
        if !ladder_line_of_sight(world, pos, closest) {
            continue;
        }
        let ride = make_ladder_ride(ladder, pos, closest, forward2d);
        let better = match &best {
            None => true,
            Some((best_dist, best_id, _)) => {
                distance < *best_dist - 1e-4
                    || ((distance - *best_dist).abs() <= 1e-4 && ladder.id < *best_id)
            }
        };
        if better {
            best = Some((distance, ladder.id, ride));
        }
    }
    best.map(|(_, _, ride)| ride)
}

/// Pick a validated `info_ladder_dismount` spot near the reached endpoint.
/// Mirrors `CHL2GameMovement::ExitLadderViaDismountNode`: the node origin
/// plus 1 u is hull-tested, nodes must belong to the endpoint side, and
/// nodes in front of the player are preferred over nearer but behind nodes.
#[allow(clippy::too_many_arguments)]
fn find_ladder_dismount<W: CollisionQuery>(
    world: &W,
    ladder: &Ladder,
    hull: Hull,
    pos: Vec3,
    forward2d: Vec3,
    axis: Vec3,
    want_top: bool,
) -> Option<Vec3> {
    if ladder.dismounts.is_empty() {
        return None;
    }
    let length = ladder.length();
    let mut best: Option<(u8, f32, Vec3)> = None;
    for node in &ladder.dismounts {
        let along = (*node - ladder.bottom).dot(axis);
        let right_end = if want_top {
            along >= length - 40.0
        } else {
            along <= 40.0
        };
        if !right_end {
            continue;
        }
        let spot = *node + Vec3::Z;
        if !spot.is_finite() {
            continue;
        }
        let distance = (spot - pos).length();
        if distance > LADDER_DISMOUNT_RADIUS + 1.0 {
            continue;
        }
        let probe = sweep_feet(world, hull, spot, spot);
        if probe.startsolid || probe.allsolid || is_embedded(world, hull, spot) {
            continue;
        }
        let facing = horizontal_dir(spot - pos).map_or(0.0, |dir| forward2d.dot(dir));
        let tier = if facing > 0.5 {
            2
        } else if facing > 0.0 {
            1
        } else {
            0
        };
        let score = facing * 100.0 - distance;
        let better = match &best {
            None => true,
            Some((best_tier, best_score, _)) => {
                tier > *best_tier || (tier == *best_tier && score > *best_score)
            }
        };
        if better {
            best = Some((tier, score, spot));
        }
    }
    best.map(|(_, _, spot)| spot)
}

/// Full-hull zero-length sweep at a feet origin reports startsolid.
fn startsolid_at<W: CollisionQuery>(world: &W, hull: Hull, pos: Vec3) -> bool {
    sweep_feet(world, hull, pos, pos).startsolid
}

/// Embedded test: full-hull zero sweep startsolid AND a full-hull sweep
/// up 1 unit also startsolid. Resting on a floor has "up free" (contact,
/// not embedded); inside a vertical wall the up sweep is still solid.
fn is_embedded<W: CollisionQuery>(world: &W, hull: Hull, pos: Vec3) -> bool {
    startsolid_at(world, hull, pos) && sweep_feet(world, hull, pos, pos + Vec3::Z).startsolid
}

/// Source `CheckStuck` equivalent: probes lateral first (radius
/// 1,2,4,8,16,32,64 x 8 directions), then up (1,2,4,8,16,32,64,128).
/// Smallest displacement wins; returns the first candidate whose
/// full-hull zero sweep is free, if any.
fn unstick<W: CollisionQuery>(hull: Hull, pos: Vec3, world: &W) -> Option<Vec3> {
    if !startsolid_at(world, hull, pos) {
        return None;
    }
    const DIRS: [(f32, f32); 8] = [
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        (-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        (FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
        (-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    ];
    for radius in [1.0f32, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0] {
        for (dx, dy) in DIRS {
            let candidate = pos + Vec3::new(dx, dy, 0.0) * radius;
            if !startsolid_at(world, hull, candidate) {
                return Some(candidate);
            }
        }
    }
    for dz in [1.0f32, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0] {
        let candidate = pos + Vec3::Z * dz;
        if !startsolid_at(world, hull, candidate) {
            return Some(candidate);
        }
    }
    // Corner/ledge escape: lateral movement alone and pure upward movement
    // can both be blocked while a small step-up + sideways nudge is free.
    for radius in [4.0f32, 8.0, 16.0, 32.0, 64.0] {
        for dz in [4.0f32, 8.0, 16.0, 32.0, 64.0] {
            for (dx, dy) in DIRS {
                let candidate = pos + Vec3::new(dx, dy, 0.0) * radius + Vec3::Z * dz;
                if !startsolid_at(world, hull, candidate) {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn hull_for(ducked: bool) -> Hull {
    if ducked {
        Hull::PLAYER_DUCKED
    } else {
        Hull::PLAYER_STANDING
    }
}

fn sanitize_scalar(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn sanitize_vec(v: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_scalar(v.x),
        sanitize_scalar(v.y),
        sanitize_scalar(v.z),
    )
}

/// CheckVelocity: NaN axis -> 0, per-axis clamp to ±sv_maxvelocity.
fn clamp_velocity(vel: Vec3) -> Vec3 {
    let mut v = sanitize_vec(vel);
    v.x = v.x.clamp(-MAX_VELOCITY, MAX_VELOCITY);
    v.y = v.y.clamp(-MAX_VELOCITY, MAX_VELOCITY);
    v.z = v.z.clamp(-MAX_VELOCITY, MAX_VELOCITY);
    v
}

fn wrap_degrees(mut deg: f32) -> f32 {
    deg = deg.rem_euclid(360.0);
    if deg > 180.0 {
        deg -= 360.0;
    }
    deg
}

/// Sweep with feet-origin endpoints against a centred hull: translate to
/// hull-centre coordinates for `CollisionQuery::sweep`, translate the
/// returned end back. x/y need no shift (feet x/y == centre x/y).
fn sweep_feet<W: CollisionQuery>(world: &W, hull: Hull, feet_start: Vec3, feet_end: Vec3) -> Trace {
    let lift = -hull.mins.z;
    let centre_start = feet_start + Vec3::Z * lift;
    let centre_end = feet_end + Vec3::Z * lift;
    let mut trace = world.sweep(hull, centre_start, centre_end);
    trace.end -= Vec3::Z * lift;
    trace
}

/// Source `CategorizePosition` probe (single full-hull box; the SDK's
/// quadrant fallback on steep slopes is not reproduced): trace down
/// 2.0 u, grounded iff a hit with normal.z >= 0.7 and vel.z <= 140.
fn categorize<W: CollisionQuery>(world: &W, hull: Hull, pos: Vec3, vel: Vec3) -> bool {
    if vel.z > NON_JUMP_VELOCITY || !vel.z.is_finite() {
        return false;
    }
    let trace = sweep_feet(world, hull, pos, pos - Vec3::Z * GROUND_PROBE_DISTANCE);
    trace.fraction < 1.0 && !trace.startsolid && trace.normal.z >= GROUND_NORMAL_Z
}

/// Standing-hull clearance at the current feet (Source `CanUnduck`:
/// trace the standing hull at the would-be origin; blocked if solid).
fn can_unduck<W: CollisionQuery>(world: &W, pos: Vec3) -> bool {
    let trace = sweep_feet(world, Hull::PLAYER_STANDING, pos, pos);
    !(trace.startsolid || trace.allsolid || trace.fraction < 1.0)
}

/// `Friction`: speed<0.1 none; control=max(speed, sv_stopspeed);
/// drop=control*sv_friction*dt; newspeed=max(speed-drop,0); vel*=n/speed.
fn friction(vel: &mut Vec3, dt: f32) {
    let speed = vel.length();
    if speed < 0.1 {
        return;
    }
    let control = speed.max(STOP_SPEED);
    let drop = control * FRICTION * dt;
    let newspeed = (speed - drop).max(0.0);
    *vel *= newspeed / speed;
}

/// Ground `Accelerate`: current=vel·wishdir; addspeed=wishspeed-current;
/// if addspeed<=0 done; accelspeed=min(accel*wishspeed*dt, addspeed);
/// vel += accelspeed*wishdir.
fn accelerate(vel: &mut Vec3, wishdir: Vec3, wishspeed: f32, accel: f32, dt: f32) {
    if wishspeed <= 0.0 || wishdir.length_squared() <= 0.0 {
        return;
    }
    let addspeed = wishspeed - vel.dot(wishdir);
    if addspeed <= 0.0 {
        return;
    }
    let accelspeed = (accel * wishspeed * dt).min(addspeed);
    *vel += accelspeed * wishdir;
}

/// Air quirk, preserved exactly: wishspd=min(wishspeed,30) caps
/// `addspeed`, but `accelspeed` uses the UNCAPPED wishspeed:
/// accelspeed=min(sv_airaccelerate*wishspeed*dt, wishspd-current).
/// Total speed is never clamped in air.
fn air_accelerate(vel: &mut Vec3, wishdir: Vec3, wishspeed: f32, dt: f32) {
    if wishspeed <= 0.0 || wishdir.length_squared() <= 0.0 {
        return;
    }
    let wishspd = wishspeed.min(AIR_MAX_WISH_SPEED);
    let addspeed = wishspd - vel.dot(wishdir);
    if addspeed <= 0.0 {
        return;
    }
    let accelspeed = (AIR_ACCELERATE * wishspeed * dt).min(addspeed);
    *vel += accelspeed * wishdir;
}

/// `ClipVelocity` with overbounce 1 (sv_bounce = 0, perfectly inelastic):
/// out = in - normal*(in·normal), re-adjusted once if still penetrating.
fn clip_velocity(v: Vec3, normal: Vec3) -> Vec3 {
    let len2 = normal.length_squared();
    if len2 < 1e-12 || !len2.is_finite() {
        return v;
    }
    let n = normal / len2.sqrt();
    let backoff = v.dot(n);
    let mut out = v - n * backoff;
    let adjust = out.dot(n);
    if adjust < 0.0 {
        out -= n * adjust;
    }
    out
}

struct MoveResult {
    pos: Vec3,
    vel: Vec3,
    trace: Trace,
    floor_hit: bool,
}

/// `TryPlayerMove`: up to `MAX_SLIDE_BUMPS` (4, Source `numbumps`)
/// traces; each hit advances to `trace.end`, clips velocity against all
/// planes seen so far, and retries with the remaining time fraction.
/// `floor_hit` records any hit with normal.z > 0.7.
fn try_player_move<W: CollisionQuery>(
    world: &W,
    hull: Hull,
    start: Vec3,
    vel: Vec3,
    dt: f32,
) -> MoveResult {
    let primal = vel;
    let mut cur_pos = start;
    let mut cur_vel = vel;
    let mut time_left = dt;
    let mut fraction_sum = 0.0f32;
    let mut floor_hit = false;
    let mut last = Trace {
        fraction: 1.0,
        end: start,
        normal: Vec3::ZERO,
        startsolid: false,
        allsolid: false,
    };
    let mut planes = [Vec3::ZERO; MAX_SLIDE_BUMPS];

    // Every iteration that reaches the clip adds exactly one plane and
    // every other path breaks, so the bump index doubles as the plane
    // count (planes are stored in iteration order).
    for (bump, _) in (0..MAX_SLIDE_BUMPS).enumerate() {
        if cur_vel.length_squared() < 1e-12 {
            break;
        }
        let end = cur_pos + cur_vel * time_left;
        let trace = sweep_feet(world, hull, cur_pos, end);
        last = trace;
        cur_pos = trace.end;
        fraction_sum += trace.fraction;
        if trace.allsolid || trace.startsolid {
            cur_vel = Vec3::ZERO;
            break;
        }
        if trace.fraction >= 1.0 {
            break;
        }
        if trace.normal.z > GROUND_NORMAL_Z {
            floor_hit = true;
        }
        time_left -= time_left * trace.fraction;
        planes[bump] = trace.normal;
        // Clip against every plane collected (Source iterates the set;
        // the crease/cross-product special case collapses to the
        // dot(primal) <= 0 stop below).
        let mut clipped = cur_vel;
        for plane in &planes[..=bump] {
            clipped = clip_velocity(clipped, *plane);
        }
        if clipped.dot(primal) <= 0.0 {
            cur_vel = Vec3::ZERO;
            break;
        }
        cur_vel = clipped;
        if time_left <= 0.0 {
            break;
        }
    }
    if fraction_sum == 0.0 {
        // Blocked everywhere (Source zeroes velocity in this case).
        cur_vel = Vec3::ZERO;
    }
    MoveResult {
        pos: cur_pos,
        vel: cur_vel,
        trace: last,
        floor_hit,
    }
}

/// Source `StepMove` (called from WalkMove when the horizontal trace is
/// blocked): down result; reset; up `STEP_HEIGHT+eps`; forward
/// TryPlayerMove; down `STEP_HEIGHT+eps` — if that landing trace is
/// steep/missing/embedded the up result is discarded; otherwise the
/// horizontally farther result wins and vel.z comes from the down
/// result. Returns (pos, vel, trace-of-winning-move).
fn step_move<W: CollisionQuery>(
    world: &W,
    hull: Hull,
    pos0: Vec3,
    vel0: Vec3,
    dt: f32,
    _blocked: Trace,
) -> (Vec3, Vec3, Trace) {
    // Down result.
    let down = try_player_move(world, hull, pos0, vel0, dt);
    // Up trace.
    let up_trace = sweep_feet(
        world,
        hull,
        pos0,
        pos0 + Vec3::Z * (STEP_HEIGHT + STEP_EPSILON),
    );
    let raised = if up_trace.startsolid || up_trace.allsolid {
        pos0
    } else {
        up_trace.end
    };
    // Forward move at raised height, then down-snap.
    let up = try_player_move(world, hull, raised, vel0, dt);
    let land = sweep_feet(
        world,
        hull,
        up.pos,
        up.pos - Vec3::Z * (STEP_HEIGHT + STEP_EPSILON),
    );
    if land.startsolid || land.allsolid || land.normal.z < GROUND_NORMAL_Z {
        return (down.pos, down.vel, down.trace);
    }
    let up_final = land.end;
    let down_dist2 = (down.pos - pos0).xy().length_squared();
    let up_dist2 = (up_final - pos0).xy().length_squared();
    if down_dist2 > up_dist2 {
        (down.pos, down.vel, down.trace)
    } else {
        let mut vel = up.vel;
        vel.z = down.vel.z;
        (up_final, vel, up.trace)
    }
}

/// Source `StayOnGround`: probe up 2 u (as far as free), then down
/// `STEP_HEIGHT`; snap if a walkable plane is found within the drop.
/// Keeps downhill walking glued instead of flickering airborne.
fn stay_on_ground<W: CollisionQuery>(world: &W, hull: Hull, pos: &mut Vec3) {
    let up = sweep_feet(world, hull, *pos, *pos + Vec3::Z * 2.0);
    let start = up.end;
    let end_target = Vec3::new(pos.x, pos.y, pos.z - STEP_HEIGHT);
    let trace = sweep_feet(world, hull, start, end_target);
    if trace.fraction > 0.0
        && trace.fraction < 1.0
        && !trace.startsolid
        && trace.normal.z >= GROUND_NORMAL_Z
    {
        // Source requires |dz| > 0.5 * COORD_RESOLUTION (0.03125).
        if (*pos - trace.end).z.abs() > 0.5 * STEP_EPSILON {
            *pos = trace.end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::collision::{Hull as CoreHull, Trace as CoreTrace};

    /// Synthetic solid-AABB world: swept-hull vs boxes via the slab
    /// method on the hull-expanded box (centre-point ray). Inclusive
    /// faces, so contact at fraction 0 reports correctly. A ray
    /// starting strictly inside reports `startsolid` with the
    /// least-penetration outward normal.
    struct BoxWorld {
        boxes: Vec<(Vec3, Vec3)>, // (mins, maxs)
        terrain: Option<f32>,     // flat terrain height override (all XY)
        ladders: Vec<Ladder>,
    }

    impl BoxWorld {
        fn new(boxes: &[(Vec3, Vec3)]) -> Self {
            Self {
                boxes: boxes.to_vec(),
                terrain: None,
                ladders: Vec::new(),
            }
        }
        fn with_terrain_height(mut self, h: f32) -> Self {
            self.terrain = Some(h);
            self
        }
        fn with_ladders(mut self, ladders: Vec<Ladder>) -> Self {
            self.ladders = ladders;
            self
        }
        fn against(&self, hull: CoreHull, start: Vec3, end: Vec3) -> CoreTrace {
            let d = end - start;
            let mut best: Option<CoreTrace> = None;
            for &(bmin, bmax) in &self.boxes {
                let emin = bmin - hull.maxs;
                let emax = bmax - hull.mins;
                if let Some(trace) = slab_hit(emin, emax, start, d) {
                    let replace = match &best {
                        None => true,
                        Some(b) => trace.fraction < b.fraction,
                    };
                    if replace {
                        best = Some(trace);
                    }
                }
            }
            best.unwrap_or(CoreTrace {
                fraction: 1.0,
                end,
                normal: Vec3::ZERO,
                startsolid: false,
                allsolid: false,
            })
        }
    }

    impl CollisionQuery for BoxWorld {
        fn sweep(&self, hull: CoreHull, start: Vec3, end: Vec3) -> CoreTrace {
            self.against(hull, start, end)
        }
        fn terrain_height(&self, _x: f32, _y: f32) -> Option<f32> {
            self.terrain
        }
        fn ladders(&self) -> &[Ladder] {
            &self.ladders
        }
    }

    fn slab_hit(emin: Vec3, emax: Vec3, start: Vec3, d: Vec3) -> Option<CoreTrace> {
        const INF: f32 = f32::INFINITY;
        let (mut tmin, mut tmax) = (-INF, INF);
        let mut axis = 0usize;
        let mut sign = 0.0f32;
        let s = [start.x, start.y, start.z];
        let dd = [d.x, d.y, d.z];
        let lo = [emin.x, emin.y, emin.z];
        let hi = [emax.x, emax.y, emax.z];
        for i in 0..3 {
            if dd[i].abs() < 1e-12 {
                if s[i] < lo[i] || s[i] > hi[i] {
                    return None; // parallel and outside this slab
                }
            } else {
                let inv = 1.0 / dd[i];
                let mut t1 = (lo[i] - s[i]) * inv;
                let mut t2 = (hi[i] - s[i]) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                // dd>0: enter through lo face, normal -axis. dd<0: hi, +axis.
                let nsign = if dd[i] < 0.0 { 1.0 } else { -1.0 };
                if t1 > tmin {
                    tmin = t1;
                    axis = i;
                    sign = nsign;
                }
                if t2 < tmax {
                    tmax = t2;
                }
                if tmin > tmax {
                    return None;
                }
            }
        }
        let mut normal = Vec3::ZERO;
        if tmin < 0.0 {
            if tmax < 0.0 {
                return None; // box entirely behind
            }
            // On a face (not strictly inside) and moving away/parallel:
            // no hit. This is what lets a hull slide along a floor it is
            // exactly touching instead of reading as embedded.
            let strictly_inside = (0..3).all(|i| s[i] > lo[i] && s[i] < hi[i]);
            if !strictly_inside {
                return None;
            }
            // Origin inside: least-penetration outward normal.
            let mut best_pen = INF;
            let mut best_axis = 0usize;
            let mut best_sign = 1.0f32;
            for i in 0..3 {
                let pen_lo = s[i] - lo[i];
                let pen_hi = hi[i] - s[i];
                if pen_lo < best_pen {
                    best_pen = pen_lo;
                    best_axis = i;
                    best_sign = -1.0;
                }
                if pen_hi < best_pen {
                    best_pen = pen_hi;
                    best_axis = i;
                    best_sign = 1.0;
                }
            }
            let _ = axis;
            let _ = sign;
            normal[best_axis] = best_sign;
            return Some(CoreTrace {
                fraction: 0.0,
                end: start,
                normal,
                startsolid: true,
                allsolid: tmax >= 1.0,
            });
        }
        if tmin > 1.0 {
            return None;
        }
        normal[axis] = sign;
        Some(CoreTrace {
            fraction: tmin.clamp(0.0, 1.0),
            end: start + d * tmin.clamp(0.0, 1.0),
            normal,
            startsolid: false,
            allsolid: false,
        })
    }

    const DT: f32 = 1.0 / 120.0;

    fn floor_world() -> BoxWorld {
        BoxWorld::new(&[(
            Vec3::new(-2000.0, -2000.0, -100.0),
            Vec3::new(2000.0, 2000.0, 0.0),
        )])
    }

    fn speed2d(c: &PlayerController) -> f32 {
        c.state.velocity.xy().length()
    }

    fn run(c: &mut PlayerController, input: &MoveInput, steps: usize, world: &BoxWorld) {
        for _ in 0..steps {
            c.step(input, DT, world);
        }
    }

    #[test]
    fn flat_accelerate_to_tier_speeds_and_friction_stop() {
        let world = floor_world();
        // Normal 190: 2 s of full forward from rest ends within ±2.
        let mut c = PlayerController::new(Vec3::ZERO);
        run(
            &mut c,
            &MoveInput {
                forward: 1.0,
                ..Default::default()
            },
            240,
            &world,
        );
        let v190 = speed2d(&c);
        assert!((v190 - 190.0).abs() <= 2.0, "normal cruise {v190}");
        assert!(c.state.on_ground, "still grounded on flat floor");
        assert!(
            c.state.position.z.abs() < 0.01,
            "no z drift: {}",
            c.state.position.z
        );
        // Friction stop from cruise: plausible distance (~35 u predicted:
        // exponential to 100 u/s then linear at 400 u/s^2), ends at rest.
        let release_x = c.state.position.x;
        run(&mut c, &MoveInput::default(), 240, &world);
        let stop_dist = c.state.position.x - release_x;
        assert!(speed2d(&c) < 1.0, "stopped, speed {}", speed2d(&c));
        assert!(
            (15.0..=80.0).contains(&stop_dist),
            "stop distance {stop_dist} (predicted ~35)"
        );
        // Walk tier 150 and sprint tier 320.
        let mut cw = PlayerController::new(Vec3::ZERO);
        run(
            &mut cw,
            &MoveInput {
                forward: 1.0,
                walk: true,
                ..Default::default()
            },
            240,
            &world,
        );
        assert!((speed2d(&cw) - 150.0).abs() <= 2.0, "walk {}", speed2d(&cw));
        let mut cs = PlayerController::new(Vec3::ZERO);
        run(
            &mut cs,
            &MoveInput {
                forward: 1.0,
                sprint: true,
                ..Default::default()
            },
            240,
            &world,
        );
        assert!(
            (speed2d(&cs) - 320.0).abs() <= 2.0,
            "sprint {}",
            speed2d(&cs)
        );
        // Ducked ground cruise: tier/3 crop (SDK), NOT half.
        let mut cd = PlayerController::new(Vec3::ZERO);
        run(
            &mut cd,
            &MoveInput {
                forward: 1.0,
                crouch: true,
                ..Default::default()
            },
            240,
            &world,
        );
        let vduck = speed2d(&cd);
        assert!((vduck - 190.0 / 3.0).abs() <= 2.0, "duck cruise {vduck}");
        assert!(cd.state.ducked);
    }

    #[test]
    fn jump_apex_about_21_units() {
        let world = floor_world();
        let mut c = PlayerController::new(Vec3::ZERO);
        let mut apex = 0.0f32;
        for i in 0..120 {
            let input = MoveInput {
                jump: i == 0,
                ..Default::default()
            };
            c.step(&input, DT, &world);
            apex = apex.max(c.state.position.z);
        }
        assert!(
            (20.5..=21.5).contains(&apex),
            "standing jump apex {apex} (expect ~20.7 discrete / 21 nominal)"
        );
        assert!(c.state.on_ground, "landed back on the floor");
        assert!(
            c.state.position.z.abs() < 0.01,
            "final z {} vel {:?}",
            c.state.position.z,
            c.state.velocity
        );
    }

    #[test]
    fn running_jump_boost_launches_to_285() {
        let world = floor_world();
        let mut c = PlayerController::new(Vec3::ZERO);
        run(
            &mut c,
            &MoveInput {
                forward: 1.0,
                ..Default::default()
            },
            240,
            &world,
        );
        assert!((speed2d(&c) - 190.0).abs() <= 2.0);
        c.step(
            &MoveInput {
                forward: 1.0,
                jump: true,
                ..Default::default()
            },
            DT,
            &world,
        );
        assert!(!c.state.on_ground, "jump left the ground");
        let v = speed2d(&c);
        assert!(
            (v - 285.0).abs() <= 3.0,
            "boosted launch speed {v} (190 + 50%)"
        );
    }

    #[test]
    fn air_strafe_gains_speed_with_uncapped_accel() {
        // No floor: always airborne. Each step aim the wish direction
        // 90 degrees from the velocity (perp): current~0, so addspeed~30
        // caps, but accelspeed uses uncapped wishspeed 190:
        // a=min(10*190*dt, 30)=15.83/step. A capped-accel bug would give
        // a=2.5/step and barely any gain (first-step check catches it).
        let world = BoxWorld::new(&[]);
        let mut c = PlayerController::new(Vec3::new(0.0, 0.0, 1000.0));
        c.state.velocity = Vec3::new(190.0, 0.0, 0.0);
        let mut prev = 190.0f32;
        for step in 0..10 {
            let vang = c.state.velocity.y.atan2(c.state.velocity.x).to_degrees();
            c.yaw = vang + 90.0;
            c.step(
                &MoveInput {
                    forward: 1.0,
                    ..Default::default()
                },
                DT,
                &world,
            );
            let v = speed2d(&c);
            assert!(v > prev, "step {step}: speed {prev} -> {v} must increase");
            if step == 0 {
                let expect = (190.0f32 * 190.0 + 15.8333f32.powi(2)).sqrt();
                assert!(
                    (v - expect).abs() <= 0.6,
                    "first strafe step {v} vs uncapped-accel expect {expect}"
                );
            }
            prev = v;
        }
        assert!(prev > 194.0, "10 strafe steps: {prev} (expect ~196.5)");
    }

    #[test]
    fn step_up_16_traversed_20_blocked() {
        fn ledge_world(top: f32) -> BoxWorld {
            BoxWorld::new(&[
                (
                    Vec3::new(-2000.0, -2000.0, -100.0),
                    Vec3::new(2000.0, 2000.0, 0.0),
                ),
                (Vec3::new(0.0, -1000.0, 0.0), Vec3::new(2000.0, 1000.0, top)),
            ])
        }
        // 16 u ledge (< 18 step): walked onto and along the top.
        let world = ledge_world(16.0);
        let mut c = PlayerController::new(Vec3::new(-120.0, 0.0, 0.0));
        run(
            &mut c,
            &MoveInput {
                forward: 1.0,
                ..Default::default()
            },
            300,
            &world,
        );
        assert!(c.state.position.x > 100.0, "x={}", c.state.position.x);
        assert!(
            (c.state.position.z - 16.0).abs() <= 0.6,
            "feet on ledge top, z={}",
            c.state.position.z
        );
        // 20 u ledge (> 18 step): blocked at the face, feet stay at 0.
        let world = ledge_world(20.0);
        let mut c = PlayerController::new(Vec3::new(-120.0, 0.0, 0.0));
        run(
            &mut c,
            &MoveInput {
                forward: 1.0,
                ..Default::default()
            },
            300,
            &world,
        );
        assert!(
            c.state.position.x + 16.0 <= 0.5,
            "hull face must not pass ledge face: x={}",
            c.state.position.x
        );
        assert!(c.state.position.z.abs() <= 0.6, "z={}", c.state.position.z);
    }

    #[test]
    fn wall_slide_stops_at_surface_and_preserves_tangent() {
        let world = BoxWorld::new(&[
            (
                Vec3::new(-2000.0, -2000.0, -100.0),
                Vec3::new(2000.0, 2000.0, 0.0),
            ),
            (
                Vec3::new(100.0, -2000.0, 0.0),
                Vec3::new(300.0, 2000.0, 300.0),
            ),
        ]);
        let mut c = PlayerController::new(Vec3::new(-100.0, -100.0, 0.0));
        c.yaw = 45.0; // diagonal into the +X wall
        run(
            &mut c,
            &MoveInput {
                forward: 1.0,
                ..Default::default()
            },
            240,
            &world,
        );
        assert!(
            c.state.position.x + 16.0 <= 100.5,
            "no penetration: x={}",
            c.state.position.x
        );
        assert!(
            c.state.position.x + 16.0 > 99.0,
            "reached the wall face: x={}",
            c.state.position.x
        );
        assert!(
            c.state.position.y > 50.0,
            "slid along wall: y={}",
            c.state.position.y
        );
        assert!(
            c.state.velocity.x.abs() < 5.0,
            "normal velocity zeroed: vx={}",
            c.state.velocity.x
        );
        assert!(
            c.state.velocity.y > 50.0,
            "tangent preserved: vy={}",
            c.state.velocity.y
        );
    }

    #[test]
    fn ceiling_clamps_jump() {
        // Standing hull top is 72; ceiling underside at 80 leaves 8 u.
        let world = BoxWorld::new(&[
            (
                Vec3::new(-2000.0, -2000.0, -100.0),
                Vec3::new(2000.0, 2000.0, 0.0),
            ),
            (
                Vec3::new(-500.0, -500.0, 80.0),
                Vec3::new(500.0, 500.0, 200.0),
            ),
        ]);
        let mut c = PlayerController::new(Vec3::ZERO);
        let mut apex = 0.0f32;
        for i in 0..120 {
            c.step(
                &MoveInput {
                    jump: i == 0,
                    ..Default::default()
                },
                DT,
                &world,
            );
            apex = apex.max(c.state.position.z);
        }
        assert!(
            (6.0..=10.0).contains(&apex),
            "head-bonk apex {apex} (expect 8 = 80-72, unconstrained would be ~21)"
        );
        assert!(c.state.on_ground, "landed again");
    }

    #[test]
    fn duck_under_low_ceiling_and_stand_in_open() {
        // 40 u tunnel: ducked hull (36) fits, standing (72) does not.
        let tunnel = BoxWorld::new(&[
            (
                Vec3::new(-500.0, -500.0, -100.0),
                Vec3::new(500.0, 500.0, 0.0),
            ),
            (
                Vec3::new(-500.0, -500.0, 40.0),
                Vec3::new(500.0, 500.0, 200.0),
            ),
        ]);
        let mut c = PlayerController::new(Vec3::ZERO);
        c.state.ducked = true;
        run(&mut c, &MoveInput::default(), 10, &tunnel);
        assert!(c.state.ducked, "cannot unduck under a 40 u ceiling");
        let eye = c.state.eye_position().z - c.state.position.z;
        assert!((eye - 28.0).abs() <= 0.01, "ducked eye offset {eye}");
        // Open floor: duck then release -> stands, eye back to 64.
        let world = floor_world();
        let mut c = PlayerController::new(Vec3::ZERO);
        run(
            &mut c,
            &MoveInput {
                crouch: true,
                ..Default::default()
            },
            5,
            &world,
        );
        assert!(c.state.ducked);
        assert!((c.state.eye_position().z - 28.0).abs() <= 0.01);
        run(&mut c, &MoveInput::default(), 5, &world);
        assert!(!c.state.ducked, "unducked in open space");
        assert!((c.state.eye_position().z - 64.0).abs() <= 0.01);
    }

    #[test]
    fn determinism_same_script_identical_bits() {
        let world = floor_world();
        let script = || {
            let mut c = PlayerController::new(Vec3::new(10.0, -20.0, 0.0));
            for i in 0..300 {
                let input = MoveInput {
                    forward: if i % 97 < 60 { 1.0 } else { 0.5 },
                    side: if i % 53 < 20 { 1.0 } else { -0.5 },
                    jump: i == 120,
                    crouch: (150..180).contains(&i),
                    sprint: i % 71 < 30,
                    ..Default::default()
                };
                if i % 41 == 0 {
                    c.look(13.0, -2.0);
                }
                c.step(&input, DT, &world);
            }
            c
        };
        let a = script();
        let b = script();
        for (x, y) in [
            (a.state.position.x, b.state.position.x),
            (a.state.position.y, b.state.position.y),
            (a.state.position.z, b.state.position.z),
            (a.state.velocity.x, b.state.velocity.x),
            (a.state.velocity.y, b.state.velocity.y),
            (a.state.velocity.z, b.state.velocity.z),
            (a.yaw, b.yaw),
            (a.pitch, b.pitch),
        ] {
            assert_eq!(x.to_bits(), y.to_bits(), "bit-identical state expected");
        }
        assert_eq!(a.state.on_ground, b.state.on_ground);
        assert_eq!(a.state.ducked, b.state.ducked);
    }

    #[test]
    fn zero_dt_and_nan_inputs_are_safe_noops() {
        let world = floor_world();
        let mut c = PlayerController::new(Vec3::ZERO);
        let pos0 = c.state.position;
        c.step(
            &MoveInput {
                forward: 1.0,
                jump: true,
                ..Default::default()
            },
            0.0,
            &world,
        );
        assert_eq!(c.state.position, pos0, "zero dt must not move");
        c.step(
            &MoveInput {
                forward: f32::NAN,
                ..Default::default()
            },
            DT,
            &world,
        );
        assert!(c.state.position.is_finite() && c.state.velocity.is_finite());
        c.step(
            &MoveInput {
                forward: 1.0,
                ..Default::default()
            },
            f32::NAN,
            &world,
        );
        assert!(c.state.position.is_finite() && c.state.velocity.is_finite());
        c.look(f32::NAN, f32::INFINITY);
        assert!(c.yaw.is_finite() && c.pitch.is_finite());
    }

    #[test]
    fn look_wraps_yaw_and_clamps_pitch() {
        let mut c = PlayerController::new(Vec3::ZERO);
        c.look(190.0, 100.0);
        assert!((c.yaw - (-170.0)).abs() <= 0.01, "yaw {}", c.yaw);
        assert!((c.pitch - 89.0).abs() <= 0.01, "pitch {}", c.pitch);
        c.look(-400.0, -200.0);
        assert!((c.yaw - 150.0).abs() <= 0.01, "yaw {}", c.yaw);
        assert!((c.pitch - (-89.0)).abs() <= 0.01, "pitch {}", c.pitch);
    }

    /// Regression: jumping into a tall solid (fence/wall) must not leave the
    /// player permanently embedded. The controller pushes out instead.
    /// Probe order is lateral-first, so the escape is sideways (+X here),
    /// not a lift.
    #[test]
    fn embedded_player_is_pushed_out() {
        let floor_min = Vec3::new(-200.0, -200.0, -64.0);
        let floor_max = Vec3::new(200.0, 200.0, 0.0);
        let fence_min = Vec3::new(-8.0, -200.0, 0.0);
        let fence_max = Vec3::new(8.0, 200.0, 96.0);
        let world = BoxWorld::new(&[(floor_min, floor_max), (fence_min, fence_max)]);
        let inside = Vec3::new(0.0, 10.0, 12.0);
        let hull = hull_for(false);
        assert!(
            startsolid_at(&world, hull, inside),
            "test setup: player must start embedded"
        );
        assert!(is_embedded(&world, hull, inside), "setup: embedded test");
        let mut player = PlayerController::new(inside);
        player.state.on_ground = false;
        for _ in 0..4 {
            let _ = player.step(&MoveInput::default(), DT, &world);
        }
        let after = player.state.position;
        assert_ne!(after, inside, "controller must move the player");
        assert!(
            !startsolid_at(&world, hull, after),
            "player still embedded after unstuck: {after:?}"
        );
        assert!(
            after.x > inside.x + 16.0 && (after.y - inside.y).abs() < 0.01,
            "unstuck should push laterally out: {after:?} from {inside:?}"
        );
    }

    /// Regression (thin fence): a 2 u wall overlaps only the hull edge --
    /// the hull centre is outside the brush, so the old point test never
    /// fired and every full-hull sweep reported startsolid forever.
    /// The full-hull embedded test must free the player laterally, and
    /// forward movement must work again afterwards.
    #[test]
    fn thin_wall_edge_overlap_is_freed_laterally() {
        let world = BoxWorld::new(&[
            (
                Vec3::new(-1000.0, -1000.0, -100.0),
                Vec3::new(1000.0, 1000.0, 0.0),
            ),
            // 2 u thick, tall fence along Y at x = -1..1.
            (Vec3::new(-1.0, -500.0, 0.0), Vec3::new(1.0, 500.0, 500.0)),
        ]);
        let hull = hull_for(false);
        // Centre x=10 is outside the brush (-1..1), hull spans -6..26 and
        // overlaps it. A point sweep at the centre misses this entirely.
        let start = Vec3::new(10.0, 0.0, 100.0);
        let centre_point = start + Vec3::Z * 36.0;
        assert!(
            !world
                .sweep(CoreHull::POINT, centre_point, centre_point)
                .startsolid,
            "setup: centre point must be outside the thin wall"
        );
        assert!(
            startsolid_at(&world, hull, start) && is_embedded(&world, hull, start),
            "setup: full hull must be embedded in the thin wall"
        );
        let mut player = PlayerController::new(start);
        player.state.velocity = Vec3::new(0.0, 0.0, -2.5);
        for _ in 0..4 {
            player.step(&MoveInput::default(), DT, &world);
        }
        let freed = player.state.position;
        assert!(
            !is_embedded(&world, hull, freed) && !startsolid_at(&world, hull, freed),
            "still embedded after <=4 steps: {freed:?}"
        );
        assert!(
            freed.x > start.x + 4.0 && (freed.y - start.y).abs() < 0.01,
            "must move laterally out of the fence: {start:?} -> {freed:?}"
        );
        // Forward (+X, away from the fence) 32+ units with no startsolid.
        let mut moved = 0.0f32;
        let mut blocked = false;
        for _ in 0..300 {
            let trace = player.step(
                &MoveInput {
                    forward: 1.0,
                    ..Default::default()
                },
                DT,
                &world,
            );
            blocked |= trace.startsolid;
            moved = player.state.position.x - freed.x;
            if moved >= 32.0 {
                break;
            }
        }
        assert!(moved >= 32.0, "forward travel only {moved} in 300 steps");
        assert!(!blocked, "forward move reported startsolid");
        assert!(
            !startsolid_at(&world, hull, player.state.position),
            "embedded again after forward move: {:?}",
            player.state.position
        );
    }

    /// Floor contact is not embedded: a hull resting exactly on a floor
    /// has a free up-sweep, so a takeoff frame with `on_ground=false`
    /// must not be treated as stuck (no teleport to `last_good`).
    #[test]
    fn resting_on_floor_is_not_embedded() {
        let world = floor_world();
        let hull = hull_for(false);
        let pos = Vec3::ZERO; // feet exactly on the floor top (z=0)
        assert!(
            !sweep_feet(&world, hull, pos, pos + Vec3::Z).startsolid,
            "setup: up-sweep from floor contact must be free"
        );
        assert!(
            !is_embedded(&world, hull, pos),
            "resting-on-floor hull must not be embedded"
        );
        // Takeoff frame: upward velocity makes categorize() report
        // airborne for one step; the player must simply rise.
        let mut player = PlayerController::new(pos);
        player.state.velocity = Vec3::new(0.0, 0.0, 150.0);
        player.step(&MoveInput::default(), DT, &world);
        let after = player.state.position;
        assert!(
            after.z > 0.0 && after.z < 2.0 && after.x.abs() < 0.01 && after.y.abs() < 0.01,
            "takeoff must rise in place, not teleport: {after:?}"
        );
    }

    /// All-probes-fail: a player sealed inside a huge solid block has no
    /// free probe (lateral 64 / up 128 all solid). The controller must
    /// restore `last_good` (and zero velocity) instead of hanging.
    #[test]
    fn sealed_player_restores_last_good() {
        let world = BoxWorld::new(&[
            (
                Vec3::new(-1000.0, -1000.0, -100.0),
                Vec3::new(1000.0, 1000.0, 0.0),
            ),
            // Solid block large enough to swallow every probe from centre.
            (
                Vec3::new(-200.0, -200.0, -200.0),
                Vec3::new(200.0, 200.0, 200.0),
            ),
        ]);
        let mut player = PlayerController::new(Vec3::new(500.0, 0.0, 0.0));
        run(&mut player, &MoveInput::default(), 3, &world);
        assert!(player.state.on_ground, "setup: standing on the floor");
        let good = player.last_good;
        assert_eq!(good, player.state.position, "setup: last_good tracked");
        // Teleport into the sealed block (camera/physics glitch equivalent).
        player.state.position = Vec3::new(0.0, 0.0, 0.0);
        player.state.velocity = Vec3::ZERO;
        player.state.on_ground = false;
        for _ in 0..4 {
            player.step(&MoveInput::default(), DT, &world);
        }
        assert_eq!(
            player.state.position, good,
            "must restore last_good, not hang sealed in the block"
        );
        assert_eq!(
            player.state.velocity,
            Vec3::ZERO,
            "velocity must be zeroed on restore"
        );
        assert!(!is_embedded(&world, hull_for(false), player.state.position));
    }

    /// Terrain safety net: feet slightly below a flat terrain surface
    /// (sweep collision missed it) snap up onto it, grounded, vz zeroed.
    #[test]
    fn terrain_clamp_snaps_up_from_slightly_below() {
        let world = BoxWorld::new(&[]).with_terrain_height(100.0);
        let mut player = PlayerController::new(Vec3::new(0.0, 0.0, 99.0));
        player.step(&MoveInput::default(), DT, &world);
        assert_eq!(player.state.position.z, 100.0, "must snap to terrain");
        assert!(player.state.on_ground, "clamp must ground the player");
        assert_eq!(player.state.velocity.z, 0.0, "downward vz must be zeroed");
    }

    /// Terrain guard: a surface 500u above the feet is an overhang or
    /// tunnel ceiling, not ground — no teleport. A NaN height is also
    /// ignored.
    #[test]
    fn terrain_clamp_guard_far_below_and_nan() {
        let world = BoxWorld::new(&[]).with_terrain_height(600.0);
        let mut player = PlayerController::new(Vec3::new(0.0, 0.0, 100.0));
        run(&mut player, &MoveInput::default(), 3, &world);
        assert!(
            player.state.position.z < 101.0,
            "500u-below player must not teleport: {:?}",
            player.state.position
        );
        assert!(!player.state.on_ground);
        let nan_world = BoxWorld::new(&[]).with_terrain_height(f32::NAN);
        let mut nan_player = PlayerController::new(Vec3::new(0.0, 0.0, 100.0));
        nan_player.step(&MoveInput::default(), DT, &nan_world);
        assert!(
            nan_player.state.position.z < 101.0 && nan_player.state.position.z.is_finite(),
            "NaN terrain height must be ignored: {:?}",
            nan_player.state.position
        );
    }

    /// Terrain clamp only lifts: a player above the surface is
    /// unaffected (keeps falling, not grounded by the clamp).
    #[test]
    fn terrain_clamp_ignores_player_above() {
        let world = BoxWorld::new(&[]).with_terrain_height(100.0);
        let mut player = PlayerController::new(Vec3::new(0.0, 0.0, 150.0));
        player.step(&MoveInput::default(), DT, &world);
        assert!(
            player.state.position.z > 100.0,
            "player above terrain must not snap down: {:?}",
            player.state.position
        );
        assert!(!player.state.on_ground);
    }

    /// Suit speed-tier gating helper: without the suit the controller is
    /// forced to walk (150) and sprint is blocked; with the suit, sprint is
    /// only honoured when the suit/aux state reports sprint active (320),
    /// otherwise normal 190 or Alt-walk 150.
    #[test]
    fn suit_gating_forces_walk_without_suit_and_gates_sprint() {
        let world = floor_world();
        let run_with = |input: MoveInput| {
            let mut c = PlayerController::new(Vec3::ZERO);
            run(&mut c, &input, 240, &world);
            speed2d(&c)
        };
        let base = MoveInput {
            forward: 1.0,
            sprint: true,
            ..Default::default()
        };
        // No suit: forced walk 150 despite Shift being held.
        let v = run_with(base.gate_for_suit(false, true));
        assert!((v - 150.0).abs() <= 2.0, "suitless forced walk {v}");
        // Suit + aux/device active: sprint 320.
        let v = run_with(base.gate_for_suit(true, true));
        assert!((v - 320.0).abs() <= 2.0, "suit sprint {v}");
        // Suit without active sprint device (e.g. aux empty/start denied):
        // falls back to normal 190, not 320.
        let v = run_with(base.gate_for_suit(true, false));
        assert!((v - 190.0).abs() <= 2.0, "suit gated sprint {v}");
        // Suit + Alt walk without an active sprint device walks at 150.
        let alt = MoveInput {
            forward: 1.0,
            walk: true,
            sprint: true,
            ..Default::default()
        };
        let v = run_with(alt.gate_for_suit(true, false));
        assert!((v - 150.0).abs() <= 2.0, "alt walk {v}");
        // When sprint is active, HL2 lets sprint win over Alt-walk (320).
        let v = run_with(alt.gate_for_suit(true, true));
        assert!((v - 320.0).abs() <= 2.0, "alt walk + active sprint {v}");
    }

    fn test_ladder(id: u32, bottom: Vec3, top: Vec3, dismounts: &[Vec3]) -> Ladder {
        Ladder {
            id,
            name: format!("ladder_{id}"),
            bottom,
            top,
            half_width: 24.0,
            disabled: false,
            fake: false,
            surface: None,
            dismounts: dismounts.to_vec(),
            volume_bounds: None,
        }
    }

    #[test]
    fn ladder_attach_vertical_climb_lateral_slide_and_duck() {
        let ladders = vec![test_ladder(
            7,
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 300.0),
            &[],
        )];
        let world = floor_world().with_ladders(ladders);
        // 30 u in front (-X) of the ladder line, facing +X at the ladder.
        let mut c = PlayerController::new(Vec3::new(70.0, 0.0, 0.0));
        c.yaw = 0.0;
        c.pitch = -20.0; // looking up (Source pitch negative = up)
        let climb = MoveInput {
            forward: 1.0,
            ..Default::default()
        };
        c.step(&climb, DT, &world);
        assert!(c.is_on_ladder(), "looking + moving into ladder must attach");
        assert_eq!(c.ladder_id(), Some(7));
        let normal = c.ladder_normal().expect("normal");
        assert!(
            (normal - Vec3::NEG_X).length() < 1e-4,
            "normal points from ladder toward climber: {normal:?}"
        );
        // Smooth climb: 200 u/s, no gravity, horizontal XY preserved, view
        // angles untouched (camera continuity).
        let start_eye_z = c.state.eye_position().z;
        let start_x = c.state.position.x;
        let yaw_before = c.yaw;
        let pitch_before = c.pitch;
        for _ in 0..120 {
            c.step(&climb, DT, &world);
        }
        assert!(c.is_on_ladder());
        assert!(
            (c.state.position.z - 200.0).abs() <= 2.0,
            "climbed z {}",
            c.state.position.z
        );
        assert!(
            (c.state.position.x - start_x).abs() < 0.01,
            "no snap/XY drift"
        );
        assert!(c.state.velocity.z > 190.0 && c.state.velocity.z < 210.0);
        assert!(!c.state.on_ground, "gravity disabled while on ladder");
        assert!(
            (c.state.eye_position().z - start_eye_z - 200.0).abs() <= 2.0,
            "eye follows climb"
        );
        assert_eq!(c.yaw, yaw_before);
        assert_eq!(c.pitch, pitch_before);

        // Climb down with S (back) at 200 u/s.
        let down = MoveInput {
            forward: -1.0,
            ..Default::default()
        };
        for _ in 0..60 {
            c.step(&down, DT, &world);
        }
        assert!(
            (c.state.position.z - 100.0).abs() <= 3.0,
            "descended z {}",
            c.state.position.z
        );

        // Lateral slide (D = +side -> right = -Y for yaw 0 facing +X),
        // clamped to the ladder half-width 24 u; vertical position holds.
        let z_before = c.state.position.z;
        let slide_right = MoveInput {
            side: 1.0,
            ..Default::default()
        };
        for _ in 0..120 {
            c.step(&slide_right, DT, &world);
        }
        assert!(c.is_on_ladder());
        assert!(
            (c.state.position.y + 24.0).abs() <= 0.5,
            "lateral clamped to -half_width: y={}",
            c.state.position.y
        );
        assert!(
            (c.state.position.z - z_before).abs() <= 1.0,
            "no vertical drift"
        );
        let slide_left = MoveInput {
            side: -1.0,
            ..Default::default()
        };
        for _ in 0..120 {
            c.step(&slide_left, DT, &world);
        }
        assert!(
            (c.state.position.y - 24.0).abs() <= 0.5,
            "lateral slides to +half_width: y={}",
            c.state.position.y
        );

        // Crouch/duck on the ladder swaps the hull/eye and stays attached.
        let crouch_climb = MoveInput {
            forward: 1.0,
            crouch: true,
            ..Default::default()
        };
        c.step(&crouch_climb, DT, &world);
        assert!(c.state.ducked && c.is_on_ladder());
        let eye = c.state.eye_position().z - c.state.position.z;
        assert!((eye - 28.0).abs() < 0.01, "ducked eye {eye}");
        c.step(&climb, DT, &world);
        assert!(!c.state.ducked, "unducks when released in open space");
        assert!(c.is_on_ladder());
    }

    #[test]
    fn ladder_jump_off_pushes_away_and_applies_cooldown() {
        let ladders = vec![test_ladder(
            3,
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 300.0),
            &[],
        )];
        let world = floor_world().with_ladders(ladders);
        let mut c = PlayerController::new(Vec3::new(70.0, 0.0, 0.0));
        c.yaw = 0.0;
        let climb = MoveInput {
            forward: 1.0,
            ..Default::default()
        };
        for _ in 0..60 {
            c.step(&climb, DT, &world);
        }
        assert!(c.is_on_ladder());
        let z_before = c.state.position.z;
        let jump = MoveInput {
            jump: true,
            ..Default::default()
        };
        c.step(&jump, DT, &world);
        assert!(!c.is_on_ladder(), "jump detaches from ladder");
        assert!(
            c.state.velocity.x < -200.0,
            "jump pushes away along -X normal: {:?}",
            c.state.velocity
        );
        assert!(
            c.state.velocity.z > 20.0,
            "jump adds upward velocity when not looking down: {:?}",
            c.state.velocity
        );
        // Holding forward toward the ladder after jumping off must not
        // immediately re-attach during the cooldown, and gravity pulls the
        // player back down toward the floor.
        let start_x = c.state.position.x;
        for _ in 0..30 {
            c.step(&climb, DT, &world);
            assert!(!c.is_on_ladder(), "cooldown blocks instant reattach");
        }
        assert!(
            c.state.position.x < start_x - 2.0,
            "moved away from ladder: {start_x} -> {}",
            c.state.position.x
        );
        assert!(c.state.position.z <= z_before + 40.0);
    }

    #[test]
    fn ladder_endpoint_dismount_transits_to_valid_node_keeping_view() {
        let ladders = vec![test_ladder(
            9,
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 60.0),
            &[
                Vec3::new(130.0, 0.0, 61.0), // top platform spot (+X, facing)
                Vec3::new(100.0, 0.0, 1.0),  // bottom spot
            ],
        )];
        let world = floor_world().with_ladders(ladders);
        let mut c = PlayerController::new(Vec3::new(70.0, 0.0, 0.0));
        c.yaw = 0.0;
        c.pitch = 10.0;
        let climb = MoveInput {
            forward: 1.0,
            ..Default::default()
        };
        let mut saw_transit = false;
        for _ in 0..240 {
            c.step(&climb, DT, &world);
            if c.in_ladder_transit() {
                saw_transit = true;
            }
            if saw_transit && !c.in_ladder_transit() {
                break;
            }
        }
        assert!(
            saw_transit,
            "top endpoint should start smooth dismount transit"
        );
        assert!(!c.is_on_ladder());
        assert_eq!(c.yaw, 0.0, "view yaw preserved through dismount");
        assert!((c.pitch - 10.0).abs() < 1e-5, "view pitch preserved");
        assert!(
            (c.state.position - Vec3::new(130.0, 0.0, 62.0)).length() < 0.5,
            "dismount lands at facing valid node (+1u): {:?}",
            c.state.position
        );
        // Invalid/embedded dismount nodes are skipped: put a solid box on
        // the preferred node; dismount falls back to the other valid node.
        let blocked_world = BoxWorld::new(&[
            (
                Vec3::new(-2000.0, -2000.0, -100.0),
                Vec3::new(2000.0, 2000.0, 0.0),
            ),
            (Vec3::new(110.0, -50.0, 0.0), Vec3::new(145.0, 50.0, 200.0)),
        ])
        .with_ladders(vec![test_ladder(
            10,
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 60.0),
            &[Vec3::new(130.0, 0.0, 61.0)],
        )]);
        let mut c = PlayerController::new(Vec3::new(70.0, 0.0, 0.0));
        let mut saw_transit = false;
        for _ in 0..240 {
            c.step(&climb, DT, &blocked_world);
            if c.in_ladder_transit() {
                saw_transit = true;
            }
            if saw_transit && !c.in_ladder_transit() {
                break;
            }
        }
        // Only dismount node is inside the solid box -> rejected; player
        // detaches at the top without being teleported into solid.
        assert!(!c.is_on_ladder());
        assert!(!c.in_ladder_transit());
        assert!(
            !blocked_world
                .sweep(
                    hull_for(false),
                    c.state.position + Vec3::Z * 36.0,
                    c.state.position + Vec3::Z * 36.0
                )
                .startsolid,
            "must never land inside solid geometry: {:?}",
            c.state.position
        );
    }

    #[test]
    fn ladder_mount_gating_direction_range_los_fake_and_disabled() {
        let base_ladder = test_ladder(
            1,
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 300.0),
            &[],
        );
        let world = floor_world().with_ladders(vec![base_ladder.clone()]);
        let climb = MoveInput {
            forward: 1.0,
            ..Default::default()
        };
        // Not moving forward: no mount.
        let mut c = PlayerController::new(Vec3::new(80.0, 0.0, 0.0));
        c.step(&MoveInput::default(), DT, &world);
        assert!(!c.is_on_ladder(), "standing still must not mount");
        // Facing away from ladder while moving forward: no mount.
        let mut c = PlayerController::new(Vec3::new(80.0, 0.0, 0.0));
        c.yaw = 180.0;
        c.step(&climb, DT, &world);
        assert!(!c.is_on_ladder(), "moving away from ladder must not mount");
        // Too far (> 64 u): no mount even when facing it.
        let mut c = PlayerController::new(Vec3::new(20.0, 0.0, 0.0));
        c.step(&climb, DT, &world);
        assert!(!c.is_on_ladder(), "out of range must not mount");
        // Solid blocker between player and ladder blocks line of sight.
        let blocked = BoxWorld::new(&[
            (
                Vec3::new(-2000.0, -2000.0, -100.0),
                Vec3::new(2000.0, 2000.0, 0.0),
            ),
            (Vec3::new(94.0, -30.0, 0.0), Vec3::new(98.0, 30.0, 200.0)),
        ])
        .with_ladders(vec![base_ladder.clone()]);
        let mut c = PlayerController::new(Vec3::new(70.0, 0.0, 0.0));
        c.step(&climb, DT, &blocked);
        assert!(!c.is_on_ladder(), "blocked line of sight must not mount");
        // Disabled and fake (`SF_LADDER_DONTGETON`) ladders are ignored.
        let mut disabled = base_ladder.clone();
        disabled.disabled = true;
        let mut fake = base_ladder;
        fake.fake = true;
        let world = floor_world().with_ladders(vec![disabled, fake]);
        let mut c = PlayerController::new(Vec3::new(70.0, 0.0, 0.0));
        c.step(&climb, DT, &world);
        assert!(!c.is_on_ladder(), "disabled/fake ladders must not mount");
        // Non-finite input is safe and does not attach.
        let mut c = PlayerController::new(Vec3::new(70.0, 0.0, 0.0));
        c.step(
            &MoveInput {
                forward: f32::NAN,
                ..Default::default()
            },
            DT,
            &world,
        );
        assert!(c.state.position.is_finite());
    }
}
