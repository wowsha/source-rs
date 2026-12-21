//! Movement constants verified against Source SDK 2013 (`docs/PLAYER.md`,
//! `docs/VERIFICATION.md` V4). Values are Hammer units / seconds.

/// sv_gravity (HL2 branch)
pub const GRAVITY: f32 = 600.0;
/// sv_maxspeed (ceiling)
pub const MAX_SPEED: f32 = 320.0;
/// hl2_walkspeed
pub const WALK_SPEED: f32 = 150.0;
/// hl2_normspeed
pub const NORM_SPEED: f32 = 190.0;
/// hl2_sprintspeed
pub const SPRINT_SPEED: f32 = 320.0;
/// sv_accelerate
pub const ACCELERATE: f32 = 10.0;
/// sv_airaccelerate
pub const AIR_ACCELERATE: f32 = 10.0;
/// Air wish-speed clamp used by `AirMove` (the air-strafe quirk).
pub const AIR_MAX_WISH_SPEED: f32 = 30.0;
/// sv_friction
pub const FRICTION: f32 = 4.0;
/// sv_stopspeed
pub const STOP_SPEED: f32 = 100.0;
/// Jump impulse for g = 600 (21-unit apex). NOT sqrt(2*g*45).
pub const JUMP_IMPULSE: f32 = 160.0;
/// HL2 SP jump boost fraction when not sprinting and not ducked
/// (`gamemovement.cpp` CheckJumpButton, `maxClients == 1` branch).
pub const JUMP_BOOST_NORMAL: f32 = 0.5;
/// HL2 SP jump boost fraction while sprinting or ducked (same site).
pub const JUMP_BOOST_SPRINT_OR_DUCK: f32 = 0.1;
/// Duck speed crop on the ground (`HandleDuckingSpeedCrop`, frac 0.33333333).
/// Airborne ducked input is NOT cropped in Source.
pub const DUCK_SPEED_CROP: f32 = 1.0 / 3.0;
/// sv_stepsize
pub const STEP_HEIGHT: f32 = 18.0;
/// DIST_EPSILON added to step traces in `StepMove`/`StayOnGround`.
pub const STEP_EPSILON: f32 = 0.03125;
/// Downward ground-probe distance in `CategorizePosition` (`flOffset`).
pub const GROUND_PROBE_DISTANCE: f32 = 2.0;
/// Upward speed above which the player is definitely not grounded
/// (`NON_JUMP_VELOCITY` in `CategorizePosition`).
pub const NON_JUMP_VELOCITY: f32 = 140.0;
/// Minimum slope for standing: ground normal.z >= 0.7.
pub const GROUND_NORMAL_Z: f32 = 0.7;
/// sv_maxvelocity (per-axis clamp in `CheckVelocity`)
pub const MAX_VELOCITY: f32 = 3500.0;
/// Internal dt clamp: callers step at 1/120; a single step never exceeds
/// this (mirrors the documented 0.05 s frame clamp, PLAYER.md §7).
pub const MAX_DT: f32 = 0.05;
/// Slide iterations in `TryPlayerMove` (`numbumps = 4`, Source `numbumps`)
pub const MAX_SLIDE_BUMPS: usize = 4;
/// Maximum mount distance for ladders (`CGameMovement::LadderDistance` /
/// HL2 `Findladder` maxdist, Hammer units).
pub const LADDER_MAX_MOUNT_DISTANCE: f32 = 64.0;
/// HL2 usable-ladder auto-mount cone distance (`CheckLadderAutoMountCone`).
pub const LADDER_AUTO_MOUNT_DISTANCE: f32 = 32.0;
/// HL2 `sv_ladderautomountdot` tolerance for looking along the ladder axis.
pub const LADDER_AUTO_MOUNT_DOT: f32 = 0.4;
/// Source `MAX_CLIMB_SPEED` (vertical ladder climb speed, u/s).
pub const LADDER_CLIMB_SPEED: f32 = 200.0;
/// Lateral slide speed across the ladder face (u/s).
pub const LADDER_LATERAL_SPEED: f32 = 150.0;
/// Source ladder jump-off speed along the ladder face normal (`270`).
pub const LADDER_JUMP_OFF_SPEED: f32 = 270.0;
/// HL2 usable-ladder jump bonus upward velocity unless looking downward.
pub const LADDER_JUMP_UP_BONUS: f32 = 50.0;
/// Source `info_ladder_dismount` search radius (Hammer units).
pub const LADDER_DISMOUNT_RADIUS: f32 = 100.0;
/// Grace period after jumping/dismounting before auto-mounting again.
pub const LADDER_REATTACH_COOLDOWN: f32 = 0.4;

/// Standing eye height above the feet origin.
pub const EYE_HEIGHT_STANDING: f32 = 64.0;
/// Ducked eye height above the feet origin.
pub const EYE_HEIGHT_DUCKED: f32 = 28.0;

pub fn eye_height(ducked: bool) -> f32 {
    if ducked {
        EYE_HEIGHT_DUCKED
    } else {
        EYE_HEIGHT_STANDING
    }
}
