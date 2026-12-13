//! Movement constants verified against Source SDK 2013 (`docs/PLAYER.md`,
//! `docs/VERIFICATION.md` V4). Values are Hammer units / seconds.

/// sv_gravity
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
/// sv_stepsize
pub const STEP_HEIGHT: f32 = 18.0;
/// sv_maxvelocity
pub const MAX_VELOCITY: f32 = 3500.0;
/// Standing eye height above the origin used by `PlayerState.position`.
pub const EYE_HEIGHT_STANDING: f32 = 64.0;
/// Ducked eye height.
pub const EYE_HEIGHT_DUCKED: f32 = 28.0;

pub fn eye_height(ducked: bool) -> f32 {
    if ducked {
        EYE_HEIGHT_DUCKED
    } else {
        EYE_HEIGHT_STANDING
    }
}
