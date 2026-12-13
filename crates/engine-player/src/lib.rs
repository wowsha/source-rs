//! HL2-feel first-person movement. Constants and formulas: `docs/PLAYER.md`.
//!
//! M4 scope: walk/air movement, jump, crouch, stair stepping, ground/water-less
//! collision response against `engine_core::collision::CollisionQuery`.
//! No weapons, no ladders, no water physics yet. Implemented by the `player`
//! agent.

pub mod constants;

use engine_core::collision::{CollisionQuery, Hull, Trace};
use glam::Vec3;

#[derive(Debug, Clone, Copy, Default)]
pub struct MoveInput {
    pub forward: f32,
    pub side: f32,
    pub jump: bool,
    pub crouch: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct PlayerState {
    /// Feet position? Origin? Document precisely; `PLAYER.md` defines the model.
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

pub struct PlayerController {
    pub state: PlayerState,
    /// Yaw/pitch in degrees, Source conventions (pitch positive = down).
    pub yaw: f32,
    pub pitch: f32,
}

impl PlayerController {
    pub fn new(position: Vec3) -> Self {
        Self {
            state: PlayerState {
                position,
                ..PlayerState::default()
            },
            yaw: 0.0,
            pitch: 0.0,
        }
    }

    /// Advance one fixed simulation step. Returns the trace that ended the move
    /// (useful for landing/step logic and tests).
    pub fn step<W: CollisionQuery>(&mut self, _input: &MoveInput, _dt: f32, _world: &W) -> Trace {
        todo!("implemented by the player agent")
    }

    pub fn look(&mut self, _delta_yaw: f32, _delta_pitch: f32) {
        todo!("implemented by the player agent")
    }
}
