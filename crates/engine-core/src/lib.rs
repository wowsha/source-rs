//! Core primitives shared by every crate: units, ids, and common errors.
//!
//! Keep this crate thin. If a type needs I/O, GPU access, or parsing, it does
//! not belong here (see `docs/CRATE_MAP.md`).

pub mod units {
    //! Source units: 1 Hammer unit == 1 inch == 0.0254 m exactly (design intent).

    pub const METERS_PER_UNIT: f32 = 0.0254;
    pub const UNITS_PER_METER: f32 = 1.0 / METERS_PER_UNIT;

    /// Convenience for logs/HUD; world math stays in Hammer units.
    pub fn to_meters(units: f32) -> f32 {
        units * METERS_PER_UNIT
    }

    pub fn to_units(meters: f32) -> f32 {
        meters * UNITS_PER_METER
    }
}

pub mod ids {
    //! Newtype ids so face/leaf/prop indices cannot be confused accidentally.

    macro_rules! id_type {
        ($name:ident) => {
            #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
            pub struct $name(pub u32);

            impl $name {
                pub fn index(self) -> usize {
                    self.0 as usize
                }
            }
        };
    }

    id_type!(FaceId);
    id_type!(LeafId);
    id_type!(ClusterId);
    id_type!(EntityId);
    id_type!(ModelId);
}

pub mod error {
    use thiserror::Error;

    #[derive(Debug, Error)]
    pub enum CoreError {
        #[error("invalid input: {0}")]
        Invalid(String),
    }
}
