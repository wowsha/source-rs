#![forbid(unsafe_code)]
//! Core primitives shared by every crate: units, ids, common errors, and the
//! plain-data scene handoff between world and renderer.
//!
//! Keep this crate thin. If a type needs I/O, GPU access, or parsing, it does
//! not belong here (see `docs/CRATE_MAP.md`). `glam` is re-exported for call
//! sites; scene types use it but stay free of `wgpu`.

pub mod collision;
pub mod scene;

pub mod units {
    //! Source units: 1 Hammer unit == 1 inch == 0.0254 m exactly (design intent).
    //!
    //! World/player/render code works in Hammer units; conversion to meters
    //! happens once at the renderer boundary via these helpers.

    /// Meters per Hammer unit (1 unit == 1 inch, exactly).
    pub const METERS_PER_UNIT: f32 = 0.0254;
    /// Hammer units per meter.
    pub const UNITS_PER_METER: f32 = 1.0 / METERS_PER_UNIT;
    /// Hammer units per foot (16 units == 1 foot nominally in Source content).
    pub const UNITS_PER_FOOT: f32 = 12.0;

    /// Convenience for logs/HUD; world math stays in Hammer units.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(engine_core::units::to_meters(1.0), 0.0254);
    /// assert_eq!(engine_core::units::to_meters(0.0), 0.0);
    /// ```
    pub fn to_meters(units: f32) -> f32 {
        units * METERS_PER_UNIT
    }

    /// Convert meters back to Hammer units.
    pub fn to_units(meters: f32) -> f32 {
        meters * UNITS_PER_METER
    }
}

pub mod ids {
    //! Newtype ids so face/leaf/prop indices cannot be confused accidentally.

    macro_rules! id_type {
        ($name:ident) => {
            #[doc = concat!("Strongly-typed index: `", stringify!($name), "`.")]
            #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
            pub struct $name(pub u32);

            impl $name {
                /// The zero id (e.g. leaf 0 / worldspawn model), where meaningful.
                pub const ZERO: Self = Self(0);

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

#[cfg(test)]
mod tests {
    use super::error::CoreError;
    use super::ids::{ClusterId, FaceId, LeafId};
    use super::units::{METERS_PER_UNIT, UNITS_PER_METER, to_meters, to_units};

    #[test]
    fn unit_conversion_factors_are_reciprocals() {
        assert_eq!(METERS_PER_UNIT, 0.0254);
        let product = METERS_PER_UNIT * UNITS_PER_METER;
        assert!((product - 1.0).abs() < 1e-6, "product was {product}");
    }

    #[test]
    fn meters_units_round_trip() {
        assert_eq!(to_meters(0.0), 0.0);
        assert_eq!(to_meters(1.0), 0.0254);
        assert!((to_units(1.0) - 39.370_08).abs() < 1e-3);
        for units in [0.0_f32, 1.0, -1.0, 12.0, 100.0] {
            let round_tripped = to_units(to_meters(units));
            assert!(
                (round_tripped - units).abs() < 1e-4,
                "{units} -> {round_tripped}"
            );
        }
    }

    #[test]
    fn ids_expose_index_and_zero() {
        assert_eq!(FaceId(7).index(), 7);
        assert_eq!(LeafId::ZERO.index(), 0);
        assert_eq!(ClusterId::ZERO, ClusterId(0));
        assert!(FaceId(1) < FaceId(2));
    }

    #[test]
    fn core_error_display_includes_message() {
        assert_eq!(
            CoreError::Invalid("bad delta".to_string()).to_string(),
            "invalid input: bad delta"
        );
    }
}
