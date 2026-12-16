//! PCF (Source particle system definition) parsing.
//!
//! A `.pcf` file is a binary DMX document whose root holds
//! `particleSystemDefinitions`: an array of `DmeParticleSystemDefinition`
//! elements. Each definition carries renderers, emitters, initializers,
//! operators and nested children. This module maps the DMX tree onto typed
//! Rust definitions for the common HL2 module set; unknown modules are
//! ignored (counted in [`ParticleSystemDef::unknown_modules`]) so newer or
//! exotic content degrades visibly instead of failing. Attribute names and
//! defaults follow Source SDK 2013 `public/particles/particles.h` and the
//! noclip PCF reader (MIT, semantic reference).

use std::collections::HashMap;
use std::sync::Arc;

use crate::dmx::{self, DmxElement, DmxFile, DmxValue};

#[derive(Debug, Clone)]
pub struct ChildSystem {
    pub delay: f32,
    pub def: Arc<ParticleSystemDef>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RendererModule {
    AnimatedSprites {
        animation_rate: f32,
        orientation_type: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EmitterModule {
    Continuous {
        rate: f32,
        duration: f32,
        start_time: f32,
        scale_to_control_points: f32,
    },
    Instantaneous {
        num_to_emit: u32,
        start_time: f32,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum InitializerModule {
    PositionWithinSphereRandom {
        dist_min: f32,
        dist_max: f32,
        dist_bias: [f32; 3],
        bias_in_local_coords: bool,
        control_point: u32,
        speed_min: f32,
        speed_max: f32,
        speed_random_exponent: f32,
        speed_local_min: [f32; 3],
        speed_local_max: [f32; 3],
        randomly_distribute_to_highest_cp: bool,
    },
    PositionWithinBoxRandom {
        min: [f32; 3],
        max: [f32; 3],
        control_point: u32,
    },
    PositionModifyOffsetRandom {
        min: [f32; 3],
        max: [f32; 3],
        in_local_space: bool,
        proportional_to_radius: bool,
        control_point: u32,
    },
    LifetimeRandom {
        min: f32,
        max: f32,
        random_exponent: f32,
    },
    LifetimeFromSequence {
        frames_per_second: f32,
    },
    LifetimePreAgeNoise {
        time_scale: f32,
        spatial_scale: f32,
        time_offset: f32,
        spatial_offset: [f32; 3],
        absolute_value: bool,
        invert_absolute_value: bool,
        start_age_min: f32,
        start_age_max: f32,
    },
    AlphaRandom {
        min: f32,
        max: f32,
        random_exponent: f32,
    },
    ColorRandom {
        color1: [f32; 3],
        color2: [f32; 3],
    },
    RadiusRandom {
        min: f32,
        max: f32,
        random_exponent: f32,
    },
    TrailLengthRandom {
        min: f32,
        max: f32,
        random_exponent: f32,
    },
    RotationRandom {
        initial: f32,
        min: f32,
        max: f32,
        random_exponent: f32,
    },
    RotationYawRandom {
        initial: f32,
        min: f32,
        max: f32,
        random_exponent: f32,
    },
    RotationYawFlipRandom {
        flip_percentage: f32,
    },
    SequenceRandom {
        min: i32,
        max: i32,
    },
    SequenceTwoRandom {
        min: i32,
        max: i32,
    },
    VelocityNoise {
        control_point: u32,
        time_scale: f32,
        spatial_scale: f32,
        time_offset: f32,
        spatial_offset: [f32; 3],
        absolute_value: [f32; 3],
        invert_abs_value: [f32; 3],
        out_min: [f32; 3],
        out_max: [f32; 3],
        local_space: bool,
    },
    NoiseToScalar {
        output_field: u32,
        time_scale: f32,
        spatial_scale: f32,
        time_offset: f32,
        spatial_offset: [f32; 3],
        absolute_value: bool,
        invert_absolute_value: bool,
        out_min: f32,
        out_max: f32,
    },
    InitialScalarRemap {
        input_field: u32,
        output_field: u32,
        input_min: f32,
        input_max: f32,
        output_min: f32,
        output_max: f32,
        only_active_in_range: bool,
        output_scalar_of_initial_range: bool,
    },
    VelocityInheritFromControlPoint {
        control_point: u32,
        local_space: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum OperatorModule {
    LifespanDecay,
    MovementBasic {
        gravity: [f32; 3],
        drag: f32,
    },
    MovementLockToControlPoint {
        control_point: u32,
    },
    MovementDampenRelativeToControlPoint {
        control_point: u32,
        dampen_scale: f32,
        falloff_range: f32,
    },
    AlphaFadeInRandom {
        time_min: f32,
        time_max: f32,
        exponent: f32,
        proportional: bool,
    },
    AlphaFadeOutRandom {
        time_min: f32,
        time_max: f32,
        exponent: f32,
        proportional: bool,
    },
    AlphaFadeInSimple {
        proportional_fade_in_time: f32,
    },
    AlphaFadeOutSimple {
        proportional_fade_out_time: f32,
    },
    AlphaFadeAndDecay {
        start_alpha: f32,
        end_alpha: f32,
        start_fade_in_time: f32,
        end_fade_in_time: f32,
        start_fade_out_time: f32,
        end_fade_out_time: f32,
    },
    RadiusScale {
        start_time: f32,
        end_time: f32,
        radius_start_scale: f32,
        radius_end_scale: f32,
        ease_in_and_out: bool,
        scale_bias: f32,
    },
    ColorFade {
        color_fade: [f32; 3],
        start_time: f32,
        end_time: f32,
        ease_in_and_out: bool,
    },
    RotationSpinRoll {
        spin_rate_degrees: f32,
        spin_rate_min: f32,
        spin_stop_time: f32,
    },
    OscillateScalar {
        field: u32,
        rate_min: f32,
        rate_max: f32,
        frequency_min: f32,
        frequency_max: f32,
        proportional: bool,
        start_min: f32,
        start_max: f32,
        end_min: f32,
        end_max: f32,
        start_end_proportional: bool,
        multiplier: f32,
        start_phase: f32,
    },
    CullRandom {
        start_time: f32,
        end_time: f32,
        time_exponent: f32,
        percentage: f32,
    },
    NoiseVector {
        field: u32,
        noise_scale: f32,
        out_min: [f32; 3],
        out_max: [f32; 3],
    },
    OscillateVector {
        field: u32,
        rate_min: f32,
        rate_max: f32,
        frequency_min: f32,
        frequency_max: f32,
        multiplier: f32,
        start_phase: f32,
    },
}

#[derive(Debug, Clone)]
pub struct ParticleSystemDef {
    pub name: String,
    pub max_particles: usize,
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    pub material: String,
    pub radius: f32,
    pub color: [f32; 4],
    /// Radians (PCF stores degrees).
    pub rotation: f32,
    pub sequence_number: f32,
    pub sequence_number2: f32,
    pub renderers: Vec<RendererModule>,
    pub emitters: Vec<EmitterModule>,
    pub initializers: Vec<InitializerModule>,
    pub operators: Vec<OperatorModule>,
    pub children: Vec<ChildSystem>,
    pub unknown_modules: Vec<String>,
}

impl Default for ParticleSystemDef {
    fn default() -> Self {
        Self {
            name: String::new(),
            max_particles: 1000,
            bbox_min: [0.0; 3],
            bbox_max: [0.0; 3],
            material: String::new(),
            radius: 5.0,
            color: [1.0; 4],
            rotation: 0.0,
            sequence_number: 0.0,
            sequence_number2: 0.0,
            renderers: Vec::new(),
            emitters: Vec::new(),
            initializers: Vec::new(),
            operators: Vec::new(),
            children: Vec::new(),
            unknown_modules: Vec::new(),
        }
    }
}

impl ParticleSystemDef {
    pub fn has_animated_sprite_renderer(&self) -> bool {
        self.renderers
            .iter()
            .any(|r| matches!(r, RendererModule::AnimatedSprites { .. }))
    }

    /// Whether any module writes colour / alpha / radius / rotation streams.
    pub fn writes_alpha(&self) -> bool {
        self.initializers.iter().any(|i| {
            matches!(
                i,
                InitializerModule::AlphaRandom { .. }
                    | InitializerModule::NoiseToScalar {
                        output_field: 7,
                        ..
                    }
            )
        }) || self.operators.iter().any(|o| {
            matches!(
                o,
                OperatorModule::AlphaFadeInRandom { .. }
                    | OperatorModule::AlphaFadeOutRandom { .. }
                    | OperatorModule::AlphaFadeInSimple { .. }
                    | OperatorModule::AlphaFadeOutSimple { .. }
                    | OperatorModule::AlphaFadeAndDecay { .. }
                    | OperatorModule::OscillateScalar { field: 7, .. }
            )
        })
    }

    pub fn writes_radius(&self) -> bool {
        self.initializers.iter().any(|i| {
            matches!(
                i,
                InitializerModule::RadiusRandom { .. }
                    | InitializerModule::NoiseToScalar {
                        output_field: 3,
                        ..
                    }
            )
        }) || self.operators.iter().any(|o| {
            matches!(
                o,
                OperatorModule::RadiusScale { .. }
                    | OperatorModule::OscillateScalar { field: 3, .. }
            )
        })
    }

    pub fn writes_rotation(&self) -> bool {
        self.initializers.iter().any(|i| {
            matches!(
                i,
                InitializerModule::RotationRandom { .. }
                    | InitializerModule::RotationYawRandom { .. }
                    | InitializerModule::RotationYawFlipRandom { .. }
                    | InitializerModule::NoiseToScalar {
                        output_field: 4,
                        ..
                    }
            )
        }) || self.operators.iter().any(|o| {
            matches!(
                o,
                OperatorModule::RotationSpinRoll { .. }
                    | OperatorModule::OscillateScalar { field: 4, .. }
            )
        })
    }

    pub fn writes_color(&self) -> bool {
        self.initializers.iter().any(|i| {
            matches!(
                i,
                InitializerModule::ColorRandom { .. }
                    | InitializerModule::NoiseToScalar {
                        output_field: 6,
                        ..
                    }
            )
        }) || self.operators.iter().any(|o| {
            matches!(
                o,
                OperatorModule::ColorFade { .. }
                    | OperatorModule::NoiseVector { field: 6, .. }
                    | OperatorModule::OscillateVector { field: 6, .. }
            )
        })
    }

    pub fn needs_prev_position(&self) -> bool {
        self.operators
            .iter()
            .any(|o| matches!(o, OperatorModule::MovementBasic { .. }))
    }
}

/// All particle system definitions parsed from one or more PCF files.
#[derive(Debug, Clone, Default)]
pub struct ParticleDatabase {
    defs: HashMap<String, ParticleSystemDef>,
    /// Lookup is ASCII case-insensitive (Source names are case-sensitive in
    /// practice, but map entities sometimes differ in case).
    lower_names: HashMap<String, String>,
}

impl ParticleDatabase {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.defs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }

    pub fn insert(&mut self, def: ParticleSystemDef) {
        let lower = def.name.to_ascii_lowercase();
        self.lower_names.insert(lower, def.name.clone());
        self.defs.insert(def.name.clone(), def);
    }

    pub fn get(&self, name: &str) -> Option<&ParticleSystemDef> {
        self.defs.get(name).or_else(|| {
            self.lower_names
                .get(&name.to_ascii_lowercase())
                .and_then(|real| self.defs.get(real))
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.defs.keys().map(String::as_str)
    }

    /// Parse all definitions from a PCF document.
    pub fn parse_pcf(&mut self, bytes: &[u8]) -> Result<usize, crate::ParticleError> {
        let file = dmx::parse(bytes)?;
        let root = file
            .root()
            .ok_or_else(|| crate::ParticleError::Pcf("empty DMX document".into()))?;
        let mut count = 0usize;
        if let Some(defs) = root
            .attr("particleSystemDefinitions")
            .and_then(DmxValue::as_array)
        {
            for value in defs {
                if let Some(elem) = file.element_ref(value) {
                    let def = parse_def(&file, elem, 0)?;
                    self.insert(def);
                    count += 1;
                }
            }
        }
        Ok(count)
    }
}

fn err(msg: impl Into<String>) -> crate::ParticleError {
    crate::ParticleError::Pcf(msg.into())
}

fn parse_def(
    file: &DmxFile,
    elem: &DmxElement,
    depth: u32,
) -> Result<ParticleSystemDef, crate::ParticleError> {
    if depth > 16 {
        return Err(err("PCF child nesting too deep"));
    }
    let mut def = ParticleSystemDef {
        name: elem.name.clone(),
        max_particles: elem.i64("max_particles", 1000).clamp(1, 100_000) as usize,
        bbox_min: elem.vec3("bounding_box_min", [0.0; 3]),
        bbox_max: elem.vec3("bounding_box_max", [0.0; 3]),
        material: elem.str("material").unwrap_or("").to_string(),
        radius: elem.f32("radius", 5.0),
        color: elem.color("color", [1.0; 4]),
        rotation: elem.f32("rotation", 0.0).to_radians(),
        sequence_number: elem.f32("sequence_number", 0.0),
        sequence_number2: elem.f32("sequence_number 1", 0.0),
        ..ParticleSystemDef::default()
    };

    for key in ["renderers", "emitters", "initializers", "operators"] {
        let Some(list) = elem.attr(key).and_then(DmxValue::as_array) else {
            continue;
        };
        for value in list {
            let Some(module) = file.element_ref(value) else {
                continue;
            };
            let function = module.str("functionName").unwrap_or(module.name.as_str());
            match key {
                "renderers" => match parse_renderer(module, function) {
                    Some(r) => def.renderers.push(r),
                    None => def.unknown_modules.push(format!("renderer:{function}")),
                },
                "emitters" => match parse_emitter(module, function) {
                    Some(e) => def.emitters.push(e),
                    None => def.unknown_modules.push(format!("emitter:{function}")),
                },
                "initializers" => match parse_initializer(module, function) {
                    Some(i) => def.initializers.push(i),
                    None => def.unknown_modules.push(format!("initializer:{function}")),
                },
                "operators" => match parse_operator(module, function) {
                    Some(o) => def.operators.push(o),
                    None => def.unknown_modules.push(format!("operator:{function}")),
                },
                _ => {}
            }
        }
    }

    if let Some(children) = elem.attr("children").and_then(DmxValue::as_array) {
        for value in children {
            let Some(child_wrapper) = file.element_ref(value) else {
                continue;
            };
            let delay = child_wrapper.f32("delay", 0.0);
            let Some(child_elem) = child_wrapper
                .attr("child")
                .and_then(|v| file.element_ref(v))
            else {
                continue;
            };
            let child_def = parse_def(file, child_elem, depth + 1)?;
            def.children.push(ChildSystem {
                delay,
                def: Arc::new(child_def),
            });
        }
    }
    Ok(def)
}

fn parse_renderer(e: &DmxElement, function: &str) -> Option<RendererModule> {
    match function {
        "render_animated_sprites" => Some(RendererModule::AnimatedSprites {
            animation_rate: e.f32("animation rate", 1.0),
            orientation_type: e.i64("orientation_type", 0).clamp(0, 2) as u32,
        }),
        _ => None,
    }
}

fn parse_emitter(e: &DmxElement, function: &str) -> Option<EmitterModule> {
    match function {
        // `emit_continuously` is the shipped HL2 name; accept the editor/API
        // spellings as aliases too.
        "emit_continuously" | "emit_continuous" | "emit_continuous_shell" => {
            Some(EmitterModule::Continuous {
                rate: e.f32("emission_rate", 100.0),
                duration: e.f32("emission_duration", 0.0),
                start_time: e.f32("emission_start_time", 0.0),
                scale_to_control_points: e.f32("scale emission to used control points", 0.0),
            })
        }
        "emit_instantaneously" | "emit_instantaneous" | "emit_continuous_instantaneous" => {
            Some(EmitterModule::Instantaneous {
                num_to_emit: e.i64("num_to_emit", 1).clamp(0, 100_000) as u32,
                start_time: e.f32("emission_start_time", 0.0),
            })
        }
        _ => None,
    }
}

fn parse_initializer(e: &DmxElement, function: &str) -> Option<InitializerModule> {
    let lower = function.to_ascii_lowercase();
    Some(match lower.as_str() {
        "position within sphere random" => InitializerModule::PositionWithinSphereRandom {
            dist_min: e.f32("distance_min", 0.0),
            dist_max: e.f32("distance_max", 0.0),
            dist_bias: e.vec3("distance_bias", [1.0; 3]),
            bias_in_local_coords: e.bool("bias in local system", false),
            control_point: e.u32("control_point_number", 0),
            speed_min: e.f32("speed_min", 0.0),
            speed_max: e.f32("speed_max", 0.0),
            speed_random_exponent: e.f32("speed_random_exponent", 1.0),
            speed_local_min: e.vec3("speed_in_local_coordinate_system_min", [0.0; 3]),
            speed_local_max: e.vec3("speed_in_local_coordinate_system_max", [0.0; 3]),
            randomly_distribute_to_highest_cp: e.bool(
                "randomly distribute to highest supplied Control Point",
                false,
            ),
        },
        "position within box random" => InitializerModule::PositionWithinBoxRandom {
            min: e.vec3("min", [0.0; 3]),
            max: e.vec3("max", [0.0; 3]),
            control_point: e.u32("control point number", 0),
        },
        "position modify offset random" => InitializerModule::PositionModifyOffsetRandom {
            min: e.vec3("offset min", [0.0; 3]),
            max: e.vec3("offset max", [0.0; 3]),
            in_local_space: e.bool("offset in local space 0/1", false),
            proportional_to_radius: e.bool("offset proportional to radius 0/1", false),
            control_point: e.u32("control_point_number", 0),
        },
        "lifetime random" => InitializerModule::LifetimeRandom {
            min: e.f32("lifetime_min", 0.0),
            max: e.f32("lifetime_max", 0.0),
            random_exponent: e.f32("lifetime_random_exponent", 1.0),
        },
        "lifetime from sequence" => InitializerModule::LifetimeFromSequence {
            frames_per_second: e.f32("Frames Per Second", 30.0),
        },
        "lifetime pre-age noise" => InitializerModule::LifetimePreAgeNoise {
            time_scale: e.f32("time noise coordinate scale", 1.0),
            spatial_scale: e.f32("spatial noise coordinate scale", 1.0),
            time_offset: e.f32("time coordinate offset", 0.0),
            spatial_offset: e.vec3("spatial coordinate offset", [0.0; 3]),
            absolute_value: e.bool("absolute value", false),
            invert_absolute_value: e.bool("invert absolute value", false),
            start_age_min: e.f32("start age minimum", 0.0),
            start_age_max: e.f32("start age maximum", 0.0),
        },
        "alpha random" => InitializerModule::AlphaRandom {
            min: e.f32("alpha_min", 255.0) / 255.0,
            max: e.f32("alpha_max", 255.0) / 255.0,
            random_exponent: e.f32("alpha_random_exponent", 1.0),
        },
        "color random" => {
            let c1 = e.color("color1", [1.0; 4]);
            let c2 = e.color("color2", [1.0; 4]);
            InitializerModule::ColorRandom {
                color1: [c1[0], c1[1], c1[2]],
                color2: [c2[0], c2[1], c2[2]],
            }
        }
        "radius random" => InitializerModule::RadiusRandom {
            min: e.f32("radius_min", 1.0),
            max: e.f32("radius_max", 1.0),
            random_exponent: e.f32("radius_random_exponent", 1.0),
        },
        "trail length random" => InitializerModule::TrailLengthRandom {
            min: e.f32("length_min", 0.1),
            max: e.f32("length_max", 0.1),
            random_exponent: e.f32("length_random_exponent", 1.0),
        },
        "rotation random" => InitializerModule::RotationRandom {
            initial: e.f32("rotation_initial", 0.0).to_radians(),
            min: e.f32("rotation_offset_min", 0.0).to_radians(),
            max: e.f32("rotation_offset_max", 360.0).to_radians(),
            random_exponent: e.f32("rotation_random_exponent", 1.0),
        },
        "rotation yaw random" => InitializerModule::RotationYawRandom {
            initial: e.f32("yaw_initial", 0.0).to_radians(),
            min: e.f32("yaw_offset_min", 0.0).to_radians(),
            max: e.f32("yaw_offset_max", 360.0).to_radians(),
            random_exponent: e.f32("yaw_random_exponent", 1.0),
        },
        "rotation yaw flip random" => InitializerModule::RotationYawFlipRandom {
            flip_percentage: e.f32("Flip Percentage", 0.5),
        },
        "sequence random" => InitializerModule::SequenceRandom {
            min: e.i64("sequence_min", 0) as i32,
            max: e.i64("sequence_max", 0) as i32,
        },
        "sequence two random" => InitializerModule::SequenceTwoRandom {
            min: e.i64("sequence_min", 0) as i32,
            max: e.i64("sequence_max", 0) as i32,
        },
        "velocity noise" => InitializerModule::VelocityNoise {
            control_point: e.u32("Control Point Number", 0),
            time_scale: e.f32("Time Noise Coordinate Scale", 1.0),
            spatial_scale: e.f32("Spatial Noise Coordinate Scale", 1.0),
            time_offset: e.f32("Time Coordinate Offset", 0.0),
            spatial_offset: e.vec3("Spatial Coordinate Offset", [0.0; 3]),
            absolute_value: e.vec3("Absolute Value", [0.0; 3]),
            invert_abs_value: e.vec3("Invert Abs Value", [0.0; 3]),
            out_min: e.vec3("output minimum", [0.0; 3]),
            out_max: e.vec3("output maximum", [0.0; 3]),
            local_space: e.bool("Apply Velocity in Local Space (0/1)", false),
        },
        "remap noise to scalar" => InitializerModule::NoiseToScalar {
            output_field: e.u32("output field", 0),
            time_scale: e.f32("time noise coordinate scale", 1.0),
            spatial_scale: e.f32("spatial noise coordinate scale", 1.0),
            time_offset: e.f32("time coordinate offset", 0.0),
            spatial_offset: e.vec3("spatial coordinate offset", [0.0; 3]),
            absolute_value: e.bool("absolute value", false),
            invert_absolute_value: e.bool("invert absolute value", false),
            out_min: e.f32("output minimum", 0.0),
            out_max: e.f32("output maximum", 1.0),
        },
        "remap initial scalar" => InitializerModule::InitialScalarRemap {
            input_field: e.u32("input field", 0),
            output_field: e.u32("output field", 0),
            input_min: e.f32("input minimum", 0.0),
            input_max: e.f32("input maximum", 1.0),
            output_min: e.f32("output minimum", 0.0),
            output_max: e.f32("output maximum", 1.0),
            only_active_in_range: e.bool("only active within specified input range", false),
            output_scalar_of_initial_range: e
                .bool("output is scalar of initial random range", false),
        },
        "velocity inherit from control point" => {
            InitializerModule::VelocityInheritFromControlPoint {
                control_point: e.u32("control point number", 0),
                local_space: e.bool("Apply Velocity in Local Space (0/1)", false),
            }
        }
        _ => return None,
    })
}

fn parse_operator(e: &DmxElement, function: &str) -> Option<OperatorModule> {
    let lower = function.to_ascii_lowercase();
    Some(match lower.as_str() {
        "lifespan decay" => OperatorModule::LifespanDecay,
        "movement basic" => OperatorModule::MovementBasic {
            gravity: e.vec3("gravity", [0.0; 3]),
            drag: e.f32("drag", 0.0),
        },
        "movement lock to control point" => OperatorModule::MovementLockToControlPoint {
            control_point: e.u32("control_point_number", 0),
        },
        "movement dampen relative to control point" => {
            OperatorModule::MovementDampenRelativeToControlPoint {
                control_point: e.u32("control_point_number", 0),
                dampen_scale: e.f32("dampen scale", 0.0),
                falloff_range: e.f32("falloff range", 0.0),
            }
        }
        "alpha fade in random" => OperatorModule::AlphaFadeInRandom {
            time_min: e.f32("fade in time min", 0.25),
            time_max: e.f32("fade in time max", 0.25),
            exponent: e.f32("fade in time exponent", 1.0),
            proportional: e.bool("proportional 0/1", true),
        },
        "alpha fade out random" => OperatorModule::AlphaFadeOutRandom {
            time_min: e.f32("fade out time min", 0.25),
            time_max: e.f32("fade out time max", 0.25),
            exponent: e.f32("fade out time exponent", 1.0),
            proportional: e.bool("proportional 0/1", true),
        },
        "alpha fade in simple" => OperatorModule::AlphaFadeInSimple {
            proportional_fade_in_time: e.f32("proportional fade in time", 0.25),
        },
        "alpha fade out simple" => OperatorModule::AlphaFadeOutSimple {
            proportional_fade_out_time: e.f32("proportional fade out time", 0.25),
        },
        "alpha fade and decay" => OperatorModule::AlphaFadeAndDecay {
            start_alpha: e.f32("start_alpha", 1.0),
            end_alpha: e.f32("end_alpha", 0.0),
            start_fade_in_time: e.f32("start_fade_in_time", 0.0),
            end_fade_in_time: e.f32("end_fade_in_time", 0.5),
            start_fade_out_time: e.f32("start_fade_out_time", 0.5),
            end_fade_out_time: e.f32("end_fade_out_time", 1.0),
        },
        "radius scale" => OperatorModule::RadiusScale {
            start_time: e.f32("start_time", 0.0),
            end_time: e.f32("end_time", 1.0),
            radius_start_scale: e.f32("radius_start_scale", 1.0),
            radius_end_scale: e.f32("radius_end_scale", 1.0),
            ease_in_and_out: e.bool("ease_in_and_out", false),
            scale_bias: e.f32("scale_bias", 0.5),
        },
        "color fade" => {
            let c = e.color("color_fade", [1.0; 4]);
            OperatorModule::ColorFade {
                color_fade: [c[0], c[1], c[2]],
                start_time: e.f32("fade_start_time", 0.0),
                end_time: e.f32("fade_end_time", 1.0),
                ease_in_and_out: e.bool("ease_in_and_out", true),
            }
        }
        "rotation spin roll" => OperatorModule::RotationSpinRoll {
            spin_rate_degrees: e.f32("spin_rate_degrees", 1.0),
            spin_rate_min: e.f32("spin_rate_min", 0.0),
            spin_stop_time: e.f32("spin_stop_time", 0.0),
        },
        "oscillate scalar" => OperatorModule::OscillateScalar {
            field: e.u32("oscillation field", 3),
            rate_min: e.f32("oscillation rate min", 0.0),
            rate_max: e.f32("oscillation rate max", 0.0),
            frequency_min: e.f32("oscillation frequency min", 0.25),
            frequency_max: e.f32("oscillation frequency max", 0.25),
            proportional: e.bool("proportional 0/1", true),
            start_min: e.f32("start time min", 0.0),
            start_max: e.f32("start time max", 0.0),
            end_min: e.f32("end time min", 1.0),
            end_max: e.f32("end time max", 1.0),
            start_end_proportional: e.bool("start/end proportional", true),
            multiplier: e.f32("oscillation multiplier", 2.0),
            start_phase: e.f32("oscillation start phase", 0.5),
        },
        "cull random" => OperatorModule::CullRandom {
            start_time: e.f32("Cull Start Time", 0.0),
            end_time: e.f32("Cull End Time", 0.1),
            time_exponent: e.f32("Cull Time Exponent", 1.0),
            percentage: e.f32("Cull Percentage", 1.0),
        },
        "noise vector" => OperatorModule::NoiseVector {
            field: e.u32("output field", 0),
            noise_scale: e.f32("noise coordinate scale", 1.0),
            out_min: e.vec3("output minimum", [0.0; 3]),
            out_max: e.vec3("output maximum", [0.0; 3]),
        },
        "oscillate vector" => OperatorModule::OscillateVector {
            field: e.u32("output field", 0),
            rate_min: e.f32("oscillation rate min", 0.0),
            rate_max: e.f32("oscillation rate max", 0.0),
            frequency_min: e.f32("oscillation frequency min", 0.25),
            frequency_max: e.f32("oscillation frequency max", 0.25),
            multiplier: e.f32("oscillation multiplier", 2.0),
            start_phase: e.f32("oscillation start phase", 0.5),
        },
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestAttrs = Vec<(String, DmxValue)>;
    type TestElement = (String, String, TestAttrs);

    /// Tiny DMX v2 PCF builder for synthetic parser tests.
    struct Builder {
        strings: Vec<String>,
        elements: Vec<TestElement>,
    }

    impl Builder {
        fn new() -> Self {
            Self {
                strings: Vec::new(),
                elements: Vec::new(),
            }
        }
        fn s(&mut self, text: &str) -> u16 {
            if let Some(i) = self.strings.iter().position(|s| s == text) {
                return i as u16;
            }
            self.strings.push(text.to_string());
            (self.strings.len() - 1) as u16
        }
        fn add(&mut self, ty: &str, name: &str, attrs: Vec<(&str, DmxValue)>) -> u32 {
            self.s(ty);
            for (k, _) in &attrs {
                self.s(k);
            }
            let idx = self.elements.len() as u32;
            self.elements.push((
                ty.to_string(),
                name.to_string(),
                attrs.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            ));
            idx
        }
        fn build(&mut self) -> Vec<u8> {
            let mut b = Vec::new();
            b.extend_from_slice(b"<!-- dmx encoding binary 2 format pcf 1 -->\0");
            let strings = self.strings.clone();
            b.extend_from_slice(&(strings.len() as u16).to_le_bytes());
            for s in &strings {
                b.extend_from_slice(s.as_bytes());
                b.push(0);
            }
            b.extend_from_slice(&(self.elements.len() as u32).to_le_bytes());
            let elems = self.elements.clone();
            for (ty, name, _) in &elems {
                let ti = strings.iter().position(|s| s == ty).unwrap() as u16;
                b.extend_from_slice(&ti.to_le_bytes());
                b.extend_from_slice(name.as_bytes());
                b.push(0);
                b.extend_from_slice(&[0u8; 16]);
            }
            for (_, _, attrs) in &elems {
                b.extend_from_slice(&(attrs.len() as u32).to_le_bytes());
                for (name, value) in attrs {
                    let ni = strings.iter().position(|s| s == name).unwrap() as u16;
                    b.extend_from_slice(&ni.to_le_bytes());
                    write_value(&mut b, value);
                }
            }
            b
        }
    }

    fn write_value(b: &mut Vec<u8>, v: &DmxValue) {
        match v {
            DmxValue::Element(i) => {
                b.push(1);
                b.extend_from_slice(&(*i as u32).to_le_bytes());
            }
            DmxValue::Int(i) => {
                b.push(2);
                b.extend_from_slice(&i.to_le_bytes());
            }
            DmxValue::Float(f) => {
                b.push(3);
                b.extend_from_slice(&f.to_le_bytes());
            }
            DmxValue::Bool(x) => {
                b.push(4);
                b.push(u8::from(*x));
            }
            DmxValue::String(s) => {
                b.push(5);
                b.extend_from_slice(s.as_bytes());
                b.push(0);
            }
            DmxValue::Color(c) => {
                b.push(8);
                for x in c {
                    b.push((x * 255.0).round() as u8);
                }
            }
            DmxValue::Vector3(v) => {
                b.push(10);
                for x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            DmxValue::Array(items) => {
                let ty = match items.first() {
                    Some(DmxValue::Element(_)) => 15u8,
                    Some(DmxValue::Int(_)) => 16,
                    Some(DmxValue::Float(_)) => 17,
                    Some(DmxValue::String(_)) => 19,
                    _ => 15,
                };
                b.push(ty);
                b.extend_from_slice(&(items.len() as u32).to_le_bytes());
                for item in items {
                    match item {
                        DmxValue::Element(i) => b.extend_from_slice(&(*i as u32).to_le_bytes()),
                        DmxValue::Int(i) => b.extend_from_slice(&i.to_le_bytes()),
                        DmxValue::Float(f) => b.extend_from_slice(&f.to_le_bytes()),
                        DmxValue::String(s) => {
                            b.extend_from_slice(s.as_bytes());
                            b.push(0);
                        }
                        _ => panic!("unsupported array item in test"),
                    }
                }
            }
            _ => panic!("unsupported value in test"),
        }
    }

    #[test]
    fn parses_definitions_modules_and_children() {
        let mut b = Builder::new();
        // Root is element 0 with placeholder attrs; patch after all elements.
        let root = b.add("DmElement", "root", vec![]);
        assert_eq!(root, 0);
        let emitter = b.add(
            "DmeParticleOperator",
            "emit_continuously",
            vec![
                ("functionName", DmxValue::String("emit_continuously".into())),
                ("emission_rate", DmxValue::Float(12.0)),
            ],
        );
        let init = b.add(
            "DmeParticleOperator",
            "Radius Random",
            vec![
                ("functionName", DmxValue::String("Radius Random".into())),
                ("radius_min", DmxValue::Float(2.0)),
                ("radius_max", DmxValue::Float(4.0)),
            ],
        );
        let op = b.add(
            "DmeParticleOperator",
            "Movement Basic",
            vec![
                ("functionName", DmxValue::String("Movement Basic".into())),
                ("gravity", DmxValue::Vector3([0.0, 0.0, 35.0])),
                ("drag", DmxValue::Float(0.015)),
            ],
        );
        let unknown = b.add(
            "DmeParticleOperator",
            "Mystery",
            vec![("functionName", DmxValue::String("Mystery".into()))],
        );
        let child = b.add(
            "DmeParticleSystemDefinition",
            "child_sys",
            vec![
                ("material", DmxValue::String("particle\\child.vmt".into())),
                ("max_particles", DmxValue::Int(10)),
            ],
        );
        let wrapper = b.add(
            "DmElement",
            "child_wrapper",
            vec![
                ("delay", DmxValue::Float(0.5)),
                ("child", DmxValue::Element(child as usize)),
            ],
        );
        let parent = b.add(
            "DmeParticleSystemDefinition",
            "test_sys",
            vec![
                ("material", DmxValue::String("particle\\smoke.vmt".into())),
                ("max_particles", DmxValue::Int(42)),
                ("radius", DmxValue::Float(7.0)),
                ("color", DmxValue::Color([1.0, 0.5, 0.25, 0.75])),
                ("renderers", DmxValue::Array(vec![DmxValue::Element(999)])),
                (
                    "emitters",
                    DmxValue::Array(vec![DmxValue::Element(emitter as usize)]),
                ),
                (
                    "initializers",
                    DmxValue::Array(vec![DmxValue::Element(init as usize)]),
                ),
                (
                    "operators",
                    DmxValue::Array(vec![
                        DmxValue::Element(op as usize),
                        DmxValue::Element(unknown as usize),
                    ]),
                ),
                (
                    "children",
                    DmxValue::Array(vec![DmxValue::Element(wrapper as usize)]),
                ),
            ],
        );
        b.s("particleSystemDefinitions");
        b.elements[0].2 = vec![(
            "particleSystemDefinitions".into(),
            DmxValue::Array(vec![DmxValue::Element(parent as usize)]),
        )];
        // Now add a renderer and fix parent's reference.
        let renderer = b.add(
            "DmeParticleOperator",
            "render_animated_sprites",
            vec![
                (
                    "functionName",
                    DmxValue::String("render_animated_sprites".into()),
                ),
                ("animation rate", DmxValue::Float(20.0)),
                ("orientation_type", DmxValue::Int(0)),
            ],
        );
        b.elements[parent as usize]
            .2
            .iter_mut()
            .find(|(k, _)| k == "renderers")
            .unwrap()
            .1 = DmxValue::Array(vec![DmxValue::Element(renderer as usize)]);
        let bytes = b.build();
        let file = dmx::parse(&bytes).expect("dmx");
        assert_eq!(file.elements.len(), 9);
        let root_elem = file.root().unwrap();
        let defs = root_elem
            .attr("particleSystemDefinitions")
            .unwrap()
            .as_array()
            .unwrap();
        let def = parse_def(&file, file.element_ref(&defs[0]).unwrap(), 0).unwrap();
        assert_eq!(def.name, "test_sys");
        assert_eq!(def.max_particles, 42);
        assert!((def.radius - 7.0).abs() < 1e-6);
        for (got, want) in def.color.iter().zip([1.0, 0.5, 0.25, 0.75]) {
            assert!((got - want).abs() < 0.01, "color {got} vs {want}");
        }
        assert_eq!(
            def.renderers,
            vec![RendererModule::AnimatedSprites {
                animation_rate: 20.0,
                orientation_type: 0
            }]
        );
        assert_eq!(
            def.emitters,
            vec![EmitterModule::Continuous {
                rate: 12.0,
                duration: 0.0,
                start_time: 0.0,
                scale_to_control_points: 0.0
            }]
        );
        assert_eq!(
            def.initializers,
            vec![InitializerModule::RadiusRandom {
                min: 2.0,
                max: 4.0,
                random_exponent: 1.0
            }]
        );
        assert_eq!(
            def.operators,
            vec![OperatorModule::MovementBasic {
                gravity: [0.0, 0.0, 35.0],
                drag: 0.015
            }]
        );
        assert_eq!(def.unknown_modules, vec!["operator:Mystery"]);
        assert_eq!(def.children.len(), 1);
        assert_eq!(def.children[0].delay, 0.5);
        assert_eq!(def.children[0].def.name, "child_sys");
        assert_eq!(def.children[0].def.material, "particle\\child.vmt");
    }
}
