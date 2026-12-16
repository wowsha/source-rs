//! Dynamic particle system simulation.
//!
//! A port of the simulation model used by Source 1's PCF particle systems as
//! documented by noclip's `ParticleSystem.ts` (MIT, semantic reference):
//! continuous / instantaneous emitters, initializers, operators and nested
//! child systems, plus the extra HL2 modules needed for fire/smoke/steam
//! (`Velocity Noise`, `Lifetime Pre-Age Noise`, `Rotation Spin Roll`,
//! `Oscillate Scalar`, `Cull Random`, `Rotation Yaw Flip Random`, ...).
//!
//! Instances are deterministic: RNG state and the per-operator random pool
//! are seeded from a caller-supplied `u64`, so headless screenshots reproduce
//! exactly for a given time seed and simulation step sequence.

use std::sync::Arc;

use glam::{Mat4, Vec3};

use crate::pcf::{
    EmitterModule, InitializerModule, OperatorModule, ParticleSystemDef, RendererModule,
};
use crate::sheet::Sheet;

/// Maximum control points Source supports for a particle system.
pub const MAX_CONTROL_POINTS: usize = 64;
const RAND_OP_POOL_LEN: usize = 0x800;
const PI: f32 = std::f32::consts::PI;
const TAU: f32 = std::f32::consts::TAU;

/// Control-point transforms for one particle system instance.
#[derive(Debug, Clone)]
pub struct ControlPoints {
    transforms: [Mat4; MAX_CONTROL_POINTS],
    /// Highest control point index explicitly supplied (0 when only CP0).
    pub highest: u32,
}

impl Default for ControlPoints {
    fn default() -> Self {
        Self {
            transforms: [Mat4::IDENTITY; MAX_CONTROL_POINTS],
            highest: 0,
        }
    }
}

impl ControlPoints {
    pub fn set(&mut self, index: usize, transform: Mat4) {
        if index < MAX_CONTROL_POINTS {
            self.transforms[index] = transform;
            self.highest = self.highest.max(index as u32);
        }
    }

    pub fn get(&self, index: u32) -> Mat4 {
        self.transforms
            .get(index as usize)
            .copied()
            .unwrap_or(Mat4::IDENTITY)
    }
}

/// Render-facing sprite card instance emitted by a particle system or entity.
#[derive(Debug, Clone, Copy)]
pub struct SpriteCardInstance {
    /// Index into the renderer's sprite-card material list.
    pub material: u32,
    pub pos: [f32; 3],
    /// World-space half-extent (Hammer units).
    pub size: f32,
    /// Billboard roll in radians.
    pub rotation: f32,
    pub color: [f32; 3],
    pub alpha: f32,
    /// Five `[scale_u, scale_v, bias_u, bias_v]` UV transforms: sequence 0
    /// frame A/B, sequence 1 frame A/B, base texture 2.
    pub uv: [[f32; 4]; 5],
    pub blend0: f32,
    pub blend1: f32,
    /// 0 = camera facing, 2 = world aligned (Z-forward).
    pub orientation_type: u32,
}

impl SpriteCardInstance {
    pub fn full_uv() -> [[f32; 4]; 5] {
        [[1.0, 1.0, 0.0, 0.0]; 5]
    }
}

/// Seeded Numerical Recipes LCG (deterministic replacement for Math.random).
#[derive(Debug, Clone)]
struct SeededRng {
    state: u32,
}

impl SeededRng {
    fn new(seed: u64) -> Self {
        let mut s = (seed as u32) ^ ((seed >> 32) as u32).rotate_left(13);
        s ^= 0x9e37_79b9;
        if s == 0 {
            s = 1;
        }
        Self { state: s }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.state
    }

    fn next_f32(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn saturate(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

fn smoothstep01(t: f32) -> f32 {
    let t = saturate(t);
    t * t * (3.0 - 2.0 * t)
}

fn invlerp(a: f32, b: f32, v: f32) -> f32 {
    if (b - a).abs() > 1e-12 {
        (v - a) / (b - a)
    } else {
        0.0
    }
}

fn schlick_bias(t: f32, bias: f32) -> f32 {
    if bias <= 0.0 || bias >= 1.0 {
        return t;
    }
    let denom = ((1.0 / bias) - 2.0) * (1.0 - t) + 1.0;
    if denom.abs() > 1e-12 { t / denom } else { t }
}

fn lerp_vec3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + (b - a) * t
}

fn lerp_vec3_arr(a: [f32; 3], b: [f32; 3], t: f32) -> Vec3 {
    Vec3::new(
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    )
}

fn rand_range_exp(rng: &mut SeededRng, min: f32, max: f32, exponent: f32) -> f32 {
    if min == max {
        min
    } else {
        let mut v = rng.next_f32();
        if exponent != 1.0 {
            v = v.powf(exponent);
        }
        lerp(min, max, v)
    }
}

fn rand_range_exp_op(
    pool: &[f32],
    counter: u32,
    particle_id: u32,
    o: u32,
    min: f32,
    max: f32,
    exponent: f32,
) -> f32 {
    if min == max {
        min
    } else {
        let idx =
            ((counter as usize) + (particle_id as usize) + (o as usize)) & (RAND_OP_POOL_LEN - 1);
        let mut v = pool[idx];
        if exponent != 1.0 {
            v = v.powf(exponent);
        }
        lerp(min, max, v)
    }
}

fn rand_in_aabb(rng: &mut SeededRng, min: [f32; 3], max: [f32; 3]) -> Vec3 {
    let mut out = Vec3::ZERO;
    for i in 0..3 {
        out[i] = if min[i] == max[i] {
            min[i]
        } else {
            lerp(min[i], max[i], rng.next_f32())
        };
    }
    out
}

fn random_unit_vec3(rng: &mut SeededRng) -> Vec3 {
    loop {
        let x = rng.next_f32() * 2.0 - 1.0;
        let y = rng.next_f32() * 2.0 - 1.0;
        let z = rng.next_f32() * 2.0 - 1.0;
        let l2 = x * x + y * y + z * z;
        if l2 > 1e-8 && l2 <= 1.0 {
            let inv = 1.0 / l2.sqrt();
            return Vec3::new(x * inv, y * inv, z * inv);
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic smooth value noise (for Velocity Noise / Lifetime Pre-Age)
// ---------------------------------------------------------------------------

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn hash_unit(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (x as u32).wrapping_mul(0x8da6_b343)
            ^ (y as u32).wrapping_mul(0xd816_3841)
            ^ (z as u32).wrapping_mul(0xcb1a_b31f)
            ^ seed,
    );
    (h as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn value_noise(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let xi = x.floor();
    let yi = y.floor();
    let zi = z.floor();
    let xf = x - xi;
    let yf = y - yi;
    let zf = z - zi;
    let u = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0);
    let v = yf * yf * yf * (yf * (yf * 6.0 - 15.0) + 10.0);
    let w = zf * zf * zf * (zf * (zf * 6.0 - 15.0) + 10.0);
    let (xi, yi, zi) = (xi as i32, yi as i32, zi as i32);
    let mut c = [0.0f32; 8];
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                c[(dz * 4 + dy * 2 + dx) as usize] = hash_unit(xi + dx, yi + dy, zi + dz, seed);
            }
        }
    }
    let x00 = lerp(c[0], c[1], u);
    let x10 = lerp(c[2], c[3], u);
    let x01 = lerp(c[4], c[5], u);
    let x11 = lerp(c[6], c[7], u);
    let y0 = lerp(x00, x10, v);
    let y1 = lerp(x01, x11, v);
    lerp(y0, y1, w)
}

fn noise_coord(
    pos: Vec3,
    spatial_scale: f32,
    spatial_offset: [f32; 3],
    time: f32,
    time_scale: f32,
    time_offset: f32,
    channel: u32,
) -> f32 {
    let t = (time + time_offset) * time_scale;
    let ox = [31.7, 17.3, 43.1, 71.9][channel as usize % 4];
    value_noise(
        pos.x * spatial_scale + spatial_offset[0] + ox * t,
        pos.y * spatial_scale + spatial_offset[1] + ox * 0.37 * t,
        pos.z * spatial_scale + spatial_offset[2] + ox * 0.71 * t,
        0x1234_5678u32.wrapping_add(channel.wrapping_mul(977)),
    )
}

// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Particle {
    pos: Vec3,
    prev_pos: Vec3,
    spawn_time: f32,
    lifetime: f32,
    radius: f32,
    radius_init: f32,
    rotation: f32,
    rotation_init: f32,
    color: Vec3,
    color_init: Vec3,
    alpha: f32,
    alpha_init: f32,
    sequence: f32,
    sequence2: f32,
    particle_id: u32,
    trail_length: f32,
}

impl Particle {
    fn new(def: &ParticleSystemDef, spawn_time: f32, particle_id: u32) -> Self {
        Self {
            pos: Vec3::ZERO,
            prev_pos: Vec3::ZERO,
            spawn_time,
            lifetime: 1.0,
            radius: def.radius,
            radius_init: def.radius,
            rotation: def.rotation,
            rotation_init: def.rotation,
            color: Vec3::new(def.color[0], def.color[1], def.color[2]),
            color_init: Vec3::new(def.color[0], def.color[1], def.color[2]),
            alpha: def.color[3],
            alpha_init: def.color[3],
            sequence: def.sequence_number,
            sequence2: def.sequence_number2,
            particle_id,
            trail_length: 0.1,
        }
    }
}

/// Resources the host must supply when spawning a particle system instance:
/// material registry lookup and the VTF sprite sheet for a material.
pub trait SystemResources {
    /// Resolve a PCF material name (e.g. `particle\smoke1\smoke1.vmt`) to the
    /// host's sprite-card material index.
    fn resolve_material(&mut self, name: &str) -> u32;
    /// Sprite sheet resource for a previously resolved material, if its VTF
    /// carries one.
    fn sheet_for_material(&mut self, material_id: u32) -> Option<Arc<Sheet>>;
}

/// One live particle system instance (including its child systems).
pub struct ParticleSystemInstance {
    pub def: Arc<ParticleSystemDef>,
    pub material_id: u32,
    pub sheet: Option<Arc<Sheet>>,
    pub cur_time: f32,
    pub delta_time: f32,
    pub emit_active: bool,
    pub visible: bool,
    particles: Vec<Particle>,
    children: Vec<ParticleSystemInstance>,
    rng: SeededRng,
    rand_pool: Vec<f32>,
    rand_op_counter: u32,
    emit_counter: f32,
    particle_emit_num: u32,
    particle_next_id: u32,
    instantaneous_emitted: Vec<bool>,
    animated_sprites: Option<(f32, u32)>,
}

impl ParticleSystemInstance {
    /// Create a root instance. Child systems are constructed recursively with
    /// delays from the definition and deterministically derived seeds.
    pub fn new(
        def: Arc<ParticleSystemDef>,
        resources: &mut dyn SystemResources,
        seed: u64,
    ) -> Self {
        let material_id = resources.resolve_material(&def.material);
        let sheet = resources.sheet_for_material(material_id);
        Self::with_resolved(def, material_id, sheet, resources, seed, 0.0)
    }

    fn with_resolved(
        def: Arc<ParticleSystemDef>,
        material_id: u32,
        sheet: Option<Arc<Sheet>>,
        resources: &mut dyn SystemResources,
        seed: u64,
        start_time: f32,
    ) -> Self {
        let mut rng = SeededRng::new(seed);
        let mut rand_pool = Vec::with_capacity(RAND_OP_POOL_LEN);
        for _ in 0..RAND_OP_POOL_LEN {
            rand_pool.push(rng.next_f32());
        }
        let animated_sprites = def
            .renderers
            .iter()
            .map(|r| match r {
                RendererModule::AnimatedSprites {
                    animation_rate,
                    orientation_type,
                } => (*animation_rate, *orientation_type),
            })
            .next();
        let instantaneous_emitted = vec![false; def.emitters.len()];
        let mut instance = Self {
            def,
            material_id,
            sheet,
            cur_time: start_time,
            delta_time: 0.0,
            emit_active: true,
            visible: true,
            particles: Vec::new(),
            children: Vec::new(),
            rng,
            rand_pool,
            rand_op_counter: 0,
            emit_counter: 0.0,
            particle_emit_num: 0,
            particle_next_id: 0,
            instantaneous_emitted,
            animated_sprites,
        };
        // Children are spawned after the parent is built so each child can
        // independently resolve its material/sheet.
        let child_defs: Vec<(f32, Arc<ParticleSystemDef>)> = instance
            .def
            .children
            .iter()
            .map(|c| (c.delay, c.def.clone()))
            .collect();
        for (i, (delay, child_def)) in child_defs.into_iter().enumerate() {
            let child_seed = splitmix64(seed ^ ((i as u64 + 1).wrapping_mul(0x9e37_79b9)));
            let child_material = resources.resolve_material(&child_def.material);
            let child_sheet = resources.sheet_for_material(child_material);
            let child = Self::with_resolved(
                child_def,
                child_material,
                child_sheet,
                resources,
                child_seed,
                -delay,
            );
            instance.children.push(child);
        }
        instance
    }

    /// Total number of live particles (including children).
    pub fn particle_count(&self) -> usize {
        self.particles.len()
            + self
                .children
                .iter()
                .map(ParticleSystemInstance::particle_count)
                .sum::<usize>()
    }

    pub fn emitter_active(&self) -> bool {
        if !self.emit_active {
            return false;
        }
        for (i, emitter) in self.def.emitters.iter().enumerate() {
            match emitter {
                EmitterModule::Continuous {
                    rate,
                    duration,
                    start_time,
                    ..
                } => {
                    if *rate <= 0.0 {
                        continue;
                    }
                    if *duration > 0.0 && self.cur_time >= *start_time + *duration {
                        continue;
                    }
                    return true;
                }
                EmitterModule::Instantaneous { num_to_emit, .. } => {
                    if *num_to_emit > 0
                        && !self.instantaneous_emitted.get(i).copied().unwrap_or(false)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn is_finished(&self) -> bool {
        if self.emitter_active() {
            return false;
        }
        if !self.particles.is_empty() {
            return false;
        }
        self.children.iter().all(|c| c.is_finished())
    }

    /// Stop emitting new particles; existing particles finish their lives.
    pub fn stop(&mut self) {
        self.emit_active = false;
    }

    /// Hide/unhide rendering without stopping simulation.
    pub fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    /// Advance the simulation by `dt` seconds.
    pub fn update(&mut self, dt: f32, cps: &ControlPoints) {
        if !dt.is_finite() || dt <= 0.001 {
            return;
        }
        let delta = dt.min(0.3);
        self.delta_time = delta;
        self.cur_time += delta;
        if self.cur_time <= 0.0 {
            return;
        }
        self.emit(cps);
        self.operate(cps);
        for child in &mut self.children {
            child.update(dt, cps);
        }
    }

    fn emit(&mut self, cps: &ControlPoints) {
        if !self.emit_active {
            return;
        }
        let def = self.def.clone();
        // Phase 1: emitters decide how many particles to create and their
        // spawn times / ids.
        let mut pending: Vec<(f32, u32)> = Vec::new();
        let capacity = def.max_particles.saturating_sub(self.particles.len());
        for (emitter_idx, emitter) in def.emitters.iter().enumerate() {
            match emitter {
                EmitterModule::Continuous {
                    rate,
                    duration,
                    start_time,
                    scale_to_control_points,
                } => {
                    let mut rate = *rate;
                    if *scale_to_control_points != 0.0 {
                        let cp_count = (cps.highest.saturating_add(1)).max(1) as f32;
                        rate *= cp_count;
                    }
                    if rate <= 0.0 {
                        continue;
                    }
                    if self.cur_time <= *start_time {
                        continue;
                    }
                    if *duration > 0.0 && self.cur_time >= *start_time + *duration {
                        continue;
                    }
                    let mut prev_time = self.cur_time - self.delta_time;
                    if prev_time < *start_time {
                        prev_time = *start_time;
                    }
                    self.emit_counter += rate * (self.cur_time - prev_time);
                    let new_emit_num = self.emit_counter.max(0.0) as u32;
                    if new_emit_num < self.particle_emit_num {
                        // Guard against accumulator resets (never expected).
                        self.particle_emit_num = new_emit_num;
                    }
                    let num_to_emit = new_emit_num.saturating_sub(self.particle_emit_num);
                    self.particle_emit_num = new_emit_num;
                    let allowed =
                        (num_to_emit as usize).min(capacity.saturating_sub(pending.len())) as u32;
                    let mut spawn_time = prev_time;
                    let step = 1.0 / rate.max(1e-6);
                    for _ in 0..allowed {
                        let id = self.particle_next_id;
                        self.particle_next_id = self.particle_next_id.wrapping_add(1);
                        pending.push((spawn_time, id));
                        spawn_time += step;
                    }
                }
                EmitterModule::Instantaneous {
                    num_to_emit,
                    start_time,
                } => {
                    if self.cur_time <= *start_time {
                        continue;
                    }
                    if self
                        .instantaneous_emitted
                        .get(emitter_idx)
                        .copied()
                        .unwrap_or(false)
                    {
                        continue;
                    }
                    if let Some(flag) = self.instantaneous_emitted.get_mut(emitter_idx) {
                        *flag = true;
                    }
                    let allowed =
                        (*num_to_emit as usize).min(capacity.saturating_sub(pending.len()));
                    let spawn_time = self.cur_time;
                    for _ in 0..allowed {
                        let id = self.particle_next_id;
                        self.particle_next_id = self.particle_next_id.wrapping_add(1);
                        pending.push((spawn_time, id));
                    }
                }
            }
        }
        if pending.is_empty() {
            return;
        }
        // Phase 2: create particles with constant defaults, then run
        // initializers in definition order on each new particle.
        let start = self.particles.len();
        for &(spawn_time, id) in &pending {
            self.particles.push(Particle::new(&def, spawn_time, id));
        }
        for p_idx in start..self.particles.len() {
            self.run_initializers(&def, p_idx, cps);
            // Capture initial attribute values used by operator decay curves.
            let p = &mut self.particles[p_idx];
            p.radius_init = p.radius;
            p.rotation_init = p.rotation;
            p.color_init = p.color;
            p.alpha_init = p.alpha;
        }
    }

    fn run_initializers(&mut self, def: &ParticleSystemDef, p_idx: usize, cps: &ControlPoints) {
        for init in &def.initializers {
            match init {
                InitializerModule::PositionWithinSphereRandom {
                    dist_min,
                    dist_max,
                    dist_bias,
                    bias_in_local_coords,
                    control_point,
                    speed_min,
                    speed_max,
                    speed_random_exponent,
                    speed_local_min,
                    speed_local_max,
                    randomly_distribute_to_highest_cp,
                } => {
                    let mut cp_index = *control_point;
                    if *randomly_distribute_to_highest_cp && cps.highest > 0 {
                        let r = self.rng.next_f32();
                        cp_index =
                            ((r * (cps.highest as f32 + 1.0)).floor() as u32).min(cps.highest);
                    }
                    let mat = cps.get(cp_index);
                    let mut dir = random_unit_vec3(&mut self.rng);
                    if dist_bias != &[1.0, 1.0, 1.0] {
                        dir = Vec3::new(
                            dir.x * dist_bias[0],
                            dir.y * dist_bias[1],
                            dir.z * dist_bias[2],
                        );
                        let len = dir.length();
                        if len > 1e-8 {
                            dir /= len;
                        }
                    }
                    let distance = if dist_min == dist_max {
                        *dist_min
                    } else {
                        let r = self.rng.next_f32();
                        lerp(*dist_min, *dist_max, 1.0 - r * r * r)
                    };
                    let offset = dir * distance;
                    let pos = if *bias_in_local_coords {
                        mat.transform_point3(offset)
                    } else {
                        mat.transform_point3(Vec3::ZERO) + offset
                    };
                    let p = &mut self.particles[p_idx];
                    p.pos = pos;
                    p.prev_pos = pos;
                    if def.needs_prev_position() {
                        let speed = rand_range_exp(
                            &mut self.rng,
                            *speed_min,
                            *speed_max,
                            *speed_random_exponent,
                        );
                        let local = rand_in_aabb(&mut self.rng, *speed_local_min, *speed_local_max);
                        let local_world = mat.transform_vector3(local);
                        let velocity = dir * speed + local_world;
                        p.prev_pos = p.pos - velocity * self.delta_time;
                    }
                }
                InitializerModule::PositionWithinBoxRandom {
                    min,
                    max,
                    control_point,
                } => {
                    let local = rand_in_aabb(&mut self.rng, *min, *max);
                    let pos = cps.get(*control_point).transform_point3(local);
                    let p = &mut self.particles[p_idx];
                    p.pos = pos;
                    p.prev_pos = pos;
                }
                InitializerModule::PositionModifyOffsetRandom {
                    min,
                    max,
                    in_local_space,
                    proportional_to_radius,
                    control_point,
                } => {
                    let mut offset = rand_in_aabb(&mut self.rng, *min, *max);
                    let cp = cps.get(*control_point);
                    let p = &mut self.particles[p_idx];
                    if *proportional_to_radius {
                        offset *= p.radius;
                    }
                    if *in_local_space {
                        offset = cp.transform_vector3(offset);
                    }
                    p.pos += offset;
                    p.prev_pos += offset;
                }
                InitializerModule::LifetimeRandom {
                    min,
                    max,
                    random_exponent,
                } => {
                    let lifetime = rand_range_exp(&mut self.rng, *min, *max, *random_exponent);
                    self.particles[p_idx].lifetime = lifetime.max(0.0001);
                }
                InitializerModule::LifetimeFromSequence { frames_per_second } => {
                    let seq = self.particles[p_idx].sequence.max(0.0) as usize;
                    if let Some(sheet) = &self.sheet {
                        if let Some(frames) = sheet.frame_count(seq) {
                            if frames > 0 {
                                self.particles[p_idx].lifetime =
                                    frames as f32 / frames_per_second.max(1e-3);
                            }
                        }
                    }
                }
                InitializerModule::LifetimePreAgeNoise {
                    time_scale,
                    spatial_scale,
                    time_offset,
                    spatial_offset,
                    absolute_value,
                    invert_absolute_value,
                    start_age_min,
                    start_age_max,
                } => {
                    let pos = self.particles[p_idx].pos;
                    let mut n = noise_coord(
                        pos,
                        *spatial_scale,
                        *spatial_offset,
                        self.cur_time,
                        *time_scale,
                        *time_offset,
                        0,
                    );
                    if *absolute_value {
                        n = n.abs();
                    }
                    if *invert_absolute_value {
                        n = 1.0 - n.abs();
                    }
                    let frac = lerp(*start_age_min, *start_age_max, n * 0.5 + 0.5);
                    let p = &mut self.particles[p_idx];
                    p.spawn_time -= frac * p.lifetime;
                }
                InitializerModule::AlphaRandom {
                    min,
                    max,
                    random_exponent,
                } => {
                    let alpha = rand_range_exp(&mut self.rng, *min, *max, *random_exponent);
                    self.particles[p_idx].alpha = alpha;
                }
                InitializerModule::ColorRandom { color1, color2 } => {
                    let t = self.rng.next_f32();
                    let c = lerp_vec3_arr(*color1, *color2, t);
                    self.particles[p_idx].color = c;
                }
                InitializerModule::RadiusRandom {
                    min,
                    max,
                    random_exponent,
                } => {
                    let radius = rand_range_exp(&mut self.rng, *min, *max, *random_exponent);
                    self.particles[p_idx].radius = radius;
                }
                InitializerModule::TrailLengthRandom {
                    min,
                    max,
                    random_exponent,
                } => {
                    let len = rand_range_exp(&mut self.rng, *min, *max, *random_exponent);
                    self.particles[p_idx].trail_length = len;
                }
                InitializerModule::RotationRandom {
                    initial,
                    min,
                    max,
                    random_exponent,
                } => {
                    let rotation =
                        *initial + rand_range_exp(&mut self.rng, *min, *max, *random_exponent);
                    self.particles[p_idx].rotation = rotation;
                }
                InitializerModule::RotationYawRandom { .. } => {
                    // Yaw is only meaningful for yaw-oriented sheet rendering;
                    // not used by the billboard sprite card path.
                }
                InitializerModule::RotationYawFlipRandom { flip_percentage } => {
                    if self.rng.next_f32() < *flip_percentage {
                        self.particles[p_idx].rotation += PI;
                    }
                }
                InitializerModule::SequenceRandom { min, max } => {
                    let r = self.rng.next_f32();
                    let seq = lerp(*min as f32, *max as f32 + 1.0, r) as i32;
                    self.particles[p_idx].sequence = seq as f32;
                }
                InitializerModule::SequenceTwoRandom { min, max } => {
                    let r = self.rng.next_f32();
                    let seq = lerp(*min as f32, *max as f32 + 1.0, r) as i32;
                    self.particles[p_idx].sequence2 = seq as f32;
                }
                InitializerModule::VelocityNoise {
                    control_point,
                    time_scale,
                    spatial_scale,
                    time_offset,
                    spatial_offset,
                    absolute_value,
                    invert_abs_value,
                    out_min,
                    out_max,
                    local_space,
                } => {
                    let p = &self.particles[p_idx];
                    let pos = p.pos;
                    let mut v = [0.0f32; 3];
                    for (axis, slot) in v.iter_mut().enumerate() {
                        let n = noise_coord(
                            pos,
                            *spatial_scale,
                            *spatial_offset,
                            self.cur_time,
                            *time_scale,
                            *time_offset,
                            axis as u32,
                        );
                        let a = if invert_abs_value[axis] > 0.5 {
                            1.0 - n.abs()
                        } else if absolute_value[axis] > 0.5 {
                            n.abs()
                        } else {
                            n
                        };
                        *slot = lerp(out_min[axis], out_max[axis], a * 0.5 + 0.5);
                    }
                    let mut vel = Vec3::from_array(v);
                    if *local_space {
                        vel = cps.get(*control_point).transform_vector3(vel);
                    }
                    let dt = self.delta_time;
                    let p = &mut self.particles[p_idx];
                    p.prev_pos = p.pos - vel * dt;
                }
                InitializerModule::NoiseToScalar {
                    output_field,
                    time_scale,
                    spatial_scale,
                    time_offset,
                    spatial_offset,
                    absolute_value,
                    invert_absolute_value,
                    out_min,
                    out_max,
                } => {
                    let pos = self.particles[p_idx].pos;
                    let n = noise_coord(
                        pos,
                        *spatial_scale,
                        *spatial_offset,
                        self.cur_time,
                        *time_scale,
                        *time_offset,
                        1,
                    );
                    let n = if *invert_absolute_value {
                        1.0 - n.abs()
                    } else if *absolute_value {
                        n.abs()
                    } else {
                        n
                    };
                    let value = lerp(*out_min, *out_max, n * 0.5 + 0.5);
                    let p = &mut self.particles[p_idx];
                    match output_field {
                        1 => p.lifetime = value.max(0.0001),
                        3 => p.radius = value,
                        4 => p.rotation = value,
                        7 => p.alpha = value,
                        _ => {}
                    }
                }
                InitializerModule::InitialScalarRemap {
                    input_field,
                    output_field,
                    input_min,
                    input_max,
                    output_min,
                    output_max,
                    only_active_in_range,
                    ..
                } => {
                    let p = &mut self.particles[p_idx];
                    let input = match input_field {
                        1 => p.lifetime,
                        3 => p.radius,
                        4 => p.rotation,
                        7 => p.alpha,
                        _ => 0.0,
                    };
                    if !*only_active_in_range || (input >= *input_min && input <= *input_max) {
                        let t = saturate(invlerp(*input_min, *input_max, input));
                        let value = lerp(*output_min, *output_max, t);
                        match output_field {
                            1 => p.lifetime = value.max(0.0001),
                            3 => p.radius = value,
                            4 => p.rotation = value,
                            7 => p.alpha = value,
                            _ => {}
                        }
                    }
                }
                InitializerModule::VelocityInheritFromControlPoint { .. } => {
                    // Control points are static in map playback; inherited
                    // entity velocity is zero.
                }
            }
        }
    }

    fn operate(&mut self, cps: &ControlPoints) {
        let def = self.def.clone();
        if def.operators.is_empty() {
            return;
        }
        self.rand_op_counter = 0;
        for op in &def.operators {
            let mut dead: Vec<usize> = Vec::new();
            let cur_time = self.cur_time;
            let dt = self.delta_time;
            let pool = &self.rand_pool;
            let counter = self.rand_op_counter;
            match op {
                OperatorModule::LifespanDecay => {
                    for (i, p) in self.particles.iter().enumerate() {
                        if cur_time >= p.spawn_time + p.lifetime {
                            dead.push(i);
                        }
                    }
                }
                OperatorModule::MovementBasic { gravity, drag } => {
                    let drag_factor = 1.0 - *drag;
                    let dt2 = dt * dt;
                    let g = Vec3::from_array(*gravity) * dt2;
                    for p in &mut self.particles {
                        let mut pos = p.pos;
                        let mut prev = p.prev_pos;
                        let speed = pos - prev;
                        prev = pos;
                        pos += (speed + g) * drag_factor;
                        p.pos = pos;
                        p.prev_pos = prev;
                    }
                }
                OperatorModule::AlphaFadeInRandom {
                    time_min,
                    time_max,
                    exponent,
                    proportional,
                } => {
                    for p in &mut self.particles {
                        let fade_end = rand_range_exp_op(
                            pool,
                            counter,
                            p.particle_id,
                            0,
                            *time_min,
                            *time_max,
                            *exponent,
                        );
                        let mut t = cur_time - p.spawn_time;
                        if *proportional && p.lifetime > 0.0 {
                            t /= p.lifetime;
                        }
                        if t >= fade_end {
                            continue;
                        }
                        if fade_end <= 0.0 {
                            p.alpha = 0.0;
                            continue;
                        }
                        t /= fade_end;
                        p.alpha = p.alpha_init * smoothstep01(t);
                    }
                }
                OperatorModule::AlphaFadeOutRandom {
                    time_min,
                    time_max,
                    exponent,
                    proportional,
                } => {
                    for p in &mut self.particles {
                        let fade_start = rand_range_exp_op(
                            pool,
                            counter,
                            p.particle_id,
                            0,
                            *time_min,
                            *time_max,
                            *exponent,
                        );
                        let fade_end = if *proportional { 1.0 } else { p.lifetime };
                        let mut t = cur_time - p.spawn_time;
                        if *proportional && p.lifetime > 0.0 {
                            t /= p.lifetime;
                        }
                        if t <= fade_start {
                            continue;
                        }
                        t = saturate(invlerp(fade_end, fade_start, t));
                        p.alpha = p.alpha_init * smoothstep01(t);
                    }
                }
                OperatorModule::AlphaFadeInSimple {
                    proportional_fade_in_time,
                } => {
                    let end = *proportional_fade_in_time;
                    if end <= 0.0 {
                        continue;
                    }
                    for p in &mut self.particles {
                        let mut t = if p.lifetime > 0.0 {
                            (cur_time - p.spawn_time) / p.lifetime
                        } else {
                            1.0
                        };
                        if t >= end {
                            continue;
                        }
                        t /= end;
                        p.alpha = p.alpha_init * smoothstep01(t);
                    }
                }
                OperatorModule::AlphaFadeOutSimple {
                    proportional_fade_out_time,
                } => {
                    let duration = 1.0 - *proportional_fade_out_time;
                    let start = 1.0 - duration;
                    if duration <= 0.0 {
                        continue;
                    }
                    for p in &mut self.particles {
                        let mut t = if p.lifetime > 0.0 {
                            (cur_time - p.spawn_time) / p.lifetime
                        } else {
                            1.0
                        };
                        if t <= start {
                            continue;
                        }
                        t = (t - start) / duration;
                        p.alpha = p.alpha_init * saturate(smoothstep01(1.0 - t));
                    }
                }
                OperatorModule::AlphaFadeAndDecay {
                    start_alpha,
                    end_alpha,
                    start_fade_in_time,
                    end_fade_in_time,
                    start_fade_out_time,
                    end_fade_out_time,
                } => {
                    for (i, p) in self.particles.iter_mut().enumerate() {
                        let mut t = cur_time - p.spawn_time;
                        let lifetime = p.lifetime;
                        if t >= lifetime {
                            dead.push(i);
                            continue;
                        }
                        if lifetime > 0.0 {
                            t /= lifetime;
                        }
                        let mut alpha = p.alpha_init;
                        if t <= *end_fade_in_time {
                            alpha *= lerp(
                                *start_alpha,
                                1.0,
                                saturate(smoothstep01(invlerp(
                                    *start_fade_in_time,
                                    *end_fade_in_time,
                                    t,
                                ))),
                            );
                        }
                        if t >= *start_fade_out_time {
                            alpha *= lerp(
                                1.0,
                                *end_alpha,
                                saturate(smoothstep01(invlerp(
                                    *start_fade_out_time,
                                    *end_fade_out_time,
                                    t,
                                ))),
                            );
                        }
                        p.alpha = alpha;
                    }
                }
                OperatorModule::RadiusScale {
                    start_time,
                    end_time,
                    radius_start_scale,
                    radius_end_scale,
                    ease_in_and_out,
                    scale_bias,
                } => {
                    for p in &mut self.particles {
                        let mut t = if p.lifetime > 0.0 {
                            (cur_time - p.spawn_time) / p.lifetime
                        } else {
                            1.0
                        };
                        t = saturate(invlerp(*start_time, *end_time, t));
                        if *ease_in_and_out {
                            t = smoothstep01(t);
                        } else if *scale_bias != 0.5 {
                            t = schlick_bias(t, *scale_bias);
                        }
                        p.radius = lerp(*radius_start_scale, *radius_end_scale, t) * p.radius_init;
                    }
                }
                OperatorModule::ColorFade {
                    color_fade,
                    start_time,
                    end_time,
                    ease_in_and_out,
                } => {
                    let target = Vec3::from_array(*color_fade);
                    for p in &mut self.particles {
                        let mut t = if p.lifetime > 0.0 {
                            (cur_time - p.spawn_time) / p.lifetime
                        } else {
                            1.0
                        };
                        t = saturate(invlerp(*start_time, *end_time, t));
                        if *ease_in_and_out {
                            t = smoothstep01(t);
                        }
                        p.color = lerp_vec3(p.color_init, target, t);
                    }
                }
                OperatorModule::RotationSpinRoll {
                    spin_rate_degrees,
                    spin_rate_min,
                    spin_stop_time,
                } => {
                    for p in &mut self.particles {
                        if *spin_stop_time > 0.0 && (cur_time - p.spawn_time) > *spin_stop_time {
                            continue;
                        }
                        let rate = rand_range_exp_op(
                            pool,
                            counter,
                            p.particle_id,
                            0,
                            *spin_rate_min,
                            *spin_rate_degrees,
                            1.0,
                        );
                        p.rotation += rate.to_radians() * dt;
                    }
                }
                OperatorModule::OscillateScalar {
                    field,
                    rate_min,
                    rate_max,
                    frequency_min,
                    frequency_max,
                    proportional,
                    start_min,
                    start_max,
                    end_min,
                    end_max,
                    start_end_proportional,
                    multiplier,
                    start_phase,
                } => {
                    for p in &mut self.particles {
                        let rate = rand_range_exp_op(
                            pool,
                            counter,
                            p.particle_id,
                            1,
                            *rate_min,
                            *rate_max,
                            1.0,
                        );
                        let freq = rand_range_exp_op(
                            pool,
                            counter,
                            p.particle_id,
                            2,
                            *frequency_min,
                            *frequency_max,
                            1.0,
                        );
                        let start = rand_range_exp_op(
                            pool,
                            counter,
                            p.particle_id,
                            3,
                            *start_min,
                            *start_max,
                            1.0,
                        );
                        let end = rand_range_exp_op(
                            pool,
                            counter,
                            p.particle_id,
                            4,
                            *end_min,
                            *end_max,
                            1.0,
                        );
                        let mut t = cur_time - p.spawn_time;
                        let mut start = start;
                        let mut end = end;
                        if *proportional {
                            if p.lifetime > 0.0 {
                                t /= p.lifetime;
                            }
                            if *start_end_proportional {
                                start /= p.lifetime.max(1e-6);
                                end /= p.lifetime.max(1e-6);
                            }
                        }
                        if t < start || t > end || end <= start {
                            continue;
                        }
                        let phase = *start_phase + (t - start) * rate;
                        let osc = (phase * TAU).sin() * freq;
                        match field {
                            3 => {
                                p.radius = (p.radius_init * (1.0 + *multiplier * osc)).max(0.0);
                            }
                            4 => {
                                p.rotation = p.rotation_init + *multiplier * osc;
                            }
                            7 => {
                                p.alpha =
                                    (p.alpha_init * (1.0 + *multiplier * osc)).clamp(0.0, 1.0);
                            }
                            _ => {}
                        }
                    }
                }
                OperatorModule::CullRandom {
                    start_time,
                    end_time,
                    time_exponent,
                    percentage,
                } => {
                    for (i, p) in self.particles.iter().enumerate() {
                        let mut t = if p.lifetime > 0.0 {
                            (cur_time - p.spawn_time) / p.lifetime
                        } else {
                            1.0
                        };
                        if t <= *start_time {
                            continue;
                        }
                        let progress = saturate(invlerp(*start_time, *end_time, t));
                        if *time_exponent != 1.0 {
                            t = progress.powf(*time_exponent);
                        } else {
                            t = progress;
                        }
                        let r = rand_range_exp_op(pool, counter, p.particle_id, 0, 0.0, 1.0, 1.0);
                        if r < *percentage * t {
                            dead.push(i);
                        }
                    }
                }
                OperatorModule::NoiseVector {
                    field,
                    noise_scale,
                    out_min,
                    out_max,
                } => {
                    for p in &mut self.particles {
                        let mut n = [0.0f32; 3];
                        for (axis, slot) in n.iter_mut().enumerate() {
                            let v = noise_coord(
                                p.pos,
                                *noise_scale,
                                [0.0; 3],
                                cur_time,
                                *noise_scale,
                                0.0,
                                axis as u32 + 1,
                            );
                            *slot = lerp(out_min[axis], out_max[axis], v * 0.5 + 0.5);
                        }
                        if *field == 6 {
                            p.color = Vec3::from_array(n);
                        } else if *field == 0 {
                            let v = Vec3::from_array(n);
                            p.pos += v * dt;
                        }
                    }
                }
                OperatorModule::OscillateVector { .. } => {}
                OperatorModule::MovementLockToControlPoint { .. } => {}
                OperatorModule::MovementDampenRelativeToControlPoint {
                    dampen_scale,
                    falloff_range,
                    ..
                } => {
                    let _ = falloff_range;
                    let factor = (1.0 - *dampen_scale * dt).clamp(0.0, 1.0);
                    for p in &mut self.particles {
                        let vel = p.pos - p.prev_pos;
                        p.prev_pos = p.pos - vel * factor;
                    }
                }
            }
            // Kill dead particles after each operator (swap from the end,
            // matching Source/noclip compaction).
            if !dead.is_empty() {
                remove_dead(&mut self.particles, &mut dead);
            }
            self.rand_op_counter = self.rand_op_counter.wrapping_add(17);
        }
        let _ = cps;
    }

    /// Collect sprite-card draw instances for this system and its children.
    pub fn collect_draws(&self, out: &mut Vec<SpriteCardInstance>) {
        if !self.visible {
            return;
        }
        if let Some((animation_rate, orientation_type)) = self.animated_sprites {
            for p in &self.particles {
                let time = animation_rate * (self.cur_time - p.spawn_time);
                let (uv0, uv1, blend0, uv2, uv3, blend1) = if let Some(sheet) = &self.sheet {
                    let (s0, s1, b0) = sheet.calc_scale_bias(p.sequence.max(0.0) as usize, 0, time);
                    let (t0, t1, b1) =
                        sheet.calc_scale_bias(p.sequence2.max(0.0) as usize, 0, time);
                    (s0, s1, b0, t0, t1, b1)
                } else {
                    let full = [1.0, 1.0, 0.0, 0.0];
                    (full, full, 0.0, full, full, 0.0)
                };
                out.push(SpriteCardInstance {
                    material: self.material_id,
                    pos: p.pos.to_array(),
                    size: p.radius.max(0.0),
                    rotation: p.rotation,
                    color: p.color.to_array(),
                    alpha: p.alpha.clamp(0.0, 1.0),
                    uv: [uv0, uv1, uv2, uv3, [1.0, 1.0, 0.0, 0.0]],
                    blend0,
                    blend1,
                    orientation_type,
                });
            }
        }
        for child in &self.children {
            child.collect_draws(out);
        }
    }
}

fn remove_dead(particles: &mut Vec<Particle>, dead: &mut Vec<usize>) {
    dead.sort_unstable();
    dead.dedup();
    for (k, &idx) in dead.iter().enumerate() {
        let dst = idx.saturating_sub(k);
        if dst < particles.len() {
            let last = particles.len() - 1;
            particles.swap(dst, last);
            particles.pop();
        }
    }
    dead.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcf::ChildSystem;

    fn simple_def() -> Arc<ParticleSystemDef> {
        let mut def = ParticleSystemDef {
            name: "test".into(),
            max_particles: 100,
            material: "particle/test.vmt".into(),
            radius: 5.0,
            color: [1.0, 1.0, 1.0, 1.0],
            ..ParticleSystemDef::default()
        };
        def.renderers.push(RendererModule::AnimatedSprites {
            animation_rate: 1.0,
            orientation_type: 0,
        });
        def.emitters.push(EmitterModule::Continuous {
            rate: 10.0,
            duration: 0.0,
            start_time: 0.0,
            scale_to_control_points: 0.0,
        });
        def.initializers.push(InitializerModule::LifetimeRandom {
            min: 1.0,
            max: 1.0,
            random_exponent: 1.0,
        });
        def.initializers.push(InitializerModule::RadiusRandom {
            min: 10.0,
            max: 10.0,
            random_exponent: 1.0,
        });
        def.initializers.push(InitializerModule::AlphaRandom {
            min: 1.0,
            max: 1.0,
            random_exponent: 1.0,
        });
        def.operators.push(OperatorModule::LifespanDecay);
        def.operators.push(OperatorModule::MovementBasic {
            gravity: [0.0, 0.0, 100.0],
            drag: 0.0,
        });
        def.operators.push(OperatorModule::RadiusScale {
            start_time: 0.0,
            end_time: 1.0,
            radius_start_scale: 1.0,
            radius_end_scale: 2.0,
            ease_in_and_out: false,
            scale_bias: 0.5,
        });
        Arc::new(def)
    }

    struct TestResources;
    impl SystemResources for TestResources {
        fn resolve_material(&mut self, _name: &str) -> u32 {
            0
        }
        fn sheet_for_material(&mut self, _material_id: u32) -> Option<Arc<Sheet>> {
            None
        }
    }

    fn spawn(def: Arc<ParticleSystemDef>) -> ParticleSystemInstance {
        let mut res = TestResources;
        ParticleSystemInstance::new(def, &mut res, 12345)
    }

    #[test]
    fn continuous_emitter_moves_and_scales_particles() {
        let mut inst = spawn(simple_def());
        let cps = ControlPoints::default();
        // First update at 0.1s: emit rate 10 => 1 particle, spawn time 0.0.
        inst.update(0.1, &cps);
        assert_eq!(inst.particle_count(), 1);
        let mut draws = Vec::new();
        inst.collect_draws(&mut draws);
        assert_eq!(draws.len(), 1);
        // Radius Scale at age 0.1/interpolated 0.1 => 10 * 1.1.
        assert!((draws[0].size - 11.0).abs() < 1e-4);
        // Advance 0.5s: particle position should have risen (gravity +z).
        inst.update(0.5, &cps);
        let mut draws = Vec::new();
        inst.collect_draws(&mut draws);
        assert!(draws.iter().any(|d| d.pos[2] > 0.0));
        // Radius scale at ~0.6/1.0 lifetime stretches radius toward 2x.
        assert!(draws.iter().any(|d| d.size > 10.0 && d.size < 20.0));
    }

    #[test]
    fn lifespan_decay_kills_particles() {
        let mut inst = spawn(simple_def());
        let cps = ControlPoints::default();
        inst.update(0.1, &cps);
        assert_eq!(inst.particle_count(), 1);
        for _ in 0..20 {
            inst.update(0.1, &cps);
        }
        // All initial particles have died; only recent ones remain.
        let mut draws = Vec::new();
        inst.collect_draws(&mut draws);
        assert!(draws.len() <= 11);
        assert!(draws.iter().all(|d| d.alpha > 0.0));
    }

    #[test]
    fn deterministic_for_same_seed() {
        let a = {
            let mut i = spawn(simple_def());
            let cps = ControlPoints::default();
            for _ in 0..10 {
                i.update(0.05, &cps);
            }
            let mut d = Vec::new();
            i.collect_draws(&mut d);
            d
        };
        let b = {
            let mut i = spawn(simple_def());
            let cps = ControlPoints::default();
            for _ in 0..10 {
                i.update(0.05, &cps);
            }
            let mut d = Vec::new();
            i.collect_draws(&mut d);
            d
        };
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.pos, y.pos);
            assert_eq!(x.alpha, y.alpha);
            assert_eq!(x.size, y.size);
        }
    }

    #[test]
    fn children_respect_delay_and_sheet_lifetime() {
        let mut child = ParticleSystemDef {
            name: "child".into(),
            material: "particle/child.vmt".into(),
            ..ParticleSystemDef::default()
        };
        child.renderers.push(RendererModule::AnimatedSprites {
            animation_rate: 1.0,
            orientation_type: 0,
        });
        child.emitters.push(EmitterModule::Instantaneous {
            num_to_emit: 2,
            start_time: 0.0,
        });
        child
            .initializers
            .push(InitializerModule::LifetimeFromSequence {
                frames_per_second: 10.0,
            });
        let mut parent_def = ParticleSystemDef {
            name: "parent".into(),
            material: "particle/parent.vmt".into(),
            ..ParticleSystemDef::default()
        };
        parent_def.children.push(ChildSystem {
            delay: 0.5,
            def: Arc::new(child),
        });
        struct ChildResources;
        impl SystemResources for ChildResources {
            fn resolve_material(&mut self, name: &str) -> u32 {
                if name.contains("child") { 1 } else { 0 }
            }
            fn sheet_for_material(&mut self, _material_id: u32) -> Option<Arc<Sheet>> {
                None
            }
        }
        let mut res = ChildResources;
        let mut inst = ParticleSystemInstance::new(Arc::new(parent_def), &mut res, 7);
        let cps = ControlPoints::default();
        inst.update(0.1, &cps);
        assert_eq!(inst.particle_count(), 0, "child not started yet");
        for _ in 0..6 {
            inst.update(0.1, &cps);
        }
        assert_eq!(inst.particle_count(), 2);
        let mut draws = Vec::new();
        inst.collect_draws(&mut draws);
        assert_eq!(draws.len(), 2);
        assert!(draws.iter().all(|d| d.material == 1));
    }

    #[test]
    fn instantaneous_emits_once_and_finishes() {
        let mut def = ParticleSystemDef {
            name: "burst".into(),
            material: "m.vmt".into(),
            ..ParticleSystemDef::default()
        };
        def.renderers.push(RendererModule::AnimatedSprites {
            animation_rate: 1.0,
            orientation_type: 0,
        });
        def.emitters.push(EmitterModule::Instantaneous {
            num_to_emit: 4,
            start_time: 0.0,
        });
        def.initializers.push(InitializerModule::LifetimeRandom {
            min: 0.1,
            max: 0.1,
            random_exponent: 1.0,
        });
        def.operators.push(OperatorModule::LifespanDecay);
        let mut inst = spawn(Arc::new(def));
        let cps = ControlPoints::default();
        inst.update(0.05, &cps);
        assert_eq!(inst.particle_count(), 4);
        inst.update(0.1, &cps);
        assert_eq!(inst.particle_count(), 0);
        assert!(inst.is_finished());
    }
}
