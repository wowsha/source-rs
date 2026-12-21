//! World particle / sprite-card effects driven by map entities.
//!
//! Loads Source PCF particle systems (`particles/particles_manifest.txt` via
//! the asset database), maps map entities onto them (`info_particle_system`,
//! `env_fire`, `env_steam`, `env_smoke`, `env_smokestack`, `env_spark`) and
//! spawns `env_sprite` / `env_glow` billboards. Each frame the app advances
//! the simulation and collects [`SpriteCardInstance`] draws for the
//! renderer's dynamic sprite-card pass.
//!
//! This module keeps all app-side particle/sprite logic in one file so the
//! main viewer integration stays small.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use asset_bsp::{BspFile, EntityEntry};
use asset_vmt::VmtMaterial;
use engine_assets::AssetDb;
use engine_combat::{CombatEvent, Grenade, ProjectileKind, SurfaceKind, WeaponId};
use engine_core::scene::{
    ImpactDecal, ImpactDecalAtlas, ImpactDecalBlend, ImpactDecalKind, RenderScene, TextureData,
};
use engine_particles::{
    ControlPoints, ParticleDatabase, ParticleSystemDef, ParticleSystemInstance, Sheet,
    SpriteCardInstance, SystemResources, parse_particles_manifest,
};
use engine_render::particles::{SpriteCardMaterial, SpriteCardMaterialSet, SpriteCardParams};
use glam::{Mat4, Vec3};

/// Bounded runtime impact decal pool size and lifetime (seconds).
pub const MAX_IMPACT_DECALS: usize = 128;
pub const IMPACT_DECAL_LIFETIME: f32 = 45.0;
const IMPACT_DECAL_FADE_START: f32 = 38.0;
const MAX_RUNTIME_PARTICLES: usize = 1024;

/// Runtime sprite-card material indices for combat/projectile effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RuntimeFxMaterials {
    flash: u32,
    smoke: u32,
    fire: u32,
    spark: u32,
}

impl RuntimeFxMaterials {
    const NONE: Self = Self {
        flash: u32::MAX,
        smoke: u32::MAX,
        fire: u32::MAX,
        spark: u32::MAX,
    };
}

struct RuntimeParticle {
    pos: Vec3,
    vel: Vec3,
    life: f32,
    lifetime: f32,
    start_size: f32,
    end_size: f32,
    color: [f32; 3],
    alpha: f32,
    fade_power: f32,
    gravity: f32,
    drag: f32,
    rotation: f32,
    rotation_speed: f32,
    material: u32,
}

struct ActiveDecal {
    decal: ImpactDecal,
    age: f32,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct FxStats {
    pub pcf_files: usize,
    pub particle_defs: usize,
    pub particle_systems: usize,
    pub simple_emitters: usize,
    pub sprites: usize,
    pub sparks: usize,
    pub material_count: usize,
    pub particle_material_count: usize,
    pub missing_materials: usize,
    pub unknown_particle_systems: usize,
}

/// All dynamic effects for a loaded map.
pub struct WorldFx {
    materials: Vec<SpriteCardMaterial>,
    systems: Vec<ActiveSystem>,
    simple: Vec<SimpleEmitter>,
    sparks: Vec<SparkEmitter>,
    sprites: Vec<SpriteEntity>,
    draws: Vec<SpriteCardInstance>,
    sim_time: f32,
    stats: FxStats,
    particles_enabled: bool,
    sprites_enabled: bool,
    runtime_materials: RuntimeFxMaterials,
    runtime_particles: Vec<RuntimeParticle>,
    fx_rng: Rng,
    decals: Vec<ActiveDecal>,
    /// Real shipped decal atlas (VMT/VTF) when content is available;
    /// `None` keeps the renderer's procedural fallback.
    decal_atlas: Option<ImpactDecalAtlas>,
}

struct ActiveSystem {
    instance: ParticleSystemInstance,
    control_points: ControlPoints,
}

impl WorldFx {
    pub fn empty() -> Self {
        Self {
            materials: Vec::new(),
            systems: Vec::new(),
            simple: Vec::new(),
            sparks: Vec::new(),
            sprites: Vec::new(),
            draws: Vec::new(),
            sim_time: 0.0,
            stats: FxStats::default(),
            particles_enabled: false,
            sprites_enabled: false,
            runtime_materials: RuntimeFxMaterials::NONE,
            runtime_particles: Vec::new(),
            fx_rng: Rng::new(0x5eed_c0de_4711),
            decals: Vec::new(),
            decal_atlas: None,
        }
    }

    #[cfg(test)]
    pub fn stats(&self) -> FxStats {
        self.stats
    }

    /// The packed shipped decal atlas loaded from HL2 content (if any).
    #[cfg(test)]
    pub fn decal_atlas(&self) -> Option<&ImpactDecalAtlas> {
        self.decal_atlas.as_ref()
    }

    /// Enable/disable particle systems at runtime (console `particles`).
    pub fn set_particles_enabled(&mut self, enabled: bool) {
        self.particles_enabled = enabled;
    }

    /// Enable/disable sprite cards at runtime (console `sprites`).
    pub fn set_sprites_enabled(&mut self, enabled: bool) {
        self.sprites_enabled = enabled;
    }

    pub fn log_line(&self, no_particles: bool, no_sprites: bool, no_textures: bool) -> String {
        let mut line = format!(
            "particles: {} pcf ({} defs), {} systems, {} simple emitters, {} sparks, {} sprites, {} sprite-card materials",
            self.stats.pcf_files,
            self.stats.particle_defs,
            self.stats.particle_systems,
            self.stats.simple_emitters,
            self.stats.sparks,
            self.stats.sprites,
            self.stats.material_count,
        );
        if self.stats.missing_materials > 0 {
            line.push_str(&format!(
                ", {} missing materials",
                self.stats.missing_materials
            ));
        }
        if self.stats.unknown_particle_systems > 0 {
            line.push_str(&format!(
                ", {} unknown particle systems",
                self.stats.unknown_particle_systems
            ));
        }
        if no_particles {
            line.push_str(" (particles disabled: --no-particles)");
        }
        if no_sprites {
            line.push_str(" (sprites disabled: --no-sprites)");
        }
        if no_textures {
            line.push_str(" (textures disabled: --no-textures)");
        }
        line
    }

    /// Advance all dynamic effects by `dt` seconds.
    pub fn advance_sim(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.1);
        self.sim_time += dt;
        for system in &mut self.systems {
            system.instance.update(dt, &system.control_points);
        }
        for emitter in &mut self.simple {
            emitter.update(dt);
        }
        for spark in &mut self.sparks {
            spark.update(dt);
        }
        for p in &mut self.runtime_particles {
            p.life += dt;
            if p.gravity != 0.0 {
                p.vel.z -= p.gravity * dt;
            }
            if p.drag > 0.0 {
                p.vel *= (1.0 - p.drag * dt).max(0.0);
            }
            p.pos += p.vel * dt;
            p.rotation += p.rotation_speed * dt;
        }
        self.runtime_particles
            .retain(|p| p.life < p.lifetime && p.pos.is_finite());
        for decal in &mut self.decals {
            decal.age += dt;
        }
        self.decals
            .retain(|decal| decal.age < IMPACT_DECAL_LIFETIME);
    }

    /// Advance deterministically in fixed 1/60 s steps up to `time` seconds.
    pub fn advance_to(&mut self, time: f32) {
        let time = if time.is_finite() { time.max(0.0) } else { 0.0 };
        let step = 1.0 / 60.0;
        let mut guard = 0;
        while self.sim_time + 1e-5 < time && guard < 100_000 {
            let dt = (time - self.sim_time).min(step);
            self.advance_sim(dt);
            guard += 1;
        }
    }

    /// Rebuild the per-frame draw list for the given camera eye position.
    pub fn collect_draws(&mut self, camera_eye: Vec3) -> &[SpriteCardInstance] {
        self.draws.clear();
        if !self.particles_enabled && !self.sprites_enabled {
            return &self.draws;
        }
        if self.particles_enabled {
            for system in &self.systems {
                system.instance.collect_draws(&mut self.draws);
            }
            for emitter in &self.simple {
                emitter.collect_draws(&mut self.draws);
            }
            for spark in &self.sparks {
                spark.collect_draws(&mut self.draws);
            }
        }
        if self.sprites_enabled {
            for sprite in &self.sprites {
                sprite.collect_draws(self.sim_time, camera_eye, &mut self.draws);
            }
        }
        for p in &self.runtime_particles {
            if p.material == u32::MAX || self.materials.get(p.material as usize).is_none() {
                continue;
            }
            let life_t = if p.lifetime > 0.0 {
                (p.life / p.lifetime).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let alpha = p.alpha * (1.0 - life_t).powf(p.fade_power.max(0.05));
            if alpha <= 0.002 {
                continue;
            }
            let size = p.start_size + (p.end_size - p.start_size) * life_t;
            if size <= 0.0 {
                continue;
            }
            self.draws.push(SpriteCardInstance {
                material: p.material,
                pos: p.pos.to_array(),
                size,
                rotation: p.rotation,
                color: p.color,
                alpha: alpha.clamp(0.0, 1.0),
                uv: SpriteCardInstance::full_uv(),
                blend0: 0.0,
                blend1: 0.0,
                orientation_type: 0,
            });
        }
        &self.draws
    }

    /// Collect this frame's draws and return the material + draw slices for
    /// the renderer's [`engine_render::particles::ParticleFrame`].
    pub fn frame(&mut self, camera_eye: Vec3) -> (&[SpriteCardMaterial], &[SpriteCardInstance]) {
        self.collect_draws(camera_eye);
        (&self.materials, &self.draws)
    }

    // -----------------------------------------------------------------------
    // Runtime combat / projectile effects (decals, trails, explosions)
    // -----------------------------------------------------------------------

    #[cfg(test)]
    pub fn runtime_particle_count(&self) -> usize {
        self.runtime_particles.len()
    }

    #[cfg(test)]
    pub fn decal_count(&self) -> usize {
        self.decals.len()
    }

    fn push_runtime_particle(&mut self, particle: RuntimeParticle) {
        if !particle.pos.is_finite() || !particle.vel.is_finite() {
            return;
        }
        if self.runtime_particles.len() >= MAX_RUNTIME_PARTICLES {
            let excess = self.runtime_particles.len() + 1 - MAX_RUNTIME_PARTICLES;
            self.runtime_particles.drain(0..excess);
        }
        self.runtime_particles.push(particle);
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_particle(
        &mut self,
        material: u32,
        pos: Vec3,
        vel: Vec3,
        lifetime: f32,
        start_size: f32,
        end_size: f32,
        color: [f32; 3],
        alpha: f32,
        gravity: f32,
        drag: f32,
        fade_power: f32,
        rotation_speed: f32,
    ) {
        let rotation = self.fx_rng.range(0.0, std::f32::consts::TAU);
        self.push_runtime_particle(RuntimeParticle {
            pos,
            vel,
            life: 0.0,
            lifetime: lifetime.max(0.02),
            start_size: start_size.max(0.05),
            end_size: end_size.max(0.05),
            color,
            alpha: alpha.clamp(0.0, 1.0),
            fade_power,
            gravity,
            drag,
            rotation,
            rotation_speed,
            material,
        });
    }

    fn random_unit(&self) -> Vec3 {
        let z = self.fx_rng.range(-1.0, 1.0);
        let theta = self.fx_rng.range(0.0, std::f32::consts::TAU);
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * theta.cos(), r * theta.sin(), z)
    }

    /// Emit deterministic smoke/ember/glow trail particles for the live
    /// simulated projectiles (called once per app frame).
    pub fn emit_projectile_trails(&mut self, projectiles: &[Grenade]) {
        let mats = self.runtime_materials;
        for projectile in projectiles {
            if !projectile.position.is_finite() || !projectile.velocity.is_finite() {
                continue;
            }
            let speed = projectile.velocity.length();
            let dir = if speed > 1.0 {
                projectile.velocity / speed
            } else {
                Vec3::Z
            };
            match projectile.kind {
                ProjectileKind::Rocket => {
                    let jitter = self.random_unit() * 2.5;
                    let pos = projectile.position - dir * 10.0 + jitter;
                    let vel = -dir * 35.0 + self.random_unit() * 18.0 + Vec3::Z * 26.0;
                    self.spawn_particle(
                        mats.smoke,
                        pos,
                        vel,
                        self.fx_rng.range(0.65, 1.05),
                        7.0,
                        26.0,
                        [0.60, 0.58, 0.55],
                        0.55,
                        -12.0,
                        1.6,
                        1.2,
                        0.6,
                    );
                    self.spawn_particle(
                        mats.fire,
                        projectile.position - dir * 9.0 + self.random_unit() * 1.5,
                        -dir * 55.0 + self.random_unit() * 22.0,
                        self.fx_rng.range(0.10, 0.18),
                        7.0,
                        15.0,
                        [1.0, 0.62, 0.22],
                        0.95,
                        0.0,
                        0.5,
                        1.4,
                        2.0,
                    );
                }
                ProjectileKind::SmgGrenade | ProjectileKind::FragGrenade => {
                    let airborne = speed > 80.0;
                    if airborne && self.fx_rng.next_f32() < 0.75 {
                        let pos = projectile.position
                            - dir
                                * (if projectile.kind == ProjectileKind::SmgGrenade {
                                    3.0
                                } else {
                                    5.0
                                })
                            + self.random_unit() * 1.5;
                        let vel = -dir * 18.0 + self.random_unit() * 14.0 + Vec3::Z * 12.0;
                        self.spawn_particle(
                            mats.smoke,
                            pos,
                            vel,
                            self.fx_rng.range(0.45, 0.8),
                            2.5,
                            10.0,
                            [0.58, 0.58, 0.56],
                            if projectile.kind == ProjectileKind::SmgGrenade {
                                0.42
                            } else {
                                0.34
                            },
                            -8.0,
                            1.8,
                            1.3,
                            0.9,
                        );
                    }
                }
                ProjectileKind::EnergyOrb => {
                    let pos = projectile.position + self.random_unit() * 1.5;
                    self.spawn_particle(
                        mats.flash,
                        pos,
                        -dir * 25.0 + self.random_unit() * 18.0,
                        self.fx_rng.range(0.12, 0.22),
                        9.0,
                        3.0,
                        [0.45, 0.78, 1.0],
                        0.9,
                        0.0,
                        2.0,
                        1.5,
                        1.5,
                    );
                    if self.fx_rng.next_f32() < 0.5 {
                        self.spawn_particle(
                            mats.spark,
                            pos,
                            self.random_unit() * 80.0,
                            self.fx_rng.range(0.15, 0.30),
                            1.6,
                            0.6,
                            [0.6, 0.85, 1.0],
                            0.9,
                            100.0,
                            1.0,
                            1.0,
                            3.0,
                        );
                    }
                }
            }
        }
    }

    /// Spawn a visible explosion burst: additive flash, fire, smoke puffs
    /// and sparks (energy orbs use blue-white tones and no fire).
    pub fn spawn_explosion(&mut self, position: Vec3, radius: f32, kind: ProjectileKind) {
        if !position.is_finite() {
            return;
        }
        let mats = self.runtime_materials;
        let radius = if radius.is_finite() {
            radius.clamp(60.0, 900.0)
        } else {
            250.0
        };
        let scale = (radius / 200.0).clamp(0.6, 2.4);
        let energy = kind == ProjectileKind::EnergyOrb;
        let flash_color = if energy {
            [0.55, 0.82, 1.0]
        } else {
            [1.0, 0.9, 0.65]
        };
        for _ in 0..2 {
            self.spawn_particle(
                mats.flash,
                position + self.random_unit() * 4.0,
                self.random_unit() * (20.0 * scale),
                self.fx_rng.range(0.12, 0.24),
                14.0 * scale,
                if energy { 42.0 } else { 62.0 } * scale,
                flash_color,
                1.0,
                0.0,
                0.5,
                1.4,
                0.5,
            );
        }
        if !energy {
            for _ in 0..9 {
                let dir = self.random_unit();
                let vel = dir * self.fx_rng.range(60.0, 240.0) * scale + Vec3::Z * 55.0;
                self.spawn_particle(
                    mats.fire,
                    position + dir * self.fx_rng.range(0.0, 12.0 * scale),
                    vel,
                    self.fx_rng.range(0.32, 0.70),
                    11.0 * scale,
                    28.0 * scale,
                    [
                        1.0,
                        self.fx_rng.range(0.38, 0.62),
                        self.fx_rng.range(0.08, 0.2),
                    ],
                    0.92,
                    -40.0,
                    1.6,
                    1.1,
                    1.2,
                );
            }
        }
        let smoke_count = if energy { 7 } else { 14 };
        for _ in 0..smoke_count {
            let dir = self.random_unit();
            let vel = dir * self.fx_rng.range(35.0, 150.0) * scale + Vec3::Z * 38.0;
            self.spawn_particle(
                mats.smoke,
                position + dir * self.fx_rng.range(2.0, 18.0 * scale),
                vel,
                self.fx_rng.range(0.9, 1.9),
                14.0 * scale,
                self.fx_rng.range(46.0, 74.0) * scale,
                if energy {
                    [0.40, 0.46, 0.54]
                } else {
                    [0.38, 0.37, 0.35]
                },
                0.68,
                -18.0,
                1.7,
                1.15,
                0.5,
            );
        }
        let spark_count = if energy { 12 } else { 14 };
        for _ in 0..spark_count {
            let dir = self.random_unit();
            let vel = dir * self.fx_rng.range(180.0, 480.0) * scale;
            self.spawn_particle(
                mats.spark,
                position,
                vel,
                self.fx_rng.range(0.28, 0.62),
                2.0,
                0.7,
                if energy {
                    [0.55, 0.82, 1.0]
                } else {
                    [1.0, 0.72, 0.32]
                },
                0.95,
                420.0,
                0.5,
                1.0,
                2.0,
            );
        }
    }

    /// One-shot ignition burst when an explosive prop catches fire: small
    /// warm flash, fire tongues, smoke and sparks.
    pub fn spawn_ignite_burst(&mut self, position: Vec3) {
        if !position.is_finite() {
            return;
        }
        let mats = self.runtime_materials;
        self.spawn_particle(
            mats.flash,
            position + self.random_unit() * 3.0,
            self.random_unit() * 12.0,
            self.fx_rng.range(0.12, 0.22),
            10.0,
            28.0,
            [1.0, 0.82, 0.48],
            0.95,
            0.0,
            0.5,
            1.3,
            0.5,
        );
        for _ in 0..4 {
            let dir = self.random_unit();
            self.spawn_particle(
                mats.fire,
                position + dir * self.fx_rng.range(1.0, 5.0),
                dir * self.fx_rng.range(14.0, 42.0) + Vec3::Z * 42.0,
                self.fx_rng.range(0.28, 0.55),
                6.0,
                17.0,
                [
                    1.0,
                    self.fx_rng.range(0.48, 0.72),
                    self.fx_rng.range(0.08, 0.2),
                ],
                0.9,
                -38.0,
                1.45,
                1.15,
                1.4,
            );
        }
        for _ in 0..3 {
            let dir = self.random_unit();
            self.spawn_particle(
                mats.smoke,
                position + dir * self.fx_rng.range(2.0, 6.0),
                dir * self.fx_rng.range(8.0, 22.0) + Vec3::Z * 28.0,
                self.fx_rng.range(0.7, 1.25),
                6.0,
                24.0,
                [0.36, 0.35, 0.33],
                0.5,
                -14.0,
                1.35,
                1.2,
                0.5,
            );
        }
        for _ in 0..5 {
            let dir = self.random_unit();
            self.spawn_particle(
                mats.spark,
                position,
                dir * self.fx_rng.range(70.0, 170.0) + Vec3::Z * 30.0,
                self.fx_rng.range(0.2, 0.45),
                1.7,
                0.5,
                [1.0, 0.75, 0.35],
                0.92,
                260.0,
                0.6,
                1.0,
                2.2,
            );
        }
    }

    /// Emit continuous burning flame/smoke/spark particles for live burning
    /// explosive barrels (called once per app frame with their centers).
    pub fn emit_burning_props(&mut self, positions: &[Vec3]) {
        let mats = self.runtime_materials;
        for &position in positions {
            if !position.is_finite() {
                continue;
            }
            let base = position + Vec3::Z * 8.0;
            let jitter = self.random_unit() * 3.0;
            self.spawn_particle(
                mats.fire,
                base + jitter,
                Vec3::new(
                    self.fx_rng.range(-10.0, 10.0),
                    self.fx_rng.range(-10.0, 10.0),
                    self.fx_rng.range(26.0, 58.0),
                ),
                self.fx_rng.range(0.28, 0.52),
                5.5,
                14.0,
                [
                    1.0,
                    self.fx_rng.range(0.42, 0.7),
                    self.fx_rng.range(0.06, 0.18),
                ],
                0.85,
                -32.0,
                1.35,
                1.15,
                1.3,
            );
            if self.fx_rng.next_f32() < 0.55 {
                self.spawn_particle(
                    mats.smoke,
                    base + jitter * 1.4 + Vec3::Z * 6.0,
                    Vec3::new(
                        self.fx_rng.range(-8.0, 8.0),
                        self.fx_rng.range(-8.0, 8.0),
                        self.fx_rng.range(22.0, 42.0),
                    ),
                    self.fx_rng.range(0.8, 1.45),
                    7.0,
                    23.0,
                    [0.32, 0.31, 0.30],
                    0.4,
                    -12.0,
                    1.25,
                    1.2,
                    0.4,
                );
            }
            if self.fx_rng.next_f32() < 0.3 {
                let dir = self.random_unit();
                self.spawn_particle(
                    mats.spark,
                    base + jitter,
                    dir * self.fx_rng.range(60.0, 150.0) + Vec3::Z * 35.0,
                    self.fx_rng.range(0.18, 0.4),
                    1.5,
                    0.45,
                    [1.0, 0.7, 0.3],
                    0.9,
                    240.0,
                    0.6,
                    1.0,
                    2.0,
                );
            }
        }
    }

    /// Small impact puffs/sparks alongside the surface decal.
    pub fn spawn_impact_sparks(&mut self, weapon: WeaponId, point: Vec3, normal: Vec3) {
        if !point.is_finite() || !normal.is_finite() || normal.length_squared() < 1e-8 {
            return;
        }
        let mats = self.runtime_materials;
        let normal = normal.normalize();
        let energy = weapon == WeaponId::Ar2;
        let bolt = weapon == WeaponId::Crossbow;
        let sparks = match weapon {
            WeaponId::Crowbar | WeaponId::GravityGun | WeaponId::Rpg | WeaponId::FragGrenade => 0,
            WeaponId::Shotgun => 2,
            _ => 3,
        };
        for _ in 0..sparks {
            let dir = (normal + self.random_unit() * 0.75).normalize_or_zero();
            let vel = dir * self.fx_rng.range(90.0, 280.0);
            self.spawn_particle(
                mats.spark,
                point + normal * 0.5,
                vel,
                self.fx_rng.range(0.12, 0.30),
                1.4,
                0.4,
                if energy {
                    [0.5, 0.8, 1.0]
                } else if bolt {
                    [0.85, 0.9, 1.0]
                } else {
                    [1.0, 0.82, 0.45]
                },
                0.9,
                320.0,
                0.5,
                1.0,
                2.5,
            );
        }
        if !matches!(
            weapon,
            WeaponId::Crowbar | WeaponId::GravityGun | WeaponId::Rpg | WeaponId::FragGrenade
        ) {
            let puff = if energy { 4 } else { 1 };
            for _ in 0..puff {
                let vel = normal * self.fx_rng.range(20.0, 65.0) + self.random_unit() * 18.0;
                self.spawn_particle(
                    mats.smoke,
                    point + normal * 1.0,
                    vel,
                    self.fx_rng.range(0.18, 0.36),
                    2.0,
                    7.5,
                    if energy {
                        [0.45, 0.55, 0.72]
                    } else {
                        [0.56, 0.54, 0.5]
                    },
                    if energy { 0.45 } else { 0.32 },
                    -10.0,
                    1.2,
                    1.2,
                    0.8,
                );
            }
        }
    }

    /// Spawn a small surface impact decal at a weapon hit point.
    pub fn spawn_impact_decal(
        &mut self,
        weapon: WeaponId,
        point: Vec3,
        normal: Vec3,
        _surface: SurfaceKind,
    ) {
        if !point.is_finite() || !normal.is_finite() {
            return;
        }
        let nlen = normal.length();
        if nlen <= 1e-6 {
            return;
        }
        let (kind, base_size, color, alpha, fallback_blend) = match weapon {
            WeaponId::Pistol => (
                ImpactDecalKind::Bullet,
                3.2,
                [1.0, 1.0, 1.0],
                0.96,
                ImpactDecalBlend::Alpha,
            ),
            WeaponId::Mag357 => (
                ImpactDecalKind::Bullet,
                4.4,
                [1.0, 1.0, 1.0],
                0.98,
                ImpactDecalBlend::Alpha,
            ),
            WeaponId::Smg1 => (
                ImpactDecalKind::Bullet,
                2.8,
                [1.0, 1.0, 1.0],
                0.9,
                ImpactDecalBlend::Alpha,
            ),
            WeaponId::Ar2 => (
                ImpactDecalKind::Energy,
                4.2,
                [1.0, 1.0, 1.0],
                0.92,
                ImpactDecalBlend::Alpha,
            ),
            WeaponId::Shotgun => (
                ImpactDecalKind::Shotgun,
                4.8,
                [1.0, 1.0, 1.0],
                0.95,
                ImpactDecalBlend::Alpha,
            ),
            WeaponId::Crossbow => (
                ImpactDecalKind::Crossbow,
                3.8,
                [1.0, 1.0, 1.0],
                0.96,
                ImpactDecalBlend::Alpha,
            ),
            WeaponId::Crowbar | WeaponId::Rpg | WeaponId::FragGrenade | WeaponId::GravityGun => {
                return;
            }
        };
        let normal = normal / nlen;
        let helper = if normal.z.abs() > 0.9 {
            Vec3::X
        } else {
            Vec3::Z
        };
        let mut tangent = helper.cross(normal).normalize_or_zero();
        if tangent.length_squared() < 1e-6 {
            tangent = Vec3::Y;
        }
        let rotation = self.fx_rng.range(0.0, std::f32::consts::TAU);
        // With shipped content loaded, pick a real variant tile and use the
        // VMT `$decalscale` * VTF dimensions for the quad half-extent and the
        // VMT shader type (DecalModulate vs alpha) for blending.
        let (variant, blend, size) = if let Some(atlas) = self.decal_atlas.as_ref() {
            let kind_index = kind.index();
            let variant_count = atlas.uv_rects[kind_index].len();
            if variant_count > 0 {
                let variant = ((self.fx_rng.next_f32() * variant_count as f32) as usize)
                    .min(variant_count - 1);
                let world_size = atlas.world_sizes[kind_index]
                    .get(variant)
                    .copied()
                    .unwrap_or([base_size * 2.0, base_size * 2.0]);
                let half = (world_size[0].max(world_size[1]) * 0.5).max(0.1);
                let blend = atlas.blends[kind_index]
                    .get(variant)
                    .copied()
                    .unwrap_or(fallback_blend);
                (variant as u8, blend, half)
            } else {
                (0, fallback_blend, base_size * self.fx_rng.range(0.88, 1.12))
            }
        } else {
            (0, fallback_blend, base_size * self.fx_rng.range(0.88, 1.12))
        };
        let decal = ImpactDecal {
            position: point.to_array(),
            normal: normal.to_array(),
            tangent: tangent.to_array(),
            size,
            rotation,
            color,
            alpha,
            kind,
            variant,
            blend,
        };
        if self.decals.len() >= MAX_IMPACT_DECALS {
            let excess = self.decals.len() + 1 - MAX_IMPACT_DECALS;
            self.decals.drain(0..excess);
        }
        self.decals.push(ActiveDecal { decal, age: 0.0 });
    }

    /// Apply combat events to runtime decals/particles/explosions.
    pub fn handle_combat_events(&mut self, events: &[CombatEvent]) {
        for event in events {
            match event {
                CombatEvent::Impact {
                    weapon,
                    point,
                    normal,
                    surface,
                    ..
                } => {
                    self.spawn_impact_decal(*weapon, *point, *normal, *surface);
                    self.spawn_impact_sparks(*weapon, *point, *normal);
                }
                CombatEvent::GrenadeExploded {
                    position,
                    radius,
                    kind,
                    ..
                } => {
                    self.spawn_explosion(*position, *radius, *kind);
                }
                _ => {}
            }
        }
    }

    /// Mirror the active bounded decal pool into the render scene's
    /// per-frame decal list (with end-of-life alpha fade).
    pub fn sync_decals(&self, scene: &mut RenderScene) {
        if let Some(atlas) = &self.decal_atlas {
            let current = scene.impact_decal_atlas.as_ref().map(|a| a.revision);
            if current != Some(atlas.revision) {
                scene.impact_decal_atlas = Some(atlas.clone());
            }
        }
        scene.impact_decals.clear();
        scene.impact_decals.reserve(self.decals.len());
        for active in &self.decals {
            let fade = if active.age <= IMPACT_DECAL_FADE_START {
                1.0
            } else {
                ((IMPACT_DECAL_LIFETIME - active.age)
                    / (IMPACT_DECAL_LIFETIME - IMPACT_DECAL_FADE_START))
                    .clamp(0.0, 1.0)
            };
            let mut decal = active.decal;
            decal.alpha *= fade;
            scene.impact_decals.push(decal);
        }
    }

    /// Load particle definitions, build sprite-card materials and spawn map
    /// entities. Failures degrade to missing effects (logged via stats), never
    /// abort map loading.
    pub fn load(
        db: Option<&AssetDb>,
        bsp_bytes: &[u8],
        no_particles: bool,
        no_sprites: bool,
        no_textures: bool,
    ) -> Self {
        let mut fx = WorldFx::empty();
        fx.particles_enabled = !no_particles && !no_textures;
        fx.sprites_enabled = !no_sprites && !no_textures;
        if no_textures || db.is_none() {
            return fx;
        }
        let db = db.expect("checked above");
        let show_particles = !no_particles;
        let show_sprites = !no_sprites;

        let mut material_set = SpriteCardMaterialSet::new();
        let mut sheets: Vec<Option<Arc<Sheet>>> = Vec::new();
        let mut frames: Vec<Vec<[f32; 4]>> = Vec::new();
        let mut dims: Vec<(u32, u32)> = Vec::new();
        let mut material_cache: HashMap<String, u32> = HashMap::new();
        let mut missing_materials = 0usize;
        let mut material_stats = FxStats::default();

        // ---- Particle definitions ----------------------------------------
        let mut particle_db = ParticleDatabase::new();
        if show_particles {
            let manifest = db
                .read("particles/particles_manifest.txt")
                .ok()
                .map(|bytes| String::from_utf8_lossy(&bytes).into_owned());
            let files = match manifest {
                Some(text) => parse_particles_manifest(&text),
                None => Vec::new(),
            };
            let files = if files.is_empty() {
                // Fallback list for content shapes without the manifest.
                [
                    "particles/error.pcf",
                    "particles/fire_01.pcf",
                    "particles/burning_fx.pcf",
                    "particles/impact_fx.pcf",
                    "particles/train_steam.pcf",
                    "particles/rocket_fx.pcf",
                    "particles/combineball.pcf",
                ]
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
            } else {
                files
            };
            for path in files {
                let Ok(bytes) = db.read(&path) else {
                    continue;
                };
                match particle_db.parse_pcf(&bytes) {
                    Ok(count) => {
                        material_stats.pcf_files += 1;
                        material_stats.particle_defs += count;
                    }
                    Err(e) => {
                        eprintln!("warning: failed to parse {path}: {e}");
                    }
                }
            }
        }
        material_stats.particle_defs = particle_db.len();

        // ---- Materials + entity spawn ------------------------------------
        let entities = BspFile::parse(bsp_bytes)
            .ok()
            .and_then(|bsp| bsp.entities().ok())
            .unwrap_or_default();
        let mut by_name: HashMap<String, usize> = HashMap::new();
        for (i, ent) in entities.iter().enumerate() {
            if let Some(name) = ent.get_str("targetname") {
                let key = name.trim().to_ascii_lowercase();
                if !key.is_empty() {
                    by_name.entry(key).or_insert(i);
                }
            }
        }

        let mut loader = MaterialLoader {
            db,
            set: &mut material_set,
            sheets: &mut sheets,
            frames: &mut frames,
            dims: &mut dims,
            cache: &mut material_cache,
            missing: &mut missing_materials,
        };

        // Simple emitters, sprites and sparks need their materials first, but
        // can be spawned while iterating entities after the particle database
        // is ready.
        let mut pending_systems: Vec<ActiveSystem> = Vec::new();
        let mut pending_simple: Vec<SimpleEmitter> = Vec::new();
        let mut pending_sparks: Vec<SparkEmitter> = Vec::new();
        let mut pending_sprites: Vec<SpriteEntity> = Vec::new();

        for (ent_idx, ent) in entities.iter().enumerate() {
            let Some(classname) = ent.classname() else {
                continue;
            };
            match classname.to_ascii_lowercase().as_str() {
                "info_particle_system" if show_particles => {
                    let Some(effect) = ent.get_str("effect_name") else {
                        continue;
                    };
                    if effect.trim().is_empty() {
                        continue;
                    }
                    let active = parse_i32(ent.get_str("start_active"), 0) != 0;
                    if !active {
                        continue;
                    }
                    let Some(def) = particle_db.get(effect.trim()) else {
                        material_stats.unknown_particle_systems += 1;
                        continue;
                    };
                    let mut cps = ControlPoints::default();
                    cps.set(0, entity_transform(ent));
                    for cp in 1..64usize {
                        let key = format!("cpoint{cp}");
                        let Some(target_name) = ent.get_str(&key) else {
                            continue;
                        };
                        let target_key = target_name.trim().to_ascii_lowercase();
                        if let Some(&target_idx) = by_name.get(&target_key) {
                            if let Some(target) = entities.get(target_idx) {
                                cps.set(cp, entity_transform(target));
                            }
                        }
                    }
                    let mut resources = FxResources {
                        loader: &mut loader,
                    };
                    let def_arc: Arc<ParticleSystemDef> = Arc::new(def.clone());
                    let seed = fx_seed(ent_idx as u64, effect);
                    let instance = ParticleSystemInstance::new(def_arc, &mut resources, seed);
                    pending_systems.push(ActiveSystem {
                        instance,
                        control_points: cps,
                    });
                }
                "env_fire" if show_particles => {
                    let spawnflags = parse_i32(ent.get_str("spawnflags"), 0);
                    let start_disabled = parse_i32(ent.get_str("startdisabled"), 0) != 0;
                    let active = !start_disabled && (spawnflags & 0x4) != 0;
                    if !active {
                        continue;
                    }
                    let firesize = parse_f32(ent.get_str("firesize"), 64.0);
                    let size_idx = (firesize / 36.0).floor() as i32;
                    let size_name = match size_idx {
                        0 => "tiny",
                        1 => "small",
                        2 => "medium",
                        _ => "large",
                    };
                    let smokeless = (spawnflags & 0x2) != 0;
                    let suffix = if smokeless { "" } else { "_smoke" };
                    let system_name = format!("env_fire_{size_name}{suffix}");
                    let Some(def) = particle_db.get(&system_name) else {
                        material_stats.unknown_particle_systems += 1;
                        continue;
                    };
                    let mut cps = ControlPoints::default();
                    cps.set(0, entity_transform(ent));
                    let mut resources = FxResources {
                        loader: &mut loader,
                    };
                    let def_arc: Arc<ParticleSystemDef> = Arc::new(def.clone());
                    let seed = fx_seed(ent_idx as u64, &system_name);
                    let instance = ParticleSystemInstance::new(def_arc, &mut resources, seed);
                    pending_systems.push(ActiveSystem {
                        instance,
                        control_points: cps,
                    });
                }
                "env_steam" | "env_steamjet" | "env_smoke" if show_particles => {
                    let initial = parse_i32(ent.get_str("initialstate"), 0) != 0
                        || parse_i32(ent.get_str("spawnflags"), 0) & 1 != 0
                            && classname.eq_ignore_ascii_case("env_smoke");
                    let material_name = if classname.eq_ignore_ascii_case("env_smoke") {
                        "particle/particle_smokegrenade.vmt"
                    } else if parse_i32(ent.get_str("type"), 0) == 1 {
                        "sprites/heatwave.vmt"
                    } else {
                        "particle/particle_smokegrenade.vmt"
                    };
                    let material = loader.ensure_material(material_name, None);
                    let (origin, forward, left, up) = entity_axes(ent);
                    let speed = parse_f32(ent.get_str("speed"), 120.0).max(0.01);
                    let jet_length = parse_f32(ent.get_str("jetlength"), 80.0);
                    let color = parse_color(ent.get_str("rendercolor"), [1.0, 1.0, 1.0]);
                    let renderamt = parse_f32(ent.get_str("renderamt"), 255.0) / 255.0;
                    let emitter = SimpleEmitter {
                        origin,
                        forward,
                        left,
                        up,
                        material,
                        rate: parse_f32(ent.get_str("rate"), 26.0),
                        rate_accum: 0.0,
                        speed,
                        spread_speed: parse_f32(ent.get_str("spreadspeed"), 15.0),
                        start_size: parse_f32(ent.get_str("startsize"), 10.0),
                        end_size: parse_f32(ent.get_str("endsize"), 25.0),
                        roll_speed: parse_f32(ent.get_str("rollspeed"), 8.0),
                        lifetime: (jet_length / speed).max(0.01),
                        render_amt: renderamt.clamp(0.0, 1.0),
                        color,
                        emit: initial,
                        particles: Vec::new(),
                        rng: Rng::new(fx_seed(ent_idx as u64, "steam")),
                        wind: None,
                    };
                    pending_simple.push(emitter);
                }
                "env_smokestack" if show_particles => {
                    let material_name = ent
                        .get_str("smokematerial")
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| {
                            if s.to_ascii_lowercase().ends_with(".vmt") {
                                s.replace('\\', "/")
                            } else {
                                format!("{}.vmt", s.replace('\\', "/"))
                            }
                        })
                        .unwrap_or_else(|| "particle/SmokeStack.vmt".to_string());
                    let material = loader.ensure_material(&material_name, None);
                    let (origin, forward, left, up) = entity_axes(ent);
                    let speed = parse_f32(ent.get_str("speed"), 60.0).max(0.01);
                    let jet_length = parse_f32(ent.get_str("jetlength"), 120.0);
                    let initial = parse_i32(ent.get_str("initialstate"), 0) != 0;
                    let wind = parse_vec3(ent.get_str("wind")).unwrap_or(Vec3::ZERO);
                    let color = parse_vec3(ent.get_str("rendercolor"))
                        .map(|v| (v / 255.0).to_array())
                        .unwrap_or([1.0, 1.0, 1.0]);
                    let emitter = SimpleEmitter {
                        origin,
                        forward,
                        left,
                        up,
                        material,
                        rate: parse_f32(ent.get_str("rate"), 20.0),
                        rate_accum: 0.0,
                        speed,
                        spread_speed: parse_f32(ent.get_str("basespread"), 15.0),
                        start_size: parse_f32(ent.get_str("startsize"), 10.0),
                        end_size: parse_f32(ent.get_str("endsize"), 40.0),
                        roll_speed: parse_f32(ent.get_str("roll"), 8.0),
                        lifetime: (jet_length / speed).max(0.01),
                        render_amt: 1.0,
                        color,
                        emit: initial,
                        particles: Vec::new(),
                        rng: Rng::new(fx_seed(ent_idx as u64, "smokestack")),
                        wind: Some(wind),
                    };
                    pending_simple.push(emitter);
                }
                "env_spark" if show_particles => {
                    let spawnflags = parse_i32(ent.get_str("spawnflags"), 0);
                    let active = (spawnflags & 64) != 0;
                    let material = loader.ensure_material("effects/spark.vmt", None);
                    let (origin, forward, _, _) = entity_axes(ent);
                    let directional = (spawnflags & 512) != 0;
                    let magnitude = parse_i32(ent.get_str("magnitude"), 1).clamp(1, 8);
                    let trail = parse_i32(ent.get_str("traillength"), 1).clamp(0, 8);
                    let max_delay = parse_f32(ent.get_str("maxdelay"), 0.0).max(0.0);
                    let rng = Rng::new(fx_seed(ent_idx as u64, "spark"));
                    let next_delay = 0.1 + rng.next_f32() * 1.5;
                    pending_sparks.push(SparkEmitter {
                        origin,
                        dir: if directional { forward } else { Vec3::ZERO },
                        magnitude,
                        trail_length: trail,
                        max_delay,
                        active,
                        timer: next_delay,
                        emit_timer: 0.0,
                        material,
                        particles: Vec::new(),
                        rng,
                    });
                }
                "env_sprite" | "env_glow" | "env_sprite_clientside" if show_sprites => {
                    let Some(model) = ent.get_str("model") else {
                        continue;
                    };
                    let model = model.trim();
                    if model.is_empty() {
                        continue;
                    }
                    let lower = model.to_ascii_lowercase();
                    let spr_path = lower.ends_with(".spr").then(|| model.replace('\\', "/"));
                    let material_name = if let Some(stem) = lower.strip_suffix(".spr") {
                        format!("{stem}.vmt")
                    } else {
                        model.replace('\\', "/")
                    };
                    let render_mode = parse_i32(ent.get_str("rendermode"), 0);
                    let additive_override = match render_mode {
                        2 => Some(false),
                        3 | 5 | 7 | 8 | 9 => Some(true),
                        _ => None,
                    };
                    let material = loader.ensure_sprite(
                        &material_name,
                        spr_path.as_deref(),
                        additive_override,
                    );
                    let frame_rects = loader.frame_rects(material);
                    let targetname = ent.get_str("targetname").map(str::trim).unwrap_or("");
                    let spawnflags = parse_i32(ent.get_str("spawnflags"), 0);
                    let visible =
                        (targetname.is_empty() || (spawnflags & 0x1) != 0) && render_mode != 10;
                    let origin = parse_vec3(ent.get_str("origin")).unwrap_or(Vec3::ZERO);
                    let color = parse_color(ent.get_str("rendercolor"), [1.0, 1.0, 1.0]);
                    let alpha =
                        (parse_f32(ent.get_str("renderamt"), 255.0) / 255.0).clamp(0.0, 1.0);
                    let scale = parse_f32(ent.get_str("scale"), 1.0);
                    let half_extent = loader
                        .dims
                        .get(material as usize)
                        .map(|&(w, h)| w.max(h) as f32 * 0.5)
                        .unwrap_or(64.0);
                    let framerate = parse_f32(ent.get_str("framerate"), 10.0);
                    let start_frame = parse_i32(ent.get_str("startframe"), 0);
                    pending_sprites.push(SpriteEntity {
                        material,
                        origin,
                        color,
                        alpha,
                        scale,
                        render_mode,
                        half_extent,
                        visible,
                        frame_rects,
                        framerate,
                        start_frame,
                    });
                }
                _ => {}
            }
        }

        // Pre-resolve runtime combat/projectile effect materials through the
        // same sprite-card material loader (additive flash/spark/fire, alpha
        // smoke). Missing materials simply disable those runtime draws.
        fx.runtime_materials = RuntimeFxMaterials {
            flash: loader.ensure_sprite("sprites/light_glow02_add.vmt", None, Some(true)),
            smoke: loader.ensure_sprite("particle/particle_smokegrenade.vmt", None, Some(false)),
            fire: loader.ensure_sprite("particle/fire.vmt", None, Some(true)),
            spark: loader.ensure_sprite("effects/spark.vmt", None, Some(true)),
        };
        // Load the shipped HL2 impact-decal VMT/VTF assets into a packed
        // real-texture atlas (procedural fallback stays when absent).
        fx.decal_atlas = crate::decal_assets::load_real_decal_atlas(db);
        material_stats.missing_materials = missing_materials;
        fx.materials = std::mem::take(&mut material_set.materials);
        fx.systems = pending_systems;
        fx.simple = pending_simple;
        fx.sparks = pending_sparks;
        fx.sprites = pending_sprites;
        material_stats.particle_material_count = fx
            .materials
            .iter()
            .filter(|m| m.name.to_ascii_lowercase().starts_with("particle"))
            .count();
        material_stats.material_count = fx.materials.len();
        material_stats.simple_emitters = fx.simple.len();
        material_stats.sprites = fx.sprites.len();
        material_stats.sparks = fx.sparks.len();
        material_stats.particle_systems = fx.systems.len();
        fx.stats = material_stats;
        fx
    }
}

// ---------------------------------------------------------------------------
// Material loading / VMT parameter extraction
// ---------------------------------------------------------------------------

struct MaterialLoader<'a> {
    db: &'a AssetDb,
    set: &'a mut SpriteCardMaterialSet,
    sheets: &'a mut Vec<Option<Arc<Sheet>>>,
    frames: &'a mut Vec<Vec<[f32; 4]>>,
    dims: &'a mut Vec<(u32, u32)>,
    cache: &'a mut HashMap<String, u32>,
    missing: &'a mut usize,
}

impl<'a> MaterialLoader<'a> {
    fn ensure_material(&mut self, name: &str, additive_override: Option<bool>) -> u32 {
        self.ensure_sprite(name, None, additive_override)
    }

    /// Resolve an `env_sprite` / particle material. `spr_path` is the
    /// entity's `.spr` model when present: its frames are decoded into an
    /// atlas texture and per-frame UV rects, with the companion `.vmt`
    /// still supplying shader parameters.
    fn ensure_sprite(
        &mut self,
        name: &str,
        spr_path: Option<&str>,
        additive_override: Option<bool>,
    ) -> u32 {
        let key = format!(
            "{}|{}|{:?}",
            name.trim().replace('\\', "/").to_ascii_lowercase(),
            spr_path.unwrap_or(""),
            additive_override
        );
        if let Some(&id) = self.cache.get(&key) {
            return id;
        }
        let id = match self.build(name, spr_path, additive_override) {
            Some(id) => id,
            None => {
                *self.missing += 1;
                u32::MAX
            }
        };
        self.cache.insert(key, id);
        id
    }

    fn frame_rects(&self, material: u32) -> Vec<[f32; 4]> {
        self.frames
            .get(material as usize)
            .cloned()
            .unwrap_or_default()
    }

    fn build(
        &mut self,
        name: &str,
        spr_path: Option<&str>,
        additive_override: Option<bool>,
    ) -> Option<u32> {
        let material = self.db.material(name).ok().flatten();
        let mut frame_rects: Vec<[f32; 4]> = Vec::new();
        let mut frame_dims: Option<(u32, u32)> = None;
        let atlas = spr_path.and_then(|path| {
            let bytes = self.db.read(path).ok()?;
            let sheet = engine_assets::parse_spr(&bytes)?;
            frame_dims = Some((sheet.width, sheet.height));
            sheet.to_atlas_texture(path)
        });
        let base_path = material
            .as_ref()
            .and_then(|mat| mat.texture_path("$basetexture"));
        let vtf_sheet = base_path
            .as_deref()
            .and_then(|path| self.db.read(path).ok())
            .and_then(|bytes| Sheet::from_vtf_bytes(&bytes))
            .map(Arc::new);
        let texture: TextureData = if let Some((texture, rects)) = atlas {
            frame_rects = rects;
            texture
        } else {
            match material.as_ref() {
                Some(_) => {
                    let path = base_path.clone()?;
                    let image = self.db.texture(&path).ok().flatten()?;
                    // Multi-frame VTFs animate through an atlas unless the
                    // VTF carries an explicit sheet resource (the particle
                    // system samples that sheet on the original texture).
                    let animated = if vtf_sheet.is_none() {
                        self.db
                            .texture_all_frames(&path)
                            .ok()
                            .flatten()
                            .and_then(|frames| engine_assets::animated_sprite_atlas(&path, &frames))
                    } else {
                        None
                    };
                    if let Some((texture, rects)) = animated {
                        frame_rects = rects;
                        frame_dims = Some((image.width, image.height));
                        texture
                    } else {
                        engine_assets::texture_data_from_vtf(&path, &image)
                    }
                }
                None => {
                    // Bare texture material name (no VMT): skip.
                    return None;
                }
            }
        };
        let sheet = if let Some(sheet) = vtf_sheet {
            Some(sheet)
        } else if frame_rects.len() > 1 && spr_path.is_none() {
            // Synthesize a sprite sheet over the atlas frames so particle
            // sprite-card systems animate VTF-frame materials too.
            let frames = frame_rects
                .iter()
                .map(|r| engine_particles::SheetFrame {
                    coords: [[r[2], r[3], r[2] + r[0], r[3] + r[1]]; 4],
                    duration: 1.0,
                })
                .collect();
            Some(Arc::new(Sheet {
                sequences: vec![Some(engine_particles::SheetSequence {
                    clamp: false,
                    duration: frame_rects.len() as f32,
                    frames,
                })],
            }))
        } else {
            None
        };
        let params = sprite_params_from_vmt(material.as_ref(), additive_override);
        let dims = frame_dims.unwrap_or((texture.width, texture.height));
        let id = self.set.insert(name, texture, params);
        if id as usize >= self.sheets.len() {
            self.sheets.push(sheet);
            self.frames.push(frame_rects);
            self.dims.push(dims);
        }
        Some(id)
    }
}

fn vmt_bool(mat: &VmtMaterial, key: &str, default: bool) -> bool {
    let Some(raw) = mat.get_str(key) else {
        return default;
    };
    let raw = raw.trim();
    if raw.is_empty() {
        return default;
    }
    if let Ok(v) = raw.parse::<f32>() {
        return v != 0.0;
    }
    matches!(raw.to_ascii_lowercase().as_str(), "true" | "yes" | "on")
}

fn vmt_f32(mat: &VmtMaterial, key: &str, default: f32) -> f32 {
    mat.get_str(key)
        .and_then(|raw| raw.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn vmt_i32(mat: &VmtMaterial, key: &str, default: i32) -> i32 {
    mat.get_str(key)
        .and_then(|raw| raw.trim().parse::<f32>().ok())
        .map(|v| v as i32)
        .unwrap_or(default)
}

fn parse_vmt_vec3(raw: &str) -> Option<[f32; 3]> {
    let cleaned = raw.replace(['[', ']', ',', '\t'], " ");
    let values: Vec<f32> = cleaned
        .split_whitespace()
        .filter_map(|part| part.parse::<f32>().ok())
        .collect();
    if values.len() < 3 {
        return None;
    }
    let mut out = [values[0], values[1], values[2]];
    if out.iter().any(|v| *v > 1.5) {
        for v in &mut out {
            *v /= 255.0;
        }
    }
    Some(out)
}

fn sprite_params_from_vmt(
    material: Option<&VmtMaterial>,
    additive_override: Option<bool>,
) -> SpriteCardParams {
    let mut params = SpriteCardParams::default();
    let Some(mat) = material else {
        if let Some(add) = additive_override {
            params.additive = add;
        }
        return params;
    };
    let is_sprite_card = mat.shader.eq_ignore_ascii_case("SpriteCard");
    if is_sprite_card {
        params.blend_frames = vmt_bool(mat, "$blendframes", true);
        params.max_lum_blend1 = vmt_bool(mat, "$maxlumframeblend1", false);
        params.max_lum_blend2 = vmt_bool(mat, "$maxlumframeblend2", false);
        params.dual_sequence = vmt_bool(mat, "$dualsequence", false);
        params.sequence_blend_mode = vmt_i32(mat, "$sequence_blend_mode", 0).clamp(0, 2) as u32;
        params.add_base_texture2 = vmt_f32(mat, "$addbasetexture2", 0.0).max(0.0);
        params.add_self = vmt_bool(mat, "$addself", false);
        params.extract_green_alpha = vmt_bool(mat, "$extractgreenalpha", false);
        params.additive = vmt_bool(mat, "$additive", false)
            || params.add_self
            || params.add_base_texture2 > 0.0
            || vmt_bool(mat, "$addoverblend", false);
        params.nofog = vmt_bool(mat, "$nofog", false);
        params.alpha_test = params.add_self || params.add_base_texture2 > 0.0;
    } else {
        params.blend_frames = vmt_bool(mat, "$blendframes", false);
        params.additive = vmt_bool(mat, "$additive", false);
        params.nofog = vmt_bool(mat, "$nofog", false);
        params.alpha_test = mat.is_alpha_tested();
    }
    if let Some(add) = additive_override {
        params.additive = add;
    }
    let color2 = mat
        .get_str("$color2")
        .and_then(parse_vmt_vec3)
        .unwrap_or([1.0; 3]);
    let srgbtint = mat
        .get_str("$srgbtint")
        .and_then(parse_vmt_vec3)
        .unwrap_or([1.0; 3]);
    params.color_mul = [
        color2[0] * srgbtint[0],
        color2[1] * srgbtint[1],
        color2[2] * srgbtint[2],
    ];
    params.alpha_mul = 1.0;
    params
}

struct FxResources<'a, 'b> {
    loader: &'a mut MaterialLoader<'b>,
}

impl SystemResources for FxResources<'_, '_> {
    fn resolve_material(&mut self, name: &str) -> u32 {
        self.loader.ensure_material(name, None)
    }

    fn sheet_for_material(&mut self, material_id: u32) -> Option<Arc<Sheet>> {
        self.loader
            .sheets
            .get(material_id as usize)
            .cloned()
            .flatten()
    }
}

// ---------------------------------------------------------------------------
// Simple emitters (env_steam / env_smoke / env_smokestack) and env_spark
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Rng {
    state: Cell<u32>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let mut s = (seed as u32) ^ ((seed >> 32) as u32).rotate_left(7);
        s ^= 0x9e37_79b9;
        if s == 0 {
            s = 1;
        }
        Self {
            state: Cell::new(s),
        }
    }
    fn next_u32(&self) -> u32 {
        let next = self
            .state
            .get()
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.state.set(next);
        next
    }
    fn next_f32(&self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32
    }
    fn range(&self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }
}

struct SimpleParticle {
    pos: Vec3,
    vel: Vec3,
    life: f32,
    lifetime: f32,
    roll: f32,
    roll_delta: f32,
    start_size: f32,
    end_size: f32,
}

struct SimpleEmitter {
    origin: Vec3,
    forward: Vec3,
    left: Vec3,
    up: Vec3,
    material: u32,
    rate: f32,
    rate_accum: f32,
    speed: f32,
    spread_speed: f32,
    start_size: f32,
    end_size: f32,
    roll_speed: f32,
    lifetime: f32,
    render_amt: f32,
    color: [f32; 3],
    emit: bool,
    particles: Vec<SimpleParticle>,
    rng: Rng,
    wind: Option<Vec3>,
}

impl SimpleEmitter {
    fn update(&mut self, dt: f32) {
        // Simulate existing particles.
        for p in &mut self.particles {
            p.life += dt;
            p.roll += p.roll_delta * dt;
            p.pos += p.vel * dt;
        }
        self.particles.retain(|p| p.life < p.lifetime);
        if !self.emit || self.rate <= 0.0 {
            return;
        }
        self.rate_accum += self.rate * dt;
        let mut to_emit = self.rate_accum.floor() as i32;
        self.rate_accum -= to_emit as f32;
        to_emit = to_emit.min(64);
        for _ in 0..to_emit {
            let spread = self.spread_speed;
            let mut vel = self.forward * self.speed
                + self.left * self.rng.range(-spread, spread)
                + self.up * self.rng.range(-spread, spread);
            if let Some(wind) = self.wind {
                vel += wind;
            }
            let roll = self.rng.range(0.0, 360.0).to_radians();
            let roll_delta = self
                .rng
                .range(-self.roll_speed, self.roll_speed)
                .to_radians();
            self.particles.push(SimpleParticle {
                pos: self.origin,
                vel,
                life: 0.0,
                lifetime: self.lifetime,
                roll,
                roll_delta,
                start_size: self.start_size,
                end_size: self.end_size,
            });
        }
        if self.particles.len() > 2048 {
            let excess = self.particles.len() - 2048;
            self.particles.drain(0..excess);
        }
    }

    fn collect_draws(&self, out: &mut Vec<SpriteCardInstance>) {
        for p in &self.particles {
            let life_t = if p.lifetime > 0.0 {
                (p.life / p.lifetime).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let alpha = self.render_amt * (life_t * std::f32::consts::PI).sin();
            if alpha <= 0.001 {
                continue;
            }
            let size = p.start_size + (p.end_size - p.start_size) * life_t;
            if size <= 0.0 {
                continue;
            }
            out.push(SpriteCardInstance {
                material: self.material,
                pos: p.pos.to_array(),
                size,
                rotation: p.roll,
                color: self.color,
                alpha: alpha.clamp(0.0, 1.0),
                uv: SpriteCardInstance::full_uv(),
                blend0: 0.0,
                blend1: 0.0,
                orientation_type: 0,
            });
        }
    }
}

struct SparkParticle {
    pos: Vec3,
    vel: Vec3,
    life: f32,
    lifetime: f32,
    size: f32,
}

struct SparkEmitter {
    origin: Vec3,
    dir: Vec3,
    magnitude: i32,
    trail_length: i32,
    max_delay: f32,
    active: bool,
    timer: f32,
    emit_timer: f32,
    material: u32,
    particles: Vec<SparkParticle>,
    rng: Rng,
}

impl SparkEmitter {
    fn update(&mut self, dt: f32) {
        for p in &mut self.particles {
            p.life += dt;
            p.vel.z -= 800.0 * dt;
            p.pos += p.vel * dt;
        }
        self.particles.retain(|p| p.life < p.lifetime);
        if !self.active {
            return;
        }
        self.timer -= dt;
        self.emit_timer -= dt;
        if self.timer <= 0.0 {
            self.emit_burst();
            self.timer = 0.1 + self.rng.next_f32() * self.max_delay;
        }
        if self.particles.len() > 512 {
            let excess = self.particles.len() - 512;
            self.particles.drain(0..excess);
        }
    }

    fn emit_burst(&mut self) {
        let mag = self.magnitude.max(1) as f32;
        let count = ((mag * mag * self.rng.range(2.0, 4.0)) as i32).clamp(1, 64);
        for _ in 0..count {
            let spread_ofs = self.rng.range(0.0, 2.0);
            let spread = 0.45 * spread_ofs;
            let mut dir = self.dir
                + Vec3::new(
                    self.rng.range(-spread, spread),
                    self.rng.range(-spread, spread),
                    self.rng.range(-spread, spread),
                );
            if dir.length_squared() < 1e-8 {
                dir = Vec3::Z;
            }
            let dir = dir.normalize();
            let speed = self.rng.range(160.0, 420.0) * (2.0 - spread_ofs * 0.5).max(0.5);
            let lifetime = (mag * self.rng.range(0.6, 1.3)).max(0.1);
            // Bright little streaks: longer trail values draw slightly larger.
            let size = 1.0 + self.rng.range(0.0, 0.5) + self.trail_length as f32 * 0.35;
            self.particles.push(SparkParticle {
                pos: self.origin,
                vel: dir * speed,
                life: 0.0,
                lifetime,
                size,
            });
        }
    }

    fn collect_draws(&self, out: &mut Vec<SpriteCardInstance>) {
        for p in &self.particles {
            let life_t = (p.life / p.lifetime).clamp(0.0, 1.0);
            let alpha = (1.0 - life_t).powf(0.7);
            if alpha <= 0.01 {
                continue;
            }
            out.push(SpriteCardInstance {
                material: self.material,
                pos: p.pos.to_array(),
                size: p.size * (1.0 - 0.6 * life_t),
                rotation: 0.0,
                color: [1.0, 0.95, 0.8],
                alpha: alpha.clamp(0.0, 1.0),
                uv: SpriteCardInstance::full_uv(),
                blend0: 0.0,
                blend1: 0.0,
                orientation_type: 0,
            });
        }
    }
}

struct SpriteEntity {
    material: u32,
    origin: Vec3,
    color: [f32; 3],
    alpha: f32,
    scale: f32,
    render_mode: i32,
    half_extent: f32,
    visible: bool,
    /// Per-frame UV transforms `[scale_u, scale_v, bias_u, bias_v]` for
    /// `.spr` atlas animation (empty/single = static frame).
    frame_rects: Vec<[f32; 4]>,
    framerate: f32,
    start_frame: i32,
}

impl SpriteEntity {
    fn collect_draws(&self, sim_time: f32, camera_eye: Vec3, out: &mut Vec<SpriteCardInstance>) {
        if !self.visible || self.render_mode == 10 || self.alpha <= 0.0 || self.material == u32::MAX
        {
            return;
        }
        let mut dist_alpha = 1.0f32;
        let mut dist_scale = 1.0f32;
        if self.render_mode == 3 || self.render_mode == 9 {
            let dist = (camera_eye - self.origin).length().max(1.0);
            dist_alpha = (1200.0f32 * 1200.0 / (dist * dist)).clamp(0.0, 1.0);
            if self.render_mode != 9 {
                dist_scale = dist / 200.0;
            }
        }
        let scale = self.scale * dist_scale;
        let size = self.half_extent * scale;
        let alpha = self.alpha * dist_alpha;
        if scale <= 0.0 || size <= 0.0 || alpha <= 0.001 {
            return;
        }
        let mut uv = SpriteCardInstance::full_uv();
        let mut blend0 = 0.0f32;
        if self.frame_rects.len() > 1 && self.framerate.is_finite() && self.framerate > 0.0 {
            let count = self.frame_rects.len();
            let t = sim_time.max(0.0) * self.framerate + self.start_frame as f32;
            let base = t.floor();
            let frac = t - base;
            let current = (base as i64).rem_euclid(count as i64) as usize;
            let next = (current + 1) % count;
            uv[0] = self.frame_rects[current];
            uv[1] = self.frame_rects[next];
            blend0 = frac;
        } else if let Some(rect) = self.frame_rects.first() {
            uv[0] = *rect;
        }
        out.push(SpriteCardInstance {
            material: self.material,
            pos: self.origin.to_array(),
            size,
            rotation: 0.0,
            color: self.color,
            alpha: alpha.clamp(0.0, 1.0),
            uv,
            blend0,
            blend1: 0.0,
            orientation_type: 0,
        });
    }
}

// ---------------------------------------------------------------------------
// Entity field helpers
// ---------------------------------------------------------------------------

fn fx_seed(entity_index: u64, salt: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in salt.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^ entity_index.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn parse_i32(raw: Option<&str>, default: i32) -> i32 {
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .map(|v| v as i32)
        .unwrap_or(default)
}

fn parse_f32(raw: Option<&str>, default: f32) -> f32 {
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn parse_vec3(raw: Option<&str>) -> Option<Vec3> {
    let raw = raw?;
    let values: Vec<f32> = raw
        .split_whitespace()
        .filter_map(|part| part.trim().parse::<f32>().ok())
        .collect();
    if values.len() < 3 {
        return None;
    }
    Some(Vec3::new(values[0], values[1], values[2]))
}

fn parse_color(raw: Option<&str>, default: [f32; 3]) -> [f32; 3] {
    match parse_vec3(raw) {
        Some(v) => [
            (v.x / 255.0).clamp(0.0, 1.0),
            (v.y / 255.0).clamp(0.0, 1.0),
            (v.z / 255.0).clamp(0.0, 1.0),
        ],
        None => default,
    }
}

/// Source `AngleVectors` forward/left/up basis from `pitch yaw roll` degrees.
fn angle_vectors(angles: [f32; 3]) -> (Vec3, Vec3, Vec3) {
    let (sp, cp) = angles[0].to_radians().sin_cos();
    let (sy, cy) = angles[1].to_radians().sin_cos();
    let (sr, cr) = angles[2].to_radians().sin_cos();
    let forward = Vec3::new(cp * cy, cp * sy, -sp);
    let up = Vec3::new(cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp);
    let left = up.cross(forward).normalize_or_zero();
    (forward, left, up)
}

fn entity_axes(ent: &EntityEntry) -> (Vec3, Vec3, Vec3, Vec3) {
    let origin = parse_vec3(ent.get_str("origin")).unwrap_or(Vec3::ZERO);
    let angles = ent.angles().unwrap_or([0.0; 3]);
    let (forward, left, up) = angle_vectors(angles);
    (origin, forward, left, up)
}

fn entity_transform(ent: &EntityEntry) -> Mat4 {
    let origin = parse_vec3(ent.get_str("origin")).unwrap_or(Vec3::ZERO);
    let angles = ent.angles().unwrap_or([0.0; 3]);
    let (forward, left, up) = angle_vectors(angles);
    Mat4::from_cols(
        forward.extend(0.0),
        left.extend(0.0),
        up.extend(0.0),
        origin.extend(1.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angle_vectors_axes() {
        let (f, l, u) = angle_vectors([0.0, 0.0, 0.0]);
        assert!((f - Vec3::X).length() < 1e-5);
        assert!((l - Vec3::Y).length() < 1e-5);
        assert!((u - Vec3::Z).length() < 1e-5);
        let (f, l, u) = angle_vectors([0.0, 90.0, 0.0]);
        assert!((f - Vec3::Y).length() < 1e-5);
        assert!((l + Vec3::X).length() < 1e-5);
        assert!((u - Vec3::Z).length() < 1e-5);
    }

    #[test]
    fn entity_color_and_vec_parsing() {
        assert_eq!(
            parse_color(Some("255 128 0"), [1.0; 3]),
            [1.0, 128.0 / 255.0, 0.0]
        );
        assert_eq!(parse_color(None, [1.0; 3]), [1.0; 3]);
        assert_eq!(
            parse_vec3(Some("1.5 -2 3")),
            Some(Vec3::new(1.5, -2.0, 3.0))
        );
    }

    #[test]
    fn simple_steam_emitter_simulates_and_fades() {
        let mut emitter = SimpleEmitter {
            origin: Vec3::new(10.0, 20.0, 30.0),
            forward: Vec3::X,
            left: Vec3::Y,
            up: Vec3::Z,
            material: 0,
            rate: 26.0,
            rate_accum: 0.0,
            speed: 120.0,
            spread_speed: 15.0,
            start_size: 10.0,
            end_size: 25.0,
            roll_speed: 8.0,
            lifetime: 80.0 / 120.0,
            render_amt: 0.8,
            color: [0.5, 0.5, 0.5],
            emit: true,
            particles: Vec::new(),
            rng: Rng::new(7),
            wind: None,
        };
        for _ in 0..60 {
            emitter.update(1.0 / 60.0);
        }
        assert!(emitter.particles.len() >= 15, "steam emits continuously");
        assert!(
            emitter
                .particles
                .iter()
                .all(|p| p.pos.x >= 10.0 && (p.pos - emitter.origin).length() < 200.0)
        );
        let mut draws = Vec::new();
        emitter.collect_draws(&mut draws);
        assert!(!draws.is_empty());
        assert!(
            draws
                .iter()
                .all(|d| d.material == 0 && d.alpha > 0.0 && d.size >= 10.0)
        );
        // Emission off: particles die out.
        emitter.emit = false;
        for _ in 0..120 {
            emitter.update(1.0 / 60.0);
        }
        assert!(emitter.particles.is_empty());
    }

    #[test]
    fn sprite_glow_distance_alpha_and_scale() {
        let make = |render_mode| SpriteEntity {
            material: 0,
            origin: Vec3::ZERO,
            color: [1.0, 1.0, 1.0],
            alpha: 1.0,
            scale: 1.0,
            render_mode,
            half_extent: 50.0,
            visible: true,
            frame_rects: Vec::new(),
            framerate: 10.0,
            start_frame: 0,
        };
        // WorldGlow (9): distance alpha only, scale unchanged.
        let world_glow = make(9);
        let mut draws = Vec::new();
        world_glow.collect_draws(0.0, Vec3::new(2400.0, 0.0, 0.0), &mut draws);
        assert_eq!(draws.len(), 1);
        assert!((draws[0].alpha - 0.25).abs() < 1e-4);
        assert!((draws[0].size - 50.0).abs() < 1e-4);
        // Glow (3): distance alpha and scale grows with distance.
        let glow = make(3);
        draws.clear();
        glow.collect_draws(0.0, Vec3::new(2400.0, 0.0, 0.0), &mut draws);
        assert_eq!(draws.len(), 1);
        assert!((draws[0].alpha - 0.25).abs() < 1e-4);
        assert!((draws[0].size - 50.0 * 12.0).abs() < 1e-2);
        // Normal sprite ignores distance, hidden stays hidden.
        let normal = make(0);
        draws.clear();
        normal.collect_draws(0.0, Vec3::new(5000.0, 0.0, 0.0), &mut draws);
        assert_eq!(draws.len(), 1);
        assert!((draws[0].alpha - 1.0).abs() < 1e-6);
        assert!((draws[0].size - 50.0).abs() < 1e-6);
        let mut hidden = make(0);
        hidden.visible = false;
        draws.clear();
        hidden.collect_draws(0.0, Vec3::ZERO, &mut draws);
        assert!(draws.is_empty());
    }

    #[test]
    fn sprite_sheet_frames_advance_and_wrap_with_framerate() {
        let entity = SpriteEntity {
            material: 0,
            origin: Vec3::ZERO,
            color: [1.0, 1.0, 1.0],
            alpha: 1.0,
            scale: 1.0,
            render_mode: 0,
            half_extent: 32.0,
            visible: true,
            frame_rects: vec![
                [0.5, 1.0, 0.0, 0.0],
                [0.5, 1.0, 0.5, 0.0],
                [0.5, 1.0, 0.0, 0.0],
            ],
            framerate: 10.0,
            start_frame: 0,
        };
        let mut draws = Vec::new();
        entity.collect_draws(0.0, Vec3::ZERO, &mut draws);
        assert_eq!(draws[0].uv[0], [0.5, 1.0, 0.0, 0.0]);
        assert_eq!(draws[0].uv[1], [0.5, 1.0, 0.5, 0.0]);
        assert!(draws[0].blend0.abs() < 1e-6);
        draws.clear();
        entity.collect_draws(0.15, Vec3::ZERO, &mut draws);
        assert_eq!(draws[0].uv[0], [0.5, 1.0, 0.5, 0.0]);
        assert_eq!(draws[0].uv[1], [0.5, 1.0, 0.0, 0.0]);
        assert!((draws[0].blend0 - 0.5).abs() < 1e-4);
        draws.clear();
        entity.collect_draws(0.25, Vec3::ZERO, &mut draws);
        assert_eq!(draws[0].uv[0], [0.5, 1.0, 0.0, 0.0], "wraps to frame 0");
    }

    #[test]
    fn vmt_sprite_card_params_and_additive_overrides() {
        let card = VmtMaterial::parse(
            "\"SpriteCard\" { \"$basetexture\" \"particle/fire\" \"$dualsequence\" \"1\" \
             \"$sequence_blend_mode\" \"2\" \"$maxlumframeblend2\" \"1\" \"$addbasetexture2\" \"1.5\" \
             \"$color2\" \"[0.5 0.25 1]\" }",
        )
        .unwrap();
        let p = sprite_params_from_vmt(Some(&card), None);
        assert!(p.dual_sequence);
        assert_eq!(p.sequence_blend_mode, 2);
        assert!(p.max_lum_blend2);
        assert!((p.add_base_texture2 - 1.5).abs() < 1e-5);
        assert!(p.additive, "addbasetexture2 implies additive path");
        assert_eq!(p.color_mul, [0.5, 0.25, 1.0]);
        assert!(p.blend_frames);

        let sprite = VmtMaterial::parse(
            "\"Sprite\" { \"$basetexture\" \"sprites/light_glow03\" \"$nofog\" \"1\" }",
        )
        .unwrap();
        let p = sprite_params_from_vmt(Some(&sprite), Some(true));
        assert!(p.additive);
        assert!(!p.blend_frames);
        assert!(p.nofog);
    }

    fn runtime_test_fx() -> WorldFx {
        let tex = |name: &str| TextureData {
            name: name.to_string(),
            width: 1,
            height: 1,
            rgba8: vec![255, 255, 255, 255],
            mips: Vec::new(),
        };
        let material = |name: &str| SpriteCardMaterial {
            name: name.to_string(),
            texture: tex(name),
            params: SpriteCardParams {
                blend_frames: false,
                ..Default::default()
            },
        };
        let mut fx = WorldFx::empty();
        fx.materials = vec![
            material("flash"),
            material("smoke"),
            material("fire"),
            material("spark"),
        ];
        fx.runtime_materials = RuntimeFxMaterials {
            flash: 0,
            smoke: 1,
            fire: 2,
            spark: 3,
        };
        fx.particles_enabled = true;
        fx.sprites_enabled = true;
        fx
    }

    fn grenade(kind: ProjectileKind, pos: Vec3, vel: Vec3) -> Grenade {
        Grenade {
            kind,
            position: pos,
            velocity: vel,
            fuse_remaining: 2.0,
            blast_radius: 250.0,
            blast_damage: 100.0,
            direct_damage: 0.0,
            weapon: WeaponId::Rpg,
            bounces: 0,
            guided: false,
            age: 0.0,
        }
    }

    #[test]
    fn combat_impact_events_spawn_bounded_decals_with_kind_blend_and_lifetime() {
        let mut fx = WorldFx::empty();
        for weapon in [
            WeaponId::Pistol,
            WeaponId::Mag357,
            WeaponId::Smg1,
            WeaponId::Ar2,
            WeaponId::Shotgun,
            WeaponId::Crossbow,
        ] {
            let before = fx.decal_count();
            fx.spawn_impact_decal(
                weapon,
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::X,
                SurfaceKind::Brush,
            );
            assert_eq!(fx.decal_count(), before + 1, "{weapon:?} spawns a decal");
        }
        let before_crowbar = fx.decal_count();
        fx.spawn_impact_decal(
            WeaponId::Crowbar,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::X,
            SurfaceKind::Brush,
        );
        assert_eq!(
            fx.decal_count(),
            before_crowbar,
            "melee leaves no bullet hole"
        );

        let mut scene = RenderScene::default();
        fx.sync_decals(&mut scene);
        assert_eq!(scene.impact_decals.len(), before_crowbar);
        assert!(
            scene
                .impact_decals
                .iter()
                .any(|d| d.kind == ImpactDecalKind::Energy && d.blend == ImpactDecalBlend::Alpha)
        );
        assert!(
            scene
                .impact_decals
                .iter()
                .any(|d| d.kind == ImpactDecalKind::Crossbow)
        );
        assert!(scene.impact_decals.iter().all(|d| d.alpha > 0.8));

        // Pool is bounded: flooding keeps the newest MAX_IMPACT_DECALS.
        for i in 0..(MAX_IMPACT_DECALS * 3) {
            fx.spawn_impact_decal(
                WeaponId::Pistol,
                Vec3::new(i as f32, 1.0, 2.0),
                Vec3::Z,
                SurfaceKind::Brush,
            );
        }
        assert_eq!(fx.decal_count(), MAX_IMPACT_DECALS);
        fx.sync_decals(&mut scene);
        assert_eq!(scene.impact_decals.len(), MAX_IMPACT_DECALS);
        assert_eq!(
            scene.impact_decals.last().unwrap().position[0] as usize,
            MAX_IMPACT_DECALS * 3 - 1
        );

        // Lifetime expiry clears both the pool and the scene mirror.
        for _ in 0..500 {
            fx.advance_sim(0.1);
        }
        assert_eq!(fx.decal_count(), 0, "decals expire after lifetime");
        fx.sync_decals(&mut scene);
        assert!(scene.impact_decals.is_empty());
    }

    #[test]
    fn projectile_trails_and_explosions_emit_deterministic_bounded_sprite_draws() {
        let mut fx = runtime_test_fx();
        let projectiles = [
            grenade(
                ProjectileKind::Rocket,
                Vec3::new(100.0, 0.0, 50.0),
                Vec3::new(900.0, 0.0, 0.0),
            ),
            grenade(
                ProjectileKind::SmgGrenade,
                Vec3::new(20.0, 10.0, 30.0),
                Vec3::new(400.0, 50.0, 0.0),
            ),
            grenade(
                ProjectileKind::FragGrenade,
                Vec3::new(-30.0, 4.0, 20.0),
                Vec3::new(250.0, 0.0, 100.0),
            ),
            grenade(
                ProjectileKind::EnergyOrb,
                Vec3::new(10.0, -20.0, 60.0),
                Vec3::new(700.0, 0.0, 0.0),
            ),
        ];
        for _ in 0..4 {
            fx.emit_projectile_trails(&projectiles);
        }
        assert!(
            fx.runtime_particle_count() > 0,
            "projectile trails emit particles"
        );
        let before = fx.runtime_particle_count();
        fx.handle_combat_events(&[
            CombatEvent::Impact {
                weapon: WeaponId::Pistol,
                secondary: false,
                point: Vec3::new(10.0, 0.0, 5.0),
                normal: Vec3::Z,
                surface: SurfaceKind::Brush,
                distance: 100.0,
            },
            CombatEvent::GrenadeExploded {
                position: Vec3::new(50.0, 0.0, 10.0),
                radius: 260.0,
                targets_hit: 1,
                total_damage: 50.0,
                kind: ProjectileKind::Rocket,
            },
            CombatEvent::GrenadeExploded {
                position: Vec3::new(80.0, 0.0, 10.0),
                radius: 180.0,
                targets_hit: 0,
                total_damage: 0.0,
                kind: ProjectileKind::EnergyOrb,
            },
        ]);
        assert!(
            fx.runtime_particle_count() > before + 30,
            "explosion bursts add flash/fire/smoke/sparks: {} -> {}",
            before,
            fx.runtime_particle_count()
        );
        assert_eq!(fx.decal_count(), 1, "pistol impact added a decal");
        let material_count = fx.materials.len();
        let draws = fx.collect_draws(Vec3::ZERO);
        assert!(!draws.is_empty());
        assert!(
            draws.iter().all(|d| (d.material as usize) < material_count),
            "runtime draws reference valid sprite-card materials"
        );

        // Determinism: replaying the same sequence with a fresh WorldFx
        // produces the same first draw tuple.
        let mut replay = runtime_test_fx();
        for _ in 0..4 {
            replay.emit_projectile_trails(&projectiles);
        }
        replay.handle_combat_events(&[
            CombatEvent::Impact {
                weapon: WeaponId::Pistol,
                secondary: false,
                point: Vec3::new(10.0, 0.0, 5.0),
                normal: Vec3::Z,
                surface: SurfaceKind::Brush,
                distance: 100.0,
            },
            CombatEvent::GrenadeExploded {
                position: Vec3::new(50.0, 0.0, 10.0),
                radius: 260.0,
                targets_hit: 1,
                total_damage: 50.0,
                kind: ProjectileKind::Rocket,
            },
            CombatEvent::GrenadeExploded {
                position: Vec3::new(80.0, 0.0, 10.0),
                radius: 180.0,
                targets_hit: 0,
                total_damage: 0.0,
                kind: ProjectileKind::EnergyOrb,
            },
        ]);
        let replay_draws = replay.collect_draws(Vec3::ZERO);
        let f = |d: &SpriteCardInstance| (d.pos, d.size, d.color, d.alpha, d.material);
        assert_eq!(f(&draws[0]), f(&replay_draws[0]), "deterministic FX draws");

        // Bounded pool + effects die out after their lifetimes.
        for _ in 0..200 {
            fx.spawn_explosion(Vec3::ZERO, 250.0, ProjectileKind::FragGrenade);
        }
        assert!(
            fx.runtime_particle_count() <= MAX_RUNTIME_PARTICLES,
            "runtime particle pool stays bounded ({} <= {})",
            fx.runtime_particle_count(),
            MAX_RUNTIME_PARTICLES
        );
        for _ in 0..500 {
            fx.advance_sim(0.1);
        }
        assert_eq!(fx.runtime_particle_count(), 0, "effects expire");
    }

    /// HL2_DIR-gated: shipped content resolves the four runtime combat FX
    /// materials and produces valid sprite-card draws for impacts/explosions.
    #[test]
    fn hl2_trainstation_runtime_combat_fx_materials_resolve() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping runtime combat FX content probe");
            return;
        };
        let path = crate::resolve_map(Some(&root), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves");
        let bytes = std::fs::read(&path).expect("read map");
        let db = AssetDb::open(&root).expect("open content db");
        let mut fx = WorldFx::load(Some(&db), &bytes, false, false, false);
        assert_ne!(
            fx.runtime_materials.flash,
            u32::MAX,
            "flash material resolved"
        );
        assert_ne!(
            fx.runtime_materials.smoke,
            u32::MAX,
            "smoke material resolved"
        );
        assert_ne!(
            fx.runtime_materials.fire,
            u32::MAX,
            "fire material resolved"
        );
        assert_ne!(
            fx.runtime_materials.spark,
            u32::MAX,
            "spark material resolved"
        );
        fx.handle_combat_events(&[
            CombatEvent::Impact {
                weapon: WeaponId::Ar2,
                secondary: false,
                point: Vec3::new(0.0, 0.0, 0.0),
                normal: Vec3::Z,
                surface: SurfaceKind::Brush,
                distance: 10.0,
            },
            CombatEvent::GrenadeExploded {
                position: Vec3::new(30.0, 0.0, 0.0),
                radius: 250.0,
                targets_hit: 0,
                total_damage: 0.0,
                kind: ProjectileKind::FragGrenade,
            },
        ]);
        let material_count = fx.materials.len();
        let runtime_materials = fx.runtime_materials;
        let draws = fx.collect_draws(Vec3::ZERO);
        assert!(!draws.is_empty(), "explosion/impact produce sprite draws");
        assert!(draws.iter().all(|d| (d.material as usize) < material_count));
        assert!(runtime_materials.flash != runtime_materials.smoke);
    }

    #[test]
    fn explosive_ignition_and_burning_emit_deterministic_bounded_fx() {
        let mut fx = runtime_test_fx();
        fx.spawn_ignite_burst(Vec3::new(10.0, 2.0, 20.0));
        assert!(
            fx.runtime_particle_count() > 0,
            "ignition emits fire/smoke/sparks"
        );
        let after_ignite = fx.runtime_particle_count();
        for _ in 0..6 {
            fx.emit_burning_props(&[Vec3::new(10.0, 2.0, 20.0)]);
        }
        assert!(
            fx.runtime_particle_count() > after_ignite,
            "burning emits continuous particles"
        );
        let material_count = fx.materials.len();
        let draws = fx.collect_draws(Vec3::ZERO);
        assert!(!draws.is_empty());
        assert!(draws.iter().all(|d| (d.material as usize) < material_count));

        // Determinism: identical calls with a fresh WorldFx match first draw.
        let mut replay = runtime_test_fx();
        replay.spawn_ignite_burst(Vec3::new(10.0, 2.0, 20.0));
        for _ in 0..6 {
            replay.emit_burning_props(&[Vec3::new(10.0, 2.0, 20.0)]);
        }
        let replay_draws = replay.collect_draws(Vec3::ZERO);
        let key = |d: &SpriteCardInstance| (d.pos, d.size, d.color, d.alpha, d.material);
        assert_eq!(key(&draws[0]), key(&replay_draws[0]));

        // Bounded pool + lifetime cleanup.
        for _ in 0..400 {
            fx.emit_burning_props(&[Vec3::ZERO, Vec3::new(50.0, 0.0, 0.0)]);
        }
        assert!(fx.runtime_particle_count() <= MAX_RUNTIME_PARTICLES);
        for _ in 0..500 {
            fx.advance_sim(0.1);
        }
        assert_eq!(fx.runtime_particle_count(), 0);
    }

    #[test]
    fn hl2_shipped_impact_decal_atlas_resolves_and_drives_runtime_decals() {
        use std::collections::HashSet;
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping real impact decal atlas probe");
            return;
        };
        let path = crate::resolve_map(Some(&root), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves");
        let bytes = std::fs::read(&path).expect("read map");
        let db = AssetDb::open(&root).expect("open content db");
        let mut fx = WorldFx::load(Some(&db), &bytes, false, false, false);
        let atlas = fx
            .decal_atlas()
            .expect("shipped HL2 decal VMT/VTF atlas resolves")
            .clone();
        assert!(atlas.texture.width > 0 && atlas.texture.height > 0);
        assert_eq!(
            atlas.texture.rgba8.len(),
            (atlas.texture.width * atlas.texture.height * 4) as usize
        );
        assert_ne!(atlas.revision, 0);
        // Real shipped alpha masks: bullet-hole VTFs must carry varying alpha.
        let alpha_values: HashSet<u8> = atlas
            .texture
            .rgba8
            .chunks_exact(4)
            .map(|px| px[3])
            .collect();
        assert!(
            alpha_values.len() > 2,
            "shipped decal atlas should preserve real VTF alpha, got {} values",
            alpha_values.len()
        );
        // Bullet/SMG/shotgun/crossbow -> concrete shot1..5; AR2 -> smscorch; scorch.
        for kind in [
            ImpactDecalKind::Bullet,
            ImpactDecalKind::Shotgun,
            ImpactDecalKind::Crossbow,
        ] {
            let i = kind.index();
            assert_eq!(atlas.uv_rects[i].len(), 5);
            assert_eq!(atlas.sources[i].len(), 5);
            assert!(
                atlas.sources[i]
                    .iter()
                    .all(|s| s.contains("materials/decals/concrete/shot")),
                "{kind:?} sources: {:?}",
                atlas.sources[i]
            );
            assert!(
                atlas.blends[i]
                    .iter()
                    .all(|b| *b == ImpactDecalBlend::Modulate)
            );
            assert!(
                atlas.world_sizes[i]
                    .iter()
                    .all(|s| (s[0] - 6.4).abs() < 0.05 && (s[1] - 6.4).abs() < 0.05)
            );
        }
        let energy = ImpactDecalKind::Energy.index();
        assert_eq!(atlas.uv_rects[energy].len(), 3);
        assert!(
            atlas.sources[energy]
                .iter()
                .all(|s| s.contains("materials/decals/smscorch"))
        );
        assert!(
            atlas.blends[energy]
                .iter()
                .all(|b| *b == ImpactDecalBlend::Alpha)
        );
        let scorch = ImpactDecalKind::Scorch.index();
        assert_eq!(atlas.uv_rects[scorch].len(), 3);
        assert!(
            atlas.sources[scorch]
                .iter()
                .all(|s| s.contains("materials/decals/scorch"))
        );
        for rects in &atlas.uv_rects {
            for rect in rects {
                assert!(rect[0] >= 0.0 && rect[1] >= 0.0);
                assert!(rect[2] > rect[0] && rect[3] > rect[1]);
                assert!(rect[2] <= 1.0 && rect[3] <= 1.0);
            }
        }

        // Runtime events choose real variants/blends/scales and mirror atlas.
        fx.handle_combat_events(&[
            CombatEvent::Impact {
                weapon: WeaponId::Pistol,
                secondary: false,
                point: Vec3::new(10.0, 0.0, 2.0),
                normal: Vec3::X,
                surface: SurfaceKind::Brush,
                distance: 50.0,
            },
            CombatEvent::Impact {
                weapon: WeaponId::Smg1,
                secondary: false,
                point: Vec3::new(10.0, 5.0, 2.0),
                normal: Vec3::X,
                surface: SurfaceKind::Brush,
                distance: 50.0,
            },
            CombatEvent::Impact {
                weapon: WeaponId::Shotgun,
                secondary: false,
                point: Vec3::new(10.0, 10.0, 2.0),
                normal: Vec3::X,
                surface: SurfaceKind::Brush,
                distance: 50.0,
            },
            CombatEvent::Impact {
                weapon: WeaponId::Crossbow,
                secondary: false,
                point: Vec3::new(10.0, 15.0, 2.0),
                normal: Vec3::X,
                surface: SurfaceKind::Brush,
                distance: 50.0,
            },
            CombatEvent::Impact {
                weapon: WeaponId::Ar2,
                secondary: false,
                point: Vec3::new(10.0, 20.0, 2.0),
                normal: Vec3::X,
                surface: SurfaceKind::Brush,
                distance: 50.0,
            },
        ]);
        let mut scene = RenderScene::default();
        fx.sync_decals(&mut scene);
        assert_eq!(scene.impact_decals.len(), 5);
        assert_eq!(
            scene.impact_decal_atlas.as_ref().map(|a| a.revision),
            Some(atlas.revision)
        );
        assert!(scene.impact_decals.iter().any(|d| {
            d.kind == ImpactDecalKind::Bullet
                && d.blend == ImpactDecalBlend::Modulate
                && (d.size - 3.2).abs() < 0.05
                && (d.variant as usize) < 5
        }));
        assert!(scene.impact_decals.iter().any(|d| {
            d.kind == ImpactDecalKind::Energy
                && d.blend == ImpactDecalBlend::Alpha
                && (d.variant as usize) < 3
                && (d.size - 4.0).abs() < 0.05
        }));
        // Second sync doesn't re-clone/replace the atlas.
        let rev_before = scene.impact_decal_atlas.as_ref().unwrap().revision;
        fx.sync_decals(&mut scene);
        assert_eq!(
            scene.impact_decal_atlas.as_ref().unwrap().revision,
            rev_before
        );
    }
}
