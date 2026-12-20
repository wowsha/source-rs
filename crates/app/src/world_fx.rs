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

use std::collections::HashMap;
use std::sync::Arc;

use asset_bsp::{BspFile, EntityEntry};
use asset_vmt::VmtMaterial;
use engine_assets::AssetDb;
use engine_core::scene::TextureData;
use engine_particles::{
    ControlPoints, ParticleDatabase, ParticleSystemDef, ParticleSystemInstance, Sheet,
    SpriteCardInstance, SystemResources, parse_particles_manifest,
};
use engine_render::particles::{SpriteCardMaterial, SpriteCardMaterialSet, SpriteCardParams};
use glam::{Mat4, Vec3};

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
        }
    }

    #[cfg(test)]
    pub fn stats(&self) -> FxStats {
        self.stats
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
        &self.draws
    }

    /// Collect this frame's draws and return the material + draw slices for
    /// the renderer's [`engine_render::particles::ParticleFrame`].
    pub fn frame(&mut self, camera_eye: Vec3) -> (&[SpriteCardMaterial], &[SpriteCardInstance]) {
        self.collect_draws(camera_eye);
        (&self.materials, &self.draws)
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
                    let mut rng = Rng::new(fx_seed(ent_idx as u64, "spark"));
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
    state: u32,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let mut s = (seed as u32) ^ ((seed >> 32) as u32).rotate_left(7);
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
    fn range(&mut self, min: f32, max: f32) -> f32 {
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
}
