//! `source-rs` viewer binary (M4b: walk mode over real textures).
//!
//! Modes share one map loader and one set of spawn constructors:
//! - windowed (default): winit walk viewer over a wgpu surface
//!   (`engine_render::WindowRenderer`), simulating `engine_player` at a
//!   fixed 120 Hz against the `engine_world` brush collision world;
//! - `--fly`: the M1 free-fly camera (no collision); in a window, F3
//!   toggles walk <-> fly at runtime without restarting or resetting pose;
//! - `--screenshot <out.ppm>`: headless render through
//!   `engine_render::Renderer::render_rgba`, written as a binary PPM,
//!   using the same player spawn/eye as walk mode (or the fly camera
//!   with `--fly`).
//!
//! Conventions (`docs/WORLD.md` §1, `docs/PLAYER.md` §4-§6): Hammer units,
//! Z-up, +X forward/east, +Y left/north. `info_player_start` origins and
//! `PlayerController` positions are *feet* origins. Source entity/CLI
//! angles are `pitch yaw` with positive pitch looking *down*; the fly
//! camera stores pitch positive-up internally and converts once at that
//! boundary, while `PlayerController` keeps the Source convention.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use asset_bsp::BspFile;
use clap::Parser;
use engine_assets::AssetDb;
use engine_core::collision::{CollisionQuery, Hull};
use engine_core::scene::{
    BumpParams, Camera, CubemapData, CubemapSample, DetailParams, EnvmapParams, FogMode, FogParams,
    MeshChunk, PhongParams, RefractParams, RenderScene, SelfIllumParams, SurfaceKind, TextureData,
    TonemapDesc, WaterParams,
};
use engine_player::{MoveInput, PlayerController};
use engine_render::{FrameStats, Renderer, WindowRenderer};
#[cfg(test)]
use engine_world::ChunkCull;
use engine_world::collision::CollisionSource;
use engine_world::{CollisionWorld, CullFrameStats, SceneCull};
use glam::Vec3;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

mod audio;
mod campaign;
mod census;
mod combat;
mod decal_assets;
mod environment;
mod gameplay;
mod interact;
mod lighting_runtime;
mod loading;
mod npc_skinned;
mod physics;
mod postfx;
mod prop_detail;
mod story;
mod ui_host;
mod ui_skin;
mod vehicle;
mod viewmodel;
mod world_fx;

/// Free-fly speed in Hammer units/second (before the 3x Shift multiplier).
const FLY_SPEED_UNITS_PER_SEC: f32 = 500.0;
/// Mouse sensitivity, degrees per raw count: Source defaults
/// `sensitivity 3.0` x `m_yaw/m_pitch 0.022` (`docs/PLAYER.md` §6).
const MOUSE_DEG_PER_COUNT: f32 = 3.0 * 0.022;
/// Pitch clamp, degrees (`cl_pitchup/cl_pitchdown` = 89 in Source).
const PITCH_LIMIT_DEG: f32 = 89.0;
/// Standing eye height above the feet origin (spawn origin), Hammer units.
const EYE_HEIGHT: f32 = 64.0;
/// Fixed walk-simulation step (`docs/PLAYER.md` §7: 120 Hz).
const STEP_DT: f32 = 1.0 / 120.0;
/// Maximum frame time fed into the fixed-step accumulator per render
/// frame (a stall clamps instead of teleporting / spiralling).
const MAX_ACCUMULATED_DT: f32 = 0.1;
/// Upward nudge applied when a spawn starts inside solid geometry.
const SPAWN_NUDGE_HEIGHT: f32 = 16.0;
/// How many [`SPAWN_NUDGE_HEIGHT`] nudges spawn resolution may try.
const MAX_SPAWN_NUDGES: u32 = 8;
/// Source feet-origin standing hull ((-16,-16,0)..(16,16,72)), for
/// `startsolid` probes against `CollisionWorld`.
const FEET_HULL_STANDING: Hull = Hull {
    mins: Vec3::new(-16.0, -16.0, 0.0),
    maxs: Vec3::new(16.0, 16.0, 72.0),
};

/// Ducked feet-origin hull matching `engine_player`'s ducked height.
const FEET_HULL_DUCKED: Hull = Hull {
    mins: Vec3::new(-16.0, -16.0, 0.0),
    maxs: Vec3::new(16.0, 16.0, 36.0),
};

#[derive(Debug, Parser)]
#[command(about = "Source 1 / HL2 map viewer (M4b walk + fly)", version)]
struct Args {
    /// HL2 install root (contains `hl2/`, `episodic/`, `ep2/`).
    /// Falls back to the `HL2_DIR` environment variable.
    #[arg(long, value_name = "DIR")]
    content: Option<PathBuf>,

    /// Map name (with or without `.bsp`) or path to a `.bsp` file. When
    /// omitted (or when `--menu` is passed) the main menu is shown over the
    /// shipped background maps instead.
    #[arg(long, value_name = "NAME_OR_PATH")]
    map: Option<String>,

    /// Start in the main menu even if `--map` is given.
    #[arg(long)]
    menu: bool,

    /// Window / screenshot width in pixels.
    #[arg(long, default_value_t = 1280)]
    width: u32,

    /// Window / screenshot height in pixels.
    #[arg(long, default_value_t = 720)]
    height: u32,

    /// Headless screenshot output (binary PPM). Without this, opens a window.
    #[arg(long, value_name = "OUT.ppm")]
    screenshot: Option<PathBuf>,

    /// Vertical field of view in degrees.
    #[arg(long, default_value_t = 90.0)]
    fov: f32,

    /// Lightmap overbright scale override (renderer default when unset).
    #[arg(long, value_name = "FACTOR")]
    lightmap_scale: Option<f32>,

    /// Lighting mode: `linear` (default), `gamma`, or `gamma-lm`.
    #[arg(long, value_name = "MODE")]
    lighting_mode: Option<String>,

    /// Exposure override (env_tonemap_controller value when unset).
    #[arg(long, value_name = "FACTOR")]
    exposure: Option<f32>,

    /// Fixed camera eye position `x,y,z` (Hammer units), for reproducible shots.
    /// In walk mode it seeds the player spawn: the feet origin is `eye - 64`
    /// so the resulting eye matches this position exactly in screenshots.
    #[arg(long, value_name = "X,Y,Z", value_parser = parse_vec3_arg)]
    position: Option<[f32; 3]>,

    /// Start in free-fly (no collision, WASD + Space/Ctrl, Shift fast)
    /// instead of the default walk mode. In the window, F3 toggles
    /// between walk and free-fly at runtime without restarting.
    #[arg(long)]
    fly: bool,

    /// Fixed camera angles `pitch,yaw` in degrees (Source convention:
    /// positive pitch looks down; yaw 0 = +X, yaw 90 = +Y).
    #[arg(long, value_name = "PITCH,YAW", value_parser = parse_pair_arg)]
    angles: Option<[f32; 2]>,

    /// Force the flat debug-colour look (M1): no material/texture
    /// resolution, every chunk's `texture` stays `None`.
    #[arg(long)]
    no_textures: bool,

    /// Disable the 2D skybox: clear `scene.sky` before rendering
    /// (faces are not resolved), for A/B screenshot comparison.
    #[arg(long)]
    no_sky: bool,

    /// Disable fog: clear `scene.fog` before rendering, for A/B
    /// screenshot comparison.
    #[arg(long)]
    no_fog: bool,

    /// Disable particle systems and legacy particle emitters
    /// (`info_particle_system`, `env_fire`, `env_steam`, `env_spark`, ...).
    #[arg(long)]
    no_particles: bool,

    /// Disable `env_sprite` / `env_glow` billboards.
    #[arg(long)]
    no_sprites: bool,

    /// Disable the first-person weapon viewmodel pass (A/B screenshots and
    /// tests).
    #[arg(long)]
    no_viewmodel: bool,

    /// Particle simulation time (seconds) to pre-roll deterministically in
    /// fixed 1/60 s steps before the first rendered frame.
    #[arg(long, value_name = "SECS", default_value_t = 2.0)]
    particle_time: f32,

    /// Print extra stats (the distinct missing-material names) on top of
    /// the always-printed resolution counts line.
    #[arg(long)]
    stats: bool,

    /// Grant all basic weapons with full clips/reserve ammo (also the
    /// default sandbox loadout; kept as an explicit testing flag).
    #[arg(long)]
    give_all: bool,

    /// Start with god mode enabled (`god` flag hook).
    #[arg(long)]
    god: bool,

    /// Maximum rendered frames per second while focused (0 = uncapped;
    /// vsync/FIFO still applies). Occluded or minimized windows pause
    /// rendering entirely; unfocused windows keep animating the loading
    /// overlay while a map load is in flight. Alias: `--max-fps`.
    #[arg(
        long = "fps-cap",
        visible_alias = "max-fps",
        value_name = "FPS",
        default_value_t = 60
    )]
    fps_cap: u32,

    /// Disable PVS + frustum chunk culling (A/B screenshot comparison /
    /// debugging); default is culling enabled.
    #[arg(long)]
    no_cull: bool,

    /// Headless benchmark: render N frames at --width x --height after
    /// loading, print frame-time/fps + draw/cull statistics, and exit
    /// (no window is opened).
    #[arg(long, value_name = "N", default_value_t = 0)]
    benchmark_frames: u32,

    /// Headless simulation-loop benchmark: load the map and run N 60 Hz
    /// frames (2 fixed 120 Hz gameplay steps each) with forward movement,
    /// printing average ms/frame for player movement, gameplay/physics,
    /// render-frame construction, lighting/FX and UI. No GPU/window needed.
    #[arg(long, value_name = "N", default_value_t = 0)]
    benchmark_sim_frames: u32,

    /// Disable the gameplay entity/trigger/mover/NPC runtime (map logic and
    /// NPC rendering); useful for regression screenshots of the static map.
    #[arg(long)]
    no_entities: bool,

    /// Skip scripted map intro sequences (e.g. the d1_trainstation_01 train
    /// arrival) and spawn directly at `info_player_start` with controls
    /// unlocked. Implied by --fly / --position / --angles.
    #[arg(long)]
    skip_intro: bool,

    /// Disable audio output and sound event playback (silent null backend;
    /// safe without an audio device or in headless runs).
    #[arg(long)]
    no_audio: bool,

    /// Launch directly into the HL2 campaign (chapter 1 start map
    /// `d1_trainstation_01`) with chapter cards and persistent chapter
    /// progress. Cannot be combined with `--map`.
    #[arg(long)]
    campaign: bool,

    /// Start the campaign at a chapter id or number (`1`..`14`, `9a`);
    /// implies `--campaign`.
    #[arg(long, value_name = "CHAPTER")]
    chapter: Option<String>,

    /// Campaign progress save file path (default: per-user data dir or
    /// `SOURCE_RS_CAMPAIGN_SAVE`).
    #[arg(long, value_name = "PATH")]
    campaign_save: Option<PathBuf>,

    /// Run the headless all-map census (loads every shipped map, reports
    /// entity coverage, prop/detail counts and missing assets) and exit.
    #[arg(long)]
    census: bool,

    /// Write the `--census` report text to this output file.
    #[arg(long, value_name = "PATH")]
    census_out: Option<PathBuf>,

    /// Headless menu/UI screenshot screen: `main`, `pause`, `options`,
    /// `campaign`, `maps`, `hud`, `loading` or `all` (used with `--menu` and
    /// `--screenshot`).
    #[arg(long, value_name = "SCREEN", default_value = "main")]
    ui_screen: String,

    /// Render the deterministic headless VGUI screen gallery (`main.ppm`,
    /// `options.ppm`, `campaign.ppm`, `maps.ppm`, `pause.ppm`, `hud.ppm`,
    /// `loading.ppm`) over an empty scene into this directory and exit.
    #[arg(long, value_name = "DIR")]
    ui_gallery: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Process resource helpers (M8: load time / peak memory / CPU stats)
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod win_proc {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    impl FileTime {
        fn to_u64(&self) -> u64 {
            (u64::from(self.high) << 32) | u64::from(self.low)
        }
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessTimes(
            process: *mut c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }

    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    pub fn cpu_seconds() -> Option<f64> {
        let mut creation = FileTime::default();
        let mut exit = FileTime::default();
        let mut kernel = FileTime::default();
        let mut user = FileTime::default();
        // SAFETY: all pointers are valid for the duration of the call;
        // GetCurrentProcess returns the pseudo-handle -1.
        let ok = unsafe {
            GetProcessTimes(
                GetCurrentProcess(),
                &mut creation,
                &mut exit,
                &mut kernel,
                &mut user,
            )
        };
        if ok == 0 {
            return None;
        }
        Some((kernel.to_u64() + user.to_u64()) as f64 * 1e-7)
    }

    pub fn peak_memory_mb() -> Option<f64> {
        let mut counters = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        // SAFETY: counters is a valid PROCESS_MEMORY_COUNTERS with cb set.
        let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        if ok == 0 {
            return None;
        }
        Some(counters.peak_working_set_size as f64 / (1024.0 * 1024.0))
    }
}

#[cfg(target_os = "linux")]
mod win_proc {
    pub fn cpu_seconds() -> Option<f64> {
        let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
        // Fields after the final ')' are indexed from field 3 (state).
        let rest = stat.rsplit_once(')')?.1;
        let fields: Vec<&str> = rest.split_whitespace().collect();
        let utime: u64 = fields.get(11)?.parse().ok()?;
        let stime: u64 = fields.get(12)?.parse().ok()?;
        Some((utime + stime) as f64 / 100.0)
    }

    pub fn peak_memory_mb() -> Option<f64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
                return Some(kb / 1024.0);
            }
        }
        None
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod win_proc {
    pub fn cpu_seconds() -> Option<f64> {
        None
    }

    pub fn peak_memory_mb() -> Option<f64> {
        None
    }
}

fn process_cpu_seconds() -> Option<f64> {
    win_proc::cpu_seconds()
}

fn process_peak_memory_mb() -> Option<f64> {
    win_proc::peak_memory_mb()
}

/// Frame-rate cap / pacing helper (M8 desktop-friendly resource use).
///
/// `fps_cap == 0` means uncapped (still throttled by FIFO vsync and by
/// the event loop; the app still pauses when unfocused). A non-zero cap
/// paces redraw requests on a monotonically increasing deadline; a slow
/// frame resets the deadline to `now` instead of accumulating a burst.
#[derive(Debug, Clone)]
struct FramePacer {
    interval: Option<Duration>,
    next_deadline: Instant,
}

impl FramePacer {
    fn new(fps_cap: u32, now: Instant) -> Self {
        Self {
            interval: (fps_cap > 0).then(|| Duration::from_secs_f64(1.0 / f64::from(fps_cap))),
            next_deadline: now,
        }
    }

    fn reset(&mut self, now: Instant) {
        self.next_deadline = now;
    }

    fn deadline(&self) -> Instant {
        self.next_deadline
    }

    fn is_due(&self, now: Instant) -> bool {
        now >= self.next_deadline
    }

    fn frame_rendered(&mut self, now: Instant) {
        self.next_deadline = match self.interval {
            Some(interval) => {
                let candidate = self.next_deadline + interval;
                if candidate <= now { now } else { candidate }
            }
            None => now,
        };
    }
}

fn parse_f32s(s: &str, count: usize, what: &str) -> Result<Vec<f32>, String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != count {
        return Err(format!(
            "{what} must be {count} comma-separated numbers, got `{s}`"
        ));
    }
    let mut values = Vec::with_capacity(count);
    for part in parts {
        let value: f32 = part
            .trim()
            .parse()
            .map_err(|_| format!("{what} component `{part}` is not a number"))?;
        if !value.is_finite() {
            return Err(format!("{what} component `{part}` is not finite"));
        }
        values.push(value);
    }
    Ok(values)
}

fn parse_vec3_arg(s: &str) -> Result<[f32; 3], String> {
    let v = parse_f32s(s, 3, "--position")?;
    Ok([v[0], v[1], v[2]])
}

fn parse_pair_arg(s: &str) -> Result<[f32; 2], String> {
    let v = parse_f32s(s, 2, "--angles")?;
    Ok([v[0], v[1]])
}

// ---------------------------------------------------------------------------
// Map resolution
// ---------------------------------------------------------------------------

/// Resolve `--map` to a `.bsp` file.
///
/// An existing file path wins. Otherwise the `.bsp` suffix is stripped and
/// `<content>/hl2/maps/<name>.bsp`, then `<content>/episodic/maps/...`, then
/// `<content>/ep2/maps/...` are tried. The error names every path tried.
fn resolve_map(content: Option<&Path>, map: &str) -> Result<PathBuf, String> {
    let as_given = Path::new(map);
    if as_given.is_file() {
        return Ok(as_given.to_path_buf());
    }

    let stem = if map.len() >= 4 && map[map.len() - 4..].eq_ignore_ascii_case(".bsp") {
        &map[..map.len() - 4]
    } else {
        map
    };
    if stem.is_empty() {
        return Err(format!(
            "map `{map}` has no name once the .bsp suffix is stripped; tried: {map}"
        ));
    }

    let mut tried: Vec<String> = vec![map.to_string()];
    if let Some(content) = content {
        for sub in ["hl2/maps", "episodic/maps", "ep2/maps"] {
            let candidate = content.join(sub).join(format!("{stem}.bsp"));
            tried.push(candidate.display().to_string());
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    let hint = if content.is_some() {
        ""
    } else {
        " (no --content or HL2_DIR given, so no search roots were available)"
    };
    Err(format!(
        "map `{map}` not found; tried: {}{hint}",
        tried.join(", ")
    ))
}

// ---------------------------------------------------------------------------
// Fly camera (dev free-fly, Z-up)
// ---------------------------------------------------------------------------

fn clamp_pitch(pitch_deg: f32) -> f32 {
    pitch_deg.clamp(-PITCH_LIMIT_DEG, PITCH_LIMIT_DEG)
}

/// Free-fly camera state. Yaw is unbounded (in degrees, 0 = +X, 90 = +Y,
/// rotating about +Z); pitch is positive-up internally, clamped to ±89°,
/// and converted from the Source pitch-down convention at the boundary.
#[derive(Debug, Clone, Copy)]
struct FlyCamera {
    eye: Vec3,
    yaw_deg: f32,
    pitch_deg: f32,
    fov_y_deg: f32,
    aspect: f32,
}

impl FlyCamera {
    fn new(eye: Vec3, yaw_deg: f32, pitch_up_deg: f32, fov_y_deg: f32, aspect: f32) -> Self {
        Self {
            eye,
            yaw_deg,
            pitch_deg: clamp_pitch(pitch_up_deg),
            fov_y_deg,
            aspect,
        }
    }

    /// From Source-convention angles: `pitch` positive looks down.
    fn new_source(
        eye: Vec3,
        pitch_source_deg: f32,
        yaw_deg: f32,
        fov_y_deg: f32,
        aspect: f32,
    ) -> Self {
        Self::new(eye, yaw_deg, -pitch_source_deg, fov_y_deg, aspect)
    }

    /// Unit forward vector: yaw about +Z, then pitch up from horizontal.
    fn forward(&self) -> Vec3 {
        let yaw = self.yaw_deg.to_radians();
        let pitch = self.pitch_deg.to_radians();
        Vec3::new(
            pitch.cos() * yaw.cos(),
            pitch.cos() * yaw.sin(),
            pitch.sin(),
        )
    }

    /// Forward projected onto the XY (yaw) plane, unit length.
    fn yaw_forward_2d(&self) -> Vec3 {
        let yaw = self.yaw_deg.to_radians();
        Vec3::new(yaw.cos(), yaw.sin(), 0.0)
    }

    /// Screen-right in the yaw plane: `forward2d x +Z` (at yaw 0, facing
    /// +X, right is -Y because +Y is left in Source space).
    fn yaw_right_2d(&self) -> Vec3 {
        self.yaw_forward_2d().cross(Vec3::Z)
    }

    /// Raw mouse counts -> yaw/pitch. Mouse right turns right (yaw down),
    /// mouse up looks up (pitch up), matching `docs/PLAYER.md` §6 signs.
    fn apply_mouse(&mut self, dx: f64, dy: f64) {
        self.yaw_deg -= dx as f32 * MOUSE_DEG_PER_COUNT;
        self.pitch_deg = clamp_pitch(self.pitch_deg - dy as f32 * MOUSE_DEG_PER_COUNT);
    }

    /// WASD-style move in the yaw plane plus world-Z up/down. The combined
    /// wish vector is clamped to unit length so diagonals are not faster.
    fn move_by(&mut self, forward_amt: f32, right_amt: f32, up_amt: f32, speed: f32, dt_secs: f32) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 || speed <= 0.0 {
            return;
        }
        let mut wish = self.yaw_forward_2d() * forward_amt
            + self.yaw_right_2d() * right_amt
            + Vec3::Z * up_amt;
        let len_sq = wish.length_squared();
        if len_sq > 1.0 {
            wish /= len_sq.sqrt();
        }
        self.eye += wish * (speed * dt_secs);
    }

    fn to_camera(self) -> Camera {
        Camera {
            eye: self.eye,
            forward: self.forward(),
            up: Vec3::Z,
            fov_y_deg: self.fov_y_deg,
            aspect: self.aspect.max(0.0001),
            znear: 1.0,
            zfar: 30000.0,
        }
    }
}

/// First `info_player_start` in the BSP entity lump, if any.
struct SpawnPose {
    /// Feet origin: the entity origin itself (no offset; `docs/PLAYER.md` §1).
    feet: Vec3,
    /// Source angles [pitch, yaw, roll]; pitch positive-down.
    pitch_source_deg: f32,
    yaw_deg: f32,
}

impl SpawnPose {
    fn eye(&self) -> Vec3 {
        self.feet + Vec3::Z * EYE_HEIGHT
    }
}

fn find_spawn(data: &[u8]) -> Option<SpawnPose> {
    let bsp = BspFile::parse(data).ok()?;
    let entities = bsp.entities().ok()?;
    let start = entities
        .iter()
        .find(|e| e.classname() == Some("info_player_start"))?;
    let origin = start.origin()?;
    let angles = start.angles().unwrap_or([0.0, 0.0, 0.0]);
    Some(SpawnPose {
        feet: Vec3::from(origin),
        pitch_source_deg: angles[0],
        yaw_deg: angles[1],
    })
}

fn bbox_bounds(scene: &RenderScene) -> Option<(Vec3, Vec3)> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::NEG_INFINITY;
    let mut seen = false;
    for chunk in &scene.chunks {
        for &pos in &chunk.positions {
            let p = Vec3::from(pos);
            min = min.min(p);
            max = max.max(p);
            seen = true;
        }
    }
    seen.then_some((min, max))
}

fn bbox_center(scene: &RenderScene) -> Option<Vec3> {
    bbox_bounds(scene).map(|(min, max)| (min + max) * 0.5)
}

/// Fallback feet origin when a map has no `info_player_start`: the
/// world bbox centre in x/y, resting on the bbox floor (`min.z`) in z.
fn bbox_floor_centre(scene: &RenderScene) -> Option<Vec3> {
    bbox_bounds(scene)
        .map(|(min, max)| Vec3::new((min.x + max.x) * 0.5, (min.y + max.y) * 0.5, min.z))
}

/// Initial camera shared by screenshot and windowed modes:
///
/// - eye: `--position`, else first `info_player_start` origin + 64 units,
///   else the world bbox centre + 64 units (origin if the scene is empty);
/// - direction: `--angles`, else the spawn entity's angles, else yaw 0.
fn initial_fly_camera(
    scene: &RenderScene,
    data: &[u8],
    position: Option<[f32; 3]>,
    angles: Option<[f32; 2]>,
    fov_y_deg: f32,
    aspect: f32,
) -> FlyCamera {
    let spawn = find_spawn(data);
    let eye = match position {
        Some(p) => Vec3::from(p),
        None => match &spawn {
            Some(spawn) => spawn.eye(),
            None => bbox_center(scene)
                .map(|centre| centre + Vec3::Z * EYE_HEIGHT)
                .unwrap_or(Vec3::ZERO),
        },
    };
    let (pitch_source_deg, yaw_deg) = match angles {
        Some([pitch, yaw]) => (pitch, yaw),
        None => match &spawn {
            Some(spawn) => (spawn.pitch_source_deg, spawn.yaw_deg),
            None => (0.0, 0.0),
        },
    };
    FlyCamera::new_source(eye, pitch_source_deg, yaw_deg, fov_y_deg, aspect)
}

// ---------------------------------------------------------------------------
// Walk mode: spawn resolution, player camera, mode toggle, fixed stepping
// ---------------------------------------------------------------------------

/// Which camera drives the view. F3 toggles at runtime (see
/// [`toggle_camera_mode`]); `--fly` only picks the starting mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CameraMode {
    Walk,
    Fly,
}

impl CameraMode {
    fn label(self) -> &'static str {
        match self {
            CameraMode::Walk => "walk",
            CameraMode::Fly => "fly",
        }
    }
}

fn initial_camera_mode(fly_flag: bool) -> CameraMode {
    if fly_flag {
        CameraMode::Fly
    } else {
        CameraMode::Walk
    }
}

/// Where a resolved player spawn came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpawnSource {
    /// `--position` (an eye position; feet = eye - 64 standing).
    ExplicitPosition,
    /// Valve's `point_teleport_destination` inside the intro train
    /// (d1_trainstation_01 train-arrival gameplay sequence).
    GameplayIntro,
    /// First `info_player_start` entity origin (feet).
    InfoPlayerStart,
    /// No spawn entity: bbox centre in x/y on the bbox floor in z.
    BboxFloorCentre,
}

impl SpawnSource {
    fn label(self) -> &'static str {
        match self {
            SpawnSource::ExplicitPosition => "explicit --position",
            SpawnSource::GameplayIntro => "gameplay intro (Valve point_teleport_destination)",
            SpawnSource::InfoPlayerStart => "info_player_start",
            SpawnSource::BboxFloorCentre => "bbox centre (fallback)",
        }
    }
}

/// A fully resolved walk spawn: feet origin plus Source angles.
#[derive(Debug, Clone, Copy)]
struct PlayerSpawn {
    feet: Vec3,
    /// Source pitch (positive looks down), degrees.
    pitch_source_deg: f32,
    yaw_deg: f32,
    source: SpawnSource,
    /// Upward 16u nudges applied to escape `startsolid` geometry.
    nudges: u32,
}

/// Resolve the walk spawn shared by the windowed and screenshot paths:
///
/// - feet: `--position` eye minus 64 units if given, else the first
///   `info_player_start` origin, else the bbox floor centre;
/// - angles: `--angles` if given, else the spawn entity's, else 0/0;
/// - if `collision` says the standing hull at the feet is `startsolid`,
///   nudge up 16 units and retry (up to [`MAX_SPAWN_NUDGES`] times),
///   logging every nudge.
fn resolve_player_spawn(
    scene: &RenderScene,
    data: &[u8],
    collision: Option<&CollisionWorld>,
    position: Option<[f32; 3]>,
    angles: Option<[f32; 2]>,
) -> PlayerSpawn {
    let entity_spawn = find_spawn(data);
    let (mut feet, source) = match position {
        Some(p) => (
            Vec3::from(p) - Vec3::Z * EYE_HEIGHT,
            SpawnSource::ExplicitPosition,
        ),
        None => match &entity_spawn {
            Some(spawn) => (spawn.feet, SpawnSource::InfoPlayerStart),
            None => (
                bbox_floor_centre(scene).unwrap_or(Vec3::ZERO),
                SpawnSource::BboxFloorCentre,
            ),
        },
    };
    let (pitch_source_deg, yaw_deg) = match angles {
        Some([pitch, yaw]) => (pitch, yaw),
        None => match &entity_spawn {
            Some(spawn) => (spawn.pitch_source_deg, spawn.yaw_deg),
            None => (0.0, 0.0),
        },
    };

    let mut nudges = 0u32;
    if let Some(world) = collision {
        while nudges < MAX_SPAWN_NUDGES {
            let trace = world.sweep(FEET_HULL_STANDING, feet, feet);
            if !trace.startsolid {
                break;
            }
            nudges += 1;
            eprintln!(
                "warning: player spawn at {feet:?} is startsolid; nudging up {SPAWN_NUDGE_HEIGHT:.0}u (attempt {nudges}/{MAX_SPAWN_NUDGES})"
            );
            feet += Vec3::Z * SPAWN_NUDGE_HEIGHT;
        }
        if world.sweep(FEET_HULL_STANDING, feet, feet).startsolid {
            eprintln!(
                "warning: player spawn at {feet:?} is still startsolid after {nudges} nudges"
            );
        }
    }

    PlayerSpawn {
        feet,
        pitch_source_deg,
        yaw_deg,
        source,
        nudges,
    }
}

fn player_spawn_log_line(mode: CameraMode, spawn: &PlayerSpawn) -> String {
    let eye = spawn.feet + Vec3::Z * EYE_HEIGHT;
    format!(
        "player spawn: mode {} source {} feet ({:.1}, {:.1}, {:.1}) eye ({:.1}, {:.1}, {:.1}) pitch {:.1} yaw {:.1} nudges {}",
        mode.label(),
        spawn.source.label(),
        spawn.feet.x,
        spawn.feet.y,
        spawn.feet.z,
        eye.x,
        eye.y,
        eye.z,
        spawn.pitch_source_deg,
        spawn.yaw_deg,
        spawn.nudges,
    )
}

/// Walk spawn from an active gameplay intro (Valve's exact train interior
/// spawn: no collision nudges applied).
fn gameplay_intro_spawn(gameplay: &gameplay::Gameplay) -> Option<PlayerSpawn> {
    let pose = gameplay.intro_spawn_pose()?;
    Some(PlayerSpawn {
        feet: pose.feet,
        pitch_source_deg: pose.pitch,
        yaw_deg: pose.yaw,
        source: SpawnSource::GameplayIntro,
        nudges: 0,
    })
}

/// Build the controller for a resolved spawn (feet origin, Source angles).
fn player_from_spawn(spawn: &PlayerSpawn) -> PlayerController {
    let mut player = PlayerController::new(spawn.feet);
    player.yaw = if spawn.yaw_deg.is_finite() {
        spawn.yaw_deg
    } else {
        0.0
    };
    player.pitch = if spawn.pitch_source_deg.is_finite() {
        spawn
            .pitch_source_deg
            .clamp(-PITCH_LIMIT_DEG, PITCH_LIMIT_DEG)
    } else {
        0.0
    };
    player
}

/// Walk-mode camera: eye from [`PlayerState::eye_position`], forward from
/// yaw/pitch with the Source pitch-down convention (positive pitch looks
/// down, hence `-sin(pitch)` on z), up +Z, same FOV/znear/zfar as fly.
fn player_camera(player: &PlayerController, fov_y_deg: f32, aspect: f32) -> Camera {
    let yaw = player.yaw.to_radians();
    let pitch = player.pitch.to_radians();
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    Camera {
        eye: player.state.eye_position(),
        forward: Vec3::new(cp * cy, cp * sy, -sp),
        up: Vec3::Z,
        fov_y_deg,
        aspect: aspect.max(0.0001),
        znear: 1.0,
        zfar: 30000.0,
    }
}

/// True when `eye` is inside a leaf-water underwater volume, using the same
/// bounds/surface rule as the renderer's underwater fog selection (1 u bounds
/// margin, at/below `surface_z`, above `min_z`). Non-finite positions are
/// never underwater.
fn point_underwater(scene: &RenderScene, eye: Vec3) -> bool {
    if !eye.is_finite() {
        return false;
    }
    let eye = [eye.x, eye.y, eye.z];
    scene.underwater_volumes.iter().any(|volume| {
        volume
            .mins
            .iter()
            .chain(volume.maxs.iter())
            .all(|v| v.is_finite())
            && (0..3).all(|axis| {
                eye[axis] >= volume.mins[axis] - 1.0 && eye[axis] <= volume.maxs[axis] + 1.0
            })
            && eye[2] < volume.surface_z
            && eye[2] >= volume.min_z - 1.0
    })
}

/// Pointer the fly camera at the player's current eye/angles (walk -> fly).
fn sync_fly_from_player(fly: &mut FlyCamera, player: &PlayerController) {
    fly.eye = player.state.eye_position();
    fly.yaw_deg = player.yaw;
    fly.pitch_deg = clamp_pitch(-player.pitch);
}

/// Put the player at the fly camera's eye/angles (fly -> walk). The eye
/// is preserved exactly: feet = eye - eye_height(ducked), so
/// `eye_position()` reproduces the fly eye and a ducked toggle round
/// trip also preserves the feet. Velocity resets (fly has none); the
/// duck flag carries over so the next walk steps unduck naturally.
fn sync_player_from_fly(player: &mut PlayerController, fly: &FlyCamera) {
    let eye_offset = engine_player::constants::eye_height(player.state.ducked);
    player.state.position = fly.eye - Vec3::Z * eye_offset;
    player.state.velocity = Vec3::ZERO;
    player.yaw = fly.yaw_deg;
    player.pitch = clamp_pitch(-fly.pitch_deg);
    player.detach_ladder();
}

/// Flip walk <-> fly, syncing the receiving camera from the giving one.
/// Position (the eye) and view angles carry over; nothing respawns.
fn toggle_camera_mode(
    mode: &mut CameraMode,
    fly: &mut FlyCamera,
    player: &mut PlayerController,
) -> CameraMode {
    *mode = match *mode {
        CameraMode::Walk => CameraMode::Fly,
        CameraMode::Fly => CameraMode::Walk,
    };
    match *mode {
        CameraMode::Fly => sync_fly_from_player(fly, player),
        CameraMode::Walk => sync_player_from_fly(player, fly),
    }
    *mode
}

/// Held-key set -> one sampled `MoveInput` for a whole render frame
/// (applied unchanged to every fixed substep that frame, `PLAYER.md` §7).
/// Jump is edge-triggered inside `PlayerController` (its `prev_jump`
/// latch gives Source's no-autojump behaviour), so holding Space across
/// a landing does not re-jump.
fn walk_input(held: &HashSet<KeyCode>) -> MoveInput {
    let mut input = MoveInput::default();
    if held.contains(&KeyCode::KeyW) {
        input.forward += 1.0;
    }
    if held.contains(&KeyCode::KeyS) {
        input.forward -= 1.0;
    }
    if held.contains(&KeyCode::KeyD) {
        input.side += 1.0;
    }
    if held.contains(&KeyCode::KeyA) {
        input.side -= 1.0;
    }
    input.jump = held.contains(&KeyCode::Space);
    input.crouch = held.contains(&KeyCode::ControlLeft) || held.contains(&KeyCode::ControlRight);
    input.sprint = held.contains(&KeyCode::ShiftLeft) || held.contains(&KeyCode::ShiftRight);
    input.walk = held.contains(&KeyCode::AltLeft) || held.contains(&KeyCode::AltRight);
    input
}

/// Fixed-step accumulator (`PLAYER.md` §7): render-frame dt (clamped to
/// [`MAX_ACCUMULATED_DT`]) is banked and drained in whole `1/120` steps;
/// the remainder carries over. Rendering always shows the latest state.
#[derive(Debug, Default, Clone, Copy)]
struct FixedStepper {
    accumulator: f32,
}

impl FixedStepper {
    fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self) {
        self.accumulator = 0.0;
    }

    /// Bank `frame_dt` (clamped to 0.1s, accumulator also capped at
    /// 0.1s so a long stall cannot spiral) and return how many whole
    /// fixed steps are now due.
    fn consume(&mut self, frame_dt: f32) -> u32 {
        if !frame_dt.is_finite() || frame_dt <= 0.0 {
            return 0;
        }
        let dt = frame_dt.min(MAX_ACCUMULATED_DT);
        self.accumulator = (self.accumulator + dt).min(MAX_ACCUMULATED_DT);
        let steps = ((self.accumulator / STEP_DT) + 1e-6) as u32;
        self.accumulator -= steps as f32 * STEP_DT;
        if self.accumulator < 0.0 {
            self.accumulator = 0.0;
        }
        steps
    }
}

// ---------------------------------------------------------------------------
// PPM output
// ---------------------------------------------------------------------------

/// Binary PPM (P6, maxval 255) from tightly packed RGBA8. No new deps.
fn ppm_bytes(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!("{width}x{height}: pixel count overflow"))?;
    let expected = pixels
        .checked_mul(4)
        .ok_or_else(|| format!("{width}x{height}: RGBA size overflow"))?;
    if rgba.len() != expected {
        return Err(format!(
            "{width}x{height}: expected {expected} RGBA bytes, got {}",
            rgba.len()
        ));
    }
    let header = format!("P6\n{width} {height}\n255\n");
    let mut out = Vec::with_capacity(header.len() + pixels * 3);
    out.extend_from_slice(header.as_bytes());
    for px in rgba.chunks_exact(4) {
        out.extend_from_slice(&px[..3]);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Material / texture wiring (M2b)
// ---------------------------------------------------------------------------

/// Resolution counts from wiring chunk materials to scene textures.
///
/// `resolved` / `missing` / `synthetic_skipped` count *distinct* material
/// names (after case/`\` normalization), not chunks: the world already
/// groups faces into one chunk per material, and distinct counts are what
/// shows how much of the material set resolved. `textured_chunks` is the
/// chunk-level counterpart. `texture_bytes` is the sum of the deduped
/// `RenderScene.textures` RGBA8 payloads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct MaterialStats {
    resolved: usize,
    missing: usize,
    synthetic_skipped: usize,
    /// Synthetic cubemap pseudo-materials retargeted to their base material.
    synthetic_retargeted: usize,
    textures: usize,
    texture_bytes: usize,
    textured_chunks: usize,
    total_chunks: usize,
    /// Distinct resolved materials with `$alphatest` (alpha cutout on).
    alpha_tested_materials: usize,
    /// Chunks whose resolved material is alpha-tested
    /// (`chunk.alpha_test.is_some()`; the flag is only honoured on the
    /// textured pipeline, flat fallbacks ignore it).
    alpha_tested_chunks: usize,
    /// Distinct resolved `$translucent` materials (incl. Water/Refract
    /// shaders, via `VmtMaterial::is_translucent`).
    translucent_materials: usize,
    /// Chunks whose resolved material is translucent; wiring sets
    /// `chunk.translucent = true` on these.
    translucent_chunks: usize,
    /// Chunks that kept a world-set `alpha_test` because their resolved
    /// VMT does not set `$alphatest` (e.g. `prpd` detail-sprite quads,
    /// whose `detail/detailsprites` material has no cutout of its own).
    sprite_alpha_chunks: usize,
    /// Chunks with `translucent == true` after wiring (world-set flags
    /// preserved, material translucent flags applied on top).
    translucent_flagged_chunks: usize,
    /// Chunks carrying per-vertex terrain blend weights
    /// (`blend` non-empty; displacement multiblend chunks).
    blend_chunks: usize,
    /// Total blend weights across those chunks (`blend.len()` sum).
    blend_vertices: usize,
    /// Chunks whose material resolved a `$basetexture2`
    /// (`chunk.texture2.is_some()` after wiring).
    texture2_resolved_chunks: usize,
    /// Distinct resolved materials with a `$basetexture2` texture.
    texture2_materials: usize,
    no_textures: bool,
    /// Distinct resolved materials with `$envmap`.
    envmap_materials: usize,
    /// Chunks wired with `MeshChunk.envmap` (needs a resolved cubemap).
    envmap_chunks: usize,
    /// Distinct resolved materials with `$phong`.
    phong_materials: usize,
    /// Chunks wired with `MeshChunk.phong`.
    phong_chunks: usize,
    /// Chunks wired with `$halflambert` (and `vertex_lit`).
    half_lambert_chunks: usize,
    /// Chunks wired as vertex-lit (props with direct sun shading).
    vertex_lit_chunks: usize,
    /// Distinct resolved materials with `$detail` / chunks wired.
    detail_materials: usize,
    detail_chunks: usize,
    /// Distinct resolved materials with `$bumpmap`/`$normalmap` / chunks.
    bump_materials: usize,
    bump_chunks: usize,
    /// Distinct resolved materials with `$selfillum` / chunks.
    self_illum_materials: usize,
    self_illum_chunks: usize,
    /// Distinct resolved `Refract` materials / chunks.
    refract_materials: usize,
    refract_chunks: usize,
    /// Chunks wired unlit (`UnlitGeneric`/`UnlitTwoTexture`/`SolidEnergy`).
    unlit_chunks: usize,
    /// Static props spawned by `load_map` before wiring (0 in pure
    /// `wire_textures` tests, which never see props).
    props_spawned: usize,
    /// Distinct missing material names, in first-seen order.
    missing_names: Vec<String>,
}

impl MaterialStats {
    fn texture_mb(&self) -> f64 {
        self.texture_bytes as f64 / (1024.0 * 1024.0)
    }

    /// The `materials: N resolved, M missing; textures: K (X MB)` line.
    fn log_line(&self, load_trace_elapsed: Duration) -> String {
        let mut line = format!(
            "materials: {} resolved, {} missing ({} synthetic retargeted, {} skipped); \
             textures: {} ({:.1} MB); textured chunks: {}/{}; \
             alpha-tested chunks: {} ({} materials); \
             sprite-alpha chunks: {}; \
             translucent materials: {} ({} chunks); translucent chunks: {}; \
             blend chunks: {} ({} verts); texture2 resolved: {} ({} materials); load+trace: {:.1}ms",
            self.resolved,
            self.missing,
            self.synthetic_retargeted,
            self.synthetic_skipped,
            self.textures,
            self.texture_mb(),
            self.textured_chunks,
            self.total_chunks,
            self.alpha_tested_chunks,
            self.alpha_tested_materials,
            self.sprite_alpha_chunks,
            self.translucent_materials,
            self.translucent_chunks,
            self.translucent_flagged_chunks,
            self.blend_chunks,
            self.blend_vertices,
            self.texture2_resolved_chunks,
            self.texture2_materials,
            load_trace_elapsed.as_secs_f64() * 1000.0,
        );
        line.push_str(&format!(
            "; envmap: {} chunks ({} materials); phong: {} chunks ({} materials); \
             half-lambert: {} chunks; vertex-lit: {} chunks",
            self.envmap_chunks,
            self.envmap_materials,
            self.phong_chunks,
            self.phong_materials,
            self.half_lambert_chunks,
            self.vertex_lit_chunks,
        ));
        line.push_str(&format!(
            "; detail: {} chunks ({} materials); bump: {} chunks ({} materials); \
             selfillum: {} chunks ({} materials); refract: {} chunks ({} materials); \
             unlit: {} chunks",
            self.detail_chunks,
            self.detail_materials,
            self.bump_chunks,
            self.bump_materials,
            self.self_illum_chunks,
            self.self_illum_materials,
            self.refract_chunks,
            self.refract_materials,
            self.unlit_chunks,
        ));
        line.push_str(&format!("; props: {} spawned", self.props_spawned));
        if self.no_textures {
            line.push_str("; textures disabled (--no-textures)");
        }
        line
    }
}

/// Dedupe key for a material or texture name: trimmed, `/` separators,
/// lowercased, leading slashes dropped. `AssetDb` normalizes the same way,
/// so differently-spelled aliases of one asset share an entry.
fn normalize_name_key(name: &str) -> String {
    name.trim()
        .replace('\\', "/")
        .to_ascii_lowercase()
        .trim_start_matches('/')
        .to_string()
}

/// Synthetic cubemap-probe pseudo-materials (`maps/<map>/<base>_<x>_<y>_<z>`)
/// have no `.vmt` of their own and are skipped (left flat), never counted
/// as missing. The prefix check covers every `maps/…` name; the
/// `engine-assets` predicate recognizes the exact cubemap form.
fn is_synthetic_material_name(name: &str) -> bool {
    engine_assets::is_synthetic_cubemap_name(name) || normalize_name_key(name).starts_with("maps/")
}

/// `maps/<map>/<base>_<x>_<y>_<z>` -> `Some(<base>)`.
///
/// The synthetic cubemap texdata entries embed the real material as their base
/// (e.g. `maps/d1_trainstation_01/metal/metalwall063a_-10432_-13632_-1403` ->
/// `metal/metalwall063a`). Faces that reference them render with the base
/// material; without this they show the flat debug colour.
fn synthetic_base_material(name: &str) -> Option<&str> {
    if !name.as_bytes().get(..5)?.eq_ignore_ascii_case(b"maps/") {
        return None;
    }
    let rest = &name[5..];
    let (_map, tail) = rest.split_once('/')?;
    let mut tokens = tail.rsplitn(4, '_');
    let z = tokens.next()?;
    let y = tokens.next()?;
    let x = tokens.next()?;
    let base = tokens.next()?;
    if base.is_empty() {
        return None;
    }
    for coord in [x, y, z] {
        coord.parse::<i32>().ok()?;
    }
    Some(base)
}

/// Default `$alphatestreference` when a `$alphatest` material does not
/// specify one. `asset_vmt`'s `alpha_test_reference()` returns `None`
/// in that case (it documents no default of its own); 0.5 is Source's
/// common default.
const DEFAULT_ALPHA_TEST_REFERENCE: f32 = 0.5;

/// Alpha-test threshold for a resolved material: `Some(reference)` when
/// alpha testing is on (explicit reference clamped to `[0, 1]`, or
/// [`DEFAULT_ALPHA_TEST_REFERENCE`] when absent/non-finite), else `None`.
fn alpha_test_from_flags(is_alpha_tested: bool, reference: Option<f32>) -> Option<f32> {
    if !is_alpha_tested {
        return None;
    }
    Some(match reference {
        Some(value) if value.is_finite() => value.clamp(0.0, 1.0),
        _ => DEFAULT_ALPHA_TEST_REFERENCE,
    })
}

/// Everything one material resolution yields: its base texture plus the
/// VMT transparency flags the renderer needs. Resolved once per distinct
/// material name and cached alongside the texture index (see
/// [`wire_textures_with`]), so VMTs are not parsed twice.
#[derive(Debug, Default)]
struct MaterialResolution {
    texture: Option<TextureData>,
    /// Resolved `$basetexture2` (blend-target) texture, for
    /// `WorldVertexTransition` materials. `None` when the VMT has no
    /// `$basetexture2` or it does not resolve; chunks then keep
    /// `texture2 = None` and render their base texture unchanged.
    texture2: Option<TextureData>,
    /// VMT `$alphatest` threshold; `Some(r)` = discard texels with
    /// `a < r`. `None` means the VMT does not set one, so each chunk
    /// keeps whatever `alpha_test` the world already gave it (e.g.
    /// the `Some(0.5)` on `prpd` detail-sprite quads).
    alpha_test: Option<f32>,
    /// `$translucent` / `$additive` / Water|Refract shader.
    translucent: bool,
    /// `$nofog`: material opts out of scene distance fog (P7).
    no_fog: bool,
    /// `$additive` / additive `$rendermode`: fog toward black (P7).
    additive: bool,
    /// The VMT itself resolved. When false the material failed to
    /// resolve: `texture` stays `None` and chunks keep their
    /// world-set `alpha_test`/`translucent` flags untouched.
    material_present: bool,
    /// Resolved `$envmap` parameters; `None` = no envmap stage.
    envmap: Option<EnvmapResolution>,
    /// Resolved `$phong` parameters; `None` = no phong stage.
    phong: Option<PhongResolution>,
    /// `$halflambert` wrapped diffuse.
    half_lambert: bool,
    /// Vertex-lit shader (`VertexLitGeneric`/Skin): apply direct sun.
    vertex_lit: bool,
    /// Resolved `Water` shader parameters (`$normalmap`, flowmap, amounts,
    /// tints, fog, scrolls, cheap-water distances); `None` for non-water
    /// materials or unparseable water VMTs.
    water: Option<WaterResolution>,
    /// Raw detail-texture wiring result (`$detail*`).
    detail: Option<DetailResolution>,
    /// Raw bump/normal-map wiring result (`$bumpmap`/`$ssbump`).
    bump: Option<BumpResolution>,
    /// Raw self-illumination wiring result (`$selfillum*`).
    self_illum: Option<SelfIllumResolution>,
    /// Raw refract-glass wiring result (`Refract` shader).
    refract: Option<RefractResolution>,
    /// Unlit shader (`UnlitGeneric`/`UnlitTwoTexture`/`SolidEnergy`).
    unlit: bool,
    /// `UnlitTwoTexture` second texture (`$texture2`/`$basetexture2`).
    unlit_two_texture: bool,
    /// `$treesway` vertex sway.
    tree_sway: bool,
    /// Multiplicative `Modulate` shader (uses decal modulate pipeline).
    modulate: bool,
}

/// Raw detail-resolution result (texture not yet deduped).
#[derive(Debug)]
struct DetailResolution {
    texture: TextureData,
    scale: [f32; 2],
    offset: [f32; 2],
    blend_factor: f32,
    blend_mode: u8,
    tint: [f32; 3],
}

/// Raw bump-resolution result (texture not yet deduped).
#[derive(Debug)]
struct BumpResolution {
    texture: TextureData,
    scale: f32,
    ssbump: bool,
    diffuse_bump: bool,
}

/// Raw self-illumination-resolution result (mask not yet deduped).
#[derive(Debug)]
struct SelfIllumResolution {
    mask: Option<TextureData>,
    mask_alpha: bool,
    base_alpha_mask: bool,
    color: [f32; 3],
    fresnel: bool,
    fresnel_minmaxexp: [f32; 3],
}

/// Raw refract-resolution result (textures not yet deduped).
#[derive(Debug)]
struct RefractResolution {
    params: RefractParams,
    tint_texture: Option<TextureData>,
    normal_map: Option<TextureData>,
}

/// Raw water wiring result for one material (textures not yet deduped
/// into the scene texture pool).
#[derive(Debug)]
struct WaterResolution {
    normal_map: Option<TextureData>,
    normal_map2: Option<TextureData>,
    flow_map: Option<TextureData>,
    /// Shader parameters with texture-index fields unset until dedupe.
    params: WaterParams,
}

/// Raw envmap wiring result for one material (textures not yet deduped
/// into the scene texture/cubemap pools).
#[derive(Debug)]
struct EnvmapResolution {
    local_cubemap: bool,
    cubemap: Option<CubemapData>,
    /// `(mask texture, use alpha channel)`.
    mask: Option<(TextureData, bool)>,
    tint: [f32; 3],
    contrast: f32,
    saturation: f32,
    fresnel_reflection: f32,
    light_scale: f32,
    base_alpha_mask: bool,
}

/// Raw phong wiring result for one material.
#[derive(Debug)]
struct PhongResolution {
    exponent: f32,
    exponent_factor: f32,
    exponent_texture: Option<TextureData>,
    tint: [f32; 3],
    boost: f32,
    fresnel_ranges: [f32; 3],
    albedo_tint: bool,
    albedo_boost: f32,
    base_alpha_mask: bool,
    invert_mask: bool,
}

/// Cached per-material envmap wiring result (all indices resolved).
#[derive(Debug, Clone, Copy)]
struct CachedEnvmap {
    local_cubemap: bool,
    explicit_cubemap: Option<u32>,
    mask_texture: Option<u32>,
    mask_alpha: bool,
    tint: [f32; 3],
    contrast: f32,
    saturation: f32,
    fresnel_reflection: f32,
    light_scale: f32,
    base_alpha_mask: bool,
}

/// Cached per-material phong wiring result (texture index resolved).
#[derive(Debug, Clone, Copy)]
struct CachedPhong {
    exponent: f32,
    exponent_factor: f32,
    exponent_texture: Option<u32>,
    tint: [f32; 3],
    boost: f32,
    fresnel_ranges: [f32; 3],
    albedo_tint: bool,
    albedo_boost: f32,
    base_alpha_mask: bool,
    invert_mask: bool,
}

/// Cached per-material wiring result (texture index `None` = miss).
#[derive(Debug, Clone, Copy)]
struct CachedMaterial {
    texture_index: Option<u32>,
    /// Deduped `scene.textures` index of the resolved `$basetexture2`.
    texture2_index: Option<u32>,
    /// VMT-explicit alpha threshold; `None` = preserve per-chunk value.
    alpha_test: Option<f32>,
    translucent: bool,
    no_fog: bool,
    additive: bool,
    material_present: bool,
    envmap: Option<CachedEnvmap>,
    phong: Option<CachedPhong>,
    half_lambert: bool,
    vertex_lit: bool,
    /// Water shader parameters with texture indices resolved into the
    /// scene texture pool.
    water: Option<WaterParams>,
    detail: Option<DetailParams>,
    bump: Option<BumpParams>,
    self_illum: Option<SelfIllumParams>,
    refract: Option<RefractParams>,
    unlit: bool,
    unlit_two_texture: bool,
    tree_sway: bool,
    modulate: bool,
}

/// Dedupe `tex` into the scene texture pool by normalized name, returning
/// its index. `fallback_key` keys unnamed textures.
fn scene_texture_index(
    textures: &mut Vec<TextureData>,
    index_by_name: &mut HashMap<String, u32>,
    fallback_key: &str,
    tex: TextureData,
) -> u32 {
    let texture_key = if tex.name.is_empty() {
        fallback_key.to_string()
    } else {
        normalize_name_key(&tex.name)
    };
    match index_by_name.get(&texture_key) {
        Some(&existing) => existing,
        None => {
            let new_index = u32::try_from(textures.len()).expect("texture count fits u32");
            index_by_name.insert(texture_key, new_index);
            textures.push(tex);
            new_index
        }
    }
}

/// Dedupe `cubemap` into the scene cubemap pool by normalized name.
fn scene_cubemap_index(
    cubemaps: &mut Vec<CubemapData>,
    index_by_name: &mut HashMap<String, u32>,
    cubemap: CubemapData,
) -> u32 {
    let key = normalize_name_key(&cubemap.name);
    match index_by_name.get(&key) {
        Some(&existing) => existing,
        None => {
            let new_index = u32::try_from(cubemaps.len()).expect("cubemap count fits u32");
            index_by_name.insert(key, new_index);
            cubemaps.push(cubemap);
            new_index
        }
    }
}

/// Centroid of a chunk's finite positions (origin fallback for cubemap
/// selection when neither a synthetic material name nor `lighting_origin`
/// provides one).
fn chunk_centroid(chunk: &MeshChunk) -> [f32; 3] {
    if chunk.positions.is_empty() {
        return [0.0; 3];
    }
    let mut sum = [0.0f64; 3];
    for position in &chunk.positions {
        for axis in 0..3 {
            if position[axis].is_finite() {
                sum[axis] += f64::from(position[axis]);
            }
        }
    }
    let count = chunk.positions.len() as f64;
    [
        (sum[0] / count) as f32,
        (sum[1] / count) as f32,
        (sum[2] / count) as f32,
    ]
}

/// The cubemap origin embedded in a synthetic world material name
/// (`maps/<map>/<base>_<x>_<y>_<z>` -> `[x, y, z]`). Matches Source's
/// per-cubemap copied world materials.
fn synthetic_material_origin(name: &str) -> Option<[f32; 3]> {
    if !name.as_bytes().get(..5)?.eq_ignore_ascii_case(b"maps/") {
        return None;
    }
    let rest = &name[5..];
    let (_map, tail) = rest.split_once('/')?;
    let mut tokens = tail.rsplitn(4, '_');
    let z = tokens.next()?.parse::<i32>().ok()?;
    let y = tokens.next()?.parse::<i32>().ok()?;
    let x = tokens.next()?.parse::<i32>().ok()?;
    let base = tokens.next()?;
    if base.is_empty() {
        return None;
    }
    Some([x as f32, y as f32, z as f32])
}

/// Wire every chunk's material to a deduped `RenderScene.textures` entry
/// using `resolve(material_name) -> MaterialResolution`.
///
/// - Each distinct (normalized) material name is resolved once, however
///   many chunks carry it; misses are cached too and counted once. The
///   resolution's alpha-test/translucent flags are cached in the same
///   per-material entry as the texture index.
/// - Resolved textures are deduped by texture name into
///   `scene.textures`; chunks whose materials share a `$basetexture`
///   point at the same index. Resolved `$basetexture2` textures dedupe
///   into the same pool (a texture2 equal to some material's base
///   shares its index) and land in `chunk.texture2`; materials without
///   one leave `texture2 = None`. `chunk.texture2` is cleared first,
///   like `texture`, so re-wiring is idempotent, while the per-vertex
///   `blend` weights are producer data and are never touched.
/// - Synthetic cubemap pseudo-materials are retargeted to their base
///   material and resolved (texture + flags) under the base name; ones
///   without a base, and chunks without a material, stay `None` (flat
///   debug colour). Misses likewise stay `None`.
/// - Every chunk's `texture` is cleared first (re-wiring is
///   idempotent), but `alpha_test`/`translucent` are never cleared:
///   a VMT `$alphatest` threshold overwrites the chunk value, a
///   translucent material sets `translucent = true`, and otherwise
///   (including unresolved materials) world-set flags survive — the
///   `Some(0.5)` cutout on `prpd` detail-sprite quads depends on it,
///   since `detail/detailsprites` has no `$alphatest` of its own.
///   UVs are kept exactly as produced.
fn wire_textures_with<F>(scene: &mut RenderScene, mut resolve: F) -> MaterialStats
where
    F: FnMut(&str) -> MaterialResolution,
{
    let sky_chunk_count = scene.sky.as_ref().map_or(0, |sky| sky.chunks.len());
    let mut stats = MaterialStats {
        total_chunks: scene.chunks.len() + sky_chunk_count,
        ..MaterialStats::default()
    };
    scene.textures.clear();
    let RenderScene {
        chunks,
        sky,
        textures,
        cubemaps,
        cubemap_samples,
        ..
    } = &mut *scene;
    for chunk in chunks.iter_mut().chain(
        sky.as_mut()
            .map(|sky| sky.chunks.iter_mut())
            .into_iter()
            .flatten(),
    ) {
        chunk.texture = None;
        chunk.texture2 = None;
        chunk.envmap = None;
        chunk.phong = None;
        chunk.half_lambert = false;
        chunk.vertex_lit = false;
        chunk.water = None;
        chunk.detail = None;
        chunk.bump = None;
        chunk.self_illum = None;
        chunk.refract = None;
        chunk.unlit = false;
        chunk.unlit_two_texture = false;
        chunk.tree_sway = false;
        // `alpha_test`/`translucent` deliberately not cleared: world-set
        // values (sprite cutout, overlays) are preserved unless the
        // resolved VMT explicitly overrides them below.
    }

    // Distinct material name -> cached resolution (misses cached too).
    let mut by_material: HashMap<String, CachedMaterial> = HashMap::new();
    // Texture name -> index into scene.textures.
    let mut index_by_texture_name: HashMap<String, u32> = HashMap::new();
    // Existing cubemaps (map pakfile samples loaded before wiring) and
    // explicit VMT envmap cubemaps share this pool.
    let mut index_by_cubemap_name: HashMap<String, u32> = cubemaps
        .iter()
        .enumerate()
        .map(|(index, cubemap)| (normalize_name_key(&cubemap.name), index as u32))
        .collect();
    let mut synthetic_seen: HashSet<String> = HashSet::new();

    for chunk in chunks.iter_mut().chain(
        sky.as_mut()
            .map(|sky| sky.chunks.iter_mut())
            .into_iter()
            .flatten(),
    ) {
        let Some(raw_material) = chunk.material.clone() else {
            continue;
        };
        // Synthetic world material names carry the cubemap origin that
        // VRAD baked this face against; remember it before retargeting.
        let synthetic_origin = synthetic_material_origin(&raw_material);
        let material = if is_synthetic_material_name(&raw_material) {
            let seen_key = normalize_name_key(&raw_material);
            match synthetic_base_material(&raw_material) {
                Some(base) => {
                    if synthetic_seen.insert(seen_key) {
                        stats.synthetic_retargeted += 1;
                    }
                    base.to_string()
                }
                None => {
                    if synthetic_seen.insert(seen_key) {
                        stats.synthetic_skipped += 1;
                    }
                    continue;
                }
            }
        } else {
            raw_material
        };
        let key = normalize_name_key(&material);

        let cached = match by_material.get(&key) {
            Some(&cached) => cached,
            None => {
                let resolution = resolve(&material);
                if resolution.alpha_test.is_some() {
                    stats.alpha_tested_materials += 1;
                }
                if resolution.translucent {
                    stats.translucent_materials += 1;
                }
                let texture_index = resolution.texture.map(|tex| {
                    scene_texture_index(&mut *textures, &mut index_by_texture_name, &key, tex)
                });
                match texture_index {
                    Some(_) => stats.resolved += 1,
                    None => {
                        stats.missing += 1;
                        stats.missing_names.push(material.clone());
                    }
                }
                // Second texture dedupes into the same pool as bases.
                let texture2_index = resolution.texture2.map(|tex| {
                    scene_texture_index(
                        &mut *textures,
                        &mut index_by_texture_name,
                        &format!("{key}#texture2"),
                        tex,
                    )
                });
                if texture2_index.is_some() {
                    stats.texture2_materials += 1;
                }
                let envmap = resolution.envmap.and_then(|env| {
                    let explicit_cubemap = if env.local_cubemap {
                        None
                    } else {
                        let cubemap = env.cubemap?;
                        Some(scene_cubemap_index(
                            &mut *cubemaps,
                            &mut index_by_cubemap_name,
                            cubemap,
                        ))
                    };
                    let (mask_texture, mask_alpha) = match env.mask {
                        Some((tex, alpha)) => (
                            Some(scene_texture_index(
                                &mut *textures,
                                &mut index_by_texture_name,
                                &format!("{key}#envmapmask"),
                                tex,
                            )),
                            alpha,
                        ),
                        None => (None, false),
                    };
                    Some(CachedEnvmap {
                        local_cubemap: env.local_cubemap,
                        explicit_cubemap,
                        mask_texture,
                        mask_alpha,
                        tint: env.tint,
                        contrast: env.contrast,
                        saturation: env.saturation,
                        fresnel_reflection: env.fresnel_reflection,
                        light_scale: env.light_scale,
                        base_alpha_mask: env.base_alpha_mask,
                    })
                });
                let phong = resolution.phong.map(|ph| {
                    let exponent_texture = ph.exponent_texture.map(|tex| {
                        scene_texture_index(
                            &mut *textures,
                            &mut index_by_texture_name,
                            &format!("{key}#phongexp"),
                            tex,
                        )
                    });
                    CachedPhong {
                        exponent: ph.exponent,
                        exponent_factor: ph.exponent_factor,
                        exponent_texture,
                        tint: ph.tint,
                        boost: ph.boost,
                        fresnel_ranges: ph.fresnel_ranges,
                        albedo_tint: ph.albedo_tint,
                        albedo_boost: ph.albedo_boost,
                        base_alpha_mask: ph.base_alpha_mask,
                        invert_mask: ph.invert_mask,
                    }
                });
                if envmap.is_some() {
                    stats.envmap_materials += 1;
                }
                if phong.is_some() {
                    stats.phong_materials += 1;
                }
                let water = resolution.water.map(|mut water| {
                    let mut dedupe = |tex: Option<TextureData>, role: &str| {
                        tex.map(|tex| {
                            scene_texture_index(
                                &mut *textures,
                                &mut index_by_texture_name,
                                &format!("{key}#{role}"),
                                tex,
                            )
                        })
                    };
                    water.params.normal_map = dedupe(water.normal_map, "water_normal");
                    water.params.normal_map2 = dedupe(water.normal_map2, "water_normal2");
                    water.params.flow_map = dedupe(water.flow_map, "water_flow");
                    water.params
                });
                let detail = resolution.detail.map(|detail| {
                    let texture = scene_texture_index(
                        &mut *textures,
                        &mut index_by_texture_name,
                        &format!("{key}#detail"),
                        detail.texture,
                    );
                    DetailParams {
                        texture,
                        scale: detail.scale,
                        offset: detail.offset,
                        blend_factor: detail.blend_factor,
                        blend_mode: detail.blend_mode,
                        tint: detail.tint,
                    }
                });
                let bump = resolution.bump.map(|bump| {
                    let texture = scene_texture_index(
                        &mut *textures,
                        &mut index_by_texture_name,
                        &format!("{key}#bump"),
                        bump.texture,
                    );
                    BumpParams {
                        texture,
                        scale: bump.scale,
                        ssbump: bump.ssbump,
                        diffuse_bump: bump.diffuse_bump,
                    }
                });
                let self_illum = resolution.self_illum.map(|self_illum| {
                    let mask_texture = self_illum.mask.map(|tex| {
                        scene_texture_index(
                            &mut *textures,
                            &mut index_by_texture_name,
                            &format!("{key}#selfillummask"),
                            tex,
                        )
                    });
                    SelfIllumParams {
                        mask_texture,
                        mask_alpha: self_illum.mask_alpha,
                        base_alpha_mask: self_illum.base_alpha_mask,
                        color: self_illum.color,
                        fresnel: self_illum.fresnel,
                        fresnel_minmaxexp: self_illum.fresnel_minmaxexp,
                    }
                });
                let refract = resolution.refract.map(|refract| {
                    let mut params = refract.params;
                    params.tint_texture = refract.tint_texture.map(|tex| {
                        scene_texture_index(
                            &mut *textures,
                            &mut index_by_texture_name,
                            &format!("{key}#refracttint"),
                            tex,
                        )
                    });
                    params.normal_map = refract.normal_map.map(|tex| {
                        scene_texture_index(
                            &mut *textures,
                            &mut index_by_texture_name,
                            &format!("{key}#refractnormal"),
                            tex,
                        )
                    });
                    params
                });
                if detail.is_some() {
                    stats.detail_materials += 1;
                }
                if bump.is_some() {
                    stats.bump_materials += 1;
                }
                if self_illum.is_some() {
                    stats.self_illum_materials += 1;
                }
                if refract.is_some() {
                    stats.refract_materials += 1;
                }
                let cached = CachedMaterial {
                    texture_index,
                    texture2_index,
                    alpha_test: resolution.alpha_test,
                    translucent: resolution.translucent,
                    no_fog: resolution.no_fog,
                    additive: resolution.additive,
                    material_present: resolution.material_present,
                    envmap,
                    phong,
                    half_lambert: resolution.half_lambert,
                    vertex_lit: resolution.vertex_lit,
                    water,
                    detail,
                    bump,
                    self_illum,
                    refract,
                    unlit: resolution.unlit,
                    unlit_two_texture: resolution.unlit_two_texture,
                    tree_sway: resolution.tree_sway,
                    modulate: resolution.modulate,
                };
                by_material.insert(key, cached);
                cached
            }
        };
        chunk.texture = cached.texture_index;
        chunk.texture2 = cached.texture2_index;
        chunk.half_lambert = cached.half_lambert;
        chunk.vertex_lit = cached.vertex_lit;
        chunk.water = cached.water;
        chunk.detail = cached.detail;
        chunk.bump = cached.bump;
        chunk.self_illum = cached.self_illum;
        chunk.refract = cached.refract;
        chunk.unlit = cached.unlit;
        chunk.unlit_two_texture = cached.unlit_two_texture;
        chunk.tree_sway = cached.tree_sway;
        if cached.modulate {
            chunk.surface = SurfaceKind::DecalModulate;
        }
        if chunk.detail.is_some() {
            stats.detail_chunks += 1;
        }
        if chunk.bump.is_some() {
            stats.bump_chunks += 1;
        }
        if chunk.self_illum.is_some() {
            stats.self_illum_chunks += 1;
        }
        if chunk.refract.is_some() {
            stats.refract_chunks += 1;
        }
        if chunk.unlit {
            stats.unlit_chunks += 1;
        }
        if cached.texture2_index.is_some() {
            stats.texture2_resolved_chunks += 1;
        }
        if cached.material_present {
            // VMT-explicit `$alphatest` wins; without one the chunk
            // keeps its world-set threshold (detail-sprite cutout).
            if let Some(reference) = cached.alpha_test {
                chunk.alpha_test = Some(reference);
            } else if chunk.alpha_test.is_some() {
                stats.sprite_alpha_chunks += 1;
            }
            // `$additive` materials (volumetric god-ray shafts, glows)
            // blend additively in the translucent pass; never draw them
            // as opaque geometry.
            if cached.translucent || cached.additive {
                chunk.translucent = true;
            }
            // P7: material fog policy (`$nofog` wins over additive-black,
            // matching a disabled USE_FOG define in noclip).
            chunk.fog_mode = if cached.no_fog {
                FogMode::Disabled
            } else if cached.additive {
                FogMode::Additive
            } else {
                FogMode::Normal
            };
        }
        // Envmap: local `env_cubemap` picks the nearest resolved lump-42
        // sample (synthetic world origin, prop lighting origin, or
        // centroid); explicit `$envmap` names use their own cubemap.
        if let Some(env) = cached.envmap {
            let cubemap = if env.local_cubemap {
                let origin = synthetic_origin
                    .or(chunk.lighting_origin)
                    .unwrap_or_else(|| chunk_centroid(chunk));
                engine_core::scene::nearest_cubemap_sample(cubemap_samples, origin)
            } else {
                env.explicit_cubemap
            };
            if let Some(cubemap) = cubemap {
                chunk.envmap = Some(EnvmapParams {
                    cubemap,
                    mask_texture: env.mask_texture,
                    mask_alpha: env.mask_alpha,
                    tint: env.tint,
                    contrast: env.contrast,
                    saturation: env.saturation,
                    fresnel_reflection: env.fresnel_reflection,
                    light_scale: env.light_scale,
                    base_alpha_mask: env.base_alpha_mask,
                });
            }
        }
        if let Some(ph) = cached.phong {
            chunk.phong = Some(PhongParams {
                exponent: ph.exponent,
                exponent_factor: ph.exponent_factor,
                exponent_texture: ph.exponent_texture,
                tint: ph.tint,
                boost: ph.boost,
                fresnel_ranges: ph.fresnel_ranges,
                albedo_tint: ph.albedo_tint,
                albedo_boost: ph.albedo_boost,
                base_alpha_mask: ph.base_alpha_mask,
                invert_mask: ph.invert_mask,
            });
        }
        // Material failed to resolve: alpha/translucent/fog untouched.
        if cached.texture_index.is_some() {
            stats.textured_chunks += 1;
        }
        if cached.alpha_test.is_some() {
            stats.alpha_tested_chunks += 1;
        }
        if cached.translucent {
            stats.translucent_chunks += 1;
        }
        if chunk.envmap.is_some() {
            stats.envmap_chunks += 1;
        }
        if chunk.phong.is_some() {
            stats.phong_chunks += 1;
        }
        if chunk.half_lambert {
            stats.half_lambert_chunks += 1;
        }
        if chunk.vertex_lit {
            stats.vertex_lit_chunks += 1;
        }
    }

    let all_chunks = chunks.iter().chain(
        sky.as_ref()
            .map(|sky| sky.chunks.iter())
            .into_iter()
            .flatten(),
    );
    stats.translucent_flagged_chunks = all_chunks.clone().filter(|c| c.translucent).count();
    stats.blend_chunks = all_chunks.clone().filter(|c| !c.blend.is_empty()).count();
    stats.blend_vertices = all_chunks.map(|c| c.blend.len()).sum();
    stats.textures = textures.len();
    stats.texture_bytes = textures.iter().map(|tex| tex.rgba8.len()).sum();
    stats
}

/// Mip 0 of a decoded VTF as upload-ready [`TextureData`] named
/// `texture_path` — the same conversion `engine-assets` applies for
/// `$basetexture` (Rgba8 as-is; HDR f32 clamped/rounded to 8-bit), used
/// here for `$basetexture2` values that name a bare texture with no
/// companion `.vmt` (e.g. coast's `nature/sandfloor009a`, where
/// `texture_data` on the name finds no material but the `.vtf` exists).
fn texture_data_from_vtf_image(texture_path: &str, image: &asset_vtf::VtfImage) -> TextureData {
    engine_assets::texture_data_from_vtf(texture_path, image)
}

/// Load a normalized `materials/<name>.vtf` texture path directly as
/// upload-ready [`TextureData`] (full mip chain + HDR preservation).
fn load_texture_data(db: &AssetDb, path: &str) -> Option<TextureData> {
    let image = db.texture(path).ok().flatten()?;
    Some(texture_data_from_vtf_image(path, &image))
}

/// Resolve a `$basetexture2` value to upload-ready texture data:
/// `$basetexture2` names a *texture*, so decode its `.vtf` directly
/// (via the material's normalized `$basetexture2` path); fall back to
/// `texture_data(base2)` for the materials whose same-named `.vmt`
/// carries that texture as its `$basetexture`. `None` when neither
/// resolves (chunks then keep `texture2 = None` and show the base).
fn texture2_texture_data(
    db: &AssetDb,
    base_texture2: &str,
    texture_path: Option<&str>,
) -> Option<TextureData> {
    if let Some(path) = texture_path {
        if let Some(image) = db.texture(path).ok().flatten() {
            return Some(texture_data_from_vtf_image(path, &image));
        }
    }
    db.texture_data(base_texture2).ok().flatten()
}

/// Resolve one material name against the content database (base texture +
/// VMT flags + optional second/envmap/phong/detail/bump/selfillum/refract/
/// water stages). Pure with respect to `AssetDb` (which is Sync and caches
/// decoded assets), so distinct materials can be resolved in parallel.
fn resolve_material_resolution(db: &AssetDb, name: &str) -> MaterialResolution {
    // Corrupt/missing assets are misses (flat colour), not fatal:
    // one bad VMT/VTF must not abort the whole map. `AssetDb`
    // caches parsed VMTs, so `material()` after `texture_data()`
    // (which parses the same VMT) does not re-read/re-parse it;
    // `wire_textures_with` additionally resolves each distinct
    // material name exactly once, flags included.
    // `is_translucent()` covers `$translucent`/`$additive` and
    // the Water/Refract shader kinds.
    let material = db.material(name).ok().flatten();
    let is_water_shader = material
        .as_ref()
        .is_some_and(|m| m.shader_kind() == asset_vmt::ShaderKind::Water);
    // Source Water VMTs carry no `$basetexture` (their look comes
    // from the scene refraction copy + fog + reflections). Wire a
    // 1x1 white fallback so water chunks take the textured water
    // pipeline (water.wgsl) instead of the flat P18 fallback.
    let texture = db.texture_data(name).ok().flatten().or_else(|| {
        is_water_shader.then(|| TextureData {
            name: "materials/__water_white.vtf".to_string(),
            width: 1,
            height: 1,
            rgba8: vec![255, 255, 255, 255],
            mips: Vec::new(),
        })
    });
    // Blend target: the (cached) VMT's `$basetexture2`, resolved
    // once per distinct material like everything else here.
    let texture2 = material.as_ref().and_then(|material| {
        if engine_assets::is_unlit_two_texture(material) {
            let path = engine_assets::unlit_texture2(material)?;
            return load_texture_data(db, &path);
        }
        let base_texture2 = material.base_texture2()?;
        let texture_path = material.texture_path("$basetexture2");
        texture2_texture_data(db, base_texture2, texture_path.as_deref())
    });
    let envmap = material.as_ref().and_then(|material| {
        let settings = engine_assets::envmap_settings(material)?;
        let mask = settings.mask_texture.as_deref().and_then(|path| {
            let image = db.texture(path).ok().flatten()?;
            Some((
                texture_data_from_vtf_image(path, &image),
                settings.mask_alpha,
            ))
        });
        let cubemap = if settings.local_cubemap {
            None
        } else {
            // Explicit envmap names must resolve to a cubemap VTF;
            // spherical envmaps are ignored (noclip rule).
            match db.cubemap(&settings.env_map) {
                Ok(Some(cubemap)) => Some(cubemap),
                _ => return None,
            }
        };
        Some(EnvmapResolution {
            local_cubemap: settings.local_cubemap,
            cubemap,
            mask,
            tint: settings.tint,
            contrast: settings.contrast,
            saturation: settings.saturation,
            fresnel_reflection: settings.fresnel_reflection,
            light_scale: settings.light_scale,
            base_alpha_mask: settings.base_alpha_mask,
        })
    });
    let phong = material.as_ref().and_then(|material| {
        let settings = engine_assets::phong_settings(material)?;
        let exponent_texture = settings.exponent_texture.as_deref().and_then(|path| {
            let image = db.texture(path).ok().flatten()?;
            Some(texture_data_from_vtf_image(path, &image))
        });
        Some(PhongResolution {
            exponent: settings.exponent,
            exponent_factor: settings.exponent_factor,
            exponent_texture,
            tint: settings.tint,
            boost: settings.boost,
            fresnel_ranges: settings.fresnel_ranges,
            albedo_tint: settings.albedo_tint,
            albedo_boost: settings.albedo_boost,
            base_alpha_mask: settings.base_alpha_mask,
            invert_mask: settings.invert_mask,
        })
    });
    let detail = material.as_ref().and_then(|material| {
        let settings = engine_assets::detail_settings(material)?;
        let texture = load_texture_data(db, &settings.texture)?;
        Some(DetailResolution {
            texture,
            scale: settings.scale,
            offset: settings.offset,
            blend_factor: settings.blend_factor,
            blend_mode: settings.blend_mode,
            tint: settings.tint,
        })
    });
    let bump = material.as_ref().and_then(|material| {
        let settings = engine_assets::bump_settings(material)?;
        let texture = load_texture_data(db, &settings.texture)?;
        Some(BumpResolution {
            texture,
            scale: settings.scale,
            ssbump: settings.ssbump,
            diffuse_bump: settings.diffuse_bump,
        })
    });
    let self_illum = material.as_ref().and_then(|material| {
        let settings = engine_assets::self_illum_settings(material)?;
        let mask = settings
            .mask_texture
            .as_deref()
            .and_then(|path| load_texture_data(db, path));
        let base_alpha_mask = mask.is_none() || settings.base_alpha_mask;
        Some(SelfIllumResolution {
            mask,
            mask_alpha: settings.mask_alpha,
            base_alpha_mask,
            color: settings.color,
            fresnel: settings.fresnel,
            fresnel_minmaxexp: settings.fresnel_minmaxexp,
        })
    });
    let refract = material.as_ref().and_then(|material| {
        let settings = engine_assets::refract_settings(material)?;
        let tint_texture = settings
            .tint_texture
            .as_deref()
            .and_then(|path| load_texture_data(db, path));
        let normal_map = settings
            .normal_map
            .as_deref()
            .and_then(|path| load_texture_data(db, path));
        let params = RefractParams {
            amount: settings.amount,
            tint: settings.tint,
            blur: settings.blur,
            tint_texture: None,
            normal_map: None,
            local_refract: settings.local_refract,
        };
        Some(RefractResolution {
            params,
            tint_texture,
            normal_map,
        })
    });
    let half_lambert = material
        .as_ref()
        .is_some_and(engine_assets::is_half_lambert);
    let vertex_lit = material.as_ref().is_some_and(engine_assets::is_vertex_lit);
    let unlit = material.as_ref().is_some_and(engine_assets::is_unlit);
    let unlit_two_texture = material
        .as_ref()
        .is_some_and(engine_assets::is_unlit_two_texture);
    let tree_sway = material.as_ref().is_some_and(engine_assets::is_tree_sway);
    let modulate = material
        .as_ref()
        .is_some_and(|m| m.shader_kind() == asset_vmt::ShaderKind::Modulate);
    let water = material
        .as_ref()
        .and_then(engine_assets::water_settings)
        .map(|settings| {
            let load = |path: Option<String>| {
                path.and_then(|path| {
                    let image = db.texture(&path).ok().flatten()?;
                    Some(texture_data_from_vtf_image(&path, &image))
                })
            };
            let params = WaterParams {
                normal_map: None,
                normal_map2: None,
                flow_map: None,
                refract_amount: settings.refract_amount,
                refract_tint: settings.refract_tint,
                reflect_amount: settings.reflect_amount,
                reflect_tint: settings.reflect_tint,
                fog_enabled: settings.fog_enabled,
                fog_color: settings.fog_color,
                fog_start: settings.fog_start,
                fog_end: settings.fog_end,
                scroll1: settings.scroll1.unwrap_or([0.015, 0.011]),
                scroll2: settings.scroll2.unwrap_or([-0.012, 0.017]),
                normal_scale: settings.normal_scale,
                cheap_start: settings.cheap_start,
                cheap_end: settings.cheap_end,
                force_cheap: settings.force_cheap,
                force_envmap: settings.force_envmap,
                blur_refract: settings.blur_refract,
                above_water: settings.above_water,
                flow_bump_strength: settings.flow_bump_strength,
                flow_time_interval: settings.flow_time_interval,
                flow_scroll_distance: settings.flow_scroll_distance,
            };
            WaterResolution {
                normal_map: load(settings.normal_map),
                normal_map2: load(settings.normal_map2),
                flow_map: load(settings.flow_map),
                params,
            }
        });
    MaterialResolution {
        texture,
        texture2,
        alpha_test: material.as_ref().and_then(|material| {
            alpha_test_from_flags(material.is_alpha_tested(), material.alpha_test_reference())
        }),
        translucent: material.as_ref().is_some_and(|m| m.is_translucent()),
        no_fog: material.as_ref().is_some_and(|m| m.is_no_fog()),
        additive: material.as_ref().is_some_and(|m| m.is_additive()),
        material_present: material.is_some(),
        envmap,
        phong,
        half_lambert,
        vertex_lit,
        water,
        detail,
        bump,
        self_illum,
        refract,
        unlit,
        unlit_two_texture,
        tree_sway,
        modulate,
    }
}

/// Collect every distinct material referenced by the scene (after synthetic
/// VRAD-material retargeting) and resolve them in parallel across worker
/// threads. Calls are deterministic; the returned map is consumed by
/// [`wire_textures_with`] in chunk order.
fn preload_material_resolutions(
    scene: &RenderScene,
    db: &AssetDb,
) -> HashMap<String, MaterialResolution> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut names: Vec<String> = Vec::new();
    let chunks = scene.chunks.iter().chain(
        scene
            .sky
            .as_ref()
            .map(|sky| sky.chunks.iter())
            .into_iter()
            .flatten(),
    );
    for chunk in chunks {
        let Some(raw) = chunk.material.as_deref() else {
            continue;
        };
        let material = if is_synthetic_material_name(raw) {
            match synthetic_base_material(raw) {
                Some(base) => base.to_string(),
                None => continue,
            }
        } else {
            raw.to_string()
        };
        let key = normalize_name_key(&material);
        if seen.insert(key) {
            names.push(material);
        }
    }
    let mut resolved: HashMap<String, MaterialResolution> = HashMap::with_capacity(names.len());
    if names.is_empty() {
        return resolved;
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8)
        .min(names.len());
    if workers <= 1 {
        for name in &names {
            let resolution = resolve_material_resolution(db, name);
            resolved.insert(normalize_name_key(name), resolution);
        }
        return resolved;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let batches: Vec<Vec<(String, MaterialResolution)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(name) = names.get(index) else {
                            break;
                        };
                        let resolution = resolve_material_resolution(db, name);
                        local.push((normalize_name_key(name), resolution));
                    }
                    local
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|handle| handle.join().ok())
            .collect()
    });
    for batch in batches {
        resolved.extend(batch);
    }
    resolved
}

/// Wire textures from an opened content database, or force the M1 flat
/// look with `no_textures` (all chunk textures `None`, no resolution at
/// all). A missing database (no content root / open failure, handled by
/// the caller) resolves nothing: every non-synthetic material counts as
/// missing and stays flat, rather than aborting the map load.
fn wire_textures(
    scene: &mut RenderScene,
    db: Option<&AssetDb>,
    no_textures: bool,
) -> MaterialStats {
    if no_textures {
        scene.textures.clear();
        scene.cubemaps.clear();
        scene.cubemap_samples.clear();
        // Split borrows: clear texture links on main world and 3D sky
        // chunks alike (3D sky chunks still render flat debug colours).
        let RenderScene { chunks, sky, .. } = scene;
        for chunk in chunks.iter_mut().chain(
            sky.as_mut()
                .map(|sky| sky.chunks.iter_mut())
                .into_iter()
                .flatten(),
        ) {
            chunk.texture = None;
            chunk.texture2 = None;
            chunk.alpha_test = None;
            chunk.envmap = None;
            chunk.phong = None;
            chunk.half_lambert = false;
            chunk.vertex_lit = false;
            chunk.water = None;
            chunk.detail = None;
            chunk.bump = None;
            chunk.self_illum = None;
            chunk.refract = None;
            chunk.unlit = false;
            chunk.unlit_two_texture = false;
            chunk.tree_sway = false;
        }
        // Blend weights are producer data, not texture wiring: the
        // counts still describe the scene even in the flat look.
        let all_chunks = scene.chunks.iter().chain(
            scene
                .sky
                .as_ref()
                .map(|sky| sky.chunks.iter())
                .into_iter()
                .flatten(),
        );
        let blend_chunks = all_chunks.clone().filter(|c| !c.blend.is_empty()).count();
        let blend_vertices = all_chunks.clone().map(|c| c.blend.len()).sum();
        let total_chunks = all_chunks.count();
        return MaterialStats {
            total_chunks,
            blend_chunks,
            blend_vertices,
            no_textures: true,
            ..MaterialStats::default()
        };
    }
    match db {
        Some(db) => {
            let mut resolved = preload_material_resolutions(scene, db);
            wire_textures_with(scene, |name| {
                resolved
                    .remove(&normalize_name_key(name))
                    .unwrap_or_default()
            })
        }
        None => wire_textures_with(scene, |_| MaterialResolution::default()),
    }
}

// ---------------------------------------------------------------------------
// Sky faces, fog, and A/B flags (M7 app half)
// ---------------------------------------------------------------------------

/// 2D-sky face suffixes in `SkyDesc.faces` order (rt, lf, bk, ft, up, dn).
/// Appended directly to the sky base name with no separator
/// (`docs/FORMATS.md` §12: `materials/skybox/<skyname>rt.vmt`, ...).
const SKY_FACE_SUFFIXES: [&str; 6] = ["rt", "lf", "bk", "ft", "up", "dn"];

/// Outcome of resolving the six sky faces.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct SkyStats {
    /// `SkyDesc.material_base` as carried by the scene (world strips
    /// any `_hdr` suffix; empty when there is no sky or no skyname).
    base: String,
    /// Faces with a resolved texture index (0..=6).
    resolved: usize,
    /// Resolved faces uploaded through the linear HDR float path
    /// (`$hdrcompressedtexture` decode or non-white `$color` tint).
    hdr_faces: usize,
}

/// `base` without a trailing `_hdr` (case-insensitive); unchanged
/// when there is no such suffix.
fn sky_base_without_hdr(base: &str) -> &str {
    if base.len() >= 4
        && base
            .get(base.len() - 4..)
            .is_some_and(|tail| tail.eq_ignore_ascii_case("_hdr"))
    {
        &base[..base.len() - 4]
    } else {
        base
    }
}

/// Sky base candidates in resolution order: the `_hdr`-stripped base
/// first, then the raw base, then the base with `_hdr` appended
/// (deduplicated). Verified against the shipped install: for
/// `sky_day01_01` both `skybox/sky_day01_01rt.vmt` and
/// `skybox/sky_day01_01_hdrrt.vmt` (and their VTFs) exist, as do the
/// `sky_day02_02*` pair used by `d2_coast_01`; `docs/FORMATS.md` §12
/// notes suffixes append without a separator (`…_hdrrt`). The world
/// layer already strips `_hdr` into `material_base`, so the raw
/// candidate is usually identical to the first and the appended
/// `_hdr` candidate is the live fallback.
fn sky_candidate_bases(base: &str) -> Vec<String> {
    let mut normalized = base.trim().replace('\\', "/");
    while let Some(rest) = normalized.strip_prefix('/') {
        normalized = rest.to_string();
    }
    if let Some(rest) = normalized.strip_prefix("materials/") {
        normalized = rest.to_string();
    }
    if let Some(rest) = normalized.strip_prefix("skybox/") {
        normalized = rest.to_string();
    }
    let without_hdr = sky_base_without_hdr(&normalized).to_string();
    let mut candidates = vec![without_hdr.clone()];
    if normalized != without_hdr && !candidates.contains(&normalized) {
        candidates.push(normalized);
    }
    let with_hdr = format!("{without_hdr}_hdr");
    if !candidates.contains(&with_hdr) {
        candidates.push(with_hdr);
    }
    candidates
}

/// Material names to try for one sky face, in order:
/// `skybox/<candidate_base><suffix>` per [`sky_candidate_bases`].
#[cfg(test)]
fn sky_face_material_candidates(base: &str, suffix: &str) -> Vec<String> {
    sky_candidate_bases(base)
        .into_iter()
        .map(|candidate| format!("skybox/{candidate}{suffix}"))
        .collect()
}

/// Resolve sky faces through `resolve(material_name) -> Option<TextureData>`:
/// each face tries its candidates in order, resolved textures are
/// appended to `scene.textures` deduped by (normalized) texture name
/// against both pre-existing entries and earlier faces, and
/// `sky.faces[i]` is set to the winning index. Faces that resolve
/// nothing stay `None`. A missing/empty base resolves nothing.
#[cfg(test)]
fn resolve_sky_faces_with<F>(scene: &mut RenderScene, mut resolve: F) -> SkyStats
where
    F: FnMut(&str) -> Option<TextureData>,
{
    let Some(mut sky) = scene.sky.take() else {
        return SkyStats::default();
    };
    let base = sky.material_base.trim().to_string();
    let mut stats = SkyStats {
        base: base.clone(),
        resolved: 0,
        hdr_faces: 0,
    };
    sky.faces = [None; 6];
    if !base.is_empty() {
        // Pre-existing textures (e.g. already wired by name) are shared.
        let mut index_by_texture_name: HashMap<String, u32> = HashMap::new();
        for (index, texture) in scene.textures.iter().enumerate() {
            if !texture.name.is_empty() {
                index_by_texture_name
                    .entry(normalize_name_key(&texture.name))
                    .or_insert_with(|| u32::try_from(index).expect("texture count fits u32"));
            }
        }
        for (face, suffix) in SKY_FACE_SUFFIXES.iter().enumerate() {
            for candidate in sky_face_material_candidates(&base, suffix) {
                let Some(texture) = resolve(&candidate) else {
                    continue;
                };
                let texture_key = if texture.name.is_empty() {
                    normalize_name_key(&candidate)
                } else {
                    normalize_name_key(&texture.name)
                };
                let index = match index_by_texture_name.get(&texture_key) {
                    Some(&existing) => existing,
                    None => {
                        let new_index =
                            u32::try_from(scene.textures.len()).expect("texture count fits u32");
                        index_by_texture_name.insert(texture_key, new_index);
                        scene.textures.push(texture);
                        new_index
                    }
                };
                sky.faces[face] = Some(index);
                stats.resolved += 1;
                break;
            }
        }
    }
    scene.sky = Some(sky);
    stats
}

/// HDR-preferred per-face material candidates (P20): `_hdr` material
/// variants first, then the plain LDR names, deduplicated. Each candidate
/// is still resolved independently per face so a missing HDR face falls
/// back to its LDR material without affecting the other five faces.
fn sky_face_material_candidates_hdr(base: &str, suffix: &str) -> Vec<String> {
    let mut bases = sky_candidate_bases(base);
    bases.sort_by_key(|candidate| {
        if candidate
            .get(candidate.len().saturating_sub(4)..)
            .is_some_and(|tail| tail.eq_ignore_ascii_case("_hdr"))
        {
            0
        } else {
            1
        }
    });
    bases
        .into_iter()
        .map(|candidate| format!("skybox/{candidate}{suffix}"))
        .collect()
}

/// Resolve each sky face independently from a content database, trying
/// HDR materials first (`sky` shader `$hdrcompressedtexture` decoded to
/// linear `rgb * a * 8 * $color`, or `$hdrbasetexture`) and falling back
/// per face to the LDR material (`$basetexture`). Resolved textures are
/// appended deduped by normalized texture name like
/// [`resolve_sky_faces_with`]. Faces resolving nothing stay `None`.
fn resolve_sky_faces_from_db(scene: &mut RenderScene, db: &AssetDb) -> SkyStats {
    let Some(mut sky) = scene.sky.take() else {
        return SkyStats::default();
    };
    let base = sky.material_base.trim().to_string();
    let mut stats = SkyStats {
        base: base.clone(),
        resolved: 0,
        hdr_faces: 0,
    };
    sky.faces = [None; 6];
    if !base.is_empty() {
        let mut index_by_texture_name: HashMap<String, u32> = HashMap::new();
        for (index, texture) in scene.textures.iter().enumerate() {
            if !texture.name.is_empty() {
                index_by_texture_name
                    .entry(normalize_name_key(&texture.name))
                    .or_insert_with(|| u32::try_from(index).expect("texture count fits u32"));
            }
        }
        for (face, suffix) in SKY_FACE_SUFFIXES.iter().enumerate() {
            for candidate in sky_face_material_candidates_hdr(&base, suffix) {
                let Some(texture) = engine_assets::load_sky_face_texture(db, &candidate) else {
                    continue;
                };
                let is_hdr = texture.mips.first().is_some_and(|mip| {
                    matches!(mip.data, engine_core::scene::TextureLevelData::Rgba32F(_))
                });
                let texture_key = if texture.name.is_empty() {
                    normalize_name_key(&candidate)
                } else {
                    normalize_name_key(&texture.name)
                };
                let index = match index_by_texture_name.get(&texture_key) {
                    Some(&existing) => existing,
                    None => {
                        let new_index =
                            u32::try_from(scene.textures.len()).expect("texture count fits u32");
                        index_by_texture_name.insert(texture_key, new_index);
                        scene.textures.push(texture);
                        new_index
                    }
                };
                sky.faces[face] = Some(index);
                stats.resolved += 1;
                if is_hdr {
                    stats.hdr_faces += 1;
                }
                break;
            }
        }
    }
    scene.sky = Some(sky);
    stats
}

/// Resolve sky faces from a content database. Skipped (faces stay
/// `None`, the `SkyDesc` itself is kept) under `--no-textures`; the
/// caller clears the whole sky under `--no-sky` via
/// [`apply_ab_flags`]. No database resolves nothing.
fn resolve_sky_faces(
    scene: &mut RenderScene,
    db: Option<&AssetDb>,
    no_textures: bool,
    no_sky: bool,
) -> SkyStats {
    let base = scene
        .sky
        .as_ref()
        .map(|sky| sky.material_base.trim().to_string())
        .unwrap_or_default();
    if no_sky || no_textures {
        return SkyStats {
            base,
            resolved: 0,
            hdr_faces: 0,
        };
    }
    match db {
        Some(db) => resolve_sky_faces_from_db(scene, db),
        None => SkyStats {
            base,
            resolved: 0,
            hdr_faces: 0,
        },
    }
}

/// The `sky: <base> faces resolved K/6` line, noting `--no-sky` /
/// `--no-textures` when resolution was skipped.
fn sky_log_line(stats: &SkyStats, no_sky: bool, no_textures: bool) -> String {
    if stats.base.is_empty() {
        return if no_sky {
            "sky: none (--no-sky)".to_string()
        } else {
            "sky: none".to_string()
        };
    }
    let mut line = format!("sky: {} faces resolved {}/6", stats.base, stats.resolved);
    if stats.hdr_faces > 0 {
        line.push_str(&format!(" ({} HDR-compressed)", stats.hdr_faces));
    }
    if no_sky {
        line.push_str(" (--no-sky)");
    } else if no_textures {
        line.push_str(" (--no-textures)");
    }
    line
}

/// The `fog: color (r,g,b) start..end density` line, or `fog: none`
/// (absent/disabled params, or `--no-fog`).
fn fog_log_line(fog: Option<&FogParams>, no_fog: bool) -> String {
    if no_fog {
        return "fog: none (--no-fog)".to_string();
    }
    match fog {
        Some(params) if params.enabled => format!(
            "fog: color ({:.3}, {:.3}, {:.3}) {:.1}..{:.1} density {:.3}",
            params.color[0],
            params.color[1],
            params.color[2],
            params.start,
            params.end,
            params.max_density
        ),
        _ => "fog: none".to_string(),
    }
}

/// Clear `scene.sky` / `scene.fog` for the `--no-sky` / `--no-fog`
/// A/B flags. Applied after resolution so stats/logs can still
/// report what was disabled.
fn apply_ab_flags(scene: &mut RenderScene, no_sky: bool, no_fog: bool) {
    if no_sky {
        scene.sky = None;
    }
    if no_fog {
        scene.fog = None;
        // A/B `--no-fog` disables per-volume and underwater fog as well.
        scene.fog_volumes.clear();
        scene.underwater_volumes.clear();
    }
}

/// One-line scene summary printed after sky/fog resolution: sky
/// faces resolved, fog on/off, water chunks (`surface == Water`),
/// translucent chunks, and the overlay-ish subset (translucent
/// non-water chunks — overlays are emitted as translucent chunks;
/// water goes through the `surface` pass instead).
fn scene_stats_line(
    scene: &RenderScene,
    sky_faces_resolved: usize,
    no_sky: bool,
    no_fog: bool,
    no_textures: bool,
) -> String {
    let fog_on = scene.fog.as_ref().is_some_and(|fog| fog.enabled);
    let water_chunks = scene
        .chunks
        .iter()
        .filter(|chunk| chunk.surface == SurfaceKind::Water)
        .count();
    let translucent_chunks = scene
        .chunks
        .iter()
        .filter(|chunk| chunk.translucent)
        .count();
    let overlay_ish_chunks = scene
        .chunks
        .iter()
        .filter(|chunk| chunk.translucent && chunk.surface != SurfaceKind::Water)
        .count();
    let mut line = format!(
        "stats: sky faces {sky_faces_resolved}/6; fog {}; water chunks: {water_chunks}; \
         translucent chunks: {translucent_chunks}; overlay-ish translucent chunks: {overlay_ish_chunks}",
        if fog_on { "on" } else { "off" },
    );
    if no_sky {
        line.push_str("; sky disabled (--no-sky)");
    }
    if no_fog {
        line.push_str("; fog disabled (--no-fog)");
    }
    if no_textures {
        line.push_str("; textures disabled (--no-textures)");
    }
    line
}

// ---------------------------------------------------------------------------
// Static props (M5c): `prps` baked props -> separate MeshChunks
// ---------------------------------------------------------------------------

/// Outcome of spawning one map's baked static props.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PropStats {
    /// Prop instances placed into the scene.
    spawned: usize,
    /// Prop instances skipped: absent/empty model name, or any of the
    /// model files missing/unparseable. Never aborts the map load.
    missing: usize,
    /// Distinct models successfully loaded (the cache size that parsed).
    distinct_models: usize,
    /// Triangles appended by spawned props.
    triangles: usize,
    /// Prop instances given an OBB collider in the collision world
    /// (fallback only: solid props with neither `.phy` hulls nor render
    /// triangles).
    collision_obbs: usize,
    /// Convex collision hulls added from `.phy` VPHY compact surfaces
    /// (one collider per convex ledge; props may contribute many).
    collision_hulls: usize,
    /// Solid prop instances that fell back to render-mesh triangle
    /// collision because no `.phy` hulls were available.
    collision_mesh_props: usize,
    /// Triangles added to the collision world from those fallback props.
    collision_mesh_triangles: usize,
    /// Props carrying nonzero `flags` or fade distances (logged only:
    /// fade/shadow flag handling is not implemented).
    flagged: usize,
}

impl PropStats {
    /// The `props: N spawned, M missing models (...); props unlit` line.
    fn log_line(&self, elapsed: Duration) -> String {
        format!(
            "props: {} spawned, {} missing models ({} distinct models loaded, {} triangles, {:.1}ms); \
             leaf-ambient tinted; flags/fade ignored on {} props",
            self.spawned,
            self.missing,
            self.distinct_models,
            self.triangles,
            elapsed.as_secs_f64() * 1000.0,
            self.flagged,
        )
    }
}

/// Companion file paths for one `prps` model name: `(mdl, vvd, vtx
/// candidates)`. The name is normalized (lowercase, `/` separators);
/// the `.vvd` shares the `.mdl` stem, and `.vtx` candidates are tried
/// in dx90, sw, dx80 order. `None` for an empty name/stem.
fn prop_model_paths(model: &str) -> Option<(String, String, Vec<String>)> {
    let normalized = normalize_name_key(model);
    if normalized.is_empty() {
        return None;
    }
    let stem = normalized.strip_suffix(".mdl").unwrap_or(&normalized);
    if stem.is_empty() {
        return None;
    }
    let vtx_candidates = [".dx90.vtx", ".sw.vtx", ".dx80.vtx"]
        .iter()
        .map(|suffix| format!("{stem}{suffix}"))
        .collect();
    Some((format!("{stem}.mdl"), format!("{stem}.vvd"), vtx_candidates))
}

/// Load one prop model (LOD0 meshes) through the content database:
/// `<model>`, its `.vvd`, and the first present `.dx90`/`.sw`/`.dx80`
/// `.vtx`. `None` when any file is missing or the trio fails to parse.
#[cfg(test)]
fn load_prop_model(db: &AssetDb, model: &str) -> Option<Vec<asset_mdl::ModelMesh>> {
    let (mdl_path, vvd_path, vtx_candidates) = prop_model_paths(model)?;
    let mdl = db.read(&mdl_path).ok()?;
    let vvd = db.read(&vvd_path).ok()?;
    let vtx = vtx_candidates
        .iter()
        .find_map(|candidate| db.read(candidate).ok())?;
    asset_mdl::load_meshes(&mdl, &vvd, &vtx).ok()
}

/// Load one prop's Source VPhysics collision model (`<stem>.phy`),
/// parsed into convex hulls in Source model space. `None` when the file
/// is absent or not a supported VPHY/IVP compact surface; callers then
/// fall back to render-mesh triangle collision (or a tight box).
fn load_prop_phy(db: &AssetDb, model: &str) -> Option<asset_mdl::PhyCollision> {
    let (mdl_path, _, _) = prop_model_paths(model)?;
    let stem = mdl_path.strip_suffix(".mdl")?;
    let phy_bytes = db.read(&format!("{stem}.phy")).ok()?;
    asset_mdl::phy::parse(&phy_bytes).ok()
}

/// Local-space AABB over every vertex of a model's meshes
/// (finite positions only); `None` when the model has none.
#[cfg(test)]
fn model_local_bounds(meshes: &[asset_mdl::ModelMesh]) -> Option<(Vec3, Vec3)> {
    let mut mins = Vec3::splat(f32::INFINITY);
    let mut maxs = Vec3::splat(f32::NEG_INFINITY);
    let mut seen = false;
    for mesh in meshes {
        for position in &mesh.positions {
            let vertex = Vec3::from_array(*position);
            if !vertex.is_finite() {
                continue;
            }
            mins = mins.min(vertex);
            maxs = maxs.max(vertex);
            seen = true;
        }
    }
    seen.then_some((mins, maxs))
}

/// Append one `MeshChunk` per mesh per `prps` prop, transformed into
/// world space (`R(angles) * local + origin`, `R` from
/// [`engine_world::entity_angle_matrix`]), and — when `collision`
/// is given — add one OBB collider per prop instance (the model's
/// cached local AABB transformed by the prop pose) tagged
/// `Prop(prop_index)`. Parsed meshes are cached by
/// normalized model path — `load_model` runs at most once per distinct
/// model (failures cached too) — and cloned per instance. Skin is
/// ignored for now; `flags`/fade distances are only counted for the
/// log line. Props stay in their own chunks (never merged into world
/// chunks) so texture wiring and future per-prop culling see them
/// separately.
///
/// Leaf-ambient lighting comes from `lighting`, which receives the
/// whole prop (so it can pick the baked `lighting_origin` when
/// flag 0x02 is set, else `origin`) and returns
/// `(tint, ambient)`: `tint` is the clamped flat colour kept in
/// `MeshChunk.color`, and `ambient` (when the leaf has samples)
/// drives `MeshChunk.tint = Some(ambient.average())` plus
/// per-vertex `vertex_light` from the world-transformed MDL
/// normals. With no ambient cube, `tint` is the flat fallback and
/// `vertex_light` stays empty.
/// Spawn props with leaf-ambient lighting only (no direct sun), for tests
/// and callers that do not have an `env_sun`.
#[cfg(test)]
fn spawn_static_props_with<F, T>(
    scene: &mut RenderScene,
    collision: Option<&mut CollisionWorld>,
    prps: &asset_bsp::StaticProps,
    load_model: F,
    lighting: T,
) -> PropStats
where
    F: FnMut(&str) -> Option<Vec<asset_mdl::ModelMesh>>,
    T: Fn(&asset_bsp::StaticProp) -> ([f32; 3], Option<engine_world::lighting::AmbientCube>),
{
    spawn_static_props_with_loaders(
        scene,
        collision,
        prps,
        load_model,
        |_| None,
        lighting,
        None,
        None,
    )
}

#[cfg(test)]
#[allow(dead_code)]
fn spawn_static_props_with_sun<F, T>(
    scene: &mut RenderScene,
    collision: Option<&mut CollisionWorld>,
    prps: &asset_bsp::StaticProps,
    load_model: F,
    lighting: T,
    // Kept in the signature for callers/tests; the renderer now applies
    // direct sun per fragment from the scene's env_sun using each
    // vertex's normal (normal·sun / half-Lambert) instead of baking an
    // orientation-independent term into the prop's ambient tint.
    _sun: Option<([f32; 3], [f32; 3])>,
) -> PropStats
where
    F: FnMut(&str) -> Option<Vec<asset_mdl::ModelMesh>>,
    T: Fn(&asset_bsp::StaticProp) -> ([f32; 3], Option<engine_world::lighting::AmbientCube>),
{
    spawn_static_props_with_loaders(
        scene,
        collision,
        prps,
        load_model,
        |_| None,
        lighting,
        _sun,
        None,
    )
}

/// Internal prop spawner with separate render-mesh and `.phy` loaders.
/// Cached by normalized model key so each model's MDL trio and `.phy`
/// parse at most once.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn spawn_static_props_with_loaders<F, P, T>(
    scene: &mut RenderScene,
    mut collision: Option<&mut CollisionWorld>,
    prps: &asset_bsp::StaticProps,
    mut load_model: F,
    mut load_phy: P,
    lighting: T,
    _sun: Option<([f32; 3], [f32; 3])>,
    mut cull: Option<&mut SceneCull>,
) -> PropStats
where
    F: FnMut(&str) -> Option<Vec<asset_mdl::ModelMesh>>,
    P: FnMut(&str) -> Option<asset_mdl::PhyCollision>,
    T: Fn(&asset_bsp::StaticProp) -> ([f32; 3], Option<engine_world::lighting::AmbientCube>),
{
    let mut stats = PropStats::default();
    let mut cache: HashMap<String, Option<Vec<asset_mdl::ModelMesh>>> = HashMap::new();
    // Per-model local AABB for the final OBB fallback, computed once
    // from the parsed meshes (aligned with `cache` by model key).
    let mut bounds_cache: HashMap<String, Option<(Vec3, Vec3)>> = HashMap::new();
    // Per-model parsed `.phy` hulls (None = absent/unparseable -> render
    // mesh triangle fallback).
    let mut phy_cache: HashMap<String, Option<asset_mdl::PhyCollision>> = HashMap::new();
    for (prop_index, prop) in prps.props.iter().enumerate() {
        if prop.flags != 0 || prop.fade_min_dist != 0.0 || prop.fade_max_dist != 0.0 {
            stats.flagged += 1;
        }
        let _ = prop.skin; // skin family selection is out of scope for M5c
        let Some(model_name) = prps
            .dict
            .get(usize::from(prop.prop_type))
            .map(String::as_str)
            .filter(|name| !name.trim().is_empty())
        else {
            stats.missing += 1;
            continue;
        };
        let key = normalize_name_key(model_name);
        if key.is_empty() {
            stats.missing += 1;
            continue;
        }
        if !cache.contains_key(&key) {
            let loaded = load_model(model_name);
            let bounds = loaded.as_deref().and_then(model_local_bounds);
            bounds_cache.insert(key.clone(), bounds);
            cache.insert(key.clone(), loaded);
            phy_cache.insert(key.clone(), load_phy(model_name));
        }
        let Some(meshes) = cache.get(&key).and_then(Option::as_ref) else {
            stats.missing += 1;
            continue;
        };
        let rotation = engine_world::entity_angle_matrix(prop.angles);
        let rotation3 = glam::Mat3::from_mat4(rotation);
        let origin = Vec3::from_array(prop.origin);
        // Collision: Source skips props placed with `solid 0` (SOLID_NONE);
        // solid props use their `.phy` convex hulls (one collider per
        // convex ledge, exact for doorways/ship interiors), falling back to
        // the render mesh triangles when no `.phy` data parses, and only
        // then to a single tight model OBB.
        let source = CollisionSource::Prop(u32::try_from(prop_index).unwrap_or(u32::MAX));
        if prop.solid != 0
            && let Some(world) = collision.as_deref_mut()
        {
            let mut added_hulls = 0usize;
            if let Some(phy) = phy_cache.get(&key).and_then(Option::as_ref) {
                for hull in &phy.hulls {
                    let points: Vec<[f32; 3]> = hull
                        .points
                        .iter()
                        .map(|p| {
                            (rotation.transform_point3(Vec3::from_array(*p)) + origin).to_array()
                        })
                        .collect();
                    let planes: Vec<([f32; 3], f32)> = hull
                        .planes
                        .iter()
                        .map(|plane| {
                            let normal_world = rotation3 * Vec3::from_array(plane.normal);
                            let dist_world = plane.dist + normal_world.dot(origin);
                            (normal_world.to_array(), dist_world)
                        })
                        .collect();
                    if world.add_collision_hull(&planes, &points, source) {
                        added_hulls += 1;
                    }
                }
            }
            stats.collision_hulls += added_hulls;
            if added_hulls == 0 {
                // Fallback 1: render mesh triangles (accurate shell, grid
                // accelerated). Concatenate all meshes sharing one positions
                // array so a multi-material model stays one prop collider.
                let mut positions: Vec<[f32; 3]> = Vec::new();
                let mut indices: Vec<u32> = Vec::new();
                for mesh in meshes {
                    let base = u32::try_from(positions.len()).unwrap_or(u32::MAX);
                    positions.extend(mesh.positions.iter().map(|p| {
                        (rotation.transform_point3(Vec3::from_array(*p)) + origin).to_array()
                    }));
                    indices.extend(mesh.indices.iter().map(|i| i.saturating_add(base)));
                }
                let added = world.add_collision_mesh(&positions, &indices, source);
                if added > 0 {
                    stats.collision_mesh_props += 1;
                    stats.collision_mesh_triangles += added;
                } else if let Some(bounds) = bounds_cache.get(&key).copied().flatten() {
                    // Fallback 2: tight single OBB when the model has no
                    // usable mesh triangles at all.
                    let (local_mins, local_maxs) = bounds;
                    let local_center = (local_mins + local_maxs) * 0.5;
                    let half_extents = (local_maxs - local_mins) * 0.5;
                    let center = rotation.transform_point3(local_center) + origin;
                    if world.add_collision_obb(center, half_extents, rotation3, source) {
                        stats.collision_obbs += 1;
                    }
                }
            }
        }
        // Leaf ambient at the baked lighting origin (flag 0x02) or
        // the prop origin, resolved by the caller (which holds the
        // BSP). Source lights static props from the leaf's ambient
        // cube: flat `tint` is the cube average, and each vertex
        // gets the cube sampled along its world-space normal.
        let (prop_color, ambient) = lighting(prop);
        // Flat tint: leaf-ambient cube average (or the fallback tint when
        // the leaf has no samples). Direct sun is layered on in the
        // renderer per fragment from the vertex normals + `env_sun`
        // uniform, so shaded faces never receive an unconditional sun
        // boost and `vertex_lit` chunks use normal·sun (or half-Lambert).
        let chunk_tint = Some(ambient.map(|cube| cube.average()).unwrap_or(prop_color));
        let light_origin = if prop.flags & 0x02 != 0 {
            prop.lighting_origin
        } else {
            prop.origin
        };
        // M8 P38: PVS cluster union from the prop's prps leaf list;
        // missing/unusable leaf data falls back to always-visible-PVS
        // (frustum culling still applies to every prop chunk).
        let prop_clusters = cull
            .as_ref()
            .and_then(|cull| cull.world.clusters_for_leaves(prop.leaves(&prps.leaves)));
        for mesh in meshes {
            let positions: Vec<[f32; 3]> = mesh
                .positions
                .iter()
                .map(|p| (rotation.transform_point3(Vec3::from_array(*p)) + origin).to_array())
                .collect();
            // World-space vertex normals, parallel to `positions`: used
            // by the renderer for direct sun diffuse (normal·sun /
            // half-Lambert), envmap reflections and phong specular.
            let normals: Vec<[f32; 3]> = mesh
                .positions
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let local_normal = mesh.normals.get(i).copied().unwrap_or([0.0; 3]);
                    let world_normal = rotation3.mul_vec3(Vec3::from_array(local_normal));
                    if world_normal.is_finite() {
                        world_normal.to_array()
                    } else {
                        [0.0; 3]
                    }
                })
                .collect();
            // Per-vertex directional ambient cube, parallel to
            // `positions` (sun is added in-shader for vertex-lit chunks).
            let vertex_light: Vec<[f32; 3]> = match ambient {
                Some(cube) => normals
                    .iter()
                    .map(|normal| cube.directional(*normal))
                    .collect(),
                None => Vec::new(),
            };
            debug_assert!(
                vertex_light.is_empty() || vertex_light.len() == positions.len(),
                "prop vertex_light must stay parallel to positions"
            );
            stats.triangles += mesh.indices.len() / 3;
            let cull_meta = cull.is_some().then(|| {
                let cull_chunk = ChunkCull::from_positions(&positions);
                match &prop_clusters {
                    Some(clusters) if !clusters.is_empty() => {
                        cull_chunk.with_clusters(clusters.clone())
                    }
                    _ => cull_chunk.always_visible_pvs(),
                }
            });
            scene.chunks.push(MeshChunk {
                positions,
                uv: mesh.uv.clone(),
                lm_uv: Vec::new(),
                lightmap_page: None,
                indices: mesh.indices.clone(),
                color: prop_color,
                material: Some(mesh.material.clone()),
                texture: None,
                alpha_test: None,
                translucent: false,
                surface: engine_core::scene::SurfaceKind::Opaque,
                blend: Vec::new(),
                texture2: None,
                tint: chunk_tint,
                vertex_light,
                fog_mode: FogMode::Normal,
                normals,
                envmap: None,
                phong: None,
                half_lambert: false,
                vertex_lit: false,
                lighting_origin: Some(light_origin),
                water: None,
                detail: None,
                bump: None,
                self_illum: None,
                refract: None,
                unlit: false,
                unlit_two_texture: false,
                tree_sway: false,
                dynamic_lights: None,
            });
            if let (Some(cull), Some(meta)) = (cull.as_deref_mut(), cull_meta) {
                cull.chunks.push(meta);
            }
        }
        stats.spawned += 1;
    }
    stats.distinct_models = cache.values().filter(|m| m.is_some()).count();
    stats
}

/// Spawn a map's baked static props (`bsp.static_props()`) into the
/// scene. A missing/unparseable `prps` lump (or no content database)
/// yields zero spawned props with a warning, never a failed load.
#[cfg(test)]
fn spawn_static_props(
    scene: &mut RenderScene,
    collision: Option<&mut CollisionWorld>,
    bytes: &[u8],
    db: Option<&AssetDb>,
) -> PropStats {
    spawn_static_props_impl(scene, collision, bytes, db, None)
}

#[cfg(test)]
fn spawn_static_props_impl(
    scene: &mut RenderScene,
    collision: Option<&mut CollisionWorld>,
    bytes: &[u8],
    db: Option<&AssetDb>,
    cull: Option<&mut SceneCull>,
) -> PropStats {
    let bsp = match BspFile::parse(bytes) {
        Ok(bsp) => bsp,
        Err(e) => {
            eprintln!("warning: failed to parse BSP for static props ({e}); skipping");
            return PropStats::default();
        }
    };
    let prps = match bsp.static_props() {
        Ok(Some(prps)) => prps,
        Ok(None) => return PropStats::default(),
        Err(e) => {
            eprintln!("warning: failed to parse prps static props ({e}); skipping");
            return PropStats::default();
        }
    };
    spawn_static_props_with_loaders(
        scene,
        collision,
        &prps,
        |model| db.and_then(|db| load_prop_model(db, model)),
        |model| db.and_then(|db| load_prop_phy(db, model)),
        |prop| {
            // Baked lighting origin (flag 0x02) or the prop origin.
            let light_origin = if prop.flags & 0x02 != 0 {
                prop.lighting_origin
            } else {
                prop.origin
            };
            let ambient = engine_world::lighting::ambient_at(&bsp, light_origin);
            (
                engine_world::lighting::prop_tint(&bsp, light_origin),
                ambient,
            )
        },
        scene.sun.map(|s| (s.direction, s.color)),
        cull,
    )
}

// ---------------------------------------------------------------------------
// Environment cubemaps (P11): BSP pakfile VTF decode + per-sample catalog
// ---------------------------------------------------------------------------

/// Outcome of loading a map's lump-42 baked cubemaps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CubemapStats {
    samples: usize,
    loaded: usize,
    ldr: usize,
    hdr: usize,
    pak_entries: usize,
}

impl CubemapStats {
    fn log_line(&self) -> String {
        format!(
            "cubemaps: {}/{} loaded ({} LDR, {} HDR; pakfile entries {})",
            self.loaded, self.samples, self.ldr, self.hdr, self.pak_entries
        )
    }
}

/// Load every lump-42 cubemap sample of a map into `scene.cubemaps` /
/// `scene.cubemap_samples`, preferring the BSP pakfile (where shipped HL2
/// keeps its baked cubemaps) before mounted VPK/loose content. LDR is
/// preferred to match the current LDR lightmap path, with the `.hdr.vtf`
/// twin as fallback. Missing/malformed entries stay `cubemap: None`,
/// never aborting the map load.
fn load_map_cubemaps(
    scene: &mut RenderScene,
    bytes: &[u8],
    map_path: &Path,
    db: Option<&AssetDb>,
) -> CubemapStats {
    let Ok(bsp) = BspFile::parse(bytes) else {
        return CubemapStats::default();
    };
    let Ok(samples) = bsp.cubemaps() else {
        return CubemapStats::default();
    };
    let mut stats = CubemapStats {
        samples: samples.len(),
        ..CubemapStats::default()
    };
    if samples.is_empty() {
        return stats;
    }
    let Some(db) = db else {
        return stats;
    };
    let map_name = map_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let pak = match bsp.pakfile() {
        Ok(pak_bytes) if !pak_bytes.is_empty() => match engine_assets::PakFile::parse(pak_bytes) {
            Ok(pak) => {
                stats.pak_entries = pak.len();
                Some(pak)
            }
            Err(e) => {
                eprintln!(
                    "warning: failed to parse BSP pakfile ({e}); cubemaps fall back to mounted content"
                );
                None
            }
        },
        Ok(_) | Err(_) => None,
    };
    for sample in samples {
        let ldr_path = format!("{}.vtf", sample.material_name(&map_name, false));
        let hdr_path = format!("{}.vtf", sample.material_name(&map_name, true));
        let mut loaded = db.resolve_cubemap(pak.as_ref(), &ldr_path).ok().flatten();
        let mut used_hdr = false;
        if loaded.is_none() {
            loaded = db.resolve_cubemap(pak.as_ref(), &hdr_path).ok().flatten();
            used_hdr = true;
        }
        let cubemap = loaded.map(|cubemap| {
            let index = u32::try_from(scene.cubemaps.len()).expect("cubemap count fits u32");
            scene.cubemaps.push(cubemap);
            stats.loaded += 1;
            if used_hdr {
                stats.hdr += 1;
            } else {
                stats.ldr += 1;
            }
            index
        });
        scene.cubemap_samples.push(CubemapSample {
            origin: sample.origin.map(|coord| coord as f32),
            cubemap,
        });
    }
    stats
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

struct LoadedMap {
    path: PathBuf,
    bytes: Vec<u8>,
    scene: RenderScene,
    collision: CollisionWorld,
    material_stats: MaterialStats,
    prop_stats: PropStats,
    detail_report: prop_detail::PropDetailReport,
    /// Sparse per-chunk LOD/fade distance visibility rules (parallel index
    /// into `scene.chunks`).
    chunk_rules: Vec<prop_detail::ChunkDistanceRule>,
    fx: world_fx::WorldFx,
    /// M8 P38 chunk culling descriptors (parallel to `scene.chunks`);
    /// `None` when `--no-cull` was requested.
    cull: Option<SceneCull>,
    /// Breakable brush-model ownership per scene chunk (parallel to
    /// `scene.chunks`): `Some(model "*N")` chunks are hidden when that
    /// breakable brush breaks.
    chunk_owners: Vec<Option<u32>>,
    /// Runtime baked light-style animation/repacker (P1).
    lighting: lighting_runtime::LightingRuntime,
    /// Gameplay entity/AI runtime (absent with `--no-entities` or on init error).
    gameplay: Option<gameplay::Gameplay>,
    /// Map vehicle runtime (`prop_vehicle_jeep` / `prop_vehicle_airboat`).
    vehicles: vehicle::VehicleRuntime,
}

/// Load a map with gameplay entities enabled (companion for tests/tools that
/// use the original 8-argument signature).
#[allow(dead_code, clippy::too_many_arguments)]
fn load_map(
    path: &Path,
    content: Option<&Path>,
    no_textures: bool,
    no_sky: bool,
    no_fog: bool,
    no_particles: bool,
    no_sprites: bool,
    detailed_stats: bool,
    enable_cull: bool,
) -> anyhow::Result<LoadedMap> {
    load_map_with_entities(
        path,
        content,
        no_textures,
        no_sky,
        no_fog,
        no_particles,
        no_sprites,
        detailed_stats,
        enable_cull,
        false,
        false,
    )
}

/// Load a map and (unless `no_textures`) wire real materials onto its
/// chunks from `content` — shared by the windowed and `--screenshot`
/// paths, so both report and render identically. With no usable content
/// database the scene stays flat and every material counts as missing
/// (a warning is printed) rather than failing the load.
#[allow(clippy::too_many_arguments)]
fn load_map_with_entities(
    path: &Path,
    content: Option<&Path>,
    no_textures: bool,
    no_sky: bool,
    no_fog: bool,
    no_particles: bool,
    no_sprites: bool,
    detailed_stats: bool,
    enable_cull: bool,
    no_entities: bool,
    skip_intro: bool,
) -> anyhow::Result<LoadedMap> {
    let mut progress = |_progress: loading::LoadProgress| {};
    load_map_with_entities_progress(
        path,
        content,
        no_textures,
        no_sky,
        no_fog,
        no_particles,
        no_sprites,
        detailed_stats,
        enable_cull,
        no_entities,
        skip_intro,
        &mut progress,
    )
}

/// Shared map loader with coarse phase progress callbacks (used by the
/// windowed background loader to drive the loading overlay). Headless
/// screenshot/benchmark paths still call the wrapper above synchronously.
#[allow(clippy::too_many_arguments)]
fn load_map_with_entities_progress(
    path: &Path,
    content: Option<&Path>,
    no_textures: bool,
    no_sky: bool,
    no_fog: bool,
    no_particles: bool,
    no_sprites: bool,
    detailed_stats: bool,
    enable_cull: bool,
    no_entities: bool,
    skip_intro: bool,
    progress: &mut dyn FnMut(loading::LoadProgress),
) -> anyhow::Result<LoadedMap> {
    use loading::{LoadProgress, LoadStage};
    let report = |progress: &mut dyn FnMut(LoadProgress), stage: LoadStage, fraction: f32| {
        progress(LoadProgress::new(stage, fraction));
    };
    let load_start = Instant::now();
    report(progress, LoadStage::Read, 0.02);
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read map {}", path.display()))?;
    if bytes.is_empty() {
        bail!("map {} is empty (0 bytes)", path.display());
    }
    let version = BspFile::parse(&bytes).map(|bsp| bsp.version).unwrap_or(0);
    // Brush entities simulated at runtime (train cars/doors, hinged
    // turnstile) are excluded from the static scene/collision and rendered
    // through the dynamic model pass from their live entity transforms.
    let dynamic_brush_models: HashSet<usize> = if no_entities {
        HashSet::new()
    } else {
        match engine_world::dynamic_brush_model_indices_from_bytes(&bytes) {
            Ok(models) => models,
            Err(e) => {
                eprintln!("warning: failed to classify dynamic brush entities ({e})");
                HashSet::new()
            }
        }
    };
    if !dynamic_brush_models.is_empty() {
        eprintln!(
            "[gameplay] dynamic brush entities: {} model(s) excluded from static scene/collision",
            dynamic_brush_models.len()
        );
    }
    let start = Instant::now();
    let (mut scene, stats, mut cull, mut chunk_owners, lightmap_animator) = if enable_cull {
        let (scene, stats, cull, owners, animator) =
            engine_world::build_scene_with_culling_excluding_with_breakable_chunks_and_lightmap(
                &bytes,
                &dynamic_brush_models,
            )
            .with_context(|| format!("failed to build geometry from {}", path.display()))?;
        (scene, stats, Some(cull), owners, animator)
    } else {
        let (scene, stats, owners, animator) =
            engine_world::build_scene_with_stats_excluding_with_breakable_chunks_and_lightmap(
                &bytes,
                &dynamic_brush_models,
            )
            .with_context(|| format!("failed to build geometry from {}", path.display()))?;
        (scene, stats, None, owners, animator)
    };
    let breakable_chunks = chunk_owners.iter().filter(|owner| owner.is_some()).count();
    if breakable_chunks > 0 {
        eprintln!(
            "[gameplay] breakable brush visuals: {breakable_chunks} scene chunk(s) tagged for runtime hiding"
        );
    }
    report(progress, LoadStage::Geometry, 0.12);
    let elapsed = start.elapsed();

    // Open the content database once: it serves prop model bytes below
    // and material/texture resolution in `wire_textures`. It is opened
    // even with `--no-textures` so prop geometry still spawns (in the
    // flat debug colour); `wire_textures` still forces the flat look in
    // that mode, keeping `--no-textures` behaviour unchanged.
    let db = match content {
        // Mount base HL2 (`hl2` + `platform`) plus the campaign directory
        // that owns this map path (e.g. `lostcoast` only for a Lost Coast
        // map): campaign overrides like Lost Coast's 1024² sunflower
        // detail/detailsprites atlas must never shadow base HL2 maps' UVs.
        Some(root) => match AssetDb::open_for_map(root, path) {
            Ok(db) => Some(db),
            Err(e) => {
                if !no_textures {
                    eprintln!(
                        "warning: failed to open content {} ({e}); rendering flat colours",
                        root.display()
                    );
                }
                None
            }
        },
        None => {
            if !no_textures {
                eprintln!("warning: no --content/HL2_DIR content root; rendering flat colours");
            }
            None
        }
    };

    // Collision world first (brushes + displacement terrain from
    // the same bytes; a malformed brush lump degrades to an empty
    // world with a warning rather than failing a map that rendered
    // fine), so static-prop triangles below can be added to it
    // before the spatial grid is finalized.
    let collision_start = Instant::now();
    let mut collision = match CollisionWorld::from_bytes_excluding(&bytes, &dynamic_brush_models) {
        Ok(world) => {
            let cstats = world.stats();
            eprintln!(
                "collision: {} solid brushes ({} total, {} assigned, {} skipped, {} planes, {} models) in {:.1}ms",
                world.brush_count(),
                cstats.brushes_total,
                cstats.brushes_assigned,
                cstats.brushes_skipped,
                cstats.planes,
                cstats.models,
                collision_start.elapsed().as_secs_f64() * 1000.0,
            );
            world
        }
        Err(e) => {
            eprintln!(
                "warning: failed to build collision world from {} ({e}); walk mode will not collide",
                path.display()
            );
            CollisionWorld::empty()
        }
    };
    report(progress, LoadStage::Collision, 0.19);

    // Baked static props (`prps`) go in as their own chunks *before*
    // texture wiring, so their materials resolve like world chunks.
    // Missing model files skip individual props; they never abort the map.
    // Each spawned prop instance also gets one OBB collider in
    // the collision world (tagged with the prop instance index).
    let world_chunks = scene.chunks.len();
    let props_start = Instant::now();
    let mut chunk_rules: Vec<prop_detail::ChunkDistanceRule> = Vec::new();
    let mut detail_report = prop_detail::PropDetailReport::default();
    let prop_stats = prop_detail::spawn_static_props_enhanced(
        &mut scene,
        Some(&mut collision),
        cull.as_mut(),
        &bytes,
        db.as_ref(),
        &mut chunk_rules,
        &mut detail_report,
    );
    eprintln!("{}", prop_stats.log_line(props_start.elapsed()));
    report(progress, LoadStage::StaticProps, 0.33);
    // Prop/detail entities: prop_dynamic*, prpd detail-prop models and
    // infodecal decals go in before texture wiring so their materials resolve
    // through the normal material pipeline.
    let detail_start = Instant::now();
    prop_detail::spawn_map_details(
        &mut scene,
        cull.as_mut(),
        &bytes,
        db.as_ref(),
        &mut chunk_rules,
        &mut detail_report,
        no_textures,
    );
    // Static props / detail / decal chunks are appended after the world
    // scene build; pad the breakable owner table with `None` so it stays
    // parallel to the final `scene.chunks` (those appended chunks are never
    // breakable brush chunks).
    if chunk_owners.len() < scene.chunks.len() {
        chunk_owners.resize(scene.chunks.len(), None);
    } else {
        chunk_owners.truncate(scene.chunks.len());
    }
    eprintln!("{}", detail_report.log_line(detail_start.elapsed()));
    report(progress, LoadStage::MapDetails, 0.42);

    // Build the spatial grids once, now that terrain, prop hulls and
    // fallback colliders are in.
    let ladders = collision.ladders();
    if !ladders.is_empty() {
        let climbable = ladders.iter().filter(|l| l.is_climbable()).count();
        let dismounts: usize = ladders.iter().map(|l| l.dismounts.len()).sum();
        let brush_ladders = ladders.iter().filter(|l| l.volume_bounds.is_some()).count();
        eprintln!(
            "ladders: {climbable} climbable of {} ({} func_ladder brush volumes), {} dismount node(s)",
            ladders.len(),
            brush_ladders,
            dismounts,
        );
    }
    let grid_start = Instant::now();
    let grid_cells = collision.finalize();
    eprintln!(
        "collision: +{} prop hulls, {} fallback mesh props ({} tris), {} fallback OBBs, grid cells {}, build {:.1}ms",
        prop_stats.collision_hulls,
        prop_stats.collision_mesh_props,
        prop_stats.collision_mesh_triangles,
        prop_stats.collision_obbs,
        grid_cells,
        grid_start.elapsed().as_secs_f64() * 1000.0,
    );
    report(progress, LoadStage::CollisionGrid, 0.46);

    eprintln!(
        "loaded {}: BSP version {}, {} triangles ({} prop triangles), {} chunks, {} faces ({} skipped), {} props spawned in {:.1}ms",
        path.display(),
        version,
        stats.triangles,
        prop_stats.triangles,
        world_chunks,
        stats.faces,
        stats.skipped,
        prop_stats.spawned,
        elapsed.as_secs_f64() * 1000.0,
    );
    if stats.triangles == 0 {
        eprintln!(
            "warning: {} produced no triangles; the view will be the clear colour",
            path.display()
        );
    }

    // Load the map's baked cubemaps (lump 42 + BSP pakfile VTFs) before
    // texture wiring so env_cubemap materials can select the right sample.
    if !no_textures {
        let cubemap_stats = load_map_cubemaps(&mut scene, &bytes, path, db.as_ref());
        eprintln!("{}", cubemap_stats.log_line());
    }
    report(progress, LoadStage::Cubemaps, 0.50);

    // Resolve each distinct material at most once (AssetDb caches too,
    // but we also dedupe the calls and the resulting textures by name in
    // `wire_textures`), prop chunks included.
    report(progress, LoadStage::Materials, 0.55);
    let mut material_stats = wire_textures(&mut scene, db.as_ref(), no_textures);
    material_stats.props_spawned = prop_stats.spawned;
    report(progress, LoadStage::Materials, 0.66);
    environment::wire_underwater_fog(&mut scene, db.as_ref());
    report(progress, LoadStage::Environment, 0.70);
    if let Ok(bsp) = BspFile::parse(&bytes) {
        let lit_chunks = engine_world::lighting::apply_dynamic_world_lights(&bsp, &mut scene);
        if lit_chunks > 0 {
            eprintln!(
                "world lights: {} top-4 prop/entity light caches assigned",
                lit_chunks
            );
        }
    }
    report(progress, LoadStage::Lights, 0.74);
    eprintln!("{}", material_stats.log_line(load_start.elapsed()));

    // Sky faces resolve after wiring (which rebuilds `scene.textures`),
    // appending deduped face textures to it. Fog data comes from the
    // world layer unchanged; `--no-sky`/`--no-fog` clear sky/fog after
    // resolution so the logs below can report what was disabled.
    let sky_stats = resolve_sky_faces(&mut scene, db.as_ref(), no_textures, no_sky);
    apply_ab_flags(&mut scene, no_sky, no_fog);
    postfx::wire_static_color_correction(&mut scene, &bytes, db.as_ref());
    eprintln!("{}", sky_log_line(&sky_stats, no_sky, no_textures));
    eprintln!("{}", fog_log_line(scene.fog.as_ref(), no_fog));
    if !scene.fog_volumes.is_empty() || !scene.underwater_volumes.is_empty() {
        let vmt_fog = scene
            .underwater_volumes
            .iter()
            .filter(|volume| volume.fog.is_some())
            .count();
        eprintln!(
            "fog volumes: {} regions; underwater volumes: {} ({} water-VMT fog)",
            scene.fog_volumes.len(),
            scene.underwater_volumes.len(),
            vmt_fog
        );
    }
    eprintln!(
        "{}",
        scene_stats_line(&scene, sky_stats.resolved, no_sky, no_fog, no_textures)
    );
    if detailed_stats && !material_stats.missing_names.is_empty() {
        eprintln!(
            "missing materials ({}): {}",
            material_stats.missing_names.len(),
            material_stats.missing_names.join(", ")
        );
    }

    report(progress, LoadStage::Sky, 0.77);
    let fx = world_fx::WorldFx::load(db.as_ref(), &bytes, no_particles, no_sprites, no_textures);
    eprintln!("{}", fx.log_line(no_particles, no_sprites, no_textures));
    report(progress, LoadStage::Effects, 0.81);

    let cull_mismatch = cull
        .as_ref()
        .is_some_and(|cull| cull.chunks.len() != scene.chunks.len());
    if cull_mismatch {
        let described = cull.as_ref().map_or(0, |cull| cull.chunks.len());
        eprintln!(
            "warning: culling metadata length {described} != scene chunks {}; disabling culling",
            scene.chunks.len()
        );
        cull = None;
    }
    if let Some(cull) = &cull {
        let pvs = if cull.world.pvs_available() {
            format!("{} clusters", cull.world.cluster_count())
        } else {
            "unavailable (fallback: all visible)".to_string()
        };
        let with_clusters = cull
            .chunks
            .iter()
            .filter(|chunk| !chunk.pv_always_visible)
            .count();
        eprintln!(
            "visibility: PVS {pvs}; {} chunks ({with_clusters} PVS-linked, {} always-PVS, frustum-tested)",
            cull.chunks.len(),
            cull.chunks.len().saturating_sub(with_clusters),
        );
    }
    report(progress, LoadStage::Gameplay, 0.83);
    // Gameplay slice: entity runtime + map logic + NPCs (absent with
    // `--no-entities`; init failures degrade gracefully to the static viewer).
    let mut gameplay = if no_entities {
        eprintln!("[gameplay] disabled (--no-entities)");
        None
    } else {
        let map_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");
        let options = gameplay::GameplayOptions { skip_intro };
        match gameplay::Gameplay::new_with_options(&bytes, db.as_ref(), map_name, options) {
            Ok(mut gameplay) => {
                // Build the full physics world now that both the static
                // collision world and interact props exist.
                gameplay.init_physics(&collision);
                Some(gameplay)
            }
            Err(e) => {
                eprintln!(
                    "warning: failed to initialise gameplay entities for {} ({e}); continuing without entities",
                    path.display()
                );
                None
            }
        }
    };
    report(progress, LoadStage::Physics, 0.93);
    // Vehicles: spawn map `prop_vehicle_jeep`/`prop_vehicle_airboat`
    // entities and append their dynamic models to the shared gameplay
    // palette so they render through the normal dynamic model pass.
    let mut vehicles = vehicle::VehicleRuntime::empty();
    report(progress, LoadStage::Vehicles, 0.96);
    if let Some(gameplay) = gameplay.as_mut() {
        let (mut runtime, models) = vehicle::VehicleRuntime::new_with_collision(
            gameplay.entities(),
            db.as_ref(),
            &scene,
            Some(&collision),
        );
        let base = gameplay.add_dynamic_models(models);
        runtime.set_model_base(base);
        vehicles = runtime;
    }
    report(progress, LoadStage::Lighting, 0.98);
    let lighting = lighting_runtime::LightingRuntime::new(&bytes, lightmap_animator);
    if lighting.animated_face_count() > 0 {
        eprintln!(
            "lighting: {} lightmap faces tracked for runtime light styles",
            lighting.animated_face_count()
        );
    }
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    match process_peak_memory_mb() {
        Some(mb) => eprintln!("load complete: {load_ms:.1}ms, peak memory {mb:.1} MB"),
        None => eprintln!("load complete: {load_ms:.1}ms (peak memory unavailable on this OS)"),
    }
    report(progress, LoadStage::Done, 1.0);

    Ok(LoadedMap {
        path: path.to_path_buf(),
        bytes,
        scene,
        collision,
        material_stats,
        prop_stats,
        detail_report,
        chunk_rules,
        fx,
        cull,
        chunk_owners,
        lighting,
        gameplay,
        vehicles,
    })
}

// ---------------------------------------------------------------------------
// Screenshot mode
// ---------------------------------------------------------------------------

/// Resolve the screenshot/benchmark camera exactly like the windowed path
/// (walk spawn or `--fly` camera => deterministic eye/angles).
fn resolve_view_camera(args: &Args, loaded: &mut LoadedMap) -> (CameraMode, Camera) {
    let aspect = args.width as f32 / args.height as f32;
    let mode = initial_camera_mode(args.fly);
    // Deterministic intro pre-roll for screenshots: advance an active map
    // intro (e.g. train arrival) by --particle-time seconds so the shot
    // shows the train/station state at that time instead of frame zero.
    if mode == CameraMode::Walk {
        if let Some(gameplay) = loaded.gameplay.as_mut() {
            if gameplay.intro_active() {
                let dt = 1.0 / 120.0;
                let steps = (args.particle_time.max(0.0) / dt).round() as usize;
                for _ in 0..steps {
                    let Some(pose) = gameplay.intro_player_pose() else {
                        break;
                    };
                    let view = gameplay::PlayerView {
                        position: pose.feet,
                        velocity: Vec3::ZERO,
                        eye: pose.feet + Vec3::Z * EYE_HEIGHT,
                        hull: FEET_HULL_STANDING,
                    };
                    gameplay.step(dt, view, &loaded.collision);
                }
            }
        }
    }
    let mut camera = match mode {
        CameraMode::Fly => initial_fly_camera(
            &loaded.scene,
            &loaded.bytes,
            args.position,
            args.angles,
            args.fov,
            aspect,
        )
        .to_camera(),
        CameraMode::Walk => {
            let intro_pose = loaded
                .gameplay
                .as_ref()
                .and_then(|gameplay| gameplay.intro_player_pose());
            let spawn = if let Some(pose) = intro_pose {
                PlayerSpawn {
                    feet: pose.feet,
                    pitch_source_deg: pose.pitch,
                    yaw_deg: pose.yaw,
                    source: SpawnSource::GameplayIntro,
                    nudges: 0,
                }
            } else {
                resolve_player_spawn(
                    &loaded.scene,
                    &loaded.bytes,
                    Some(&loaded.collision),
                    args.position,
                    args.angles,
                )
            };
            eprintln!("{}", player_spawn_log_line(mode, &spawn));
            player_camera(&player_from_spawn(&spawn), args.fov, aspect)
        }
    };
    // Match the windowed camera exactly: active story/point_viewcontrol
    // camera override (e.g. the Point Insertion G-Man viewcontrols) plus
    // env_shake offset take precedence over the walk/fly camera.
    if let Some(gameplay) = loaded.gameplay.as_ref() {
        if let Some(over) = gameplay.story().camera_override() {
            camera = Camera {
                eye: over.eye,
                forward: over.forward,
                up: Vec3::Z,
                fov_y_deg: over.fov_deg.clamp(10.0, 150.0),
                aspect: aspect.max(0.0001),
                znear: 1.0,
                zfar: 30000.0,
            };
        }
        let shake = gameplay.story().shake_offset();
        if shake.length_squared() > 0.0 {
            camera.eye += shake;
        }
    }
    (mode, camera)
}

fn prepare_headless_renderer(args: &Args) -> anyhow::Result<Renderer> {
    let mut renderer = Renderer::new_headless()
        .map_err(|e| anyhow::anyhow!("headless renderer creation failed: {e}"))?;
    if let Some(scale) = args.lightmap_scale {
        renderer.set_lightmap_scale(scale);
    }
    if let Some(mode) = args.lighting_mode.as_deref() {
        let code = match mode.to_ascii_lowercase().as_str() {
            "linear" => 0,
            "gamma" | "gamma-space" | "gammaspace" => 1,
            "gamma-lm" | "gammalightmap" => 2,
            other => anyhow::bail!("unknown --lighting-mode {other:?} (gamma|linear|gamma-lm)"),
        };
        if let Some(mode) = engine_render::LightingMode::from_code(code) {
            renderer.set_lighting_mode(mode);
        }
    }
    Ok(renderer)
}

fn scene_with_exposure(scene: &RenderScene, exposure: Option<f32>) -> RenderScene {
    let mut scene = scene.clone();
    if let Some(exposure) = exposure {
        let mut tonemap = scene.tonemap.unwrap_or(engine_core::scene::TonemapDesc {
            exposure: 1.0,
            percent_target: 0.5,
            min_log_lum: -8.0,
            max_log_lum: -1.0,
            rate: 1.0,
            bloom_scale: 0.0,
        });
        tonemap.exposure = exposure;
        scene.tonemap = Some(tonemap);
    }
    scene
}

/// Mask out static scene chunks owned by broken breakable brush models
/// (`Some(model)` entries in `owners`, parallel to `scene.chunks`). Combined
/// with the existing PVS/frustum/distance mask: when no culling mask was
/// produced (e.g. `--no-cull`) a full-visible mask is materialised so only the
/// broken brush chunks are hidden. Returns true when at least one chunk was
/// hidden, telling callers to pass the mask to the renderer.
fn apply_breakable_chunk_hiding(
    owners: &[Option<u32>],
    hidden_models: Option<&HashSet<u32>>,
    chunk_count: usize,
    mask: &mut Vec<bool>,
) -> bool {
    let Some(hidden) = hidden_models.filter(|set| !set.is_empty()) else {
        return false;
    };
    if owners.len() != chunk_count {
        return false;
    }
    if mask.len() != chunk_count {
        mask.clear();
        mask.resize(chunk_count, true);
    }
    let mut any_hidden = false;
    for (index, owner) in owners.iter().enumerate() {
        if let Some(model) = owner
            && hidden.contains(model)
        {
            mask[index] = false;
            any_hidden = true;
        }
    }
    any_hidden
}

fn compute_visible_mask(
    cull: Option<&SceneCull>,
    rules: &[prop_detail::ChunkDistanceRule],
    chunk_count: usize,
    camera: &Camera,
    mask: &mut Vec<bool>,
    stats: &mut CullFrameStats,
) -> bool {
    if let Some(cull) = cull {
        let _pvs = cull.fill_visible(camera, mask, stats);
    } else if !rules.is_empty() {
        mask.clear();
        mask.resize(chunk_count, true);
        *stats = CullFrameStats::default();
        return {
            prop_detail::apply_chunk_distance_rules(rules, camera.eye, mask);
            true
        };
    } else {
        mask.clear();
        *stats = CullFrameStats::default();
        return false;
    }
    if !rules.is_empty() {
        prop_detail::apply_chunk_distance_rules(rules, camera.eye, mask);
    }
    true
}

fn frame_stats_line(cull: Option<&CullFrameStats>, draws: FrameStats) -> String {
    let draws_part = format!(
        "draws: {}/{} chunks, {}/{} tris",
        draws.chunks_drawn, draws.chunks_total, draws.triangles_drawn, draws.triangles_total
    );
    match cull {
        Some(cull) => format!(
            "{draws_part}; cull: {}/{} chunks visible (pvs {}, frustum {}; cluster {:?}, fallback {})",
            cull.visible_chunks,
            cull.total_chunks,
            cull.pvs_culled,
            cull.frustum_culled,
            cull.camera_cluster,
            cull.pvs_fallback,
        ),
        None => format!("{draws_part}; cull: off"),
    }
}

fn campaign_screenshot_card(args: &Args, map_path: &Path) -> Option<campaign::ChapterCard> {
    if !(args.campaign || args.chapter.is_some()) {
        return None;
    }
    let content = args
        .content
        .clone()
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| {
            std::env::var_os("HL2_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });
    let campaign_def = content
        .as_deref()
        .map(engine_campaign::load_campaign)
        .unwrap_or_else(engine_campaign::fallback_campaign);
    let map_label = map_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let chapter_index = campaign_def
        .chapter_index_for_map(&map_label)
        .or_else(|| {
            args.chapter.as_deref().and_then(|id| {
                campaign_def
                    .chapters
                    .iter()
                    .position(|c| c.id.eq_ignore_ascii_case(id.trim()))
            })
        })
        .unwrap_or(0);
    let mut card = campaign::CampaignState::make_card(&campaign_def, &map_label, chapter_index);
    // Mid-hold frame so headless screenshots show the card at full opacity.
    card.elapsed = 1.2;
    Some(card)
}

fn run_screenshot(
    args: &Args,
    loaded: &mut LoadedMap,
    triangles: usize,
    weapon_catalog: &engine_combat::WeaponCatalog,
    content: Option<&Path>,
) -> anyhow::Result<()> {
    let out = args
        .screenshot
        .as_ref()
        .expect("caller checked screenshot is set");
    let (mode, camera) = resolve_view_camera(args, loaded);
    let mut renderer = prepare_headless_renderer(args)?;
    let mut scene = scene_with_exposure(&loaded.scene, args.exposure);
    loaded.lighting.apply_time(&mut scene, args.particle_time);
    loaded.fx.advance_to(args.particle_time);
    loaded.fx.sync_decals(&mut scene);
    let (materials, draws) = loaded.fx.frame(camera.eye);
    let particle_frame = engine_render::particles::ParticleFrame { materials, draws };
    // First-person viewmodel: shown in walk-mode screenshots unless
    // `--no-viewmodel` (or `--fly` or an active viewcontrol/cinematic
    // camera), using the same sandbox loadout as the windowed game and
    // advancing 0.1s for a deterministic idle pose.
    let story_camera_active = loaded
        .gameplay
        .as_ref()
        .is_some_and(|gameplay| gameplay.story().camera_override().is_some());
    let mut viewmodel = if args.no_viewmodel || mode != CameraMode::Walk || story_camera_active {
        viewmodel::ViewmodelController::disabled()
    } else {
        let mut controller =
            viewmodel::ViewmodelController::from_catalog(weapon_catalog, content, true);
        let snapshot =
            combat::AppCombat::new(weapon_catalog.clone(), args.give_all, args.god).snapshot();
        controller.set_visible(true);
        controller.update(0.1, &snapshot);
        controller
    };
    eprintln!(
        "viewmodel: {} ({})",
        if viewmodel.is_visible() {
            "visible"
        } else {
            "hidden"
        },
        if args.no_viewmodel {
            "--no-viewmodel"
        } else if mode != CameraMode::Walk {
            "fly mode"
        } else if story_camera_active {
            "viewcontrol/cinematic camera"
        } else if !viewmodel.has_active_model() {
            "no model/sequence available"
        } else {
            "walk mode"
        }
    );
    let mut visible_mask = Vec::new();
    let mut cull_stats = CullFrameStats::default();
    let cull_enabled = compute_visible_mask(
        loaded.cull.as_ref(),
        &loaded.chunk_rules,
        loaded.scene.chunks.len(),
        &camera,
        &mut visible_mask,
        &mut cull_stats,
    );
    let hidden_brush_chunks = apply_breakable_chunk_hiding(
        &loaded.chunk_owners,
        loaded
            .gameplay
            .as_ref()
            .and_then(|gameplay| gameplay.broken_brush_models()),
        loaded.scene.chunks.len(),
        &mut visible_mask,
    );
    let visible_enabled = cull_enabled || hidden_brush_chunks;
    let visible = visible_enabled.then_some(visible_mask.as_slice());
    if let Some(gameplay) = loaded.gameplay.as_mut() {
        let mut vehicle_instances = Vec::new();
        loaded.vehicles.append_instances(&mut vehicle_instances);
        gameplay.set_external_instances(vehicle_instances);
    }
    let campaign_card = campaign_screenshot_card(args, &loaded.path);
    let story_fade = loaded
        .gameplay
        .as_ref()
        .and_then(|gameplay| gameplay.story().fade_overlay())
        .map(|(_, alpha)| alpha);
    let intro_fade = loaded
        .gameplay
        .as_ref()
        .map(|gameplay| gameplay.intro_fade())
        .unwrap_or(0.0);
    let ui_draw = if campaign_card.is_some()
        || story_fade.is_some_and(|alpha| alpha > 0.001)
        || intro_fade > 0.001
    {
        let mut draw = engine_ui::DrawList::new();
        let (skin, _) = ui_skin::load_skin(content);
        if let Some(card) = campaign_card.as_ref() {
            card.draw_with_skin(&skin, &mut draw, args.width, args.height);
        }
        if let Some(alpha) = story_fade.filter(|alpha| *alpha > 0.001) {
            interact::draw_transition_fade(&mut draw, args.width, args.height, alpha);
        }
        if intro_fade > 0.001 {
            interact::draw_transition_fade(&mut draw, args.width, args.height, intro_fade);
        }
        Some(draw)
    } else {
        None
    };
    let empty_models = engine_render::DynamicModelFrame::default();
    let empty_skinned = engine_render::skinned::SkinnedFrame::default();
    let render_result = if let Some(gameplay) = loaded.gameplay.as_mut() {
        gameplay.with_render_frames(true, |model_frame, world_skinned| {
            viewmodel.with_combined_world_skinned(&camera, world_skinned, |skinned_frame| {
                renderer.render_rgba_with_scene_models_culled_ui(
                    &scene,
                    &camera,
                    args.width,
                    args.height,
                    &particle_frame,
                    model_frame,
                    skinned_frame,
                    visible,
                    ui_draw.as_ref(),
                )
            })
        })
    } else {
        viewmodel.with_combined_world_skinned(&camera, &empty_skinned, |skinned_frame| {
            renderer.render_rgba_with_scene_models_culled_ui(
                &scene,
                &camera,
                args.width,
                args.height,
                &particle_frame,
                &empty_models,
                skinned_frame,
                visible,
                ui_draw.as_ref(),
            )
        })
    };
    let rgba = render_result.map_err(|e| anyhow::anyhow!("headless render failed: {e}"))?;
    let frame_stats = renderer.frame_stats();
    eprintln!(
        "{}",
        frame_stats_line(visible_enabled.then_some(&cull_stats), frame_stats)
    );
    let ppm = ppm_bytes(&rgba, args.width, args.height)
        .map_err(|e| anyhow::anyhow!("screenshot encode failed: {e}"))?;
    std::fs::write(out, &ppm)
        .with_context(|| format!("failed to write screenshot {}", out.display()))?;
    println!(
        "screenshot: {} {}x{} {} tris ({} textured chunks, {} textures, {} props) mode: {} eye: ({:.1}, {:.1}, {:.1})",
        out.display(),
        args.width,
        args.height,
        triangles,
        loaded.material_stats.textured_chunks,
        loaded.material_stats.textures,
        loaded.prop_stats.spawned,
        mode.label(),
        camera.eye.x,
        camera.eye.y,
        camera.eye.z,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Headless benchmark mode (M8 measurements)
// ---------------------------------------------------------------------------

fn run_benchmark(args: &Args, loaded: &mut LoadedMap, triangles: usize) -> anyhow::Result<()> {
    let (mode, camera) = resolve_view_camera(args, loaded);
    let camera_for_cull = camera;
    let mut renderer = prepare_headless_renderer(args)?;
    let mut scene = scene_with_exposure(&loaded.scene, args.exposure);
    loaded.lighting.apply_time(&mut scene, args.particle_time);
    renderer.set_scene_epoch(Some(1));
    loaded.fx.advance_to(args.particle_time);
    let (materials, draws) = loaded.fx.frame(camera.eye);
    let particle_frame = engine_render::particles::ParticleFrame { materials, draws };

    let mut visible_mask = Vec::new();
    let mut cull_stats = CullFrameStats::default();
    let cull_enabled = compute_visible_mask(
        loaded.cull.as_ref(),
        &loaded.chunk_rules,
        loaded.scene.chunks.len(),
        &camera_for_cull,
        &mut visible_mask,
        &mut cull_stats,
    );
    let cull_time = if let Some(cull) = loaded.cull.as_ref() {
        let start = Instant::now();
        let iterations = 200u32;
        for _ in 0..iterations {
            let _ = cull.fill_visible(&camera_for_cull, &mut visible_mask, &mut cull_stats);
        }
        let per = start.elapsed().as_secs_f64() * 1000.0 / f64::from(iterations);
        // Re-apply LOD/fade rules after the culling micro-benchmark.
        let _ = compute_visible_mask(
            loaded.cull.as_ref(),
            &loaded.chunk_rules,
            loaded.scene.chunks.len(),
            &camera_for_cull,
            &mut visible_mask,
            &mut cull_stats,
        );
        Some(per)
    } else {
        None
    };
    let hidden_brush_chunks = apply_breakable_chunk_hiding(
        &loaded.chunk_owners,
        loaded
            .gameplay
            .as_ref()
            .and_then(|gameplay| gameplay.broken_brush_models()),
        loaded.scene.chunks.len(),
        &mut visible_mask,
    );
    let visible = (cull_enabled || hidden_brush_chunks).then_some(visible_mask.as_slice());

    // One untimed warm-up frame builds the scene cache (textures/pages +
    // per-chunk GPU buffers) so steady-state fps excludes load uploads.
    let warm = renderer
        .benchmark_frames(
            &scene,
            &camera,
            args.width,
            args.height,
            &particle_frame,
            visible,
            1,
        )
        .map_err(|e| anyhow::anyhow!("benchmark warm-up failed: {e}"))?;
    let frames = args.benchmark_frames.max(1);
    let cpu_before = process_cpu_seconds();
    let wall_before = Instant::now();
    let bench = renderer
        .benchmark_frames(
            &scene,
            &camera,
            args.width,
            args.height,
            &particle_frame,
            visible,
            frames,
        )
        .map_err(|e| anyhow::anyhow!("benchmark failed: {e}"))?;
    let wall = wall_before.elapsed().as_secs_f64().max(1e-6);
    let cpu_after = process_cpu_seconds();
    let cpu_text = match (cpu_before, cpu_after) {
        (Some(before), Some(after)) => {
            let cpu_per_frame_ms = (after - before).max(0.0) * 1000.0 / f64::from(frames);
            let cpu_pct = (after - before).max(0.0) / wall * 100.0;
            format!("cpu {cpu_per_frame_ms:.2} ms/frame ({cpu_pct:.1}% of one core)")
        }
        _ => "cpu n/a".to_string(),
    };
    eprintln!(
        "{}",
        frame_stats_line(
            (cull_enabled || hidden_brush_chunks).then_some(&cull_stats),
            bench.frame_stats
        )
    );
    if let Some(per_frame_ms) = cull_time {
        eprintln!(
            "cull cost: {per_frame_ms:.3} ms/frame ({} chunks)",
            cull_stats.total_chunks
        );
    }
    println!(
        "benchmark: {}x{} frames {} mode {} eye ({:.1},{:.1},{:.1}) \
         avg {:.2} ms ({:.1} fps), p50 {:.2} ms, p95 {:.2} ms, min {:.2} ms, max {:.2} ms, {cpu_text} \
         (warm-up {:.2} ms including scene upload; scene {} tris)",
        args.width,
        args.height,
        bench.frames,
        mode.label(),
        camera.eye.x,
        camera.eye.y,
        camera.eye.z,
        bench.avg_ms,
        1000.0 / bench.avg_ms.max(1e-6),
        bench.p50_ms,
        bench.p95_ms,
        bench.min_ms,
        bench.max_ms,
        warm.avg_ms,
        triangles,
    );
    Ok(())
}

/// Headless CPU loop benchmark: mirrors the windowed frame orchestration
/// (two fixed 120 Hz player/gameplay steps at 60 Hz, dynamic+skinned frame
/// construction, lighting/FX and UI draw) without a GPU/window. Prints a
/// per-phase millisecond breakdown for profile-guided optimization.
fn run_sim_benchmark(args: &Args, loaded: &mut LoadedMap, frames: u32) -> anyhow::Result<()> {
    let frames = frames.max(1);
    let spawn = resolve_player_spawn(
        &loaded.scene,
        &loaded.bytes,
        Some(&loaded.collision),
        None,
        None,
    );
    let mut player = player_from_spawn(&spawn);
    player.pitch = 0.0;
    let forward = Vec3::new(
        player.yaw.to_radians().cos(),
        player.yaw.to_radians().sin(),
        0.0,
    );
    let input = MoveInput {
        forward: 1.0,
        ..Default::default()
    };
    let mut ui = ui_host::UiHost::default();
    ui.set_map_list(Vec::new());
    let mut lighting_time = args.particle_time;

    #[derive(Default)]
    struct PhaseAcc {
        player: f64,
        gameplay: f64,
        render_build: f64,
        lighting_fx: f64,
        ui: f64,
    }
    let mut run_frames = |player: &mut PlayerController,
                          loaded: &mut LoadedMap,
                          ui: &mut ui_host::UiHost,
                          frames: u32,
                          acc: &mut PhaseAcc|
     -> (usize, usize, f64) {
        let wall_start = Instant::now();
        let mut last_instances = 0usize;
        let mut last_draws = 0usize;
        for _ in 0..frames {
            // Two fixed 120 Hz gameplay steps per 60 Hz render frame.
            for _ in 0..2 {
                let start = Instant::now();
                if let Some(gameplay) = loaded.gameplay.as_mut() {
                    let world = gameplay::GameplayCollision::new(
                        &loaded.collision,
                        gameplay.dynamic_colliders(),
                    );
                    player.step(&input, STEP_DT, &world);
                } else {
                    player.step(&input, STEP_DT, &loaded.collision);
                }
                acc.player += start.elapsed().as_secs_f64() * 1000.0;

                if let Some(gameplay) = loaded.gameplay.as_mut() {
                    gameplay.set_view_forward(forward);
                    let view = gameplay_player_from_controller(player);
                    let start = Instant::now();
                    gameplay.step(STEP_DT, view, &loaded.collision);
                    acc.gameplay += start.elapsed().as_secs_f64() * 1000.0;
                }
            }
            let start = Instant::now();
            if let Some(gameplay) = loaded.gameplay.as_mut() {
                gameplay.set_view_forward(forward);
                let counts = gameplay.with_render_frames(true, |model_frame, skinned_frame| {
                    (model_frame.instances.len(), skinned_frame.draws.len())
                });
                last_instances = counts.0;
                last_draws = counts.1;
            }
            acc.render_build += start.elapsed().as_secs_f64() * 1000.0;

            let start = Instant::now();
            loaded.lighting.apply_time(&mut loaded.scene, lighting_time);
            lighting_time += 1.0 / 60.0;
            loaded.fx.advance_sim(1.0 / 60.0);
            let _ = loaded.fx.frame(player.state.eye_position());
            acc.lighting_fx += start.elapsed().as_secs_f64() * 1000.0;

            let start = Instant::now();
            let _ = ui.draw(args.width, args.height, true);
            acc.ui += start.elapsed().as_secs_f64() * 1000.0;
        }
        (
            last_instances,
            last_draws,
            wall_start.elapsed().as_secs_f64() * 1000.0 / f64::from(frames.max(1)),
        )
    };

    // Warm-up frames populate skinned/rig caches and build render buffers.
    let warm_frames = frames.clamp(1, 10);
    let mut warm = PhaseAcc::default();
    let _ = run_frames(&mut player, loaded, &mut ui, warm_frames, &mut warm);
    let mut acc = PhaseAcc::default();
    let (instances, skinned_draws, wall_ms) =
        run_frames(&mut player, loaded, &mut ui, frames, &mut acc);
    let n = f64::from(frames);
    let physics_line = loaded
        .gameplay
        .as_ref()
        .and_then(|gameplay| gameplay.physics())
        .map(|physics| physics.summary_line())
        .unwrap_or_else(|| "physics: none".to_string());
    println!(
        "sim-benchmark: frames {} avg {:.3} ms ({:.1} fps) | player {:.3} ms, gameplay {:.3} ms, render-build {:.3} ms, lighting-fx {:.3} ms, ui {:.3} ms | instances {} skinned-draws {} | {}",
        frames,
        wall_ms,
        1000.0 / wall_ms.max(1e-6),
        acc.player / n,
        acc.gameplay / n,
        acc.render_build / n,
        acc.lighting_fx / n,
        acc.ui / n,
        instances,
        skinned_draws,
        physics_line,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Windowed mode (winit 0.30 ApplicationHandler, free-fly)
// ---------------------------------------------------------------------------

/// Arguments needed to (re)load maps at runtime from the menu / console.
#[derive(Debug, Clone)]
struct LoadConfig {
    content: Option<PathBuf>,
    no_textures: bool,
    no_sky: bool,
    no_fog: bool,
    no_cull: bool,
    no_entities: bool,
    detailed_stats: bool,
    particle_time: f32,
}

/// Live main-menu background state (cycles shipped background maps).
struct MenuBackground {
    names: Vec<String>,
    index: usize,
    /// Seconds the current background has been displayed (cycle timer).
    elapsed: f32,
    /// Total menu time driving the slow camera drift/pan.
    clock: f32,
    camera: ui_host::BackgroundCamera,
}

/// How the windowed app boots: straight into a gameplay map (`--map` /
/// campaign) or in the main menu over a live background map. The map itself
/// is loaded asynchronously after the window/renderer exists so the loading
/// overlay can draw while it loads.
enum WindowBoot {
    Game {
        map_path: PathBuf,
        map_label: String,
        skip_intro: bool,
        campaign_start: Option<usize>,
    },
    Menu {
        background_names: Vec<String>,
    },
}

struct App {
    title: String,
    width: u32,
    height: u32,
    scene: RenderScene,
    collision: CollisionWorld,
    mode: CameraMode,
    fly: FlyCamera,
    player: PlayerController,
    fov_y_deg: f32,
    aspect: f32,
    stepper: FixedStepper,
    window: Option<Arc<Window>>,
    renderer: Option<WindowRenderer>,
    held: HashSet<KeyCode>,
    cursor_grabbed: bool,
    last_frame: Instant,
    /// Most recent measured render-frame dt (seconds), for the walk
    /// accumulator and diagnostics.
    last_frame_dt: f32,
    /// Map particle / sprite-card effects (PCF systems + legacy emitters).
    fx: world_fx::WorldFx,
    /// Runtime baked light-style animation/repacker (P1).
    lighting: lighting_runtime::LightingRuntime,
    /// Light-style animation clock (seconds; seeded from `--particle-time`).
    lighting_time: f32,
    /// Weapons / vitals / HUD snapshot (app combat module).
    combat: combat::AppCombat,
    /// Gameplay entity/AI runtime (absent with `--no-entities`).
    gameplay: Option<gameplay::Gameplay>,
    /// Map vehicle runtime (`prop_vehicle_jeep` / `prop_vehicle_airboat`).
    vehicles: vehicle::VehicleRuntime,
    /// First-person weapon viewmodel controller (lazy model load).
    viewmodel: viewmodel::ViewmodelController,
    /// Accumulated mouse-look deltas since the last render frame (degrees).
    viewmodel_look_yaw_delta: f32,
    viewmodel_look_pitch_delta: f32,
    /// Audio director: mixer/device + soundscript event mapping.
    audio: audio::AudioSystem,
    fatal: Option<String>,
    // ---- UI integration (menu / console / HUD) ----
    ui: ui_host::UiHost,
    in_main_menu: bool,
    load_cfg: LoadConfig,
    /// Map-authored tonemap before the exposure override is applied.
    base_tonemap: Option<TonemapDesc>,
    /// True once a runtime `color_correction` story event has taken over
    /// the scene's colour-correction state (per-frame story weights then
    /// drive the LUT weight/enable state).
    color_correction_runtime: bool,
    menu_bg: Option<MenuBackground>,
    cursor_pos: (f64, f64),
    ui_blocked_prev: bool,
    fps_smoothed: f32,
    /// M8 desktop-friendly frame pacing / focus state.
    fps_cap: u32,
    pacer: FramePacer,
    focused: bool,
    occluded: bool,
    minimized: bool,
    redraw_pending: bool,
    /// Scene-cache epoch handed to the renderer: increments whenever the
    /// live map is replaced (menu Play / map select / console `map` /
    /// menu-background cycling) so the GPU cache rebuilds for the new scene.
    scene_epoch: u64,
    /// M8 P38 chunk culling metadata + per-frame visibility mask.
    cull: Option<SceneCull>,
    /// Breakable brush-model ownership per scene chunk (parallel to
    /// `scene.chunks`), used to mask destroyed breakable brush visuals.
    chunk_owners: Vec<Option<u32>>,
    /// Sparse LOD/fade distance rules applied to the per-frame mask.
    chunk_rules: Vec<prop_detail::ChunkDistanceRule>,
    visible_mask: Vec<bool>,
    last_cull: CullFrameStats,
    /// Active `trigger_changelevel` fade transition (destination + phase).
    transition: Option<interact::TransitionFade>,
    /// Background map load in flight (startup, changelevel, menu/map switch).
    loading: Option<loading::ActiveLoad>,
    /// Campaign chapter/map progression, title card and save state.
    campaign: campaign::CampaignState,
    /// Last UI settings pushed into renderer/FX/audio (avoids per-frame
    /// redundant setter/mixer work when Options/console values are unchanged).
    applied_settings: Option<ui_host::Settings>,
    /// Periodic perf log window (fps/frame time/CPU/draws).
    perf_window_start: Instant,
    perf_frames: u32,
    perf_frame_ms_sum: f64,
    perf_frame_ms_max: f64,
    perf_app_ms_sum: f64,
    perf_cpu_start: Option<f64>,
}

/// Player view for gameplay triggers/AI from the walk-mode controller.
fn gameplay_player_from_controller(player: &PlayerController) -> gameplay::PlayerView {
    gameplay::PlayerView {
        position: player.state.position,
        velocity: player.state.velocity,
        eye: player.state.eye_position(),
        hull: if player.state.ducked {
            FEET_HULL_DUCKED
        } else {
            FEET_HULL_STANDING
        },
    }
}

/// Player view for gameplay triggers/AI from the free-fly camera.
fn gameplay_player_from_fly(fly: &FlyCamera) -> gameplay::PlayerView {
    let position = fly.eye - Vec3::Z * EYE_HEIGHT;
    gameplay::PlayerView {
        position,
        velocity: Vec3::ZERO,
        eye: fly.eye,
        hull: FEET_HULL_STANDING,
    }
}

/// Pure render-pause gate (M8 focus pacing) factored for unit tests.
/// Occluded/minimized windows pause rendering; an unfocused visible window
/// still renders while the loading overlay is animating so download/worker
/// progress stays live across Alt-Tab.
fn render_allowed(
    focused: bool,
    occluded: bool,
    minimized: bool,
    window_minimized: bool,
    has_renderer: bool,
    loading_overlay: bool,
) -> bool {
    has_renderer && !occluded && !minimized && !window_minimized && (focused || loading_overlay)
}

impl App {
    fn loading_overlay_active(&self) -> bool {
        self.loading.as_ref().is_some_and(|load| load.show_overlay)
    }

    fn should_render(&self) -> bool {
        render_allowed(
            self.focused,
            self.occluded,
            self.minimized,
            self.window
                .as_ref()
                .is_some_and(|window| window.is_minimized().unwrap_or(false)),
            self.renderer.is_some(),
            self.loading_overlay_active(),
        )
    }

    fn request_redraw(&mut self) {
        if self.redraw_pending {
            return;
        }
        if let Some(window) = &self.window {
            window.request_redraw();
            self.redraw_pending = true;
        }
    }

    fn reset_perf_window(&mut self, now: Instant) {
        self.perf_window_start = now;
        self.perf_frames = 0;
        self.perf_frame_ms_sum = 0.0;
        self.perf_frame_ms_max = 0.0;
        self.perf_app_ms_sum = 0.0;
        self.perf_cpu_start = process_cpu_seconds();
    }

    fn resume_rendering(&mut self) {
        let now = Instant::now();
        self.last_frame = now;
        self.pacer.reset(now);
        self.reset_perf_window(now);
        // A queued redraw may have been suppressed while minimized/occluded;
        // clear the guard so restoring the window always produces a frame.
        self.redraw_pending = false;
        self.request_redraw();
    }

    fn log_perf_if_due(
        &mut self,
        frame_dt: f32,
        app_work: Duration,
        draws: FrameStats,
        now: Instant,
    ) {
        self.perf_frames += 1;
        let frame_ms = f64::from(frame_dt.max(0.0)) * 1000.0;
        self.perf_frame_ms_sum += frame_ms;
        self.perf_frame_ms_max = self.perf_frame_ms_max.max(frame_ms);
        self.perf_app_ms_sum += app_work.as_secs_f64() * 1000.0;
        let elapsed = now.saturating_duration_since(self.perf_window_start);
        if elapsed < Duration::from_secs(2) {
            return;
        }
        let wall = elapsed.as_secs_f64().max(1e-6);
        let frames = f64::from(self.perf_frames.max(1));
        let fps = frames / wall;
        let avg_ms = self.perf_frame_ms_sum / frames;
        let app_ms = self.perf_app_ms_sum / frames;
        let cpu_pct = match (self.perf_cpu_start, process_cpu_seconds()) {
            (Some(before), Some(after)) => Some(((after - before) / wall * 100.0).max(0.0)),
            _ => None,
        };
        let cpu_text = match cpu_pct {
            Some(pct) => format!("process cpu {pct:.1}%"),
            None => "process cpu n/a".to_string(),
        };
        let draws_text = format!(
            "draws {}/{} chunks, {}/{} tris",
            draws.chunks_drawn, draws.chunks_total, draws.triangles_drawn, draws.triangles_total
        );
        let cull_text = if self.cull.is_some() {
            format!(
                "; cull visible {}/{} (pvs {}, frustum {}, cluster {:?}, fallback {})",
                self.last_cull.visible_chunks,
                self.last_cull.total_chunks,
                self.last_cull.pvs_culled,
                self.last_cull.frustum_culled,
                self.last_cull.camera_cluster,
                self.last_cull.pvs_fallback,
            )
        } else {
            "; cull off".to_string()
        };
        eprintln!(
            "perf: {fps:.1} fps, frame avg {avg_ms:.2}ms max {:.2}ms, app cpu {app_ms:.2}ms/frame, {cpu_text}, {draws_text}{cull_text}; fps cap {}",
            self.perf_frame_ms_max, self.fps_cap
        );
        self.reset_perf_window(now);
    }

    fn set_grab(&mut self, grabbed: bool) {
        let Some(window) = &self.window else {
            return;
        };
        if grabbed {
            // Locked hides the cursor on Wayland; Confined is the fallback
            // elsewhere. Failure is non-fatal: mouse look just won't engage.
            let _ = window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
            window.set_cursor_visible(false);
        } else {
            let _ = window.set_cursor_grab(CursorGrabMode::None);
            window.set_cursor_visible(true);
        }
        self.cursor_grabbed = grabbed;
    }

    fn toggle_grab(&mut self) {
        let grabbed = !self.cursor_grabbed;
        self.set_grab(grabbed);
    }

    /// F3: flip walk <-> fly in place (pose/angles carry over via the
    /// sync helpers); also drops banked sim time and held keys so the
    /// switch itself cannot lurch.
    fn toggle_camera_mode(&mut self) {
        if self.vehicles.is_driving() {
            self.vehicle_exit_if_driving();
        }
        let mode = toggle_camera_mode(&mut self.mode, &mut self.fly, &mut self.player);
        self.ui.noclip = mode == CameraMode::Fly;
        self.stepper.reset();
        self.held.clear();
        self.combat.clear_inputs();
        eprintln!(
            "camera mode: {} (F3 toggles walk/fly) eye: ({:.1}, {:.1}, {:.1})",
            mode.label(),
            self.current_camera().eye.x,
            self.current_camera().eye.y,
            self.current_camera().eye.z,
        );
    }

    fn current_camera(&self) -> Camera {
        let mut camera = match self.mode {
            CameraMode::Fly => {
                let mut fly = self.fly;
                fly.aspect = self.aspect;
                fly.to_camera()
            }
            CameraMode::Walk => self
                .vehicles
                .camera(self.fov_y_deg, self.aspect)
                .unwrap_or_else(|| player_camera(&self.player, self.fov_y_deg, self.aspect)),
        };
        // point_viewcontrol camera override + env_shake offset.
        if let Some(over) = self.story_camera_override() {
            camera = over;
        }
        let shake = self.story_shake_offset();
        if shake.length_squared() > 0.0 {
            camera.eye += shake;
        }
        camera
    }

    /// Advance the active mode by one render frame's measured `dt`.
    ///
    /// Fly: held-key move with `dt` clamped to 0.1s (stall-safe).
    /// Walk: sample `MoveInput` once, bank `dt` (clamped to 0.1s) in
    /// the fixed-step accumulator, and run whole 1/120s steps of
    /// `PlayerController::step` against the collision world; the
    /// render then shows the latest stepped state.
    fn update_movement(&mut self, dt_secs: f32) {
        self.last_frame_dt = dt_secs;
        let story_locked = self.story_locked();
        if story_locked {
            self.combat.clear_inputs();
        }
        let vehicle_blocks_use = self
            .vehicles
            .blocks_use(vehicle::VehicleRuntime::player_point(&self.player));
        let use_held = !story_locked
            && self.mode == CameraMode::Walk
            && self.held.contains(&KeyCode::KeyE)
            && !vehicle_blocks_use;
        let view_forward = self.current_camera().forward;
        if let Some(gameplay) = self.gameplay.as_mut() {
            gameplay.set_use_held(use_held);
            let look = match self.mode {
                CameraMode::Fly => self.fly.to_camera().forward,
                CameraMode::Walk => {
                    player_camera(&self.player, self.fov_y_deg, self.aspect).forward
                }
            };
            gameplay.set_player_look_forward(look);
            gameplay.set_view_forward(view_forward);
        }
        match self.mode {
            CameraMode::Fly => {
                let dt = dt_secs.clamp(0.0, MAX_ACCUMULATED_DT);
                let mut forward = 0.0;
                let mut right = 0.0;
                let mut up = 0.0;
                if !story_locked {
                    if self.held.contains(&KeyCode::KeyW) {
                        forward += 1.0;
                    }
                    if self.held.contains(&KeyCode::KeyS) {
                        forward -= 1.0;
                    }
                    if self.held.contains(&KeyCode::KeyD) {
                        right += 1.0;
                    }
                    if self.held.contains(&KeyCode::KeyA) {
                        right -= 1.0;
                    }
                    // `yaw_right_2d` points to screen-right, so D/A map directly.
                    if self.held.contains(&KeyCode::Space) {
                        up += 1.0;
                    }
                    if self.held.contains(&KeyCode::ControlLeft)
                        || self.held.contains(&KeyCode::ControlRight)
                    {
                        up -= 1.0;
                    }
                }
                let shift = self.held.contains(&KeyCode::ShiftLeft)
                    || self.held.contains(&KeyCode::ShiftRight);
                let speed = FLY_SPEED_UNITS_PER_SEC * if shift { 3.0 } else { 1.0 };
                if !story_locked {
                    self.fly.move_by(forward, right, up, speed, dt);
                }
                // Gameplay still advances on the fixed 120 Hz step in fly mode
                // so triggers/NPCs stay deterministic while flying.
                let steps = self.stepper.consume(dt_secs);
                for _ in 0..steps {
                    if let Some(gameplay) = self.gameplay.as_mut() {
                        let view = gameplay_player_from_fly(&self.fly);
                        gameplay.step(STEP_DT, view, &self.collision);
                    }
                    self.vehicle_step_fixed(STEP_DT);
                }
            }
            CameraMode::Walk => {
                let base_input = if story_locked {
                    MoveInput::default()
                } else {
                    walk_input(&self.held)
                };
                let shift_held = !story_locked
                    && (self.held.contains(&KeyCode::ShiftLeft)
                        || self.held.contains(&KeyCode::ShiftRight));
                let steps = self.stepper.consume(dt_secs);
                for _ in 0..steps {
                    let intro_locked = self.gameplay.as_ref().is_some_and(|gameplay| {
                        gameplay.intro_active() && gameplay.intro_locks_controls()
                    });
                    let driving = self.vehicles.is_driving();
                    if driving || intro_locked {
                        self.player.detach_ladder();
                    }
                    let controls_live = !intro_locked && !story_locked && !driving;
                    let wish_moving = controls_live
                        && (base_input.forward.abs() > 1e-6 || base_input.side.abs() > 1e-6);
                    let underwater = point_underwater(&self.scene, self.current_camera().eye);
                    // Advance HEV suit aux power every fixed step: sprint /
                    // flashlight / underwater breather drain plus idle
                    // recharge. `sprinting` gates the movement tier below.
                    let suit_step = self.combat.step_suit(
                        STEP_DT,
                        engine_combat::SuitInput {
                            sprint_held: controls_live && shift_held,
                            moving: wish_moving,
                            underwater,
                        },
                    );
                    let has_suit = self.combat.has_suit();
                    let input = base_input.gate_for_suit(has_suit, suit_step.sprinting);
                    if intro_locked {
                        if let Some(gameplay) = &self.gameplay {
                            if let Some(pose) = gameplay.intro_player_pose() {
                                self.player.state.position = pose.feet;
                                self.player.state.velocity = Vec3::ZERO;
                                self.player.state.on_ground = true;
                                self.player.yaw = pose.yaw;
                                self.player.pitch = pose.pitch;
                            }
                        }
                    } else if story_locked {
                        // Story runtime owns the player during scripted control locks.
                    } else if !driving {
                        if let Some(gameplay) = &self.gameplay {
                            let world = gameplay::GameplayCollision::new(
                                &self.collision,
                                gameplay.dynamic_colliders(),
                            );
                            self.player.step(&input, STEP_DT, &world);
                        } else {
                            self.player.step(&input, STEP_DT, &self.collision);
                        }
                    }
                    // Vehicles simulate every fixed step (driven vehicle input,
                    // idle settlement for the rest) and keep the player synced
                    // to the driven seat.
                    self.vehicle_step_fixed(STEP_DT);
                    let view = gameplay_player_from_controller(&self.player);
                    let mut pending_teleport = None;
                    let (push, support) = {
                        if let Some(gameplay) = self.gameplay.as_mut() {
                            gameplay.step(STEP_DT, view, &self.collision);
                            pending_teleport = gameplay.take_pending_player_teleport();
                            (gameplay.take_player_push(), gameplay.take_player_support())
                        } else {
                            (Vec3::ZERO, None)
                        }
                    };
                    // Prop push-out is clipped against static world geometry
                    // (and can unstick an embedded player); support snaps are
                    // validated against ceilings/floors before applying.
                    if push.is_finite() && push.length_squared() > 0.0 {
                        self.apply_player_push(push);
                    }
                    if let Some(support) = support
                        && self.player.state.velocity.z <= 20.0
                    {
                        self.apply_player_support(support.top);
                    }
                    if let Some(pose) = pending_teleport {
                        self.player.state.position = pose.feet;
                        self.player.state.velocity = Vec3::ZERO;
                        self.player.yaw = pose.yaw;
                        self.player.pitch = pose.pitch;
                        self.player.detach_ladder();
                    }
                }
            }
        }
    }

    /// Current render-target size in physical pixels (falls back to the
    /// requested window size before the renderer exists).
    fn viewport_size(&self) -> (u32, u32) {
        self.renderer
            .as_ref()
            .map(|r| r.size())
            .filter(|(w, h)| *w > 0 && *h > 0)
            .unwrap_or((self.width, self.height))
    }

    /// Capture/release the mouse according to UI state: menu/console modes
    /// show the cursor and release the grab; returning to gameplay recaptures
    /// it.
    fn sync_cursor_capture(&mut self) {
        let blocked = self.ui.blocks_gameplay();
        if blocked {
            if self.cursor_grabbed {
                self.set_grab(false);
            } else if let Some(window) = &self.window {
                let _ = window.set_cursor_grab(CursorGrabMode::None);
                window.set_cursor_visible(true);
            }
        } else if self.ui_blocked_prev && !self.in_main_menu {
            self.set_grab(true);
        }
        self.ui_blocked_prev = blocked;
    }

    /// Push UI settings (Options screen / console cvars) into the renderer,
    /// the live FX flags and the scene tonemap override.
    fn apply_ui_settings(&mut self) {
        let settings = self.ui.settings;
        if self.applied_settings != Some(settings) {
            if let Some(renderer) = &mut self.renderer {
                renderer.set_lightmap_scale(settings.lightmap_scale);
                renderer.set_lighting_mode(settings.lighting_mode());
            }
            self.fx.set_particles_enabled(settings.particles);
            self.fx.set_sprites_enabled(settings.sprites);
            self.audio.set_volume(settings.volume);
            self.audio.set_muted(settings.audio_muted);
            self.applied_settings = Some(settings);
            if self.ui.persist_settings {
                let _ = settings.save_to_path(&ui_host::Settings::default_path());
            }
        }
        self.scene.tonemap = match (self.base_tonemap, settings.exposure_override) {
            (base, None) => base,
            (Some(mut tonemap), Some(exposure)) => {
                tonemap.exposure = exposure;
                Some(tonemap)
            }
            (None, Some(exposure)) => Some(TonemapDesc {
                exposure,
                percent_target: 0.5,
                min_log_lum: -8.0,
                max_log_lum: -1.0,
                rate: 1.0,
                bloom_scale: 0.0,
            }),
        };
        // env_tonemap_controller runtime hook: apply auto exposure limits /
        // percent target / rate / bloom scale from the story runtime.
        let tonemap_state = self
            .gameplay
            .as_ref()
            .map(|gameplay| *gameplay.story().tonemap());
        if let Some(state) = tonemap_state {
            self.apply_story_tonemap(&state);
        }
        self.sync_color_correction();
        if let Some(renderer) = &mut self.renderer {
            renderer.set_auto_exposure(
                settings.exposure_override.is_none() && self.scene.tonemap.is_some(),
            );
        }
    }

    /// Bump the renderer scene-cache epoch so a newly installed scene
    /// rebuilds textures/bind groups/geometry instead of reusing the
    /// previous map's GPU cache.
    fn bump_scene_epoch(&mut self) {
        self.scene_epoch = self.scene_epoch.wrapping_add(1);
        if let Some(renderer) = &mut self.renderer {
            renderer.set_scene_epoch(Some(self.scene_epoch));
        }
    }

    fn load_flags(&self) -> loading::MapLoadFlags {
        let cfg = &self.load_cfg;
        loading::MapLoadFlags {
            content: cfg.content.clone(),
            no_textures: cfg.no_textures,
            no_sky: cfg.no_sky,
            no_fog: cfg.no_fog,
            no_particles: !self.ui.settings.particles,
            no_sprites: !self.ui.settings.sprites,
            detailed_stats: cfg.detailed_stats,
            enable_cull: !cfg.no_cull,
        }
    }

    /// Start an asynchronous runtime map load (menu PLAY / map select /
    /// console `map` / campaign start). Resolution errors return immediately;
    /// load completion is handled in [`Self::poll_map_load`].
    fn start_runtime_map_load(&mut self, name: &str, campaign_start: bool) -> Result<(), String> {
        let path = resolve_map(self.load_cfg.content.as_deref(), name)?;
        let map_label = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| name.to_string());
        let request = loading::MapLoadRequest::new(path, map_label, self.load_flags())
            .with_no_entities(self.load_cfg.no_entities);
        let active = loading::spawn_map_load(
            request,
            loading::LoadKind::RuntimeMap { campaign_start },
            true,
        )?;
        self.loading = Some(active);
        Ok(())
    }

    /// Deterministic synchronous runtime map load for headless callers (no
    /// renderer/window): tests and scripted headless campaign starts install
    /// the destination map before returning. Windowed apps use the async path.
    pub(crate) fn load_runtime_map_sync(&mut self, name: &str) -> Result<(), String> {
        let path = resolve_map(self.load_cfg.content.as_deref(), name)?;
        let loaded = load_map_with_entities(
            &path,
            self.load_cfg.content.as_deref(),
            self.load_cfg.no_textures,
            self.load_cfg.no_sky,
            self.load_cfg.no_fog,
            !self.ui.settings.particles,
            !self.ui.settings.sprites,
            self.load_cfg.detailed_stats,
            !self.load_cfg.no_cull,
            self.load_cfg.no_entities,
            false,
        )
        .map_err(|e| format!("failed to load map `{name}`: {e:#}"))?;
        let map_label = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| name.to_string());
        self.apply_loaded_map(loaded, &map_label);
        Ok(())
    }

    fn start_changelevel_load(&mut self, map: &str, landmark: &str) -> Result<(), String> {
        let from_label = self.ui.menu.map_name.clone().unwrap_or_default();
        let old_yaw = self.player.yaw;
        let old_pitch = self.player.pitch;
        let carry = self.combat.export_carry();
        let path = resolve_map(self.load_cfg.content.as_deref(), map)?;
        let map_label = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| map.to_string());
        let request = loading::MapLoadRequest::new(path, map_label, self.load_flags())
            .with_no_entities(self.load_cfg.no_entities);
        let active = loading::spawn_map_load(
            request,
            loading::LoadKind::ChangeLevel {
                map: map.to_string(),
                landmark: landmark.to_string(),
                carry,
                old_yaw,
                old_pitch,
                from_label,
            },
            true,
        )?;
        self.loading = Some(active);
        Ok(())
    }

    fn start_menu_background_load(
        &mut self,
        names: Vec<String>,
        start_index: usize,
        enter_menu: bool,
        show_overlay: bool,
    ) {
        let flags = self.load_flags();
        match loading::spawn_menu_background_load(
            flags,
            names,
            start_index,
            loading::LoadKind::MenuBackground { enter_menu },
            show_overlay,
        ) {
            Ok(active) => self.loading = Some(active),
            Err(e) => {
                eprintln!("error: {e}");
                self.ui.log_error(e.clone());
                self.ui.set_error_banner(e);
            }
        }
    }

    fn install_menu_background(&mut self, result: loading::BackgroundLoadResult) {
        let loading::BackgroundLoadResult {
            name,
            mut loaded,
            names: cycle_names,
            cycle_index,
            ..
        } = result;
        loaded.fx.advance_to(self.load_cfg.particle_time);
        let camera = ui_host::background_camera(&loaded.scene, &loaded.bytes, self.fov_y_deg);
        self.base_tonemap = loaded.scene.tonemap;
        self.color_correction_runtime = false;
        self.scene = loaded.scene;
        self.lighting = loaded.lighting;
        self.lighting_time = self.load_cfg.particle_time;
        self.collision = loaded.collision;
        self.fx = loaded.fx;
        self.cull = loaded.cull;
        self.chunk_owners = loaded.chunk_owners;
        self.chunk_rules = loaded.chunk_rules;
        self.visible_mask.clear();
        self.last_cull = CullFrameStats::default();
        self.bump_scene_epoch();
        self.gameplay = loaded.gameplay;
        self.vehicles = loaded.vehicles;
        self.audio.start_map(self.gameplay.as_ref(), camera.eye);
        self.stepper.reset();
        self.held.clear();
        self.menu_bg = Some(MenuBackground {
            names: cycle_names,
            index: cycle_index,
            elapsed: 0.0,
            clock: 0.0,
            camera,
        });
        eprintln!("menu background: {name}");
        self.ui.log_info(format!("menu background: {name}"));
        self.apply_ui_settings();
    }

    fn install_startup_game(
        &mut self,
        mut loaded: LoadedMap,
        map_label: &str,
        campaign_start_chapter: Option<usize>,
        fly_start: bool,
        position: Option<[f32; 3]>,
        angles: Option<[f32; 2]>,
    ) {
        loaded.fx.advance_to(self.load_cfg.particle_time);
        let map_flow = engine_campaign::parse_map_flow(&loaded.bytes).unwrap_or_default();
        let aspect = self.aspect;
        let mode = initial_camera_mode(fly_start);
        let mut fly = initial_fly_camera(
            &loaded.scene,
            &loaded.bytes,
            position,
            angles,
            self.fov_y_deg,
            aspect,
        );
        let player = match mode {
            CameraMode::Walk => {
                let spawn = loaded
                    .gameplay
                    .as_ref()
                    .and_then(gameplay_intro_spawn)
                    .unwrap_or_else(|| {
                        resolve_player_spawn(
                            &loaded.scene,
                            &loaded.bytes,
                            Some(&loaded.collision),
                            position,
                            angles,
                        )
                    });
                eprintln!("{}", player_spawn_log_line(mode, &spawn));
                if loaded
                    .gameplay
                    .as_ref()
                    .is_some_and(gameplay::Gameplay::intro_active)
                {
                    eprintln!(
                        "[gameplay] intro active: spawn attached to intro_train_2; controls locked until train doors open (--skip-intro to bypass)"
                    );
                }
                let player = player_from_spawn(&spawn);
                sync_fly_from_player(&mut fly, &player);
                player
            }
            CameraMode::Fly => {
                let mut player = PlayerController::new(fly.eye - Vec3::Z * EYE_HEIGHT);
                sync_player_from_fly(&mut player, &fly);
                player
            }
        };
        self.combat
            .set_spawn(player.state.position, player.pitch, player.yaw);
        self.combat.clear_inputs();
        self.base_tonemap = loaded.scene.tonemap;
        self.color_correction_runtime = false;
        self.scene = loaded.scene;
        self.lighting = loaded.lighting;
        self.lighting_time = self.load_cfg.particle_time;
        self.collision = loaded.collision;
        self.fx = loaded.fx;
        self.cull = loaded.cull;
        self.chunk_owners = loaded.chunk_owners;
        self.chunk_rules = loaded.chunk_rules;
        self.visible_mask.clear();
        self.last_cull = CullFrameStats::default();
        self.bump_scene_epoch();
        self.gameplay = loaded.gameplay;
        self.vehicles = loaded.vehicles;
        self.mode = mode;
        self.fly = fly;
        self.player = player;
        self.stepper.reset();
        self.held.clear();
        self.last_frame = Instant::now();
        self.in_main_menu = false;
        self.ui.in_main_menu = false;
        self.ui.menu.close();
        self.ui.hud.visible = true;
        self.ui.error_banner = None;
        self.title = format!("source-rs viewer - {map_label}.bsp");
        if let Some(window) = &self.window {
            window.set_title(&self.title);
        }
        self.ui.set_map_name(Some(map_label.to_string()));
        let tris = self.scene.triangle_count();
        self.ui
            .log_info(format!("loaded {map_label} ({tris} triangles)"));
        eprintln!(
            "camera mode: {} (F3 toggles walk/fly); controls: WASD move, Space jump/up, Ctrl crouch/down, Shift sprint (HEV suit + aux), Alt walk (walk mode), F flashlight (HEV suit), mouse look, F1 grab, Esc pause menu, ` / F10 console; combat (walk, grab): LMB fire, RMB alt-fire, R reload, 1-4 weapons, Q last weapon, wheel cycle, E hold use (chargers/ammo crates), G push prop, F2 status, F4 entity/NPC/interactable dump; god={}",
            mode.label(),
            self.ui.god
        );
        self.apply_ui_settings();
        if let Some(chapter_hint) = campaign_start_chapter {
            self.begin_initial_campaign(map_label, Some(chapter_hint), &map_flow);
        }
        self.audio
            .start_map(self.gameplay.as_ref(), self.player.state.eye_position());
    }

    fn poll_map_load(&mut self, dt: f32) {
        let Some(mut active) = self.loading.take() else {
            return;
        };
        if let Some(completion) = active.poll(dt) {
            self.handle_load_completion(active.kind, completion);
        } else {
            self.loading = Some(active);
        }
    }

    fn handle_load_completion(
        &mut self,
        kind: loading::LoadKind,
        completion: loading::LoadCompletion,
    ) {
        match (kind, completion) {
            (
                loading::LoadKind::StartupGame {
                    campaign_start_chapter,
                    fly,
                    position,
                    angles,
                },
                loading::LoadCompletion::Map(result),
            ) => match result {
                Ok(result) => {
                    self.install_startup_game(
                        result.loaded,
                        &result.label,
                        campaign_start_chapter,
                        fly,
                        position,
                        angles,
                    );
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    self.ui.log_error(e.clone());
                    self.ui.set_error_banner(e.clone());
                    self.fatal = Some(e);
                }
            },
            (loading::LoadKind::StartupMenu, loading::LoadCompletion::Background(result)) => {
                match result {
                    Ok(result) => {
                        self.install_menu_background(result);
                        self.in_main_menu = true;
                        self.ui.in_main_menu = true;
                        self.ui.menu.open_main();
                        self.ui.set_map_name(None);
                        self.title = "source-rs viewer - main menu".to_string();
                        if let Some(window) = &self.window {
                            window.set_title(&self.title);
                        }
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        self.ui.log_error(e.clone());
                        self.ui.set_error_banner(e.clone());
                        self.fatal = Some(e);
                    }
                }
            }
            (
                loading::LoadKind::RuntimeMap { campaign_start },
                loading::LoadCompletion::Map(result),
            ) => match result {
                Ok(result) => {
                    self.apply_loaded_map(result.loaded, &result.label);
                    self.in_main_menu = false;
                    self.ui.in_main_menu = false;
                    self.ui.menu.close();
                    self.ui.hud.visible = true;
                    self.ui.clear_error_banner();
                }
                Err(e) => {
                    if campaign_start {
                        self.campaign.pending = None;
                    }
                    eprintln!("error: {e}");
                    self.ui.log_error(e.clone());
                    self.ui.set_error_banner(e);
                    if self.ui.menu.active {
                        self.ui.open_console();
                    }
                }
            },
            (
                loading::LoadKind::ChangeLevel {
                    map,
                    landmark,
                    carry,
                    old_yaw,
                    old_pitch,
                    from_label,
                },
                loading::LoadCompletion::Map(result),
            ) => match result {
                Ok(result) => {
                    self.apply_changelevel_loaded(
                        result.loaded,
                        &result.label,
                        &map,
                        &landmark,
                        &carry,
                        old_yaw,
                        old_pitch,
                        &from_label,
                    );
                    if let Some(transition) = self.transition.as_mut() {
                        transition.finish_load();
                    }
                }
                Err(e) => {
                    eprintln!("[gameplay] changelevel failed: {e}");
                    self.ui.log_error(format!("changelevel failed: {e}"));
                    self.transition = None;
                }
            },
            (
                loading::LoadKind::MenuBackground { enter_menu },
                loading::LoadCompletion::Background(result),
            ) => match result {
                Ok(result) => self.install_menu_background(result),
                Err(e) => {
                    eprintln!("error: no menu background map could be loaded ({e})");
                    self.ui.log_error(e.clone());
                    if enter_menu {
                        self.ui.set_error_banner(e);
                    }
                    if let Some(bg) = &mut self.menu_bg {
                        bg.elapsed = 0.0;
                    }
                }
            },
            (_, completion) => {
                if let Some(message) = completion.error_message().map(str::to_string) {
                    eprintln!("error: {message}");
                    self.ui.log_error(message);
                }
            }
        }
    }

    /// Install a freshly loaded map as the live gameplay map and reset the
    /// camera/player to its spawn.
    fn apply_loaded_map(&mut self, mut loaded: LoadedMap, map_label: &str) {
        loaded.fx.advance_to(self.load_cfg.particle_time);
        let map_flow = engine_campaign::parse_map_flow(&loaded.bytes).unwrap_or_default();
        let aspect = self.aspect;
        let mode = if self.ui.noclip {
            CameraMode::Fly
        } else {
            CameraMode::Walk
        };
        let mut fly = initial_fly_camera(
            &loaded.scene,
            &loaded.bytes,
            None,
            None,
            self.fov_y_deg,
            aspect,
        );
        let player = match mode {
            CameraMode::Walk => {
                let spawn = resolve_player_spawn(
                    &loaded.scene,
                    &loaded.bytes,
                    Some(&loaded.collision),
                    None,
                    None,
                );
                eprintln!("{}", player_spawn_log_line(mode, &spawn));
                let player = player_from_spawn(&spawn);
                sync_fly_from_player(&mut fly, &player);
                player
            }
            CameraMode::Fly => {
                let mut player = PlayerController::new(fly.eye - Vec3::Z * EYE_HEIGHT);
                sync_player_from_fly(&mut player, &fly);
                player
            }
        };
        self.base_tonemap = loaded.scene.tonemap;
        self.color_correction_runtime = false;
        self.scene = loaded.scene;
        self.lighting = loaded.lighting;
        self.lighting_time = self.load_cfg.particle_time;
        self.collision = loaded.collision;
        self.fx = loaded.fx;
        self.cull = loaded.cull;
        self.chunk_owners = loaded.chunk_owners;
        self.chunk_rules = loaded.chunk_rules;
        self.visible_mask.clear();
        self.last_cull = CullFrameStats::default();
        self.bump_scene_epoch();
        self.gameplay = loaded.gameplay;
        self.vehicles = loaded.vehicles;
        self.combat
            .set_spawn(player.state.position, player.pitch, player.yaw);
        self.combat.clear_inputs();
        self.mode = mode;
        self.fly = fly;
        self.player = player;
        self.audio
            .start_map(self.gameplay.as_ref(), self.player.state.eye_position());
        self.stepper.reset();
        self.held.clear();
        self.last_frame = Instant::now();
        self.title = format!("source-rs viewer - {map_label}.bsp");
        if let Some(window) = &self.window {
            window.set_title(&self.title);
        }
        self.ui.set_map_name(Some(map_label.to_string()));
        let tris = self.scene.triangle_count();
        self.ui
            .log_info(format!("loaded map {map_label} ({tris} triangles)"));
        self.apply_ui_settings();
        self.ui.clear_error_banner();
        self.campaign_on_map_loaded(map_label, &map_flow);
    }

    /// Advance the menu background clock and cycle to the next background
    /// map every [`ui_host::BACKGROUND_CYCLE_SECS`] seconds.
    fn advance_menu_background(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, MAX_ACCUMULATED_DT);
        let cycle = match &mut self.menu_bg {
            Some(bg) => {
                bg.clock += dt;
                bg.elapsed += dt;
                if self.loading.is_none()
                    && bg.elapsed >= ui_host::BACKGROUND_CYCLE_SECS
                    && bg.names.len() > 1
                {
                    bg.elapsed = 0.0;
                    Some((bg.names.clone(), (bg.index + 1) % bg.names.len()))
                } else {
                    None
                }
            }
            None => None,
        };
        if let Some((names, next)) = cycle {
            // Periodic menu backdrop cycling loads asynchronously without
            // interrupting the live menu; the finished scene swaps in later.
            self.start_menu_background_load(names, next, false, false);
        }
    }

    /// Switch to the main menu over a live background map.
    fn enter_main_menu(&mut self) {
        self.in_main_menu = true;
        self.ui.in_main_menu = true;
        self.campaign.on_enter_menu();
        self.ui.clear_error_banner();
        self.ui.menu.open_main();
        self.refresh_campaign_menu_entries();
        self.ui.set_map_name(None);
        self.held.clear();
        self.stepper.reset();
        let names = ui_host::background_map_candidates(self.load_cfg.content.as_deref());
        self.start_menu_background_load(names, 0, true, true);
        self.title = "source-rs viewer - main menu".to_string();
        if let Some(window) = &self.window {
            window.set_title(&self.title);
            window.request_redraw();
        }
    }

    /// Carry out queued UI actions (map loads, quit, camera-mode switches).
    fn process_ui_actions(&mut self, event_loop: &ActiveEventLoop) {
        let actions = std::mem::take(&mut self.ui.actions);
        for action in actions {
            match action {
                ui_host::UiAction::LoadMap(name) => {
                    self.campaign.pending = None;
                    self.campaign.on_enter_menu();
                    if let Err(e) = self.start_runtime_map_load(&name, false) {
                        eprintln!("error: {e}");
                        self.ui.log_error(e.clone());
                        self.ui.set_error_banner(e);
                        if self.ui.menu.active {
                            // Surface load errors immediately from the menu.
                            self.ui.open_console();
                        }
                    }
                }
                ui_host::UiAction::NewCampaign => {
                    if let Err(e) = self.start_campaign(campaign::CampaignStart::New) {
                        eprintln!("error: {e}");
                        self.ui.log_error(e.clone());
                        self.ui.set_error_banner(e);
                        if self.ui.menu.active {
                            self.ui.open_console();
                        }
                    }
                }
                ui_host::UiAction::ContinueCampaign => {
                    if let Err(e) = self.start_campaign(campaign::CampaignStart::Continue) {
                        eprintln!("error: {e}");
                        self.ui.log_error(e.clone());
                        self.ui.set_error_banner(e);
                        if self.ui.menu.active {
                            self.ui.open_console();
                        }
                    }
                }
                ui_host::UiAction::StartChapter(index) => {
                    if let Err(e) = self.start_campaign(campaign::CampaignStart::Chapter(index)) {
                        eprintln!("error: {e}");
                        self.ui.log_error(e.clone());
                        self.ui.set_error_banner(e);
                        if self.ui.menu.active {
                            self.ui.open_console();
                        }
                    }
                }
                ui_host::UiAction::Quit => event_loop.exit(),
                ui_host::UiAction::QuitToMenu => self.enter_main_menu(),
                ui_host::UiAction::SetCameraFly(fly) => {
                    if !self.in_main_menu && !self.ui.menu.active {
                        let target = if fly {
                            CameraMode::Fly
                        } else {
                            CameraMode::Walk
                        };
                        if self.mode != target {
                            self.toggle_camera_mode();
                            self.ui
                                .log_info(format!("camera mode: {}", self.mode.label()));
                        }
                    }
                }
                ui_host::UiAction::SndRestart => self.audio.restart_device(),
                ui_host::UiAction::PlaySound(name) => {
                    if !self.audio.play_sound(&name) {
                        let message = format!("play: sound '{name}' not found or audio disabled");
                        eprintln!("[audio] {message}");
                        self.ui.log_error(message);
                    }
                }
                ui_host::UiAction::PlayVoice(name) => {
                    if !self.audio.play_voice(&name, None) {
                        let message = format!("voice: line '{name}' not found or audio disabled");
                        eprintln!("[audio] {message}");
                        self.ui.log_error(message);
                    }
                }
                ui_host::UiAction::PlayGman => {
                    if !self.audio.play_gman_next() {
                        eprintln!("[audio] gman: playback unavailable");
                        self.ui.log_error(
                            "gman: playback unavailable (missing content or --no-audio)",
                        );
                    }
                }
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title(self.title.clone())
            .with_inner_size(LogicalSize::new(self.width, self.height));
        let window = match event_loop.create_window(attrs) {
            Ok(window) => Arc::new(window),
            Err(e) => {
                self.fatal = Some(format!("failed to create window: {e}"));
                event_loop.exit();
                return;
            }
        };
        match WindowRenderer::new(window.clone()) {
            Ok(mut renderer) => {
                let (w, h) = renderer.size();
                if h > 0 {
                    self.aspect = w as f32 / h as f32;
                    self.fly.aspect = self.aspect;
                }
                // The scene is immutable after load: skip the per-frame
                // scene-signature scan (uniform-only cvars stay live).
                renderer.set_scene_epoch(Some(1));
                self.scene_epoch = 1;
                let present = renderer.present_mode_label();
                self.renderer = Some(renderer);
                self.window = Some(window);
                eprintln!(
                    "renderer: present mode {present}; fps cap {} ({}); rendering pauses when occluded/minimized (loading overlay keeps animating while unfocused, load polling continues while hidden)",
                    self.fps_cap,
                    if self.fps_cap == 0 {
                        "uncapped, vsync only"
                    } else {
                        "active"
                    }
                );
                self.focused = true;
                self.occluded = false;
                self.minimized = false;
                let now = Instant::now();
                self.last_frame = now;
                self.pacer.reset(now);
                self.reset_perf_window(now);
                // Do not grab the pointer at startup: on Windows this can
                // freeze the cursor before the window has focus. The first
                // left click inside the window grabs it (see MouseInput).
                // Menu/console modes keep the cursor visible and ungrabbed.
                if self.ui.blocks_gameplay() {
                    if let Some(window) = &self.window {
                        let _ = window.set_cursor_grab(CursorGrabMode::None);
                        window.set_cursor_visible(true);
                    }
                    self.ui_blocked_prev = true;
                }
                self.request_redraw();
            }
            Err(e) => {
                self.fatal = Some(format!("windowed renderer creation failed: {e}"));
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        // While the loading overlay is up, input is latched off (except
        // window-management/redraw events). Non-blocking periodic menu
        // background cycling keeps the live menu interactive.
        if self.loading.as_ref().is_some_and(|load| load.show_overlay) {
            let allowed = matches!(
                &event,
                WindowEvent::CloseRequested
                    | WindowEvent::Focused(_)
                    | WindowEvent::Occluded(_)
                    | WindowEvent::Resized(_)
                    | WindowEvent::RedrawRequested
            );
            if !allowed {
                return;
            }
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(focused) => {
                self.focused = focused;
                if focused {
                    self.stepper.reset();
                    self.resume_rendering();
                    self.sync_cursor_capture();
                } else {
                    self.held.clear();
                    self.stepper.reset();
                    self.combat.clear_inputs();
                }
            }
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                if !occluded && self.focused && !self.minimized {
                    self.resume_rendering();
                }
            }
            WindowEvent::Resized(size) => {
                self.minimized = size.width == 0 || size.height == 0;
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size.width, size.height);
                }
                if size.height > 0 {
                    self.aspect = size.width as f32 / size.height as f32;
                    self.fly.aspect = self.aspect;
                }
                if self.minimized {
                    self.held.clear();
                    self.stepper.reset();
                } else if self.focused && !self.occluded {
                    self.resume_rendering();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x, position.y);
                if self.ui.menu.active && !self.ui.console.open {
                    let (w, h) = self.viewport_size();
                    self.ui
                        .menu_mouse_move(position.x as f32, position.y as f32, w, h);
                }
            }
            WindowEvent::KeyboardInput { event: key, .. } => {
                let PhysicalKey::Code(code) = key.physical_key else {
                    return;
                };

                // 1. Open console captures all keyboard input (line editing).
                if self.ui.console.open {
                    if key.state == ElementState::Pressed {
                        if ui_host::is_console_toggle_key(code) {
                            if !key.repeat {
                                self.ui.console.close();
                                self.sync_cursor_capture();
                            }
                            return;
                        }
                        if let Some(console_key) =
                            ui_host::console_key_for(code, key.text.as_deref())
                        {
                            self.ui.console_key(console_key);
                            self.process_ui_actions(event_loop);
                            self.sync_cursor_capture();
                        }
                    }
                    return;
                }

                // 2. Console toggle works from gameplay, pause menu and main menu.
                if key.state == ElementState::Pressed
                    && !key.repeat
                    && ui_host::is_console_toggle_key(code)
                {
                    self.held.clear();
                    self.stepper.reset();
                    self.ui.open_console();
                    self.sync_cursor_capture();
                    return;
                }

                // 3. Active menu captures navigation keys.
                if self.ui.menu.active {
                    if key.state == ElementState::Pressed && !key.repeat {
                        if let Some(menu_key) = ui_host::menu_key_for(code) {
                            self.ui.menu_key(menu_key);
                            self.process_ui_actions(event_loop);
                            self.sync_cursor_capture();
                        }
                    }
                    self.held.remove(&code);
                    return;
                }

                // 4. Gameplay input.
                match key.state {
                    ElementState::Pressed => {
                        if !key.repeat {
                            match code {
                                // Esc opens the pause menu (cursor visible).
                                KeyCode::Escape => {
                                    self.held.clear();
                                    self.stepper.reset();
                                    self.combat.clear_inputs();
                                    self.ui.open_pause_menu();
                                    self.sync_cursor_capture();
                                    return;
                                }
                                KeyCode::F1 => {
                                    self.toggle_grab();
                                    return;
                                }
                                KeyCode::F2 => {
                                    let s = &self.player.state;
                                    let eye = s.eye_position();
                                    let hull = if s.ducked {
                                        FEET_HULL_DUCKED
                                    } else {
                                        FEET_HULL_STANDING
                                    };
                                    let startsolid = self
                                        .collision
                                        .sweep(hull, s.position, s.position)
                                        .startsolid;
                                    let mode_label = if self.vehicles.is_driving() {
                                        "drive"
                                    } else {
                                        self.mode.label()
                                    };
                                    let map_name =
                                        self.ui.menu.map_name.clone().unwrap_or_default();
                                    let dynamic_boxes = self
                                        .gameplay
                                        .as_ref()
                                        .map(|gameplay| gameplay.dynamic_colliders().len())
                                        .unwrap_or(0);
                                    tracing::info!(
                                        "player map={} mode={} pos=({:.2},{:.2},{:.2}) eye=({:.2},{:.2},{:.2}) vel=({:.2},{:.2},{:.2}) on_ground={} ducked={} on_ladder={} ladder={:?} ladder_transit={} yaw={:.1} pitch={:.1} startsolid={} dynamic_colliders={}",
                                        if map_name.is_empty() { "-" } else { &map_name },
                                        mode_label,
                                        s.position.x,
                                        s.position.y,
                                        s.position.z,
                                        eye.x,
                                        eye.y,
                                        eye.z,
                                        s.velocity.x,
                                        s.velocity.y,
                                        s.velocity.z,
                                        s.on_ground,
                                        s.ducked,
                                        self.player.is_on_ladder(),
                                        self.player.ladder_id(),
                                        self.player.in_ladder_transit(),
                                        self.player.yaw,
                                        self.player.pitch,
                                        startsolid,
                                        dynamic_boxes
                                    );
                                    tracing::info!("{}", self.combat.log_line());
                                    tracing::info!("{}", self.combat.suit_log_line());
                                    if let Some(gameplay) = &self.gameplay {
                                        eprintln!("{}", gameplay.snapshot_line());
                                        eprintln!("{}", gameplay.story().log_line());
                                    }
                                    if !self.vehicles.is_empty() {
                                        eprintln!("{}", self.vehicles.status_line());
                                    }
                                    return;
                                }
                                // F4 dumps suit state, entity movers / NPCs / recent events.
                                KeyCode::F4 => {
                                    eprintln!("{}", self.combat.suit_log_line());
                                    eprintln!(
                                        "ladder: on={} id={:?} transit={} normal={:?}",
                                        self.player.is_on_ladder(),
                                        self.player.ladder_id(),
                                        self.player.in_ladder_transit(),
                                        self.player.ladder_normal(),
                                    );
                                    if let Some(gameplay) = &self.gameplay {
                                        eprintln!("{}", gameplay.dump_entities());
                                    }
                                    if !self.vehicles.is_empty() {
                                        eprintln!("{}", self.vehicles.dump_lines().join("\n"));
                                    }
                                    return;
                                }
                                // F3 toggles walk <-> fly without restarting.
                                KeyCode::F3 => {
                                    self.toggle_camera_mode();
                                    return;
                                }
                                _ => {}
                            }
                            // E enters/exits a nearby vehicle when applicable;
                            // otherwise it falls through to the existing
                            // gravity-gun rotate / hold-Use interactions.
                            if code == KeyCode::KeyE && self.vehicle_toggle_enter() {
                                return;
                            }
                            // Combat controls only while playing in walk
                            // mode with the pointer grabbed (not menus) and
                            // not locked by a scripted sequence/viewcontrol
                            // or driving a vehicle.
                            if self.mode == CameraMode::Walk
                                && self.cursor_grabbed
                                && !self.story_locked()
                                && !self.vehicles.is_driving()
                            {
                                match code {
                                    KeyCode::KeyR => {
                                        self.combat.request_reload();
                                        return;
                                    }
                                    // F: toggle HEV suit flashlight (suit-only;
                                    // drains aux power while on).
                                    KeyCode::KeyF => {
                                        let toggle = self.combat.toggle_flashlight();
                                        tracing::info!(
                                            "suit: flashlight toggle -> {:?} ({})",
                                            toggle,
                                            self.combat.suit_log_line()
                                        );
                                        return;
                                    }
                                    KeyCode::Digit1
                                    | KeyCode::Digit2
                                    | KeyCode::Digit3
                                    | KeyCode::Digit4
                                    | KeyCode::Digit5 => {
                                        let slot = match code {
                                            KeyCode::Digit1 => 1,
                                            KeyCode::Digit2 => 2,
                                            KeyCode::Digit3 => 3,
                                            KeyCode::Digit4 => 4,
                                            KeyCode::Digit5 => 5,
                                            _ => 6,
                                        };
                                        self.leave_gravity_gun();
                                        self.combat.select_slot(slot);
                                        return;
                                    }
                                    // Weapon slot 6: zero-point energy field
                                    // manipulator (gravity gun).
                                    KeyCode::Digit6 => {
                                        self.select_gravity_gun();
                                        return;
                                    }
                                    KeyCode::KeyQ => {
                                        self.leave_gravity_gun();
                                        self.combat.select_last_weapon();
                                        return;
                                    }
                                    KeyCode::KeyG => {
                                        self.interact_push_prop();
                                        return;
                                    }
                                    // Rotate the held gravity-gun prop.
                                    KeyCode::KeyE if self.gravity_gun_is_active() => {
                                        self.gravity_gun_rotate_input(2.5);
                                        return;
                                    }
                                    KeyCode::KeyZ if self.gravity_gun_is_active() => {
                                        self.gravity_gun_rotate_input(-2.5);
                                        return;
                                    }
                                    _ => {}
                                }
                            }
                        }
                        self.held.insert(code);
                    }
                    ElementState::Released => {
                        self.held.remove(&code);
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if self.ui.menu.active && !self.ui.console.open {
                    if let MouseScrollDelta::LineDelta(_, lines) = delta {
                        self.ui.menu_scroll(lines);
                    }
                } else if self.mode == CameraMode::Walk
                    && self.cursor_grabbed
                    && !self.ui.blocks_gameplay()
                    && !self.in_main_menu
                    && !self.vehicles.is_driving()
                {
                    let scroll = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(pos) => pos.y as f32,
                    };
                    if self.gravity_gun_is_active() {
                        if scroll != 0.0 {
                            self.gravity_gun_rotate_input(scroll.signum() * 1.2);
                        }
                    } else if scroll > 0.0 {
                        self.combat.scroll_weapon(-1);
                    } else if scroll < 0.0 {
                        self.combat.scroll_weapon(1);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => match button {
                MouseButton::Left => match state {
                    ElementState::Pressed => {
                        if self.ui.console.open {
                            return;
                        }
                        if self.ui.menu.active {
                            let (w, h) = self.viewport_size();
                            self.ui.menu_click(
                                self.cursor_pos.0 as f32,
                                self.cursor_pos.1 as f32,
                                w,
                                h,
                            );
                            self.process_ui_actions(event_loop);
                            self.sync_cursor_capture();
                            return;
                        }
                        if !self.cursor_grabbed {
                            self.set_grab(true);
                        } else if !self.ui.blocks_gameplay()
                            && !self.in_main_menu
                            && !self.story_locked()
                            && !self.vehicles.is_driving()
                        {
                            if self.gravity_gun_is_active() {
                                self.gravity_gun_input_primary();
                            } else {
                                self.combat.set_primary_held(true);
                            }
                        }
                    }
                    ElementState::Released => self.combat.set_primary_held(false),
                },
                MouseButton::Right => {
                    if state == ElementState::Pressed {
                        if self.cursor_grabbed
                            && !self.ui.blocks_gameplay()
                            && !self.in_main_menu
                            && !self.story_locked()
                            && !self.vehicles.is_driving()
                        {
                            if self.gravity_gun_is_active() {
                                self.gravity_gun_input_secondary();
                            } else {
                                self.combat.set_secondary_held(true);
                            }
                        }
                    } else {
                        self.combat.set_secondary_held(false);
                    }
                }
                _ => {}
            },
            WindowEvent::RedrawRequested => {
                self.redraw_pending = false;
                let frame_start = Instant::now();
                let dt = frame_start.duration_since(self.last_frame).as_secs_f32();
                self.last_frame = frame_start;
                self.campaign_tick(dt);
                self.ui.drain_captured_logs();
                self.poll_map_load(dt);
                if let Some(message) = self.fatal.as_ref() {
                    if self.loading.is_none() && self.window.is_none() {
                        eprintln!("error: {message}");
                    }
                    event_loop.exit();
                    return;
                }
                if !self.should_render() {
                    return;
                }
                let app_start = Instant::now();

                let (w, h) = self.viewport_size();
                if h > 0 {
                    self.aspect = w as f32 / h as f32;
                    self.fly.aspect = self.aspect;
                }
                if dt > 0.0 && dt < 1.0 {
                    let inst = 1.0 / dt;
                    self.fps_smoothed = if self.fps_smoothed <= 0.0 {
                        inst
                    } else {
                        self.fps_smoothed * 0.9 + inst * 0.1
                    };
                }

                // Loading overlay: while a blocking map load is in flight keep
                // drawing/animating the overlay (on a clear scene) so the
                // window never freezes on fade/black; the worker thread swaps
                // the map in via `poll_map_load` above when complete.
                let loading_draw =
                    self.loading
                        .as_ref()
                        .filter(|load| load.show_overlay)
                        .map(|load| {
                            let mut draw = engine_ui::DrawList::new();
                            load.state.draw_with_skin(&self.ui.skin, &mut draw, w, h);
                            draw
                        });
                if let Some(draw) = loading_draw {
                    let camera = Camera {
                        eye: Vec3::ZERO,
                        forward: Vec3::X,
                        up: Vec3::Z,
                        fov_y_deg: self.fov_y_deg,
                        aspect: self.aspect.max(0.0001),
                        znear: 1.0,
                        zfar: 30000.0,
                    };
                    let empty_scene = RenderScene::default();
                    let empty_particles = engine_render::particles::ParticleFrame {
                        materials: &[],
                        draws: &[],
                    };
                    let empty_models = engine_render::DynamicModelFrame::default();
                    let empty_skinned = engine_render::skinned::SkinnedFrame::default();
                    let render_result = {
                        let Some(renderer) = self.renderer.as_mut() else {
                            return;
                        };
                        renderer.set_frame_dt(0.0);
                        let result = renderer.render_with_scene_ui_culled_models(
                            &empty_scene,
                            &camera,
                            &empty_particles,
                            &empty_models,
                            &empty_skinned,
                            Some(&draw),
                            None,
                        );
                        (result, renderer.frame_stats())
                    };
                    let (render_result, draws_stats) = render_result;
                    let rendered_at = Instant::now();
                    match render_result {
                        Ok(()) => {}
                        Err(e) => {
                            self.fatal = Some(format!("render failed: {e}"));
                            event_loop.exit();
                            return;
                        }
                    }
                    let app_work = app_start.elapsed();
                    self.pacer.frame_rendered(rendered_at);
                    self.log_perf_if_due(dt, app_work, draws_stats, rendered_at);
                    return;
                }

                let camera;
                let status_mode: &'static str;
                let mut velocity = Vec3::ZERO;
                let mut on_ground = false;
                let map_label;

                if self.in_main_menu {
                    // Main menu: live background map, slow camera drift, cycle
                    // backgrounds every ~16s. Gameplay simulation is paused.
                    self.advance_menu_background(dt);
                    self.fx.advance_sim(dt.clamp(0.0, MAX_ACCUMULATED_DT));
                    self.ui.hud.tick(dt);
                    let clock = self.menu_bg.as_ref().map(|b| b.clock).unwrap_or(0.0);
                    camera = match &self.menu_bg {
                        Some(bg) => bg.camera.camera_at(clock, self.aspect),
                        None => self.current_camera(),
                    };
                    status_mode = "menu";
                    map_label = self
                        .menu_bg
                        .as_ref()
                        .and_then(|b| b.names.get(b.index).cloned())
                        .unwrap_or_default();
                } else if self.ui.blocks_gameplay() {
                    // Paused menu or open console: freeze movement and FX.
                    self.combat.clear_inputs();
                    self.ui.hud.tick(dt);
                    camera = self.current_camera();
                    status_mode = self.mode.label();
                    map_label = self.ui.menu.map_name.clone().unwrap_or_default();
                    if self.mode == CameraMode::Walk {
                        velocity = self.player.state.velocity;
                        on_ground = self.player.state.on_ground;
                    }
                } else if self.transition_active() {
                    // Changelevel fade in/out: freeze player input while the
                    // overlay fades; the destination map loads at full black.
                    self.combat.clear_inputs();
                    self.advance_transition(dt);
                    self.fx.advance_sim(dt.clamp(0.0, MAX_ACCUMULATED_DT));
                    self.ui.hud.tick(dt);
                    camera = self.current_camera();
                    status_mode = self.mode.label();
                    map_label = self.ui.menu.map_name.clone().unwrap_or_default();
                    if self.mode == CameraMode::Walk {
                        velocity = self.player.state.velocity;
                        on_ground = self.player.state.on_ground;
                    }
                } else {
                    self.sync_interact_vitals();
                    self.update_movement(dt);
                    if self.mode == CameraMode::Walk {
                        self.update_combat_with_targets(dt);
                        if self.combat.snapshot().health <= 0.0 {
                            // Dying drops anything held by the gravity gun.
                            self.leave_gravity_gun();
                        }
                        if self.combat.apply_respawn(&mut self.player) {
                            self.stepper.reset();
                            self.leave_gravity_gun();
                        }
                    }
                    self.process_interact_events(dt);
                    self.process_story_events(dt);
                    self.sync_story_hud();
                    self.sync_projectile_visuals();
                    self.poll_campaign_credits();
                    self.fx.advance_sim(dt.clamp(0.0, MAX_ACCUMULATED_DT));
                    self.fx.sync_decals(&mut self.scene);
                    self.ui.hud.tick(dt);
                    camera = self.current_camera();
                    status_mode = if self.vehicles.is_driving() {
                        "drive"
                    } else {
                        self.mode.label()
                    };
                    map_label = self.ui.menu.map_name.clone().unwrap_or_default();
                    if self.mode == CameraMode::Walk {
                        velocity = self.player.state.velocity;
                        on_ground = self.player.state.on_ground;
                    }
                }

                // Sync the console `god` cvar with combat and feed the HUD
                // from the combat snapshot.
                if self.combat.god() != self.ui.god {
                    self.combat.set_god(self.ui.god);
                }
                let combat_snapshot = self.combat.snapshot();
                // Viewmodel only while actively playing in walk mode; menu,
                // pause/console, fly mode and death hide it.
                let story_camera_active = self.story_camera_override().is_some();
                let viewmodel_visible = self.mode == CameraMode::Walk
                    && !self.in_main_menu
                    && !self.ui.blocks_gameplay()
                    && combat_snapshot.alive
                    && !self.vehicles.is_driving()
                    && self.ui.settings.viewmodel
                    && !story_camera_active;
                self.viewmodel.set_visible(viewmodel_visible);
                let viewmodel_dt = if viewmodel_visible {
                    dt.clamp(0.0, MAX_ACCUMULATED_DT)
                } else {
                    0.0
                };
                let look_yaw_delta = std::mem::take(&mut self.viewmodel_look_yaw_delta);
                let look_pitch_delta = std::mem::take(&mut self.viewmodel_look_pitch_delta);
                let motion = if viewmodel_visible && self.mode == CameraMode::Walk {
                    let cam = player_camera(&self.player, self.fov_y_deg, self.aspect);
                    let flat_forward =
                        Vec3::new(cam.forward.x, cam.forward.y, 0.0).normalize_or_zero();
                    let right = flat_forward.cross(Vec3::Z).normalize_or_zero();
                    let velocity = self.player.state.velocity;
                    viewmodel::ViewmodelMotionInput {
                        velocity_forward: velocity.dot(flat_forward),
                        velocity_right: velocity.dot(right),
                        vertical_velocity: velocity.z,
                        on_ground: self.player.state.on_ground,
                        look_delta_yaw_deg: look_yaw_delta,
                        look_delta_pitch_deg: look_pitch_delta,
                    }
                } else {
                    viewmodel::ViewmodelMotionInput::default()
                };
                self.viewmodel
                    .update_with_motion(viewmodel_dt, &combat_snapshot, &motion);
                self.sync_combat_hud_fields();
                if let Some(gameplay) = self.gameplay.as_ref()
                    && gameplay.gravity_gun_active()
                {
                    self.ui.hud.weapon = "GRAVITY GUN".to_string();
                    self.ui.hud.ammo = 0;
                    self.ui.hud.crosshair = combat::combat_crosshair_visible(&combat_snapshot);
                    let snap = gameplay.gravity_gun_snapshot();
                    self.ui.hud.ammo_reserve = snap.map(|s| {
                        if matches!(s.state, engine_physics::GravityGunState::Holding { .. }) {
                            s.held_mass.round() as i32
                        } else {
                            0
                        }
                    });
                }
                // Vehicle HUD: speed/weapon label, health/boost meters while
                // driving, and the persistent proximity enter/exit prompt.
                self.ui.hud.set_vehicle_meters(None, None, None);
                if let Some(v) = self.vehicles.active_vehicle() {
                    self.ui.hud.weapon = format!(
                        "{} {:.0} U/S",
                        v.kind.label().to_ascii_uppercase(),
                        v.forward_speed().abs()
                    );
                    self.ui.hud.ammo = 0;
                    self.ui.hud.ammo_reserve = None;
                    self.ui.hud.crosshair = false;
                    let label = v.kind.label().to_ascii_uppercase();
                    self.ui.hud.set_vehicle_meters(
                        Some(&label),
                        Some(v.health / v.max_health.max(1.0)),
                        if v.kind == engine_vehicle::VehicleKind::Jeep {
                            Some(v.boost)
                        } else {
                            None
                        },
                    );
                }
                self.ui.hud.crosshair &= self.ui.settings.crosshair;
                self.ui.hud.prompt = if self.in_main_menu
                    || self.ui.blocks_gameplay()
                    || self.mode != CameraMode::Walk
                {
                    None
                } else {
                    self.vehicles
                        .proximity_prompt(vehicle::VehicleRuntime::player_point(&self.player))
                };

                // Feed live state to the console `status`/`pos`/`fps` commands.
                let fwd = camera.forward;
                let yaw_deg = fwd.y.atan2(fwd.x).to_degrees();
                let pitch_down_deg = (-fwd.z).clamp(-1.0, 1.0).asin().to_degrees();
                self.ui.set_status(ui_host::RuntimeInfo {
                    map: map_label,
                    mode: status_mode,
                    triangles: self.scene.triangle_count(),
                    eye: [camera.eye.x, camera.eye.y, camera.eye.z],
                    yaw_deg,
                    pitch_down_deg,
                    velocity: [velocity.x, velocity.y, velocity.z],
                    on_ground,
                    fps: self.fps_smoothed,
                });
                self.apply_ui_settings();
                let audio_dt = dt.clamp(0.0, MAX_ACCUMULATED_DT);
                let audio_listener = engine_audio::Listener::from_eye(camera.eye, camera.forward);
                let audio_gameplay = if self.in_main_menu {
                    None
                } else {
                    self.gameplay.as_mut()
                };
                self.audio
                    .update(audio_dt, audio_listener, audio_gameplay, &mut self.combat);

                let mut cull_stats = CullFrameStats::default();
                let cull_enabled = compute_visible_mask(
                    self.cull.as_ref(),
                    &self.chunk_rules,
                    self.scene.chunks.len(),
                    &camera,
                    &mut self.visible_mask,
                    &mut cull_stats,
                );
                let hidden_brush_chunks = apply_breakable_chunk_hiding(
                    &self.chunk_owners,
                    self.gameplay
                        .as_ref()
                        .and_then(|gameplay| gameplay.broken_brush_models()),
                    self.scene.chunks.len(),
                    &mut self.visible_mask,
                );
                self.last_cull = cull_stats;

                let mut ui_draw = self.ui.draw(
                    w,
                    h,
                    !self.in_main_menu && !self.ui.menu.active && self.ui.settings.hud,
                );
                self.draw_campaign_card(&mut ui_draw, w, h);
                if let Some(alpha) = self.transition_alpha() {
                    interact::draw_transition_fade(&mut ui_draw, w, h, alpha);
                }
                self.draw_story_overlays(&mut ui_draw, w, h);
                let (materials, draws) = self.fx.frame(camera.eye);
                let particle_frame = engine_render::particles::ParticleFrame { materials, draws };
                let mut vehicle_instances = Vec::new();
                self.vehicles.append_instances(&mut vehicle_instances);
                if let Some(gameplay) = self.gameplay.as_mut() {
                    gameplay.set_external_instances(vehicle_instances);
                }
                let empty_models = engine_render::DynamicModelFrame::default();
                self.lighting
                    .apply_time(&mut self.scene, self.lighting_time);
                self.lighting_time += dt.clamp(0.0, MAX_ACCUMULATED_DT);
                let empty_skinned = engine_render::skinned::SkinnedFrame::default();
                let visible =
                    (cull_enabled || hidden_brush_chunks).then_some(self.visible_mask.as_slice());
                let scene = &self.scene;
                let viewmodel = &mut self.viewmodel;
                let flashlight = if self.mode == CameraMode::Walk
                    && !self.in_main_menu
                    && !self.ui.blocks_gameplay()
                    && combat_snapshot.alive
                    && !self.vehicles.is_driving()
                    && !story_camera_active
                    && combat_snapshot.has_suit
                    && combat_snapshot.flashlight_on
                {
                    let eye = [camera.eye.x, camera.eye.y, camera.eye.z];
                    let dir = [camera.forward.x, camera.forward.y, camera.forward.z];
                    Some(engine_render::FlashlightDesc::spot(eye, dir))
                } else {
                    None
                };
                let Some(renderer) = self.renderer.as_mut() else {
                    return;
                };
                renderer.set_frame_dt(dt);
                renderer.set_flashlight(flashlight);
                let render_result = if let Some(gameplay) = self.gameplay.as_mut() {
                    gameplay.with_render_frames(true, |model_frame, world_skinned| {
                        viewmodel.with_combined_world_skinned(
                            &camera,
                            world_skinned,
                            |skinned_frame| {
                                renderer.render_with_scene_ui_culled_models(
                                    scene,
                                    &camera,
                                    &particle_frame,
                                    model_frame,
                                    skinned_frame,
                                    Some(&ui_draw),
                                    visible,
                                )
                            },
                        )
                    })
                } else {
                    viewmodel.with_combined_world_skinned(
                        &camera,
                        &empty_skinned,
                        |skinned_frame| {
                            renderer.render_with_scene_ui_culled_models(
                                scene,
                                &camera,
                                &particle_frame,
                                &empty_models,
                                skinned_frame,
                                Some(&ui_draw),
                                visible,
                            )
                        },
                    )
                };
                let draws_stats = renderer.frame_stats();
                let rendered_at = Instant::now();
                match render_result {
                    Ok(()) => {}
                    Err(e) => {
                        self.fatal = Some(format!("render failed: {e}"));
                        event_loop.exit();
                        return;
                    }
                }
                let app_work = app_start.elapsed();
                self.pacer.frame_rendered(rendered_at);
                self.log_perf_if_due(dt, app_work, draws_stats, rendered_at);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.should_render() {
            if self.redraw_pending {
                event_loop.set_control_flow(ControlFlow::Wait);
                return;
            }
            let now = Instant::now();
            if self.pacer.is_due(now) {
                self.request_redraw();
                event_loop.set_control_flow(ControlFlow::Wait);
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(self.pacer.deadline()));
            }
            return;
        }
        // Rendering is paused (occluded/minimized, or an unfocused
        // non-overlay background load), but a worker load must keep being
        // polled and its UI state ticked so completion is installed promptly
        // and progress is current when the window becomes visible again.
        // Poll even if a redraw request is stale/suppressed while hidden.
        if self.loading.is_some() {
            let now = Instant::now();
            let dt = now
                .duration_since(self.last_frame)
                .as_secs_f32()
                .clamp(0.0, MAX_ACCUMULATED_DT);
            self.last_frame = now;
            self.poll_map_load(dt);
            if self.loading.is_some() {
                event_loop
                    .set_control_flow(ControlFlow::WaitUntil(now + Duration::from_millis(33)));
            } else {
                event_loop.set_control_flow(ControlFlow::Wait);
                if self.should_render() {
                    self.redraw_pending = false;
                    self.request_redraw();
                }
            }
            return;
        }
        event_loop.set_control_flow(ControlFlow::Wait);
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if self.cursor_grabbed
            && !self.ui.blocks_gameplay()
            && !self.in_main_menu
            && !self.story_locked()
        {
            if let DeviceEvent::MouseMotion { delta } = event {
                match self.mode {
                    CameraMode::Fly => self.fly.apply_mouse(delta.0, delta.1),
                    // Source sensitivity (FLY/MOUSE_DEG_PER_COUNT shared):
                    // yaw decreases turning right; pitch is Source
                    // pitch-down positive, so mouse-down (dy > 0) looks
                    // down. `PlayerController::look` clamps/wraps.
                    CameraMode::Walk => {
                        if self.vehicles.is_driving() {
                            self.vehicles.look(delta.0, delta.1);
                        } else {
                            let delta_yaw = -(delta.0 as f32) * MOUSE_DEG_PER_COUNT;
                            let delta_pitch = delta.1 as f32 * MOUSE_DEG_PER_COUNT;
                            self.player.look(delta_yaw, delta_pitch);
                            self.viewmodel_look_yaw_delta += delta_yaw;
                            self.viewmodel_look_pitch_delta += delta_pitch;
                        }
                    }
                }
            }
        }
    }
}

fn run_windowed(
    args: &Args,
    content: Option<PathBuf>,
    boot: WindowBoot,
    weapon_catalog: engine_combat::WeaponCatalog,
) -> anyhow::Result<()> {
    let aspect = args.width as f32 / args.height as f32;
    let mode = initial_camera_mode(args.fly);
    let fly = FlyCamera::new(Vec3::new(0.0, 0.0, EYE_HEIGHT), 0.0, 0.0, args.fov, aspect);
    let player = PlayerController::new(Vec3::ZERO);

    // UI settings: persisted values first, then explicit renderer CLI flags.
    let settings_path = ui_host::Settings::default_path();
    let mut settings = ui_host::Settings::load_from_path(&settings_path).unwrap_or_default();
    if args.no_particles {
        settings.particles = false;
    }
    if args.no_sprites {
        settings.sprites = false;
    }
    if let Some(exposure) = args.exposure {
        settings.exposure_override = Some(exposure);
    }
    if let Some(scale) = args.lightmap_scale {
        settings.lightmap_scale = scale;
    }
    if let Some(mode_name) = args.lighting_mode.as_deref() {
        settings.lighting_mode = match mode_name.to_ascii_lowercase().as_str() {
            "linear" => 0,
            "gamma" | "gamma-space" | "gammaspace" => 1,
            "gamma-lm" | "gammalightmap" => 2,
            other => bail!("unknown --lighting-mode {other:?} (gamma|linear|gamma-lm)"),
        };
    }
    let viewmodel = viewmodel::ViewmodelController::from_catalog(
        &weapon_catalog,
        content.as_deref(),
        !args.no_viewmodel,
    );
    let combat = combat::AppCombat::new(weapon_catalog, args.give_all, args.god);
    let mut ui = ui_host::UiHost::new(settings);
    ui.god = args.god;
    ui.persist_settings = true;
    let skin_report = ui.load_content_skin(content.as_deref());
    ui.log_info(skin_report.summary_line());
    ui.set_map_list(ui_host::discover_maps(content.as_deref()));
    let campaign_state =
        campaign::CampaignState::new(content.as_deref(), args.campaign_save.as_deref());
    let campaign_entries = campaign::menu_entries_for(
        &campaign_state.campaign,
        campaign_state.save_summary().as_deref(),
    );
    let campaign_has_save = campaign_state.has_save();
    ui.set_campaign_list(campaign_entries, campaign_has_save);
    ui.log_info("source-rs viewer ready - press ` or F10 for console");
    let mut audio =
        audio::AudioSystem::new(content.as_deref(), audio::AudioOptions::live(args.no_audio));
    audio.set_volume(settings.volume);
    audio.set_muted(settings.audio_muted);
    ui.log_info(audio.log_line());

    let load_cfg = LoadConfig {
        content,
        no_textures: args.no_textures,
        no_sky: args.no_sky,
        no_fog: args.no_fog,
        no_cull: args.no_cull,
        no_entities: args.no_entities,
        detailed_stats: args.stats,
        particle_time: args.particle_time,
    };
    let load_flags = loading::MapLoadFlags {
        content: load_cfg.content.clone(),
        no_textures: load_cfg.no_textures,
        no_sky: load_cfg.no_sky,
        no_fog: load_cfg.no_fog,
        no_particles: !settings.particles,
        no_sprites: !settings.sprites,
        detailed_stats: load_cfg.detailed_stats,
        enable_cull: !load_cfg.no_cull,
    };

    let (in_main_menu, title, active_load) = match boot {
        WindowBoot::Game {
            map_path,
            map_label,
            skip_intro,
            campaign_start,
        } => {
            ui.set_map_name(Some(map_label.clone()));
            let display = map_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| map_path.display().to_string());
            let title = format!("source-rs viewer - {display}");
            let request = loading::MapLoadRequest::new(map_path, map_label, load_flags)
                .with_no_entities(load_cfg.no_entities)
                .with_skip_intro(skip_intro);
            let active = loading::spawn_map_load(
                request,
                loading::LoadKind::StartupGame {
                    campaign_start_chapter: campaign_start,
                    fly: args.fly,
                    position: args.position,
                    angles: args.angles,
                },
                true,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            (false, title, active)
        }
        WindowBoot::Menu { background_names } => {
            ui.menu.open_main();
            ui.in_main_menu = true;
            ui.set_map_name(None);
            let active = loading::spawn_menu_background_load(
                load_flags,
                background_names,
                0,
                loading::LoadKind::StartupMenu,
                true,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            (true, "source-rs viewer - main menu".to_string(), active)
        }
    };
    let ui_blocked_prev = in_main_menu;
    let now = Instant::now();
    let mut app = App {
        title,
        width: args.width,
        height: args.height,
        scene: RenderScene::default(),
        collision: CollisionWorld::empty(),
        mode,
        fly,
        player,
        fov_y_deg: args.fov,
        aspect,
        stepper: FixedStepper::new(),
        window: None,
        renderer: None,
        held: HashSet::new(),
        cursor_grabbed: false,
        last_frame: now,
        last_frame_dt: 0.0,
        fx: world_fx::WorldFx::empty(),
        lighting: lighting_runtime::LightingRuntime::empty(),
        lighting_time: args.particle_time,
        combat,
        gameplay: None,
        vehicles: vehicle::VehicleRuntime::empty(),
        viewmodel,
        viewmodel_look_yaw_delta: 0.0,
        viewmodel_look_pitch_delta: 0.0,
        audio,
        fatal: None,
        ui,
        in_main_menu,
        load_cfg,
        base_tonemap: None,
        color_correction_runtime: false,
        menu_bg: None,
        cursor_pos: (0.0, 0.0),
        ui_blocked_prev,
        fps_smoothed: 0.0,
        fps_cap: args.fps_cap,
        pacer: FramePacer::new(args.fps_cap, now),
        focused: true,
        occluded: false,
        minimized: args.width == 0 || args.height == 0,
        redraw_pending: false,
        scene_epoch: 1,
        cull: None,
        chunk_owners: Vec::new(),
        chunk_rules: Vec::new(),
        visible_mask: Vec::new(),
        last_cull: CullFrameStats::default(),
        transition: None,
        loading: Some(active_load),
        campaign: campaign_state,
        applied_settings: None,
        perf_window_start: now,
        perf_frames: 0,
        perf_frame_ms_sum: 0.0,
        perf_frame_ms_max: 0.0,
        perf_app_ms_sum: 0.0,
        perf_cpu_start: process_cpu_seconds(),
    };
    if in_main_menu {
        app.set_grab(false);
    }

    let event_loop = EventLoop::new().context("failed to create event loop")?;
    event_loop.set_control_flow(ControlFlow::Wait);
    event_loop.run_app(&mut app).context("event loop failed")?;
    match app.fatal {
        Some(msg) => bail!("{msg}"),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Main-menu screenshot mode (headless menu evidence)
// ---------------------------------------------------------------------------

fn menu_gallery_path(base: &Path, screen: &str) -> PathBuf {
    let stem = base
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ui".to_string());
    let ext = base
        .extension()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ppm".to_string());
    let name = format!("{stem}-{screen}.{ext}");
    base.with_file_name(name)
}

/// Prepare one UI screen's draw list over the menu background (shared by the
/// single-screen and `--ui-screen all` headless gallery paths).
fn menu_screenshot_draw(
    ui: &mut ui_host::UiHost,
    screen: &str,
    width: u32,
    height: u32,
    background_name: &str,
) -> engine_ui::DrawList {
    ui.menu.close();
    ui.in_main_menu = true;
    ui.hud = engine_ui::hud::HudState::new();
    ui.hud.visible = true;
    match screen {
        "hud" => {
            ui.in_main_menu = false;
            ui.hud.show_health = true;
            ui.hud.health = 86;
            ui.hud.has_suit = true;
            ui.hud.armor = 64;
            ui.hud.aux_power = 73.0;
            ui.hud.flashlight_on = true;
            ui.hud.weapon = "9MM PISTOL".to_string();
            ui.hud.ammo = 12;
            ui.hud.ammo_reserve = Some(60);
            ui.hud.objective = Some("Get to the station".to_string());
            ui.hud.subtitle = Some("Barney: About time you got here.".to_string());
            ui.hud.prompt = Some("[E] enter vehicle".to_string());
            ui.hud.notify("+ picked up 9mm pistol");
            ui.hud
                .set_vehicle_meters(Some("JEEP"), Some(0.72), Some(0.45));
            ui.draw(width, height, true)
        }
        "pause" => {
            ui.menu.open_pause();
            ui.menu.set_map_name(Some("d1_trainstation_01".to_string()));
            ui.draw(width, height, false)
        }
        "options" => {
            ui.menu.open_main();
            ui.menu.screen = engine_ui::menu::MenuScreen::Options;
            ui.refresh_menu_options();
            ui.menu.option_selected = 0;
            ui.draw(width, height, false)
        }
        "campaign" => {
            ui.menu.open_main();
            ui.menu.screen = engine_ui::menu::MenuScreen::Campaign;
            let entries = crate::campaign::menu_entries_for(
                &engine_campaign::fallback_campaign(),
                Some("CH 4 WATER HAZARD (d1_canals_06)"),
            );
            ui.menu.set_campaign_list(entries, true);
            ui.menu.campaign_selected = 2;
            ui.draw(width, height, false)
        }
        "maps" => {
            ui.menu.open_main();
            ui.menu.screen = engine_ui::menu::MenuScreen::Maps;
            ui.draw(width, height, false)
        }
        "loading" => {
            let mut draw = engine_ui::DrawList::new();
            let mut state = engine_ui::LoadingState::new(background_name);
            state.set_progress(0.62, "materials");
            for _ in 0..120 {
                state.tick(1.0 / 60.0);
            }
            state.draw_with_skin(&ui.skin, &mut draw, width, height);
            draw
        }
        _ => {
            ui.menu.open_main();
            ui.draw(width, height, false)
        }
    }
}

fn run_menu_screenshot(
    args: &Args,
    loaded: &mut LoadedMap,
    content: Option<&Path>,
    background_name: &str,
) -> anyhow::Result<()> {
    let out = args
        .screenshot
        .as_ref()
        .expect("caller checked screenshot is set");
    let aspect = args.width as f32 / args.height as f32;
    let camera =
        ui_host::background_camera(&loaded.scene, &loaded.bytes, args.fov).camera_at(0.0, aspect);

    let mut renderer = Renderer::new_headless()
        .map_err(|e| anyhow::anyhow!("headless renderer creation failed: {e}"))?;
    if let Some(scale) = args.lightmap_scale {
        renderer.set_lightmap_scale(scale);
    }
    if let Some(mode) = args.lighting_mode.as_deref() {
        let code = match mode.to_ascii_lowercase().as_str() {
            "linear" => 0,
            "gamma" | "gamma-space" | "gammaspace" => 1,
            "gamma-lm" | "gammalightmap" => 2,
            other => anyhow::bail!("unknown --lighting-mode {other:?} (gamma|linear|gamma-lm)"),
        };
        if let Some(mode) = engine_render::LightingMode::from_code(code) {
            renderer.set_lighting_mode(mode);
        }
    }
    let mut scene = loaded.scene.clone();
    if let Some(exposure) = args.exposure {
        let mut tonemap = scene.tonemap.unwrap_or(TonemapDesc {
            exposure: 1.0,
            percent_target: 0.5,
            min_log_lum: -8.0,
            max_log_lum: -1.0,
            rate: 1.0,
            bloom_scale: 0.0,
        });
        tonemap.exposure = exposure;
        scene.tonemap = Some(tonemap);
    }
    loaded.lighting.apply_time(&mut scene, args.particle_time);
    let mut ui = ui_host::UiHost::default();
    let skin_report = ui.load_content_skin(content);
    ui.set_map_list(ui_host::discover_maps(content));
    ui.menu.open_main();
    ui.in_main_menu = true;
    ui.log_info(skin_report.summary_line());
    ui.log_info(format!("menu background: {background_name}"));
    let requested = args.ui_screen.trim().to_ascii_lowercase();
    let screens: Vec<&str> = if requested == "all" || requested == "gallery" {
        vec![
            "main", "options", "campaign", "maps", "pause", "hud", "loading",
        ]
    } else {
        vec![requested.as_str()]
    };
    loaded.fx.advance_to(args.particle_time);
    let (materials, draws) = loaded.fx.frame(camera.eye);
    let particle_frame = engine_render::particles::ParticleFrame { materials, draws };
    for screen in screens {
        let draw_list =
            menu_screenshot_draw(&mut ui, screen, args.width, args.height, background_name);
        let rgba = renderer
            .render_rgba_with_ui(
                &scene,
                &camera,
                args.width,
                args.height,
                &particle_frame,
                Some(&draw_list),
            )
            .map_err(|e| anyhow::anyhow!("headless render failed: {e}"))?;
        let ppm = ppm_bytes(&rgba, args.width, args.height)
            .map_err(|e| anyhow::anyhow!("screenshot encode failed: {e}"))?;
        let path = if requested == "all" || requested == "gallery" {
            menu_gallery_path(out, screen)
        } else {
            out.clone()
        };
        std::fs::write(&path, &ppm)
            .with_context(|| format!("failed to write screenshot {}", path.display()))?;
        println!(
            "screenshot: {} {}x{} {} tris ({} textured chunks, {} textures, {} props) mode: menu/{} ({}) eye: ({:.1}, {:.1}, {:.1})",
            path.display(),
            args.width,
            args.height,
            loaded.scene.triangle_count(),
            loaded.material_stats.textured_chunks,
            loaded.material_stats.textures,
            loaded.prop_stats.spawned,
            screen,
            background_name,
            camera.eye.x,
            camera.eye.y,
            camera.eye.z,
        );
    }
    Ok(())
}

/// Deterministic headless VGUI screen gallery over a cleared scene (no map
/// load required). Writes one PPM per screen into `dir`.
fn run_ui_gallery(args: &Args, content: Option<&Path>, dir: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("failed to create UI gallery dir {}", dir.display()))?;
    let mut renderer = Renderer::new_headless()
        .map_err(|e| anyhow::anyhow!("headless renderer creation failed: {e}"))?;
    let mut ui = ui_host::UiHost::default();
    let skin_report = ui.load_content_skin(content);
    ui.set_map_list(ui_host::discover_maps(content));
    ui.log_info(skin_report.summary_line());
    let camera = Camera {
        eye: Vec3::ZERO,
        forward: Vec3::X,
        up: Vec3::Z,
        fov_y_deg: args.fov,
        aspect: args.width as f32 / args.height.max(1) as f32,
        znear: 1.0,
        zfar: 30000.0,
    };
    let scene = RenderScene::default();
    let particle_frame = engine_render::particles::ParticleFrame {
        materials: &[],
        draws: &[],
    };
    let screens = [
        "main", "options", "campaign", "maps", "pause", "hud", "loading",
    ];
    for screen in screens {
        let draw_list = menu_screenshot_draw(
            &mut ui,
            screen,
            args.width,
            args.height,
            "d1_trainstation_01",
        );
        let rgba = renderer
            .render_rgba_with_ui(
                &scene,
                &camera,
                args.width,
                args.height,
                &particle_frame,
                Some(&draw_list),
            )
            .map_err(|e| anyhow::anyhow!("headless UI render failed: {e}"))?;
        let ppm = ppm_bytes(&rgba, args.width, args.height)
            .map_err(|e| anyhow::anyhow!("screenshot encode failed: {e}"))?;
        let path = dir.join(format!("{screen}.ppm"));
        std::fs::write(&path, &ppm)
            .with_context(|| format!("failed to write UI screenshot {}", path.display()))?;
        println!(
            "ui-gallery: {} ({} vertices)",
            path.display(),
            draw_list.vertex_count()
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn run() -> anyhow::Result<()> {
    let args = Args::parse();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(ui_host::MakeLogTee)
        .init();

    if args.width == 0 || args.height == 0 {
        bail!(
            "--width/--height must be non-zero, got {}x{}",
            args.width,
            args.height
        );
    }
    if !args.fov.is_finite() || !(1.0..=179.0).contains(&args.fov) {
        bail!(
            "--fov must be finite and in 1..=179 degrees, got {}",
            args.fov
        );
    }

    // `--content` wins; HL2_DIR is the env fallback (clap's env feature
    // is not enabled by this workspace's feature set).
    let content = args
        .content
        .clone()
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| {
            std::env::var_os("HL2_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });

    if !args.particle_time.is_finite() || args.particle_time < 0.0 {
        bail!(
            "--particle-time must be finite and non-negative, got {}",
            args.particle_time
        );
    }

    let weapon_catalog = combat::load_weapon_catalog(content.as_deref());
    eprintln!("{}", weapon_catalog.log_line());

    if let Some(dir) = &args.ui_gallery {
        return run_ui_gallery(&args, content.as_deref(), dir);
    }

    // Headless all-map census mode (no window; writes/prints the report).
    if args.census {
        let Some(root) = content.as_deref() else {
            bail!("--census requires --content <DIR> or HL2_DIR");
        };
        let options = census::CensusOptions {
            no_textures: args.no_textures,
            no_particles: args.no_particles,
            no_sprites: args.no_sprites,
        };
        let report = census::run_census(root, &options);
        let text = report.to_text();
        if let Some(out) = &args.census_out {
            census::write_report(&report, out)
                .with_context(|| format!("failed to write census {}", out.display()))?;
        }
        print!("{text}");
        if report.errors > 0 {
            bail!("census: {} map(s) failed to load", report.errors);
        }
        return Ok(());
    }

    // Default launch (no `--map`) or `--menu`: main menu over live background
    // maps from `$HL2_DIR/hl2/maps/background01..07.bsp`, falling back to
    // d2_coast_01 when a background map fails.
    let campaign_requested = args.campaign || args.chapter.is_some();
    if args.menu || (args.map.is_none() && !campaign_requested) {
        let background_names = ui_host::background_map_candidates(content.as_deref());
        if args.screenshot.is_some() {
            let mut attempt_names = background_names.clone();
            if !attempt_names
                .iter()
                .any(|n| n == ui_host::BACKGROUND_FALLBACK_MAP)
            {
                attempt_names.push(ui_host::BACKGROUND_FALLBACK_MAP.to_string());
            }
            let mut loaded: Option<LoadedMap> = None;
            let mut loaded_name = String::new();
            for name in &attempt_names {
                let path = match resolve_map(content.as_deref(), name) {
                    Ok(path) => path,
                    Err(e) => {
                        eprintln!("warning: menu background {name}: {e}");
                        continue;
                    }
                };
                match load_map_with_entities(
                    &path,
                    content.as_deref(),
                    args.no_textures,
                    args.no_sky,
                    args.no_fog,
                    args.no_particles,
                    args.no_sprites,
                    args.stats,
                    !args.no_cull,
                    true,
                    true,
                ) {
                    Ok(map) => {
                        eprintln!("menu background: {name} ({})", path.display());
                        loaded_name = name.clone();
                        loaded = Some(map);
                        break;
                    }
                    Err(e) => {
                        eprintln!("warning: failed to load menu background {name}: {e:#}");
                    }
                }
            }
            let Some(mut loaded) = loaded else {
                bail!(
                    "failed to load any menu background map; tried: {}",
                    attempt_names.join(", ")
                );
            };
            return run_menu_screenshot(&args, &mut loaded, content.as_deref(), &loaded_name);
        }
        return run_windowed(
            &args,
            content,
            WindowBoot::Menu { background_names },
            weapon_catalog,
        );
    }

    let campaign_requested = args.campaign || args.chapter.is_some();
    let (map_name, campaign_start_chapter) = if campaign_requested && !args.menu {
        if args.map.is_some() {
            bail!("--campaign/--chapter cannot be combined with --map");
        }
        let campaign_def = content
            .as_deref()
            .map(engine_campaign::load_campaign)
            .unwrap_or_else(engine_campaign::fallback_campaign);
        if let Some(chapter_arg) = args.chapter.as_deref() {
            let chapter_arg = chapter_arg.trim();
            let index = campaign_def
                .chapters
                .iter()
                .position(|c| c.id.eq_ignore_ascii_case(chapter_arg))
                .or_else(|| {
                    chapter_arg
                        .parse::<usize>()
                        .ok()
                        .and_then(|n| n.checked_sub(1))
                        .filter(|&i| i < campaign_def.chapters.len())
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "unknown --chapter {chapter_arg:?}; valid chapters: {}",
                        campaign_def
                            .chapters
                            .iter()
                            .map(|c| c.id.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
            (campaign_def.chapters[index].start_map.clone(), Some(index))
        } else {
            (
                campaign_def
                    .start_map()
                    .unwrap_or("d1_trainstation_01")
                    .to_string(),
                Some(0),
            )
        }
    } else {
        (args.map.as_deref().unwrap_or("").to_string(), None)
    };
    let map_path = resolve_map(content.as_deref(), &map_name).map_err(|e| anyhow::anyhow!(e))?;
    if args.screenshot.is_some() || args.benchmark_frames > 0 || args.benchmark_sim_frames > 0 {
        let mut loaded = load_map_with_entities(
            &map_path,
            content.as_deref(),
            args.no_textures,
            args.no_sky,
            args.no_fog,
            args.no_particles,
            args.no_sprites,
            args.stats,
            !args.no_cull,
            args.no_entities,
            args.skip_intro
                || args.fly
                || args.position.is_some()
                || args.angles.is_some()
                || args.benchmark_sim_frames > 0,
        )?;
        let triangles = loaded.scene.triangle_count();
        if args.screenshot.is_some() {
            return run_screenshot(
                &args,
                &mut loaded,
                triangles,
                &weapon_catalog,
                content.as_deref(),
            );
        }
        if args.benchmark_frames > 0 {
            return run_benchmark(&args, &mut loaded, triangles);
        }
        return run_sim_benchmark(&args, &mut loaded, args.benchmark_sim_frames);
    }
    let map_label = map_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| map_name.clone());
    let skip_intro =
        args.skip_intro || args.fly || args.position.is_some() || args.angles.is_some();
    run_windowed(
        &args,
        content,
        WindowBoot::Game {
            map_path,
            map_label,
            skip_intro,
            campaign_start: campaign_start_chapter,
        },
        weapon_catalog,
    )
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Tests (no window is opened by any of these)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use engine_render::{DynamicModelFrame, RenderError};

    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn camera_yaw_zero_is_plus_x_and_yaw_90_is_plus_y() {
        let at_zero = FlyCamera::new(Vec3::ZERO, 0.0, 0.0, 90.0, 1.0);
        let f = at_zero.forward();
        assert!(
            approx(f.x, 1.0) && approx(f.y, 0.0) && approx(f.z, 0.0),
            "yaw 0: {f:?}"
        );

        let at_90 = FlyCamera::new(Vec3::ZERO, 90.0, 0.0, 90.0, 1.0);
        let f = at_90.forward();
        assert!(
            approx(f.x, 0.0) && approx(f.y, 1.0) && approx(f.z, 0.0),
            "yaw 90: {f:?}"
        );

        // Source boundary: positive Source pitch looks down, so the same
        // +89 input must come out looking down (-Z), not up.
        let down = FlyCamera::new_source(Vec3::ZERO, 89.0, 0.0, 90.0, 1.0);
        assert!(
            down.forward().z < -0.99,
            "source pitch 89: {:?}",
            down.forward()
        );
    }

    #[test]
    fn camera_pitch_is_clamped() {
        let mut cam = FlyCamera::new(Vec3::ZERO, 0.0, 0.0, 90.0, 1.0);
        cam.apply_mouse(0.0, -1_000_000.0); // mouse hard up
        assert_eq!(cam.pitch_deg, PITCH_LIMIT_DEG);
        assert!(cam.forward().z > 0.99);
        cam.apply_mouse(0.0, 1_000_000.0); // mouse hard down
        assert_eq!(cam.pitch_deg, -PITCH_LIMIT_DEG);
        assert!(cam.forward().z < -0.99);
        // Construction clamps too, via either convention.
        assert_eq!(
            FlyCamera::new(Vec3::ZERO, 0.0, 500.0, 90.0, 1.0).pitch_deg,
            PITCH_LIMIT_DEG
        );
        assert_eq!(
            FlyCamera::new_source(Vec3::ZERO, -500.0, 0.0, 90.0, 1.0).pitch_deg,
            PITCH_LIMIT_DEG
        );
    }

    #[test]
    fn mouse_right_turns_right_and_strafe_right_is_minus_y_at_yaw_zero() {
        let mut cam = FlyCamera::new(Vec3::ZERO, 0.0, 0.0, 90.0, 1.0);
        cam.apply_mouse(100.0, 0.0);
        assert!(
            cam.yaw_deg < 0.0,
            "mouse right must decrease yaw: {}",
            cam.yaw_deg
        );

        // At yaw 0 facing +X with up +Z, screen-right is -Y (Source +Y is left).
        let cam = FlyCamera::new(Vec3::ZERO, 0.0, 0.0, 90.0, 1.0);
        let right = cam.yaw_right_2d();
        assert!(
            approx(right.x, 0.0) && approx(right.y, -1.0) && approx(right.z, 0.0),
            "{right:?}"
        );
        let mut moved = cam;
        moved.move_by(0.0, 1.0, 0.0, 100.0, 1.0);
        assert!(
            approx(moved.eye.y, -100.0),
            "D strafe at yaw 0: {:?}",
            moved.eye
        );
    }

    /// Unique temp content root with `hl2/maps`, `episodic/maps`, `ep2/maps`.
    fn temp_content_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "source-rs-test-{}-{tag}-{nanos}",
            std::process::id()
        ));
        for sub in ["hl2/maps", "episodic/maps", "ep2/maps"] {
            std::fs::create_dir_all(dir.join(sub)).expect("create temp maps dir");
        }
        dir
    }

    #[test]
    fn map_resolution_with_and_without_bsp_suffix() {
        let content = temp_content_dir("resolve");
        std::fs::write(content.join("hl2/maps/foo.bsp"), b"hl2").expect("write foo");
        std::fs::write(content.join("episodic/maps/bar.bsp"), b"ep1").expect("write bar");
        std::fs::write(content.join("ep2/maps/baz.bsp"), b"ep2").expect("write baz");

        // Bare name, name with suffix, and each search root in turn.
        assert_eq!(
            resolve_map(Some(&content), "foo").expect("bare foo"),
            content.join("hl2/maps/foo.bsp")
        );
        assert_eq!(
            resolve_map(Some(&content), "foo.bsp").expect("foo.bsp"),
            content.join("hl2/maps/foo.bsp")
        );
        assert_eq!(
            resolve_map(Some(&content), "bar").expect("episodic bar"),
            content.join("episodic/maps/bar.bsp")
        );
        assert_eq!(
            resolve_map(Some(&content), "baz.bsp").expect("ep2 baz"),
            content.join("ep2/maps/baz.bsp")
        );

        // An existing file path is used directly, content or not.
        let direct = content.join("hl2/maps/foo.bsp");
        assert_eq!(
            resolve_map(None, direct.to_str().expect("utf8 temp path")).expect("direct"),
            direct
        );

        let _ = std::fs::remove_dir_all(&content);
    }

    #[test]
    fn map_resolution_missing_lists_every_candidate() {
        let content = temp_content_dir("missing");
        let err = resolve_map(Some(&content), "no_such_map").expect_err("must fail");
        for sub in ["hl2/maps", "episodic/maps", "ep2/maps"] {
            let candidate = content.join(sub).join("no_such_map.bsp");
            assert!(
                err.contains(&candidate.display().to_string()),
                "error must list {candidate:?}, got: {err}"
            );
        }
        // Without a content root the error still names what was tried and
        // points at the missing configuration.
        let err = resolve_map(None, "no_such_map.bsp").expect_err("must fail");
        assert!(err.contains("no_such_map.bsp"), "got: {err}");
        assert!(err.contains("HL2_DIR"), "got: {err}");

        let _ = std::fs::remove_dir_all(&content);
    }

    #[test]
    fn ppm_header_and_rgb_bytes() {
        // 2x1: red, then green (alpha dropped).
        let rgba = [255u8, 0, 0, 255, 0, 255, 0, 128];
        let ppm = ppm_bytes(&rgba, 2, 1).expect("valid ppm");
        let header = b"P6\n2 1\n255\n";
        assert_eq!(&ppm[..header.len()], header);
        assert_eq!(&ppm[header.len()..], &[255, 0, 0, 0, 255, 0]);

        assert!(
            ppm_bytes(&[0u8; 3], 1, 1).is_err(),
            "truncated RGBA must error"
        );
        assert!(
            ppm_bytes(&[], 0, 0).is_ok(),
            "0x0 frame is an empty payload"
        );
    }

    #[test]
    fn initial_camera_honours_position_and_angles_overrides() {
        // Empty scene + no valid BSP bytes: spawn search finds nothing,
        // and the explicit overrides must still win without panicking.
        let scene = RenderScene::default();
        let fly = initial_fly_camera(
            &scene,
            &[],
            Some([10.0, 20.0, 30.0]),
            Some([0.0, 90.0]),
            90.0,
            4.0 / 3.0,
        );
        assert_eq!(fly.eye, Vec3::new(10.0, 20.0, 30.0));
        let f = fly.forward();
        assert!(
            approx(f.x, 0.0) && approx(f.y, 1.0) && approx(f.z, 0.0),
            "{f:?}"
        );
        assert_eq!(fly.to_camera().znear, 1.0);
        assert_eq!(fly.to_camera().zfar, 30000.0);
        assert_eq!(fly.to_camera().up, Vec3::Z);
    }

    fn fake_chunk(material: Option<&str>) -> engine_core::scene::MeshChunk {
        engine_core::scene::MeshChunk {
            material: material.map(str::to_owned),
            ..Default::default()
        }
    }

    #[test]
    fn synthetic_base_material_extracts_the_real_name() {
        assert_eq!(
            synthetic_base_material(
                "maps/d1_trainstation_01/metal/metalwall063a_-10432_-13632_-1403"
            ),
            Some("metal/metalwall063a")
        );
        assert_eq!(
            synthetic_base_material("maps/m/vehicle/metaltrain001e_-5424_-1856_119"),
            Some("vehicle/metaltrain001e")
        );
        // Underscores inside the base survive; only the three coords are stripped.
        assert_eq!(
            synthetic_base_material("maps/m/stone/wall_05_a_1_2_3"),
            Some("stone/wall_05_a")
        );
        // Not synthetic, or coords are not integers.
        assert_eq!(synthetic_base_material("stone/wall_05_a"), None);
        assert_eq!(synthetic_base_material("maps/m/stone/wall_x_2_3"), None);
        assert_eq!(synthetic_base_material("maps/m/stone/wall_1_2"), None);
    }

    fn shared_texture() -> TextureData {
        TextureData {
            name: "materials/shared/tex.vtf".to_string(),
            width: 1,
            height: 1,
            rgba8: vec![10, 20, 30, 255],
            mips: Vec::new(),
        }
    }

    /// Duplicate (and differently-spelled) material names resolve once,
    /// materials sharing a texture name share one `scene.textures` entry,
    /// synthetic `maps/…` pseudo-materials are retargeted to their base
    /// material, and real misses stay flat.
    #[test]
    fn wire_textures_dedupes_materials_and_texture_names() {
        let mut scene = RenderScene {
            chunks: vec![
                fake_chunk(Some("brick/brickwall")),
                fake_chunk(Some("brick/brickwall")),
                fake_chunk(Some("BRICK\\BrickWall")),
                fake_chunk(Some("concrete/wall")),
                fake_chunk(Some("missing/mat")),
                fake_chunk(Some("missing/mat")),
                fake_chunk(Some(
                    "maps/d1_trainstation_01/brick/brickwall034d_-6656_-1536_448",
                )),
                fake_chunk(Some("maps/other/concrete/wall_1_2_3")),
                fake_chunk(None),
            ],
            ..Default::default()
        };
        let calls = std::cell::RefCell::new(std::collections::HashMap::<String, usize>::new());
        let stats = wire_textures_with(&mut scene, |name| {
            *calls.borrow_mut().entry(name.to_string()).or_default() += 1;
            MaterialResolution {
                texture: match name {
                    "brick/brickwall" | "brick/brickwall034d" | "concrete/wall" => {
                        Some(shared_texture())
                    }
                    "missing/mat" => None,
                    other => panic!("resolver must not be called for {other:?}"),
                },
                ..Default::default()
            }
        });

        // One texture entry for the shared texture name; every chunk that
        // resolved (directly, retargeted, or via the shared texture) points at it.
        assert_eq!(scene.textures.len(), 1);
        assert_eq!(scene.textures[0].name, "materials/shared/tex.vtf");
        let indices: Vec<Option<u32>> = scene.chunks.iter().map(|c| c.texture).collect();
        assert_eq!(
            indices,
            vec![
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                None,
                None,
                Some(0),
                Some(0),
                None
            ]
        );
        // Each distinct material was resolved exactly once; retargeted
        // synthetics collapse onto their base, material-less chunks never
        // reach the resolver.
        let calls = calls.borrow();
        assert_eq!(calls.len(), 4, "resolver calls: {calls:?}");
        assert_eq!(calls.get("brick/brickwall"), Some(&1));
        assert_eq!(calls.get("brick/brickwall034d"), Some(&1));
        assert_eq!(calls.get("concrete/wall"), Some(&1));
        assert_eq!(calls.get("missing/mat"), Some(&1));

        assert_eq!(stats.resolved, 3);
        assert_eq!(stats.missing, 1);
        assert_eq!(stats.synthetic_retargeted, 2);
        assert_eq!(stats.synthetic_skipped, 0);
        assert_eq!(stats.textures, 1);
        assert_eq!(stats.texture_bytes, 4);
        assert_eq!(stats.textured_chunks, 6);
        assert_eq!(stats.total_chunks, 9);
        assert_eq!(stats.missing_names, ["missing/mat"]);
        let line = stats.log_line(Duration::ZERO);
        assert!(
            line.starts_with(
                "materials: 3 resolved, 1 missing (2 synthetic retargeted, 0 skipped); textures: 1 (0.0 MB)"
            ),
            "log line: {line}"
        );
        assert!(line.contains("textured chunks: 6/9"), "log line: {line}");
    }

    /// Alpha-test/translucent wiring: a resolved VMT `$alphatest`
    /// overwrites the chunk threshold, a translucent material sets
    /// `translucent = true`, resolved-once per distinct material
    /// (synthetic cubemap names share their base entry), and a
    /// world-set threshold survives when the VMT sets none — or when
    /// the material fails to resolve at all.
    #[test]
    fn wire_textures_sets_alpha_test_from_flags_and_dedupes() {
        // The flag helper: explicit reference wins, absent/non-finite
        // falls back to the 0.5 default, unflagged stays opaque.
        assert_eq!(
            alpha_test_from_flags(true, None),
            Some(DEFAULT_ALPHA_TEST_REFERENCE)
        );
        assert_eq!(DEFAULT_ALPHA_TEST_REFERENCE, 0.5);
        assert_eq!(alpha_test_from_flags(true, Some(0.25)), Some(0.25));
        assert_eq!(alpha_test_from_flags(true, Some(f32::NAN)), Some(0.5));
        assert_eq!(alpha_test_from_flags(true, Some(2.0)), Some(1.0));
        assert_eq!(alpha_test_from_flags(false, Some(0.25)), None);

        let mut chunks = vec![
            fake_chunk(Some("props/gate")),
            fake_chunk(Some("props/gate")),
            fake_chunk(Some("maps/d1_trainstation_01/props/gate_1_2_3")),
            fake_chunk(Some("brick/wall")),
            fake_chunk(Some("glass/glow")),
            fake_chunk(Some("missing/mat")),
            fake_chunk(None),
        ];
        // World-set thresholds on indices 3.. must survive wiring
        // where their (resolved) VMT sets no `$alphatest`, and where
        // the material is missing/material-less entirely.
        for chunk in &mut chunks[3..] {
            chunk.alpha_test = Some(0.9);
        }
        let mut scene = RenderScene {
            chunks,
            ..Default::default()
        };
        let calls = std::cell::RefCell::new(std::collections::HashMap::<String, usize>::new());
        let stats = wire_textures_with(&mut scene, |name| {
            *calls.borrow_mut().entry(name.to_string()).or_default() += 1;
            match name {
                "props/gate" => MaterialResolution {
                    texture: Some(shared_texture()),
                    alpha_test: alpha_test_from_flags(true, Some(0.25)),
                    translucent: false,
                    material_present: true,
                    ..Default::default()
                },
                "brick/wall" => MaterialResolution {
                    texture: Some(shared_texture()),
                    material_present: true,
                    ..Default::default()
                },
                "glass/glow" => MaterialResolution {
                    texture: Some(shared_texture()),
                    translucent: true,
                    material_present: true,
                    ..Default::default()
                },
                "missing/mat" => MaterialResolution::default(),
                other => panic!("resolver must not be called for {other:?}"),
            }
        });

        let alphas: Vec<Option<f32>> = scene.chunks.iter().map(|c| c.alpha_test).collect();
        assert_eq!(
            alphas,
            vec![
                Some(0.25),
                Some(0.25),
                Some(0.25),
                Some(0.9),
                Some(0.9),
                Some(0.9),
                Some(0.9)
            ],
            "VMT $alphatest overwrites; world-set thresholds survive otherwise"
        );
        let translucent: Vec<bool> = scene.chunks.iter().map(|c| c.translucent).collect();
        assert_eq!(
            translucent,
            vec![false, false, false, false, true, false, false]
        );
        let calls = calls.borrow();
        assert_eq!(calls.len(), 4, "resolver calls: {calls:?}");
        assert_eq!(
            calls.get("props/gate"),
            Some(&1),
            "direct + duplicate + synthetic-retargeted chunks share one resolution"
        );
        drop(calls);
        assert_eq!(stats.alpha_tested_materials, 1);
        assert_eq!(stats.alpha_tested_chunks, 3);
        assert_eq!(
            stats.sprite_alpha_chunks, 2,
            "brick/glass kept world thresholds"
        );
        assert_eq!(stats.translucent_materials, 1);
        assert_eq!(stats.translucent_chunks, 1);
        assert_eq!(stats.translucent_flagged_chunks, 1);
        assert_eq!(stats.resolved, 3);
        assert_eq!(stats.missing, 1);
        assert_eq!(stats.textured_chunks, 5);
        assert_eq!(stats.total_chunks, 7);
        let line = stats.log_line(Duration::ZERO);
        assert!(
            line.contains("alpha-tested chunks: 3 (1 materials)"),
            "log line: {line}"
        );
        assert!(line.contains("sprite-alpha chunks: 2"), "log line: {line}");
        assert!(
            line.contains("translucent materials: 1 (1 chunks)"),
            "log line: {line}"
        );
        assert!(line.contains("translucent chunks: 1"), "log line: {line}");
    }

    /// `--no-textures` forces the M1 flat look: no resolution, no scene
    /// textures, every chunk's `texture` cleared to `None`.
    #[test]
    fn wire_textures_no_textures_leaves_all_none() {
        let mut textured = fake_chunk(Some("brick/brickwall"));
        textured.texture = Some(0);
        textured.alpha_test = Some(0.5);
        let mut scene = RenderScene {
            chunks: vec![textured, fake_chunk(Some("concrete/wall"))],
            textures: vec![shared_texture()],
            ..Default::default()
        };
        let stats = wire_textures(&mut scene, None, true);
        assert!(scene.textures.is_empty());
        assert!(scene.chunks.iter().all(|c| c.texture.is_none()));
        assert!(scene.chunks.iter().all(|c| c.alpha_test.is_none()));
        assert_eq!(
            stats,
            MaterialStats {
                total_chunks: 2,
                no_textures: true,
                ..MaterialStats::default()
            }
        );
        assert!(
            stats.log_line(Duration::ZERO).contains("--no-textures"),
            "log line must note the flag: {}",
            stats.log_line(Duration::ZERO)
        );
    }

    /// Follow-up regression (coast grass as opaque blocks): a chunk
    /// with a world-set `alpha_test = Some(0.5)` and a resolved
    /// material without `$alphatest` (detail sprites) keeps `Some(0.5)`;
    /// a chunk with `None` + `$alphatest` material gets the reference;
    /// a `$translucent` material sets `translucent = true`; an
    /// unresolved material leaves both flags untouched.
    #[test]
    fn wire_textures_preserves_sprite_alpha_and_unresolved_flags() {
        let mut sprite = fake_chunk(Some("detail/detailsprites"));
        sprite.alpha_test = Some(0.5);
        let mut missing = fake_chunk(Some("missing/mat"));
        missing.alpha_test = Some(0.5);
        missing.translucent = true;
        let mut scene = RenderScene {
            chunks: vec![
                sprite,
                fake_chunk(Some("props/gate")),
                fake_chunk(Some("glass/glow")),
                missing,
            ],
            ..Default::default()
        };
        let stats = wire_textures_with(&mut scene, |name| match name {
            "detail/detailsprites" => MaterialResolution {
                texture: Some(shared_texture()),
                material_present: true,
                ..Default::default()
            },
            "props/gate" => MaterialResolution {
                texture: Some(shared_texture()),
                alpha_test: Some(0.25),
                material_present: true,
                ..Default::default()
            },
            "glass/glow" => MaterialResolution {
                texture: Some(shared_texture()),
                translucent: true,
                material_present: true,
                ..Default::default()
            },
            "missing/mat" => MaterialResolution::default(),
            other => panic!("resolver must not be called for {other:?}"),
        });
        assert_eq!(
            scene.chunks[0].alpha_test,
            Some(0.5),
            "sprite cutout preserved"
        );
        assert_eq!(
            scene.chunks[1].alpha_test,
            Some(0.25),
            "VMT $alphatest applied"
        );
        assert_eq!(scene.chunks[2].alpha_test, None);
        assert!(scene.chunks[2].translucent, "$translucent sets the flag");
        assert_eq!(
            scene.chunks[3].alpha_test,
            Some(0.5),
            "unresolved: alpha untouched"
        );
        assert!(
            scene.chunks[3].translucent,
            "unresolved: translucent untouched"
        );
        assert_eq!(stats.sprite_alpha_chunks, 1);
        assert_eq!(stats.translucent_flagged_chunks, 2);
        let line = stats.log_line(Duration::ZERO);
        assert!(line.contains("sprite-alpha chunks: 1"), "log line: {line}");
        assert!(line.contains("translucent chunks: 2"), "log line: {line}");
    }

    /// P7 fog policy wiring: `$nofog` sets `FogMode::Disabled`, additive
    /// materials set `FogMode::Additive` (normal materials return to
    /// `Normal` on re-wire), `$nofog` wins over additive, and an
    /// unresolved material preserves whatever the world set.
    #[test]
    fn wire_textures_maps_no_fog_and_additive_to_fog_mode() {
        let mut unresolved = fake_chunk(Some("missing/mat"));
        unresolved.fog_mode = FogMode::Disabled;
        let mut scene = RenderScene {
            chunks: vec![
                fake_chunk(Some("props/nofog")),
                fake_chunk(Some("glass/additive")),
                fake_chunk(Some("props/both")),
                fake_chunk(Some("brick/wall")),
                unresolved,
            ],
            ..Default::default()
        };
        // Pre-set a stale mode on a resolved chunk: re-wire must reset it.
        scene.chunks[3].fog_mode = FogMode::Additive;
        let _stats = wire_textures_with(&mut scene, |name| match name {
            "props/nofog" => MaterialResolution {
                no_fog: true,
                material_present: true,
                ..Default::default()
            },
            "glass/additive" => MaterialResolution {
                additive: true,
                translucent: true,
                material_present: true,
                ..Default::default()
            },
            "props/both" => MaterialResolution {
                no_fog: true,
                additive: true,
                material_present: true,
                ..Default::default()
            },
            "brick/wall" => MaterialResolution {
                material_present: true,
                ..Default::default()
            },
            "missing/mat" => MaterialResolution::default(),
            other => panic!("resolver must not be called for {other:?}"),
        });
        let modes: Vec<FogMode> = scene.chunks.iter().map(|c| c.fog_mode).collect();
        assert_eq!(
            modes,
            vec![
                FogMode::Disabled,
                FogMode::Additive,
                FogMode::Disabled,
                FogMode::Normal,
                FogMode::Disabled,
            ]
        );
        assert!(scene.chunks[1].translucent, "additive is still translucent");
    }

    /// `$basetexture2` wiring (M7b): a `WorldVertexTransition`
    /// material's resolved second texture dedupes into
    /// `scene.textures` (shared across materials naming it, and with
    /// base textures of the same name), lands in `chunk.texture2` for
    /// every chunk of that material, and is cleared on re-wire.
    /// Materials without one keep `None`; blend counts describe the
    /// producer weights regardless of texture resolution.
    #[test]
    fn wire_textures_resolves_texture2_and_counts_blend_chunks() {
        fn second_texture() -> TextureData {
            TextureData {
                name: "materials/second/tex.vtf".to_string(),
                width: 1,
                height: 1,
                rgba8: vec![40, 50, 60, 255],
                mips: Vec::new(),
            }
        }
        let mut blended = fake_chunk(Some("nature/blendterrain"));
        blended.blend = vec![0.0, 0.5, 1.0, 1.0];
        // Stale index from a previous wiring must not survive.
        blended.texture2 = Some(99);
        let mut blended_same = fake_chunk(Some("nature/blendterrain"));
        blended_same.blend = vec![0.25];
        let mut other_blend = fake_chunk(Some("nature/blendother"));
        other_blend.blend = vec![1.0, 1.0];
        let mut plain = fake_chunk(Some("brick/wall"));
        plain.texture2 = Some(99);
        let mut missing_blended = fake_chunk(Some("missing/mat"));
        missing_blended.blend = vec![0.5, 0.5, 0.5];
        let mut scene = RenderScene {
            chunks: vec![
                blended,
                blended_same,
                other_blend,
                plain,
                missing_blended,
                fake_chunk(None),
            ],
            ..Default::default()
        };
        let stats = wire_textures_with(&mut scene, |name| match name {
            "nature/blendterrain" => MaterialResolution {
                texture: Some(shared_texture()),
                texture2: Some(second_texture()),
                material_present: true,
                ..Default::default()
            },
            "nature/blendother" => MaterialResolution {
                // Texture2 shares the blendterrain base's name: one
                // pool entry (index 0), no second upload.
                texture: Some(second_texture()),
                texture2: Some(shared_texture()),
                material_present: true,
                ..Default::default()
            },
            "brick/wall" => MaterialResolution {
                texture: Some(shared_texture()),
                material_present: true,
                ..Default::default()
            },
            "missing/mat" => MaterialResolution::default(),
            other => panic!("resolver must not be called for {other:?}"),
        });

        // Base shared texture = 0, second texture = 1, deduped both ways.
        assert_eq!(
            scene.textures.len(),
            2,
            "textures: {:?}",
            scene.textures.iter().map(|t| &t.name).collect::<Vec<_>>()
        );
        let texture2s: Vec<Option<u32>> = scene.chunks.iter().map(|c| c.texture2).collect();
        assert_eq!(
            texture2s,
            vec![Some(1), Some(1), Some(0), None, None, None],
            "blendterrain chunks get the second texture; blendother's \
             texture2 is the shared base texture; plain/missing/material-less stay None"
        );
        assert_eq!(stats.blend_chunks, 4);
        assert_eq!(stats.blend_vertices, 4 + 1 + 2 + 3);
        assert_eq!(stats.texture2_resolved_chunks, 3);
        assert_eq!(stats.texture2_materials, 2);
        let line = stats.log_line(Duration::ZERO);
        assert!(
            line.contains("blend chunks: 4 (10 verts)"),
            "log line: {line}"
        );
        assert!(
            line.contains("texture2 resolved: 3 (2 materials)"),
            "log line: {line}"
        );
    }

    fn cube_data(name: &str) -> CubemapData {
        CubemapData {
            name: name.to_string(),
            size: 1,
            faces: std::array::from_fn(|_| vec![128, 128, 128, 255]),
        }
    }

    #[test]
    fn synthetic_material_origin_extracts_cubemap_coords() {
        assert_eq!(
            synthetic_material_origin(
                "maps/d1_trainstation_01/metal/metalwall063a_-10432_-13632_-1403"
            ),
            Some([-10432.0, -13632.0, -1403.0])
        );
        assert_eq!(
            synthetic_material_origin("maps/m/stone/wall_05_a_1_2_3"),
            Some([1.0, 2.0, 3.0])
        );
        assert_eq!(synthetic_material_origin("stone/wall"), None);
        assert_eq!(synthetic_material_origin("maps/m/stone/wall"), None);
        assert_eq!(synthetic_material_origin("maps/m/stone/wall_1_2_x"), None);
        assert_eq!(synthetic_material_origin("maps/m/_1_2_3"), None);
    }

    /// Synthetic envmap/phong wiring: local `env_cubemap` picks the
    /// nearest resolved lump-42 sample (synthetic origin > prop lighting
    /// origin > centroid), explicit cubemaps dedupe into `scene.cubemaps`,
    /// mask/exponent textures dedupe into `scene.textures`, water keeps
    /// its envmap for cubemap reflection, and re-wiring is idempotent.
    #[test]
    fn wire_textures_wires_envmap_phong_and_cubemap_selection() {
        let material_texture = |name: &str| TextureData {
            name: name.to_string(),
            width: 1,
            height: 1,
            rgba8: vec![10, 20, 30, 255],
            mips: Vec::new(),
        };
        let mut world = fake_chunk(Some("maps/testmap/metal/wall_-10_0_0"));
        world.texture = Some(99);
        let mut prop_a = fake_chunk(Some("props/metal"));
        prop_a.lighting_origin = Some([9.0, 0.0, 0.0]);
        let mut prop_b = fake_chunk(Some("props/metal"));
        prop_b.lighting_origin = Some([-9.0, 0.0, 0.0]);
        let explicit = fake_chunk(Some("props/expcube"));
        let mut water = fake_chunk(Some("water/water"));
        water.surface = SurfaceKind::Water;
        let mut missing = fake_chunk(Some("missing/mat"));
        missing.lighting_origin = Some([0.0, 0.0, 0.0]);

        let mut scene = RenderScene {
            chunks: vec![world, prop_a, prop_b, explicit, water, missing],
            cubemaps: vec![
                cube_data("materials/maps/testmap/c0_0_0.vtf"),
                cube_data("materials/maps/testmap/c-10_0_0.vtf"),
                cube_data("materials/maps/testmap/c10_0_0.vtf"),
            ],
            cubemap_samples: vec![
                CubemapSample {
                    origin: [0.0, 0.0, 0.0],
                    cubemap: Some(0),
                },
                CubemapSample {
                    origin: [-10.0, 0.0, 0.0],
                    cubemap: Some(1),
                },
                CubemapSample {
                    origin: [10.0, 0.0, 0.0],
                    cubemap: Some(2),
                },
            ],
            ..Default::default()
        };

        let env_template = |local: bool, explicit_cube: Option<CubemapData>| EnvmapResolution {
            local_cubemap: local,
            cubemap: explicit_cube,
            mask: Some((
                TextureData {
                    name: "materials/testmap/wall_mask.vtf".to_string(),
                    width: 1,
                    height: 1,
                    rgba8: vec![255, 255, 255, 255],
                    mips: Vec::new(),
                },
                false,
            )),
            tint: [0.5, 0.6, 0.7],
            contrast: 1.0,
            saturation: 0.5,
            fresnel_reflection: 0.25,
            light_scale: 0.0,
            base_alpha_mask: true,
        };
        let phong_template = || PhongResolution {
            exponent: 20.0,
            exponent_factor: 100.0,
            exponent_texture: Some(TextureData {
                name: "materials/props/metal_exp.vtf".to_string(),
                width: 1,
                height: 1,
                rgba8: vec![64, 128, 0, 255],
                mips: Vec::new(),
            }),
            tint: [1.0, 0.8, 0.6],
            boost: 2.0,
            fresnel_ranges: [0.1, 0.5, 1.0],
            albedo_tint: true,
            albedo_boost: 3.0,
            base_alpha_mask: false,
            invert_mask: true,
        };

        let resolve_once = |name: &str| -> MaterialResolution {
            match name {
                "metal/wall" => MaterialResolution {
                    texture: Some(material_texture("materials/metal/wall.vtf")),
                    envmap: Some(env_template(true, None)),
                    material_present: true,
                    ..Default::default()
                },
                "props/metal" => MaterialResolution {
                    texture: Some(material_texture("materials/props/metal.vtf")),
                    envmap: Some(env_template(true, None)),
                    phong: Some(phong_template()),
                    half_lambert: true,
                    vertex_lit: true,
                    material_present: true,
                    ..Default::default()
                },
                "props/expcube" => MaterialResolution {
                    texture: Some(material_texture("materials/props/metal.vtf")),
                    envmap: Some(env_template(
                        false,
                        Some(cube_data("materials/env/my_cube.vtf")),
                    )),
                    half_lambert: true,
                    vertex_lit: true,
                    material_present: true,
                    ..Default::default()
                },
                "water/water" => MaterialResolution {
                    texture: Some(material_texture("materials/water/water.vtf")),
                    envmap: Some(env_template(true, None)),
                    material_present: true,
                    ..Default::default()
                },
                "missing/mat" => MaterialResolution::default(),
                other => panic!("unexpected material {other:?}"),
            }
        };
        let stats = wire_textures_with(&mut scene, resolve_once);

        // Cubemap selection per chunk.
        assert_eq!(scene.chunks[0].envmap.map(|env| env.cubemap), Some(1));
        assert_eq!(scene.chunks[1].envmap.map(|env| env.cubemap), Some(2));
        assert_eq!(scene.chunks[2].envmap.map(|env| env.cubemap), Some(1));
        // Explicit cubemap appended after the map's samples.
        assert_eq!(scene.chunks[3].envmap.map(|env| env.cubemap), Some(3));
        assert_eq!(scene.cubemaps.len(), 4);
        assert_eq!(scene.cubemaps[3].name, "materials/env/my_cube.vtf");
        // Water now keeps its envmap (used as the water cubemap
        // reflection); missing material gets none.
        assert_eq!(scene.chunks[4].envmap.map(|env| env.cubemap), Some(0));
        assert!(scene.chunks[5].envmap.is_none());

        let env = scene.chunks[0].envmap.expect("world envmap");
        assert_eq!(env.tint, [0.5, 0.6, 0.7]);
        assert_eq!(env.contrast, 1.0);
        assert_eq!(env.saturation, 0.5);
        assert_eq!(env.fresnel_reflection, 0.25);
        assert!(env.base_alpha_mask);
        assert_eq!(env.mask_texture, Some(1));
        assert!(!env.mask_alpha);

        // Textures: base wall, props metal, water, shared mask, shared app
        // phong exponent texture = 5 unique entries (deduped across chunks).
        assert_eq!(scene.textures.len(), 5);
        assert_eq!(
            scene.textures[env.mask_texture.unwrap() as usize].name,
            "materials/testmap/wall_mask.vtf"
        );

        let phong = scene.chunks[1].phong.expect("prop phong");
        assert_eq!(phong.exponent, 20.0);
        assert_eq!(phong.exponent_factor, 100.0);
        assert_eq!(phong.tint, [1.0, 0.8, 0.6]);
        assert_eq!(phong.boost, 2.0);
        assert_eq!(phong.fresnel_ranges, [0.1, 0.5, 1.0]);
        assert!(phong.albedo_tint);
        assert_eq!(phong.albedo_boost, 3.0);
        assert!(phong.invert_mask);
        let exp_tex = phong.exponent_texture.expect("phong exponent texture");
        assert_eq!(
            scene.textures[exp_tex as usize].name,
            "materials/props/metal_exp.vtf"
        );
        // Both prop instances share the exponent texture index.
        assert_eq!(
            scene.chunks[2].phong.and_then(|p| p.exponent_texture),
            Some(exp_tex)
        );
        assert!(scene.chunks[1].half_lambert && scene.chunks[1].vertex_lit);
        assert!(scene.chunks[0].phong.is_none());
        assert!(!scene.chunks[0].vertex_lit);
        assert_eq!(scene.chunks[0].texture, Some(0));

        assert_eq!(stats.envmap_materials, 4);
        assert_eq!(stats.envmap_chunks, 5);
        assert_eq!(stats.phong_materials, 1);
        assert_eq!(stats.phong_chunks, 2);
        assert_eq!(stats.half_lambert_chunks, 3);
        assert_eq!(stats.vertex_lit_chunks, 3);
        let line = stats.log_line(Duration::ZERO);
        assert!(line.contains("envmap: 5 chunks (4 materials)"), "{line}");
        assert!(line.contains("phong: 2 chunks (1 materials)"), "{line}");
        assert!(line.contains("half-lambert: 3 chunks"), "{line}");

        // Re-wiring with the same resolver keeps indices/pools stable.
        let _ = wire_textures_with(&mut scene, resolve_once);
        assert_eq!(scene.cubemaps.len(), 4);
        assert_eq!(scene.textures.len(), 5);
        assert_eq!(scene.chunks[0].envmap.map(|env| env.cubemap), Some(1));
        assert_eq!(
            scene.chunks[1].phong.and_then(|p| p.exponent_texture),
            Some(exp_tex)
        );
    }

    fn sky_texture(name: &str) -> TextureData {
        TextureData {
            name: name.to_string(),
            width: 1,
            height: 1,
            rgba8: vec![1, 2, 3, 255],
            mips: Vec::new(),
        }
    }

    fn fake_sky_scene(base: &str) -> RenderScene {
        RenderScene {
            sky: Some(engine_core::scene::SkyDesc {
                material_base: base.to_string(),
                faces: [None; 6],
                scale: 1.0 / 16.0,
                camera: [0.0; 3],
                chunks: Vec::new(),
            }),
            ..Default::default()
        }
    }

    #[test]
    fn sky_base_normalization_and_candidate_order() {
        assert_eq!(sky_base_without_hdr("sky_day01_01_hdr"), "sky_day01_01");
        assert_eq!(sky_base_without_hdr("sky_day01_01_HDR"), "sky_day01_01");
        assert_eq!(sky_base_without_hdr("sky_day01_01"), "sky_day01_01");
        assert_eq!(sky_base_without_hdr("_hdr"), "");
        assert_eq!(sky_base_without_hdr("sky_hdr_x"), "sky_hdr_x");
        // Without-_hdr first, then the raw/_hdr forms, deduplicated
        // (world already strips `_hdr`, so both spellings converge).
        assert_eq!(
            sky_candidate_bases("sky_day01_01_hdr"),
            ["sky_day01_01", "sky_day01_01_hdr"]
        );
        assert_eq!(
            sky_candidate_bases("sky_day01_01"),
            ["sky_day01_01", "sky_day01_01_hdr"]
        );
        assert_eq!(
            sky_candidate_bases("skybox/sky_day01_01"),
            ["sky_day01_01", "sky_day01_01_hdr"]
        );
        // Face suffix order is rt, lf, bk, ft, up, dn, appended with
        // no separator under `skybox/` (docs/FORMATS.md §12).
        assert_eq!(SKY_FACE_SUFFIXES, ["rt", "lf", "bk", "ft", "up", "dn"]);
        assert_eq!(
            sky_face_material_candidates("sky_day01_01_hdr", "rt"),
            ["skybox/sky_day01_01rt", "skybox/sky_day01_01_hdrrt"]
        );
        assert_eq!(
            sky_face_material_candidates("sky_day01_01", "dn"),
            ["skybox/sky_day01_01dn", "skybox/sky_day01_01_hdrdn"]
        );
    }

    #[test]
    fn resolve_sky_faces_dedupes_shared_and_preexisting_textures() {
        let shared_name = "materials/skybox/sky_day01_01rt.vtf";
        let mut scene = fake_sky_scene("sky_day01_01_hdr");
        scene.textures.push(sky_texture(shared_name));
        let calls = std::cell::RefCell::new(Vec::<String>::new());
        let stats = resolve_sky_faces_with(&mut scene, |name| {
            calls.borrow_mut().push(name.to_string());
            match name {
                "skybox/sky_day01_01rt" | "skybox/sky_day01_01lf" => Some(sky_texture(shared_name)),
                "skybox/sky_day01_01bk" | "skybox/sky_day01_01ft" | "skybox/sky_day01_01up" => {
                    Some(sky_texture(&format!("materials/{name}.vtf")))
                }
                // dn resolves on neither candidate.
                _ => None,
            }
        });
        let sky = scene.sky.as_ref().expect("sky kept");
        assert_eq!(stats.base, "sky_day01_01_hdr");
        assert_eq!(stats.resolved, 5);
        assert_eq!(
            sky.faces,
            [Some(0), Some(0), Some(1), Some(2), Some(3), None],
            "rt/lf share the pre-existing texture; dn unresolved"
        );
        assert_eq!(
            scene.textures.len(),
            4,
            "shared/pre-existing deduped by name"
        );
        let calls = calls.borrow();
        assert_eq!(
            calls[0], "skybox/sky_day01_01rt",
            "rt first, without-_hdr first"
        );
        assert_eq!(
            &calls[calls.len() - 2..],
            ["skybox/sky_day01_01dn", "skybox/sky_day01_01_hdrdn"],
            "dn tried both candidates in order"
        );
        assert_eq!(
            sky_log_line(&stats, false, false),
            "sky: sky_day01_01_hdr faces resolved 5/6"
        );
    }

    #[test]
    fn hdr_sky_candidates_strip_hdr_dupes_and_order_hdr_first() {
        // Real resolver order (P20): `_hdr` material variants first, then
        // the plain LDR material, each deduplicated. A base already
        // carrying `_hdr` maps to the same two candidates. The old
        // `sky_face_material_candidates` helper keeps its LDR-first order
        // for the existing synthetic test above.
        assert_eq!(
            sky_face_material_candidates_hdr("sky_day01_01", "rt"),
            ["skybox/sky_day01_01_hdrrt", "skybox/sky_day01_01rt"]
        );
        assert_eq!(
            sky_face_material_candidates_hdr("sky_day01_01_hdr", "lf"),
            ["skybox/sky_day01_01_hdrlf", "skybox/sky_day01_01lf"]
        );
        assert_eq!(
            sky_face_material_candidates_hdr("sky_day02_02_hdr", "dn"),
            ["skybox/sky_day02_02_hdrdn", "skybox/sky_day02_02dn"]
        );
        // `materials/` / `skybox/` prefixes and backslashes normalize.
        assert_eq!(
            sky_face_material_candidates_hdr("materials/skybox\\sky_day01_01_hdr", "up"),
            ["skybox/sky_day01_01_hdrup", "skybox/sky_day01_01up"]
        );
        // `SkyStats` log appends the HDR count only when non-zero.
        let stats = SkyStats {
            base: "sky_day01_01".to_string(),
            resolved: 6,
            hdr_faces: 6,
        };
        assert_eq!(
            sky_log_line(&stats, false, false),
            "sky: sky_day01_01 faces resolved 6/6 (6 HDR-compressed)"
        );
        let ldr = SkyStats {
            hdr_faces: 0,
            ..stats
        };
        assert_eq!(
            sky_log_line(&ldr, false, false),
            "sky: sky_day01_01 faces resolved 6/6"
        );
    }

    #[test]
    fn no_sky_and_no_fog_flags_clear_faces_and_fog() {
        let mut scene = fake_sky_scene("sky_day01_01");
        scene.sky.as_mut().expect("sky").faces = [Some(0); 6];
        scene.fog = Some(FogParams {
            enabled: true,
            color: [0.5, 0.25, 1.0],
            start: 100.0,
            end: 8000.0,
            max_density: 0.75,
        });
        // Resolution is skipped under --no-sky (base still reported)...
        let stats = resolve_sky_faces(&mut scene, None, false, true);
        assert_eq!(stats.resolved, 0);
        assert_eq!(stats.base, "sky_day01_01");
        assert!(sky_log_line(&stats, true, false).contains("--no-sky"));
        scene.fog_volumes = vec![engine_core::scene::FogVolume {
            mins: [-1.0; 3],
            maxs: [1.0; 3],
            fog: Some(FogParams {
                enabled: true,
                color: [1.0, 0.0, 0.0],
                start: 0.0,
                end: 1.0,
                max_density: 1.0,
            }),
        }];
        scene.underwater_volumes = vec![engine_core::scene::UnderwaterVolume {
            mins: [-1.0; 3],
            maxs: [1.0; 3],
            surface_z: 0.0,
            min_z: -10.0,
            surface_material: None,
            fog: None,
        }];
        // ...and applying the flags clears sky (faces included) + fog
        // volumes/underwater volumes.
        // Underwater-volume detection uses the same bounds/surface rule as
        // the renderer's fog selection (eye at/below surface_z and above min_z).
        let water_scene = RenderScene {
            underwater_volumes: vec![engine_core::scene::UnderwaterVolume {
                mins: [-100.0, -100.0, -200.0],
                maxs: [100.0, 100.0, 0.0],
                surface_z: -20.0,
                min_z: -200.0,
                surface_material: None,
                fog: None,
            }],
            ..Default::default()
        };
        assert!(point_underwater(&water_scene, Vec3::new(0.0, 0.0, -30.0)));
        assert!(!point_underwater(&water_scene, Vec3::new(0.0, 0.0, -20.0)));
        assert!(!point_underwater(&water_scene, Vec3::new(0.0, 0.0, -250.0)));
        assert!(!point_underwater(
            &water_scene,
            Vec3::new(150.0, 0.0, -30.0)
        ));
        assert!(!point_underwater(
            &water_scene,
            Vec3::new(f32::NAN, 0.0, -30.0)
        ));
        // ...and applying the flags clears sky (faces included) + fog
        // volumes/underwater volumes.
        apply_ab_flags(&mut scene, true, true);
        assert!(scene.sky.is_none());
        assert!(scene.fog.is_none());
        assert!(scene.fog_volumes.is_empty());
        assert!(scene.underwater_volumes.is_empty());
        // Without the flags both survive.
        let mut scene = fake_sky_scene("sky_day01_01");
        scene.fog = Some(FogParams {
            enabled: true,
            color: [0.0; 3],
            start: 0.0,
            end: 1.0,
            max_density: 1.0,
        });
        apply_ab_flags(&mut scene, false, false);
        assert!(scene.sky.is_some());
        assert!(scene.fog.is_some());
    }

    #[test]
    fn fog_and_scene_stats_lines() {
        let fog = FogParams {
            enabled: true,
            color: [0.5, 0.25, 1.0],
            start: 100.0,
            end: 8000.0,
            max_density: 0.75,
        };
        assert_eq!(
            fog_log_line(Some(&fog), false),
            "fog: color (0.500, 0.250, 1.000) 100.0..8000.0 density 0.750"
        );
        assert_eq!(fog_log_line(None, false), "fog: none");
        assert_eq!(fog_log_line(Some(&fog), true), "fog: none (--no-fog)");

        let mut water = fake_chunk(None);
        water.surface = SurfaceKind::Water;
        water.translucent = true;
        let mut overlay = fake_chunk(None);
        overlay.translucent = true;
        let mut scene = RenderScene {
            chunks: vec![water, overlay, fake_chunk(None)],
            fog: Some(fog),
            ..Default::default()
        };
        let line = scene_stats_line(&scene, 6, false, false, false);
        assert!(
            line.contains(
                "stats: sky faces 6/6; fog on; water chunks: 1; \
                 translucent chunks: 2; overlay-ish translucent chunks: 1"
            ),
            "stats line: {line}"
        );
        scene.fog = None;
        let line = scene_stats_line(&scene, 0, true, true, false);
        assert!(
            line.contains("sky faces 0/6; fog off"),
            "stats line: {line}"
        );
        assert!(line.contains("(--no-sky)"), "stats line: {line}");
        assert!(line.contains("(--no-fog)"), "stats line: {line}");
    }

    /// With no usable content database, resolution attempts count as
    /// missing (synthetics retarget to their base first) and chunks stay flat.
    #[test]
    fn wire_textures_without_db_counts_missing_after_retargeting_synthetic() {
        let mut scene = RenderScene {
            chunks: vec![
                fake_chunk(Some("brick/brickwall")),
                fake_chunk(Some("brick/brickwall")),
                fake_chunk(Some("maps/d1_trainstation_01/brick/wall_1_2_3")),
            ],
            ..Default::default()
        };
        let stats = wire_textures(&mut scene, None, false);
        assert_eq!(stats.resolved, 0);
        assert_eq!(stats.missing, 2);
        assert_eq!(stats.synthetic_retargeted, 1);
        assert_eq!(stats.synthetic_skipped, 0);
        assert_eq!(stats.textures, 0);
        assert_eq!(stats.textured_chunks, 0);
        assert!(scene.chunks.iter().all(|c| c.texture.is_none()));
    }

    #[test]
    fn mode_toggle_preserves_eye_position_and_angles() {
        let mut player = PlayerController::new(Vec3::new(100.0, 200.0, 300.0));
        player.yaw = 30.0;
        player.pitch = 10.0; // Source pitch-down positive
        let mut fly = FlyCamera::new(Vec3::ZERO, 0.0, 0.0, 90.0, 1.0);
        let mut mode = CameraMode::Walk;

        assert_eq!(
            toggle_camera_mode(&mut mode, &mut fly, &mut player),
            CameraMode::Fly
        );
        // Eye (= feet + 64), yaw and angles carry over; pitch flips sign
        // into the fly camera's pitch-up convention.
        assert_eq!(fly.eye, Vec3::new(100.0, 200.0, 364.0));
        assert!(approx(fly.yaw_deg, 30.0), "yaw {}", fly.yaw_deg);
        assert!(approx(fly.pitch_deg, -10.0), "pitch {}", fly.pitch_deg);

        // Fly somewhere, then toggle back: eye and angles still carry.
        fly.eye = Vec3::new(-50.0, 25.0, 500.0);
        fly.yaw_deg = -45.0;
        fly.pitch_deg = 15.0; // pitch-up positive in fly convention
        assert_eq!(
            toggle_camera_mode(&mut mode, &mut fly, &mut player),
            CameraMode::Walk
        );
        assert_eq!(player.state.position, Vec3::new(-50.0, 25.0, 436.0));
        assert!(approx(player.yaw, -45.0), "yaw {}", player.yaw);
        assert!(
            approx(player.pitch, -15.0),
            "pitch {} (fly pitch-up 15 -> Source pitch-down -15)",
            player.pitch
        );
        assert_eq!(
            player.state.eye_position(),
            Vec3::new(-50.0, 25.0, 500.0),
            "toggle must not reset/offset the eye"
        );

        // Ducked round trip: eye is feet+28 in fly, and toggling back
        // must restore the same feet (not sink 36u to a standing offset).
        player.state.position = Vec3::new(10.0, 20.0, 30.0);
        player.state.ducked = true;
        assert_eq!(
            toggle_camera_mode(&mut mode, &mut fly, &mut player),
            CameraMode::Fly
        );
        assert_eq!(fly.eye, Vec3::new(10.0, 20.0, 58.0));
        assert_eq!(
            toggle_camera_mode(&mut mode, &mut fly, &mut player),
            CameraMode::Walk
        );
        assert_eq!(player.state.position, Vec3::new(10.0, 20.0, 30.0));
        assert!(player.state.ducked, "duck flag carries over the toggle");
    }

    #[test]
    fn spawn_fallback_picks_bbox_centre_on_floor_when_no_player_start() {
        let mut chunk = fake_chunk(None);
        chunk.positions = vec![[0.0, 0.0, -10.0], [100.0, 200.0, 50.0]];
        let scene = RenderScene {
            chunks: vec![chunk],
            ..Default::default()
        };
        // No valid BSP bytes -> no info_player_start -> fallback.
        let spawn = resolve_player_spawn(&scene, &[], None, None, None);
        assert_eq!(spawn.source, SpawnSource::BboxFloorCentre);
        assert_eq!(spawn.feet, Vec3::new(50.0, 100.0, -10.0));
        assert_eq!(spawn.nudges, 0);
        assert!(approx(spawn.yaw_deg, 0.0) && approx(spawn.pitch_source_deg, 0.0));

        // Explicit --position is an eye position: feet = eye - 64, so
        // screenshots land at exactly the requested eye.
        let explicit = resolve_player_spawn(
            &scene,
            &[],
            None,
            Some([10.0, 20.0, 164.0]),
            Some([5.0, 90.0]),
        );
        assert_eq!(explicit.source, SpawnSource::ExplicitPosition);
        assert_eq!(explicit.feet, Vec3::new(10.0, 20.0, 100.0));
        assert!(approx(explicit.pitch_source_deg, 5.0) && approx(explicit.yaw_deg, 90.0));
    }

    #[test]
    fn fixed_stepper_clamps_to_0_1s_and_drains_whole_steps() {
        let mut stepper = FixedStepper::new();
        assert_eq!(stepper.consume(0.0), 0);
        assert_eq!(stepper.consume(f32::NAN), 0);
        assert_eq!(
            stepper.consume(1.0),
            12,
            "1s stall clamps to 0.1s = 12 steps"
        );
        assert_eq!(stepper.consume(STEP_DT), 1);
        assert_eq!(stepper.consume(STEP_DT * 0.5), 0);
        assert_eq!(stepper.consume(STEP_DT * 0.5), 1, "remainder carries over");
    }

    #[test]
    fn walk_input_maps_keyboard_to_move_input() {
        let held: HashSet<KeyCode> = HashSet::from([
            KeyCode::KeyW,
            KeyCode::Space,
            KeyCode::ControlLeft,
            KeyCode::ShiftLeft,
        ]);
        let input = walk_input(&held);
        assert!(approx(input.forward, 1.0) && approx(input.side, 0.0));
        assert!(input.jump && input.crouch && input.sprint && !input.walk);

        let held: HashSet<KeyCode> = HashSet::from([KeyCode::KeyA, KeyCode::AltRight]);
        let input = walk_input(&held);
        assert!(approx(input.forward, 0.0) && approx(input.side, -1.0));
        assert!(input.walk && !input.jump && !input.crouch && !input.sprint);
    }

    /// HL2_DIR-gated fixture for the walk tests: real map bytes ->
    /// collision world -> resolved spawn. `None` = skip (no HL2_DIR
    /// or map unresolvable). Uses an empty scene for spawn fallback
    /// purposes only; trainstation HAS an `info_player_start`.
    fn load_trainstation_walk_fixture() -> Option<(Vec<u8>, CollisionWorld, PlayerSpawn)> {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return None;
        };
        let content = PathBuf::from(hl2_dir);
        let path = match resolve_map(Some(&content), "d1_trainstation_01") {
            Ok(path) => path,
            Err(e) => {
                println!("SKIP: {e}");
                return None;
            }
        };
        let bytes = std::fs::read(&path).expect("read trainstation");
        let build_start = Instant::now();
        let collision = CollisionWorld::from_bytes(&bytes).expect("collision world builds");
        println!(
            "collision fixture: {} solid brushes in {:?}; stats {:?}",
            collision.brush_count(),
            build_start.elapsed(),
            collision.stats()
        );
        let spawn = resolve_player_spawn(
            &RenderScene::default(),
            &bytes,
            Some(&collision),
            None,
            None,
        );
        println!("{}", player_spawn_log_line(CameraMode::Walk, &spawn));
        Some((bytes, collision, spawn))
    }

    fn horizontal_distance(a: Vec3, b: Vec3) -> f32 {
        let dx = a.x - b.x;
        let dy = a.y - b.y;
        (dx * dx + dy * dy).sqrt()
    }

    /// HL2_DIR-gated: 240 fixed steps (2s) of full forward input from
    /// the real spawn must move > 100u horizontally, stay above the
    /// floor (min z over the walk >= -40), not be startsolid after
    /// nudging, and be bit-deterministic across two runs.
    #[test]
    fn hl2_trainstation_walk_240_steps_is_deterministic() {
        let Some((_bytes, collision, spawn)) = load_trainstation_walk_fixture() else {
            return;
        };
        assert_eq!(spawn.source, SpawnSource::InfoPlayerStart);
        assert!(
            !collision
                .sweep(FEET_HULL_STANDING, spawn.feet, spawn.feet)
                .startsolid,
            "spawn must not be startsolid after nudging (nudges={})",
            spawn.nudges
        );

        let run_walk = || {
            let mut player = player_from_spawn(&spawn);
            let start = player.state.position;
            let mut min_z = start.z;
            for _ in 0..240 {
                player.step(
                    &MoveInput {
                        forward: 1.0,
                        ..Default::default()
                    },
                    STEP_DT,
                    &collision,
                );
                min_z = min_z.min(player.state.position.z);
            }
            (player, start, min_z)
        };
        let (a, start_a, min_z_a) = run_walk();
        let (b, _start_b, min_z_b) = run_walk();

        let moved = horizontal_distance(a.state.position, start_a);
        let speed2d = horizontal_distance(a.state.velocity, Vec3::ZERO);
        println!(
            "walk 240 steps: start {:?} end {:?} moved {:.1}u end_z {:.2} min_z {:.2} speed2d {:.1} on_ground {}",
            start_a,
            a.state.position,
            moved,
            a.state.position.z,
            min_z_a,
            speed2d,
            a.state.on_ground
        );
        assert!(moved > 100.0, "forward 2s must move > 100u, moved {moved}");
        assert!(
            min_z_a >= -40.0,
            "walk must stay above the floor (min z {min_z_a} < -40); end {:?}",
            a.state.position
        );
        assert!(
            a.state.position.z >= -40.0,
            "end z {} must be >= -40",
            a.state.position.z
        );
        assert_eq!(min_z_a.to_bits(), min_z_b.to_bits());
        for (x, y) in [
            (a.state.position.x, b.state.position.x),
            (a.state.position.y, b.state.position.y),
            (a.state.position.z, b.state.position.z),
            (a.state.velocity.x, b.state.velocity.x),
            (a.state.velocity.y, b.state.velocity.y),
            (a.state.velocity.z, b.state.velocity.z),
        ] {
            assert_eq!(x.to_bits(), y.to_bits(), "deterministic end state expected");
        }
    }

    /// HL2_DIR-gated: stand 60 steps, tap jump once (held for exactly
    /// one step), apex must be settled-z + 21u +/- 1.
    #[test]
    fn hl2_trainstation_jump_apex_is_about_21_units() {
        let Some((_bytes, collision, spawn)) = load_trainstation_walk_fixture() else {
            return;
        };
        let mut player = player_from_spawn(&spawn);
        for _ in 0..60 {
            player.step(&MoveInput::default(), STEP_DT, &collision);
        }
        let settled_z = player.state.position.z;
        println!(
            "jump test: spawn {:?} settled {:?} on_ground {}",
            spawn.feet, player.state.position, player.state.on_ground
        );
        assert!(player.state.on_ground, "must be standing before jump");

        let mut apex = settled_z;
        for i in 0..120 {
            player.step(
                &MoveInput {
                    jump: i == 0,
                    ..Default::default()
                },
                STEP_DT,
                &collision,
            );
            apex = apex.max(player.state.position.z);
        }
        let rise = apex - settled_z;
        println!(
            "jump apex: settled_z {settled_z:.2} apex {apex:.2} rise {rise:.2} final {:?} on_ground {}",
            player.state.position, player.state.on_ground
        );
        assert!(
            (rise - 21.0).abs() <= 1.0,
            "standing jump rise {rise} (expect 21 +/- 1)"
        );
        assert!(player.state.on_ground, "must have landed again");
    }

    /// HL2_DIR-gated: the walk screenshot path (same spawn/eye as the
    /// window) renders a non-uniform 640x360 PPM and logs walk mode.
    #[test]
    fn hl2_trainstation_walk_screenshot_is_non_uniform_and_logs_walk_mode() {
        let Some((bytes, _collision, spawn)) = load_trainstation_walk_fixture() else {
            return;
        };
        let mode = initial_camera_mode(false);
        assert_eq!(mode, CameraMode::Walk);
        let line = player_spawn_log_line(mode, &spawn);
        println!("{line}");
        assert!(line.contains("mode walk"), "log line: {line}");
        assert!(line.contains("info_player_start"), "log line: {line}");

        let (scene, _stats) =
            engine_world::build_scene_with_stats(&bytes).expect("trainstation builds");
        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let (width, height) = (640u32, 360u32);
        let aspect = width as f32 / height as f32;
        let player = player_from_spawn(&spawn);
        let camera = player_camera(&player, 90.0, aspect);
        assert_eq!(camera.eye, player.state.eye_position());
        println!(
            "walk screenshot camera: mode {} eye {:?} forward {:?}",
            mode.label(),
            camera.eye,
            camera.forward
        );
        let image = renderer
            .render_rgba(&scene, &camera, width, height)
            .expect("headless walk render succeeds");
        let first = &image[0..4];
        assert!(
            image.chunks_exact(4).any(|px| px != first),
            "640x360 walk render must not be a single flat colour"
        );
        let ppm = ppm_bytes(&image, width, height).expect("ppm encode");
        assert!(ppm.starts_with(b"P6\n640 360\n255\n"), "ppm header");
        assert_eq!(
            ppm.len(),
            "P6\n640 360\n255\n".len() + (width * height * 3) as usize
        );
    }

    /// HL2_DIR-gated integration: real map -> scene -> wired textures ->
    /// 640x360 headless render must be non-uniform with far more distinct
    /// colours than the flat M1 image (~63). Skips (passes) when HL2_DIR
    /// is unset or no GPU adapter exists; never opens a window.
    #[test]
    fn hl2_trainstation_textured_headless_render_is_non_uniform() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let bytes = std::fs::read(&path).expect("read trainstation");
        let load_start = Instant::now();
        let (mut scene, stats) =
            engine_world::build_scene_with_stats(&bytes).expect("trainstation builds");
        assert!(stats.triangles > 0, "expected triangles, got {stats:?}");

        let db = AssetDb::open(&content).expect("open HL2 content");
        let material_stats = wire_textures(&mut scene, Some(&db), false);
        let load_trace = load_start.elapsed();
        println!("{}", material_stats.log_line(load_trace));
        assert_eq!(
            material_stats.textures,
            scene.textures.len(),
            "stats must describe the wired scene"
        );
        let textured_chunks = scene
            .chunks
            .iter()
            .filter(|chunk| chunk.texture.is_some())
            .count();
        assert_eq!(textured_chunks, material_stats.textured_chunks);
        assert!(
            textured_chunks >= 100,
            "expected >= 100 textured chunks, got {textured_chunks} \
             (resolved={}, missing={}, synthetic skipped={}, textures={})",
            material_stats.resolved,
            material_stats.missing,
            material_stats.synthetic_skipped,
            material_stats.textures,
        );
        assert!(
            material_stats.resolved > 0,
            "expected some resolved materials, got {material_stats:?}"
        );
        // Alpha-tested cutout materials (e.g. the perforated station
        // gate) must actually reach some chunks after VMT wiring.
        let alpha_tested_chunks = scene
            .chunks
            .iter()
            .filter(|chunk| chunk.alpha_test.is_some())
            .count();
        // Scene count = VMT-$alphatest chunks + preserved world-set
        // sprite cutouts (stats.sprite_alpha_chunks).
        assert_eq!(
            alpha_tested_chunks,
            material_stats.alpha_tested_chunks + material_stats.sprite_alpha_chunks
        );
        let mut alpha_materials: Vec<String> = scene
            .chunks
            .iter()
            .filter(|chunk| chunk.alpha_test.is_some())
            .filter_map(|chunk| chunk.material.clone())
            .collect();
        alpha_materials.sort();
        alpha_materials.dedup();
        println!(
            "alpha-tested chunks: {} ({} distinct chunk materials: {})",
            alpha_tested_chunks,
            alpha_materials.len(),
            alpha_materials.join(", ")
        );
        assert!(
            alpha_tested_chunks >= 1,
            "expected >= 1 alpha-tested chunk in d1_trainstation_01, got 0 \
             (resolved={}, alpha materials={}, translucent materials={})",
            material_stats.resolved,
            material_stats.alpha_tested_materials,
            material_stats.translucent_materials,
        );

        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let (width, height) = (640u32, 360u32);
        let aspect = width as f32 / height as f32;
        let fly = initial_fly_camera(&scene, &bytes, None, None, 90.0, aspect);
        let image = renderer
            .render_rgba(&scene, &fly.to_camera(), width, height)
            .expect("headless render succeeds");
        assert_eq!(image.len(), (width * height * 4) as usize);
        let first = &image[0..4];
        let non_uniform = image.chunks_exact(4).any(|px| px != first);
        assert!(
            non_uniform,
            "640x360 textured render of d1_trainstation_01 must not be a single flat colour"
        );
        // Flat M1 shading produced ~63 distinct colours on this map;
        // real textures (envision + interpolation) must clear that bar.
        let distinct_colours: HashSet<[u8; 3]> = image
            .chunks_exact(4)
            .map(|px| [px[0], px[1], px[2]])
            .collect();
        println!(
            "textured 640x360 render: {} distinct colours (flat M1 was ~63)",
            distinct_colours.len()
        );
        assert!(
            distinct_colours.len() > 64,
            "expected > 64 distinct colours with textures, got {}",
            distinct_colours.len()
        );

        // PPM writing still works on the textured frame.
        let ppm = ppm_bytes(&image, width, height).expect("ppm encode");
        assert!(ppm.starts_with(b"P6\n640 360\n255\n"), "ppm header");
        assert_eq!(
            ppm.len(),
            "P6\n640 360\n255\n".len() + (width * height * 3) as usize
        );
    }

    // ---------- static props (M5c) ----------

    fn fake_static_prop(
        prop_type: u16,
        origin: [f32; 3],
        angles: [f32; 3],
    ) -> asset_bsp::StaticProp {
        asset_bsp::StaticProp {
            origin,
            angles,
            prop_type,
            first_leaf: 0,
            leaf_count: 0,
            solid: 6,
            flags: 0,
            skin: 0,
            fade_min_dist: 0.0,
            fade_max_dist: 0.0,
            lighting_origin: [0.0, 0.0, 0.0],
            forced_fade_scale: 1.0,
            min_dx_level: 0,
            max_dx_level: 0,
            lightmap_resolution: [0, 0],
            diffuse_modulation: 0,
            disable_x360: 0,
            flags_ex: 0,
            uniform_scale: 1.0,
        }
    }

    fn fake_model_mesh(material: &str) -> asset_mdl::ModelMesh {
        asset_mdl::ModelMesh {
            positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uv: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
            material: material.to_string(),
        }
    }

    #[test]
    fn prop_model_paths_lowercase_and_vtx_fallback_order() {
        assert_eq!(
            prop_model_paths("MODELS\\Props_Test\\Foo.MDL"),
            Some((
                "models/props_test/foo.mdl".to_string(),
                "models/props_test/foo.vvd".to_string(),
                vec![
                    "models/props_test/foo.dx90.vtx".to_string(),
                    "models/props_test/foo.sw.vtx".to_string(),
                    "models/props_test/foo.dx80.vtx".to_string(),
                ],
            ))
        );
        // No extension in the dict name: `.mdl` is appended to the stem.
        assert_eq!(
            prop_model_paths("models/x/bar").map(|(mdl, _, _)| mdl),
            Some("models/x/bar.mdl".to_string())
        );
        assert_eq!(prop_model_paths(""), None);
        assert_eq!(prop_model_paths("  "), None);
        assert_eq!(prop_model_paths(".mdl"), None);
    }

    #[test]
    fn prop_transform_yaw90_matches_hand_computation() {
        // Yaw +90 about +Z: +X -> +Y, +Y -> -X, +Z -> +Z; then + origin.
        let prps = asset_bsp::StaticProps {
            version: 6,
            dict: vec!["models/props_test/tri.mdl".to_string()],
            leaves: vec![],
            props: vec![fake_static_prop(0, [10.0, 20.0, 30.0], [0.0, 90.0, 0.0])],
        };
        let mut scene = RenderScene::default();
        let stats = spawn_static_props_with(
            &mut scene,
            None,
            &prps,
            |_| Some(vec![fake_model_mesh("models/props_test/tri")]),
            |_| ([0.6, 0.6, 0.6], None),
        );
        assert_eq!(
            stats,
            PropStats {
                spawned: 1,
                missing: 0,
                distinct_models: 1,
                triangles: 1,
                collision_obbs: 0,
                collision_hulls: 0,
                collision_mesh_props: 0,
                collision_mesh_triangles: 0,
                flagged: 0,
            }
        );
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        let expected = [[10.0, 21.0, 30.0], [9.0, 20.0, 30.0], [10.0, 20.0, 31.0]];
        assert_eq!(chunk.positions.len(), expected.len());
        for (got, want) in chunk.positions.iter().zip(expected.iter()) {
            for i in 0..3 {
                assert!(
                    approx(got[i], want[i]),
                    "position {got:?} vs hand-computed {want:?}"
                );
            }
        }
        assert_eq!(chunk.uv, vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        assert_eq!(chunk.indices, vec![0, 1, 2]);
        assert_eq!(chunk.material.as_deref(), Some("models/props_test/tri"));
        assert_eq!(chunk.texture, None);
        assert_eq!(chunk.lightmap_page, None);
        assert!(chunk.lm_uv.is_empty());
        assert_eq!(chunk.color, [0.6, 0.6, 0.6]);
        // No ambient cube: flat tint falls back to the closure tint
        // and per-vertex light stays empty.
        assert_eq!(chunk.tint, Some([0.6, 0.6, 0.6]));
        assert!(chunk.vertex_light.is_empty());
        let line = stats.log_line(Duration::ZERO);
        assert!(
            line.starts_with(
                "props: 1 spawned, 0 missing models (1 distinct models loaded, 1 triangles, 0.0ms); leaf-ambient tinted; flags/fade ignored on 0 props"
            ),
            "log line: {line}"
        );
    }

    /// Synthetic two/three-face ambient cube: per-vertex light is
    /// the cube sampled along each vertex's *world* normal (local
    /// MDL normal rotated by the prop pose), parallel to positions,
    /// and flat `tint` is the cube average.
    #[test]
    fn prop_vertex_light_uses_rotated_normals_and_ambient_cube() {
        use engine_world::lighting::AmbientCube;
        // Distinct axis faces (order +x, -x, +y, -y, +z, -z):
        // +x red, -x green, +y blue, -y yellow, +z cyan, -z grey.
        let cube = AmbientCube {
            faces: [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
                [0.5, 0.5, 0.5],
            ],
        };
        // Local normals +X/+Z/+Y; yaw +90 maps them to world
        // +Y/+Z/-X, so the expected lights are the +y, +z and -x
        // cube faces respectively — all different, which also
        // proves the normals were rotated (unrotated, vertex 0
        // would sample +=x red instead of +y blue).
        let mut mesh = fake_model_mesh("models/props_test/tri");
        mesh.normals = vec![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
        let prps = asset_bsp::StaticProps {
            version: 6,
            dict: vec!["models/props_test/tri.mdl".to_string()],
            leaves: vec![],
            props: vec![fake_static_prop(0, [10.0, 20.0, 30.0], [0.0, 90.0, 0.0])],
        };
        let mut scene = RenderScene::default();
        let stats = spawn_static_props_with(
            &mut scene,
            None,
            &prps,
            |_| Some(vec![mesh.clone()]),
            |prop| {
                // The closure receives the whole prop.
                assert_eq!(prop.origin, [10.0, 20.0, 30.0]);
                ([0.6, 0.6, 0.6], Some(cube))
            },
        );
        assert_eq!(stats.spawned, 1);
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.color, [0.6, 0.6, 0.6], "closure tint stays in color");
        assert_eq!(
            chunk.tint,
            Some(cube.average()),
            "flat tint is the cube average"
        );
        assert_eq!(
            chunk.vertex_light.len(),
            chunk.positions.len(),
            "vertex_light must be parallel to positions"
        );
        let expected = [
            [0.0, 0.0, 1.0], // local +X -> world +Y face
            [0.0, 1.0, 1.0], // local +Z -> world +Z face
            [0.0, 1.0, 0.0], // local +Y -> world -X face
        ];
        assert_eq!(chunk.vertex_light.len(), expected.len());
        for (got, want) in chunk.vertex_light.iter().zip(expected.iter()) {
            for i in 0..3 {
                assert!(
                    approx(got[i], want[i]),
                    "vertex light {got:?} vs hand-computed {want:?}"
                );
            }
        }
        // Values differ by normal direction (each pair differs in
        // at least one channel by a wide margin).
        let vl = &chunk.vertex_light;
        assert!(!approx(vl[0][1], vl[1][1]), "v0/v1 differ: {vl:?}");
        assert!(!approx(vl[1][1], vl[2][1]) || !approx(vl[1][2], vl[2][2]));
        assert!(!approx(vl[0][0], vl[2][1]) || !approx(vl[0][2], vl[2][2]));
    }

    /// Without an ambient cube, `vertex_light` is empty (only then)
    /// and the flat tint falls back to the closure tint.
    #[test]
    fn prop_vertex_light_empty_without_ambient() {
        let prps = asset_bsp::StaticProps {
            version: 6,
            dict: vec!["models/props_test/tri.mdl".to_string()],
            leaves: vec![],
            props: vec![fake_static_prop(0, [0.0; 3], [0.0; 3])],
        };
        let mut scene = RenderScene::default();
        let stats = spawn_static_props_with(
            &mut scene,
            None,
            &prps,
            |_| Some(vec![fake_model_mesh("models/props_test/tri")]),
            |_| ([0.6, 0.6, 0.6], None),
        );
        assert_eq!(stats.spawned, 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.tint, Some([0.6, 0.6, 0.6]));
        assert!(
            chunk.vertex_light.is_empty(),
            "no ambient cube -> no per-vertex light"
        );
        assert_eq!(chunk.positions.len(), 3);
    }

    #[test]
    fn prop_skip_logic_for_absent_empty_and_missing_models() {
        let prps = asset_bsp::StaticProps {
            version: 6,
            dict: vec![
                String::new(),
                "   ".to_string(),
                "models/missing.mdl".to_string(),
                "models/present.mdl".to_string(),
            ],
            leaves: vec![],
            props: vec![
                // Out-of-range dict index, empty name, blank name, loader miss.
                fake_static_prop(9, [0.0; 3], [0.0; 3]),
                fake_static_prop(0, [0.0; 3], [0.0; 3]),
                fake_static_prop(1, [0.0; 3], [0.0; 3]),
                fake_static_prop(2, [0.0; 3], [0.0; 3]),
                fake_static_prop(3, [0.0; 3], [0.0; 3]),
            ],
        };
        let mut scene = RenderScene::default();
        let calls = std::cell::Cell::new(0usize);
        let stats = spawn_static_props_with(
            &mut scene,
            None,
            &prps,
            |model| {
                calls.set(calls.get() + 1);
                match model {
                    "models/missing.mdl" => None,
                    "models/present.mdl" => Some(vec![fake_model_mesh("models/present")]),
                    other => panic!("loader must not be called for {other:?}"),
                }
            },
            |_| ([0.6, 0.6, 0.6], None),
        );
        assert_eq!(stats.spawned, 1);
        assert_eq!(stats.missing, 4);
        assert_eq!(stats.distinct_models, 1);
        assert_eq!(scene.chunks.len(), 1);
        // Absent/empty names never reach the loader; the two real names do.
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn prop_model_loads_are_deduped_across_instances() {
        let prps = asset_bsp::StaticProps {
            version: 6,
            dict: vec!["models/shared.mdl".to_string()],
            leaves: vec![],
            props: vec![
                fake_static_prop(0, [0.0, 0.0, 0.0], [0.0; 3]),
                fake_static_prop(0, [100.0, 0.0, 0.0], [0.0; 3]),
            ],
        };
        let mut scene = RenderScene::default();
        let calls = std::cell::Cell::new(0usize);
        let stats = spawn_static_props_with(
            &mut scene,
            None,
            &prps,
            |_| {
                calls.set(calls.get() + 1);
                Some(vec![fake_model_mesh("models/shared")])
            },
            |_| ([0.6, 0.6, 0.6], None),
        );
        assert_eq!(calls.get(), 1, "shared model must load exactly once");
        assert_eq!(stats.spawned, 2);
        assert_eq!(stats.missing, 0);
        assert_eq!(stats.distinct_models, 1);
        assert_eq!(stats.triangles, 2);
        assert_eq!(scene.chunks.len(), 2);
        // Identity rotation: second instance is offset by its origin.
        assert!(
            approx(scene.chunks[1].positions[0][0], 101.0)
                && approx(scene.chunks[1].positions[0][1], 0.0)
                && approx(scene.chunks[1].positions[0][2], 0.0),
            "second instance origin: {:?}",
            scene.chunks[1].positions[0]
        );
    }

    /// Without `.phy` data a solid prop falls back to its render mesh
    /// triangles (grid-accelerated), not one full-model OBB.
    #[test]
    fn prop_spawn_without_phy_falls_back_to_mesh_triangles() {
        let prps = asset_bsp::StaticProps {
            version: 6,
            dict: vec!["models/props_test/tri.mdl".to_string()],
            leaves: vec![],
            props: vec![fake_static_prop(0, [0.0, 0.0, 0.0], [0.0; 3])],
        };
        let mut scene = RenderScene::default();
        let mut world = CollisionWorld::empty();
        let stats = spawn_static_props_with(
            &mut scene,
            Some(&mut world),
            &prps,
            |_| {
                let mut empty_mesh = fake_model_mesh("models/props_test/tri");
                empty_mesh.indices = Vec::new();
                Some(vec![fake_model_mesh("models/props_test/tri"), empty_mesh])
            },
            |_| ([0.6, 0.6, 0.6], None),
        );
        assert_eq!(stats.spawned, 1);
        assert_eq!(stats.collision_hulls, 0);
        assert_eq!(stats.collision_obbs, 0);
        assert_eq!(stats.collision_mesh_props, 1);
        assert_eq!(stats.collision_mesh_triangles, 1);
        assert_eq!(world.obb_count(), 0);
        assert_eq!(world.hull_count(), 0);
        assert_eq!(world.prop_triangle_count(), 1);
        assert_eq!(world.stats().prop_meshes, 1);
        assert!(world.finalize() > 0);
        assert_eq!(world.grid_cell_count(), world.finalize());
        // Fake tri mesh is the plane x+y+z=1 over x,y>=0.
        let height = world.terrain_height_at(0.2, 0.2);
        assert!(
            height.is_some_and(|z| (z - 0.6).abs() < 1e-5),
            "fallback prop triangle height: {height:?}"
        );
        assert_eq!(world.terrain_height_at(5.0, 5.0), None);
        let hits = world.debug_hits(
            Hull::POINT,
            Vec3::new(0.2, 0.2, 5.0),
            Vec3::new(0.2, 0.2, -5.0),
        );
        assert!(
            hits.iter().any(|h| h.source == CollisionSource::Prop(0)
                && h.model_index == engine_world::collision::TERRAIN_MODEL_INDEX),
            "prop debug hit: {hits:?}"
        );
    }

    /// With no `.phy` and no render triangles, the final fallback is one
    /// tight model OBB; non-solid props (`solid 0`) get no collider.
    #[test]
    fn prop_spawn_triangleless_falls_back_to_obb_and_solid_zero_is_skipped() {
        let mut prps = asset_bsp::StaticProps {
            version: 6,
            dict: vec!["models/props_test/tri.mdl".to_string()],
            leaves: vec![],
            props: vec![fake_static_prop(0, [0.0, 0.0, 0.0], [0.0; 3])],
        };
        let mut scene = RenderScene::default();
        let mut world = CollisionWorld::empty();
        let stats = spawn_static_props_with(
            &mut scene,
            Some(&mut world),
            &prps,
            |_| {
                let mut empty_mesh = fake_model_mesh("models/props_test/tri");
                empty_mesh.indices = Vec::new();
                Some(vec![empty_mesh])
            },
            |_| ([0.6, 0.6, 0.6], None),
        );
        assert_eq!(stats.spawned, 1);
        assert_eq!(stats.collision_obbs, 1);
        assert_eq!(stats.collision_hulls, 0);
        assert_eq!(stats.collision_mesh_triangles, 0);
        assert_eq!(world.obb_count(), 1);
        assert_eq!(world.stats().prop_obbs, 1);
        assert!(world.finalize() > 0);
        let height = world.terrain_height_at(0.2, 0.2);
        assert!(
            height.is_some_and(|z| (z - 1.0).abs() < 1e-5),
            "fallback OBB top height: {height:?}"
        );
        // solid 0 (SOLID_NONE): prop renders but contributes no collision.
        prps.props[0].solid = 0;
        let mut scene = RenderScene::default();
        let mut non_solid = CollisionWorld::empty();
        let stats = spawn_static_props_with(
            &mut scene,
            Some(&mut non_solid),
            &prps,
            |_| Some(vec![fake_model_mesh("models/props_test/tri")]),
            |_| ([0.6, 0.6, 0.6], None),
        );
        assert_eq!(stats.spawned, 1);
        assert_eq!(stats.collision_hulls, 0);
        assert_eq!(stats.collision_obbs, 0);
        assert_eq!(stats.collision_mesh_triangles, 0);
        assert!(non_solid.is_empty());
    }

    /// `.phy` convex hulls are used when available: one collision collider
    /// per hull (tagged Prop(index)), no fallback mesh/OBB.
    #[test]
    fn prop_spawn_uses_phy_hulls_per_convex_ledge() {
        let hull_planes = |lo: Vec3, hi: Vec3| {
            vec![
                ([1.0, 0.0, 0.0], hi.x),
                ([-1.0, 0.0, 0.0], -lo.x),
                ([0.0, 1.0, 0.0], hi.y),
                ([0.0, -1.0, 0.0], -lo.y),
                ([0.0, 0.0, 1.0], hi.z),
                ([0.0, 0.0, -1.0], -lo.z),
            ]
        };
        let cube_points = |lo: Vec3, hi: Vec3| -> Vec<[f32; 3]> {
            let mut pts = Vec::new();
            for x in [lo.x, hi.x] {
                for y in [lo.y, hi.y] {
                    for z in [lo.z, hi.z] {
                        pts.push([x, y, z]);
                    }
                }
            }
            pts
        };
        let phy = asset_mdl::PhyCollision {
            solid_count: 1,
            hulls: vec![
                asset_mdl::PhyHull {
                    points: cube_points(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0)),
                    planes: hull_planes(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0))
                        .into_iter()
                        .map(|(n, d)| asset_mdl::PhyPlane { normal: n, dist: d })
                        .collect(),
                    triangles: Vec::new(),
                    bone: 0,
                },
                asset_mdl::PhyHull {
                    points: cube_points(Vec3::new(3.0, 0.0, 0.0), Vec3::new(4.0, 1.0, 1.0)),
                    planes: hull_planes(Vec3::new(3.0, 0.0, 0.0), Vec3::new(4.0, 1.0, 1.0))
                        .into_iter()
                        .map(|(n, d)| asset_mdl::PhyPlane { normal: n, dist: d })
                        .collect(),
                    triangles: Vec::new(),
                    bone: 0,
                },
            ],
        };
        let prps = asset_bsp::StaticProps {
            version: 6,
            dict: vec!["models/props_test/two.mdl".to_string()],
            leaves: vec![],
            props: vec![fake_static_prop(0, [10.0, 20.0, 30.0], [0.0; 3])],
        };
        let mut scene = RenderScene::default();
        let mut world = CollisionWorld::empty();
        let stats = spawn_static_props_with_loaders(
            &mut scene,
            Some(&mut world),
            &prps,
            |_| Some(vec![fake_model_mesh("models/props_test/two")]),
            |_| Some(phy.clone()),
            |_| ([0.6, 0.6, 0.6], None),
            None,
            None,
        );
        assert_eq!(stats.spawned, 1);
        assert_eq!(stats.collision_hulls, 2);
        assert_eq!(stats.collision_obbs, 0);
        assert_eq!(stats.collision_mesh_triangles, 0);
        assert_eq!(world.hull_count(), 2);
        assert_eq!(world.obb_count(), 0);
        assert_eq!(world.prop_triangle_count(), 0);
        assert_eq!(world.stats().prop_hulls, 2);
        assert!(world.finalize() > 0);
        // Hull 0 is translated to (10,20,30): top z=31 at (10.3,20.2);
        // the gap x 11..13 between the two hulls has no surface.
        let top = world.terrain_height_at(10.3, 20.2);
        assert!(
            top.is_some_and(|z| (z - 31.0).abs() < 1e-4),
            "hull top height: {top:?}"
        );
        assert_eq!(world.terrain_height_at(12.0, 20.2), None);
        let inside = Vec3::new(10.5, 20.5, 30.5);
        let hit = world.sweep(Hull::POINT, inside, inside);
        assert!(hit.startsolid);
        let hits = world.debug_hits(Hull::POINT, inside, inside);
        assert!(hits.iter().any(|h| h.source == CollisionSource::Prop(0)));
    }

    /// HL2_DIR-gated: `d1_trainstation_01` carries 300 baked `prps` props;
    /// the shared `load_map` path must spawn most of them, add > 20k
    /// triangles, and the resulting scene must still render non-uniform
    /// at 640x360 (the screenshot path). Skips when HL2_DIR is unset or
    /// no GPU adapter exists.
    #[test]
    fn hl2_trainstation_static_props_spawn_and_render() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let started = Instant::now();
        let loaded = load_map(
            &path,
            Some(&content),
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .expect("trainstation loads with static props");
        println!(
            "props gated: {:?} in {:?}; scene {} triangles, {} chunks",
            loaded.prop_stats,
            started.elapsed(),
            loaded.scene.triangle_count(),
            loaded.scene.chunks.len()
        );
        assert!(
            loaded.prop_stats.spawned > 0,
            "expected spawned props (> 0, ~300 in prps), got {:?}",
            loaded.prop_stats
        );
        assert!(
            loaded.prop_stats.triangles > 20_000,
            "expected > 20k triangles added by props, got {}",
            loaded.prop_stats.triangles
        );
        assert_eq!(
            loaded.material_stats.props_spawned, loaded.prop_stats.spawned,
            "materials stats line must carry the prop count"
        );
        assert!(
            loaded
                .scene
                .triangle_count()
                .saturating_sub(loaded.prop_stats.triangles)
                > 0,
            "world triangles must remain alongside prop triangles"
        );

        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let (width, height) = (640u32, 360u32);
        let aspect = width as f32 / height as f32;
        let fly = initial_fly_camera(&loaded.scene, &loaded.bytes, None, None, 90.0, aspect);
        let image = renderer
            .render_rgba(&loaded.scene, &fly.to_camera(), width, height)
            .expect("headless prop render succeeds");
        let first = &image[0..4];
        assert!(
            image.chunks_exact(4).any(|px| px != first),
            "640x360 render with props must not be a single flat colour"
        );
        let ppm = ppm_bytes(&image, width, height).expect("ppm encode");
        assert!(ppm.starts_with(b"P6\n640 360\n255\n"), "ppm header");
        assert_eq!(
            ppm.len(),
            "P6\n640 360\n255\n".len() + (width * height * 3) as usize
        );
    }

    /// HL2_DIR-gated: `d1_trainstation_01` `prop_dynamic` volumetric
    /// god-ray models (`models/effects/vol_light*.mdl` with `$additive`
    /// `UnlitGeneric` VMTs) must classify as translucent + additive
    /// (`FogMode::Additive`, unlit, resolved texture) instead of opaque
    /// geometry. Rendering the concourse skylight pose with those chunks
    /// removed must not be brighter than the full scene, proving the
    /// additive shafts add light rather than occlude the view with black
    /// hanging polygons.
    #[test]
    fn hl2_trainstation_volumetric_light_props_are_additive_translucent() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let loaded = load_map(
            &path,
            Some(&content),
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .expect("trainstation loads");
        let is_volumetric = |chunk: &MeshChunk| {
            chunk.material.as_deref().is_some_and(|m| {
                let lower = m.to_ascii_lowercase();
                lower.contains("vol_light")
            })
        };
        let volumetric: Vec<&MeshChunk> = loaded
            .scene
            .chunks
            .iter()
            .filter(|c| is_volumetric(c))
            .collect();
        assert!(
            !volumetric.is_empty(),
            "expected prop_dynamic vol_light god-ray chunks in d1_trainstation_01"
        );
        for chunk in &volumetric {
            assert!(
                chunk.translucent,
                "vol_light chunk {:?} must be translucent (additive shafts cannot be opaque)",
                chunk.material
            );
            assert!(
                chunk.unlit,
                "vol_light chunk {:?} must use the unlit shader",
                chunk.material
            );
            assert_eq!(
                chunk.fog_mode,
                FogMode::Additive,
                "vol_light chunk {:?} must use additive fog/blend policy",
                chunk.material
            );
            assert!(
                chunk.texture.is_some(),
                "vol_light chunk {:?} must resolve its base texture",
                chunk.material
            );
        }

        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let mut with_shafts = loaded.scene.clone();
        let mut without_shafts = loaded.scene.clone();
        without_shafts.chunks.retain(|c| !is_volumetric(c));
        // Sanity: both scenes have the same static geometry minus the
        // volumetric shafts; clear decal list regardless.
        with_shafts.impact_decals.clear();
        without_shafts.impact_decals.clear();
        let camera = Camera {
            eye: Vec3::new(-5200.0, -1186.0, 60.0),
            forward: Vec3::new(-1.0, 0.0, 0.0), // yaw 180
            up: Vec3::Z,
            fov_y_deg: 90.0,
            aspect: 640.0 / 360.0,
            znear: 1.0,
            zfar: 30000.0,
        };
        // Look up at the skylights (pitch -40 deg = up).
        let pitch = (-40.0f32).to_radians();
        let camera = Camera {
            forward: Vec3::new(camera.forward.x * pitch.cos(), 0.0, -pitch.sin()),
            ..camera
        };
        let _ = &mut with_shafts;
        let image_with = renderer
            .render_rgba(&with_shafts, &camera, 640, 360)
            .expect("with-shafts render");
        let image_without = renderer
            .render_rgba(&without_shafts, &camera, 640, 360)
            .expect("without-shafts render");
        let sum = |image: &[u8]| -> u64 {
            image
                .chunks_exact(4)
                .map(|px| u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]))
                .sum()
        };
        let sum_with = sum(&image_with);
        let sum_without = sum(&image_without);
        println!(
            "volumetric shaft render probe: with={sum_with} without={sum_without} ({} chunks)",
            volumetric.len()
        );
        assert!(
            sum_with > sum_without,
            "additive volumetric light shafts must brighten, not darken/occlude the concourse \
             (with={sum_with}, without={sum_without})"
        );
    }

    /// HL2_DIR-gated: render a shadowed concourse dynamic interact prop
    /// (`prop_physics`) alone on an empty scene twice: once with map-sampled
    /// ambient/world-light data and once with the legacy lighting fallback.
    /// The map-lit pixels must be visibly darker, proving dynamic props
    /// respond to shadowed map lighting rather than staying flat/bright.
    #[test]
    fn hl2_trainstation_dynamic_prop_pixels_darker_with_map_lighting() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let mut loaded = load_map(
            &path,
            Some(&content),
            false,
            false,
            true,
            true,
            true,
            false,
            false,
        )
        .expect("trainstation loads");
        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let empty_scene = RenderScene::default();
        let particle_frame = engine_render::particles::ParticleFrame::default();
        let gameplay = loaded.gameplay.as_mut().expect("gameplay present");
        gameplay.with_render_frames(true, |model_frame, _| {
            assert_eq!(
                model_frame.lighting.len(),
                model_frame.instances.len(),
                "dynamic frame lighting parallel"
            );
            let mut candidates = Vec::new();
            for (index, instance) in model_frame.instances.iter().enumerate() {
                let model = &model_frame.models[instance.model as usize];
                let lower = model.key.to_ascii_lowercase();
                if !(lower.contains("pushcart")
                    || lower.contains("cafeteria_table")
                    || lower.contains("garbage")
                    || lower.contains("props_junk")
                    || lower.contains("props_c17")
                    || lower.contains("props_interiors"))
                {
                    continue;
                }
                if lower.contains("proj_") || lower.contains("debris") {
                    continue;
                }
                let mut diag = 0.0f32;
                for mesh in &model.meshes {
                    if let Some((mins, maxs)) =
                        model_mesh_bounds(&mesh.positions)
                    {
                        let d = (maxs - mins).length();
                        diag = diag.max(d);
                    }
                }
                let light = model_frame.lighting[index];
                let luma: f32 = light
                    .ambient
                    .iter()
                    .map(|f| 0.299 * f[0] + 0.587 * f[1] + 0.114 * f[2])
                    .sum::<f32>()
                    / 6.0;
                if diag >= 30.0 {
                    candidates.push((luma, index, diag, instance.transform.w_axis.truncate()));
                }
            }
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (luma, index, diag, pos) in candidates.iter().take(12) {
                println!(
                    "  candidate idx={} key={} luma={luma:.4} diag={diag:.1} pos={pos:?}",
                    index,
                    model_frame.models[model_frame.instances[*index].model as usize].key
                );
            }
            let &(_, index, diag, pos) = candidates.first().expect("large interact prop instance");
            let instance = model_frame.instances[index];
            let lighting = model_frame.lighting[index];
            let avg_luma: f32 = lighting
                .ambient
                .iter()
                .map(|f| 0.299 * f[0] + 0.587 * f[1] + 0.114 * f[2])
                .sum::<f32>()
                / 6.0;
            println!(
                "dynamic prop render probe: key={} pos={pos:?} diag={diag:.1} ambient_luma={avg_luma:.4} sun={:.2}",
                model_frame.models[instance.model as usize].key, lighting.sun_scale
            );
            assert!(
                avg_luma < 0.25,
                "selected concourse prop should be in shadowed ambient leaf, got {avg_luma}"
            );
            let dist = (diag * 1.8).clamp(90.0, 600.0);
            let eye = pos + Vec3::new(dist * 0.9, dist * 0.25, dist * 0.45);
            let camera = Camera {
                eye,
                forward: (pos - eye).normalize(),
                up: Vec3::Z,
                fov_y_deg: 90.0,
                aspect: 1.0,
                znear: 1.0,
                zfar: 30000.0,
            };
            let size = 128u32;
            let empty = renderer
                .render_rgba_with_particles_and_models(
                    &empty_scene,
                    &camera,
                    size,
                    size,
                    &particle_frame,
                    &DynamicModelFrame::default(),
                )
                .expect("empty render");
            let chosen_instances = [instance];
            let chosen_lighting = [lighting];
            let lit_frame = DynamicModelFrame {
                models: model_frame.models,
                instances: &chosen_instances,
                lighting: &chosen_lighting,
                fade: 0.0,
            };
            let legacy_frame = DynamicModelFrame {
                models: model_frame.models,
                instances: &chosen_instances,
                lighting: &[],
                fade: 0.0,
            };
            let map_image = renderer
                .render_rgba_with_particles_and_models(
                    &empty_scene,
                    &camera,
                    size,
                    size,
                    &particle_frame,
                    &lit_frame,
                )
                .expect("map-lit dynamic prop render");
            let legacy_image = renderer
                .render_rgba_with_particles_and_models(
                    &empty_scene,
                    &camera,
                    size,
                    size,
                    &particle_frame,
                    &legacy_frame,
                )
                .expect("legacy dynamic prop render");
            let sum = |image: &[u8]| -> u64 {
                image
                    .chunks_exact(4)
                    .map(|px| u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]))
                    .sum()
            };
            let (empty_sum, map_sum, legacy_sum) =
                (sum(&empty), sum(&map_image), sum(&legacy_image));
            let changed = |a: &[u8], b: &[u8]| -> u64 {
                a.chunks_exact(3)
                    .zip(b.chunks_exact(3))
                    .map(|(x, y)| {
                        u64::from(x[0].abs_diff(y[0]))
                            + u64::from(x[1].abs_diff(y[1]))
                            + u64::from(x[2].abs_diff(y[2]))
                    })
                    .sum()
            };
            let legacy_visible = changed(&legacy_image, &empty);
            let map_darkening = legacy_sum.saturating_sub(map_sum);
            let relative = map_darkening as f32 / legacy_sum.max(1) as f32;
            println!(
                "dynamic prop pixel luminance sums: empty={empty_sum} map_lit={map_sum} legacy={legacy_sum} \
                 visible_delta={legacy_visible} darkening={map_darkening} ({:.2}%)",
                relative * 100.0
            );
            assert!(
                legacy_visible > 2_000,
                "legacy prop must cover visible pixels (empty {empty_sum}, legacy {legacy_sum}, changed {legacy_visible})"
            );
            assert!(
                map_sum < legacy_sum && map_sum < empty_sum,
                "shadowed map-lit dynamic prop must be darker than legacy flat shading and clear \
                 (empty {empty_sum}, map {map_sum}, legacy {legacy_sum})"
            );
            assert!(
                relative > 0.01,
                "shadowed concourse prop must darken substantially with map lighting, relative {relative:.4}"
            );
        });
    }

    fn model_mesh_bounds(positions: &[[f32; 3]]) -> Option<(Vec3, Vec3)> {
        let mut mins = Vec3::splat(f32::INFINITY);
        let mut maxs = Vec3::splat(f32::NEG_INFINITY);
        let mut seen = false;
        for p in positions {
            let v = Vec3::from_array(*p);
            if !v.is_finite() {
                continue;
            }
            mins = mins.min(v);
            maxs = maxs.max(v);
            seen = true;
        }
        seen.then_some((mins, maxs))
    }

    /// HL2_DIR-gated (W1 prop lighting): every spawned prop chunk
    /// on coast carries `tint` (and parallel `vertex_light` when
    /// its leaf has an ambient cube); interior station props are
    /// darker on average than open-sky coast props (means
    /// printed); sprite chunks in the coast world scene carry
    /// `tint` with empty `vertex_light` while world/brush chunks
    /// stay untinted.
    #[test]
    fn hl2_prop_lighting_tint_vertex_light_and_station_darker_than_coast() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let db = AssetDb::open(&content).expect("content db opens under HL2_DIR");

        // Spawn one map's props into an isolated scene (so every
        // chunk here is a prop chunk) and return the per-vertex
        // weighted mean tint luminance.
        let mean_tint_luminance = |map_name: &str| -> f32 {
            let path = resolve_map(Some(&content), map_name)
                .unwrap_or_else(|e| panic!("{map_name} resolves under HL2_DIR: {e}"));
            let bytes = std::fs::read(&path).expect("read map");
            let mut scene = RenderScene::default();
            let stats = spawn_static_props(&mut scene, None, &bytes, Some(&db));
            assert!(
                stats.spawned > 0,
                "{map_name}: expected spawned props, got {stats:?}"
            );
            assert!(!scene.chunks.is_empty(), "{map_name}: expected prop chunks");
            let mut weighted_tint = 0.0f32;
            let mut tint_verts = 0usize;
            let mut lit_chunks = 0usize;
            let mut vertex_light_sum = 0.0f32;
            let mut vertex_light_verts = 0usize;
            for chunk in &scene.chunks {
                let tint = chunk
                    .tint
                    .unwrap_or_else(|| panic!("{map_name}: prop chunk tint.is_some()"));
                assert!(
                    tint.iter().all(|v| v.is_finite()),
                    "{map_name}: prop tint finite: {tint:?}"
                );
                assert!(
                    chunk.vertex_light.is_empty()
                        || chunk.vertex_light.len() == chunk.positions.len(),
                    "{map_name}: vertex_light parallel when ambient exists \
                     ({} vs {} positions, material {:?})",
                    chunk.vertex_light.len(),
                    chunk.positions.len(),
                    chunk.material
                );
                if !chunk.vertex_light.is_empty() {
                    lit_chunks += 1;
                    for light in &chunk.vertex_light {
                        assert!(
                            light.iter().all(|v| v.is_finite()),
                            "{map_name}: vertex light finite: {light:?}"
                        );
                        vertex_light_sum += light[0] * 0.299 + light[1] * 0.587 + light[2] * 0.114;
                        vertex_light_verts += 1;
                    }
                }
                let lum = tint[0] * 0.299 + tint[1] * 0.587 + tint[2] * 0.114;
                weighted_tint += lum * chunk.positions.len() as f32;
                tint_verts += chunk.positions.len();
            }
            let mean_tint = weighted_tint / tint_verts.max(1) as f32;
            let mean_vl = if vertex_light_verts > 0 {
                vertex_light_sum / vertex_light_verts as f32
            } else {
                0.0
            };
            println!(
                "{map_name} prop lighting: spawned {} props, {} chunks, {tint_verts} verts, \
                 {lit_chunks} lit chunks ({vertex_light_verts} verts), \
                 mean tint luminance {mean_tint:.5}, mean vertex_light luminance {mean_vl:.5}",
                stats.spawned,
                scene.chunks.len()
            );
            assert!(
                lit_chunks > 0,
                "{map_name}: some prop chunks must carry vertex_light"
            );
            mean_tint
        };

        let coast_mean = mean_tint_luminance("d2_coast_01");
        let station_mean = mean_tint_luminance("d1_trainstation_01");
        println!("prop tint means: coast={coast_mean:.5} trainstation={station_mean:.5}");
        assert!(
            station_mean < coast_mean,
            "interior station props must be darker on average than coast props \
             (station {station_mean} vs coast {coast_mean})"
        );

        // Sprites / world chunks in the (prop-free) coast world scene.
        let coast_path =
            resolve_map(Some(&content), "d2_coast_01").expect("coast resolves under HL2_DIR");
        let coast_bytes = std::fs::read(&coast_path).expect("read coast");
        let (world_scene, _stats) =
            engine_world::build_scene_with_stats(&coast_bytes).expect("coast world builds");
        let sprite_chunks: Vec<&MeshChunk> = world_scene
            .chunks
            .iter()
            .filter(|c| c.surface == SurfaceKind::Sprite)
            .collect();
        assert!(
            !sprite_chunks.is_empty(),
            "coast world scene has sprite chunks"
        );
        for chunk in &sprite_chunks {
            assert!(chunk.tint.is_some(), "coast sprite chunk tint set");
            assert!(
                chunk.vertex_light.is_empty(),
                "coast sprite chunk vertex_light empty"
            );
        }
        for chunk in world_scene
            .chunks
            .iter()
            .filter(|c| c.surface != SurfaceKind::Sprite)
        {
            assert!(
                chunk.tint.is_none() && chunk.vertex_light.is_empty(),
                "world/brush chunks must not carry prop tint (material {:?})",
                chunk.material
            );
        }
        println!(
            "coast sprites: {} chunks, all tinted; world chunks untinted",
            sprite_chunks.len()
        );
    }

    /// HL2_DIR-gated (M7): `d1_trainstation_01` through the full
    /// `load_map` path resolves all 6 sky faces, fog is either absent
    /// or parsed (logged), and the 640x360 screenshot is non-uniform.
    #[test]
    fn hl2_trainstation_sky_faces_fog_and_screenshot() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let loaded = load_map(
            &path,
            Some(&content),
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .expect("trainstation loads");
        let sky = loaded.scene.sky.as_ref().expect("trainstation has a sky");
        let faces = sky.faces.iter().filter(|face| face.is_some()).count();
        let hdr_faces = sky
            .faces
            .iter()
            .filter_map(|face| face.and_then(|index| loaded.scene.textures.get(index as usize)))
            .filter(|texture| {
                texture.mips.first().is_some_and(|mip| {
                    matches!(mip.data, engine_core::scene::TextureLevelData::Rgba32F(_))
                })
            })
            .count();
        println!(
            "sky gated: base {:?} faces {}/6 ({hdr_faces} HDR-compressed) {:?}; {}",
            sky.material_base,
            faces,
            sky.faces,
            fog_log_line(loaded.scene.fog.as_ref(), false)
        );
        assert!(
            hdr_faces > 0,
            "trainstation sky faces must decode HDR-compressed linear mips"
        );
        println!(
            "{}",
            scene_stats_line(&loaded.scene, faces, false, false, false)
        );
        assert_eq!(faces, 6, "all six sky faces resolve on trainstation");
        let fog_line = fog_log_line(loaded.scene.fog.as_ref(), false);
        assert!(fog_line.starts_with("fog:"), "fog line: {fog_line}");
        if let Some(fog) = &loaded.scene.fog {
            assert!(
                fog.color.iter().all(|c| c.is_finite()),
                "parsed fog colour must be finite: {:?}",
                fog.color
            );
        }

        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let (width, height) = (640u32, 360u32);
        let aspect = width as f32 / height as f32;
        let fly = initial_fly_camera(&loaded.scene, &loaded.bytes, None, None, 90.0, aspect);
        let image = renderer
            .render_rgba(&loaded.scene, &fly.to_camera(), width, height)
            .expect("headless sky render succeeds");
        let first = &image[0..4];
        assert!(
            image.chunks_exact(4).any(|px| px != first),
            "640x360 trainstation render must not be a single flat colour"
        );
    }

    /// HL2_DIR-gated: `d2_coast_01` static props collide with their `.phy`
    /// convex hulls (one collider per convex ledge), not one full-model
    /// OBB. The tug prop 50 has 20 hulls: a drop from 200u above its deck
    /// lands on a hull, its old F2 OBB volume (where the player used to be
    /// wedged) is now open, and a standing player hull walks 200u through
    /// the ship/under-deck interior space. A rock prop (28) still blocks a
    /// horizontal sweep through its origin; the crane-frame interior prop
    /// (162) is also crossable through its slanted-wall opening that the
    /// old OBB made solid. At the reported wedge F2
    /// (-7447.05,-6684.10,554.95) no direction startsolid and a 64u move
    /// succeeds. Grid build + 100 sweeps stay cheap.
    #[test]
    fn hl2_coast_prop_collision_ship_f2_and_rock() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path =
            resolve_map(Some(&content), "d2_coast_01").expect("d2_coast_01 resolves under HL2_DIR");
        let loaded = load_map(
            &path,
            Some(&content),
            true,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .expect("coast loads with prop collision");
        let collision = &loaded.collision;
        println!(
            "coast prop collision: spawned {} props, {} prop hulls, {} prop OBBs, {} fallback \
             mesh tris, {} prop triangles, {} terrain triangles, grid cells {}",
            loaded.prop_stats.spawned,
            collision.hull_count(),
            collision.obb_count(),
            loaded.prop_stats.collision_mesh_triangles,
            collision.prop_triangle_count(),
            collision.terrain_triangle_count(),
            collision.grid_cell_count(),
        );
        assert_eq!(
            loaded.prop_stats.spawned, 181,
            "coast still spawns all 181 props"
        );
        assert_eq!(
            collision.hull_count(),
            loaded.prop_stats.collision_hulls,
            "every hull counted in PropStats is in the collision world"
        );
        assert!(
            collision.hull_count() > 900,
            "coast solid props are covered by .phy hulls, got {}",
            collision.hull_count()
        );
        assert_eq!(
            collision.obb_count(),
            loaded.prop_stats.collision_obbs,
            "no fallback OBBs expected when every solid model has .phy"
        );
        assert_eq!(
            loaded.prop_stats.collision_obbs, 0,
            "all coast solid props parsed .phy hulls"
        );
        assert_eq!(
            loaded.prop_stats.collision_mesh_props, 0,
            "no coast solid prop needed the render-mesh fallback"
        );
        assert_eq!(
            collision.prop_triangle_count(),
            0,
            "fallback triangle collision is empty on coast"
        );
        assert!(
            collision.grid_cell_count() > 0,
            "spatial grid must be finalized"
        );
        let terrain_only = CollisionWorld::from_bytes(&loaded.bytes).expect("terrain-only world");
        let (fx, fy, fz) = (-5893.76f32, -2745.81f32, 513.33f32);

        // Ship (prop 50, tugtop001) now reports the highest actual hull at
        // the probe XY rather than its full-model AABB top (the old pinned
        // OBB values were 1047.7 / 1041.3): the deck geometry sits lower.
        let (sx, sy) = (fx + 64.0, fy);
        let ship_before = terrain_only
            .terrain_height_at(sx, sy)
            .expect("terrain covers the ship point");
        let ship_after = collision
            .terrain_height_at(sx, sy)
            .expect("ship hulls cover the ship point");
        let f2_after = collision
            .terrain_height_at(fx, fy)
            .expect("ship hulls cover the F2 point");
        println!(
            "coast ship hull heights: F2 centre terrain {:?} with hulls {f2_after}; +64x terrain {ship_before} with hulls {ship_after}",
            terrain_only.terrain_height_at(fx, fy)
        );
        assert!(
            ship_after > ship_before + 400.0,
            "ship hull top {ship_after} must be far above terrain beneath ({ship_before})"
        );
        assert!(
            (ship_after - 1038.69).abs() < 5.0,
            "pinned ship hull top at +64x: {ship_after}"
        );
        assert!(
            (f2_after - 1031.03).abs() < 5.0,
            "pinned ship hull top at F2 centre: {f2_after}"
        );

        // Drop from 200u above the ship top at +64x: lands on an
        // actual .phy hull face (not the AABB mast top), earliest hit
        // from prop 50 (one of its 20 convex pieces).
        let ship_start = Vec3::new(sx, sy, ship_after + 200.0);
        let ship_end = Vec3::new(sx, sy, ship_after - 400.0);
        let ship_trace = collision.sweep(FEET_HULL_STANDING, ship_start, ship_end);
        let ship_hits = collision.debug_hits(FEET_HULL_STANDING, ship_start, ship_end);
        let ship_prop_hit = ship_hits
            .iter()
            .filter(|h| matches!(h.source, CollisionSource::Prop(_)))
            .min_by(|a, b| a.fraction.total_cmp(&b.fraction));
        println!(
            "coast ship hull drop: fraction {:.4} end {:?} normal {:?} startsolid {}; prop hit {:?}",
            ship_trace.fraction,
            ship_trace.end,
            ship_trace.normal,
            ship_trace.startsolid,
            ship_prop_hit
        );
        assert!(
            ship_trace.fraction < 1.0 && !ship_trace.startsolid,
            "ship drop must land from air: {ship_trace:?}"
        );
        assert!(
            ship_trace.end.z > ship_before + 400.0,
            "must land on the ship volume above the terrain ({ship_before}), got {}",
            ship_trace.end.z
        );
        let ship_prop_hit = ship_prop_hit.expect("ship drop must hit a ship hull");
        assert_eq!(ship_prop_hit.source, CollisionSource::Prop(50));
        assert!(
            (ship_prop_hit.fraction - ship_trace.fraction).abs() < 1e-4,
            "earliest hit must be the ship hull (hit {}, sweep {})",
            ship_prop_hit.fraction,
            ship_trace.fraction
        );

        // Old F2 interior point: the single full-model OBB made the
        // whole ship box solid (zero sweep startsolid, old test pinned
        // both cases). With per-ledge `.phy` hulls the same spot is open
        // under/beside the hull pieces; a 200u standing-hull sweep along
        // +Y crosses the old ship volume without hitting any hull.
        let f2 = Vec3::new(fx, fy, fz);
        let f2_zero = collision.sweep(FEET_HULL_STANDING, f2, f2);
        let f2_mid_from = Vec3::new(fx, fy - 100.0, 514.0);
        let f2_mid_to = Vec3::new(fx, fy + 100.0, 514.0);
        let f2_mid = collision.sweep(FEET_HULL_STANDING, f2_mid_from, f2_mid_to);
        let f2_mid_hits = collision.debug_hits(FEET_HULL_STANDING, f2_mid_from, f2_mid_to);
        println!(
            "coast F2 with hulls: zero startsolid {} fraction {:.4}; +Y 200u fraction {:.4} startsolid {}; prop hits {:?}",
            f2_zero.startsolid,
            f2_zero.fraction,
            f2_mid.fraction,
            f2_mid.startsolid,
            f2_mid_hits
                .iter()
                .filter(|h| matches!(h.source, CollisionSource::Prop(_)))
                .collect::<Vec<_>>()
        );
        assert!(
            !f2_zero.startsolid && f2_zero.fraction == 1.0,
            "F2 point must be free of the old ship OBB: {f2_zero:?}"
        );
        assert!(
            !f2_mid.startsolid && f2_mid.fraction == 1.0,
            "200u walk through the old ship volume must be clear: {f2_mid:?}"
        );
        assert!(
            !f2_mid_hits
                .iter()
                .any(|h| matches!(h.source, CollisionSource::Prop(_))),
            "no prop hull blocks the +Y path through F2: {f2_mid_hits:?}"
        );

        // The ship's real hull walls still block: sweeping across the
        // tug from the F2 approach side hits prop 50's hull almost
        // immediately instead of passing through.
        let tug_wall_from = Vec3::new(-5770.0, -2737.0, 514.65);
        let tug_wall_to = Vec3::new(-5530.0, -2737.0, 514.65);
        let tug_wall = collision.sweep(FEET_HULL_STANDING, tug_wall_from, tug_wall_to);
        let tug_wall_hit = collision
            .debug_hits(FEET_HULL_STANDING, tug_wall_from, tug_wall_to)
            .into_iter()
            .filter(|h| matches!(h.source, CollisionSource::Prop(_)))
            .min_by(|a, b| a.fraction.total_cmp(&b.fraction));
        println!(
            "coast tug wall block: fraction {:.4} startsolid {}; hit {:?}",
            tug_wall.fraction, tug_wall.startsolid, tug_wall_hit
        );
        assert!(
            tug_wall.fraction < 0.2 && !tug_wall.startsolid,
            "ship hull must block the sweep into its wall: {tug_wall:?}"
        );
        assert_eq!(
            tug_wall_hit.expect("ship wall hit").source,
            CollisionSource::Prop(50)
        );

        // Crane-frame interior (prop 162): the old OBB made the whole
        // slanted-frame box solid (old sweep blocked at fraction 0.0).
        // Its `.phy` hulls leave the interior/doorway path at feet
        // z~808 clear across the full 375u span along world Y.
        let crane_from = Vec3::new(-8531.652, -8455.965, 808.1312);
        let crane_to = Vec3::new(-8531.652, -8830.715, 808.1312);
        let crane_trace = collision.sweep(FEET_HULL_STANDING, crane_from, crane_to);
        let crane_hits = collision.debug_hits(FEET_HULL_STANDING, crane_from, crane_to);
        println!(
            "coast crane interior path: fraction {:.4} startsolid {}; prop hits {:?}",
            crane_trace.fraction,
            crane_trace.startsolid,
            crane_hits
                .iter()
                .filter(|h| matches!(h.source, CollisionSource::Prop(_)))
                .collect::<Vec<_>>()
        );
        assert!(
            !crane_trace.startsolid && crane_trace.fraction == 1.0,
            "crane interior/doorway path must be passable through hulls: {crane_trace:?}"
        );
        assert!(
            !crane_hits
                .iter()
                .any(|h| matches!(h.source, CollisionSource::Prop(_))),
            "no prop hull blocks the crane interior path: {crane_hits:?}"
        );

        // A known rock prop blocks a horizontal sweep through its
        // origin. (Coast `prps` has no crate model -- its 49 dict
        // models are ships/rocks/docks/foliage -- so prop 28, a
        // rockcliff cluster, is the pinned blocker here: a +X sweep
        // at origin+24u whose earliest hit is Prop(28).)
        let bsp = BspFile::parse(&loaded.bytes).expect("parse coast");
        let prps = bsp
            .static_props()
            .expect("prps parses")
            .expect("coast has prps");
        let rock = prps.props.get(28).expect("coast prop 28");
        let rock_model = prps
            .dict
            .get(usize::from(rock.prop_type))
            .expect("prop 28 model in dict");
        assert!(
            rock_model
                .to_ascii_lowercase()
                .contains("rockcliff_cluster03a"),
            "prop 28 model: {rock_model}"
        );
        let rock_origin = Vec3::from_array(rock.origin);
        let rock_from = rock_origin + Vec3::new(-200.0, 0.0, 24.0);
        let rock_to = rock_origin + Vec3::new(200.0, 0.0, 24.0);
        let rock_sweep = collision.sweep(FEET_HULL_STANDING, rock_from, rock_to);
        let rock_hits = collision.debug_hits(FEET_HULL_STANDING, rock_from, rock_to);
        let rock_prop_hit = rock_hits
            .iter()
            .filter(|h| matches!(h.source, CollisionSource::Prop(_)))
            .min_by(|a, b| a.fraction.total_cmp(&b.fraction));
        println!(
            "coast rock OBB blocker: prop 28 ({rock_model}) origin {rock_origin:?}: sweep fraction {:.4} end {:?} startsolid {}; prop hit {:?}",
            rock_sweep.fraction, rock_sweep.end, rock_sweep.startsolid, rock_prop_hit
        );
        assert!(
            rock_sweep.fraction < 1.0 && !rock_sweep.startsolid,
            "rock OBB must block the horizontal sweep at its origin: {rock_sweep:?}"
        );
        let rock_prop_hit = rock_prop_hit.expect("sweep must hit the rock OBB");
        assert_eq!(rock_prop_hit.source, CollisionSource::Prop(28));
        assert!(
            (rock_prop_hit.fraction - rock_sweep.fraction).abs() < 1e-4,
            "earliest hit must be the rock OBB (hit {}, sweep {})",
            rock_prop_hit.fraction,
            rock_sweep.fraction
        );

        // Reported wedge position (player wedged in the prop
        // triangle soup at F2): with convex OBB colliders the
        // player must not be permanently stuck -- no direction
        // startsolid (feet sit ~2u below prop 77's approximated
        // OBB top, within surface slop), and a 64u move in the
        // best direction fully succeeds.
        let wedge = Vec3::new(-7447.05, -6684.10, 554.95);
        let wedge_zero = collision.sweep(FEET_HULL_STANDING, wedge, wedge);
        println!(
            "coast wedge ({wedge:?}): zero fraction {:.4} startsolid {}; height {:?} (terrain {:?})",
            wedge_zero.fraction,
            wedge_zero.startsolid,
            collision.terrain_height_at(wedge.x, wedge.y),
            terrain_only.terrain_height_at(wedge.x, wedge.y)
        );
        assert!(
            !wedge_zero.startsolid,
            "wedge position must not be embedded in an OBB: {wedge_zero:?}"
        );
        let diag = std::f32::consts::FRAC_1_SQRT_2;
        let wedge_dirs: [(&str, Vec3); 8] = [
            ("+x", Vec3::X),
            ("-x", Vec3::NEG_X),
            ("+y", Vec3::Y),
            ("-y", Vec3::NEG_Y),
            ("+x+y", Vec3::new(diag, diag, 0.0)),
            ("+x-y", Vec3::new(diag, -diag, 0.0)),
            ("-x+y", Vec3::new(-diag, diag, 0.0)),
            ("-x-y", Vec3::new(-diag, -diag, 0.0)),
        ];
        let mut best: Option<(f32, Vec3)> = None;
        for (name, dir) in wedge_dirs {
            let trace = collision.sweep(FEET_HULL_STANDING, wedge, wedge + dir * 64.0);
            println!(
                "coast wedge {name}: fraction {:.4} end {:?} startsolid {} normal {:?}",
                trace.fraction, trace.end, trace.startsolid, trace.normal
            );
            assert!(
                !trace.startsolid,
                "wedge direction {name} must not be startsolid: {trace:?}"
            );
            if best.is_none_or(|(fraction, _)| trace.fraction > fraction) {
                best = Some((trace.fraction, trace.end));
            }
        }
        let (best_fraction, best_end) = best.expect("eight directions swept");
        assert_eq!(
            best_fraction, 1.0,
            "a 64u move in the best wedge direction must fully succeed"
        );
        let moved = (best_end - wedge).length();
        assert!(
            moved > 63.9,
            "best wedge move must travel the full 64u, travelled {moved}"
        );

        // Performance: grid (re)build and 100 sweeps.
        let mut timed_world = collision.clone();
        let build_start = Instant::now();
        let cells = timed_world.finalize();
        let build = build_start.elapsed();
        let sweep_start = Instant::now();
        for i in 0..100 {
            if i % 2 == 0 {
                let _ = collision.sweep(FEET_HULL_STANDING, ship_start, ship_end);
            } else {
                let _ = collision.sweep(FEET_HULL_STANDING, rock_from, rock_to);
            }
        }
        let per_sweep = sweep_start.elapsed() / 100;
        println!(
            "coast prop collision perf: grid build {:?} over {} cells ({} triangles, {} hulls); 100-sweep mean {:?}",
            build,
            cells,
            collision.triangle_count(),
            collision.hull_count(),
            per_sweep
        );
        assert!(
            build < Duration::from_secs(2),
            "grid build must stay under 2s in debug, took {build:?}"
        );
        assert!(
            per_sweep < Duration::from_millis(10),
            "100-sweep mean must stay under 10ms, took {per_sweep:?}"
        );
    }

    /// HL2_DIR-gated (W4 particles + sprite cards): real maps produce live
    /// PCF systems / legacy emitters / env_sprite cards, simulate
    /// deterministically and yield renderable sprite-card draws.
    #[test]
    fn hl2_particle_systems_sprites_and_deterministic_simulation() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let db = AssetDb::open(&content).expect("content db opens under HL2_DIR");

        // d3_c17_12 has 21 active env_fire entities mapped onto fire_01.pcf
        // systems; d1_trainstation_01 contributes env_sprite + env_steam.
        let fire_path =
            resolve_map(Some(&content), "d3_c17_12").expect("d3_c17_12 resolves under HL2_DIR");
        let fire_bytes = std::fs::read(&fire_path).expect("read d3_c17_12");
        let mut fire_fx = world_fx::WorldFx::load(Some(&db), &fire_bytes, false, false, false);
        let fire_stats = fire_fx.stats();
        assert!(fire_stats.pcf_files >= 9, "PCFs loaded: {fire_stats:?}");
        assert!(fire_stats.particle_defs >= 200, "defs: {fire_stats:?}");
        assert!(
            fire_stats.particle_systems >= 10,
            "active env_fire systems: {fire_stats:?}"
        );
        assert!(fire_stats.material_count > 0, "materials: {fire_stats:?}");
        fire_fx.advance_to(2.0);
        let (materials, draws) = fire_fx.frame(Vec3::ZERO);
        assert!(!materials.is_empty());
        assert!(
            draws.len() >= 50,
            "active fires should emit many sprite-card draws, got {}",
            draws.len()
        );
        let sample: Vec<(u32, [f32; 3], f32)> = draws
            .iter()
            .take(32)
            .map(|d| (d.material, d.pos, d.alpha))
            .collect();
        let positions: Vec<[f32; 3]> = draws.iter().map(|d| d.pos).collect();
        // Determinism: same content + same time seed reproduces the frame.
        let mut fire_fx2 = world_fx::WorldFx::load(Some(&db), &fire_bytes, false, false, false);
        fire_fx2.advance_to(2.0);
        let (_, draws2) = fire_fx2.frame(Vec3::ZERO);
        let sample2: Vec<(u32, [f32; 3], f32)> = draws2
            .iter()
            .take(32)
            .map(|d| (d.material, d.pos, d.alpha))
            .collect();
        assert_eq!(sample, sample2, "fixed step/seed must be deterministic");
        // Advancing further moves the fire particles.
        fire_fx.advance_to(2.5);
        let (_, later) = fire_fx.frame(Vec3::ZERO);
        let moved = later
            .iter()
            .zip(positions.iter())
            .any(|(a, b)| (a.pos[0] - b[0]).abs() + (a.pos[2] - b[2]).abs() > 0.5);
        assert!(moved, "particles should move as simulation time advances");

        // --no-particles disables systems/emitters but keeps sprites.
        let station_path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let station_bytes = std::fs::read(&station_path).expect("read d1_trainstation_01");
        let station_fx = world_fx::WorldFx::load(Some(&db), &station_bytes, false, false, false);
        let stats = station_fx.stats();
        assert!(stats.sprites > 0, "env_sprite entities spawned: {stats:?}");
        assert!(
            stats.simple_emitters > 0,
            "env_steam entities spawned: {stats:?}"
        );
        let no_particles = world_fx::WorldFx::load(Some(&db), &station_bytes, true, false, false);
        let stats = no_particles.stats();
        assert_eq!(stats.particle_systems, 0);
        assert_eq!(stats.simple_emitters, 0);
        assert!(stats.sprites > 0);
        let no_sprites = world_fx::WorldFx::load(Some(&db), &station_bytes, false, true, false);
        assert_eq!(no_sprites.stats().sprites, 0);
    }

    /// HL2_DIR-gated (M7 + sprite-alpha follow-up): `d2_coast_01`
    /// resolves its sky, has water chunks, and every
    /// `detail/detailsprites` sprite chunk kept its world-set
    /// alpha-test cutout through wiring; 640x360 render non-uniform.
    #[test]
    fn hl2_coast_sky_water_and_sprite_alpha() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path =
            resolve_map(Some(&content), "d2_coast_01").expect("d2_coast_01 resolves under HL2_DIR");
        let loaded = load_map(
            &path,
            Some(&content),
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .expect("coast loads");
        let sky = loaded.scene.sky.as_ref().expect("coast has a sky");
        let faces = sky.faces.iter().filter(|face| face.is_some()).count();
        let hdr_faces = sky
            .faces
            .iter()
            .filter_map(|face| face.and_then(|index| loaded.scene.textures.get(index as usize)))
            .filter(|texture| {
                texture.mips.first().is_some_and(|mip| {
                    matches!(mip.data, engine_core::scene::TextureLevelData::Rgba32F(_))
                })
            })
            .count();
        let water_chunks = loaded
            .scene
            .chunks
            .iter()
            .filter(|chunk| chunk.surface == SurfaceKind::Water)
            .count();
        let sprite_chunks: Vec<_> = loaded
            .scene
            .chunks
            .iter()
            .filter(|chunk| {
                chunk
                    .material
                    .as_deref()
                    .is_some_and(|m| normalize_name_key(m) == "detail/detailsprites")
            })
            .collect();
        let sprite_alpha = sprite_chunks
            .iter()
            .filter(|chunk| chunk.alpha_test.is_some())
            .count();
        println!(
            "coast gated: sky base {:?} faces {}/6; {} water chunks; \
             sprite chunks {sprite_alpha}/{} alpha-tested \
             (stats sprite-alpha {}; translucent chunks {} flagged {}); {}",
            sky.material_base,
            faces,
            water_chunks,
            sprite_chunks.len(),
            loaded.material_stats.sprite_alpha_chunks,
            loaded.material_stats.translucent_chunks,
            loaded.material_stats.translucent_flagged_chunks,
            fog_log_line(loaded.scene.fog.as_ref(), false),
        );
        println!(
            "{}",
            scene_stats_line(&loaded.scene, faces, false, false, false)
        );
        assert_eq!(faces, 6, "all six sky faces resolve on coast");
        assert!(
            hdr_faces > 0,
            "coast HDR-compressed sky faces decode to linear Rgba32F mips"
        );
        assert!(
            !sky.chunks.is_empty(),
            "coast 3D skybox geometry lands in SkyDesc.chunks"
        );
        assert!(
            loaded.detail_report.sky_static_props > 0,
            "coast skybox static props route into SkyDesc.chunks (sky3d report)"
        );
        assert!(water_chunks > 0, "coast must have water chunks, got 0");
        assert!(
            !sprite_chunks.is_empty(),
            "coast must have detail/detailsprites sprite chunks"
        );
        assert_eq!(
            sprite_alpha,
            sprite_chunks.len(),
            "every coast sprite chunk must keep its alpha-test cutout"
        );
        assert!(
            loaded.material_stats.sprite_alpha_chunks > 0,
            "stats must count preserved sprite-alpha chunks"
        );

        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let (width, height) = (640u32, 360u32);
        let aspect = width as f32 / height as f32;
        let fly = initial_fly_camera(&loaded.scene, &loaded.bytes, None, None, 90.0, aspect);
        let image = renderer
            .render_rgba(&loaded.scene, &fly.to_camera(), width, height)
            .expect("headless coast render succeeds");
        let first = &image[0..4];
        assert!(
            image.chunks_exact(4).any(|px| px != first),
            "640x360 coast render must not be a single flat colour"
        );
    }

    /// HL2_DIR-gated (water VMT wiring): real coast and canal maps carry
    /// parsed `Water` parameters on their water chunks, real decoded
    /// normal/flow textures in the scene pool (a white 1x1 fallback base
    /// texture so they take `water.wgsl`), fog/tint/scroll values from
    /// the VMTs, and envmap cubemaps for the above-water materials.
    #[test]
    fn hl2_water_materials_wire_params_textures_and_envmap() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        for map in ["d2_coast_01", "d1_canals_01"] {
            let path = resolve_map(Some(&content), map).expect("resolve map under HL2_DIR");
            let loaded = load_map(
                &path,
                Some(&content),
                false,
                false,
                false,
                false,
                false,
                false,
                false,
            )
            .expect("map loads");
            let mut water_chunks = 0usize;
            let mut with_params = 0usize;
            let mut with_normal = 0usize;
            let mut with_flow = 0usize;
            let mut with_envmap = 0usize;
            let mut above_true = 0usize;
            let mut above_false = 0usize;
            for (index, chunk) in loaded.scene.chunks.iter().enumerate() {
                if chunk.surface != SurfaceKind::Water {
                    continue;
                }
                water_chunks += 1;
                let texture_name = chunk
                    .texture
                    .and_then(|tex| loaded.scene.textures.get(tex as usize))
                    .map(|tex| tex.name.as_str());
                println!(
                    "{map} water chunk {index}: material {:?} texture {:?} translucent {} envmap {:?} params {:?}",
                    chunk.material, texture_name, chunk.translucent, chunk.envmap, chunk.water
                );
                assert!(
                    chunk.texture.is_some(),
                    "{map} water chunk {index} must have a base texture (white fallback)"
                );
                let Some(params) = chunk.water else {
                    continue;
                };
                with_params += 1;
                if params.above_water {
                    above_true += 1;
                } else {
                    above_false += 1;
                }
                for (label, tex) in [("normal", params.normal_map), ("flow", params.flow_map)] {
                    if let Some(tex) = tex {
                        let entry = loaded
                            .scene
                            .textures
                            .get(tex as usize)
                            .unwrap_or_else(|| panic!("{label} texture index {tex} in range"));
                        assert!(
                            entry.name.to_ascii_lowercase().ends_with(".vtf"),
                            "{map} {label} texture name {:?}",
                            entry.name
                        );
                        assert!(entry.width > 0 && entry.height > 0);
                        assert_eq!(
                            entry.rgba8.len(),
                            entry.width as usize * entry.height as usize * 4,
                            "{map} {label} texture {:?} RGBA size",
                            entry.name
                        );
                    }
                }
                if params.normal_map.is_some() {
                    with_normal += 1;
                }
                if params.flow_map.is_some() {
                    with_flow += 1;
                }
                if chunk.envmap.is_some() {
                    with_envmap += 1;
                }
                assert!(params.fog_enabled, "{map} water VMT has $fogenable 1");
                assert!(params.fog_end > params.fog_start);
                assert!(params.refract_amount.is_finite());
                assert!(params.reflect_amount.is_finite());
                assert!(params.normal_scale[0] > 0.0 && params.normal_scale[1] > 0.0);
            }
            println!(
                "{map} water wiring summary: chunks {water_chunks}, params {with_params}, \
                 normal {with_normal}, flow {with_flow}, envmap {with_envmap}, \
                 above {above_true}, beneath {above_false}"
            );
            assert!(water_chunks > 0, "{map} must have water chunks");
            assert_eq!(
                with_params, water_chunks,
                "{map} Water-shader chunks must all take the textured water pipeline"
            );
            assert!(with_normal > 0, "{map} water chunks must wire $normalmap");
            assert!(with_flow > 0, "{map} water chunks must wire flow/DUDV map");
            assert!(with_envmap > 0, "{map} above water must keep envmap");
            assert!(above_true > 0, "{map} must have an above-water material");
            assert!(
                above_false > 0,
                "{map} must pair its above-water material with a beneath material"
            );
        }
    }

    /// HL2_DIR-gated (W3 P11/P12/P13): trainstation's 79 lump-42 cubemaps
    /// resolve from the BSP pakfile, envmap materials wire to per-face /
    /// per-prop nearest samples, props carry world normals + lighting
    /// origin + vertex_lit, and removing all envmaps visibly changes the
    /// headless frame (glass/metal reflections are on screen).
    #[test]
    fn hl2_trainstation_cubemaps_envmap_render_visible() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let loaded = load_map(
            &path,
            Some(&content),
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .expect("trainstation loads with cubemaps");

        // Cubemap catalog: every sample resolved from the pakfile.
        assert_eq!(loaded.scene.cubemap_samples.len(), 79);
        assert_eq!(loaded.scene.cubemaps.len(), 79);
        let bsp = BspFile::parse(&loaded.bytes).expect("parse map bsp");
        let samples = bsp.cubemaps().expect("cubemap lump");
        for (sample, sample_entry) in samples.iter().zip(&loaded.scene.cubemap_samples) {
            let cubemap_index = sample_entry.cubemap.expect("sample cubemap resolved");
            let cubemap = &loaded.scene.cubemaps[cubemap_index as usize];
            assert_eq!(
                cubemap.size,
                sample.pixel_size(),
                "cubemap face size matches lump-42 sample code"
            );
            assert_eq!(cubemap.faces.iter().filter(|f| !f.is_empty()).count(), 6);
            assert_eq!(sample_entry.origin, sample.origin.map(|v| v as f32));
        }
        assert_eq!(
            loaded.scene.cubemaps[0].size, 8,
            "trainstation sample 0 is 8x8"
        );

        // Envmap wiring counts and per-face cubemap selection.
        assert!(
            loaded.material_stats.envmap_chunks > 400,
            "expected hundreds of envmap chunks, got {}",
            loaded.material_stats.envmap_chunks
        );
        assert!(loaded.material_stats.envmap_materials > 50);
        assert!(loaded.material_stats.vertex_lit_chunks > 300);
        // W10 material fidelity wiring (P9/P10/P14): detail, bump and
        // self-illumination chunks resolve from shipped VMTs/VTFs.
        // (P37 mip chains are covered by engine-assets/engine-render tests.)
        let fidelity = &loaded.material_stats;
        println!(
            "HL2 trainstation W10 material wiring: detail={} ({} mats), bump={} ({} mats), \
             selfillum={} ({} mats), refract={} ({} mats), unlit={} chunks",
            fidelity.detail_chunks,
            fidelity.detail_materials,
            fidelity.bump_chunks,
            fidelity.bump_materials,
            fidelity.self_illum_chunks,
            fidelity.self_illum_materials,
            fidelity.refract_chunks,
            fidelity.refract_materials,
            fidelity.unlit_chunks,
        );
        assert!(
            fidelity.detail_chunks > 0,
            "trainstation has detail-textured chunks"
        );
        assert!(
            fidelity.bump_chunks > 0,
            "trainstation has bump-mapped chunks"
        );
        assert!(
            fidelity.self_illum_chunks > 0,
            "trainstation has self-illuminated chunks"
        );
        let detail_chunk = loaded
            .scene
            .chunks
            .iter()
            .find(|c| c.detail.is_some())
            .expect("detail chunk");
        let detail_index = detail_chunk.detail.unwrap().texture as usize;
        assert!(
            loaded.scene.textures[detail_index]
                .name
                .starts_with("materials/"),
            "detail texture resolved into scene pool"
        );
        let bump_chunk = loaded
            .scene
            .chunks
            .iter()
            .find(|c| c.bump.is_some())
            .expect("bump chunk");
        let bump_index = bump_chunk.bump.unwrap().texture as usize;
        assert!(
            loaded.scene.textures[bump_index]
                .name
                .starts_with("materials/"),
            "bump texture resolved into scene pool"
        );
        let mut synthetic_envmap_chunks = 0usize;
        for chunk in &loaded.scene.chunks {
            if let Some(env) = chunk.envmap {
                if let Some(origin) = chunk
                    .material
                    .as_deref()
                    .and_then(synthetic_material_origin)
                {
                    let expected = engine_core::scene::nearest_cubemap_sample(
                        &loaded.scene.cubemap_samples,
                        origin,
                    );
                    assert_eq!(
                        Some(env.cubemap),
                        expected,
                        "synthetic face {:?} picks nearest cubemap to its origin",
                        chunk.material
                    );
                    synthetic_envmap_chunks += 1;
                }
            }
        }
        assert!(
            synthetic_envmap_chunks > 50,
            "expected synthetic world faces wired with envmap, got {synthetic_envmap_chunks}"
        );

        // Prop chunks carry world normals + lighting origin; VertexLit
        // ones are vertex-lit (UnlitGeneric props like monitor screens
        // deliberately stay unlit by the sun).
        let mut prop_chunks = 0usize;
        let mut lit_prop_chunks = 0usize;
        for chunk in &loaded.scene.chunks {
            if chunk.lighting_origin.is_none() {
                continue;
            }
            prop_chunks += 1;
            assert_eq!(
                chunk.normals.len(),
                chunk.positions.len(),
                "prop chunk normals parallel to positions"
            );
            assert!(
                chunk
                    .normals
                    .iter()
                    .all(|n| n.iter().all(|v| v.is_finite())),
                "prop normals finite"
            );
            if chunk.vertex_lit {
                lit_prop_chunks += 1;
            }
        }
        assert!(prop_chunks > 300, "expected prop chunks, got {prop_chunks}");
        assert!(
            lit_prop_chunks > 300,
            "expected vertex-lit prop chunks, got {lit_prop_chunks}"
        );
        assert_eq!(
            loaded.material_stats.vertex_lit_chunks, lit_prop_chunks,
            "stats vertex_lit_chunks matches prop wiring"
        );

        // Render with envmaps and again with envmaps stripped: reflections
        // must visibly change pixels at the spawn vista.
        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let (width, height) = (320u32, 180u32);
        let aspect = width as f32 / height as f32;
        let fly = initial_fly_camera(&loaded.scene, &loaded.bytes, None, None, 90.0, aspect);
        let with_envmap = renderer
            .render_rgba(&loaded.scene, &fly.to_camera(), width, height)
            .expect("headless envmap render succeeds");
        let mut no_envmap_scene = loaded.scene.clone();
        for chunk in &mut no_envmap_scene.chunks {
            chunk.envmap = None;
        }
        let without_envmap = renderer
            .render_rgba(&no_envmap_scene, &fly.to_camera(), width, height)
            .expect("headless no-envmap render succeeds");
        let changed = with_envmap
            .chunks_exact(4)
            .zip(without_envmap.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        let total_abs: u64 = with_envmap
            .iter()
            .zip(without_envmap.iter())
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        let mean_abs = total_abs as f64 / with_envmap.len() as f64;
        println!("W3 envmap render delta: {changed} pixels changed, mean|diff|={mean_abs:.3}");
        assert!(
            changed > 100,
            "envmap reflections must affect the frame (changed {changed} px)"
        );
        assert!(
            mean_abs > 0.05,
            "envmap reflections should be visible (mean diff {mean_abs:.4})"
        );
    }

    /// M8 desktop-friendly pacing: default 60 fps cap, --max-fps alias,
    /// no burst after slow frames, uncapped (0) schedules immediately.
    #[test]
    fn frame_pacer_caps_default_60_absorbs_slow_frames_and_parses_alias() {
        let args = <Args as clap::Parser>::parse_from(["source-rs", "--map", "x"]);
        assert_eq!(args.fps_cap, 60, "default frame cap is 60 fps");
        assert!(!args.no_cull, "culling is on by default");
        assert_eq!(args.benchmark_frames, 0);
        let alias = <Args as clap::Parser>::parse_from([
            "source-rs",
            "--map",
            "x",
            "--max-fps",
            "144",
            "--no-cull",
        ]);
        assert_eq!(alias.fps_cap, 144);
        assert!(alias.no_cull);

        let t0 = Instant::now();
        let mut pacer = FramePacer::new(60, t0);
        assert!(pacer.is_due(t0));
        pacer.frame_rendered(t0);
        let interval = Duration::from_secs_f64(1.0 / 60.0);
        assert_eq!(pacer.deadline(), t0 + interval);
        assert!(!pacer.is_due(t0 + Duration::from_millis(10)));
        assert!(pacer.is_due(t0 + Duration::from_millis(17)));

        // A slow frame resets the deadline to `now` (no catch-up burst).
        let slow_now = t0 + Duration::from_millis(50);
        pacer.frame_rendered(slow_now);
        assert_eq!(pacer.deadline(), slow_now);

        // Uncapped (0) means immediate redraw scheduling (vsync still
        // throttles presentation; focus/pause logic still applies).
        let mut uncapped = FramePacer::new(0, t0);
        let later = t0 + Duration::from_millis(5);
        uncapped.frame_rendered(later);
        assert_eq!(uncapped.deadline(), later);
        assert!(uncapped.is_due(later));
        assert_eq!(uncapped.interval, None);

        // 30 fps cap -> 33.33 ms interval.
        let mut thirty = FramePacer::new(30, t0);
        thirty.frame_rendered(t0);
        let ms = thirty.deadline().duration_since(t0).as_secs_f64() * 1000.0;
        assert!((ms - 33.333).abs() < 0.01, "interval {ms} ms");
    }

    /// Loading overlay keeps rendering across Alt-Tab while the window is
    /// still visible; occluded/minimized windows pause rendering but worker
    /// polling keeps running (covered by `ActiveLoad::poll` tests in
    /// `loading.rs`). No renderer means no frames are ever scheduled.
    #[test]
    fn render_gate_keeps_unfocused_loading_overlay_alive_and_pauses_hidden() {
        // Focused gameplay or menu.
        assert!(render_allowed(true, false, false, false, true, false));
        // Unfocused but visible: only the loading overlay may render.
        assert!(!render_allowed(false, false, false, false, true, false));
        assert!(render_allowed(false, false, false, false, true, true));
        // Occluded / minimized pause even with the overlay.
        assert!(!render_allowed(true, true, false, false, true, true));
        assert!(!render_allowed(true, false, true, false, true, true));
        assert!(!render_allowed(true, false, false, true, true, true));
        // No renderer (headless / startup failure) never renders.
        assert!(!render_allowed(true, false, false, false, false, true));
    }

    /// M8 P38 HL2 smoke test: lump-4 PVS + frustum culling on the three
    /// reference maps; camera at spawn must cull a meaningful share of
    /// chunks/triangles and metadata must align with scene chunks.
    #[test]
    fn hl2_culling_pvs_and_frustum_reduce_spawn_draws_on_three_maps() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        for map_name in ["d1_trainstation_01", "d2_coast_01", "d3_citadel_01"] {
            let path = resolve_map(Some(&content), map_name)
                .unwrap_or_else(|e| panic!("{map_name} resolves: {e}"));
            let loaded = load_map(
                &path,
                Some(&content),
                false,
                false,
                false,
                false,
                false,
                false,
                true,
            )
            .unwrap_or_else(|e| panic!("{map_name} loads with culling: {e}"));
            let cull = loaded.cull.as_ref().expect("culling metadata built");
            assert_eq!(
                cull.chunks.len(),
                loaded.scene.chunks.len(),
                "{map_name}: metadata aligned with scene chunks"
            );
            assert!(
                cull.world.pvs_available(),
                "{map_name}: lump-4 visibility parsed"
            );
            assert!(
                cull.world.cluster_count() > 0,
                "{map_name}: clusters present"
            );
            let spawn = resolve_player_spawn(
                &loaded.scene,
                &loaded.bytes,
                Some(&loaded.collision),
                None,
                None,
            );
            let camera = player_camera(&player_from_spawn(&spawn), 90.0, 640.0 / 360.0);
            let mut mask = Vec::new();
            let mut stats = CullFrameStats::default();
            let pvs = cull.fill_visible(&camera, &mut mask, &mut stats);
            assert_eq!(mask.len(), loaded.scene.chunks.len());
            assert!(
                !pvs.is_all_visible() && !pvs.fallback,
                "{map_name}: spawn eye resolves a real PVS row (cluster {:?})",
                pvs.cluster
            );
            let total_tris = loaded.scene.triangle_count();
            let visible_tris: usize = loaded
                .scene
                .chunks
                .iter()
                .zip(&mask)
                .filter(|(_, visible)| **visible)
                .map(|(chunk, _)| chunk.indices.len() / 3)
                .sum();
            assert!(
                stats.visible_chunks < stats.total_chunks,
                "{map_name}: visible chunks {} < total {}",
                stats.visible_chunks,
                stats.total_chunks
            );
            assert!(
                visible_tris < total_tris,
                "{map_name}: visible tris {visible_tris} < total {total_tris}"
            );
            println!(
                "culling {map_name}: clusters {} cluster {:?}, chunks {}/{}, tris {}/{}, \
                 pvs-culled {}, frustum-culled {}",
                cull.world.cluster_count(),
                pvs.cluster,
                stats.visible_chunks,
                stats.total_chunks,
                visible_tris,
                total_tris,
                stats.pvs_culled,
                stats.frustum_culled,
            );
        }
    }

    /// M8 P38: culling must not change the visible frame on
    /// d1_trainstation_01 (byte-identical headless render with and
    /// without the visibility mask).
    #[test]
    fn hl2_trainstation_culled_render_is_pixel_identical() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let loaded = load_map(
            &path,
            Some(&content),
            false,
            false,
            false,
            false,
            false,
            false,
            true,
        )
        .expect("trainstation loads with culling");
        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let spawn = resolve_player_spawn(
            &loaded.scene,
            &loaded.bytes,
            Some(&loaded.collision),
            None,
            None,
        );
        let camera = player_camera(&player_from_spawn(&spawn), 90.0, 320.0 / 180.0);
        let cull = loaded.cull.as_ref().expect("culling metadata");
        let mut mask = Vec::new();
        let mut stats = CullFrameStats::default();
        let _pvs = cull.fill_visible(&camera, &mut mask, &mut stats);
        let frame = engine_render::particles::ParticleFrame::default();
        let culled = renderer
            .render_rgba_with_particles_culled(
                &loaded.scene,
                &camera,
                320,
                180,
                &frame,
                Some(&mask),
            )
            .expect("culled render");
        let culled_stats = renderer.frame_stats();
        let unculled = renderer
            .render_rgba(&loaded.scene, &camera, 320, 180)
            .expect("unculled render");
        assert_eq!(
            culled, unculled,
            "PVS+frustum culling must not change any pixel on d1_trainstation_01"
        );
        assert!(
            culled_stats.chunks_drawn < culled_stats.chunks_total
                && culled_stats.triangles_drawn < culled_stats.triangles_total,
            "culling should reduce draws: {culled_stats:?}"
        );
        println!(
            "trainstation culled render identical: {}/{} chunks, {}/{} tris drawn",
            culled_stats.chunks_drawn,
            culled_stats.chunks_total,
            culled_stats.triangles_drawn,
            culled_stats.triangles_total
        );
    }

    /// HL2_DIR-gated: `d1_trainstation_01` solid static props collide with
    /// their `.phy` convex hulls (one per convex ledge), so thin wires,
    /// arches and frames no longer become full bounding-box walls. The
    /// combine-room doorway corridor at feet z ~ -31.87 (start
    /// (-3909.88,-72.59), end (-4091.33,-72.59)) was blocked at fraction
    /// 0.005 by the old OBB of prop 185 (`Combine_Room/combine_wire002`);
    /// with its actual hulls it is fully passable. A real solid prop (the
    /// bench, prop 13) still blocks a horizontal sweep through its hull.
    #[test]
    fn hl2_trainstation_prop_hull_doorway_passable_and_solid_blocks() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let loaded = load_map(
            &path,
            Some(&content),
            true,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .expect("trainstation loads with prop collision");
        let collision = &loaded.collision;
        println!(
            "trainstation prop collision: spawned {} props, {} prop hulls, {} prop OBBs, {} \
             fallback mesh tris, {} terrain triangles, grid cells {}",
            loaded.prop_stats.spawned,
            collision.hull_count(),
            collision.obb_count(),
            loaded.prop_stats.collision_mesh_triangles,
            collision.terrain_triangle_count(),
            collision.grid_cell_count(),
        );
        assert_eq!(loaded.prop_stats.spawned, 300);
        assert_eq!(
            collision.hull_count(),
            loaded.prop_stats.collision_hulls,
            "every hull counted in PropStats is in the collision world"
        );
        assert!(
            collision.hull_count() > 1300,
            "trainstation solid props are covered by .phy hulls, got {}",
            collision.hull_count()
        );
        assert_eq!(loaded.prop_stats.collision_obbs, 0);
        assert_eq!(loaded.prop_stats.collision_mesh_props, 0);
        assert_eq!(collision.obb_count(), 0);
        assert_eq!(collision.prop_triangle_count(), 0);
        assert!(collision.grid_cell_count() > 0);

        // Doorway/corridor path through the combine room props.
        let doorway_from = Vec3::new(-3909.8816, -72.58538, -31.86875);
        let doorway_to = Vec3::new(-4091.3281, -72.58538, -31.86875);
        let zero = collision.sweep(FEET_HULL_STANDING, doorway_from, doorway_from);
        let doorway_trace = collision.sweep(FEET_HULL_STANDING, doorway_from, doorway_to);
        let doorway_hits = collision.debug_hits(FEET_HULL_STANDING, doorway_from, doorway_to);
        println!(
            "trainstation doorway path: zero startsolid {}; sweep fraction {:.4} startsolid {}; prop hits {:?}",
            zero.startsolid,
            doorway_trace.fraction,
            doorway_trace.startsolid,
            doorway_hits
                .iter()
                .filter(|h| matches!(h.source, CollisionSource::Prop(_)))
                .collect::<Vec<_>>()
        );
        assert!(!zero.startsolid, "doorway start must be free: {zero:?}");
        assert!(
            !doorway_trace.startsolid && doorway_trace.fraction == 1.0,
            "doorway path must be fully passable with hulls: {doorway_trace:?}"
        );
        assert!(
            !doorway_hits
                .iter()
                .any(|h| matches!(h.source, CollisionSource::Prop(_))),
            "no prop hull may block the doorway path: {doorway_hits:?}"
        );

        // Arch prop 121 (`Column_Arch001a`, 6 `.phy` ledges) still blocks
        // on a real diagonal beam, while a point inside its old AABB but
        // in the open space between the slanted beams is free: the old
        // single OBB filled the entire 13x224x106 box.
        let arch_origin = Vec3::new(-4760.0, -2641.5, 267.0);
        let arch_rot = engine_world::entity_angle_matrix([0.0, 270.0, 0.0]);
        let beam_point = arch_rot.transform_point3(Vec3::new(1.0, 50.0, -7.0)) + arch_origin;
        let opening_point = arch_rot.transform_point3(Vec3::new(0.0, 0.0, 40.0)) + arch_origin;
        let beam_zero = collision.sweep(Hull::POINT, beam_point, beam_point);
        let beam_hits = collision.debug_hits(Hull::POINT, beam_point, beam_point);
        let opening_zero = collision.sweep(Hull::POINT, opening_point, opening_point);
        println!(
            "trainstation arch prop 121: beam point {beam_point:?} startsolid {} (prop hits {:?}); opening point {opening_point:?} startsolid {}",
            beam_zero.startsolid,
            beam_hits
                .iter()
                .filter(|h| matches!(h.source, CollisionSource::Prop(_)))
                .map(|h| h.source)
                .collect::<Vec<_>>(),
            opening_zero.startsolid
        );
        assert!(
            beam_zero.startsolid
                && beam_hits
                    .iter()
                    .any(|h| h.source == CollisionSource::Prop(121)),
            "arch beam must still be solid Prop(121)"
        );
        assert!(
            !opening_zero.startsolid,
            "open space between arch beams must be free: {opening_zero:?}"
        );
    }

    /// HL2_DIR + GPU gated: load d1_town_01 with the full gameplay/physics
    /// slice, step animated NPCs + a ragdoll, and render a headless frame with
    /// the dynamic NPC/ragdoll model pass. Writes a PPM screenshot to the temp
    /// directory for visual evidence.
    #[test]
    fn hl2_town_01_animated_npcs_and_ragdoll_headless_screenshot() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_town_01").expect("d1_town_01 resolves");
        let mut loaded = load_map(
            &path,
            Some(&content),
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .expect("d1_town_01 loads with entities + physics");
        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let gameplay = loaded.gameplay.as_mut().expect("gameplay present");
        assert!(
            gameplay.physics().is_some(),
            "physics initialized on map load"
        );
        let victim = gameplay
            .npc_world()
            .npcs()
            .iter()
            .find(|n| n.class == engine_ai::NpcClass::Zombie)
            .map(|n| (n.id, n.position))
            .expect("town_01 zombie");
        let (victim_id, vpos) = victim;
        let feet = vpos + Vec3::new(-150.0, -70.0, 4.0);
        let eye = feet + Vec3::Z * 64.0;
        let look_at = vpos + Vec3::Z * 40.0;
        let forward = (look_at - eye).normalize();
        let view = gameplay::PlayerView {
            position: feet,
            velocity: Vec3::ZERO,
            eye,
            hull: FEET_HULL_STANDING,
        };
        gameplay.set_view_forward(forward);
        let collision = &loaded.collision;
        for _ in 0..20 {
            gameplay.step(1.0 / 120.0, view, collision);
        }
        // Kill the zombie toward the camera side so the ragdoll falls into view.
        let info = engine_ai::DamageInfo {
            amount: 500.0,
            attacker: Some(engine_ai::PLAYER_ID),
            attacker_position: Some(eye),
            damage_type: 0,
            direction: (vpos - eye).normalize(),
        };
        gameplay.npc_world_mut().damage_npc(victim_id, &info);
        for _ in 0..60 {
            gameplay.step(1.0 / 120.0, view, collision);
        }
        let ragdolls = gameplay.physics().map(|p| p.ragdoll_count()).unwrap_or(0);
        assert!(ragdolls >= 1, "victim ragdoll should exist");
        let camera = Camera {
            eye,
            forward,
            up: Vec3::Z,
            fov_y_deg: 90.0,
            aspect: 640.0 / 360.0,
            znear: 1.0,
            zfar: 30000.0,
        };
        let particle_frame = engine_render::particles::ParticleFrame::default();
        let proxy_transforms: Vec<glam::Mat4> = gameplay
            .physics()
            .map(|physics| {
                physics
                    .ragdoll_render_parts()
                    .into_iter()
                    .map(|part| part.transform)
                    .collect()
            })
            .unwrap_or_default();
        assert!(
            !proxy_transforms.is_empty(),
            "killed zombie should keep ragdoll proxy fallback transforms"
        );
        assert!(
            gameplay
                .physics()
                .is_some_and(|physics| !physics.ragdoll_poses().is_empty()),
            "killed zombie should expose a ragdoll pose snapshot"
        );
        let scene = &loaded.scene;
        let matrices_close = |a: glam::Mat4, b: glam::Mat4| {
            a.to_cols_array()
                .iter()
                .zip(b.to_cols_array().iter())
                .all(|(x, y)| (x - y).abs() < 1e-4)
        };
        let (instances, rgba, skinned_stats, dead_skinned_draws) =
            gameplay.with_render_frames(true, |model_frame, skinned_frame| {
                let instances = model_frame.instances.len();
                assert!(
                    !model_frame.instances.iter().any(|instance| {
                        proxy_transforms
                            .iter()
                            .any(|proxy| matrices_close(instance.transform, *proxy))
                    }),
                    "skinned ragdoll draw should replace proxy-box parts"
                );
                let mut dead_skinned_draws = 0usize;
                for draw in skinned_frame.draws {
                    assert_eq!(
                        draw.pass,
                        engine_render::skinned::SkinnedPass::World,
                        "ragdoll must stay in the world skinned pass"
                    );
                    if draw.tint[0] >= 0.4 {
                        continue;
                    }
                    dead_skinned_draws += 1;
                    let model = &skinned_frame.models[draw.model];
                    assert!(!model.meshes.is_empty(), "dead ragdoll model has no meshes");
                    assert!(
                        !draw.bone_matrices.is_empty()
                            && draw.bone_matrices.iter().all(|matrix| {
                                matrix.to_cols_array().iter().all(|value| value.is_finite())
                            }),
                        "dead ragdoll bone matrices must be non-empty and finite"
                    );
                    assert!(
                        draw.model_matrix
                            .to_cols_array()
                            .iter()
                            .all(|value| value.is_finite())
                    );
                }
                assert!(
                    dead_skinned_draws >= 1,
                    "killed zombie should render as a darkened skinned ragdoll draw"
                );
                let rgba = renderer
                    .render_rgba_with_scene_models_culled_ui(
                        scene,
                        &camera,
                        640,
                        360,
                        &particle_frame,
                        model_frame,
                        skinned_frame,
                        None,
                        None,
                    )
                    .expect("headless animated NPC render");
                (
                    instances,
                    rgba,
                    renderer.skinned_stats(),
                    dead_skinned_draws,
                )
            });
        assert!(
            skinned_stats.draws_world > 0,
            "live town NPCs + skinned ragdoll must render through the world skinned pass"
        );
        let first = &rgba[0..4];
        assert!(
            rgba.chunks_exact(4).any(|px| px != first),
            "animated NPC + ragdoll frame must not be a flat colour"
        );
        let ppm = ppm_bytes(&rgba, 640, 360).expect("ppm encode");
        let out = std::env::temp_dir().join("source_rs_physics_npc_town01.ppm");
        std::fs::write(&out, &ppm).expect("write evidence screenshot");
        println!(
            "town_01 animated NPC/ragdoll screenshot: {} ({} dynamic instances, {} skinned world draws, {} dead skinned ragdoll draw(s), {} ragdolls, npcs alive={})",
            out.display(),
            instances,
            skinned_stats.draws_world,
            dead_skinned_draws,
            ragdolls,
            gameplay
                .npc_world()
                .npcs()
                .iter()
                .filter(|n| n.alive)
                .count()
        );
    }

    #[test]
    fn wire_textures_wires_detail_bump_selfillum_refract_and_specialty() {
        let mut scene = RenderScene {
            chunks: vec![
                fake_chunk(Some("mat/detail")),
                fake_chunk(Some("mat/bump")),
                fake_chunk(Some("mat/selfillum")),
                fake_chunk(Some("mat/glass")),
                fake_chunk(Some("mat/unlit")),
                fake_chunk(Some("mat/twotext")),
                fake_chunk(Some("mat/modulate")),
            ],
            ..Default::default()
        };
        let tex = |name: &str| TextureData {
            name: name.to_string(),
            width: 1,
            height: 1,
            rgba8: vec![128, 128, 128, 255],
            mips: Vec::new(),
        };
        let stats = wire_textures_with(&mut scene, |name| match name {
            "mat/detail" => MaterialResolution {
                texture: Some(tex("materials/mat/base.vtf")),
                detail: Some(DetailResolution {
                    texture: tex("materials/detail/noise.vtf"),
                    scale: [4.0, 4.0],
                    offset: [0.0, 0.0],
                    blend_factor: 0.5,
                    blend_mode: 8,
                    tint: [1.0, 0.8, 0.6],
                }),
                ..Default::default()
            },
            "mat/bump" => MaterialResolution {
                texture: Some(tex("materials/mat/base.vtf")),
                bump: Some(BumpResolution {
                    texture: tex("materials/mat/base_normal.vtf"),
                    scale: 2.0,
                    ssbump: true,
                    diffuse_bump: true,
                }),
                ..Default::default()
            },
            "mat/selfillum" => MaterialResolution {
                texture: Some(tex("materials/mat/base.vtf")),
                self_illum: Some(SelfIllumResolution {
                    mask: Some(tex("materials/mat/emit.vtf")),
                    mask_alpha: true,
                    base_alpha_mask: false,
                    color: [1.0, 0.5, 0.25],
                    fresnel: true,
                    fresnel_minmaxexp: [0.1, 1.0, 2.0],
                }),
                ..Default::default()
            },
            "mat/glass" => MaterialResolution {
                texture: Some(tex("materials/mat/base.vtf")),
                translucent: true,
                material_present: true,
                refract: Some(RefractResolution {
                    params: RefractParams {
                        amount: 0.75,
                        tint: [0.5, 0.6, 0.7],
                        blur: 2.0,
                        tint_texture: None,
                        normal_map: None,
                        local_refract: false,
                    },
                    tint_texture: Some(tex("materials/mat/glass_tint.vtf")),
                    normal_map: Some(tex("materials/mat/glass_normal.vtf")),
                }),
                ..Default::default()
            },
            "mat/unlit" => MaterialResolution {
                texture: Some(tex("materials/mat/base.vtf")),
                unlit: true,
                ..Default::default()
            },
            "mat/twotext" => MaterialResolution {
                texture: Some(tex("materials/mat/base.vtf")),
                texture2: Some(tex("materials/mat/second.vtf")),
                unlit: true,
                unlit_two_texture: true,
                ..Default::default()
            },
            "mat/modulate" => MaterialResolution {
                texture: Some(tex("materials/mat/base.vtf")),
                modulate: true,
                translucent: true,
                material_present: true,
                ..Default::default()
            },
            other => panic!("unexpected material {other}"),
        });
        let detail = scene.chunks[0].detail.expect("detail wired");
        assert_eq!(
            scene.textures[detail.texture as usize].name,
            "materials/detail/noise.vtf"
        );
        assert_eq!(detail.blend_mode, 8);
        assert_eq!(detail.blend_factor, 0.5);
        let bump = scene.chunks[1].bump.expect("bump wired");
        assert_eq!(
            scene.textures[bump.texture as usize].name,
            "materials/mat/base_normal.vtf"
        );
        assert!(bump.ssbump);
        assert_eq!(bump.scale, 2.0);
        let self_illum = scene.chunks[2].self_illum.expect("selfillum wired");
        let mask = self_illum.mask_texture.expect("mask wired");
        assert_eq!(scene.textures[mask as usize].name, "materials/mat/emit.vtf");
        assert!(self_illum.mask_alpha);
        assert!(self_illum.fresnel);
        let refract = scene.chunks[3].refract.expect("refract wired");
        assert_eq!(refract.amount, 0.75);
        assert!(scene.chunks[3].translucent);
        assert_eq!(
            scene.textures[refract.tint_texture.unwrap() as usize].name,
            "materials/mat/glass_tint.vtf"
        );
        assert_eq!(
            scene.textures[refract.normal_map.unwrap() as usize].name,
            "materials/mat/glass_normal.vtf"
        );
        assert!(scene.chunks[4].unlit && !scene.chunks[4].unlit_two_texture);
        assert!(scene.chunks[5].unlit && scene.chunks[5].unlit_two_texture);
        assert!(scene.chunks[5].texture2.is_some());
        assert_eq!(scene.chunks[6].surface, SurfaceKind::DecalModulate);
        assert_eq!(stats.detail_chunks, 1);
        assert_eq!(stats.bump_chunks, 1);
        assert_eq!(stats.self_illum_chunks, 1);
        assert_eq!(stats.refract_chunks, 1);
        assert_eq!(stats.unlit_chunks, 2);
        assert_eq!(stats.detail_materials, 1);
        assert_eq!(stats.bump_materials, 1);
        assert_eq!(stats.self_illum_materials, 1);
        assert_eq!(stats.refract_materials, 1);
    }

    /// HL2_DIR-gated GPU render probe: the real shipped decal VMT/VTF atlas
    /// is loaded from HL2 content and actually rendered by the headless
    /// renderer onto a world quad, darkening the centre where the bullet
    /// hole lands.
    #[test]
    fn hl2_real_impact_decal_atlas_renders_in_gpu_probe() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let bytes = std::fs::read(&path).expect("read map");
        let db = AssetDb::open(&content).expect("open HL2 content");
        let mut fx = world_fx::WorldFx::load(Some(&db), &bytes, false, false, false);
        assert!(
            fx.decal_atlas().is_some(),
            "real shipped impact decal atlas loads"
        );
        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        use engine_core::scene::MeshChunk;
        let wall = |color: [f32; 3]| RenderScene {
            chunks: vec![MeshChunk {
                positions: vec![
                    [10.0, -5.0, -5.0],
                    [10.0, 5.0, -5.0],
                    [10.0, 5.0, 5.0],
                    [10.0, -5.0, 5.0],
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
                color,
                ..Default::default()
            }],
            ..Default::default()
        };
        let camera = Camera {
            eye: Vec3::ZERO,
            forward: Vec3::X,
            up: Vec3::Z,
            fov_y_deg: 90.0,
            aspect: 1.0,
            znear: 1.0,
            zfar: 1000.0,
        };
        let base = renderer
            .render_rgba(&wall([0.0, 1.0, 0.0]), &camera, 64, 64)
            .expect("baseline wall");
        let mut scene = wall([0.0, 1.0, 0.0]);
        fx.handle_combat_events(&[engine_combat::CombatEvent::Impact {
            weapon: engine_combat::WeaponId::Pistol,
            secondary: false,
            point: Vec3::new(10.0, 0.0, 0.0),
            normal: Vec3::NEG_X,
            surface: engine_combat::SurfaceKind::Brush,
            distance: 10.0,
        }]);
        fx.sync_decals(&mut scene);
        assert_eq!(scene.impact_decals.len(), 1);
        assert!(
            scene.impact_decal_atlas.is_some(),
            "runtime sync mirrors the real atlas into the scene"
        );
        let rendered = renderer
            .render_rgba(&scene, &camera, 64, 64)
            .expect("real decal atlas render");
        let center_px = |img: &[u8]| {
            let offset = ((32 * 64) + 32) * 4;
            [img[offset], img[offset + 1], img[offset + 2]]
        };
        let base_px = center_px(&base);
        let hole_px = center_px(&rendered);
        println!("real decal atlas GPU probe: base={base_px:?} hole={hole_px:?}");
        assert!(
            base_px[1] > 150,
            "green wall baseline should be bright: {base_px:?}"
        );
        assert!(
            hole_px[1] < base_px[1].saturating_sub(25),
            "real bullet-hole decal must darken the wall centre: base={base_px:?} hole={hole_px:?}"
        );
    }
}
