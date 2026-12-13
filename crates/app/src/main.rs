//! `source-rs` viewer binary (M1b).
//!
//! Two modes share one map loader and one camera constructor:
//! - windowed (default): winit free-fly viewer over a wgpu surface
//!   (`engine_render::WindowRenderer`);
//! - `--screenshot <out.ppm>`: headless render through
//!   `engine_render::Renderer::render_rgba`, written as a binary PPM.
//!
//! Conventions (`docs/WORLD.md` §1, `docs/PLAYER.md` §4-§6): Hammer units,
//! Z-up, +X forward/east, +Y left/north. Source entity/CLI angles are
//! `pitch yaw` with positive pitch looking *down*; the fly camera stores
//! pitch positive-up internally and converts once at that boundary.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, bail};
use asset_bsp::BspFile;
use clap::Parser;
use engine_core::scene::{Camera, RenderScene};
use engine_render::{Renderer, WindowRenderer};
use glam::Vec3;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

/// Free-fly speed in Hammer units/second (before the 3x Shift multiplier).
const FLY_SPEED_UNITS_PER_SEC: f32 = 500.0;
/// Mouse sensitivity, degrees per raw count: Source defaults
/// `sensitivity 3.0` x `m_yaw/m_pitch 0.022` (`docs/PLAYER.md` §6).
const MOUSE_DEG_PER_COUNT: f32 = 3.0 * 0.022;
/// Pitch clamp, degrees (`cl_pitchup/cl_pitchdown` = 89 in Source).
const PITCH_LIMIT_DEG: f32 = 89.0;
/// Standing eye height above the feet origin (spawn origin), Hammer units.
const EYE_HEIGHT: f32 = 64.0;

#[derive(Debug, Parser)]
#[command(about = "Source 1 / HL2 map viewer (M1b)", version)]
struct Args {
    /// HL2 install root (contains `hl2/`, `episodic/`, `ep2/`).
    /// Falls back to the `HL2_DIR` environment variable.
    #[arg(long, value_name = "DIR")]
    content: Option<PathBuf>,

    /// Map name (with or without `.bsp`) or path to a `.bsp` file.
    #[arg(long, value_name = "NAME_OR_PATH")]
    map: String,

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

    /// Fixed camera eye position `x,y,z` (Hammer units), for reproducible shots.
    #[arg(long, value_name = "X,Y,Z", value_parser = parse_vec3_arg)]
    position: Option<[f32; 3]>,

    /// Fixed camera angles `pitch,yaw` in degrees (Source convention:
    /// positive pitch looks down; yaw 0 = +X, yaw 90 = +Y).
    #[arg(long, value_name = "PITCH,YAW", value_parser = parse_pair_arg)]
    angles: Option<[f32; 2]>,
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
    /// Eye position: entity origin (feet) + 64 units.
    eye: Vec3,
    /// Source angles [pitch, yaw, roll]; pitch positive-down.
    pitch_source_deg: f32,
    yaw_deg: f32,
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
        eye: Vec3::from(origin) + Vec3::Z * EYE_HEIGHT,
        pitch_source_deg: angles[0],
        yaw_deg: angles[1],
    })
}

fn bbox_center(scene: &RenderScene) -> Option<Vec3> {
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
    seen.then(|| (min + max) * 0.5)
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
            Some(spawn) => spawn.eye,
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
// Loading
// ---------------------------------------------------------------------------

struct LoadedMap {
    path: PathBuf,
    bytes: Vec<u8>,
    scene: RenderScene,
}

fn load_map(path: &Path) -> anyhow::Result<LoadedMap> {
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read map {}", path.display()))?;
    if bytes.is_empty() {
        bail!("map {} is empty (0 bytes)", path.display());
    }
    let version = BspFile::parse(&bytes).map(|bsp| bsp.version).unwrap_or(0);
    let start = Instant::now();
    let (scene, stats) = engine_world::build_scene_with_stats(&bytes)
        .with_context(|| format!("failed to build geometry from {}", path.display()))?;
    let elapsed = start.elapsed();
    eprintln!(
        "loaded {}: BSP version {}, {} triangles, {} chunks, {} faces ({} skipped) in {:.1}ms",
        path.display(),
        version,
        stats.triangles,
        scene.chunks.len(),
        stats.faces,
        stats.skipped,
        elapsed.as_secs_f64() * 1000.0,
    );
    if stats.triangles == 0 {
        eprintln!(
            "warning: {} produced no triangles; the view will be the clear colour",
            path.display()
        );
    }
    Ok(LoadedMap {
        path: path.to_path_buf(),
        bytes,
        scene,
    })
}

// ---------------------------------------------------------------------------
// Screenshot mode
// ---------------------------------------------------------------------------

fn run_screenshot(args: &Args, loaded: &LoadedMap, triangles: usize) -> anyhow::Result<()> {
    let out = args
        .screenshot
        .as_ref()
        .expect("caller checked screenshot is set");
    let aspect = args.width as f32 / args.height as f32;
    let fly = initial_fly_camera(
        &loaded.scene,
        &loaded.bytes,
        args.position,
        args.angles,
        args.fov,
        aspect,
    );
    let camera = fly.to_camera();

    let mut renderer = Renderer::new_headless()
        .map_err(|e| anyhow::anyhow!("headless renderer creation failed: {e}"))?;
    let rgba = renderer
        .render_rgba(&loaded.scene, &camera, args.width, args.height)
        .map_err(|e| anyhow::anyhow!("headless render failed: {e}"))?;
    let ppm = ppm_bytes(&rgba, args.width, args.height)
        .map_err(|e| anyhow::anyhow!("screenshot encode failed: {e}"))?;
    std::fs::write(out, &ppm)
        .with_context(|| format!("failed to write screenshot {}", out.display()))?;
    println!(
        "screenshot: {} {}x{} {} tris",
        out.display(),
        args.width,
        args.height,
        triangles
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Windowed mode (winit 0.30 ApplicationHandler, free-fly)
// ---------------------------------------------------------------------------

struct App {
    title: String,
    width: u32,
    height: u32,
    scene: RenderScene,
    fly: FlyCamera,
    window: Option<Arc<Window>>,
    renderer: Option<WindowRenderer>,
    held: HashSet<KeyCode>,
    cursor_grabbed: bool,
    last_frame: Instant,
    fatal: Option<String>,
}

impl App {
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

    /// Move from the held-key set with a real elapsed `dt` (clamped so a
    /// stall or debugger pause does not teleport the camera).
    fn update_movement(&mut self, dt_secs: f32) {
        let dt = dt_secs.clamp(0.0, 0.1);
        let mut forward = 0.0;
        let mut right = 0.0;
        let mut up = 0.0;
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
        if self.held.contains(&KeyCode::ControlLeft) || self.held.contains(&KeyCode::ControlRight) {
            up -= 1.0;
        }
        let shift =
            self.held.contains(&KeyCode::ShiftLeft) || self.held.contains(&KeyCode::ShiftRight);
        let speed = FLY_SPEED_UNITS_PER_SEC * if shift { 3.0 } else { 1.0 };
        self.fly.move_by(forward, right, up, speed, dt);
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
            Ok(renderer) => {
                let (w, h) = renderer.size();
                if h > 0 {
                    self.fly.aspect = w as f32 / h as f32;
                }
                self.renderer = Some(renderer);
                self.window = Some(window);
                self.last_frame = Instant::now();
                self.set_grab(true);
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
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
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => self.held.clear(),
            WindowEvent::Resized(size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size.width, size.height);
                }
                if size.height > 0 {
                    self.fly.aspect = size.width as f32 / size.height as f32;
                }
            }
            WindowEvent::KeyboardInput { event: key, .. } => {
                let PhysicalKey::Code(code) = key.physical_key else {
                    return;
                };
                match key.state {
                    ElementState::Pressed => {
                        if !key.repeat {
                            match code {
                                // Esc releases the grab (does not exit).
                                KeyCode::Escape => {
                                    self.held.remove(&code);
                                    self.set_grab(false);
                                    return;
                                }
                                KeyCode::F1 => {
                                    self.toggle_grab();
                                    return;
                                }
                                _ => {}
                            }
                        }
                        self.held.insert(code);
                    }
                    ElementState::Released => {
                        self.held.remove(&code);
                    }
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.cursor_grabbed {
                    self.set_grab(true);
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now.duration_since(self.last_frame).as_secs_f32();
                self.last_frame = now;
                self.update_movement(dt);

                let Some(renderer) = &mut self.renderer else {
                    return;
                };
                let (w, h) = renderer.size();
                if h > 0 {
                    self.fly.aspect = w as f32 / h as f32;
                }
                let camera = self.fly.to_camera();
                match renderer.render(&self.scene, &camera) {
                    Ok(()) => {}
                    Err(e) => {
                        self.fatal = Some(format!("render failed: {e}"));
                        event_loop.exit();
                        return;
                    }
                }
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if self.cursor_grabbed {
            if let DeviceEvent::MouseMotion { delta } = event {
                self.fly.apply_mouse(delta.0, delta.1);
            }
        }
    }
}

fn run_windowed(args: &Args, loaded: LoadedMap) -> anyhow::Result<()> {
    let aspect = args.width as f32 / args.height as f32;
    let fly = initial_fly_camera(
        &loaded.scene,
        &loaded.bytes,
        args.position,
        args.angles,
        args.fov,
        aspect,
    );
    let title = format!(
        "source-rs viewer - {}",
        loaded
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| loaded.path.display().to_string())
    );
    let mut app = App {
        title,
        width: args.width,
        height: args.height,
        scene: loaded.scene,
        fly,
        window: None,
        renderer: None,
        held: HashSet::new(),
        cursor_grabbed: false,
        last_frame: Instant::now(),
        fatal: None,
    };

    let event_loop = EventLoop::new().context("failed to create event loop")?;
    event_loop.set_control_flow(ControlFlow::Wait);
    event_loop.run_app(&mut app).context("event loop failed")?;
    match app.fatal {
        Some(msg) => bail!("{msg}"),
        None => Ok(()),
    }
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

    let map_path = resolve_map(content.as_deref(), &args.map).map_err(|e| anyhow::anyhow!(e))?;
    let loaded = load_map(&map_path)?;
    let triangles = loaded.scene.triangle_count();

    if args.screenshot.is_some() {
        run_screenshot(&args, &loaded, triangles)
    } else {
        run_windowed(&args, loaded)
    }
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

    use engine_render::RenderError;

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

    /// HL2_DIR-gated integration: real map -> scene -> 320x200 headless
    /// render must be non-uniform. Skips (passes) when HL2_DIR is unset
    /// or no GPU adapter exists; never opens a window.
    #[test]
    fn hl2_trainstation_headless_render_is_non_uniform() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let path = resolve_map(Some(&content), "d1_trainstation_01")
            .expect("d1_trainstation_01 resolves under HL2_DIR");
        let bytes = std::fs::read(&path).expect("read trainstation");
        let (scene, stats) =
            engine_world::build_scene_with_stats(&bytes).expect("trainstation builds");
        assert!(stats.triangles > 0, "expected triangles, got {stats:?}");

        let mut renderer = match Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(e) => panic!("headless renderer creation failed: {e}"),
        };
        let (width, height) = (320u32, 200u32);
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
            "320x200 render of d1_trainstation_01 must not be a single flat colour"
        );
    }
}
