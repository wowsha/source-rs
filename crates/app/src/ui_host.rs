//! App-side UI host: menu/console/HUD state wiring, command execution,
//! settings (cvars), log capture and background-map camera placement.
//!
//! Kept in its own module so `main.rs` only needs to route window events,
//! apply [`UiAction`]s and pass the built `DrawList` to the renderer.

use std::collections::VecDeque;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use asset_bsp::BspFile;
use engine_core::scene::{Camera, RenderScene};
use engine_render::{DEFAULT_LIGHTMAP_SCALE, LightingMode};
use engine_ui::console::{
    CommandRegistry, Console, ConsoleEvent, ConsoleKey, LogKind, parse_command_line,
};
use engine_ui::hud::{HudState, draw_hud_with_skin};
use engine_ui::menu::{MenuAction, MenuKey, MenuOption, MenuState, draw_menu_skin};
use engine_ui::vgui::VguiSkin;
use engine_ui::{DrawList, console as ui_console};
use glam::Vec3;
use winit::keyboard::KeyCode;

/// Shipped HL2 menu background maps, cycled in order.
pub const BACKGROUND_MAPS: [&str; 7] = [
    "background01",
    "background02",
    "background03",
    "background04",
    "background05",
    "background06",
    "background07",
];
/// Fallback map if every `backgroundNN` fails to load.
pub const BACKGROUND_FALLBACK_MAP: &str = "d2_coast_01";
/// Seconds each menu background map stays on screen.
pub const BACKGROUND_CYCLE_SECS: f32 = 16.0;

const CAPTURED_LOG_CAP: usize = 512;

/// Exposure presets cycled by the Options screen (`None` = map default).
pub const EXPOSURE_PRESETS: [Option<f32>; 7] = [
    None,
    Some(0.5),
    Some(0.8),
    Some(1.0),
    Some(1.25),
    Some(1.5),
    Some(2.0),
];

/// Runtime-tweakable settings (populated by Options and console cvars; the
/// app syncs them onto the renderer / FX each frame).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Tonemap exposure override; `None` keeps the map's own tonemap.
    pub exposure_override: Option<f32>,
    pub lightmap_scale: f32,
    /// 0 = linear, 1 = gamma, 2 = gamma-lm (see `engine_render::LightingMode`).
    pub lighting_mode: u8,
    pub particles: bool,
    pub sprites: bool,
    /// Master audio gain `0..=1` applied to the mixer output.
    pub volume: f32,
    /// Master audio mute (`snd_mute`).
    pub audio_muted: bool,
    /// First-person viewmodel enabled.
    pub viewmodel: bool,
    /// Crosshair enabled (in addition to gameplay visibility rules).
    pub crosshair: bool,
    /// In-game HUD/crosshair layer enabled.
    pub hud: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            exposure_override: None,
            lightmap_scale: DEFAULT_LIGHTMAP_SCALE,
            lighting_mode: 0,
            particles: true,
            sprites: true,
            volume: 0.8,
            audio_muted: false,
            viewmodel: true,
            crosshair: true,
            hud: true,
        }
    }
}

impl Settings {
    pub fn lighting_mode(&self) -> LightingMode {
        LightingMode::from_code(u32::from(self.lighting_mode)).unwrap_or(LightingMode::Linear)
    }

    /// Serialize settings as a small key=value text config.
    pub fn to_text(self) -> String {
        let exposure = match self.exposure_override {
            Some(v) => format!("{v}"),
            None => "none".to_string(),
        };
        let bool_text = |v: bool| if v { "1" } else { "0" };
        format!(
            "exposure_override={exposure}\nlightmap_scale={}\nlighting_mode={}\nparticles={}\nsprites={}\nvolume={}\naudio_muted={}\nviewmodel={}\ncrosshair={}\nhud={}\n",
            self.lightmap_scale,
            self.lighting_mode,
            bool_text(self.particles),
            bool_text(self.sprites),
            self.volume,
            bool_text(self.audio_muted),
            bool_text(self.viewmodel),
            bool_text(self.crosshair),
            bool_text(self.hud),
        )
    }

    /// Parse settings produced by [`Settings::to_text`]; unknown or invalid
    /// entries keep their defaults.
    pub fn from_text(text: &str) -> Self {
        let mut settings = Settings::default();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let key = key.trim().to_ascii_lowercase();
            let value = value.trim();
            let parse_bool = |v: &str| match v.to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => Some(true),
                "0" | "false" | "off" | "no" => Some(false),
                _ => None,
            };
            match key.as_str() {
                "exposure_override" => {
                    if value.eq_ignore_ascii_case("none") || value.is_empty() {
                        settings.exposure_override = None;
                    } else if let Ok(v) = value.parse::<f32>()
                        && v.is_finite()
                        && v > 0.0
                    {
                        settings.exposure_override = Some(v);
                    }
                }
                "lightmap_scale" => {
                    if let Ok(v) = value.parse::<f32>()
                        && v.is_finite()
                    {
                        settings.lightmap_scale = v.clamp(0.0, 16.0);
                    }
                }
                "lighting_mode" => {
                    if let Ok(v) = value.parse::<u8>() {
                        settings.lighting_mode = v.min(2);
                    }
                }
                "particles" => {
                    if let Some(v) = parse_bool(value) {
                        settings.particles = v;
                    }
                }
                "sprites" => {
                    if let Some(v) = parse_bool(value) {
                        settings.sprites = v;
                    }
                }
                "volume" => {
                    if let Ok(v) = value.parse::<f32>()
                        && v.is_finite()
                    {
                        settings.volume = v.clamp(0.0, 1.0);
                    }
                }
                "audio_muted" => {
                    if let Some(v) = parse_bool(value) {
                        settings.audio_muted = v;
                    }
                }
                "viewmodel" => {
                    if let Some(v) = parse_bool(value) {
                        settings.viewmodel = v;
                    }
                }
                "crosshair" => {
                    if let Some(v) = parse_bool(value) {
                        settings.crosshair = v;
                    }
                }
                "hud" => {
                    if let Some(v) = parse_bool(value) {
                        settings.hud = v;
                    }
                }
                _ => {}
            }
        }
        settings
    }

    /// Default on-disk settings path (`SOURCE_RS_SETTINGS` override, else a
    /// per-user config location).
    pub fn default_path() -> PathBuf {
        if let Some(value) = std::env::var_os("SOURCE_RS_SETTINGS")
            && !value.is_empty()
        {
            return PathBuf::from(value);
        }
        #[cfg(windows)]
        {
            if let Some(appdata) = std::env::var_os("APPDATA")
                && !appdata.is_empty()
            {
                return PathBuf::from(appdata)
                    .join("source-rs")
                    .join("settings.cfg");
            }
        }
        if let Some(home) = std::env::var_os("HOME")
            && !home.is_empty()
        {
            return PathBuf::from(home)
                .join(".config")
                .join("source-rs")
                .join("settings.cfg");
        }
        PathBuf::from("source-rs-settings.cfg")
    }

    pub fn load_from_path(path: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(path).ok()?;
        Some(Self::from_text(&text))
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create settings directory: {e}"))?;
        }
        std::fs::write(path, self.to_text())
            .map_err(|e| format!("failed to write settings {}: {e}", path.display()))
    }
}

fn exposure_preset_index(current: Option<f32>) -> usize {
    match current {
        None => 0,
        Some(v) => EXPOSURE_PRESETS
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(i, p)| p.map(|p| (i, (p - v).abs())))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
            .unwrap_or(0),
    }
}

/// Snapshot of live app state used by `status` / `pos` / `fps` commands.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeInfo {
    pub map: String,
    pub mode: &'static str,
    pub triangles: usize,
    pub eye: [f32; 3],
    pub yaw_deg: f32,
    /// Source convention: positive pitch looks down.
    pub pitch_down_deg: f32,
    pub velocity: [f32; 3],
    pub on_ground: bool,
    pub fps: f32,
}

impl Default for RuntimeInfo {
    fn default() -> Self {
        Self {
            map: String::new(),
            mode: "walk",
            triangles: 0,
            eye: [0.0; 3],
            yaw_deg: 0.0,
            pitch_down_deg: 0.0,
            velocity: [0.0; 3],
            on_ground: false,
            fps: 0.0,
        }
    }
}

/// Side effects the app must carry out after a menu/console action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiAction {
    /// Load a map by name (menu PLAY / map select / console `map`).
    LoadMap(String),
    /// Start a new campaign session from chapter 1.
    NewCampaign,
    /// Continue the saved campaign progress.
    ContinueCampaign,
    /// Start a campaign chapter (0-based chapter ordinal).
    StartChapter(usize),
    /// Exit the process (`quit` / QUIT).
    Quit,
    /// Leave gameplay and return to the main menu (`Quit to Menu`).
    QuitToMenu,
    /// Switch free-fly (noclip) camera mode on (`true`) or off (`false`).
    SetCameraFly(bool),
    /// Restart the audio device and stop active voices (`snd_restart`).
    SndRestart,
    /// Play a soundscript name or wave path once (`play` / `snd_play`).
    PlaySound(String),
    /// Play a voice line / scripted sentence alias (`voice`).
    PlayVoice(String),
    /// Play the next shipped G-Man line (`gman`).
    PlayGman,
}

// ---------------------------------------------------------------------------
// App log capture (tracing tee into the console buffer)
// ---------------------------------------------------------------------------

fn captured_log() -> &'static Mutex<VecDeque<String>> {
    static BUF: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();
    BUF.get_or_init(|| Mutex::new(VecDeque::new()))
}

/// Push one or more log lines into the shared console capture buffer.
pub fn capture_log_line(text: impl Into<String>) {
    let text = text.into();
    let mut buf = captured_log()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        buf.push_back(line.to_string());
        while buf.len() > CAPTURED_LOG_CAP {
            buf.pop_front();
        }
    }
}

/// `std::io::Write` sink that tees to stderr and the console capture buffer;
/// install it with `tracing_subscriber::fmt().with_writer(MakeLogTee)`.
pub struct LogTee;

impl Write for LogTee {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let _ = io::stderr().write_all(buf);
        let text = String::from_utf8_lossy(buf);
        capture_log_line(text.as_ref());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        io::stderr().flush()
    }
}

/// `MakeWriter` factory for [`LogTee`].
#[derive(Clone, Copy, Default)]
pub struct MakeLogTee;

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for MakeLogTee {
    type Writer = LogTee;

    fn make_writer(&'a self) -> Self::Writer {
        LogTee
    }
}

// ---------------------------------------------------------------------------
// Key mappings (winit -> engine-ui)
// ---------------------------------------------------------------------------

/// Physical keys that toggle the developer console (backquote / `~` and F10).
pub fn is_console_toggle_key(code: KeyCode) -> bool {
    matches!(code, KeyCode::Backquote | KeyCode::F10)
}

/// Map a winit key code into a console editor key while the console is open.
/// Printable characters come from the winit `KeyEvent::text` payload.
pub fn console_key_for(code: KeyCode, text: Option<&str>) -> Option<ConsoleKey> {
    match code {
        KeyCode::Backspace => Some(ConsoleKey::Backspace),
        KeyCode::Delete => Some(ConsoleKey::Delete),
        KeyCode::ArrowLeft => Some(ConsoleKey::Left),
        KeyCode::ArrowRight => Some(ConsoleKey::Right),
        KeyCode::Home => Some(ConsoleKey::Home),
        KeyCode::End => Some(ConsoleKey::End),
        KeyCode::ArrowUp => Some(ConsoleKey::Up),
        KeyCode::ArrowDown => Some(ConsoleKey::Down),
        KeyCode::Tab => Some(ConsoleKey::Tab),
        KeyCode::Enter | KeyCode::NumpadEnter => Some(ConsoleKey::Enter),
        KeyCode::PageUp => Some(ConsoleKey::PageUp),
        KeyCode::PageDown => Some(ConsoleKey::PageDown),
        KeyCode::Escape => Some(ConsoleKey::Escape),
        KeyCode::Space => Some(ConsoleKey::Char(' ')),
        _ => {
            if let Some(text) = text {
                let mut chars = text.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    if !ch.is_control() {
                        return Some(ConsoleKey::Char(ch));
                    }
                }
            }
            keycode_fallback_char(code).map(ConsoleKey::Char)
        }
    }
}

/// Fallback printable character for keys when winit supplies no text payload
/// (layout-independent letters/digits/punctuation).
fn keycode_fallback_char(code: KeyCode) -> Option<char> {
    use KeyCode::*;
    Some(match code {
        KeyA => 'a',
        KeyB => 'b',
        KeyC => 'c',
        KeyD => 'd',
        KeyE => 'e',
        KeyF => 'f',
        KeyG => 'g',
        KeyH => 'h',
        KeyI => 'i',
        KeyJ => 'j',
        KeyK => 'k',
        KeyL => 'l',
        KeyM => 'm',
        KeyN => 'n',
        KeyO => 'o',
        KeyP => 'p',
        KeyQ => 'q',
        KeyR => 'r',
        KeyS => 's',
        KeyT => 't',
        KeyU => 'u',
        KeyV => 'v',
        KeyW => 'w',
        KeyX => 'x',
        KeyY => 'y',
        KeyZ => 'z',
        Digit0 => '0',
        Digit1 => '1',
        Digit2 => '2',
        Digit3 => '3',
        Digit4 => '4',
        Digit5 => '5',
        Digit6 => '6',
        Digit7 => '7',
        Digit8 => '8',
        Digit9 => '9',
        Minus => '-',
        Equal => '=',
        BracketLeft => '[',
        BracketRight => ']',
        Backslash => '\\',
        Semicolon => ';',
        Quote => '\'',
        Comma => ',',
        Period => '.',
        Slash => '/',
        _ => return None,
    })
}

/// Map a winit key code into a menu navigation key.
pub fn menu_key_for(code: KeyCode) -> Option<MenuKey> {
    match code {
        KeyCode::ArrowUp => Some(MenuKey::Up),
        KeyCode::ArrowDown => Some(MenuKey::Down),
        KeyCode::ArrowLeft => Some(MenuKey::Left),
        KeyCode::ArrowRight => Some(MenuKey::Right),
        KeyCode::Enter | KeyCode::NumpadEnter | KeyCode::Space => Some(MenuKey::Enter),
        KeyCode::Escape => Some(MenuKey::Escape),
        KeyCode::PageUp => Some(MenuKey::PageUp),
        KeyCode::PageDown => Some(MenuKey::PageDown),
        KeyCode::Home => Some(MenuKey::Home),
        KeyCode::End => Some(MenuKey::End),
        KeyCode::Tab => Some(MenuKey::Tab),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Map discovery + menu background camera
// ---------------------------------------------------------------------------

/// Discover shipped map names under `<content>/hl2/maps/*.bsp` (sorted,
/// `.bsp` suffix stripped). Missing content or unreadable directories yield
/// an empty list.
pub fn discover_maps(content: Option<&Path>) -> Vec<String> {
    let Some(root) = content else {
        return Vec::new();
    };
    let dir = root.join("hl2").join("maps");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        // Skip zero-byte placeholder files (shipped `d2_coast_02.bsp`) so
        // MAP SELECT only lists loadable maps; loading an empty map still
        // surfaces a graceful error via the console/banner path.
        if std::fs::metadata(&path).map(|m| m.len()).unwrap_or(1) == 0 {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if file_name.len() > 4 && file_name[file_name.len() - 4..].eq_ignore_ascii_case(".bsp") {
            names.push(file_name[..file_name.len() - 4].to_string());
        }
    }
    names.sort_by_key(|a| a.to_ascii_lowercase());
    names
}

/// List of menu background maps to cycle through: the shipped
/// `background01..07` files that exist under `<content>/hl2/maps`, or
/// `[d2_coast_01]` when none are present (also used as the final load
/// fallback).
pub fn background_map_candidates(content: Option<&Path>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(root) = content {
        let maps = root.join("hl2").join("maps");
        for name in BACKGROUND_MAPS {
            if maps.join(format!("{name}.bsp")).is_file() {
                out.push(name.to_string());
            }
        }
    }
    if out.is_empty() {
        out.push(BACKGROUND_FALLBACK_MAP.to_string());
    }
    out
}

/// Camera extracted from a background map's entities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackgroundCamera {
    pub eye: Vec3,
    /// Source yaw in degrees (0 = +X, 90 = +Y).
    pub yaw_deg: f32,
    /// Source pitch in degrees, positive looks down.
    pub pitch_down_deg: f32,
    pub fov_y_deg: f32,
}

impl BackgroundCamera {
    /// Camera at `time` seconds: slow sinusoidal pan/pitch drift and a tiny
    /// lateral eye sway around the entity-derived base pose.
    pub fn camera_at(&self, time: f32, aspect: f32) -> Camera {
        let t = if time.is_finite() { time } else { 0.0 };
        let yaw_deg = self.yaw_deg + 5.5 * (t * 0.16).sin();
        let pitch_down_deg = self.pitch_down_deg + 1.1 * (t * 0.11 + 0.8).sin();
        let base_yaw = self.yaw_deg.to_radians();
        let right = Vec3::new(base_yaw.sin(), -base_yaw.cos(), 0.0);
        let eye = self.eye + right * (10.0 * (t * 0.09).sin()) + Vec3::Z * (2.5 * (t * 0.13).sin());
        let yaw = yaw_deg.to_radians();
        let pitch = pitch_down_deg.to_radians();
        let forward = Vec3::new(
            pitch.cos() * yaw.cos(),
            pitch.cos() * yaw.sin(),
            -pitch.sin(),
        );
        Camera {
            eye,
            forward,
            up: Vec3::Z,
            fov_y_deg: self.fov_y_deg,
            aspect: aspect.max(0.0001),
            znear: 1.0,
            zfar: 30000.0,
        }
    }
}

fn scene_bbox_center(scene: &RenderScene) -> Option<Vec3> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::NEG_INFINITY;
    let mut seen = false;
    for chunk in &scene.chunks {
        for pos in &chunk.positions {
            let p = Vec3::from(*pos);
            min = min.min(p);
            max = max.max(p);
            seen = true;
        }
    }
    seen.then_some((min + max) * 0.5)
}

/// Derive the menu background camera from a map's entities:
///
/// 1. `point_viewcontrol` origin aimed at the `info_target` named by its
///    `target` (the camera setup background01..07 ship with);
/// 2. otherwise `info_player_start` origin + 64 units eye height and its
///    `angles`;
/// 3. otherwise the world bounding-box centre at eye height, yaw 0.
pub fn background_camera(scene: &RenderScene, bytes: &[u8], fov_y_deg: f32) -> BackgroundCamera {
    if let Ok(bsp) = BspFile::parse(bytes) {
        if let Ok(entities) = bsp.entities() {
            if let Some(view) = entities
                .iter()
                .find(|e| e.classname() == Some("point_viewcontrol"))
            {
                if let Some(origin) = view.origin() {
                    let eye = Vec3::from(origin);
                    let target = view
                        .get_str("target")
                        .and_then(|name| {
                            entities.iter().find(|e| {
                                e.targetname().is_some_and(|t| t.eq_ignore_ascii_case(name))
                                    && e.classname() == Some("info_target")
                            })
                        })
                        .and_then(|e| e.origin());
                    if let Some(target) = target {
                        let delta = Vec3::from(target) - eye;
                        let horizontal = (delta.x * delta.x + delta.y * delta.y).sqrt();
                        if horizontal > 1e-3 || delta.z.abs() > 1e-3 {
                            let yaw_deg = delta.y.atan2(delta.x).to_degrees();
                            let pitch_down_deg = (-delta.z).atan2(horizontal).to_degrees();
                            return BackgroundCamera {
                                eye,
                                yaw_deg,
                                pitch_down_deg,
                                fov_y_deg,
                            };
                        }
                    }
                    let angles = view.angles().unwrap_or([0.0, 0.0, 0.0]);
                    return BackgroundCamera {
                        eye,
                        yaw_deg: angles[1],
                        pitch_down_deg: angles[0],
                        fov_y_deg,
                    };
                }
            }
            if let Some(start) = entities
                .iter()
                .find(|e| e.classname() == Some("info_player_start"))
            {
                if let Some(origin) = start.origin() {
                    let angles = start.angles().unwrap_or([0.0, 0.0, 0.0]);
                    return BackgroundCamera {
                        eye: Vec3::from(origin) + Vec3::Z * 64.0,
                        yaw_deg: angles[1],
                        pitch_down_deg: angles[0],
                        fov_y_deg,
                    };
                }
            }
        }
    }
    let eye = scene_bbox_center(scene)
        .map(|c| c + Vec3::Z * 64.0)
        .unwrap_or(Vec3::Z * 64.0);
    BackgroundCamera {
        eye,
        yaw_deg: 0.0,
        pitch_down_deg: 0.0,
        fov_y_deg,
    }
}

// ---------------------------------------------------------------------------
// UiHost
// ---------------------------------------------------------------------------

fn on_off(value: bool) -> &'static str {
    if value { "ON" } else { "OFF" }
}

/// Name of a lighting mode code (`0`/`1`/`2`).
pub fn lighting_mode_name(code: u8) -> &'static str {
    match code {
        0 => "linear",
        1 => "gamma",
        2 => "gamma-lm",
        _ => "?",
    }
}

fn parse_bool(arg: &str) -> Option<bool> {
    match arg.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// UI host state owned by the windowed app.
pub struct UiHost {
    pub menu: MenuState,
    pub console: Console,
    pub hud: HudState,
    pub settings: Settings,
    /// God-mode flag readable by gameplay (`god` command).
    pub god: bool,
    /// Free-fly / noclip state (`noclip`/`fly` commands).
    pub noclip: bool,
    pub in_main_menu: bool,
    pub actions: Vec<UiAction>,
    pub status: RuntimeInfo,
    /// Persistent map-load error banner shown over menu/gameplay/HUD.
    pub error_banner: Option<String>,
    /// Content-backed VGUI skin (fallback theme when content is absent).
    pub skin: VguiSkin,
    /// Persist settings changes to [`Settings::default_path`] when true.
    pub persist_settings: bool,
}

impl Default for UiHost {
    fn default() -> Self {
        Self::new(Settings::default())
    }
}

impl UiHost {
    pub fn new(settings: Settings) -> Self {
        let mut host = Self {
            menu: MenuState::new(),
            console: Console::new(CommandRegistry::with_builtin_commands()),
            hud: HudState::new(),
            settings,
            god: false,
            noclip: false,
            in_main_menu: false,
            actions: Vec::new(),
            status: RuntimeInfo::default(),
            error_banner: None,
            skin: VguiSkin::fallback(),
            persist_settings: false,
        };
        let fallback = engine_campaign::fallback_campaign();
        let campaign_entries = crate::campaign::menu_entries_for(&fallback, None);
        host.menu.set_campaign_list(campaign_entries, false);
        host.refresh_menu_options();
        host
    }

    /// Load the shipped VGUI scheme/resources/fonts/textures from `content`
    /// into the host skin (falls back silently when content is absent).
    pub fn load_content_skin(&mut self, content: Option<&Path>) -> crate::ui_skin::SkinLoadReport {
        let (skin, report) = crate::ui_skin::load_skin(content);
        self.skin = skin;
        report
    }

    pub fn set_campaign_list(&mut self, entries: Vec<String>, has_save: bool) {
        self.menu.set_campaign_list(entries, has_save);
    }

    pub fn set_error_banner(&mut self, message: impl Into<String>) {
        self.error_banner = Some(message.into());
    }

    pub fn clear_error_banner(&mut self) {
        self.error_banner = None;
    }

    pub fn set_map_list(&mut self, maps: Vec<String>) {
        self.menu.set_maps(maps);
    }

    pub fn set_map_name(&mut self, name: Option<String>) {
        self.menu.set_map_name(name);
    }

    pub fn set_status(&mut self, status: RuntimeInfo) {
        self.hud.fps = status.fps;
        self.status = status;
    }

    pub fn refresh_menu_options(&mut self) {
        let exposure = match self.settings.exposure_override {
            Some(v) => format!("{v:.2}"),
            None => "map".to_string(),
        };
        let exposure_frac = exposure_preset_index(self.settings.exposure_override) as f32
            / (EXPOSURE_PRESETS.len() - 1) as f32;
        let options = vec![
            MenuOption {
                id: "exposure",
                label: "EXPOSURE",
                value: exposure,
                page: "VIDEO",
                fraction: Some(exposure_frac),
            },
            MenuOption {
                id: "lightmap_scale",
                label: "LIGHTMAP SCALE",
                value: format!("{:.2}", self.settings.lightmap_scale),
                page: "VIDEO",
                fraction: Some((self.settings.lightmap_scale / 16.0).clamp(0.0, 1.0)),
            },
            MenuOption {
                id: "lighting_mode",
                label: "LIGHTING MODE",
                value: lighting_mode_name(self.settings.lighting_mode).to_string(),
                page: "VIDEO",
                fraction: None,
            },
            MenuOption {
                id: "particles",
                label: "PARTICLES",
                value: on_off(self.settings.particles).to_string(),
                page: "EFFECTS",
                fraction: None,
            },
            MenuOption {
                id: "sprites",
                label: "SPRITES",
                value: on_off(self.settings.sprites).to_string(),
                page: "EFFECTS",
                fraction: None,
            },
            MenuOption {
                id: "fps_counter",
                label: "FPS COUNTER",
                value: on_off(self.hud.show_fps).to_string(),
                page: "HUD",
                fraction: None,
            },
            MenuOption {
                id: "hud",
                label: "HUD",
                value: on_off(self.settings.hud).to_string(),
                page: "HUD",
                fraction: None,
            },
            MenuOption {
                id: "crosshair",
                label: "CROSSHAIR",
                value: on_off(self.settings.crosshair).to_string(),
                page: "HUD",
                fraction: None,
            },
            MenuOption {
                id: "viewmodel",
                label: "VIEWMODEL",
                value: on_off(self.settings.viewmodel).to_string(),
                page: "HUD",
                fraction: None,
            },
            MenuOption {
                id: "volume",
                label: "VOLUME",
                value: format!("{:.2}", self.settings.volume),
                page: "AUDIO",
                fraction: Some(self.settings.volume.clamp(0.0, 1.0)),
            },
            MenuOption {
                id: "snd_mute",
                label: "MUTE AUDIO",
                value: on_off(self.settings.audio_muted).to_string(),
                page: "AUDIO",
                fraction: None,
            },
        ];
        self.menu.set_options(options);
    }

    /// Move the shared captured-log lines into the console buffer.
    pub fn drain_captured_logs(&mut self) {
        let lines: Vec<String> = {
            let mut buf = captured_log()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            buf.drain(..).collect()
        };
        for line in lines {
            self.console.push_log(LogKind::Info, line);
        }
    }

    pub fn log_info(&mut self, text: impl Into<String>) {
        self.console.print_info(text);
    }

    pub fn log_error(&mut self, text: impl Into<String>) {
        self.console.print_error(text);
    }

    pub fn open_console(&mut self) {
        self.drain_captured_logs();
        self.console.open();
    }

    pub fn open_pause_menu(&mut self) {
        self.menu.open_pause();
    }

    pub fn blocks_gameplay(&self) -> bool {
        self.menu.active || self.console.open
    }

    // ---- Menu input ------------------------------------------------------

    pub fn handle_menu_action(&mut self, action: MenuAction) {
        match action {
            MenuAction::StartGame => {
                // Main-menu PLAY starts the HL2 campaign from Chapter 1
                // (Point Insertion) so campaign start state (no weapons/HEV
                // HUD) and chapter progression apply. Direct map select /
                // `--map` remain sandbox loads.
                self.error_banner = None;
                self.actions.push(UiAction::NewCampaign);
            }
            MenuAction::NewCampaign => {
                self.error_banner = None;
                self.actions.push(UiAction::NewCampaign);
            }
            MenuAction::ContinueCampaign => {
                self.error_banner = None;
                self.actions.push(UiAction::ContinueCampaign);
            }
            MenuAction::StartChapter(index) => {
                self.error_banner = None;
                self.actions.push(UiAction::StartChapter(index));
            }
            MenuAction::LoadMap(name) => {
                self.error_banner = None;
                self.actions.push(UiAction::LoadMap(name));
            }
            MenuAction::Resume => self.menu.close(),
            MenuAction::QuitToMenu => self.actions.push(UiAction::QuitToMenu),
            MenuAction::Quit => self.actions.push(UiAction::Quit),
            MenuAction::AdjustOption { id, delta } => self.adjust_option(id, delta),
            MenuAction::SetOptionFraction { id, fraction } => {
                self.set_option_fraction(id, fraction)
            }
        }
    }

    pub fn menu_key(&mut self, key: MenuKey) {
        if let Some(action) = self.menu.on_key(key) {
            self.handle_menu_action(action);
        }
    }

    pub fn menu_mouse_move(&mut self, x: f32, y: f32, width: u32, height: u32) {
        self.menu.on_mouse_move(x, y, width, height);
    }

    /// Mouse-wheel scroll while a menu is open.
    pub fn menu_scroll(&mut self, lines: f32) {
        self.menu.on_scroll(lines);
    }

    pub fn menu_click(&mut self, x: f32, y: f32, width: u32, height: u32) {
        if let Some(action) = self.menu.on_click(x, y, width, height) {
            self.handle_menu_action(action);
        }
    }

    pub fn adjust_option(&mut self, id: &'static str, delta: i32) {
        match id {
            "exposure" => {
                let idx = match self.settings.exposure_override {
                    None => 0,
                    Some(v) => EXPOSURE_PRESETS
                        .iter()
                        .enumerate()
                        .skip(1)
                        .filter_map(|(i, p)| p.map(|p| (i, (p - v).abs())))
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|(i, _)| i)
                        .unwrap_or(0),
                };
                let next = (idx as i32 + delta).rem_euclid(EXPOSURE_PRESETS.len() as i32) as usize;
                self.settings.exposure_override = EXPOSURE_PRESETS[next];
            }
            "lightmap_scale" => {
                let v = (self.settings.lightmap_scale + 0.25 * delta as f32).clamp(0.0, 16.0);
                self.settings.lightmap_scale = (v * 100.0).round() / 100.0;
            }
            "lighting_mode" => {
                self.settings.lighting_mode =
                    (i32::from(self.settings.lighting_mode) + delta).rem_euclid(3) as u8;
            }
            "particles" => {
                self.settings.particles = if delta < 0 {
                    false
                } else {
                    !self.settings.particles
                };
            }
            "sprites" => {
                self.settings.sprites = if delta < 0 {
                    false
                } else {
                    !self.settings.sprites
                };
            }
            "fps_counter" => {
                self.hud.show_fps = if delta < 0 { false } else { !self.hud.show_fps };
            }
            "hud" => {
                self.settings.hud = if delta < 0 { false } else { !self.settings.hud };
            }
            "crosshair" => {
                self.settings.crosshair = if delta < 0 {
                    false
                } else {
                    !self.settings.crosshair
                };
            }
            "viewmodel" => {
                self.settings.viewmodel = if delta < 0 {
                    false
                } else {
                    !self.settings.viewmodel
                };
            }
            "volume" => {
                let v = (self.settings.volume + 0.05 * delta as f32).clamp(0.0, 1.0);
                self.settings.volume = (v * 100.0).round() / 100.0;
            }
            "snd_mute" => {
                self.settings.audio_muted = if delta < 0 {
                    false
                } else {
                    !self.settings.audio_muted
                };
            }
            _ => {}
        }
        self.refresh_menu_options();
    }

    /// Set a slider option from a normalized `0..=1` pointer fraction.
    pub fn set_option_fraction(&mut self, id: &'static str, fraction: f32) {
        let fraction = if fraction.is_finite() {
            fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        match id {
            "exposure" => {
                let idx = (fraction * (EXPOSURE_PRESETS.len() - 1) as f32).round() as usize;
                self.settings.exposure_override =
                    EXPOSURE_PRESETS[idx.min(EXPOSURE_PRESETS.len() - 1)];
            }
            "lightmap_scale" => {
                let v = (fraction * 16.0 * 4.0).round() / 4.0;
                self.settings.lightmap_scale = v.clamp(0.0, 16.0);
            }
            "volume" => {
                self.settings.volume = (fraction * 100.0).round() / 100.0;
            }
            other => self.adjust_option(other, if fraction >= 0.5 { 1 } else { -1 }),
        }
        self.refresh_menu_options();
    }

    // ---- Console input ---------------------------------------------------

    pub fn console_key(&mut self, key: ConsoleKey) {
        if let ConsoleEvent::Submit(line) = self.console.handle_key(key) {
            self.execute_command(&line);
        }
    }

    /// Execute one console command line (already submitted/echoed by the
    /// console): updates settings/flags, appends output and queues actions.
    pub fn execute_command(&mut self, line: &str) {
        let Some(cmd) = parse_command_line(line) else {
            return;
        };
        let name = cmd.name.as_str();
        match name {
            "help" => {
                if let Some(extra) = cmd.args.first() {
                    if let Some(spec) = self.console.registry().get(extra).copied() {
                        self.console.print(format!(
                            "{}  {} - {}",
                            spec.name, spec.usage, spec.description
                        ));
                    } else {
                        self.console
                            .print_error(format!("help: unknown command '{extra}'"));
                    }
                } else {
                    let lines = self.console.registry().help_lines();
                    for line in lines {
                        self.console.print(line);
                    }
                }
            }
            "clear" => self.console.clear(),
            "echo" => {
                let text = cmd.raw_args.clone();
                self.console.print(text);
            }
            "quit" => {
                self.console.print("quitting...");
                self.actions.push(UiAction::Quit);
            }
            "map" => {
                if let Some(arg) = cmd.args.first() {
                    self.console.print(format!("loading map {arg}..."));
                    self.actions.push(UiAction::LoadMap(arg.clone()));
                } else {
                    self.console.print_error("usage: map <name>");
                }
            }
            "status" => {
                let s = &self.status;
                let exposure = match self.settings.exposure_override {
                    Some(v) => format!("{v:.2}"),
                    None => "map".to_string(),
                };
                self.console.print(format!(
                    "map: {}",
                    if s.map.is_empty() { "(none)" } else { &s.map }
                ));
                self.console.print(format!(
                    "mode: {}  triangles: {}  fps: {:.1}",
                    s.mode,
                    s.triangles,
                    s.fps.max(0.0)
                ));
                self.console.print(format!(
                    "eye: ({:.1}, {:.1}, {:.1})  yaw: {:.1}  pitch: {:.1}",
                    s.eye[0], s.eye[1], s.eye[2], s.yaw_deg, s.pitch_down_deg
                ));
                self.console.print(format!(
                    "god: {}  noclip: {}",
                    on_off(self.god),
                    on_off(self.noclip)
                ));
                self.console.print(format!(
                    "particles: {}  sprites: {}",
                    on_off(self.settings.particles),
                    on_off(self.settings.sprites)
                ));
                self.console.print(format!(
                    "exposure: {exposure}  lightmap_scale: {:.2}  lighting_mode: {} ({})",
                    self.settings.lightmap_scale,
                    self.settings.lighting_mode,
                    lighting_mode_name(self.settings.lighting_mode)
                ));
                self.console.print(format!(
                    "volume: {:.2}  muted: {}",
                    self.settings.volume,
                    on_off(self.settings.audio_muted)
                ));
            }
            "pos" => {
                let s = &self.status;
                self.console.print(format!(
                    "pos: ({:.2}, {:.2}, {:.2})  yaw: {:.1}  pitch: {:.1}  vel: ({:.1}, {:.1}, {:.1})  on_ground: {}",
                    s.eye[0],
                    s.eye[1],
                    s.eye[2],
                    s.yaw_deg,
                    s.pitch_down_deg,
                    s.velocity[0],
                    s.velocity[1],
                    s.velocity[2],
                    s.on_ground
                ));
            }
            "fps" => match cmd.args.first() {
                None => self
                    .console
                    .print(format!("fps: {:.1}", self.status.fps.max(0.0))),
                Some(arg) => match parse_bool(arg) {
                    Some(v) => {
                        self.hud.show_fps = v;
                        self.console.print(format!("fps counter: {}", on_off(v)));
                        self.refresh_menu_options();
                    }
                    None => self.console.print_error("usage: fps [0|1]"),
                },
            },
            "noclip" | "fly" => {
                let target = match cmd.args.first() {
                    None => !self.noclip,
                    Some(arg) => match parse_bool(arg) {
                        Some(v) => v,
                        None => {
                            self.console.print_error(format!("usage: {name} [0|1]"));
                            return;
                        }
                    },
                };
                self.noclip = target;
                self.console.print(format!("{name}: {}", on_off(target)));
                self.actions.push(UiAction::SetCameraFly(target));
                if target {
                    self.hud.notify(format!("{name} enabled"));
                }
            }
            "god" => {
                let target = match cmd.args.first() {
                    None => !self.god,
                    Some(arg) => match parse_bool(arg) {
                        Some(v) => v,
                        None => {
                            self.console.print_error("usage: god [0|1]");
                            return;
                        }
                    },
                };
                self.god = target;
                self.console.print(format!("godmode: {}", on_off(target)));
                self.hud.notify(format!("godmode {}", on_off(target)));
            }
            "particles" | "sprites" => {
                let current = if name == "particles" {
                    self.settings.particles
                } else {
                    self.settings.sprites
                };
                let value = match cmd.args.first() {
                    None => current,
                    Some(arg) => match parse_bool(arg) {
                        Some(v) => v,
                        None => {
                            self.console.print_error(format!("usage: {name} [0|1]"));
                            return;
                        }
                    },
                };
                if name == "particles" {
                    self.settings.particles = value;
                } else {
                    self.settings.sprites = value;
                }
                self.console.print(format!("{name}: {}", on_off(value)));
                self.refresh_menu_options();
            }
            "exposure" => match cmd.args.first() {
                None => {
                    let cur = match self.settings.exposure_override {
                        Some(v) => format!("{v:.2}"),
                        None => "map (no override)".to_string(),
                    };
                    self.console.print(format!("exposure: {cur}"));
                }
                Some(arg)
                    if matches!(
                        arg.to_ascii_lowercase().as_str(),
                        "map" | "auto" | "default" | "reset"
                    ) =>
                {
                    self.settings.exposure_override = None;
                    self.console.print("exposure: map (override cleared)");
                    self.refresh_menu_options();
                }
                Some(arg) => match arg.parse::<f32>() {
                    Ok(v) if v.is_finite() && v > 0.0 => {
                        self.settings.exposure_override = Some(v);
                        self.console.print(format!("exposure: {v:.2}"));
                        self.refresh_menu_options();
                    }
                    _ => self
                        .console
                        .print_error("exposure: expected a positive number or 'map'"),
                },
            },
            "lightmap_scale" => match cmd.args.first() {
                None => self.console.print(format!(
                    "lightmap_scale: {:.2}",
                    self.settings.lightmap_scale
                )),
                Some(arg) => match arg.parse::<f32>() {
                    Ok(v) if v.is_finite() => {
                        let v = v.clamp(0.0, 16.0);
                        self.settings.lightmap_scale = v;
                        self.console.print(format!("lightmap_scale: {v:.2}"));
                        self.refresh_menu_options();
                    }
                    _ => self
                        .console
                        .print_error("lightmap_scale: expected a number"),
                },
            },
            "lighting_mode" => match cmd.args.first() {
                None => self.console.print(format!(
                    "lighting_mode: {} ({})",
                    self.settings.lighting_mode,
                    lighting_mode_name(self.settings.lighting_mode)
                )),
                Some(arg) => {
                    let code = match arg.to_ascii_lowercase().as_str() {
                        "0" | "linear" => Some(0u8),
                        "1" | "gamma" | "gamma-space" | "gammaspace" => Some(1),
                        "2" | "gamma-lm" | "gammalightmap" | "gamma-lightmap" => Some(2),
                        _ => None,
                    };
                    match code {
                        Some(code) => {
                            self.settings.lighting_mode = code;
                            self.console.print(format!(
                                "lighting_mode: {code} ({})",
                                lighting_mode_name(code)
                            ));
                            self.refresh_menu_options();
                        }
                        None => self
                            .console
                            .print_error("lighting_mode: expected 0|1|2 or linear|gamma|gamma-lm"),
                    }
                }
            },
            "volume" => match cmd.args.first() {
                None => self.console.print(format!(
                    "volume: {:.2}  muted: {}",
                    self.settings.volume,
                    on_off(self.settings.audio_muted)
                )),
                Some(arg) => match arg.parse::<f32>() {
                    Ok(v) if v.is_finite() => {
                        let v = v.clamp(0.0, 1.0);
                        self.settings.volume = v;
                        self.console.print(format!("volume: {v:.2}"));
                    }
                    _ => self.console.print_error("volume: expected 0..1"),
                },
            },
            "snd_mute" | "mute" => {
                let target = match cmd.args.first() {
                    None => !self.settings.audio_muted,
                    Some(arg) => match parse_bool(arg) {
                        Some(v) => v,
                        None => {
                            self.console.print_error(format!("usage: {name} [0|1]"));
                            return;
                        }
                    },
                };
                self.settings.audio_muted = target;
                self.console.print(format!("snd_mute: {}", on_off(target)));
            }
            "snd_restart" => {
                self.console.print("snd_restart: restarting audio");
                self.actions.push(UiAction::SndRestart);
            }
            "play" | "snd_play" => {
                let arg = cmd.raw_args.trim();
                if arg.is_empty() {
                    self.console.print_error(format!("usage: {name} <sound>"));
                } else {
                    self.console.print(format!("play: {arg}"));
                    self.actions.push(UiAction::PlaySound(arg.to_string()));
                }
            }
            "voice" | "vo" => {
                let arg = cmd.raw_args.trim();
                if arg.is_empty() {
                    self.console.print_error("usage: voice <name>");
                } else {
                    self.console.print(format!("voice: {arg}"));
                    self.actions.push(UiAction::PlayVoice(arg.to_string()));
                }
            }
            "gman" => {
                self.console.print("gman: playing next G-Man line");
                self.actions.push(UiAction::PlayGman);
            }
            other => self
                .console
                .print_error(format!("unknown command: {other} (try 'help')")),
        }
    }

    /// Build this frame's UI draw list: menu (with its own darkening
    /// backdrop) or gameplay HUD, then the console on top when open.
    pub fn draw(&self, width: u32, height: u32, hud_visible: bool) -> DrawList {
        let mut draw = DrawList::new();
        if self.menu.active {
            draw_menu_skin(&self.menu, &self.skin, &mut draw, width, height);
        } else if hud_visible && self.settings.hud {
            draw_hud_with_skin(&self.hud, &self.skin, &mut draw, width, height);
        }
        if self.console.open {
            ui_console::draw_console_skin(&self.console, &self.skin, &mut draw, width, height);
        }
        if let Some(error) = &self.error_banner {
            draw_error_banner_skin(&mut draw, &self.skin, width, height, error);
        }
        draw
    }
}

/// Draw the persistent map-load error banner near the top of the viewport
/// with the fallback skin.
#[allow(dead_code)]
pub fn draw_error_banner(draw: &mut DrawList, width: u32, height: u32, error: &str) {
    static SKIN: std::sync::OnceLock<VguiSkin> = std::sync::OnceLock::new();
    let skin = SKIN.get_or_init(VguiSkin::fallback);
    draw_error_banner_skin(draw, skin, width, height, error);
}

/// Draw the persistent map-load error banner with a VGUI skin.
pub fn draw_error_banner_skin(
    draw: &mut DrawList,
    skin: &VguiSkin,
    width: u32,
    height: u32,
    error: &str,
) {
    if width == 0 || height == 0 || error.trim().is_empty() {
        return;
    }
    let scale = engine_ui::ui_scale(height);
    let s = scale as f32;
    let w = width as f32;
    let h = height as f32;
    let panel = engine_ui::Rect::new(w * 0.10, h * 0.055, w * 0.80, 26.0 * s);
    draw.rect(panel, engine_ui::Color::rgba8(86, 14, 14, 235));
    draw.rect_outline(panel, (s * 0.5).max(1.0), engine_ui::theme::ERROR);
    draw.rect(
        engine_ui::Rect::new(panel.x, panel.y, 4.0 * s, panel.h),
        skin.accent(),
    );
    let text = format!("MAP LOAD ERROR - {}", error.replace('\n', " "));
    let font = skin.font("UiBold", height);
    let text_y = panel.y + (panel.h - font.line_height) * 0.5;
    skin.font("UiBold", height).draw_clipped(
        draw,
        panel.x + 10.0 * s,
        text_y,
        &text,
        engine_ui::theme::TEXT,
        panel.w - 20.0 * s,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ui::menu::MenuScreen;
    use std::path::PathBuf;

    fn host_with_maps() -> UiHost {
        let mut host = UiHost::default();
        host.set_map_list(vec![
            "background01".to_string(),
            "d1_trainstation_01".to_string(),
            "d2_coast_01".to_string(),
        ]);
        host
    }

    fn submitted(host: &mut UiHost, line: &str) {
        for ch in line.chars() {
            host.console_key(ConsoleKey::Char(ch));
        }
        host.console_key(ConsoleKey::Enter);
    }

    fn last_log(host: &UiHost) -> &str {
        host.console
            .log_lines()
            .last()
            .map(|l| l.text.as_str())
            .unwrap_or("")
    }

    #[test]
    fn cli_accepts_menu_default_and_keeps_map_flag() {
        use clap::Parser;
        let default_args = crate::Args::try_parse_from(["source-rs"]).expect("no args parses");
        assert!(default_args.map.is_none());
        assert!(!default_args.menu);
        let map_args =
            crate::Args::try_parse_from(["source-rs", "--map", "d1_trainstation_01"]).unwrap();
        assert_eq!(map_args.map.as_deref(), Some("d1_trainstation_01"));
        let menu_args = crate::Args::try_parse_from(["source-rs", "--menu"]).unwrap();
        assert!(menu_args.menu);
        assert!(menu_args.map.is_none());
    }

    #[test]
    fn console_commands_affect_settings_and_queue_actions() {
        let mut host = host_with_maps();
        // god toggles and notifies the HUD.
        submitted(&mut host, "god");
        assert!(host.god);
        assert!(last_log(&host).contains("ON"));
        submitted(&mut host, "god 0");
        assert!(!host.god);

        // renderer cvars.
        submitted(&mut host, "particles 0");
        assert!(!host.settings.particles);
        submitted(&mut host, "sprites off");
        assert!(!host.settings.sprites);
        submitted(&mut host, "exposure 1.5");
        assert_eq!(host.settings.exposure_override, Some(1.5));
        submitted(&mut host, "exposure map");
        assert_eq!(host.settings.exposure_override, None);
        submitted(&mut host, "lightmap_scale 2");
        assert_eq!(host.settings.lightmap_scale, 2.0);
        submitted(&mut host, "lighting_mode gamma");
        assert_eq!(host.settings.lighting_mode, 1);
        assert_eq!(host.settings.lighting_mode(), LightingMode::GammaSpace);
        submitted(&mut host, "lighting_mode 9");
        assert_eq!(host.settings.lighting_mode, 1, "invalid value leaves it");
        assert!(last_log(&host).contains("lighting_mode"));
        submitted(&mut host, "volume 0.5");
        assert_eq!(host.settings.volume, 0.5);
        submitted(&mut host, "fps 1");
        assert!(host.hud.show_fps);
        assert!(
            host.menu
                .options
                .iter()
                .any(|o| o.id == "sprites" && o.value == "OFF")
        );

        // noclip emits a fly action.
        host.actions.clear();
        submitted(&mut host, "noclip");
        assert!(host.noclip);
        assert_eq!(host.actions, vec![UiAction::SetCameraFly(true)]);
        submitted(&mut host, "fly 0");
        assert!(!host.noclip);
        assert_eq!(
            host.actions,
            vec![UiAction::SetCameraFly(true), UiAction::SetCameraFly(false)]
        );

        // map/quit queue actions.
        host.actions.clear();
        submitted(&mut host, "map d1_trainstation_01");
        assert_eq!(
            host.actions,
            vec![UiAction::LoadMap("d1_trainstation_01".to_string())]
        );
        submitted(&mut host, "map");
        assert!(last_log(&host).contains("usage"));
        submitted(&mut host, "quit");
        assert_eq!(host.actions.last(), Some(&UiAction::Quit));

        // Unknown command reports an error.
        submitted(&mut host, "bogus");
        assert!(last_log(&host).contains("unknown command"));
        assert_eq!(
            host.console.log_lines().last().map(|l| l.kind),
            Some(LogKind::Error)
        );
    }

    #[test]
    fn help_echo_status_pos_and_clear_behave() {
        let mut host = host_with_maps();
        host.set_status(RuntimeInfo {
            map: "d1_trainstation_01".to_string(),
            mode: "walk",
            triangles: 1234,
            eye: [1.0, 2.0, 3.0],
            yaw_deg: 45.0,
            pitch_down_deg: -5.0,
            fps: 60.0,
            ..Default::default()
        });
        submitted(&mut host, "echo hello there");
        assert_eq!(last_log(&host), "hello there");
        submitted(&mut host, "help map");
        assert!(last_log(&host).contains("map <name>"));
        submitted(&mut host, "help");
        assert!(
            host.console
                .log_lines()
                .any(|l| l.text.starts_with("quit "))
        );
        submitted(&mut host, "status");
        assert!(
            host.console
                .log_lines()
                .any(|l| l.text.contains("d1_trainstation_01"))
        );
        assert!(
            host.console
                .log_lines()
                .any(|l| l.text.contains("triangles: 1234"))
        );
        submitted(&mut host, "pos");
        assert!(last_log(&host).contains("(1.00, 2.00, 3.00)"));
        submitted(&mut host, "fps");
        assert_eq!(last_log(&host), "fps: 60.0");
        submitted(&mut host, "bogus");
        submitted(&mut host, "clear");
        assert_eq!(host.console.log_len(), 0);
    }

    #[test]
    fn menu_play_maps_options_and_pause_flow() {
        let mut host = host_with_maps();
        host.menu.open_main();
        host.in_main_menu = true;
        // PLAY starts the HL2 campaign (Chapter 1 / Point Insertion).
        host.menu_key(MenuKey::Enter);
        assert_eq!(host.actions, vec![UiAction::NewCampaign]);
        // Campaign screen: NEW GAME/Continue/chapter actions.
        host.actions.clear();
        host.menu.open_main();
        host.menu_key(MenuKey::Down); // CAMPAIGN
        host.menu_key(MenuKey::Enter);
        assert_eq!(host.menu.screen, MenuScreen::Campaign);
        host.menu.set_campaign_list(
            crate::campaign::menu_entries_for(&engine_campaign::fallback_campaign(), None),
            false,
        );
        host.menu.campaign_selected = 0;
        host.menu_key(MenuKey::Enter);
        assert_eq!(host.actions.last(), Some(&UiAction::NewCampaign));
        host.menu.campaign_selected = 2;
        host.menu_key(MenuKey::Enter);
        assert_eq!(host.actions.last(), Some(&UiAction::StartChapter(0)));
        // Map select chooses another shipped map.
        host.actions.clear();
        host.menu.open_main();
        host.menu.main_selected = 0;
        host.menu_key(MenuKey::Down); // CAMPAIGN
        host.menu_key(MenuKey::Down); // MAP SELECT
        host.menu_key(MenuKey::Enter);
        assert_eq!(host.menu.screen, MenuScreen::Maps);
        host.menu_key(MenuKey::Down); // d1_trainstation_01
        host.menu_key(MenuKey::Enter);
        assert_eq!(
            host.actions,
            vec![UiAction::LoadMap("d1_trainstation_01".to_string())]
        );
        // Options adjust real settings via left/right.
        host.actions.clear();
        host.menu.open_main();
        host.menu.main_selected = 3;
        host.menu_key(MenuKey::Enter);
        assert_eq!(host.menu.screen, MenuScreen::Options);
        host.menu_key(MenuKey::Right); // exposure: map -> 0.50
        assert_eq!(host.settings.exposure_override, Some(0.5));
        host.menu_key(MenuKey::Right); // 0.80
        assert_eq!(host.settings.exposure_override, Some(0.8));
        host.menu_key(MenuKey::Left); // 0.50
        assert_eq!(host.settings.exposure_override, Some(0.5));
        host.menu_key(MenuKey::Down); // lightmap scale
        let before = host.settings.lightmap_scale;
        host.menu_key(MenuKey::Right);
        assert_eq!(host.settings.lightmap_scale, before + 0.25);
        host.menu_key(MenuKey::Down); // lighting mode
        host.menu_key(MenuKey::Right);
        assert_eq!(host.settings.lighting_mode, 1);
        host.menu_key(MenuKey::Down); // particles toggle
        host.menu_key(MenuKey::Enter);
        assert!(!host.settings.particles);
        assert_eq!(
            host.menu
                .options
                .iter()
                .find(|o| o.id == "particles")
                .unwrap()
                .value,
            "OFF"
        );
        // Pause menu: Esc resumes, Quit to Menu returns action.
        host.menu.open_pause();
        host.menu_key(MenuKey::Escape);
        assert!(!host.menu.active);
        host.menu.open_pause();
        host.menu_key(MenuKey::Down); // OPTIONS
        host.menu_key(MenuKey::Down); // QUIT TO MENU
        host.menu_key(MenuKey::Enter);
        assert_eq!(host.actions.last(), Some(&UiAction::QuitToMenu));
        host.menu.open_pause();
        host.menu.pause_selected = 3;
        host.menu_key(MenuKey::Enter);
        assert_eq!(host.actions.last(), Some(&UiAction::Quit));
    }

    #[test]
    fn menu_mouse_click_and_draw_lists() {
        let mut host = host_with_maps();
        host.menu.open_main();
        let layout = host.menu.layout(1280, 720);
        let play = layout.items[0].rect;
        host.menu_mouse_move(play.x + 2.0, play.y + 2.0, 1280, 720);
        host.menu_click(play.x + 2.0, play.y + 2.0, 1280, 720);
        assert_eq!(host.actions, vec![UiAction::NewCampaign]);
        // Main-menu draw includes menu, gameplay HUD does not.
        let menu_draw = host.draw(1280, 720, true);
        assert!(menu_draw.vertex_count() > 100);
        host.menu.close();
        let hud_draw = host.draw(1280, 720, true);
        assert!(hud_draw.vertex_count() > 100);
        // Console overlays on top and adds vertices.
        host.open_console();
        let console_draw = host.draw(1280, 720, true);
        assert!(console_draw.vertex_count() > hud_draw.vertex_count());
        assert!(host.blocks_gameplay());
        // Map-load error banner draws on top and can be cleared.
        host.set_error_banner("failed to load map `x`: missing");
        let error_draw = host.draw(1280, 720, true);
        assert!(error_draw.vertex_count() > console_draw.vertex_count());
        host.clear_error_banner();
        assert!(host.error_banner.is_none());
    }

    #[test]
    fn console_input_routes_escape_and_submit_events() {
        let mut host = UiHost::default();
        host.open_console();
        for ch in "god".chars() {
            host.console_key(ConsoleKey::Char(ch));
        }
        host.console_key(ConsoleKey::Enter);
        assert!(host.god);
        host.console_key(ConsoleKey::Escape);
        assert!(!host.console.open);
        // Keycode mapping helpers.
        assert!(is_console_toggle_key(KeyCode::Backquote));
        assert!(is_console_toggle_key(KeyCode::F10));
        assert!(!is_console_toggle_key(KeyCode::KeyA));
        assert_eq!(
            console_key_for(KeyCode::Backspace, None),
            Some(ConsoleKey::Backspace)
        );
        assert_eq!(
            console_key_for(KeyCode::KeyA, Some("a")),
            Some(ConsoleKey::Char('a'))
        );
        assert_eq!(
            console_key_for(KeyCode::ArrowUp, None),
            Some(ConsoleKey::Up)
        );
        assert_eq!(
            console_key_for(KeyCode::Escape, None),
            Some(ConsoleKey::Escape)
        );
        assert_eq!(
            console_key_for(KeyCode::KeyM, None),
            Some(ConsoleKey::Char('m'))
        );
        assert_eq!(menu_key_for(KeyCode::ArrowDown), Some(MenuKey::Down));
        assert_eq!(menu_key_for(KeyCode::Escape), Some(MenuKey::Escape));
        assert_eq!(menu_key_for(KeyCode::Enter), Some(MenuKey::Enter));
    }

    #[test]
    fn captured_log_lines_drain_into_console() {
        let mut host = UiHost::default();
        capture_log_line("captured line A\ncaptured line B");
        host.open_console();
        assert!(
            host.console
                .log_lines()
                .any(|l| l.text == "captured line A" && l.kind == LogKind::Info)
        );
        assert!(
            host.console
                .log_lines()
                .any(|l| l.text == "captured line B")
        );
    }

    #[test]
    fn discover_maps_lists_bsp_files_sorted() {
        let dir = std::env::temp_dir().join(format!(
            "source-rs-ui-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let maps_dir = dir.join("hl2").join("maps");
        std::fs::create_dir_all(&maps_dir).unwrap();
        for name in ["z_map.bsp", "a_map.bsp", "notes.txt", "B_map.BSP"] {
            std::fs::write(maps_dir.join(name), b"VBSP").unwrap();
        }
        // Zero-byte placeholder maps are skipped by map select.
        std::fs::write(maps_dir.join("empty_placeholder.bsp"), b"").unwrap();
        let maps = discover_maps(Some(&dir));
        assert_eq!(
            maps,
            vec![
                "a_map".to_string(),
                "B_map".to_string(),
                "z_map".to_string()
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
        assert!(discover_maps(None).is_empty());
        // Missing background maps fall back to d2_coast_01.
        let empty_dir = std::env::temp_dir().join(format!(
            "source-rs-ui-bg-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        assert_eq!(
            background_map_candidates(Some(&empty_dir)),
            vec![BACKGROUND_FALLBACK_MAP.to_string()]
        );
        assert_eq!(
            background_map_candidates(None),
            vec![BACKGROUND_FALLBACK_MAP.to_string()]
        );
    }

    #[test]
    fn background_camera_defaults_and_drifts() {
        let camera = BackgroundCamera {
            eye: Vec3::new(10.0, 20.0, 30.0),
            yaw_deg: 30.0,
            pitch_down_deg: 10.0,
            fov_y_deg: 90.0,
        };
        let c0 = camera.camera_at(0.0, 16.0 / 9.0);
        assert!((c0.eye - camera.eye).length() < 1e-4);
        assert!(c0.forward.z < 0.0, "positive Source pitch looks down");
        assert_eq!(c0.up, Vec3::Z);
        let c1 = camera.camera_at(5.0, 16.0 / 9.0);
        assert!(
            (c1.forward - c0.forward).length() > 1e-3,
            "camera drifts over time"
        );
        assert!((c1.eye - camera.eye).length() > 1e-3, "eye sways over time");
        assert!(c1.eye.distance(camera.eye) < 25.0);
        // Empty scene + invalid bytes still yields a valid fallback camera.
        let fallback = background_camera(&RenderScene::default(), &[], 90.0);
        assert_eq!(fallback.eye, Vec3::new(0.0, 0.0, 64.0));
        assert_eq!(fallback.yaw_deg, 0.0);
    }

    #[test]
    fn hl2_background01_camera_comes_from_point_viewcontrol() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let path = PathBuf::from(hl2_dir).join("hl2/maps/background01.bsp");
        let Ok(bytes) = std::fs::read(&path) else {
            println!("SKIP: background01.bsp not found");
            return;
        };
        let cam = background_camera(&RenderScene::default(), &bytes, 90.0);
        // background01: point_viewcontrol at (-2856, -1656, 64) targeting
        // info_target (-2744, -1688, 96) -> yaw ~ -16, target above eye so
        // Source pitch-down ~ -15.4.
        assert!((cam.eye.x + 2856.0).abs() < 1.0, "eye {:?}", cam.eye);
        assert!((cam.eye.y + 1656.0).abs() < 1.0, "eye {:?}", cam.eye);
        assert!((cam.eye.z - 64.0).abs() < 1.0, "eye {:?}", cam.eye);
        assert!(
            cam.yaw_deg < -10.0 && cam.yaw_deg > -25.0,
            "yaw {}",
            cam.yaw_deg
        );
        assert!(
            cam.pitch_down_deg > -30.0 && cam.pitch_down_deg < -5.0,
            "pitch {}",
            cam.pitch_down_deg
        );
    }

    #[test]
    fn settings_roundtrip_and_slider_options_apply_live() {
        let settings = Settings {
            exposure_override: Some(1.25),
            lightmap_scale: 2.5,
            lighting_mode: 2,
            particles: false,
            sprites: false,
            volume: 0.35,
            audio_muted: true,
            viewmodel: false,
            crosshair: false,
            hud: false,
        };
        let text = settings.to_text();
        assert_eq!(Settings::from_text(&text), settings);
        let parsed = Settings::from_text(
            "exposure_override=none\nunknown=x\nvolume=5\nlightmap_scale=nan\ncrosshair=0\n",
        );
        assert_eq!(parsed.exposure_override, None);
        assert_eq!(parsed.volume, 1.0);
        assert_eq!(parsed.lightmap_scale, Settings::default().lightmap_scale);
        assert!(!parsed.crosshair);
        assert!(parsed.hud);

        // Temp file persistence roundtrip.
        let path = std::env::temp_dir().join(format!(
            "source-rs-settings-test-{}-{}.cfg",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        settings.save_to_path(&path).unwrap();
        assert_eq!(Settings::load_from_path(&path), Some(settings));
        let _ = std::fs::remove_file(&path);

        let mut host = UiHost::default();
        host.refresh_menu_options();
        // Pages and fractions are exposed for the VGUI tabs/sliders.
        let ids: Vec<&str> = host.menu.options.iter().map(|o| o.id).collect();
        assert_eq!(
            &ids[..6],
            &[
                "exposure",
                "lightmap_scale",
                "lighting_mode",
                "particles",
                "sprites",
                "fps_counter"
            ]
        );
        for expected in ["hud", "crosshair", "viewmodel", "volume", "snd_mute"] {
            assert!(ids.contains(&expected), "missing option {expected}");
        }
        assert!(
            host.menu
                .options
                .iter()
                .any(|o| o.id == "volume" && o.page == "AUDIO" && o.fraction.is_some())
        );
        assert!(
            host.menu
                .options
                .iter()
                .any(|o| o.id == "exposure" && o.page == "VIDEO" && o.fraction.is_some())
        );
        // Slider fraction actions update settings.
        host.set_option_fraction("volume", 0.25);
        assert!((host.settings.volume - 0.25).abs() < 1e-4);
        host.set_option_fraction("exposure", 0.5);
        assert_eq!(host.settings.exposure_override, Some(1.0));
        host.set_option_fraction("lightmap_scale", 0.25);
        assert!((host.settings.lightmap_scale - 4.0).abs() < 1e-4);
        // New toggle options work through AdjustOption and menu actions.
        let menu = &mut host.menu;
        menu.open_main();
        menu.screen = MenuScreen::Options;
        let idx = menu.options.iter().position(|o| o.id == "hud").unwrap();
        menu.option_selected = idx;
        let action = menu.on_key(MenuKey::Enter).unwrap();
        host.handle_menu_action(action);
        assert!(!host.settings.hud);
        assert_eq!(
            host.menu
                .options
                .iter()
                .find(|o| o.id == "hud")
                .unwrap()
                .value,
            "OFF"
        );
        host.adjust_option("viewmodel", 1);
        assert!(!host.settings.viewmodel);
        host.adjust_option("crosshair", 1);
        assert!(!host.settings.crosshair);
        host.adjust_option("snd_mute", 1);
        assert!(host.settings.audio_muted);
        host.adjust_option("volume", -1);
        assert!((host.settings.volume - 0.20).abs() < 1e-4);
        // Setting HUD off hides the gameplay HUD when no menu is open.
        host.menu.close();
        let draw_off = host.draw(1280, 720, true);
        host.settings.hud = true;
        host.menu.active = false;
        host.hud.crosshair = false;
        let draw_on = host.draw(1280, 720, true);
        assert!(draw_on.vertex_count() > draw_off.vertex_count() || draw_off.vertex_count() == 0);
    }

    #[test]
    fn content_skin_falls_back_without_content() {
        let mut host = UiHost::default();
        let report = host.load_content_skin(None);
        assert!(!report.content_opened);
        assert!(!host.skin.has_texture("vgui/screens/vgui_bg"));
        assert!(host.skin.has_texture("ui/panel"));
        host.menu.open_main();
        let draw = host.draw(1280, 720, false);
        assert!(draw.vertex_count() > 100);
        assert!(draw.textures.iter().any(|t| t.id != 0));
    }
}
