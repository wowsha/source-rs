//! Background/staged map loading for the windowed app.
//!
//! [`load_map_with_entities_progress`] in `main.rs` reports coarse phase
//! progress through [`LoadProgress`]. [`spawn_map_load`] and
//! [`spawn_menu_background_load`] run that work on a worker thread and stream
//! progress over a channel into an [`ActiveLoad`], which owns the
//! [`engine_ui::LoadingState`] rendered by the window loop. The UI thread can
//! therefore keep drawing/animation frames while a destination map (or the
//! startup map / menu background) is loading, and it installs the finished
//! [`LoadedMap`] only when the worker reports completion.
//!
//! No renderer is required: headless app tests drive [`ActiveLoad::poll`]
//! directly and key off the returned [`LoadCompletion`].

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use engine_ui::LoadingState;

use crate::LoadedMap;
use engine_combat::CombatCarry;

/// Coarse load stages reported by `load_map_with_entities_progress`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadStage {
    Read,
    Geometry,
    Collision,
    StaticProps,
    MapDetails,
    CollisionGrid,
    Cubemaps,
    Materials,
    Environment,
    Lights,
    Sky,
    Effects,
    Gameplay,
    Physics,
    Vehicles,
    Lighting,
    Done,
}

impl LoadStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Read => "reading map",
            Self::Geometry => "building geometry",
            Self::Collision => "building collision",
            Self::StaticProps => "spawning static props",
            Self::MapDetails => "spawning map details",
            Self::CollisionGrid => "finalizing collision grid",
            Self::Cubemaps => "loading cubemaps",
            Self::Materials => "wiring materials",
            Self::Environment => "wiring environment",
            Self::Lights => "computing world lights",
            Self::Sky => "resolving sky",
            Self::Effects => "loading effects",
            Self::Gameplay => "initializing gameplay",
            Self::Physics => "building physics world",
            Self::Vehicles => "spawning vehicles",
            Self::Lighting => "preparing lighting",
            Self::Done => "finishing",
        }
    }
}

/// One progress sample: a coarse stage with a monotonically increasing
/// fraction in `0..=1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoadProgress {
    pub stage: LoadStage,
    pub fraction: f32,
}

impl LoadProgress {
    pub fn new(stage: LoadStage, fraction: f32) -> Self {
        Self {
            stage,
            fraction: fraction.clamp(0.0, 1.0),
        }
    }
}

/// Fully-specified flags for loading one map. Captured by the worker thread
/// so settings changed in the menu cannot race a load in progress.
#[derive(Debug, Clone)]
pub struct MapLoadFlags {
    pub content: Option<PathBuf>,
    pub no_textures: bool,
    pub no_sky: bool,
    pub no_fog: bool,
    pub no_particles: bool,
    pub no_sprites: bool,
    pub detailed_stats: bool,
    pub enable_cull: bool,
}

impl MapLoadFlags {
    fn request(
        &self,
        path: PathBuf,
        label: String,
        no_entities: bool,
        skip_intro: bool,
    ) -> MapLoadRequest {
        MapLoadRequest {
            path,
            label,
            flags: self.clone(),
            no_entities,
            skip_intro,
        }
    }
}

/// One concrete map load request handed to a worker thread.
#[derive(Debug, Clone)]
pub struct MapLoadRequest {
    pub path: PathBuf,
    pub label: String,
    pub flags: MapLoadFlags,
    pub no_entities: bool,
    pub skip_intro: bool,
}

impl MapLoadRequest {
    pub fn new(path: PathBuf, label: String, flags: MapLoadFlags) -> Self {
        Self {
            path,
            label,
            flags,
            no_entities: false,
            skip_intro: false,
        }
    }

    pub fn with_no_entities(mut self, no_entities: bool) -> Self {
        self.no_entities = no_entities;
        self
    }

    pub fn with_skip_intro(mut self, skip_intro: bool) -> Self {
        self.skip_intro = skip_intro;
        self
    }

    pub fn load(&self, progress: &mut dyn FnMut(LoadProgress)) -> Result<LoadedMap, String> {
        let flags = &self.flags;
        crate::load_map_with_entities_progress(
            &self.path,
            flags.content.as_deref(),
            flags.no_textures,
            flags.no_sky,
            flags.no_fog,
            flags.no_particles,
            flags.no_sprites,
            flags.detailed_stats,
            flags.enable_cull,
            self.no_entities,
            self.skip_intro,
            progress,
        )
        .map_err(|e| format!("failed to load map `{}`: {e:#}", self.label))
    }
}

/// Result of a successful single-map load.
pub struct MapLoadResult {
    pub label: String,
    pub loaded: LoadedMap,
}

/// Result of a successful menu-background load (with the resolved cycling
/// list + index for [`crate::MenuBackground`]).
pub struct BackgroundLoadResult {
    pub name: String,
    pub loaded: LoadedMap,
    pub names: Vec<String>,
    pub cycle_index: usize,
}

/// Terminal result delivered by a worker thread.
pub enum LoadCompletion {
    Map(Result<MapLoadResult, String>),
    Background(Result<BackgroundLoadResult, String>),
}

impl LoadCompletion {
    pub fn error_message(&self) -> Option<&str> {
        match self {
            Self::Map(Err(e)) | Self::Background(Err(e)) => Some(e.as_str()),
            Self::Map(Ok(_)) | Self::Background(Ok(_)) => None,
        }
    }
}

enum LoadMessage {
    Progress(LoadProgress),
    Target { label: String, restart: bool },
    Finished(Box<LoadCompletion>),
}

/// What the app should do once an [`ActiveLoad`] completes. Kept in the app
/// layer (not the worker) so worker failures always return to the same state
/// machine that started the load.
#[derive(Debug, Clone)]
pub enum LoadKind {
    StartupGame {
        campaign_start_chapter: Option<usize>,
        fly: bool,
        position: Option<[f32; 3]>,
        angles: Option<[f32; 2]>,
    },
    StartupMenu,
    RuntimeMap {
        campaign_start: bool,
    },
    ChangeLevel {
        map: String,
        landmark: String,
        carry: CombatCarry,
        old_yaw: f32,
        old_pitch: f32,
        from_label: String,
    },
    MenuBackground {
        enter_menu: bool,
    },
}

/// One in-flight map load: UI overlay state + channel receiver + app intent.
pub struct ActiveLoad {
    pub state: LoadingState,
    pub kind: LoadKind,
    /// False for periodic menu-background cycling: the worker still loads
    /// asynchronously and swaps when done, but the menu keeps drawing without
    /// the loading overlay.
    pub show_overlay: bool,
    receiver: Option<Receiver<LoadMessage>>,
    completion: Option<LoadCompletion>,
    disconnected: bool,
}

impl ActiveLoad {
    fn new(
        state: LoadingState,
        kind: LoadKind,
        receiver: Receiver<LoadMessage>,
        show_overlay: bool,
    ) -> Self {
        Self {
            state,
            kind,
            show_overlay,
            receiver: Some(receiver),
            completion: None,
            disconnected: false,
        }
    }

    /// Drain pending worker messages, advance the overlay animation by `dt`,
    /// and return the terminal completion exactly once.
    pub fn poll(&mut self, dt: f32) -> Option<LoadCompletion> {
        self.state.tick(dt);
        if let Some(completion) = self.completion.take() {
            return Some(completion);
        }
        loop {
            let message = match self.receiver.as_ref() {
                Some(receiver) => match receiver.try_recv() {
                    Ok(message) => message,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.receiver = None;
                        self.disconnected = true;
                        break;
                    }
                },
                None => {
                    self.disconnected = true;
                    break;
                }
            };
            match message {
                LoadMessage::Progress(progress) => {
                    self.state
                        .set_progress(progress.fraction, progress.stage.label());
                }
                LoadMessage::Target { label, restart } => {
                    if restart {
                        self.state.reset(label);
                    } else {
                        self.state.set_map_name(label);
                    }
                }
                LoadMessage::Finished(completion) => {
                    self.completion = Some(*completion);
                    break;
                }
            }
        }
        if let Some(completion) = self.completion.take() {
            return Some(completion);
        }
        if self.disconnected {
            self.receiver = None;
            let expected_map = matches!(
                self.kind,
                LoadKind::ChangeLevel { .. }
                    | LoadKind::RuntimeMap { .. }
                    | LoadKind::StartupGame { .. }
            );
            let message = "map loader stopped unexpectedly".to_string();
            return Some(if expected_map {
                LoadCompletion::Map(Err(message))
            } else {
                LoadCompletion::Background(Err(message))
            });
        }
        None
    }
}

/// Spawn a background worker for one map load. Returns `Err` only when the OS
/// thread could not be created.
pub fn spawn_map_load(
    request: MapLoadRequest,
    kind: LoadKind,
    show_overlay: bool,
) -> Result<ActiveLoad, String> {
    let label = request.label.clone();
    let state = LoadingState::new(label.clone());
    let (sender, receiver) = channel::<LoadMessage>();
    std::thread::Builder::new()
        .name("source-rs-map-load".to_string())
        .spawn(move || {
            let mut progress = |p: LoadProgress| {
                let _ = sender.send(LoadMessage::Progress(p));
            };
            let result = request.load(&mut progress);
            match result {
                Ok(loaded) => {
                    let completion = LoadCompletion::Map(Ok(MapLoadResult {
                        label: label.clone(),
                        loaded,
                    }));
                    let _ = sender.send(LoadMessage::Finished(Box::new(completion)));
                }
                Err(e) => {
                    let _ =
                        sender.send(LoadMessage::Finished(Box::new(LoadCompletion::Map(Err(e)))));
                }
            }
        })
        .map_err(|e| format!("failed to spawn map loader thread: {e}"))?;
    Ok(ActiveLoad::new(state, kind, receiver, show_overlay))
}

/// Spawn a worker that tries menu background candidates in order (starting
/// at `start_index`, wrapping) and falls back to `d2_coast_01` when needed.
/// Progress/name updates are sent on every candidate attempt.
pub fn spawn_menu_background_load(
    flags: MapLoadFlags,
    names: Vec<String>,
    start_index: usize,
    kind: LoadKind,
    show_overlay: bool,
) -> Result<ActiveLoad, String> {
    let mut candidates = names.clone();
    if !candidates
        .iter()
        .any(|n| n == crate::ui_host::BACKGROUND_FALLBACK_MAP)
    {
        candidates.push(crate::ui_host::BACKGROUND_FALLBACK_MAP.to_string());
    }
    let first_name = names
        .get(start_index % names.len().max(1))
        .cloned()
        .or_else(|| candidates.first().cloned())
        .unwrap_or_default();
    let state = LoadingState::new(first_name);
    let (sender, receiver) = channel::<LoadMessage>();
    let count = candidates.len().max(1);
    std::thread::Builder::new()
        .name("source-rs-bg-load".to_string())
        .spawn(move || {
            for offset in 0..count {
                let idx = (start_index + offset) % count;
                let Some(name) = candidates.get(idx).cloned() else {
                    continue;
                };
                let path = match crate::resolve_map(flags.content.as_deref(), &name) {
                    Ok(path) => path,
                    Err(e) => {
                        eprintln!("warning: menu background {name}: {e}");
                        continue;
                    }
                };
                let _ = sender.send(LoadMessage::Target {
                    label: name.clone(),
                    restart: offset > 0,
                });
                let request = flags.request(path, name.clone(), true, true);
                let mut progress = |p: LoadProgress| {
                    let _ = sender.send(LoadMessage::Progress(p));
                };
                match request.load(&mut progress) {
                    Ok(loaded) => {
                        let (cycle_names, cycle_index) = if idx < names.len() {
                            (names.clone(), idx)
                        } else {
                            (vec![candidates[idx].clone()], 0)
                        };
                        let completion = LoadCompletion::Background(Ok(BackgroundLoadResult {
                            name,
                            loaded,
                            names: cycle_names,
                            cycle_index,
                        }));
                        let _ = sender.send(LoadMessage::Finished(Box::new(completion)));
                        return;
                    }
                    Err(e) => {
                        eprintln!("warning: failed to load menu background {name}: {e}");
                    }
                }
            }
            let tried = candidates.join(", ");
            let _ = sender.send(LoadMessage::Finished(Box::new(LoadCompletion::Background(
                Err(format!(
                    "failed to load any menu background map; tried: {tried}"
                )),
            ))));
        })
        .map_err(|e| format!("failed to spawn menu background loader thread: {e}"))?;
    Ok(ActiveLoad::new(state, kind, receiver, show_overlay))
}
