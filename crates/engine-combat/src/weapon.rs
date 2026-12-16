//! Weapon definitions, shipped-script parsing and built-in fallbacks.
//!
//! # Scripts vs. gameplay tuning
//!
//! HL2's shipped `scripts/weapon_*.txt` files (loaded through
//! `scripts/weapon_manifest.txt`) describe the *presentation and ammo
//! binding* of a weapon: print name, view/world models, HUD bucket,
//! `clip_size`/`default_clip`, primary/secondary ammo type names and sound
//! entries. They do **not** contain damage, fire interval, spread, reload
//! timing or pellet counts - those live in the server code and
//! `cfg/skill.cfg`.
//!
//! This module parses the shipped scripts as KeyValues (via `asset-kv`),
//! keeps every parsed record in [`WeaponCatalog`], and merges the script
//! fields we understand onto original Rust [`WeaponDef`] tuning defaults
//! for the playable roster (crowbar, pistol, smg1, shotgun). Missing or
//! malformed scripts fall back to those built-in defaults per weapon, so
//! the game stays playable without content mounted. No Valve asset text is
//! stored in this crate; only parsed field values at runtime.
//!
//! # Roster reference (built-in tuning)
//!
//! Values follow the Source SDK 2013 spec and the shipped `skill.cfg`
//! (crowbar 10 dmg/64u swing; pistol 5 dmg, 18-round clip, 1->6 degree
//! accuracy penalty cone, 0.15s click cadence; SMG1 4 dmg, 45-round clip,
//! 0.075s cycle, 5 degree cone, 100 dmg grenade alt; shotgun 8 dmg x 7
//! pellets, 6-shell clip, 12-pellet double-barrel alt). Numbers are
//! gameplay choices where the spec is animation-driven, documented on the
//! constants below.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use asset_vpk::VpkArchive;
use thiserror::Error;

/// Manifest path inside the `hl2` mount.
pub const WEAPON_MANIFEST_PATH: &str = "scripts/weapon_manifest.txt";

/// The four playable weapons, in slot order (1..=4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WeaponId {
    Crowbar,
    Pistol,
    Smg1,
    Shotgun,
}

impl WeaponId {
    pub const ALL: [WeaponId; 4] = [
        WeaponId::Crowbar,
        WeaponId::Pistol,
        WeaponId::Smg1,
        WeaponId::Shotgun,
    ];
    pub const COUNT: usize = 4;

    pub fn index(self) -> usize {
        match self {
            WeaponId::Crowbar => 0,
            WeaponId::Pistol => 1,
            WeaponId::Smg1 => 2,
            WeaponId::Shotgun => 3,
        }
    }

    /// 1-based number-key slot (`1` = crowbar .. `4` = shotgun).
    pub fn slot(self) -> u8 {
        self.index() as u8 + 1
    }

    pub fn from_slot(slot: u8) -> Option<Self> {
        match slot {
            1 => Some(WeaponId::Crowbar),
            2 => Some(WeaponId::Pistol),
            3 => Some(WeaponId::Smg1),
            4 => Some(WeaponId::Shotgun),
            _ => None,
        }
    }

    /// Entity classname / script stem (`weapon_pistol`, ...).
    pub fn classname(self) -> &'static str {
        match self {
            WeaponId::Crowbar => "weapon_crowbar",
            WeaponId::Pistol => "weapon_pistol",
            WeaponId::Smg1 => "weapon_smg1",
            WeaponId::Shotgun => "weapon_shotgun",
        }
    }

    /// Script file path inside the `hl2` mount.
    pub fn script_path(self) -> &'static str {
        match self {
            WeaponId::Crowbar => "scripts/weapon_crowbar.txt",
            WeaponId::Pistol => "scripts/weapon_pistol.txt",
            WeaponId::Smg1 => "scripts/weapon_smg1.txt",
            WeaponId::Shotgun => "scripts/weapon_shotgun.txt",
        }
    }

    /// Accepts `weapon_pistol` / `pistol` / `scripts/weapon_pistol.txt`
    /// (case-insensitive) and returns the roster weapon.
    pub fn from_classname(name: &str) -> Option<Self> {
        let normalized = name.trim().replace('\\', "/").to_ascii_lowercase();
        let file = normalized.rsplit('/').next().unwrap_or(&normalized);
        let stem = file.strip_suffix(".txt").unwrap_or(file);
        let stem = stem.strip_prefix("weapon_").unwrap_or(stem);
        match stem {
            "crowbar" => Some(WeaponId::Crowbar),
            "pistol" => Some(WeaponId::Pistol),
            "smg1" => Some(WeaponId::Smg1),
            "shotgun" => Some(WeaponId::Shotgun),
            _ => None,
        }
    }

    /// Friendly short name for HUD/logs.
    pub fn label(self) -> &'static str {
        match self {
            WeaponId::Crowbar => "Crowbar",
            WeaponId::Pistol => "Pistol",
            WeaponId::Smg1 => "SMG1",
            WeaponId::Shotgun => "Shotgun",
        }
    }
}

/// Ammunition pools shared across weapons (Source ammo type names).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AmmoType {
    Pistol,
    Smg1,
    Buckshot,
    Smg1Grenade,
}

impl AmmoType {
    pub const ALL: [AmmoType; 4] = [
        AmmoType::Pistol,
        AmmoType::Smg1,
        AmmoType::Buckshot,
        AmmoType::Smg1Grenade,
    ];

    pub fn index(self) -> usize {
        match self {
            AmmoType::Pistol => 0,
            AmmoType::Smg1 => 1,
            AmmoType::Buckshot => 2,
            AmmoType::Smg1Grenade => 3,
        }
    }

    /// Name as written in `primary_ammo` / `secondary_ammo`.
    pub fn script_name(self) -> &'static str {
        match self {
            AmmoType::Pistol => "Pistol",
            AmmoType::Smg1 => "SMG1",
            AmmoType::Buckshot => "Buckshot",
            AmmoType::Smg1Grenade => "SMG1_Grenade",
        }
    }

    pub fn from_script_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        if trimmed.eq_ignore_ascii_case("None") || trimmed.is_empty() {
            return None;
        }
        AmmoType::ALL
            .into_iter()
            .find(|ammo| ammo.script_name().eq_ignore_ascii_case(trimmed))
    }

    /// Reserve cap (`sk_max_*` in `skill.cfg`: 150 / 225 / 30 / 3).
    pub fn max_reserve(self) -> u32 {
        match self {
            AmmoType::Pistol => 150,
            AmmoType::Smg1 => 225,
            AmmoType::Buckshot => 30,
            AmmoType::Smg1Grenade => 3,
        }
    }
}

/// Distance damage falloff: full damage up to `full_range`, linear scale
/// down to `min_scale` at `far_range`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Falloff {
    pub full_range: f32,
    pub far_range: f32,
    pub min_scale: f32,
}

impl Falloff {
    pub const NONE: Falloff = Falloff {
        full_range: 0.0,
        far_range: 0.0,
        min_scale: 1.0,
    };

    pub fn scale(&self, distance: f32) -> f32 {
        if !distance.is_finite() || distance <= self.full_range {
            return 1.0;
        }
        if distance >= self.far_range || self.far_range <= self.full_range {
            return self.min_scale.clamp(0.0, 1.0);
        }
        let t = (distance - self.full_range) / (self.far_range - self.full_range);
        (1.0 + (self.min_scale - 1.0) * t).clamp(0.0, 1.0)
    }
}

/// Accuracy penalty model: the current spread half-angle interpolates from
/// `min_half_deg` to `max_half_deg` as the penalty grows from 0 to
/// `max_penalty`. Fixed-spread weapons set `min == max` (penalty ignored).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AccuracyModel {
    pub min_half_deg: f32,
    pub max_half_deg: f32,
    pub penalty_per_shot: f32,
    pub max_penalty: f32,
    pub decay_per_sec: f32,
}

impl AccuracyModel {
    pub const fn fixed(half_deg: f32) -> Self {
        Self {
            min_half_deg: half_deg,
            max_half_deg: half_deg,
            penalty_per_shot: 0.0,
            max_penalty: 0.0,
            decay_per_sec: 0.0,
        }
    }

    pub fn spread_half_deg(&self, penalty: f32) -> f32 {
        if self.max_penalty <= 0.0 || self.max_half_deg <= self.min_half_deg {
            return self.min_half_deg;
        }
        let t = (penalty / self.max_penalty).clamp(0.0, 1.0);
        self.min_half_deg + (self.max_half_deg - self.min_half_deg) * t
    }
}

/// View-punch added per shot (degrees) and its linear recovery speed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Recoil {
    /// Upward view kick per shot, degrees (pitch up).
    pub pitch_deg: f32,
    /// Maximum random horizontal kick per shot (+/- degrees).
    pub yaw_deg: f32,
    /// Recovery speed of the accumulated view punch, degrees/second.
    pub recovery_per_sec: f32,
}

impl Recoil {
    pub const NONE: Recoil = Recoil {
        pitch_deg: 0.0,
        yaw_deg: 0.0,
        recovery_per_sec: 0.0,
    };
}

/// How an attack resolves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AttackKind {
    /// Short point trace along the aim direction; no ammo / spread.
    Melee,
    /// `pellets` hitscan traces, each with spread + falloff.
    Hitscan { pellets: u32 },
    /// Thrown projectile that bounces, then explodes for radial damage.
    Grenade {
        launch_speed: f32,
        fuse: f32,
        blast_radius: f32,
        blast_damage: f32,
    },
}

/// One fire mode (primary or secondary) of a weapon.
#[derive(Debug, Clone, PartialEq)]
pub struct AttackDef {
    pub kind: AttackKind,
    /// Seconds until the same attack can fire again.
    pub fire_interval: f32,
    /// Damage per pellet (hitscan), per swing (melee), or blast base
    /// damage (grenade, overridden by `AttackKind::Grenade::blast_damage`).
    pub damage: f32,
    /// Maximum trace distance in Hammer units.
    pub range: f32,
    pub falloff: Falloff,
    /// Rounds taken from the clip, or from the secondary reserve when
    /// `uses_secondary_ammo` is set.
    pub ammo_per_shot: u32,
    /// Grenade alt-fire draws from the weapon's secondary ammo pool
    /// instead of the clip.
    pub uses_secondary_ammo: bool,
    /// Hold-to-repeat; false requires a fresh press per shot.
    pub automatic: bool,
    pub accuracy: AccuracyModel,
    pub recoil: Recoil,
}

impl AttackDef {
    pub fn base_damage(&self) -> f32 {
        match self.kind {
            AttackKind::Grenade { blast_damage, .. } => blast_damage,
            _ => self.damage,
        }
    }

    pub fn spread_half_deg(&self, accuracy_penalty: f32) -> f32 {
        self.accuracy.spread_half_deg(accuracy_penalty)
    }
}

/// Where a weapon definition's data came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptProvenance {
    /// Merged with a parsed shipped script.
    ShippedScript,
    /// Built-in defaults (script missing or unreadable).
    BuiltinDefault,
}

/// Complete runtime definition of one roster weapon.
#[derive(Debug, Clone, PartialEq)]
pub struct WeaponDef {
    pub id: WeaponId,
    pub classname: String,
    /// Short HUD/log name (`Crowbar`, `Pistol`, ...).
    pub display_name: String,
    /// Raw `printname` token from the script (e.g. `#HL2_Pistol`).
    pub printname: Option<String>,
    pub viewmodel: Option<String>,
    pub playermodel: Option<String>,
    pub anim_prefix: Option<String>,
    /// Script `bucket` (0-based HUD slot). `id.slot()` is the number key.
    pub bucket: u8,
    pub weight: i32,
    /// Script `clip_size`; `-1` means no clip (melee).
    pub clip_size: i32,
    /// Script `default_clip` (defaults to `clip_size` when absent).
    pub default_clip: i32,
    pub primary_ammo: Option<AmmoType>,
    pub secondary_ammo: Option<AmmoType>,
    pub primary: AttackDef,
    pub secondary: Option<AttackDef>,
    /// Whole-clip reload duration (pistol / smg1).
    pub reload_time: f32,
    /// Shotgun-style shell-by-shell reload.
    pub shell_reload: bool,
    /// Seconds per inserted shell when `shell_reload` is set.
    pub shell_reload_time: f32,
    pub holster_time: f32,
    pub draw_time: f32,
    pub provenance: ScriptProvenance,
}

impl WeaponDef {
    /// Maximum rounds in the magazine; 0 for clip-less weapons.
    pub fn max_clip(&self) -> u32 {
        self.clip_size.max(0) as u32
    }
}

/// One parsed `scripts/weapon_*.txt` record (all fields are optional so
/// partial/unknown scripts still parse and other weapon classes load).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParsedWeaponScript {
    /// Script stem, e.g. `weapon_pistol`.
    pub classname: String,
    pub file: String,
    pub printname: Option<String>,
    pub viewmodel: Option<String>,
    pub playermodel: Option<String>,
    pub anim_prefix: Option<String>,
    pub bucket: Option<i32>,
    pub bucket_position: Option<i32>,
    pub bucket_360: Option<i32>,
    pub bucket_position_360: Option<i32>,
    pub clip_size: Option<i32>,
    pub clip2_size: Option<i32>,
    pub default_clip: Option<i32>,
    pub default_clip2: Option<i32>,
    pub primary_ammo: Option<String>,
    pub secondary_ammo: Option<String>,
    pub weight: Option<i32>,
    pub sounds: Vec<(String, String)>,
}

#[derive(Debug, Error)]
pub enum ScriptError {
    #[error("KeyValues parse error: {0}")]
    Kv(String),
    #[error("weapon script has no WeaponData block")]
    MissingWeaponData,
}

fn kv_str(obj: &asset_kv::KvObject, key: &str) -> Option<String> {
    obj.get_str(key)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn kv_i32(obj: &asset_kv::KvObject, key: &str) -> Option<i32> {
    obj.get_i64(key).and_then(|v| i32::try_from(v).ok())
}

fn classname_from_file(file: &str) -> String {
    let normalized = file.replace('\\', "/");
    let name = normalized.rsplit('/').next().unwrap_or(&normalized);
    let stem = name.strip_suffix(".txt").unwrap_or(name);
    stem.to_ascii_lowercase()
}

/// Parse one `WeaponData { ... }` script. `file` is recorded for logs and
/// supplies the classname stem when present (`scripts/weapon_pistol.txt`
/// -> `weapon_pistol`).
pub fn parse_weapon_script(file: &str, text: &str) -> Result<ParsedWeaponScript, ScriptError> {
    let doc = asset_kv::parse(text).map_err(|e| ScriptError::Kv(e.to_string()))?;
    let obj = if doc
        .root_name()
        .is_some_and(|name| name.eq_ignore_ascii_case("WeaponData"))
    {
        doc.root_object()
    } else if let Some(obj) = doc.root_object().get_object("WeaponData") {
        obj
    } else {
        return Err(ScriptError::MissingWeaponData);
    };

    let mut sounds = Vec::new();
    if let Some(sound_data) = obj.get_object("SoundData") {
        for (key, value) in &sound_data.entries {
            if let Some(value) = value.as_str() {
                sounds.push((key.clone(), value.to_string()));
            }
        }
    }

    Ok(ParsedWeaponScript {
        classname: classname_from_file(file),
        file: file.to_string(),
        printname: kv_str(obj, "printname"),
        viewmodel: kv_str(obj, "viewmodel"),
        playermodel: kv_str(obj, "playermodel"),
        anim_prefix: kv_str(obj, "anim_prefix"),
        bucket: kv_i32(obj, "bucket"),
        bucket_position: kv_i32(obj, "bucket_position"),
        bucket_360: kv_i32(obj, "bucket_360"),
        bucket_position_360: kv_i32(obj, "bucket_position_360"),
        clip_size: kv_i32(obj, "clip_size"),
        clip2_size: kv_i32(obj, "clip2_size"),
        default_clip: kv_i32(obj, "default_clip"),
        default_clip2: kv_i32(obj, "default_clip2"),
        primary_ammo: kv_str(obj, "primary_ammo"),
        secondary_ammo: kv_str(obj, "secondary_ammo"),
        weight: kv_i32(obj, "weight"),
        sounds,
    })
}

/// Parse `scripts/weapon_manifest.txt` and return the listed script paths
/// in file order (duplicate `file` keys preserved).
pub fn parse_weapon_manifest(text: &str) -> Result<Vec<String>, ScriptError> {
    let doc = asset_kv::parse(text).map_err(|e| ScriptError::Kv(e.to_string()))?;
    let obj = doc.root_object();
    let mut files = Vec::new();
    for (key, value) in &obj.entries {
        if key.eq_ignore_ascii_case("file")
            && let Some(path) = value.as_str()
        {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                files.push(trimmed.replace('\\', "/"));
            }
        }
    }
    Ok(files)
}

/// Counts and diagnostics from loading the weapon scripts.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScriptLoadReport {
    pub manifest_found: bool,
    pub manifest_entries: usize,
    pub scripts_requested: usize,
    pub scripts_loaded: usize,
    pub scripts_parsed: usize,
    pub scripts_failed: usize,
    pub roster_from_scripts: usize,
    pub roster_fallback: usize,
    pub loaded_files: Vec<String>,
    pub failed_files: Vec<(String, String)>,
}

/// Parsed scripts + final roster definitions.
#[derive(Debug, Clone, PartialEq)]
pub struct WeaponCatalog {
    defs: [WeaponDef; WeaponId::COUNT],
    scripts: BTreeMap<String, ParsedWeaponScript>,
    report: ScriptLoadReport,
}

impl WeaponCatalog {
    /// Built-in defaults only (no content mounted).
    pub fn builtin() -> Self {
        let defs = WeaponId::ALL.map(builtin_def);
        let roster_fallback = WeaponId::COUNT;
        Self {
            defs,
            scripts: BTreeMap::new(),
            report: ScriptLoadReport {
                roster_fallback,
                ..ScriptLoadReport::default()
            },
        }
    }

    /// Load scripts through an arbitrary reader. `reader(path)` receives
    /// normalized paths such as `scripts/weapon_manifest.txt` and returns
    /// the file bytes when present. Missing/malformed entries fall back to
    /// built-in defaults per weapon.
    pub fn load_from_reader<F>(mut reader: F) -> Self
    where
        F: FnMut(&str) -> Option<Vec<u8>>,
    {
        let mut report = ScriptLoadReport::default();
        let mut scripts: BTreeMap<String, ParsedWeaponScript> = BTreeMap::new();

        let manifest_paths: Vec<String> = match reader(WEAPON_MANIFEST_PATH) {
            Some(bytes) => {
                report.manifest_found = true;
                match std::str::from_utf8(&bytes)
                    .map_err(|e| e.to_string())
                    .and_then(|text| parse_weapon_manifest(text).map_err(|e| e.to_string()))
                {
                    Ok(files) => files,
                    Err(err) => {
                        report
                            .failed_files
                            .push((WEAPON_MANIFEST_PATH.to_string(), err));
                        Vec::new()
                    }
                }
            }
            None => Vec::new(),
        };
        report.manifest_entries = manifest_paths.len();

        // Ensure the four roster scripts are attempted even if the
        // manifest is absent or omits them (mods with loose scripts).
        let mut requested = manifest_paths;
        for id in WeaponId::ALL {
            let path = id.script_path().to_string();
            if !requested.iter().any(|p| p.eq_ignore_ascii_case(&path)) {
                requested.push(path);
            }
        }
        report.scripts_requested = requested.len();

        for path in requested {
            let normalized = path.trim().replace('\\', "/");
            let normalized = normalized.trim_start_matches('/').to_string();
            let Some(bytes) = reader(&normalized) else {
                if !report.manifest_found || WeaponId::from_classname(&normalized).is_some() {
                    // Roster scripts that are absent are reported through
                    // the fallback count below rather than as failures;
                    // only record failures for files that existed but did
                    // not parse.
                }
                continue;
            };
            report.scripts_loaded += 1;
            let text = match std::str::from_utf8(&bytes) {
                Ok(text) => text,
                Err(err) => {
                    report.scripts_failed += 1;
                    report
                        .failed_files
                        .push((normalized.clone(), format!("invalid UTF-8: {err}")));
                    continue;
                }
            };
            match parse_weapon_script(&normalized, text) {
                Ok(parsed) => {
                    report.scripts_parsed += 1;
                    report.loaded_files.push(normalized.clone());
                    scripts.insert(parsed.classname.clone(), parsed);
                }
                Err(err) => {
                    report.scripts_failed += 1;
                    report
                        .failed_files
                        .push((normalized.clone(), err.to_string()));
                }
            }
        }

        let mut defs = Vec::with_capacity(WeaponId::COUNT);
        for id in WeaponId::ALL {
            let mut def = builtin_def(id);
            if let Some(script) = scripts.get(id.classname()) {
                merge_script(&mut def, script);
                def.provenance = ScriptProvenance::ShippedScript;
                report.roster_from_scripts += 1;
            } else {
                report.roster_fallback += 1;
            }
            defs.push(def);
        }
        let defs: [WeaponDef; WeaponId::COUNT] =
            defs.try_into().expect("roster size is WeaponId::COUNT");

        Self {
            defs,
            scripts,
            report,
        }
    }

    /// Load from a game content root (`.../Half-Life 2` containing `hl2/`,
    /// or the `hl2/` directory itself). Searches the shipped `hl2/*_dir.vpk`
    /// archives in `gameinfo.txt` precedence order first (`hl2_pak` before
    /// `hl2_misc`, using `asset-vpk`), then loose files under `hl2/`.
    pub fn load_from_content(content_root: &Path) -> Self {
        let hl2_dir = if content_root.join("hl2").is_dir() {
            content_root.join("hl2")
        } else {
            content_root.to_path_buf()
        };
        // `gameinfo.txt` hl2 mount search order: earlier wins.
        const VPK_ORDER: [&str; 6] = [
            "hl2_lv",
            "hl2_sound_vo_english",
            "hl2_pak",
            "hl2_textures",
            "hl2_sound_misc",
            "hl2_misc",
        ];
        let mut vpks: Vec<VpkArchive> = Vec::new();
        let mut seen = Vec::new();
        for stem in VPK_ORDER {
            let path = hl2_dir.join(format!("{stem}_dir.vpk"));
            if path.is_file()
                && let Ok(archive) = VpkArchive::open(&path)
            {
                vpks.push(archive);
                seen.push(format!("{stem}_dir.vpk"));
            }
        }
        // Include any other `*_dir.vpk` in the mount after the known order.
        if let Ok(entries) = fs::read_dir(&hl2_dir) {
            let mut others: Vec<_> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                        n.to_ascii_lowercase().ends_with("_dir.vpk")
                            && !seen.iter().any(|s| s.eq_ignore_ascii_case(n))
                    })
                })
                .collect();
            others.sort();
            for path in others {
                if let Ok(archive) = VpkArchive::open(&path) {
                    vpks.push(archive);
                }
            }
        }
        Self::load_from_reader(move |path| {
            let normalized = path.replace('\\', "/");
            for vpk in &vpks {
                if let Some(entry) = vpk.find(&normalized)
                    && let Ok(bytes) = vpk.read(entry)
                {
                    return Some(bytes);
                }
            }
            let candidates = [
                hl2_dir.join(&normalized),
                hl2_dir.join(normalized.trim_start_matches("scripts/")),
            ];
            candidates
                .iter()
                .find(|candidate| candidate.is_file())
                .and_then(|candidate| fs::read(candidate).ok())
        })
    }

    /// Load from a loose `hl2/scripts` directory (testing / loose-only
    /// installs). Expects `weapon_manifest.txt` and `weapon_*.txt` directly
    /// inside `script_dir`.
    pub fn load_from_script_dir(script_dir: &Path) -> Self {
        Self::load_from_reader(move |path| {
            let normalized = path.replace('\\', "/");
            let file = normalized
                .strip_prefix("scripts/")
                .unwrap_or(&normalized)
                .to_string();
            let direct = script_dir.join(&file);
            let candidate = if direct.is_file() {
                direct
            } else {
                script_dir.join(&normalized)
            };
            candidate
                .is_file()
                .then(|| fs::read(candidate).ok())
                .flatten()
        })
    }

    /// Load through a `VpkArchive` (paths are mount-relative, e.g.
    /// `scripts/weapon_manifest.txt`; a bare `weapon_*.txt` fallback is
    /// also tried).
    pub fn load_from_vpk(archive: &VpkArchive) -> Self {
        Self::load_from_reader(|path| {
            let normalized = path.replace('\\', "/");
            for candidate in [normalized.clone(), format!("scripts/{normalized}")] {
                if let Some(entry) = archive.find(&candidate)
                    && let Ok(bytes) = archive.read(entry)
                {
                    return Some(bytes);
                }
            }
            None
        })
    }

    pub fn def(&self, id: WeaponId) -> &WeaponDef {
        &self.defs[id.index()]
    }

    pub fn defs(&self) -> &[WeaponDef; WeaponId::COUNT] {
        &self.defs
    }

    /// All parsed scripts keyed by classname, including non-roster
    /// classes (ar2, crossbow, ...).
    pub fn scripts(&self) -> &BTreeMap<String, ParsedWeaponScript> {
        &self.scripts
    }

    pub fn script(&self, classname: &str) -> Option<&ParsedWeaponScript> {
        let key = classname.to_ascii_lowercase();
        self.scripts.get(&key)
    }

    pub fn report(&self) -> &ScriptLoadReport {
        &self.report
    }

    /// One-line load summary: counts + per-weapon stats.
    pub fn log_line(&self) -> String {
        let r = &self.report;
        let mut line = format!(
            "combat: weapon scripts: manifest {}, {} requested, {} loaded, {} parsed, {} failed; roster from scripts {}/{}, builtin fallback {}",
            if r.manifest_found { "found" } else { "missing" },
            r.scripts_requested,
            r.scripts_loaded,
            r.scripts_parsed,
            r.scripts_failed,
            r.roster_from_scripts,
            WeaponId::COUNT,
            r.roster_fallback,
        );
        for def in &self.defs {
            let ammo = def
                .primary_ammo
                .map(AmmoType::script_name)
                .unwrap_or("None");
            let secondary = def
                .secondary_ammo
                .map(AmmoType::script_name)
                .unwrap_or("None");
            let src = match def.provenance {
                ScriptProvenance::ShippedScript => "script",
                ScriptProvenance::BuiltinDefault => "default",
            };
            line.push_str(&format!(
                "; {}[{}] clip={} reserve_cap={} primary={} secondary={} dmg={} rate={:.3}s range={} {}",
                def.id.label(),
                def.classname,
                def.clip_size,
                def.primary_ammo.map(AmmoType::max_reserve).unwrap_or(0),
                ammo,
                secondary,
                def.primary.base_damage(),
                def.primary.fire_interval,
                def.primary.range,
                src,
            ));
        }
        line
    }
}

impl Default for WeaponCatalog {
    fn default() -> Self {
        Self::builtin()
    }
}

fn merge_script(def: &mut WeaponDef, script: &ParsedWeaponScript) {
    if let Some(printname) = &script.printname {
        def.printname = Some(printname.clone());
    }
    if let Some(viewmodel) = &script.viewmodel {
        def.viewmodel = Some(viewmodel.clone());
    }
    if let Some(playermodel) = &script.playermodel {
        def.playermodel = Some(playermodel.clone());
    }
    if let Some(prefix) = &script.anim_prefix {
        def.anim_prefix = Some(prefix.clone());
    }
    if let Some(bucket) = script.bucket {
        def.bucket = bucket.clamp(0, 15) as u8;
    }
    if let Some(weight) = script.weight {
        def.weight = weight;
    }
    if let Some(clip_size) = script.clip_size {
        def.clip_size = clip_size;
        let default_clip = script.default_clip.unwrap_or(clip_size);
        def.default_clip = if clip_size < 0 {
            clip_size
        } else {
            default_clip.clamp(0, clip_size)
        };
    } else if let Some(default_clip) = script.default_clip {
        def.default_clip = if def.clip_size < 0 {
            def.clip_size
        } else {
            default_clip.clamp(0, def.clip_size)
        };
    }
    if let Some(name) = &script.primary_ammo {
        if name.eq_ignore_ascii_case("None") {
            def.primary_ammo = None;
        } else if let Some(ammo) = AmmoType::from_script_name(name) {
            def.primary_ammo = Some(ammo);
        }
    }
    if let Some(name) = &script.secondary_ammo {
        if name.eq_ignore_ascii_case("None") {
            def.secondary_ammo = None;
        } else if let Some(ammo) = AmmoType::from_script_name(name) {
            def.secondary_ammo = Some(ammo);
        }
    }
}

fn builtin_def(id: WeaponId) -> WeaponDef {
    match id {
        WeaponId::Crowbar => {
            let swing = AttackDef {
                kind: AttackKind::Melee,
                fire_interval: CROWBAR_FIRE_INTERVAL,
                damage: CROWBAR_DAMAGE,
                range: CROWBAR_RANGE,
                falloff: Falloff::NONE,
                ammo_per_shot: 0,
                uses_secondary_ammo: false,
                automatic: true,
                accuracy: AccuracyModel::fixed(0.0),
                recoil: Recoil {
                    pitch_deg: 0.8,
                    yaw_deg: 0.0,
                    recovery_per_sec: 6.0,
                },
            };
            WeaponDef {
                id,
                classname: id.classname().to_string(),
                display_name: id.label().to_string(),
                printname: None,
                viewmodel: None,
                playermodel: None,
                anim_prefix: None,
                bucket: 0,
                weight: 0,
                clip_size: -1,
                default_clip: -1,
                primary_ammo: None,
                secondary_ammo: None,
                primary: swing.clone(),
                secondary: Some(swing),
                reload_time: 0.0,
                shell_reload: false,
                shell_reload_time: 0.0,
                holster_time: 0.2,
                draw_time: 0.35,
                provenance: ScriptProvenance::BuiltinDefault,
            }
        }
        WeaponId::Pistol => WeaponDef {
            id,
            classname: id.classname().to_string(),
            display_name: id.label().to_string(),
            printname: None,
            viewmodel: None,
            playermodel: None,
            anim_prefix: None,
            bucket: 1,
            weight: 2,
            clip_size: PISTOL_CLIP_SIZE as i32,
            default_clip: PISTOL_CLIP_SIZE as i32,
            primary_ammo: Some(AmmoType::Pistol),
            secondary_ammo: None,
            primary: AttackDef {
                kind: AttackKind::Hitscan { pellets: 1 },
                fire_interval: PISTOL_FIRE_INTERVAL,
                damage: PISTOL_DAMAGE,
                range: PISTOL_RANGE,
                falloff: Falloff {
                    full_range: 500.0,
                    far_range: 1500.0,
                    min_scale: 0.5,
                },
                ammo_per_shot: 1,
                uses_secondary_ammo: false,
                automatic: false,
                accuracy: AccuracyModel {
                    min_half_deg: 0.5,
                    max_half_deg: 3.0,
                    penalty_per_shot: 0.2,
                    max_penalty: 1.5,
                    decay_per_sec: 1.0,
                },
                recoil: Recoil {
                    pitch_deg: 1.5,
                    yaw_deg: 0.5,
                    recovery_per_sec: 8.0,
                },
            },
            secondary: None,
            reload_time: PISTOL_RELOAD_TIME,
            shell_reload: false,
            shell_reload_time: 0.0,
            holster_time: 0.2,
            draw_time: 0.3,
            provenance: ScriptProvenance::BuiltinDefault,
        },
        WeaponId::Smg1 => WeaponDef {
            id,
            classname: id.classname().to_string(),
            display_name: id.label().to_string(),
            printname: None,
            viewmodel: None,
            playermodel: None,
            anim_prefix: None,
            bucket: 2,
            weight: 3,
            clip_size: SMG1_CLIP_SIZE as i32,
            default_clip: SMG1_CLIP_SIZE as i32,
            primary_ammo: Some(AmmoType::Smg1),
            secondary_ammo: Some(AmmoType::Smg1Grenade),
            primary: AttackDef {
                kind: AttackKind::Hitscan { pellets: 1 },
                fire_interval: SMG1_FIRE_INTERVAL,
                damage: SMG1_DAMAGE,
                range: SMG1_RANGE,
                falloff: Falloff {
                    full_range: 400.0,
                    far_range: 1500.0,
                    min_scale: 0.5,
                },
                ammo_per_shot: 1,
                uses_secondary_ammo: false,
                automatic: true,
                accuracy: AccuracyModel::fixed(2.5),
                recoil: Recoil {
                    pitch_deg: 0.6,
                    yaw_deg: 0.4,
                    recovery_per_sec: 10.0,
                },
            },
            secondary: Some(AttackDef {
                kind: AttackKind::Grenade {
                    launch_speed: SMG1_GRENADE_LAUNCH_SPEED,
                    fuse: SMG1_GRENADE_FUSE,
                    blast_radius: SMG1_GRENADE_RADIUS,
                    blast_damage: SMG1_GRENADE_DAMAGE,
                },
                fire_interval: SMG1_GRENADE_INTERVAL,
                damage: SMG1_GRENADE_DAMAGE,
                range: 0.0,
                falloff: Falloff::NONE,
                ammo_per_shot: 1,
                uses_secondary_ammo: true,
                automatic: false,
                accuracy: AccuracyModel::fixed(0.0),
                recoil: Recoil {
                    pitch_deg: 1.5,
                    yaw_deg: 0.0,
                    recovery_per_sec: 8.0,
                },
            }),
            reload_time: SMG1_RELOAD_TIME,
            shell_reload: false,
            shell_reload_time: 0.0,
            holster_time: 0.25,
            draw_time: 0.35,
            provenance: ScriptProvenance::BuiltinDefault,
        },
        WeaponId::Shotgun => {
            let spread = AccuracyModel::fixed(SHOTGUN_SPREAD_HALF_DEG);
            let falloff = Falloff {
                full_range: 300.0,
                far_range: 1200.0,
                min_scale: 0.25,
            };
            WeaponDef {
                id,
                classname: id.classname().to_string(),
                display_name: id.label().to_string(),
                printname: None,
                viewmodel: None,
                playermodel: None,
                anim_prefix: None,
                bucket: 3,
                weight: 4,
                clip_size: SHOTGUN_CLIP_SIZE as i32,
                default_clip: SHOTGUN_CLIP_SIZE as i32,
                primary_ammo: Some(AmmoType::Buckshot),
                secondary_ammo: None,
                primary: AttackDef {
                    kind: AttackKind::Hitscan {
                        pellets: SHOTGUN_PELLETS_PRIMARY,
                    },
                    fire_interval: SHOTGUN_FIRE_INTERVAL,
                    damage: SHOTGUN_DAMAGE,
                    range: SHOTGUN_RANGE,
                    falloff,
                    ammo_per_shot: 1,
                    uses_secondary_ammo: false,
                    automatic: false,
                    accuracy: spread,
                    recoil: Recoil {
                        pitch_deg: 2.0,
                        yaw_deg: 1.0,
                        recovery_per_sec: 7.0,
                    },
                },
                secondary: Some(AttackDef {
                    kind: AttackKind::Hitscan {
                        pellets: SHOTGUN_PELLETS_SECONDARY,
                    },
                    fire_interval: SHOTGUN_ALT_FIRE_INTERVAL,
                    damage: SHOTGUN_DAMAGE,
                    range: SHOTGUN_RANGE,
                    falloff,
                    ammo_per_shot: 2,
                    uses_secondary_ammo: false,
                    automatic: false,
                    accuracy: spread,
                    recoil: Recoil {
                        pitch_deg: 4.5,
                        yaw_deg: 1.5,
                        recovery_per_sec: 7.0,
                    },
                }),
                reload_time: SHOTGUN_SHELL_TIME * SHOTGUN_CLIP_SIZE as f32,
                shell_reload: true,
                shell_reload_time: SHOTGUN_SHELL_TIME,
                holster_time: 0.25,
                draw_time: 0.4,
                provenance: ScriptProvenance::BuiltinDefault,
            }
        }
    }
}

// ---- Built-in tuning constants (spec + gameplay choices) -----------------

pub const CROWBAR_DAMAGE: f32 = 10.0;
pub const CROWBAR_RANGE: f32 = 64.0;
pub const CROWBAR_FIRE_INTERVAL: f32 = 0.5;

pub const PISTOL_CLIP_SIZE: u32 = 18;
pub const PISTOL_DAMAGE: f32 = 5.0;
pub const PISTOL_FIRE_INTERVAL: f32 = 0.15;
pub const PISTOL_RANGE: f32 = 1500.0;
pub const PISTOL_RELOAD_TIME: f32 = 1.15;

pub const SMG1_CLIP_SIZE: u32 = 45;
pub const SMG1_DAMAGE: f32 = 4.0;
pub const SMG1_FIRE_INTERVAL: f32 = 0.075;
pub const SMG1_RANGE: f32 = 1500.0;
pub const SMG1_RELOAD_TIME: f32 = 1.6;
pub const SMG1_GRENADE_LAUNCH_SPEED: f32 = 1000.0;
pub const SMG1_GRENADE_FUSE: f32 = 2.0;
pub const SMG1_GRENADE_RADIUS: f32 = 250.0;
pub const SMG1_GRENADE_DAMAGE: f32 = 100.0;
pub const SMG1_GRENADE_INTERVAL: f32 = 1.0;

pub const SHOTGUN_CLIP_SIZE: u32 = 6;
pub const SHOTGUN_DAMAGE: f32 = 8.0;
pub const SHOTGUN_PELLETS_PRIMARY: u32 = 7;
pub const SHOTGUN_PELLETS_SECONDARY: u32 = 12;
pub const SHOTGUN_SPREAD_HALF_DEG: f32 = 5.0;
pub const SHOTGUN_RANGE: f32 = 1200.0;
pub const SHOTGUN_FIRE_INTERVAL: f32 = 0.75;
pub const SHOTGUN_ALT_FIRE_INTERVAL: f32 = 0.9;
pub const SHOTGUN_SHELL_TIME: f32 = 0.5;

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_SCRIPT: &str = r##"
// synthetic test script (original content, not a shipped asset)
WeaponData
{
    "printname" "#Test_Pistol"
    "viewmodel" "models/weapons/v_pistol.mdl"
    "playermodel" "models/weapons/w_pistol.mdl"
    "anim_prefix" "pistol"
    "bucket" "1"
    "bucket_position" "0"
    "clip_size" "18"
    "primary_ammo" "Pistol"
    "secondary_ammo" "None"
    "weight" "2"
    SoundData
    {
        "single_shot" "Weapon_Pistol.Single"
        "empty" "Weapon_Pistol.Empty"
    }
}
"##;

    const SAMPLE_MANIFEST: &str = r#"
weapon_manifest
{
    "file" "scripts/weapon_alpha.txt"
    "file" "scripts/weapon_beta.txt"
}
"#;

    #[test]
    fn parses_weapon_script_keyvalues() {
        let parsed =
            parse_weapon_script("scripts/weapon_pistol.txt", SAMPLE_SCRIPT).expect("sample parses");
        assert_eq!(parsed.classname, "weapon_pistol");
        assert_eq!(parsed.printname.as_deref(), Some("#Test_Pistol"));
        assert_eq!(
            parsed.viewmodel.as_deref(),
            Some("models/weapons/v_pistol.mdl")
        );
        assert_eq!(parsed.clip_size, Some(18));
        assert_eq!(parsed.bucket, Some(1));
        assert_eq!(parsed.primary_ammo.as_deref(), Some("Pistol"));
        assert_eq!(parsed.secondary_ammo.as_deref(), Some("None"));
        assert_eq!(parsed.weight, Some(2));
        assert_eq!(parsed.sounds.len(), 2);
        assert_eq!(parsed.sounds[0].0, "single_shot");
    }

    #[test]
    fn parses_manifest_and_loader_reports_counts() {
        let manifest = parse_weapon_manifest(SAMPLE_MANIFEST).expect("manifest parses");
        assert_eq!(
            manifest,
            vec!["scripts/weapon_alpha.txt", "scripts/weapon_beta.txt"]
        );

        let catalog = WeaponCatalog::load_from_reader(|path| match path {
            "scripts/weapon_manifest.txt" => Some(SAMPLE_MANIFEST.as_bytes().to_vec()),
            "scripts/weapon_pistol.txt" => Some(SAMPLE_SCRIPT.as_bytes().to_vec()),
            _ => None,
        });
        let report = catalog.report();
        assert!(report.manifest_found);
        assert_eq!(report.manifest_entries, 2);
        assert_eq!(report.scripts_loaded, 1);
        assert_eq!(report.scripts_parsed, 1);
        assert_eq!(report.scripts_failed, 0);
        assert_eq!(report.roster_from_scripts, 1);
        assert_eq!(report.roster_fallback, 3);
        let pistol = catalog.def(WeaponId::Pistol);
        assert_eq!(pistol.provenance, ScriptProvenance::ShippedScript);
        assert_eq!(pistol.printname.as_deref(), Some("#Test_Pistol"));
        assert_eq!(pistol.clip_size, 18);
        assert_eq!(
            pistol.viewmodel.as_deref(),
            Some("models/weapons/v_pistol.mdl")
        );
        assert_eq!(
            catalog.def(WeaponId::Smg1).provenance,
            ScriptProvenance::BuiltinDefault
        );
        let line = catalog.log_line();
        assert!(line.contains("roster from scripts 1/4"));
        assert!(line.contains("builtin fallback 3"));
        assert!(line.contains("Pistol[weapon_pistol] clip=18"));
    }

    #[test]
    fn builtin_defaults_cover_the_roster() {
        let catalog = WeaponCatalog::builtin();
        assert_eq!(catalog.report().roster_fallback, 4);
        let crowbar = catalog.def(WeaponId::Crowbar);
        assert_eq!(crowbar.clip_size, -1);
        assert_eq!(crowbar.primary.kind, AttackKind::Melee);
        assert_eq!(crowbar.primary.range, CROWBAR_RANGE);
        assert_eq!(crowbar.primary_ammo, None);
        let pistol = catalog.def(WeaponId::Pistol);
        assert_eq!(pistol.clip_size, 18);
        assert_eq!(pistol.primary_ammo, Some(AmmoType::Pistol));
        assert!(pistol.secondary.is_none());
        assert!(!pistol.primary.automatic);
        let smg = catalog.def(WeaponId::Smg1);
        assert_eq!(smg.clip_size, 45);
        assert_eq!(smg.secondary_ammo, Some(AmmoType::Smg1Grenade));
        assert!(smg.primary.automatic);
        assert!(matches!(
            smg.secondary.as_ref().map(|a| a.kind),
            Some(AttackKind::Grenade { .. })
        ));
        let shotgun = catalog.def(WeaponId::Shotgun);
        assert_eq!(shotgun.clip_size, 6);
        assert!(shotgun.shell_reload);
        assert_eq!(
            shotgun.primary.kind,
            AttackKind::Hitscan {
                pellets: SHOTGUN_PELLETS_PRIMARY
            }
        );
        assert_eq!(
            shotgun.secondary.as_ref().map(|a| a.kind),
            Some(AttackKind::Hitscan {
                pellets: SHOTGUN_PELLETS_SECONDARY
            })
        );
        assert_eq!(shotgun.secondary.as_ref().map(|a| a.ammo_per_shot), Some(2));
    }

    #[test]
    fn malformed_or_partial_scripts_fall_back_or_parse() {
        let catalog = WeaponCatalog::load_from_reader(|path| {
            match path {
            "scripts/weapon_manifest.txt" => {
                Some(b"weapon_manifest { \"file\" \"scripts/weapon_pistol.txt\" \"file\" \"scripts/weapon_bad.txt\" }".to_vec())
            }
            "scripts/weapon_pistol.txt" => Some(b"not a kv document {".to_vec()),
            "scripts/weapon_bad.txt" => Some(b"WeaponData { \"clip_size\" \"oops\" }".to_vec()),
            _ => None,
        }
        });
        let r = catalog.report();
        assert_eq!(r.scripts_loaded, 2);
        // `weapon_bad.txt` is a syntactically valid partial WeaponData
        // block; the malformed pistol script fails to parse.
        assert_eq!(r.scripts_parsed, 1);
        assert_eq!(r.scripts_failed, 1);
        // Pistol failed to parse -> builtin fallback still usable.
        assert_eq!(
            catalog.def(WeaponId::Pistol).provenance,
            ScriptProvenance::BuiltinDefault
        );
        assert_eq!(catalog.def(WeaponId::Pistol).clip_size, 18);
        assert!(r.loaded_files.iter().any(|p| p.ends_with("weapon_bad.txt")));
        assert!(
            r.failed_files
                .iter()
                .any(|(p, _)| p.ends_with("weapon_pistol.txt"))
        );
        assert!(catalog.script("weapon_bad").is_some());
    }

    #[test]
    fn falloff_and_accuracy_models() {
        let f = Falloff {
            full_range: 100.0,
            far_range: 300.0,
            min_scale: 0.5,
        };
        assert_eq!(f.scale(0.0), 1.0);
        assert_eq!(f.scale(100.0), 1.0);
        assert!((f.scale(200.0) - 0.75).abs() < 1e-6);
        assert_eq!(f.scale(300.0), 0.5);
        assert_eq!(f.scale(9999.0), 0.5);
        assert_eq!(Falloff::NONE.scale(9999.0), 1.0);

        let acc = AccuracyModel {
            min_half_deg: 0.5,
            max_half_deg: 3.0,
            penalty_per_shot: 0.2,
            max_penalty: 1.5,
            decay_per_sec: 1.0,
        };
        assert_eq!(acc.spread_half_deg(0.0), 0.5);
        assert!((acc.spread_half_deg(0.75) - 1.75).abs() < 1e-6);
        assert_eq!(acc.spread_half_deg(10.0), 3.0);
        assert_eq!(AccuracyModel::fixed(5.0).spread_half_deg(10.0), 5.0);
    }

    #[test]
    fn classname_and_slot_helpers() {
        assert_eq!(
            WeaponId::from_classname("weapon_pistol"),
            Some(WeaponId::Pistol)
        );
        assert_eq!(WeaponId::from_classname("SMG1"), Some(WeaponId::Smg1));
        assert_eq!(
            WeaponId::from_classname("scripts/weapon_shotgun.txt"),
            Some(WeaponId::Shotgun)
        );
        assert_eq!(WeaponId::from_classname("weapon_ar2"), None);
        assert_eq!(WeaponId::from_slot(1), Some(WeaponId::Crowbar));
        assert_eq!(WeaponId::from_slot(4), Some(WeaponId::Shotgun));
        assert_eq!(WeaponId::from_slot(0), None);
        assert_eq!(WeaponId::Shotgun.slot(), 4);
        assert_eq!(AmmoType::from_script_name("None"), None);
        assert_eq!(
            AmmoType::from_script_name("smg1_grenade"),
            Some(AmmoType::Smg1Grenade)
        );
    }
}
