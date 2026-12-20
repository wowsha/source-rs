//! Content library: mounts HL2 content through `engine-assets::AssetDb`,
//! loads soundscripts + soundscapes, resolves names to waves and decodes
//! sounds into a bounded LRU-ish cache keyed by `(wave, mixer rate)`.
//!
//! Nothing here requires an audio device; it is CPU/file-IO only.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use engine_assets::{AssetDb, AssetError};
use thiserror::Error;

use crate::decode::{decode_audio, to_stereo_at_rate};
use crate::mixer::{DEFAULT_MAX_DISTANCE, SoundChannel, SoundData};
use crate::sentences::Sentences;
use crate::soundscape::Soundscapes;
use crate::soundscript::{SoundScript, SoundScripts, normalize_wave_path};
use crate::talker::TalkerScripts;
use crate::voice::{CitizenGender, expand_voice_placeholders};

/// Default decoded-audio cache bound (bytes of PCM samples).
pub const DEFAULT_CACHE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum AudioLibraryError {
    #[error("content error: {0}")]
    Assets(#[from] AssetError),
}

/// A sound name resolved either through a soundscript or directly to a wave.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedSound {
    /// Name as requested (soundscript name or raw path).
    pub source_name: String,
    pub channel: SoundChannel,
    pub volume: (f32, f32),
    /// Pitch ratio range (1.0 = normal speed).
    pub pitch_ratio: (f32, f32),
    /// Max audible distance; `0.0` means no attenuation.
    pub max_distance: f32,
    /// Soundscript `"looping"` flag (false for raw waves/default scripts).
    pub looping: bool,
    /// Normalised `sound/...` wave paths (one or more for `rndwave`).
    pub waves: Vec<String>,
    /// True when resolved from a soundscript entry.
    pub from_script: bool,
}

impl ResolvedSound {
    pub fn from_script(script: &SoundScript) -> Self {
        let pitch = script.pitch_ratio_range();
        Self {
            source_name: script.name.clone(),
            channel: script.channel,
            volume: script.volume,
            pitch_ratio: pitch,
            max_distance: script.max_distance(),
            looping: script.looping,
            waves: script.waves.clone(),
            from_script: true,
        }
    }

    pub fn from_wave(requested: &str, wave: String) -> Self {
        Self {
            source_name: requested.to_string(),
            channel: SoundChannel::Auto,
            volume: (1.0, 1.0),
            pitch_ratio: (1.0, 1.0),
            max_distance: DEFAULT_MAX_DISTANCE,
            looping: false,
            waves: vec![wave],
            from_script: false,
        }
    }

    /// Expand `$gender01`/`$gender` placeholders in every candidate wave path
    /// to the shipped directory spelling for `gender`.
    pub fn expand_placeholders(&mut self, gender: CitizenGender) {
        for wave in &mut self.waves {
            *wave = expand_voice_placeholders(wave, gender);
        }
    }
}

struct CacheEntry {
    data: Arc<SoundData>,
    bytes: usize,
    last_used: u64,
}

/// Statistics snapshot for diagnostics/tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    pub entries: usize,
    pub total_bytes: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub loads: u64,
    pub evictions: u64,
}

/// Bounded cache of decoded sounds. Evicts least-recently-used entries until
/// the new entry fits; a single sound larger than `max_bytes` is still
/// returned to the caller but not retained.
pub struct SoundCache {
    max_bytes: usize,
    entries: HashMap<String, CacheEntry>,
    total_bytes: usize,
    clock: u64,
    hits: u64,
    misses: u64,
    loads: u64,
    evictions: u64,
}

impl SoundCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            entries: HashMap::new(),
            total_bytes: 0,
            clock: 0,
            hits: 0,
            misses: 0,
            loads: 0,
            evictions: 0,
        }
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            entries: self.entries.len(),
            total_bytes: self.total_bytes,
            max_bytes: self.max_bytes,
            hits: self.hits,
            misses: self.misses,
            loads: self.loads,
            evictions: self.evictions,
        }
    }

    pub fn get(&mut self, key: &str) -> Option<Arc<SoundData>> {
        self.clock = self.clock.wrapping_add(1);
        let clock = self.clock;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.last_used = clock;
            self.hits += 1;
            return Some(Arc::clone(&entry.data));
        }
        self.misses += 1;
        None
    }

    /// Insert decoded sound under `key`. Returns the same `Arc` for chaining.
    pub fn insert(&mut self, key: String, data: Arc<SoundData>) -> Arc<SoundData> {
        let bytes = data.memory_bytes();
        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        if bytes > self.max_bytes {
            // Too large to cache; caller still owns the returned Arc.
            return data;
        }
        while self.total_bytes + bytes > self.max_bytes {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| k.clone());
            let Some(victim) = victim else {
                break;
            };
            if let Some(old) = self.entries.remove(&victim) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
                self.evictions += 1;
            }
        }
        self.clock = self.clock.wrapping_add(1);
        let clock = self.clock;
        self.total_bytes += bytes;
        self.entries.insert(
            key,
            CacheEntry {
                data: Arc::clone(&data),
                bytes,
                last_used: clock,
            },
        );
        self.loads += 1;
        data
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }
}

/// Content-backed sound library (scripts, soundscapes, decoded cache).
pub struct AudioLibrary {
    db: AssetDb,
    scripts: SoundScripts,
    soundscapes: Soundscapes,
    sentences: Sentences,
    talker: TalkerScripts,
    cache: Mutex<SoundCache>,
    missing: Mutex<HashSet<String>>,
    decode_failed: Mutex<HashSet<String>>,
}

impl AudioLibrary {
    /// Open the base `hl2` game directory under `content_root` when present.
    /// Mounting `hl2/` directly keeps base-game soundscripts/soundscapes
    /// from being shadowed by episodic/lostcoast VPK overrides (e.g.
    /// `lostcoast_pak_dir.vpk` ships a cut-down `soundscapes_manifest.txt`).
    pub fn open(content_root: impl AsRef<Path>) -> Result<Self, AudioLibraryError> {
        let content_root = content_root.as_ref();
        let mount_root = if content_root.join("hl2").is_dir() {
            content_root.join("hl2")
        } else {
            content_root.to_path_buf()
        };
        let db = AssetDb::open(mount_root)?;
        Ok(Self::from_db(db, DEFAULT_CACHE_BYTES))
    }

    pub fn from_db(db: AssetDb, cache_bytes: usize) -> Self {
        let scripts = SoundScripts::load_from_db(&db);
        let soundscapes = Soundscapes::load_from_db(&db);
        let sentences = Sentences::load_from_db(&db);
        let talker = TalkerScripts::load_from_db(&db);
        Self {
            db,
            scripts,
            soundscapes,
            sentences,
            talker,
            cache: Mutex::new(SoundCache::new(cache_bytes)),
            missing: Mutex::new(HashSet::new()),
            decode_failed: Mutex::new(HashSet::new()),
        }
    }

    pub fn db(&self) -> &AssetDb {
        &self.db
    }

    pub fn scripts(&self) -> &SoundScripts {
        &self.scripts
    }

    pub fn soundscapes(&self) -> &Soundscapes {
        &self.soundscapes
    }

    pub fn sentences(&self) -> &Sentences {
        &self.sentences
    }

    pub fn talker(&self) -> &TalkerScripts {
        &self.talker
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .stats()
    }

    /// Number of distinct missing/failed assets logged so far.
    pub fn missing_count(&self) -> usize {
        self.missing
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
            + self
                .decode_failed
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len()
    }

    pub fn read_asset(&self, path: &str) -> Option<Vec<u8>> {
        self.db.read(path).ok()
    }

    /// Read raw bytes of a wave path (normalised or relative); `None` if
    /// absent. Used by tests and diagnostics.
    pub fn read_wave_bytes(&self, wave: &str) -> Option<Vec<u8>> {
        let path = normalize_wave_path(wave)?;
        self.db.read(&path).ok()
    }

    /// Resolve a soundscript name or raw wave path.
    ///
    /// Resolution order:
    /// 1. exact soundscript entry (case-insensitive), if it has waves;
    /// 2. raw path if the name contains `/`/`\` or ends in a known audio
    ///    extension (`foo.wav`, `*vo/...`, `sound/doors/x.wav`).
    pub fn resolve(&self, name: &str) -> Option<ResolvedSound> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(script) = self.scripts.get(trimmed) {
            if !script.waves.is_empty() {
                return Some(ResolvedSound::from_script(script));
            }
        }
        let lower = trimmed.to_ascii_lowercase();
        let looks_like_path = trimmed.contains('/')
            || trimmed.contains('\\')
            || lower.ends_with(".wav")
            || lower.ends_with(".mp3")
            || lower.ends_with(".ogg");
        if looks_like_path {
            let wave = normalize_wave_path(trimmed)?;
            return Some(ResolvedSound::from_wave(trimmed, wave));
        }
        None
    }

    /// Resolve a sound name and expand voice placeholders for `gender`.
    pub fn resolve_for_gender(&self, name: &str, gender: CitizenGender) -> Option<ResolvedSound> {
        let mut resolved = self.resolve(name)?;
        resolved.expand_placeholders(gender);
        Some(resolved)
    }

    /// Decode (or fetch from cache) a normalised wave path at `target_rate`.
    /// Missing files and decode failures are reported once on stderr.
    pub fn load_wave(&self, wave: &str, target_rate: u32) -> Option<Arc<SoundData>> {
        let path = normalize_wave_path(wave)?;
        let rate = target_rate.max(1);
        let key = format!("{path}@{rate}");
        if let Some(cached) = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&key)
        {
            return Some(cached);
        }
        let bytes = match self.db.read(&path) {
            Ok(bytes) => bytes,
            Err(_) => {
                let mut missing = self
                    .missing
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if missing.insert(path.clone()) {
                    eprintln!("[audio] missing sound asset: {path}");
                }
                return None;
            }
        };
        let decoded = match decode_audio(&bytes).and_then(|d| {
            let samples = to_stereo_at_rate(&d, rate)?;
            Ok(SoundData {
                sample_rate: rate,
                samples,
                source_rate: d.sample_rate,
                source_channels: d.channels,
            })
        }) {
            Ok(data) => Arc::new(data),
            Err(err) => {
                let mut failed = self
                    .decode_failed
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if failed.insert(path.clone()) {
                    eprintln!("[audio] failed to decode {path}: {err}");
                }
                return None;
            }
        };
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Some(cache.insert(key, decoded))
    }

    /// Decode raw bytes as a stereo [`SoundData`] at `target_rate`.
    pub fn decode_wave_bytes(bytes: &[u8], target_rate: u32) -> Result<SoundData, String> {
        let decoded = decode_audio(bytes).map_err(|e| e.to_string())?;
        let rate = target_rate.max(1);
        let samples = to_stereo_at_rate(&decoded, rate).map_err(|e| e.to_string())?;
        Ok(SoundData {
            sample_rate: rate,
            samples,
            source_rate: decoded.sample_rate,
            source_channels: decoded.channels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy(frames: usize) -> Arc<SoundData> {
        Arc::new(SoundData::from_stereo(vec![0.1; frames * 2], 48_000))
    }

    #[test]
    fn sound_cache_hits_bounds_memory_and_evicts_lru() {
        let probe = dummy(100);
        let one = probe.memory_bytes();
        // Room for exactly two entries; a third forces one eviction.
        let max = one * 2 + one / 2;
        let mut cache = SoundCache::new(max);
        let a = dummy(100);
        let b = dummy(100);
        let c = dummy(100);
        cache.insert("a".to_string(), a.clone());
        cache.insert("b".to_string(), b.clone());
        assert_eq!(cache.stats().entries, 2);
        assert_eq!(cache.stats().total_bytes, one * 2);
        // Touch "a" so "b" becomes least-recently-used.
        assert!(cache.get("a").is_some());
        assert_eq!(cache.stats().hits, 1);
        cache.insert("c".to_string(), c.clone());
        let stats = cache.stats();
        assert!(stats.total_bytes <= stats.max_bytes, "{stats:?}");
        assert_eq!(stats.evictions, 1, "{stats:?}");
        assert!(cache.contains("a"), "LRU keeps recently used a");
        assert!(!cache.contains("b"), "least recently used b evicted");
        assert!(cache.contains("c"));
        // Missing lookups count as misses.
        let misses_before = cache.stats().misses;
        assert!(cache.get("missing").is_none());
        assert_eq!(cache.stats().misses, misses_before + 1);
        // Oversized single entry is returned but not retained.
        let huge = Arc::new(SoundData::from_stereo(vec![0.0; 64 * 1024], 48_000));
        assert!(huge.memory_bytes() > max);
        let returned = cache.insert("huge".to_string(), huge);
        assert_eq!(returned.frames(), 32 * 1024);
        assert!(!cache.contains("huge"));
    }
}
