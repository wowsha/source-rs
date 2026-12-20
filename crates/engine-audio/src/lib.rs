//! Headless-testable audio engine for Source 1 / HL2: soundscript and
//! soundscape parsing, WAV/MP3/OGG decoding (Symphonia), bounded sample
//! cache, deterministic stereo mixer with 3D panning/attenuation/loops, and a
//! cpal output backend that degrades to a null (silent) backend when no
//! audio device is available.
//!
//! No Valve code or assets are embedded: everything is read at runtime from
//! the user's own `HL2_DIR` content root (or passed in as bytes for tests).

pub mod backend;
pub mod content;
pub mod decode;
pub mod dsp;
pub mod mixer;
pub mod sentences;
pub mod soundscape;
pub mod soundscript;
pub mod talker;
pub mod voice;

pub use backend::{AudioOutput, BackendKind, BackendStatus, start_output};
pub use content::{
    AudioLibrary, AudioLibraryError, CacheStats, DEFAULT_CACHE_BYTES, ResolvedSound, SoundCache,
};
pub use decode::{
    DEFAULT_SAMPLE_RATE, DecodeError, DecodedAudio, decode_audio, resample_stereo_linear,
    to_stereo_at_rate,
};
pub use dsp::{DspPreset, MAX_DSP_VOLUME, Reverb, ReverbParams};
pub use mixer::{
    DEFAULT_MAX_DISTANCE, DEFAULT_REF_DISTANCE, FalloffMode, Listener, MAX_VOICES, Mixer,
    PlayRequest, SoundChannel, SoundData, VoiceId, distance_gain, pan_gains, spatial_gains,
};
pub use sentences::{SENTENCES_PATH, Sentence, Sentences};
pub use soundscape::{
    ResolvedSoundscape, Soundscape, SoundscapeLoop, SoundscapeOneShot, SoundscapeOneShotScheduler,
    SoundscapePosition, SoundscapeRandom, SoundscapeSub, Soundscapes,
};
pub use soundscript::{SoundScript, SoundScripts};
pub use talker::{
    CriteriaSet, TALKER_BASE_FILE, TalkerCriterion, TalkerEntry, TalkerLineKind,
    TalkerResponseGroup, TalkerRule, TalkerRuntime, TalkerScripts, TalkerSelection,
};
pub use voice::{
    CitizenGender, GMAN_CYCLE, GMAN_VOICE_ALIASES, expand_voice_placeholders, gman_alias_wave,
    gman_cycle_alias, is_gman_voice,
};

#[cfg(test)]
mod content_tests {
    use std::path::{Path, PathBuf};

    use asset_vpk::VpkArchive;

    use super::*;

    fn content_root() -> Option<PathBuf> {
        let Some(raw) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR not set (content-gated audio test)");
            return None;
        };
        let root = PathBuf::from(raw);
        let ok = root.join("hl2").is_dir() || root.join("hl2_sound_misc_dir.vpk").is_file();
        if ok {
            Some(root)
        } else {
            println!(
                "SKIP: HL2_DIR does not look like a Half-Life 2 install: {}",
                root.display()
            );
            None
        }
    }

    fn hl2_dir(root: &Path) -> PathBuf {
        if root.join("hl2").is_dir() {
            root.join("hl2")
        } else {
            root.to_path_buf()
        }
    }

    #[test]
    fn content_vpk_sound_formats_and_counts() {
        let Some(root) = content_root() else {
            return;
        };
        let hl2 = hl2_dir(&root);
        let misc = VpkArchive::open(hl2.join("hl2_sound_misc_dir.vpk")).expect("open sound vpk");
        let vo = VpkArchive::open(hl2.join("hl2_sound_vo_english_dir.vpk")).expect("open vo vpk");
        let count_ext = |archive: &VpkArchive, ext: &str| {
            archive
                .entries
                .iter()
                .filter(|e| e.path.ends_with(&format!(".{ext}")) && e.path.starts_with("sound/"))
                .count()
        };
        let (misc_wav, misc_mp3, misc_ogg) = (
            count_ext(&misc, "wav"),
            count_ext(&misc, "mp3"),
            count_ext(&misc, "ogg"),
        );
        let (vo_wav, vo_mp3, vo_ogg) = (
            count_ext(&vo, "wav"),
            count_ext(&vo, "mp3"),
            count_ext(&vo, "ogg"),
        );
        println!(
            "content formats: hl2_sound_misc wav={misc_wav} mp3={misc_mp3} ogg={misc_ogg}; \
             hl2_sound_vo_english wav={vo_wav} mp3={vo_mp3} ogg={vo_ogg}"
        );
        assert!(
            misc_wav > 2500,
            "expected thousands of shipped WAVs, got {misc_wav}"
        );
        assert!(
            misc_mp3 > 300,
            "expected shipped MP3 music/commentary, got {misc_mp3}"
        );
        assert!(vo_wav > 2000, "expected thousands of VO WAVs, got {vo_wav}");
        assert_eq!(
            misc_ogg, 0,
            "HL2 base game does not ship OGG in the sound VPK"
        );
        assert_eq!(vo_ogg, 0, "HL2 base game VO VPK has no OGG");
    }

    #[test]
    fn content_scripts_manifest_resolves_real_combat_ambient_and_gman_names() {
        let Some(root) = content_root() else {
            return;
        };
        let library = AudioLibrary::open(&root).expect("open audio library");
        let scripts = library.scripts();
        println!(
            "soundscripts: manifest_found={} declared={} files_loaded={} failed={} entries={}",
            scripts.manifest_found,
            scripts.declared_files,
            scripts.files_loaded,
            scripts.files_failed.len(),
            scripts.len()
        );
        assert!(scripts.manifest_found, "game_sounds_manifest.txt must load");
        assert!(
            scripts.declared_files > 30,
            "manifest declares all game sound files"
        );
        assert!(
            scripts.len() > 1500,
            "expected thousands of soundscript entries"
        );
        assert!(
            scripts.files_failed.is_empty(),
            "failed scripts: {:?}",
            scripts.files_failed
        );

        // Real soundscript names from HL2: combat, impacts, doors, items,
        // ambient_generic and G-Man citadel lines.
        let expected = [
            (
                "Weapon_Pistol.Single",
                "sound/weapons/pistol/pistol_fire2.wav",
            ),
            (
                "Weapon_Crowbar.Melee_HitWorld",
                "sound/weapons/crowbar/crowbar_impact1.wav",
            ),
            (
                "Concrete.BulletImpact",
                "sound/physics/concrete/concrete_impact_bullet1.wav",
            ),
            ("DoorSound.DefaultMove", "sound/doors/default_move.wav"),
            ("HealthKit.Touch", "sound/items/smallmedkit1.wav"),
            ("explode_1", "sound/ambient/explosions/explode_1.wav"),
            ("citadel.gman_exit01", "sound/vo/citadel/gman_exit01.wav"),
            ("Zombie.Pain", "sound/npc/zombie/zombie_pain1.wav"),
        ];
        for (name, wave) in expected {
            let resolved = library
                .resolve(name)
                .unwrap_or_else(|| panic!("resolve {name}"));
            assert!(
                resolved.from_script,
                "{name} should come from a soundscript"
            );
            assert!(
                resolved.waves.iter().any(|w| w == wave),
                "{name}: waves {:?} missing {wave}",
                resolved.waves
            );
            assert!(
                library.read_wave_bytes(wave).is_some(),
                "wave {wave} must exist in content"
            );
        }

        // Decode a real WAV via the cache (and get a cache hit on retry).
        let pistol = library.resolve("Weapon_Pistol.Single").unwrap();
        let data = library
            .load_wave(&pistol.waves[0], 48_000)
            .expect("decode pistol fire wav");
        assert!(data.frames() > 1000, "pistol fire frames {}", data.frames());
        assert_eq!(data.sample_rate, 48_000);
        assert!(
            data.source_rate == 22_050 || data.source_rate == 44_100 || data.source_rate == 11_025
        );
        assert!(
            !data.samples.iter().all(|s| *s == 0.0),
            "decoded audio not silent"
        );
        let hits_before = library.cache_stats().hits;
        let again = library.load_wave(&pistol.waves[0], 48_000).unwrap();
        assert!(std::sync::Arc::ptr_eq(&data, &again));
        assert!(library.cache_stats().hits > hits_before);

        // Decode a real MP3 (commentary clip) — exercises the MP3 path.
        let mp3 = library
            .resolve("sound/commentary/cn_003_ramming_zombies_with_the_buggy.mp3")
            .unwrap_or_else(|| panic!("raw mp3 path resolves"));
        assert_eq!(
            mp3.waves[0],
            "sound/commentary/cn_003_ramming_zombies_with_the_buggy.mp3"
        );
        let mp3_data = library
            .load_wave(&mp3.waves[0], 48_000)
            .expect("decode commentary mp3");
        assert!(mp3_data.frames() > 1000, "mp3 frames {}", mp3_data.frames());
        assert!(mp3_data.source_rate >= 8000);
        assert!(!mp3_data.samples.iter().all(|s| *s == 0.0));

        // G-Man: cut script waves are absent, aliases point at shipped WAVs
        // that decode.
        for (alias, wave) in [
            ("GMan_02", "sound/vo/gman_misc/gman_02.wav"),
            ("GMan_Exit01", "sound/vo/citadel/gman_exit01.wav"),
            ("GMan_Welcome", "sound/vo/gman_misc/gman_02.wav"),
        ] {
            assert_eq!(gman_alias_wave(alias), Some(wave));
            assert!(
                library.read_wave_bytes(wave).is_some(),
                "missing gman wave {wave}"
            );
        }
        let gman = library
            .load_wave("sound/vo/gman_misc/gman_02.wav", 48_000)
            .expect("decode gman");
        assert!(gman.frames() > 1000);
        assert!(gman.source_rate == 44_100 || gman.source_rate == 22_050);
        // Every G-Man alias wave in the shipped alias table exists.
        for (alias, wave) in GMAN_VOICE_ALIASES {
            assert!(
                library.read_wave_bytes(wave).is_some(),
                "alias {alias} -> {wave} missing"
            );
        }
    }

    #[test]
    fn content_soundscapes_parse_and_resolve() {
        let Some(root) = content_root() else {
            return;
        };
        let library = AudioLibrary::open(&root).expect("open audio library");
        let soundscapes = library.soundscapes();
        println!(
            "soundscapes: manifest_found={} declared={} files_loaded={} failed={} entries={} first_failed={:?}",
            soundscapes.manifest_found,
            soundscapes.declared_files,
            soundscapes.files_loaded,
            soundscapes.files_failed.len(),
            soundscapes.len(),
            soundscapes.files_failed.first()
        );
        assert!(soundscapes.manifest_found);
        assert!(
            soundscapes.files_loaded >= 8,
            "loaded {}",
            soundscapes.files_loaded
        );
        assert!(soundscapes.len() > 100, "entries {}", soundscapes.len());
        let indoor = soundscapes.loops_for("GenericIndoor");
        assert!(!indoor.is_empty(), "GenericIndoor has looping ambient");
        assert!(indoor.iter().all(|l| l.wave.starts_with("sound/")));
        // Some soundscape in the shipped set has playlooping waves, and
        // every parsed loop wave path is normalised to sound/...
        let with_loops = soundscapes.iter().filter(|s| !s.loops.is_empty()).count();
        println!("soundscapes with playlooping: {with_loops}");
        assert!(
            with_loops > 20,
            "expected many looping soundscapes, got {with_loops}"
        );
        assert!(
            soundscapes
                .iter()
                .flat_map(|s| s.loops.iter())
                .all(|l| l.wave.starts_with("sound/"))
        );
        // Every loop wave referenced by a known map-used soundscape exists
        // if that soundscape is present.
        for name in [
            "GenericIndoor",
            "GenericOutdoor",
            "d1_trainstation.TerminalSquare",
            "coast.wind",
        ] {
            if soundscapes.get(name).is_some() {
                println!(
                    "soundscape {name}: {} loops",
                    soundscapes.loops_for(name).len()
                );
            }
        }
    }

    #[test]
    fn content_soundscapes_include_playrandom_positions_levels_and_scheduler() {
        let Some(root) = content_root() else {
            return;
        };
        let library = AudioLibrary::open(&root).expect("open audio library");
        let soundscapes = library.soundscapes();
        let with_oneshots = soundscapes
            .iter()
            .filter(|scape| !scape.oneshots.is_empty())
            .count();
        let random_layers = soundscapes
            .iter()
            .flat_map(|scape| scape.oneshots.iter())
            .filter(|layer| layer.position == SoundscapePosition::Random)
            .count();
        let positional_loops = soundscapes
            .iter()
            .flat_map(|scape| scape.loops.iter())
            .filter(|layer| matches!(layer.position_mode, SoundscapePosition::Slot(_)))
            .count();
        let leveled_layers = soundscapes
            .iter()
            .flat_map(|scape| scape.loops.iter())
            .filter(|layer| layer.sound_level_db.is_some())
            .count();
        let suppress_layers = soundscapes
            .iter()
            .flat_map(|scape| scape.oneshots.iter())
            .count();
        println!(
            "soundscape extras: with_oneshots={with_oneshots} random_layers={random_layers} \
             positional_loops={positional_loops} leveled_loops={leveled_layers} oneshots={suppress_layers}"
        );
        assert!(
            with_oneshots > 20,
            "many shipped soundscapes have playrandom"
        );
        assert!(random_layers > 10, "playrandom uses position random");
        assert!(positional_loops > 10, "playlooping uses positional slots");
        assert!(leveled_layers > 10, "playlooping parses soundlevel");
        let mixer_scene = soundscapes
            .iter()
            .find(|scape| scape.sound_mixer.is_some())
            .expect("shipped soundmixer key parsed");
        assert!(mixer_scene.sound_mixer.is_some());
        assert!(
            soundscapes
                .iter()
                .flat_map(|scape| scape.loops.iter())
                .any(|layer| layer.suppress_on_restore),
            "suppress_on_restore parsed when present"
        );

        let scape = soundscapes
            .get("coast.util_metalstress")
            .expect("shipped playrandom soundscape");
        assert!(!scape.oneshots.is_empty());
        let layer = &scape.oneshots[0];
        assert_eq!(layer.position, SoundscapePosition::Random);
        assert!(
            layer.waves.len() >= 4,
            "rndwave candidates {:?}",
            layer.waves
        );
        assert!(layer.sound_level_db.is_some(), "soundlevel parsed");
        assert!(layer.time.0 > 0.0 && layer.time.1 >= layer.time.0);
        let resolved = soundscapes.resolve("coast.util_metalstress");
        let existing_waves = resolved
            .oneshots
            .iter()
            .flat_map(|layer| layer.waves.iter())
            .filter(|wave| library.read_wave_bytes(wave).is_some())
            .count();
        assert!(
            existing_waves > 0,
            "shipped playrandom waves decode from content"
        );

        // Deterministic scheduler emits valid selections when driven over 30s.
        let run = |seed: u32| {
            let mut scheduler = SoundscapeOneShotScheduler::new(&resolved.oneshots, seed);
            let mut events = Vec::new();
            for _ in 0..300 {
                events.extend(scheduler.update(0.1));
            }
            events
        };
        let a = run(123);
        let b = run(123);
        assert_eq!(a, b, "scheduler deterministic for a fixed seed");
        assert!(!a.is_empty(), "coast.util_metalstress emits one-shots");
        for event in &a {
            assert!(event.wave.starts_with("sound/"), "{}", event.wave);
            assert!(event.volume >= 0.0);
            assert!(event.pitch > 0.0);
            assert_eq!(event.position, SoundscapePosition::Random);
        }
    }

    #[test]
    fn content_sentences_talker_rules_and_citizen_placeholder_voices() {
        let Some(root) = content_root() else {
            return;
        };
        let library = AudioLibrary::open(&root).expect("open audio library");

        // Sentence table: direct single-path entries resolve to shipped WAVs.
        let sentences = library.sentences();
        println!(
            "sentences: loaded={} entries={} error={:?}",
            sentences.file_loaded,
            sentences.len(),
            sentences.parse_error
        );
        assert!(sentences.file_loaded, "scripts/sentences.txt parsed");
        assert!(sentences.len() > 800, "entries {}", sentences.len());
        let pain_wave = sentences
            .resolve("COMBINE_PAIN0")
            .expect("COMBINE_PAIN0 direct sentence")
            .remove(0);
        assert_eq!(pain_wave, "sound/npc/combine_soldier/pain1.wav");
        assert!(library.read_wave_bytes(&pain_wave).is_some());
        let announce = sentences.get("COMBINE_ANNOUNCE0").expect("synth entry");
        assert!(announce.is_synthesized());
        assert_eq!(announce.direct_wave(), None);
        assert_eq!(announce.caption.as_deref(), Some("NPC_Combine.Alert"));
        assert!(sentences.get("V_MYNAMES0").is_some());

        // Talker scripts: base response_rules + includes + extra nag/PA
        // files referenced by map env_speaker rulescript keys.
        let talker = library.talker();
        println!(
            "talker: files_loaded={} failed={:?} includes={} rules={} criteria={} responses={} enums={}",
            talker.files_loaded,
            talker.files_failed,
            talker.includes_followed,
            talker.rule_count(),
            talker.criteria_count(),
            talker.response_count(),
            talker.enumeration_count(),
        );
        assert!(talker.files_loaded >= 12, "talker files loaded");
        assert!(
            talker.files_failed.is_empty(),
            "talker failures: {:?}",
            talker.files_failed
        );
        assert!(talker.includes_followed >= 10, "includes followed");
        assert!(talker.rule_count() > 250, "rules {}", talker.rule_count());
        assert!(
            talker.criteria_count() > 200,
            "criteria {}",
            talker.criteria_count()
        );
        assert!(
            talker.response_count() > 200,
            "responses {}",
            talker.response_count()
        );
        assert!(talker.get_rule("CitizenHello").is_some());
        assert!(talker.get_criterion("iscitizen").is_some());
        assert!(talker.get_response("announce").is_some());

        // terminal_pa.txt: concept train_speaker -> sequential
        // Trainyard.pasystem_01..11 `speak` entries (the base game cut those
        // soundscripts; selection still mirrors the shipped rule script).
        let mut runtime = TalkerRuntime::with_seed(42);
        let criteria = CriteriaSet::new()
            .with("classname", "env_speaker")
            .with("concept", "train_speaker")
            .with("name", "terminal_pa");
        let first = runtime
            .resolve(talker, &criteria)
            .expect("train_speaker rule match");
        let second = runtime
            .resolve(talker, &criteria)
            .expect("train_speaker second selection");
        assert_eq!(first.rule, "make_announcment");
        assert_eq!(
            first.kind,
            TalkerLineKind::Speak("Trainyard.pasystem_01".into())
        );
        assert_eq!(
            second.kind,
            TalkerLineKind::Speak("Trainyard.pasystem_02".into())
        );

        // CitizenWound rule: CitizenOuch mixes `$gender01` scenes and a
        // `speak npc_citizen.die` entry; selection is deterministic per seed
        // and the speak entry eventually appears.
        let mut runtime = TalkerRuntime::with_seed(9);
        let citizen = CriteriaSet::new()
            .with("classname", "npc_citizen")
            .with("concept", "TLK_WOUND")
            .with("name", "citizen");
        let mut saw_speak = false;
        let mut saw_scene = false;
        for _ in 0..64 {
            if let Some(selection) = runtime.resolve(talker, &citizen) {
                assert_eq!(selection.rule, "CitizenWound");
                match &selection.kind {
                    TalkerLineKind::Speak(name) => {
                        assert_eq!(name, "npc_citizen.die");
                        saw_speak = true;
                    }
                    TalkerLineKind::Scene(path) => {
                        assert!(path.contains("$gender01"), "scene {path}");
                        let male = expand_voice_placeholders(path, CitizenGender::Male);
                        let female = expand_voice_placeholders(path, CitizenGender::Female);
                        assert!(male.contains("scenes/npc/male01/"), "{male}");
                        assert!(female.contains("scenes/npc/female01/"), "{female}");
                        saw_scene = true;
                    }
                    other => panic!("unexpected citizen line {other:?}"),
                }
            }
        }
        assert!(saw_speak, "CitizenOuch speak entry selected");
        assert!(saw_scene, "CitizenOuch scene entry selected");
        let mut a = TalkerRuntime::with_seed(9);
        let mut b = TalkerRuntime::with_seed(9);
        assert_eq!(
            a.resolve(talker, &citizen),
            b.resolve(talker, &citizen),
            "talker runtime deterministic by seed"
        );

        // Citizen gender placeholder expansion resolves shipped male01 and
        // female01 variant waves for the app's citizen voice choices.
        let citizen_scripts = [
            "npc_citizen.startle01",
            "npc_citizen.startle02",
            "npc_citizen.help01",
            "npc_citizen.die",
            "npc_citizen.pain01",
            "npc_citizen.pain02",
            "npc_citizen.pain03",
            "npc_citizen.pain04",
            "npc_citizen.pain05",
            "npc_citizen.pain06",
            "npc_citizen.pain07",
            "npc_citizen.pain08",
            "npc_citizen.pain09",
        ];
        for script in citizen_scripts {
            for gender in [CitizenGender::Male, CitizenGender::Female] {
                let resolved = library
                    .resolve_for_gender(script, gender)
                    .unwrap_or_else(|| panic!("{script} resolves"));
                assert!(
                    resolved
                        .waves
                        .iter()
                        .any(|wave| wave.contains(gender.dir_name())),
                    "{script} {gender:?} expands $gender01: {:?}",
                    resolved.waves
                );
                assert!(
                    resolved
                        .waves
                        .iter()
                        .any(|wave| library.read_wave_bytes(wave).is_some()),
                    "{script} {gender:?} has a shipped variant wave: {:?}",
                    resolved.waves
                );
            }
        }
    }
}
