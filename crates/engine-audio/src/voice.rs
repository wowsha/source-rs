//! Voice-line helpers. HL2 ships G-Man lines as loose VPK WAVs under
//! `sound/vo/gman_misc/` (gman_02..04, gman_riseshine) and
//! `sound/vo/citadel/gman_exit01..10.wav`; the soundscript names
//! `npc_gman.welcome` / `npc_gman.finished` reference cut-content files that
//! are not shipped, so they alias to shipped lines here.
//!
//! `play_voice("GMan_Exit03")`, `play_voice("GMan_Welcome")` or
//! `play_voice("GMan_02")` are the stable public voice API for intro/outro
//! sequences and `scripted_sentence`-style triggers.
//!
//! HL2 voice soundscripts use `$gender01` placeholders (for example
//! `*vo/npc/$gender01/pain01.wav`). The shipped VO VPK contains matching
//! `male01/` and `female01/` directories under `sound/vo/npc/`, so callers
//! pass a [`CitizenGender`] to [`expand_voice_placeholders`] before loading
//! the wave. Talker scene paths use the same placeholder for
//! `scenes/npc/$gender01/*.vcd`.

/// Shipped citizen voice directory variant used for `$gender01` placeholders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CitizenGender {
    #[default]
    Male,
    Female,
}

impl CitizenGender {
    /// Directory name under `sound/vo/npc/` / `scenes/npc/`.
    pub fn dir_name(self) -> &'static str {
        match self {
            Self::Male => "male01",
            Self::Female => "female01",
        }
    }

    /// Short name used by the `$gender` placeholder.
    pub fn short_name(self) -> &'static str {
        match self {
            Self::Male => "male",
            Self::Female => "female",
        }
    }

    /// Parse entity/model/script spellings like `female`, `female01`,
    /// `male_02`, `F`, etc. Returns `None` for unrecognised values.
    pub fn parse(raw: &str) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return None;
        }
        if lower.starts_with('f') || lower == "1" || lower == "woman" {
            Some(Self::Female)
        } else if lower.starts_with('m') || lower == "0" || lower == "man" {
            Some(Self::Male)
        } else {
            None
        }
    }

    /// Deterministic gender from an entity id / name hash. Used when map
    /// content does not author an explicit gender key.
    pub fn from_seed(seed: u64) -> Self {
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        if (x >> 63) == 0 {
            Self::Male
        } else {
            Self::Female
        }
    }
}

/// Replace HL2 voice placeholders (`$gender01`, `$gender`) with the shipped
/// directory/short spelling for `gender`.
pub fn expand_voice_placeholders(text: &str, gender: CitizenGender) -> String {
    if !text.contains('$') {
        return text.to_string();
    }
    let mut out = text.replace("$gender01", gender.dir_name());
    out = out.replace("$GENDER01", gender.dir_name());
    out = out.replace("$gender", gender.short_name());
    out = out.replace("$GENDER", gender.short_name());
    out
}

/// `(alias, normalised wave path)` for every shipped G-Man line.
pub const GMAN_VOICE_ALIASES: &[(&str, &str)] = &[
    ("GMan_02", "sound/vo/gman_misc/gman_02.wav"),
    ("GMan_03", "sound/vo/gman_misc/gman_03.wav"),
    ("GMan_04", "sound/vo/gman_misc/gman_04.wav"),
    ("GMan_RiseShine", "sound/vo/gman_misc/gman_riseshine.wav"),
    // Cut-content script names fall back to shipped lines.
    ("GMan_Welcome", "sound/vo/gman_misc/gman_02.wav"),
    ("GMan_Finished", "sound/vo/gman_misc/gman_riseshine.wav"),
    ("npc_gman.welcome", "sound/vo/gman_misc/gman_02.wav"),
    ("npc_gman.finished", "sound/vo/gman_misc/gman_riseshine.wav"),
    ("GMan_Exit01", "sound/vo/citadel/gman_exit01.wav"),
    ("GMan_Exit02", "sound/vo/citadel/gman_exit02.wav"),
    ("GMan_Exit03", "sound/vo/citadel/gman_exit03.wav"),
    ("GMan_Exit04", "sound/vo/citadel/gman_exit04.wav"),
    ("GMan_Exit05", "sound/vo/citadel/gman_exit05.wav"),
    ("GMan_Exit06", "sound/vo/citadel/gman_exit06.wav"),
    ("GMan_Exit07", "sound/vo/citadel/gman_exit07.wav"),
    ("GMan_Exit08", "sound/vo/citadel/gman_exit08.wav"),
    ("GMan_Exit09", "sound/vo/citadel/gman_exit09.wav"),
    ("GMan_Exit10", "sound/vo/citadel/gman_exit10.wav"),
];

/// Deterministic G-Man line cycle used for map `npc_gman` sightings and the
/// console `gman` command (all aliases resolve to shipped WAVs).
pub const GMAN_CYCLE: &[&str] = &[
    "GMan_02",
    "GMan_03",
    "GMan_04",
    "GMan_RiseShine",
    "GMan_Exit01",
    "GMan_Exit02",
    "GMan_Exit03",
    "GMan_Exit04",
    "GMan_Exit05",
    "GMan_Exit06",
    "GMan_Exit07",
    "GMan_Exit08",
    "GMan_Exit09",
    "GMan_Exit10",
];

/// Resolve a G-Man voice alias (case-insensitive) to a shipped wave path.
pub fn gman_alias_wave(name: &str) -> Option<&'static str> {
    let needle = name.trim().to_ascii_lowercase();
    GMAN_VOICE_ALIASES
        .iter()
        .find(|(alias, _)| alias.to_ascii_lowercase() == needle)
        .map(|(_, wave)| *wave)
}

/// Alias for the `index`-th G-Man line (wraps).
pub fn gman_cycle_alias(index: usize) -> &'static str {
    GMAN_CYCLE[index % GMAN_CYCLE.len()]
}

/// True if `name` looks like a G-Man voice line/alias.
pub fn is_gman_voice(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.starts_with("gman") || lower.contains("gman_") || lower.starts_with("npc_gman.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gman_aliases_are_case_insensitive_and_shipped_only() {
        assert_eq!(
            gman_alias_wave("GMan_Exit03"),
            Some("sound/vo/citadel/gman_exit03.wav")
        );
        assert_eq!(
            gman_alias_wave("gman_welcome"),
            Some("sound/vo/gman_misc/gman_02.wav")
        );
        assert_eq!(
            gman_alias_wave("GMAN_RISESHINE"),
            Some("sound/vo/gman_misc/gman_riseshine.wav")
        );
        assert_eq!(gman_alias_wave("GMan_99"), None);
        assert!(is_gman_voice("GMan_04"));
        assert!(is_gman_voice("npc_gman.welcome"));
        assert!(!is_gman_voice("Weapon_Pistol.Single"));
        // Every cycle entry resolves.
        for i in 0..GMAN_CYCLE.len() {
            let alias = gman_cycle_alias(i);
            assert!(gman_alias_wave(alias).is_some(), "alias {alias}");
        }
        // No alias references cut-content files.
        for (alias, wave) in GMAN_VOICE_ALIASES {
            assert!(wave.starts_with("sound/vo/"), "{alias}");
            assert!(!wave.contains("welcome_ladies") && !wave.contains("finished.wav"));
        }
    }

    #[test]
    fn citizen_gender_placeholders_expand_to_shipped_voice_dirs() {
        assert_eq!(
            expand_voice_placeholders("sound/vo/npc/$gender01/pain01.wav", CitizenGender::Male),
            "sound/vo/npc/male01/pain01.wav"
        );
        assert_eq!(
            expand_voice_placeholders("scenes/npc/$gender01/hi01.vcd", CitizenGender::Female),
            "scenes/npc/female01/hi01.vcd"
        );
        assert_eq!(
            expand_voice_placeholders(
                "closecaption/testcommands_$gender.wav",
                CitizenGender::Female
            ),
            "closecaption/testcommands_female.wav"
        );
        assert_eq!(
            expand_voice_placeholders("sound/voices/plain.wav", CitizenGender::Female),
            "sound/voices/plain.wav"
        );
        assert_eq!(
            CitizenGender::parse("female01"),
            Some(CitizenGender::Female)
        );
        assert_eq!(CitizenGender::parse("male_02"), Some(CitizenGender::Male));
        assert_eq!(CitizenGender::parse("robotic"), None);
        // Deterministic seed assignment yields both variants across ids.
        let variants: std::collections::HashSet<_> =
            (0..16u64).map(CitizenGender::from_seed).collect();
        assert_eq!(variants.len(), 2);
        assert_eq!(CitizenGender::from_seed(7), CitizenGender::from_seed(7));
    }
}
