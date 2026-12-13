//! `HL2_DIR` gating helpers.
//!
//! Thin wrappers read the process environment and delegate to pure parsers
//! ([`hl2_dir_from`]), so the logic is unit-tested without mutating global
//! state in parallel tests. The `SKIP:` printing here is the one deliberate
//! exception to the workspace "no `println!` in libraries" rule: it is the
//! documented skip signal for gated tests (`docs/CRATE_MAP.md` §9.2).

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// Environment variable naming the root of the user's Half-Life 2 install.
pub const HL2_DIR_ENV_VAR: &str = "HL2_DIR";

/// Pure parser behind [`hl2_dir`]: `None` and empty values mean "unset".
fn hl2_dir_from(value: Option<&OsStr>) -> Option<PathBuf> {
    match value {
        Some(value) if !value.is_empty() => Some(PathBuf::from(value)),
        _ => None,
    }
}

/// The `HL2_DIR` value as a path, if set and non-empty.
///
/// No filesystem access: the directory is not checked for existence here.
/// Use [`require_hl2_dir`] in tests that need a real content root.
pub fn hl2_dir() -> Option<PathBuf> {
    hl2_dir_from(std::env::var_os(HL2_DIR_ENV_VAR).as_deref())
}

/// Pure existence gate behind [`require_hl2_dir`]'s present-but-missing case.
fn require_existing_dir(dir: PathBuf) -> Option<PathBuf> {
    if dir.is_dir() {
        Some(dir)
    } else {
        println!("SKIP: HL2_DIR not found: {}", dir.display());
        None
    }
}

/// [`hl2_dir`], gated on the path actually being a directory.
///
/// Returns `None` — after printing a one-line skip note — when `HL2_DIR` is
/// unset/empty or does not name an existing directory. The intended test
/// pattern, which passes (skips) in CI:
///
/// ```no_run
/// let Some(hl2_dir) = testkit::require_hl2_dir() else {
///     return; // SKIPPED: no local HL2 install on this machine
/// };
/// let map = hl2_dir.join("hl2/maps/d1_trainstation_01.bsp");
/// ```
pub fn require_hl2_dir() -> Option<PathBuf> {
    match hl2_dir() {
        Some(dir) => require_existing_dir(dir),
        None => {
            println!("SKIP: HL2_DIR not set");
            None
        }
    }
}

/// Pure join behind [`maps_dir`]: `<root>/hl2/maps`.
fn maps_dir_under(root: &Path) -> PathBuf {
    root.join("hl2").join("maps")
}

/// `<HL2_DIR>/hl2/maps`, if `HL2_DIR` is set. Existence is not checked;
/// [`require_hl2_dir`] is the existence gate for tests.
pub fn maps_dir() -> Option<PathBuf> {
    hl2_dir().map(|root| maps_dir_under(&root))
}

/// Pure join behind [`content_path`].
fn content_under(root: &Path, rel: &str) -> PathBuf {
    root.join(rel)
}

/// `HL2_DIR` joined with a content-relative path (e.g.
/// `content_path("hl2/maps/d1_trainstation_01.bsp")`), if `HL2_DIR` is set.
pub fn content_path(rel: &str) -> Option<PathBuf> {
    hl2_dir().map(|root| content_under(&root, rel))
}

/// The canonical one-line skip message printed by [`skip_note`].
pub fn skip_message(test_name: &str) -> String {
    format!("SKIP: {test_name}: HL2_DIR not set")
}

/// Print the canonical skip note for a gated test (the test then returns
/// normally, so the suite still passes without content).
pub fn skip_note(test_name: &str) {
    println!("{}", skip_message(test_name));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::sync::Mutex;

    #[test]
    fn hl2_dir_from_unset_and_empty_are_none() {
        assert_eq!(hl2_dir_from(None), None);
        assert_eq!(hl2_dir_from(Some(OsStr::new(""))), None);
    }

    #[test]
    fn hl2_dir_from_value_is_path_verbatim() {
        let value = OsStr::new("/games/Half-Life 2");
        assert_eq!(
            hl2_dir_from(Some(value)),
            Some(PathBuf::from("/games/Half-Life 2"))
        );
        // Relative values pass through untouched; existence is require's job.
        assert_eq!(
            hl2_dir_from(Some(OsStr::new("hl2"))),
            Some(PathBuf::from("hl2"))
        );
    }

    #[test]
    fn maps_and_content_joins_under_root() {
        let root = Path::new("/games/Half-Life 2");
        assert_eq!(
            maps_dir_under(root),
            PathBuf::from("/games/Half-Life 2/hl2/maps")
        );
        assert_eq!(
            content_under(root, "hl2/maps/d1_trainstation_01.bsp"),
            PathBuf::from("/games/Half-Life 2/hl2/maps/d1_trainstation_01.bsp")
        );
    }

    #[test]
    fn require_existing_dir_accepts_existing_rejects_missing() {
        let existing = std::env::temp_dir();
        assert_eq!(require_existing_dir(existing.clone()), Some(existing));

        let missing = std::env::temp_dir().join("testkit-definitely-not-a-real-hl2-dir");
        assert!(!missing.exists());
        assert_eq!(require_existing_dir(missing), None);
    }

    #[test]
    fn skip_message_format_is_stable() {
        assert_eq!(
            skip_message("load_real_map"),
            "SKIP: load_real_map: HL2_DIR not set"
        );
    }

    /// Serializes the one test in this binary that touches the real process
    /// environment. Every other test uses the pure helpers above and never
    /// reads `HL2_DIR`, so no concurrent reader can observe a torn value.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// Restores the previous `HL2_DIR` value on drop, including on panic.
    #[allow(unsafe_code)]
    struct EnvGuard(Option<OsString>);

    #[allow(unsafe_code)]
    impl EnvGuard {
        fn set(value: &str) -> Self {
            let previous = std::env::var_os(HL2_DIR_ENV_VAR);
            // SAFETY: caller holds ENV_LOCK, and no other test in this binary
            // reads the environment (pure helpers only), so this mutation is
            // not racing any concurrent access.
            unsafe { std::env::set_var(HL2_DIR_ENV_VAR, value) };
            Self(previous)
        }
    }

    #[allow(unsafe_code)]
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            // SAFETY: the guard is dropped while ENV_LOCK is still held by
            // the owning test (field order keeps the lock alive), so this
            // restore is serialized exactly like the mutation above.
            unsafe {
                match &self.0 {
                    Some(value) => std::env::set_var(HL2_DIR_ENV_VAR, value),
                    None => std::env::remove_var(HL2_DIR_ENV_VAR),
                }
            }
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn hl2_dir_reads_env_var_and_restores() {
        let _lock = ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        {
            let _guard = EnvGuard::set("/games/Half-Life 2");
            assert_eq!(hl2_dir(), Some(PathBuf::from("/games/Half-Life 2")));
            assert_eq!(
                maps_dir(),
                Some(PathBuf::from("/games/Half-Life 2/hl2/maps"))
            );
            assert_eq!(
                content_path("hl2/maps/d1_trainstation_01.bsp"),
                Some(PathBuf::from(
                    "/games/Half-Life 2/hl2/maps/d1_trainstation_01.bsp"
                ))
            );
        }

        {
            let _guard = EnvGuard::set("");
            assert_eq!(hl2_dir(), None);
            assert_eq!(maps_dir(), None);
            assert_eq!(content_path("hl2/maps/x.bsp"), None);
        }
        // Both guards dropped: the environment is back to its original state.
    }
}
