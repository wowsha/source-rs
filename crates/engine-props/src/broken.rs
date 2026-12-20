//! Shipped broken-model mapping for destroyed wooden barricades/crates.
//!
//! Mirrors HL2's `prop_data` breakable-model rules (`scripts/propdata.txt`
//! `Wooden.Base` -> `WoodChunks` plus per-model chunk sets shipped in
//! `hl2_misc_dir.vpk`) so destroyed breakables swap to real `.mdl` assets
//! instead of placeholder cubes or vanishing outright.
//!
//! Pure CPU and deterministic: callers pick chunks by `(seed, index)`.

/// Small wooden gibs used by `Wooden.Base` (`WoodChunks` in propdata).
pub const WOOD_GIB_MODELS: &[&str] = &[
    "models/gibs/wood_gib01a.mdl",
    "models/gibs/wood_gib01b.mdl",
    "models/gibs/wood_gib01c.mdl",
    "models/gibs/wood_gib01d.mdl",
    "models/gibs/wood_gib01e.mdl",
];

/// Shipped broken-crate chunks for `wood_crate001a`.
pub const WOOD_CRATE_CHUNKS: &[&str] = &[
    "models/props_junk/wood_crate001a_chunk01.mdl",
    "models/props_junk/wood_crate001a_chunk02.mdl",
    "models/props_junk/wood_crate001a_chunk03.mdl",
    "models/props_junk/wood_crate001a_chunk04.mdl",
    "models/props_junk/wood_crate001a_chunk05.mdl",
    "models/props_junk/wood_crate001a_chunk06.mdl",
    "models/props_junk/wood_crate001a_chunk07.mdl",
    "models/props_junk/wood_crate001a_chunk09.mdl",
];

/// Shipped broken-crate chunks for `item_item_crate` (01,02,05..09 exist).
pub const ITEM_CRATE_CHUNKS: &[&str] = &[
    "models/items/item_item_crate_chunk01.mdl",
    "models/items/item_item_crate_chunk02.mdl",
    "models/items/item_item_crate_chunk05.mdl",
    "models/items/item_item_crate_chunk06.mdl",
    "models/items/item_item_crate_chunk07.mdl",
    "models/items/item_item_crate_chunk08.mdl",
    "models/items/item_item_crate_chunk09.mdl",
];

/// Shipped broken-wood pieces for plank barricades / boards.
pub const WOOD_BOARD_CHUNKS: &[&str] = &[
    "models/props_debris/wood_chunk01a.mdl",
    "models/props_debris/wood_chunk01b.mdl",
    "models/props_debris/wood_chunk01c.mdl",
    "models/props_debris/wood_chunk01d.mdl",
    "models/props_debris/wood_chunk01e.mdl",
    "models/props_debris/wood_chunk01f.mdl",
    "models/props_debris/wood_splinters01a.mdl",
    "models/props_debris/wood_splinters01b.mdl",
    "models/props_debris/wood_splinters01c.mdl",
    "models/props_debris/wood_splinters01d.mdl",
    "models/props_debris/wood_splinters01e.mdl",
];

/// Shipped broken-pallet chunks.
pub const WOOD_PALLET_CHUNKS: &[&str] = &[
    "models/props_junk/wood_pallet001a_chunka.mdl",
    "models/props_junk/wood_pallet001a_chunka1.mdl",
    "models/props_junk/wood_pallet001a_chunka3.mdl",
    "models/props_junk/wood_pallet001a_chunka4.mdl",
    "models/props_junk/wood_pallet001a_chunkb2.mdl",
    "models/props_junk/wood_pallet001a_chunkb3.mdl",
    "models/props_junk/wood_pallet001a_shard01.mdl",
];

/// Shipped broken-crate shell that replaces intact crates after a break.
pub const BROKEN_CRATE_SHELL: &str = "models/props_junk/wood_crate001a_damagedmax.mdl";

/// Which shipped broken-model family a prop uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrokenKind {
    WoodenCrate,
    ItemCrate,
    WoodenBoard,
    WoodenPallet,
    WoodenGeneric,
}

/// Broken-model swap recipe for one breakable prop model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrokenModelSpec {
    pub kind: BrokenKind,
    /// Persistent broken husk/remains model left at the prop pose, if any.
    pub replacement: Option<&'static str>,
    /// Pool of real shipped chunk models for flying/lying debris.
    pub chunks: &'static [&'static str],
    /// Number of chunk debris pieces spawned on break.
    pub chunk_count: usize,
}

impl BrokenModelSpec {
    /// Deterministic chunk model for chunk `index` of a break seeded by `seed`.
    pub fn chunk_model(&self, seed: u32, index: usize) -> Option<&'static str> {
        if self.chunks.is_empty() {
            return None;
        }
        let offset = (seed as usize).wrapping_mul(7) + index.wrapping_mul(3);
        self.chunks.get(offset % self.chunks.len()).copied()
    }

    /// Every model path that must be preloaded for this recipe (persistent
    /// replacement first, then chunk pool).
    pub fn required_models(&self) -> Vec<&'static str> {
        let mut models = Vec::with_capacity(self.chunks.len() + 1);
        if let Some(replacement) = self.replacement {
            models.push(replacement);
        }
        models.extend_from_slice(self.chunks);
        models
    }
}

/// Normalize a model path to forward slashes/lowercase.
pub fn normalize_broken_model_key(model: &str) -> String {
    model.trim().replace('\\', "/").to_ascii_lowercase()
}

/// Broken-model recipe for a breakable prop model, or `None` for non-wooden
/// props (metal/concrete/unknown models keep the legacy placeholder debris).
pub fn broken_model_spec(model: &str) -> Option<BrokenModelSpec> {
    let key = normalize_broken_model_key(model);
    let file = key.rsplit('/').next().unwrap_or(&key);
    let is_crate_001 = key.contains("wood_crate001a") || key.contains("wood_crate002a");
    if is_crate_001 {
        let damaged_max = file.contains("damagedmax");
        let replacement = if damaged_max {
            None
        } else {
            Some(BROKEN_CRATE_SHELL)
        };
        let chunk_count = if damaged_max {
            2
        } else if key.contains("wood_crate002a") {
            6
        } else {
            4
        };
        return Some(BrokenModelSpec {
            kind: BrokenKind::WoodenCrate,
            replacement,
            chunks: WOOD_CRATE_CHUNKS,
            chunk_count,
        });
    }
    if key.contains("item_item_crate") || key.contains("item_beacon_crate") {
        return Some(BrokenModelSpec {
            kind: BrokenKind::ItemCrate,
            replacement: Some(ITEM_CRATE_CHUNKS[0]),
            chunks: ITEM_CRATE_CHUNKS,
            chunk_count: 5,
        });
    }
    if key.contains("wood_pallet") {
        return Some(BrokenModelSpec {
            kind: BrokenKind::WoodenPallet,
            replacement: Some("models/props_junk/wood_pallet001a_chunka.mdl"),
            chunks: WOOD_PALLET_CHUNKS,
            chunk_count: 5,
        });
    }
    if key.contains("wood_board")
        || key.contains("barricade")
        || key.contains("dockplank")
        || key.contains("wood_plank")
    {
        return Some(BrokenModelSpec {
            kind: BrokenKind::WoodenBoard,
            replacement: Some("models/props_debris/wood_chunk01a.mdl"),
            chunks: WOOD_BOARD_CHUNKS,
            chunk_count: 4,
        });
    }
    if key.contains("/wood_")
        || key.contains("wood_")
        || key.contains("wooden")
        || file.starts_with("wood")
        || key.contains("cardboard_box")
    {
        return Some(BrokenModelSpec {
            kind: BrokenKind::WoodenGeneric,
            replacement: None,
            chunks: WOOD_GIB_MODELS,
            chunk_count: 4,
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_models_swap_to_damaged_shell_and_shipped_chunks() {
        let spec = broken_model_spec("models/props_junk/wood_crate001a.mdl").expect("crate");
        assert_eq!(spec.kind, BrokenKind::WoodenCrate);
        assert_eq!(spec.replacement, Some(BROKEN_CRATE_SHELL));
        assert_eq!(spec.chunk_count, 4);
        assert!(spec.chunks.iter().all(|m| m.ends_with(".mdl")));
        assert!(
            spec.chunks
                .contains(&"models/props_junk/wood_crate001a_chunk01.mdl")
        );

        let large = broken_model_spec("models/props_junk/wood_crate002a.mdl").expect("large");
        assert_eq!(large.chunk_count, 6);

        let damaged =
            broken_model_spec("models/props_junk/wood_crate001a_damaged.mdl").expect("dmg");
        assert_eq!(damaged.replacement, Some(BROKEN_CRATE_SHELL));

        let maxed =
            broken_model_spec("models/props_junk/wood_crate001a_damagedmax.mdl").expect("max");
        assert_eq!(maxed.replacement, None);
        assert_eq!(maxed.chunk_count, 2);
    }

    #[test]
    fn item_crates_boards_and_pallets_use_broken_model_sets() {
        let item = broken_model_spec("models/items/item_item_crate.mdl").expect("item crate");
        assert_eq!(item.kind, BrokenKind::ItemCrate);
        assert!(item.replacement.is_some());
        assert!(
            item.chunks
                .contains(&"models/items/item_item_crate_chunk01.mdl")
        );
        assert_eq!(item.chunk_count, 5);

        let board = broken_model_spec("models/props_debris/wood_board05a.mdl").expect("board");
        assert_eq!(board.kind, BrokenKind::WoodenBoard);
        assert!(board.replacement.is_some());
        assert!(
            board
                .chunks
                .contains(&"models/props_debris/wood_chunk01a.mdl")
        );
        assert!(
            board
                .chunks
                .contains(&"models/props_debris/wood_splinters01a.mdl")
        );

        let pallet = broken_model_spec("models/props_junk/wood_pallet001a.mdl").expect("pallet");
        assert_eq!(pallet.kind, BrokenKind::WoodenPallet);
        assert!(
            pallet
                .chunks
                .contains(&"models/props_junk/wood_pallet001a_chunka.mdl")
        );

        let generic = broken_model_spec("models/props_c17/furniturechair001a.mdl");
        assert!(generic.is_none());
        let wood = broken_model_spec("models/props_junk/wood_pallet001a.mdl").unwrap();
        assert!(wood.required_models().len() > 1);
    }

    #[test]
    fn chunk_selection_is_deterministic_and_in_range() {
        let spec = broken_model_spec("models/props_debris/wood_board03a.mdl").expect("board");
        let a: Vec<_> = (0..6).map(|i| spec.chunk_model(7, i)).collect();
        let b: Vec<_> = (0..6).map(|i| spec.chunk_model(7, i)).collect();
        assert_eq!(a, b);
        assert!(a.iter().all(|m| m.is_some()));
        // Different seeds pick different ordering (still valid models).
        let c: Vec<_> = (0..6).map(|i| spec.chunk_model(8, i)).collect();
        assert_ne!(a, c);
        assert!(c.iter().all(|m| spec.chunks.contains(&m.unwrap())));
    }

    #[test]
    fn backslash_and_case_paths_normalize() {
        let spec =
            broken_model_spec("Models\\Props_Junk\\Wood_Crate001A_Damaged.mdl").expect("crate");
        assert_eq!(spec.kind, BrokenKind::WoodenCrate);
        assert_eq!(spec.replacement, Some(BROKEN_CRATE_SHELL));
        assert_eq!(
            normalize_broken_model_key("Models\\Props_Junk\\Wood_Crate001A.MDL"),
            "models/props_junk/wood_crate001a.mdl"
        );
    }
}
