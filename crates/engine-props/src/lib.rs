//! Prop/detail fidelity helpers: MDL metadata (skins, LOD switch points,
//! sequences), `.vhv` static-prop lighting, detail-prop model placement,
//! `infodecal` projection and static-prop distance/LOD/fade rules.
//!
//! Pure CPU crate: no GPU or app dependencies so app modules and headless
//! tests can share the exact formulas.

#![forbid(unsafe_code)]

pub mod broken;
pub mod decal;
pub mod detail;
pub mod mdl_info;
pub mod vhv;

pub use broken::{
    BROKEN_CRATE_SHELL, BrokenKind, BrokenModelSpec, ITEM_CRATE_CHUNKS, WOOD_BOARD_CHUNKS,
    WOOD_CRATE_CHUNKS, WOOD_GIB_MODELS, WOOD_PALLET_CHUNKS, broken_model_spec,
};
pub use decal::{DecalBuilder, DecalGeometry, DecalQuad};
pub use detail::{DetailModelPlacement, color_rgb_exp32, detail_model_placements};
pub use mdl_info::{
    LodInfo, MdlMetadata, SequenceInfo, parse_mdl_metadata, parse_mdl_metadata_with_vtx,
    parse_vtx_lods,
};
pub use vhv::{VhvData, load_static_prop_vhv, parse_vhv};
