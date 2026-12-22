//! HL2-style VGUI layer: resource-driven layouts, client scheme colours and
//! fonts, skin/texture resolution, a retained panel tree with input/focus
//! handling, and shared drawing primitives.

pub mod font;
pub mod layout;
pub mod scheme;
pub mod skin;
pub mod widgets;

pub use font::{FontAtlas, FontBook};
pub use layout::{
    Anchor, EdgeExpr, EdgeValue, LayoutContext, PanelSpec, ResDocument, ResolvedPanel,
    localize_label, parse_edge_expr,
};
pub use scheme::{FontSpec, FontVariant, Platform, Scheme, parse_color_text, strip_conditionals};
pub use skin::{ButtonState, HAlign, VAlign, VguiSkin, normalize_res_key, normalize_texture_key};
pub use widgets::{Panel, PanelId, PanelKind, PanelTree, UiEvent, VguiKey, WidgetStyle};
