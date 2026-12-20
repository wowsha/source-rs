#![forbid(unsafe_code)]
//! VMT material parser: shader name + parameters, plus the accessors the
//! renderer/world need for M2 (base texture, bump map, surface flags).
//!
//! Built on `asset-kv`. Normative parameter list: `docs/FORMATS.md` §10.
//!
//! # Parsing
//!
//! [`VmtMaterial::parse`] expects the usual VMT shape, a single named root
//! block — `"LightmappedGeneric" { ... }` — and stores the shader name
//! exactly as written (case preserved) plus the inner parameters object.
//! Key lookup is `asset-kv`'s ASCII case-insensitive first-match; original
//! key casing and duplicate keys are preserved in [`VmtMaterial::params`].
//!
//! The parser is deliberately tolerant of leading junk: scalar pairs
//! (e.g. a `#base "..."` line), comments, and `%keywords` blocks that precede
//! the shader block are skipped, and the first remaining named block is taken
//! as the shader. A document with no named block at all is
//! [`VmtError::NoShader`]; malformed KeyValues (unbalanced braces, etc.)
//! surface as [`VmtError::Kv`].
//!
//! # `Patch` materials
//!
//! A `"Patch"` root is a composition, not a shader: it names a base material
//! via `"include"` and overlays `"insert"` / `"replace"` blocks on it. The
//! plain [`VmtMaterial::parse`] cannot fetch the base file, so it rejects a
//! Patch with [`VmtError::UnresolvedPatch`]. Use
//! [`VmtMaterial::parse_with_resolver`]: the resolver is called with the
//! include path (see below) and returns the base file's source text, if any.
//!
//! Include resolution is **relative to `materials/`**, the same convention
//! the engine uses (`materials/<name>.vmt`): an include written as
//! `"dev/foo"`, `"dev\foo.vmt"`, `"materials/dev/foo"` or
//! `"materials/dev/foo.vmt"` all canonicalize to `materials/dev/foo.vmt`.
//! The resolver is tried with that canonical path first, then with the
//! include string exactly as written, then with the `materials/`-less and
//! extension-less forms, so both VPK-style lookups (which normalize anyway)
//! and simple in-memory maps keyed by the raw include work. Includes are
//! resolved recursively (a base may itself be a Patch) with cycle detection
//! on canonical paths and a hard depth cap of [`MAX_PATCH_DEPTH`] hops
//! (matching Valve's `ExpandPatchFile` loop bound in
//! `source-sdk-2013/src/utils/vbsp/materialpatch.cpp`).
//!
//! Overlay semantics follow that same Valve implementation, which applies
//! the `insert` block first and the `replace` block second:
//!
//! - `insert`: every entry is applied unconditionally — new keys are added
//!   and existing keys are overwritten.
//! - `replace`: an entry is applied only if the key already exists in the
//!   (post-insert) base parameters; new keys are dropped.
//!
//! Nested blocks merge recursively under the same rule; when the existing
//! and patch values disagree on shape (scalar vs block) the patch value
//! replaces the old one wholesale when the mode allows. The resolved
//! material reports the **base file's shader** and the merged parameters —
//! the `include`/`replace`/`insert` keys themselves do not leak through.
//!
//! # Texture paths
//!
//! [`VmtMaterial::texture_path`] normalizes a texture parameter value to the
//! lowercase, `/`-separated VPK path of its `.vtf`: backslashes become
//! slashes, a leading `materials/` is stripped and re-added (so the prefix
//! appears exactly once), the result is lowercased, and `.vtf` is appended
//! unless already present. The one conventional literal it does *not*
//! special-case is `$envmap "env_cubemap"`, which the caller must interpret
//! as "nearest lump-42 cubemap sample" (see `docs/FORMATS.md` §12).
//!
//! # `$lightmap` vs lightmap scale
//!
//! `docs/FORMATS.md` §10.3 describes `$lightmap` (on non-`LightmappedGeneric`
//! materials) as the *name of a baked lightmap texture* to use instead of
//! BSP luxels — it is not a scale. Consistently, [`VmtMaterial::lightmap_texture`]
//! returns the raw `$lightmap` string. [`VmtMaterial::lightmap_scale`] reads a
//! numeric `$lightmapscale`, falling back to a numeric `$lightmap` value; it
//! returns `None` for ordinary shipped materials (a census of HL2's
//! `hl2_misc_dir.vpk` finds neither key in any VMT — real lightmap scaling
//! for world faces is already baked into the BSP texinfo lightmap vectors).
//!
//! ```
//! use asset_vmt::{ShaderKind, VmtMaterial};
//!
//! let m = VmtMaterial::parse(
//!     "\"LightmappedGeneric\" { \"$basetexture\" \"concrete/wall001a\" \"$surfaceprop\" \"concrete\" }",
//! )
//! .unwrap();
//! assert_eq!(m.shader_kind(), ShaderKind::LightmappedGeneric);
//! assert_eq!(m.base_texture(), Some("concrete/wall001a"));
//! assert_eq!(
//!     m.texture_path("$basetexture").as_deref(),
//!     Some("materials/concrete/wall001a.vtf")
//! );
//! ```

use asset_kv::{KvObject, KvValue};
use thiserror::Error;

/// Maximum number of `Patch` include hops [`VmtMaterial::parse_with_resolver`]
/// will follow before reporting [`VmtError::PatchTooDeep`]. Matches the
/// 10-iteration bound of Valve's `ExpandPatchFile` (`materialpatch.cpp`).
pub const MAX_PATCH_DEPTH: usize = 10;

/// A parsed VMT material: shader name (case preserved) + raw parameters.
///
/// For a resolved `Patch`, `shader`/`params` are the base material's,
/// with the patch overlays applied (see the crate docs).
#[derive(Debug, Clone, PartialEq)]
pub struct VmtMaterial {
    /// Shader name as written in the (base) file, e.g. `LightmappedGeneric`.
    pub shader: String,
    pub params: KvObject,
}

/// Renderer-facing classification of [`VmtMaterial::shader`], matched
/// case-insensitively (shipped HL2 writes e.g. `sky` lowercase).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ShaderKind {
    LightmappedGeneric,
    VertexLitGeneric,
    WorldVertexTransition,
    UnlitGeneric,
    Water,
    Sky,
    DecalModulate,
    /// Multiplicative `Modulate` shader (world decals/posters).
    Modulate,
    Sprite,
    Refract,
    /// `UnlitTwoTexture`: unlit base * second texture.
    UnlitTwoTexture,
    /// Citadel energy shader (`SolidEnergy`); approximated as unlit +
    /// self-illumination.
    SolidEnergy,
    /// Any other shader (`SubRect`, an unresolved `Patch`, …), preserved
    /// exactly as written.
    Other(String),
}

/// Alias matching the name used in `docs/CRATE_MAP.md`.
pub type VmtShaderKind = ShaderKind;

impl VmtMaterial {
    /// Parse a VMT that is not a `Patch`.
    ///
    /// Tolerant of leading scalar pairs/comments/`%keywords` blocks before
    /// the shader block; the first named block wins. A `Patch` root is
    /// rejected with [`VmtError::UnresolvedPatch`] — use
    /// [`VmtMaterial::parse_with_resolver`] for those.
    pub fn parse(source: &str) -> Result<Self, VmtError> {
        let material = Self::parse_unresolved(source)?;
        if is_patch_shader(&material.shader) {
            // Validate the include shape so a malformed Patch reports the
            // shape problem rather than the missing resolver.
            let include = patch_include(&material.params)?;
            return Err(VmtError::UnresolvedPatch(include));
        }
        Ok(material)
    }

    /// Parse a VMT, resolving `Patch` includes through `resolver`.
    ///
    /// `resolver` is called with a candidate include path (canonical
    /// `materials/<include>.vmt` form first — resolution is relative to
    /// `materials/`; see the crate docs for the fallback forms) and must
    /// return the included file's source text, or `None` when it does not
    /// have it ([`VmtError::PatchIncludeNotFound`]). Non-Patch materials
    /// never touch the resolver.
    pub fn parse_with_resolver<F>(source: &str, mut resolver: F) -> Result<Self, VmtError>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut stack: Vec<String> = Vec::new();
        Self::resolve(source, &mut resolver, &mut stack, 0)
    }

    fn resolve<F>(
        source: &str,
        resolver: &mut F,
        stack: &mut Vec<String>,
        depth: usize,
    ) -> Result<Self, VmtError>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let material = Self::parse_unresolved(source)?;
        if !is_patch_shader(&material.shader) {
            return Ok(material);
        }
        let include = patch_include(&material.params)?;
        let canonical = normalize_include_path(&include);
        if stack.iter().any(|seen| seen == &canonical) {
            return Err(VmtError::PatchCycle(canonical));
        }
        if depth >= MAX_PATCH_DEPTH {
            return Err(VmtError::PatchTooDeep(canonical));
        }
        // Validate overlay block shapes before touching the resolver.
        let insert = patch_block(&material.params, "insert")?;
        let replace = patch_block(&material.params, "replace")?;

        let base_source = include_candidates(&include, &canonical)
            .iter()
            .find_map(|candidate| resolver(candidate))
            .ok_or_else(|| VmtError::PatchIncludeNotFound(include.clone()))?;

        stack.push(canonical);
        let resolved = Self::resolve(&base_source, resolver, stack, depth + 1);
        stack.pop();
        let mut base = resolved?;

        // Valve order (materialpatch.cpp ExpandPatchFile): insert first
        // (unconditional), then replace (only keys that now exist).
        if let Some(insert) = insert {
            apply_patch_block(&mut base.params, &insert, PatchMode::Insert);
        }
        if let Some(replace) = replace {
            apply_patch_block(&mut base.params, &replace, PatchMode::Replace);
        }
        Ok(base)
    }

    /// Extract shader + params from the first named block of the document.
    fn parse_unresolved(source: &str) -> Result<Self, VmtError> {
        let doc = asset_kv::parse(source)?;
        for (name, value) in &doc.root.entries {
            // Skip leading junk: anonymous blocks, scalar pairs (handled by
            // the Object check), and blocks that cannot be shaders
            // (`%keywords`, `#...` directives written as blocks).
            if name.is_empty() || name.starts_with('%') || name.starts_with('#') {
                continue;
            }
            if let KvValue::Object(obj) = value {
                return Ok(VmtMaterial {
                    shader: name.clone(),
                    params: obj.clone(),
                });
            }
        }
        Err(VmtError::NoShader)
    }

    /// Renderer classification of the shader name (case-insensitive).
    pub fn shader_kind(&self) -> ShaderKind {
        let shader = self.shader.as_str();
        if shader.eq_ignore_ascii_case("LightmappedGeneric") {
            ShaderKind::LightmappedGeneric
        } else if shader.eq_ignore_ascii_case("VertexLitGeneric") {
            ShaderKind::VertexLitGeneric
        } else if shader.eq_ignore_ascii_case("WorldVertexTransition") {
            ShaderKind::WorldVertexTransition
        } else if shader.eq_ignore_ascii_case("UnlitGeneric") {
            ShaderKind::UnlitGeneric
        } else if shader.eq_ignore_ascii_case("Water") {
            ShaderKind::Water
        } else if shader.eq_ignore_ascii_case("Sky") {
            ShaderKind::Sky
        } else if shader.eq_ignore_ascii_case("DecalModulate") {
            ShaderKind::DecalModulate
        } else if shader.eq_ignore_ascii_case("Modulate") {
            ShaderKind::Modulate
        } else if shader.eq_ignore_ascii_case("Sprite") {
            ShaderKind::Sprite
        } else if shader.eq_ignore_ascii_case("Refract") {
            ShaderKind::Refract
        } else if shader.eq_ignore_ascii_case("UnlitTwoTexture") {
            ShaderKind::UnlitTwoTexture
        } else if shader.eq_ignore_ascii_case("SolidEnergy") {
            ShaderKind::SolidEnergy
        } else {
            ShaderKind::Other(self.shader.clone())
        }
    }

    /// Whether this material's shader name is `Patch` (only possible for a
    /// hand-constructed material; both parsers resolve or reject Patches).
    pub fn is_patch(&self) -> bool {
        is_patch_shader(&self.shader)
    }

    /// Raw string parameter as written (key given exactly, `$` included;
    /// lookup itself is case-insensitive via `asset-kv`).
    pub fn get_str(&self, name: &str) -> Option<&str> {
        self.params.get_str(name)
    }

    pub fn base_texture(&self) -> Option<&str> {
        self.params.get_str("$basetexture")
    }

    pub fn base_texture2(&self) -> Option<&str> {
        self.params.get_str("$basetexture2")
    }

    pub fn bump_map(&self) -> Option<&str> {
        self.params.get_str("$bumpmap")
    }

    /// Secondary detail/normal texture named by `$normalmap` (Water, some
    /// bump-lighted generics). Plain bump mapping is [`Self::bump_map`].
    pub fn normal_map(&self) -> Option<&str> {
        self.params.get_str("$normalmap")
    }

    pub fn detail(&self) -> Option<&str> {
        self.params.get_str("$detail")
    }

    /// `$blendmodulatetexture`: second texture / blend mask for transition
    /// and blend materials (see `docs/FORMATS.md` §10.3).
    pub fn blend_modulate_texture(&self) -> Option<&str> {
        self.params.get_str("$blendmodulatetexture")
    }

    /// `$envmap` value as written. The literal `env_cubemap` means "use the
    /// nearest lump-42 cubemap sample", not a texture at that path.
    pub fn env_map(&self) -> Option<&str> {
        self.params.get_str("$envmap")
    }

    /// `$surfaceprop`: physics/sound material id (e.g. `concrete`, `water`).
    pub fn surface_prop(&self) -> Option<&str> {
        self.params.get_str("$surfaceprop")
    }

    /// `$surface`: shader-surface override id (rare).
    pub fn surface(&self) -> Option<&str> {
        self.params.get_str("$surface")
    }

    /// `$lightmap` as written: on non-`LightmappedGeneric` materials this is
    /// a baked-lightmap *texture name* used instead of BSP luxels
    /// (`docs/FORMATS.md` §10.3). It is not a scale — see
    /// [`Self::lightmap_scale`].
    pub fn lightmap_texture(&self) -> Option<&str> {
        self.params.get_str("$lightmap")
    }

    /// Numeric lightmap scale, if the material carries one: `$lightmapscale`
    /// first, then a numeric `$lightmap`. Shipped HL2 VMTs carry neither
    /// (world-face scaling is baked into BSP texinfo vectors), so this is
    /// `None` for ordinary content.
    pub fn lightmap_scale(&self) -> Option<f32> {
        self.params
            .get_f32("$lightmapscale")
            .or_else(|| self.params.get_f32("$lightmap"))
    }

    /// Normalize the texture named by `param_name` (with or without the
    /// leading `$`, e.g. `"$basetexture"` or `"basetexture"`) to its VPK
    /// path: `materials/<lowercased value>.vtf`, with backslashes converted,
    /// any leading `materials/` stripped-then-re-added, and `.vtf` appended
    /// unless already present. `None` when the parameter is absent, empty,
    /// or contains a `..` segment.
    pub fn texture_path(&self, param_name: &str) -> Option<String> {
        let with_dollar = format!("${param_name}");
        let raw = self
            .params
            .get_str(param_name)
            .or_else(|| self.params.get_str(&with_dollar))?;
        normalize_texture_path(raw)
    }

    /// `$alphatest` truthy: the material discards fragments below
    /// [`Self::alpha_test_reference`] (alpha cutout) instead of blending.
    pub fn is_alpha_tested(&self) -> bool {
        self.param_bool("$alphatest")
    }

    /// `$alphatestreference` (spelling confirmed in shipped HL2 VMTs),
    /// when present.
    pub fn alpha_test_reference(&self) -> Option<f32> {
        self.params.get_f32("$alphatestreference")
    }

    /// Whether the renderer must alpha-blend this material: `$translucent`
    /// or `$additive` is set, or the shader is inherently translucent
    /// (`Water`, `Refract`). `$mostlyopaque` does not clear this flag; the
    /// renderer decides pass placement.
    pub fn is_translucent(&self) -> bool {
        self.param_bool("$translucent")
            || self.param_bool("$additive")
            || matches!(
                self.shader_kind(),
                ShaderKind::Water | ShaderKind::Refract | ShaderKind::Modulate
            )
    }

    /// `$mostlyopaque`: keep in the opaque pass despite texture alpha.
    pub fn is_mostly_opaque(&self) -> bool {
        self.param_bool("$mostlyopaque")
    }

    /// `$nocull`: disable backface culling (two-sided shading).
    pub fn is_two_sided(&self) -> bool {
        self.param_bool("$nocull")
    }

    /// `$vertexcolor`: multiply by the vertex colour channel.
    pub fn uses_vertex_color(&self) -> bool {
        self.param_bool("$vertexcolor")
    }

    /// `$vertexalpha`: use the vertex alpha channel.
    pub fn uses_vertex_alpha(&self) -> bool {
        self.param_bool("$vertexalpha")
    }

    /// `$nofog`: the material opts out of scene distance fog (noclip
    /// `MaterialBase.ts:606`, `USE_FOG` define).
    pub fn is_no_fog(&self) -> bool {
        self.param_bool("$nofog")
    }

    /// Additive blending: `$additive`, or the additive Source
    /// `$rendermode` values (Glow 3, TransAdd 5, TransAddFrameBlend 7,
    /// TransAddAlphaAdd 8, WorldGlow 9). Used for additive-black fog.
    pub fn is_additive(&self) -> bool {
        if self.param_bool("$additive") {
            return true;
        }
        let render_mode = self.params.get_f32("$rendermode").unwrap_or(0.0).round() as i32;
        matches!(render_mode, 3 | 5 | 7 | 8 | 9)
    }

    /// Source booleans are `1`/`0` (via `get_bool`); also accept any other
    /// numeric spelling (`1.0`, …) as truthy when nonzero.
    fn param_bool(&self, name: &str) -> bool {
        self.params
            .get_bool(name)
            .unwrap_or_else(|| self.params.get_f32(name).is_some_and(|v| v != 0.0))
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum VmtError {
    #[error("keyvalues error: {0}")]
    Kv(#[from] asset_kv::KvError),
    #[error("no shader block found")]
    NoShader,
    #[error("unexpected shader block shape: {0}")]
    BadShape(String),
    #[error("patch material (include {0:?}) needs parse_with_resolver")]
    UnresolvedPatch(String),
    #[error("patch include not found by resolver: {0:?}")]
    PatchIncludeNotFound(String),
    #[error("patch include cycle detected at {0:?}")]
    PatchCycle(String),
    #[error("patch include depth exceeds {MAX_PATCH_DEPTH} at {0:?}")]
    PatchTooDeep(String),
}

fn is_patch_shader(shader: &str) -> bool {
    shader.eq_ignore_ascii_case("patch")
}

/// The `include` string of a Patch params object.
fn patch_include(params: &KvObject) -> Result<String, VmtError> {
    match params.get("include") {
        Some(KvValue::Str(s)) if !s.trim().is_empty() => {
            let has_dotdot = s
                .replace('\\', "/")
                .split('/')
                .any(|segment| segment == "..");
            if has_dotdot {
                return Err(VmtError::BadShape(format!(
                    "patch \"include\" contains a '..' segment: {s:?}"
                )));
            }
            Ok(s.clone())
        }
        Some(_) => Err(VmtError::BadShape(
            "patch \"include\" must be a non-empty string".to_string(),
        )),
        None => Err(VmtError::BadShape(
            "patch material has no \"include\"".to_string(),
        )),
    }
}

/// A Patch overlay block (`insert`/`replace`), if present.
fn patch_block(params: &KvObject, name: &str) -> Result<Option<KvObject>, VmtError> {
    match params.get(name) {
        None => Ok(None),
        Some(KvValue::Object(obj)) => Ok(Some(obj.clone())),
        Some(_) => Err(VmtError::BadShape(format!(
            "patch \"{name}\" must be a block"
        ))),
    }
}

/// Strip leading `/`/`./` junk and at most one `materials/` prefix.
fn strip_materials_prefix(s: &str) -> &str {
    let mut s = s;
    loop {
        if let Some(rest) = s.strip_prefix('/') {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("./") {
            s = rest;
        } else {
            break;
        }
    }
    s.strip_prefix("materials/").unwrap_or(s)
}

/// Canonical VPK path for an include written relative to `materials/`
/// (existing `materials/` prefix and `.vmt` suffix normalized, not doubled).
fn normalize_include_path(raw: &str) -> String {
    let lowered = raw.trim().replace('\\', "/").to_lowercase();
    let stripped = strip_materials_prefix(&lowered);
    let clean: Vec<&str> = stripped
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect();
    let joined = clean.join("/");
    let joined = if joined.ends_with(".vmt") {
        joined
    } else {
        format!("{joined}.vmt")
    };
    format!("materials/{joined}")
}

/// Paths to offer the resolver, most canonical first, deduplicated.
fn include_candidates(raw: &str, canonical: &str) -> Vec<String> {
    let mut candidates = vec![canonical.to_string()];
    let mut push = |candidate: &str| {
        if !candidate.is_empty() && !candidates.iter().any(|c| c == candidate) {
            candidates.push(candidate.to_string());
        }
    };
    push(raw.trim());
    if let Some(no_prefix) = canonical.strip_prefix("materials/") {
        push(no_prefix);
        if let Some(no_ext) = no_prefix.strip_suffix(".vmt") {
            push(no_ext);
        }
    }
    candidates
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatchMode {
    Insert,
    Replace,
}

/// Apply one overlay block onto `dst` (Valve `InsertKeyValues` semantics,
/// extended with recursive merging of nested blocks).
fn apply_patch_block(dst: &mut KvObject, src: &KvObject, mode: PatchMode) {
    for (key, value) in &src.entries {
        let exists = dst.get(key).is_some();
        if mode == PatchMode::Replace && !exists {
            continue;
        }
        let both_objects =
            matches!(value, KvValue::Object(_)) && matches!(dst.get(key), Some(KvValue::Object(_)));
        if both_objects {
            let src_obj = value.as_object().expect("checked above").clone();
            let pos = dst
                .entries
                .iter()
                .position(|(k, _)| k.eq_ignore_ascii_case(key))
                .expect("checked above");
            match &mut dst.entries[pos].1 {
                KvValue::Object(dst_obj) => apply_patch_block(dst_obj, &src_obj, mode),
                _ => unreachable!("checked above"),
            }
        } else {
            set_param(dst, key, value.clone());
        }
    }
}

/// Set `key` to `value`, replacing the first existing entry in place
/// (keeping its position and original key casing) and dropping later
/// duplicates; appends when absent.
fn set_param(dst: &mut KvObject, key: &str, value: KvValue) {
    match dst
        .entries
        .iter()
        .position(|(k, _)| k.eq_ignore_ascii_case(key))
    {
        Some(pos) => {
            let existing_key = dst.entries[pos].0.clone();
            dst.entries[pos].1 = value;
            dst.entries[pos].0 = existing_key;
            let mut seen = false;
            dst.entries.retain(|(k, _)| {
                if k.eq_ignore_ascii_case(key) {
                    if seen {
                        false
                    } else {
                        seen = true;
                        true
                    }
                } else {
                    true
                }
            });
        }
        None => dst.entries.push((key.to_string(), value)),
    }
}

/// `foo/bar` → `materials/foo/bar.vtf` (see [`VmtMaterial::texture_path`]).
fn normalize_texture_path(raw: &str) -> Option<String> {
    let lowered = raw.trim().replace('\\', "/").to_lowercase();
    let stripped = strip_materials_prefix(&lowered);
    let segments: Vec<&str> = stripped
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect();
    if segments.is_empty() || segments.contains(&"..") {
        return None;
    }
    let mut path = format!("materials/{}", segments.join("/"));
    if !path.ends_with(".vtf") {
        path.push_str(".vtf");
    }
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn resolver_from(files: &HashMap<String, String>) -> impl FnMut(&str) -> Option<String> + '_ {
        move |path: &str| files.get(path).cloned()
    }

    #[test]
    fn lightmapped_generic_typical() {
        let src = r##"
            // leading comment, as in shipped tilewall*.vmt files
            "LightmappedGeneric"
            {
                "$basetexture" "concrete/concretewall001a"
                "$surfaceprop" "concrete"
                "$bumpmap" "concrete/concretewall001a_normal"
                "$detail" "detail/noise_detail_01"
                "$detailscale" "7.740"
            }
        "##;
        let m = VmtMaterial::parse(src).unwrap();
        assert_eq!(m.shader, "LightmappedGeneric");
        assert_eq!(m.shader_kind(), ShaderKind::LightmappedGeneric);
        assert_eq!(m.base_texture(), Some("concrete/concretewall001a"));
        assert_eq!(m.bump_map(), Some("concrete/concretewall001a_normal"));
        assert_eq!(m.detail(), Some("detail/noise_detail_01"));
        assert_eq!(m.surface_prop(), Some("concrete"));
        assert_eq!(m.surface(), None);
        assert_eq!(
            m.texture_path("$basetexture").as_deref(),
            Some("materials/concrete/concretewall001a.vtf")
        );
        assert_eq!(
            m.texture_path("$bumpmap").as_deref(),
            Some("materials/concrete/concretewall001a_normal.vtf")
        );
        assert!(!m.is_translucent());
        assert!(!m.is_alpha_tested());
        assert!(!m.is_two_sided());
    }

    #[test]
    fn vertexlit_generic_with_phong_and_envmap() {
        let src = r##""VertexLitGeneric"
            {
                "$basetexture" "models/props/trainstation/bench"
                "$phong" "1"
                "$phongexponent" "20"
                "$envmap" "env_cubemap"
                "$surfaceprop" "wood"
            }"##;
        let m = VmtMaterial::parse(src).unwrap();
        assert_eq!(m.shader_kind(), ShaderKind::VertexLitGeneric);
        assert_eq!(m.params.get_f32("$phong"), Some(1.0));
        assert_eq!(m.params.get_f32("$phongexponent"), Some(20.0));
        assert_eq!(m.env_map(), Some("env_cubemap"));
        assert_eq!(m.surface_prop(), Some("wood"));
        assert_eq!(
            m.texture_path("$basetexture").as_deref(),
            Some("materials/models/props/trainstation/bench.vtf")
        );
    }

    #[test]
    fn world_vertex_transition_with_base2() {
        let src = r##""WorldVertexTransition"
            {
                "$basetexture" "nature/blenddirttojunglegrass001a"
                "$basetexture2" "nature/blenddirttojunglegrass002b"
                "$surfaceprop" "grass"
            }"##;
        let m = VmtMaterial::parse(src).unwrap();
        assert_eq!(m.shader_kind(), ShaderKind::WorldVertexTransition);
        assert_eq!(m.base_texture(), Some("nature/blenddirttojunglegrass001a"));
        assert_eq!(m.base_texture2(), Some("nature/blenddirttojunglegrass002b"));
        assert_eq!(
            m.texture_path("$basetexture2").as_deref(),
            Some("materials/nature/blenddirttojunglegrass002b.vtf")
        );
        // Param name works with or without the leading '$'.
        assert_eq!(
            m.texture_path("basetexture2"),
            m.texture_path("$basetexture2")
        );
    }

    #[test]
    fn patch_insert_then_replace_valve_order() {
        let mut files: HashMap<String, String> = HashMap::new();
        files.insert(
            "materials/dev/base.vmt".to_string(),
            r##""LightmappedGeneric"
                {
                    "$basetexture" "dev/base_wall"
                    "$surfaceprop" "metal"
                    "$detail" "detail/noise_detail_01"
                }"##
            .to_string(),
        );
        let patch = r##""Patch"
            {
                "include" "dev/base"
                "replace"
                {
                    "$basetexture" "dev/patched_wall"
                    "$brandnew" "must-not-appear"
                }
                "insert"
                {
                    "$bumpmap" "dev/base_wall_normal"
                    "$surfaceprop" "wood"
                }
            }"##;
        let m = VmtMaterial::parse_with_resolver(patch, resolver_from(&files)).unwrap();
        // Resolved material takes the base shader; patch keys do not leak.
        assert_eq!(m.shader, "LightmappedGeneric");
        assert_eq!(m.shader_kind(), ShaderKind::LightmappedGeneric);
        assert!(!m.params.contains_key("include"));
        assert!(!m.params.contains_key("replace"));
        assert!(!m.params.contains_key("insert"));
        // replace overwrites an existing key…
        assert_eq!(m.base_texture(), Some("dev/patched_wall"));
        // …but cannot add a new one.
        assert_eq!(m.get_str("$brandnew"), None);
        // insert adds new keys and overwrites existing ones.
        assert_eq!(m.bump_map(), Some("dev/base_wall_normal"));
        assert_eq!(m.surface_prop(), Some("wood"));
        // Untouched base params survive.
        assert_eq!(m.detail(), Some("detail/noise_detail_01"));
    }

    #[test]
    fn patch_recursive_chain_and_raw_include_fallback() {
        // Resolver keyed by the raw include strings, not canonical paths.
        let mut files: HashMap<String, String> = HashMap::new();
        files.insert(
            "mid".to_string(),
            r##""Patch"
                {
                    "include" "materials/base.vmt"
                    "replace" { "$basetexture" "dev/mid_wall" }
                }"##
            .to_string(),
        );
        files.insert(
            "materials/base.vmt".to_string(),
            r##""VertexLitGeneric" { "$basetexture" "dev/base_wall" "$phong" "1" }"##.to_string(),
        );
        let top = r##""patch"
            {
                "include" "mid"
                "insert" { "$envmap" "env_cubemap" }
            }"##;
        let m = VmtMaterial::parse_with_resolver(top, resolver_from(&files)).unwrap();
        assert_eq!(m.shader, "VertexLitGeneric");
        assert_eq!(m.base_texture(), Some("dev/mid_wall"));
        assert_eq!(m.env_map(), Some("env_cubemap"));
        assert_eq!(m.params.get_f32("$phong"), Some(1.0));
    }

    #[test]
    fn patch_nested_blocks_merge_recursively() {
        let mut files: HashMap<String, String> = HashMap::new();
        files.insert(
            "materials/base.vmt".to_string(),
            r##""LightmappedGeneric"
                {
                    "$basetexture" "dev/base_wall"
                    "proxies" { "a" "1" "b" "2" }
                }"##
            .to_string(),
        );
        let patch = r##""Patch"
            {
                "include" "base"
                "insert" { "proxies" { "b" "3" "c" "4" } }
            }"##;
        let m = VmtMaterial::parse_with_resolver(patch, resolver_from(&files)).unwrap();
        let proxies = m.params.get_object("proxies").unwrap();
        assert_eq!(proxies.get_str("a"), Some("1"));
        assert_eq!(proxies.get_str("b"), Some("3"));
        assert_eq!(proxies.get_str("c"), Some("4"));
    }

    #[test]
    fn patch_cycle_and_depth_and_missing_are_errors() {
        // Cycle: a -> b -> a.
        let mut files: HashMap<String, String> = HashMap::new();
        files.insert(
            "materials/a.vmt".to_string(),
            r##""Patch" { "include" "b" "insert" { "$x" "1" } }"##.to_string(),
        );
        files.insert(
            "materials/b.vmt".to_string(),
            r##""Patch" { "include" "a" "insert" { "$x" "2" } }"##.to_string(),
        );
        let top = files["materials/a.vmt"].clone();
        let err = VmtMaterial::parse_with_resolver(&top, resolver_from(&files)).unwrap_err();
        assert!(
            matches!(err, VmtError::PatchCycle(ref p) if p == "materials/b.vmt"),
            "expected cycle at b, got {err:?}"
        );

        // Missing include: resolver knows nothing.
        let empty: HashMap<String, String> = HashMap::new();
        let err = VmtMaterial::parse_with_resolver(
            r##""Patch" { "include" "dev/ghost" }"##,
            resolver_from(&empty),
        )
        .unwrap_err();
        assert!(matches!(err, VmtError::PatchIncludeNotFound(_)), "{err:?}");

        // Depth cap: a chain longer than MAX_PATCH_DEPTH.
        let mut deep: HashMap<String, String> = HashMap::new();
        deep.insert(
            "materials/base.vmt".to_string(),
            r##""LightmappedGeneric" { "$basetexture" "x/y" }"##.to_string(),
        );
        let n = MAX_PATCH_DEPTH + 3;
        for i in 0..n {
            let next = if i + 1 < n {
                format!("p{}", i + 1)
            } else {
                "base".to_string()
            };
            deep.insert(
                format!("materials/p{i}.vmt"),
                format!(
                    "\"Patch\" {{ \"include\" \"{next}\" \"insert\" {{ \"$surfaceprop\" \"metal\" }} }}"
                ),
            );
        }
        let top = deep["materials/p0.vmt"].clone();
        let err = VmtMaterial::parse_with_resolver(&top, resolver_from(&deep)).unwrap_err();
        assert!(matches!(err, VmtError::PatchTooDeep(_)), "{err:?}");

        // Plain parse() cannot resolve a Patch.
        let err = VmtMaterial::parse(r##""Patch" { "include" "dev/base" }"##).unwrap_err();
        assert!(
            matches!(err, VmtError::UnresolvedPatch(ref inc) if inc == "dev/base"),
            "{err:?}"
        );
        // …and resolver parse validates the include shape.
        let err = VmtMaterial::parse_with_resolver(
            r##""Patch" { "insert" { "$x" "1" } }"##,
            resolver_from(&empty),
        )
        .unwrap_err();
        assert!(matches!(err, VmtError::BadShape(_)), "{err:?}");
        let err = VmtMaterial::parse_with_resolver(
            r##""Patch" { "include" "dev/base" "insert" "oops" }"##,
            resolver_from(&files),
        )
        .unwrap_err();
        assert!(matches!(err, VmtError::BadShape(_)), "{err:?}");
    }

    #[test]
    fn malformed_inputs() {
        // No block at all.
        assert_eq!(VmtMaterial::parse(""), Err(VmtError::NoShader));
        assert_eq!(
            VmtMaterial::parse("  // only a comment\n"),
            Err(VmtError::NoShader)
        );
        assert_eq!(
            VmtMaterial::parse(r##""$basetexture" "x/y""##),
            Err(VmtError::NoShader)
        );
        // Anonymous block has no shader name.
        assert_eq!(
            VmtMaterial::parse(r##"{ "$basetexture" "x/y" }"##),
            Err(VmtError::NoShader)
        );
        // Named scalar is not a block.
        assert_eq!(
            VmtMaterial::parse(r##""LightmappedGeneric" "x""##),
            Err(VmtError::NoShader)
        );
        // Unbalanced braces / stray brace surface as Kv errors.
        let err =
            VmtMaterial::parse(r##""LightmappedGeneric" { "$basetexture" "x/y""##).unwrap_err();
        assert!(matches!(err, VmtError::Kv(_)), "{err:?}");
        let err =
            VmtMaterial::parse(r##""LightmappedGeneric" { "$basetexture" "x/y" } }"##).unwrap_err();
        assert!(matches!(err, VmtError::Kv(_)), "{err:?}");
    }

    #[test]
    fn duplicate_keys_first_wins_and_case_preserved() {
        let src = r##""lIgHtMaPpEdGeNeRiC"
            {
                "$BaseTexture" "concrete/first"
                "$basetexture" "concrete/second"
                "$SURFACEPROP" "tile"
            }"##;
        let m = VmtMaterial::parse(src).unwrap();
        // Shader name kept exactly; classification is case-insensitive.
        assert_eq!(m.shader, "lIgHtMaPpEdGeNeRiC");
        assert_eq!(m.shader_kind(), ShaderKind::LightmappedGeneric);
        // First duplicate wins (asset-kv semantics), lookup case-insensitive.
        assert_eq!(m.base_texture(), Some("concrete/first"));
        assert_eq!(m.surface_prop(), Some("tile"));
        // Both duplicates are preserved in the raw params.
        assert_eq!(
            m.params.get_all("$basetexture").count(),
            2,
            "duplicate keys preserved in order"
        );
    }

    #[test]
    fn leading_junk_keywords_and_directives() {
        let src = r##"
            #base "shared/base.vmt"
            "junkpair" "1"
            "LightmappedGeneric"
            {
                "%keywords" "c17downtown"
                "$basetexture" "brick/brickwall001a"
                "$surfaceprop" "brick"
            }
        "##;
        let m = VmtMaterial::parse(src).unwrap();
        assert_eq!(m.shader, "LightmappedGeneric");
        assert_eq!(m.base_texture(), Some("brick/brickwall001a"));
        assert_eq!(m.get_str("%keywords"), Some("c17downtown"));

        // A leading %keywords *block* is junk, not the shader.
        let src = r##"%keywords { "k" "v" }
            "UnlitGeneric" { "$basetexture" "x/y" }"##;
        let m = VmtMaterial::parse(src).unwrap();
        assert_eq!(m.shader, "UnlitGeneric");
        assert_eq!(m.shader_kind(), ShaderKind::UnlitGeneric);
    }

    #[test]
    fn texture_path_normalization_table() {
        let cases: &[(&str, Option<&str>)] = &[
            ("concrete/wall001a", Some("materials/concrete/wall001a.vtf")),
            (
                "materials/concrete/wall001a",
                Some("materials/concrete/wall001a.vtf"),
            ),
            (
                "materials/concrete/wall001a.vtf",
                Some("materials/concrete/wall001a.vtf"),
            ),
            (
                "Concrete/Wall001A.VTF",
                Some("materials/concrete/wall001a.vtf"),
            ),
            (
                "/materials/concrete/wall001a",
                Some("materials/concrete/wall001a.vtf"),
            ),
            ("tile/tilewall009d", Some("materials/tile/tilewall009d.vtf")),
            // Single backslash before a non-escape letter: asset-kv keeps
            // it verbatim, and normalization turns it into a slash.
            (
                "concrete\\wall001a",
                Some("materials/concrete/wall001a.vtf"),
            ),
            ("", None),
        ];
        for (value, expected) in cases {
            // Values above contain no backslash-escape-sensitive chars for
            // the KV parser except the intentional single backslash, which
            // asset-kv preserves verbatim.
            let src = format!(r#""LightmappedGeneric" {{ "$basetexture" "{value}" }}"#);
            let m = VmtMaterial::parse(&src).unwrap();
            assert_eq!(
                m.texture_path("$basetexture").as_deref(),
                *expected,
                "value {value:?}"
            );
        }
        // Material-qualified double prefix is preserved (noclip fallback).
        let m = VmtMaterial::parse(
            r#""UnlitGeneric" { "$basetexture" "materials/materials/nature/grass" }"#,
        )
        .unwrap();
        assert_eq!(
            m.texture_path("$basetexture").as_deref(),
            Some("materials/materials/nature/grass.vtf")
        );
        // Backslash path as shipped in detail params. The VMT source here
        // carries an escaped backslash (`\\n` in the file), which asset-kv
        // decodes to a literal backslash followed by `n`.
        let m =
            VmtMaterial::parse(r#""LightmappedGeneric" { "$detail" "detail\\noise_detail_01" }"#)
                .unwrap();
        assert_eq!(
            m.texture_path("$detail").as_deref(),
            Some("materials/detail/noise_detail_01.vtf")
        );
        // Missing parameter.
        assert_eq!(m.texture_path("$bumpmap"), None);
    }

    #[test]
    fn flags_alpha_translucent_nocull_lightmap() {
        let m = VmtMaterial::parse(
            r##""VertexLitGeneric"
                {
                    "$basetexture" "models/props/x"
                    "$alphatest" "1"
                    "$alphatestreference" "0.25"
                    "$nocull" "1"
                    "$lightmapscale" "4"
                }"##,
        )
        .unwrap();
        assert!(m.is_alpha_tested());
        assert_eq!(m.alpha_test_reference(), Some(0.25));
        assert!(m.is_two_sided());
        assert!(!m.is_translucent());
        assert_eq!(m.lightmap_scale(), Some(4.0));

        let m = VmtMaterial::parse(
            r##""UnlitGeneric"
                {
                    "$basetexture" "x/y"
                    "$translucent" "1"
                    "$lightmap" "dev/prop_lightmap"
                }"##,
        )
        .unwrap();
        assert!(m.is_translucent());
        assert!(!m.is_alpha_tested());
        assert!(!m.is_two_sided());
        // $lightmap as a texture name (FORMATS §10.3) is not a scale.
        assert_eq!(m.lightmap_texture(), Some("dev/prop_lightmap"));
        assert_eq!(m.lightmap_scale(), None);

        // Numeric $lightmap still reads as a scale (documented fallback).
        let m = VmtMaterial::parse(r##""UnlitGeneric" { "$lightmap" "2.5" }"##).unwrap();
        assert_eq!(m.lightmap_scale(), Some(2.5));

        // Water is translucent by shader even without $translucent.
        let m = VmtMaterial::parse(r##""Water" { "$basetexture" "water/water" }"##).unwrap();
        assert_eq!(m.shader_kind(), ShaderKind::Water);
        assert!(m.is_translucent());

        // P7 fog flags: $nofog and additive (param or Source rendermode).
        let m = VmtMaterial::parse(r##""UnlitGeneric" { "$basetexture" "x/y" "$nofog" "1" }"##)
            .unwrap();
        assert!(m.is_no_fog());
        assert!(!m.is_additive());
        let m = VmtMaterial::parse(r##""UnlitGeneric" { "$basetexture" "x/y" "$additive" "1" }"##)
            .unwrap();
        assert!(!m.is_no_fog());
        assert!(m.is_additive());
        let m =
            VmtMaterial::parse(r##""UnlitGeneric" { "$basetexture" "x/y" "$rendermode" "5" }"##)
                .unwrap();
        assert!(m.is_additive());
        let m =
            VmtMaterial::parse(r##""UnlitGeneric" { "$basetexture" "x/y" "$rendermode" "2" }"##)
                .unwrap();
        assert!(
            !m.is_additive(),
            "TransTexture rendermode is blend, not additive"
        );
        let m = VmtMaterial::parse(
            r##""UnlitGeneric" { "$basetexture" "x/y" "$nofog" "0" "$additive" "0" }"##,
        )
        .unwrap();
        assert!(!m.is_no_fog());
        assert!(!m.is_additive());
    }

    #[test]
    fn shader_kind_table() {
        let cases: &[(&str, ShaderKind)] = &[
            ("LightmappedGeneric", ShaderKind::LightmappedGeneric),
            ("VertexLitGeneric", ShaderKind::VertexLitGeneric),
            ("WorldVertexTransition", ShaderKind::WorldVertexTransition),
            ("UnlitGeneric", ShaderKind::UnlitGeneric),
            ("Water", ShaderKind::Water),
            // Shipped HL2 sky materials are lowercase `sky`.
            ("sky", ShaderKind::Sky),
            ("Sky", ShaderKind::Sky),
            ("DecalModulate", ShaderKind::DecalModulate),
            ("Modulate", ShaderKind::Modulate),
            ("Sprite", ShaderKind::Sprite),
            ("Refract", ShaderKind::Refract),
            ("UnlitTwoTexture", ShaderKind::UnlitTwoTexture),
            ("SolidEnergy", ShaderKind::SolidEnergy),
            (
                "LightmappedReflective",
                ShaderKind::Other("LightmappedReflective".to_string()),
            ),
            ("SubRect", ShaderKind::Other("SubRect".to_string())),
        ];
        for (shader, expected) in cases {
            let src = format!(r#""{shader}" {{ "$basetexture" "x/y" }}"#);
            let m = VmtMaterial::parse(&src).unwrap();
            assert_eq!(m.shader, *shader, "shader name preserved exactly");
            assert_eq!(&m.shader_kind(), expected, "shader {shader}");
        }
        // Empty params block is a valid material.
        let m = VmtMaterial::parse(r#""LightmappedGeneric" {}"#).unwrap();
        assert_eq!(m.base_texture(), None);
        assert_eq!(m.texture_path("$basetexture"), None);
    }

    /// Real-file smoke test against the shipped HL2 install, gated on
    /// `HL2_DIR` (the HL2 root containing `hl2/hl2_misc_dir.vpk`). Skips
    /// cleanly when the variable is unset or the VPK is absent.
    #[test]
    fn hl2_dir_real_vmt_from_hl2_misc() {
        use std::path::Path;

        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            return;
        };
        let vpk_path = Path::new(&hl2_dir).join("hl2").join("hl2_misc_dir.vpk");
        if !vpk_path.exists() {
            return;
        }
        let archive = asset_vpk::VpkArchive::open(&vpk_path).expect("open hl2_misc_dir.vpk");

        // Deterministic pick: first .vmt (sorted by path) that parses as a
        // LightmappedGeneric with a base texture.
        let mut paths: Vec<&str> = archive
            .entries()
            .filter(|e| e.path.ends_with(".vmt"))
            .map(|e| e.path.as_str())
            .collect();
        paths.sort_unstable();
        assert!(!paths.is_empty(), "hl2_misc should contain .vmt entries");

        let mut found: Option<(String, VmtMaterial)> = None;
        for path in &paths {
            let bytes = archive.read_path(path).expect("read vmt entry");
            let text = String::from_utf8_lossy(&bytes);
            if let Ok(m) = VmtMaterial::parse(&text) {
                if m.shader_kind() == ShaderKind::LightmappedGeneric && m.base_texture().is_some() {
                    found = Some((path.to_string(), m));
                    break;
                }
            }
        }
        let (path, material) = found.expect("a parseable LightmappedGeneric VMT in hl2_misc");
        println!(
            "real VMT: {path} shader={} basetexture={:?}",
            material.shader,
            material.base_texture()
        );
        assert_eq!(material.shader_kind(), ShaderKind::LightmappedGeneric);
        let base = material.base_texture().unwrap();
        let texture_path = material
            .texture_path("$basetexture")
            .expect("base texture path");
        // Independent recomputation for the simple shipped form.
        let expected = format!(
            "materials/{}.vtf",
            base.to_lowercase()
                .replace('\\', "/")
                .trim_start_matches("materials/")
                .trim_end_matches(".vtf")
        );
        assert_eq!(texture_path, expected);
        assert!(texture_path.starts_with("materials/"));
        assert!(texture_path.ends_with(".vtf"));
        assert!(!texture_path.contains('\\'));
    }
}
