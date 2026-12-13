#![forbid(unsafe_code)]
//! KeyValues v1 parser shared by VMT materials, BSP entity lumps and config files.
//!
//! Grammar notes (see `docs/FORMATS.md`):
//! - quoted strings with `\"`, `\\`, `\n`, `\t`, `\r`, `\'` escapes; unquoted
//!   tokens also legal as keys and values
//! - `//` line comments and `/* ... */` block comments (non-nested)
//! - nested objects in braces; duplicate keys are preserved in order
//! - top level may be a stream of key/value pairs and/or brace objects
//!   (entity lump) or a single named root object (VMT)
//!
//! ## What `KvDocument::root` contains
//!
//! `root` is a synthetic top-level object whose `entries` are exactly the
//! top-level items of the input, in order. Nothing is unwrapped or dropped:
//!
//! - **Named root (VMT):** `"LightmappedGeneric" { ... }` parses to a single
//!   entry `("LightmappedGeneric", Object(params))`. Use
//!   [`KvDocument::root_name`] / [`KvDocument::root_object`] to unwrap it.
//! - **Entity lump:** a sequence of anonymous `{ ... }` blocks parses to one
//!   entry per block with the empty key `""`:
//!   `("", Object(entity0)), ("", Object(entity1)), ...` in file order, so
//!   the first entry is `worldspawn`. Use [`KvDocument::entities`] to iterate
//!   just the block objects.
//! - **Bare pairs (config files):** `"a" "1" "b" 2` parses to
//!   `[("a", Str("1")), ("b", Str("2"))]` and `root.get("a")` works directly.
//! - **Empty input** (or only comments/whitespace) parses to an empty `root`.
//!
//! If a named-object pair is not the *only* top-level item, it is kept in
//! `root.entries` like everything else; `root_name()` then returns `None`
//! and `root_object()` returns `&root`.
//!
//! # Examples
//!
//! ```
//! let doc = asset_kv::parse("\"LightmappedGeneric\" { \"$basetexture\" \"x/y\" }").unwrap();
//! assert_eq!(doc.root_name(), Some("LightmappedGeneric"));
//! assert_eq!(doc.root_object().get_str("$basetexture"), Some("x/y"));
//! ```
//!
//! ```
//! let doc = asset_kv::parse("{ \"classname\" \"worldspawn\" } { \"classname\" \"light\" }").unwrap();
//! let names: Vec<Option<&str>> = doc.entities().map(|e| e.get_str("classname")).collect();
//! assert_eq!(names, [Some("worldspawn"), Some("light")]);
//! ```
//!
//! ## Scalar and tolerance policies
//!
//! - The parser stores **every scalar as [`KvValue::Str`] with its original
//!   text preserved exactly** (`"0.70"` stays `"0.70"`; `1e3` stays `"1e3"`).
//!   The typed getters ([`KvObject::get_f32`], [`KvObject::get_i64`]) parse
//!   on demand. [`KvValue::Int`] / [`KvValue::Float`] exist for manually
//!   constructed documents (back-compat with the original stub) and are never
//!   produced by the parser.
//! - Escapes: `\"` -> `"`, `\\` -> `\`, `\n` -> newline, `\t` -> tab,
//!   `\r` -> CR, `\'` -> `'`. A backslash before any other character is kept
//!   verbatim (both characters), so unquoted-style Windows paths inside
//!   quotes such as `"models\props\foo"` survive unchanged.
//! - A UTF-8 BOM at the start of the input is skipped. CRLF is ordinary
//!   whitespace outside strings. NUL bytes outside strings are also treated
//!   as whitespace (entity lumps are often NUL-terminated slices).
//! - `$` / `%` / `#` directives are ordinary tokens/keys: `#base "x.vmt"`
//!   parses as the pair `("#base", Str("x.vmt"))`. Unlike noclip.website we
//!   do **not** treat `#` as a line comment.
//! - Nesting deeper than [`MAX_DEPTH`] is an error ([`KvError::NestingTooDeep`]),
//!   never a stack overflow.
//! - Trailing garbage is not silently dropped: well-formed extra pairs or
//!   blocks after a root object are parsed as further top-level items, while
//!   malformed trailing input (a stray `}`, a dangling key, an unterminated
//!   string/comment) is an error carrying a byte offset.
//! - Key lookup is ASCII case-insensitive; original key casing is preserved
//!   in `entries`.

use thiserror::Error;

/// Maximum object nesting depth accepted by [`parse`].
///
/// Source data nests only a handful of levels deep; 64 is generous headroom
/// that still bounds recursion (and recursive drop of `KvObject`) safely.
pub const MAX_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub enum KvValue {
    /// A scalar with its original text preserved exactly. The parser stores
    /// every scalar (quoted or unquoted, numeric or not) in this variant.
    Str(String),
    /// Manually-constructed integer scalar. Never produced by [`parse`].
    Int(i64),
    /// Manually-constructed float scalar. Never produced by [`parse`].
    Float(f32),
    /// A nested `{ ... }` object.
    Object(KvObject),
}

impl KvValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            KvValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&KvObject> {
        match self {
            KvValue::Object(o) => Some(o),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct KvObject {
    /// Order-preserving; duplicate keys are legal in Source data.
    pub entries: Vec<(String, KvValue)>,
}

impl KvObject {
    /// First value whose key matches case-insensitively (Source semantics).
    pub fn get(&self, key: &str) -> Option<&KvValue> {
        self.entries
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v)
    }

    /// All values whose key matches case-insensitively, in file order.
    pub fn get_all(&self, key: &str) -> impl Iterator<Item = &KvValue> {
        self.entries
            .iter()
            .filter(move |(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v)
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            KvValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.get(key)? {
            KvValue::Float(f) => Some(*f),
            KvValue::Int(i) => Some(*i as f32),
            KvValue::Str(s) => parse_f32_text(s),
            _ => None,
        }
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        match self.get(key)? {
            KvValue::Int(i) => Some(*i),
            KvValue::Float(f) => Some(*f as i64),
            KvValue::Str(s) => parse_i64_text(s),
            _ => None,
        }
    }

    /// Source booleans are usually `1`/`0`; `true`/`yes`/`on` (any case) are
    /// also accepted, as are their negations. Anything else is `None`.
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.get(key)? {
            KvValue::Int(i) => Some(*i != 0),
            KvValue::Float(f) => Some(*f != 0.0),
            KvValue::Str(s) => {
                let v = s.trim();
                if v == "1"
                    || v.eq_ignore_ascii_case("true")
                    || v.eq_ignore_ascii_case("yes")
                    || v.eq_ignore_ascii_case("on")
                {
                    Some(true)
                } else if v == "0"
                    || v.eq_ignore_ascii_case("false")
                    || v.eq_ignore_ascii_case("no")
                    || v.eq_ignore_ascii_case("off")
                {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn get_object(&self, key: &str) -> Option<&KvObject> {
        match self.get(key)? {
            KvValue::Object(o) => Some(o),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct KvDocument {
    /// Synthetic top-level object; see the crate docs for the exact shape
    /// in each case (named root / entity lump / bare pairs / empty).
    pub root: KvObject,
}

impl KvDocument {
    /// The name of a single named root object, e.g. `Some("LightmappedGeneric")`
    /// for a VMT. `None` for entity lumps, bare pair streams, empty input,
    /// and any document with more than one top-level item.
    pub fn root_name(&self) -> Option<&str> {
        match self.root.entries.as_slice() {
            [(name, KvValue::Object(_))] if !name.is_empty() => Some(name),
            _ => None,
        }
    }

    /// The inner object of a single named root (VMT parameters), or `&root`
    /// itself when the document has no single named root object.
    pub fn root_object(&self) -> &KvObject {
        if let [(name, KvValue::Object(obj))] = self.root.entries.as_slice() {
            if !name.is_empty() {
                return obj;
            }
        }
        &self.root
    }

    /// Anonymous top-level `{ ... }` blocks, in file order (entity-lump
    /// shape: the first block is `worldspawn`).
    pub fn entities(&self) -> impl Iterator<Item = &KvObject> {
        self.root.entries.iter().filter_map(|(k, v)| match v {
            KvValue::Object(o) if k.is_empty() => Some(o),
            _ => None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum KvError {
    #[error("unexpected end of input at byte {0}")]
    UnexpectedEof(usize),
    #[error("unbalanced brace at byte {0}")]
    UnbalancedBrace(usize),
    #[error("unterminated string at byte {0}")]
    UnterminatedString(usize),
    #[error("unexpected token {token:?} at byte {pos}")]
    UnexpectedToken { token: String, pos: usize },
    /// Byte offset of the opening `/*`.
    #[error("unterminated comment at byte {0}")]
    UnterminatedComment(usize),
    /// Byte offset of the `{` that exceeded [`MAX_DEPTH`].
    #[error("nesting too deep at byte {pos} (depth {depth}, limit {MAX_DEPTH})")]
    NestingTooDeep { pos: usize, depth: usize },
}

/// Parse a KeyValues document. Accepts both a single root object (VMT) and a
/// bare sequence of pairs/objects (entity lump); see the crate-level docs
/// for the exact `root` shape in each case.
pub fn parse(input: &str) -> Result<KvDocument, KvError> {
    Parser::new(input).parse_document()
}

/// Parse bytes as KeyValues, lossily decoding UTF-8 first.
///
/// Entity lumps are ASCII in practice; invalid bytes become U+FFFD rather
/// than an error, which keeps this a total function for [`parse`]-shaped
/// callers holding raw lump bytes.
pub fn parse_bytes(bytes: &[u8]) -> Result<KvDocument, KvError> {
    let text = String::from_utf8_lossy(bytes);
    parse(&text)
}

fn parse_f32_text(text: &str) -> Option<f32> {
    let trimmed = text.trim();
    if let Ok(v) = trimmed.parse::<f32>() {
        return Some(v);
    }
    // Shipped VMTs contain numbers with a trailing garbage letter attached
    // (noclip.website drops it at parse time; we preserve the stored text
    // and tolerate it only here, at conversion time).
    let stripped = trimmed.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    if stripped.len() != trimmed.len() {
        if let Ok(v) = stripped.parse::<f32>() {
            return Some(v);
        }
    }
    None
}

fn parse_i64_text(text: &str) -> Option<i64> {
    let trimmed = text.trim();
    if let Ok(v) = trimmed.parse::<i64>() {
        return Some(v);
    }
    // Consistent with the stub's Float -> Int truncation: "3.9" reads as 3.
    parse_f32_text(trimmed).map(|f| f as i64)
}

fn is_space(b: u8) -> bool {
    // NUL is whitespace too: entity lump slices are often NUL-terminated.
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C | 0x00)
}

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        let bytes = input.as_bytes();
        // Tolerate a UTF-8 BOM (EF BB BF) at the very start.
        let pos = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            3
        } else {
            0
        };
        Self { input, bytes, pos }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.bytes[self.pos..].starts_with(pat)
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), KvError> {
        loop {
            match self.peek() {
                None => return Ok(()),
                Some(b) if is_space(b) => {
                    self.pos += 1;
                }
                Some(b'/') if self.starts_with(b"//") => {
                    while let Some(b) = self.peek() {
                        if b == b'\n' {
                            break;
                        }
                        self.pos += 1;
                    }
                }
                Some(b'/') if self.starts_with(b"/*") => {
                    let start = self.pos;
                    self.pos += 2;
                    let mut closed = false;
                    while self.peek().is_some() {
                        if self.starts_with(b"*/") {
                            self.pos += 2;
                            closed = true;
                            break;
                        }
                        self.pos += 1;
                    }
                    if !closed {
                        return Err(KvError::UnterminatedComment(start));
                    }
                }
                Some(_) => return Ok(()),
            }
        }
    }

    fn parse_quoted(&mut self) -> Result<String, KvError> {
        // Caller has ensured bytes[pos] == '"'.
        let start = self.pos;
        self.pos += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(b) = self.peek() else {
                return Err(KvError::UnterminatedString(start));
            };
            self.pos += 1;
            match b {
                b'"' => break,
                b'\\' => {
                    let Some(esc) = self.peek() else {
                        return Err(KvError::UnterminatedString(start));
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        b'r' => out.push(b'\r'),
                        b'\'' => out.push(b'\''),
                        // Unknown escape: keep both characters verbatim so
                        // paths like "models\props\foo" survive intact.
                        other => {
                            out.push(b'\\');
                            out.push(other);
                        }
                    }
                }
                _ => out.push(b),
            }
        }
        // `out` is built from a valid `&str` plus ASCII escape insertions,
        // so it is valid UTF-8; fall back to lossy rather than ever panic.
        Ok(match String::from_utf8(out) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        })
    }

    fn parse_bare(&mut self) -> Result<String, KvError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if is_space(b) || b == b'{' || b == b'}' || b == b'"' {
                break;
            }
            if b == b'/' && (self.starts_with(b"//") || self.starts_with(b"/*")) {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            // Defensive: callers dispatch delimiters elsewhere, so this is
            // unreachable in practice — error instead of looping forever.
            let token = self
                .peek()
                .map_or_else(String::new, |b| (b as char).to_string());
            return Err(KvError::UnexpectedToken { token, pos: start });
        }
        // Token boundaries sit on ASCII delimiters (or EOF); multi-byte
        // UTF-8 sequences contain no ASCII bytes, so this slice is valid.
        Ok(self.input[start..self.pos].to_string())
    }

    /// A quoted or bare string token (used for both keys and scalar values).
    fn parse_string_token(&mut self) -> Result<String, KvError> {
        self.skip_ws_and_comments()?;
        match self.peek() {
            None => Err(KvError::UnexpectedEof(self.pos)),
            Some(b'"') => self.parse_quoted(),
            Some(b'{') => Err(KvError::UnexpectedToken {
                token: "{".to_string(),
                pos: self.pos,
            }),
            Some(b'}') => Err(KvError::UnexpectedToken {
                token: "}".to_string(),
                pos: self.pos,
            }),
            Some(_) => self.parse_bare(),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<KvValue, KvError> {
        self.skip_ws_and_comments()?;
        let pos = self.pos;
        match self.peek() {
            None => Err(KvError::UnexpectedEof(pos)),
            Some(b'{') => {
                if depth >= MAX_DEPTH {
                    return Err(KvError::NestingTooDeep { pos, depth });
                }
                self.pos += 1;
                Ok(KvValue::Object(self.parse_object_body(depth + 1, pos)?))
            }
            Some(b'}') => Err(KvError::UnexpectedToken {
                token: "}".to_string(),
                pos,
            }),
            Some(_) => Ok(KvValue::Str(self.parse_string_token()?)),
        }
    }

    fn parse_object_body(&mut self, depth: usize, opening_pos: usize) -> Result<KvObject, KvError> {
        let mut obj = KvObject::default();
        loop {
            self.skip_ws_and_comments()?;
            match self.peek() {
                None => return Err(KvError::UnbalancedBrace(opening_pos)),
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(obj);
                }
                Some(b'{') => {
                    return Err(KvError::UnexpectedToken {
                        token: "{".to_string(),
                        pos: self.pos,
                    });
                }
                Some(_) => {
                    let key = self.parse_string_token()?;
                    let value = self.parse_value(depth)?;
                    obj.entries.push((key, value));
                }
            }
        }
    }

    fn parse_document(&mut self) -> Result<KvDocument, KvError> {
        let mut root = KvObject::default();
        loop {
            self.skip_ws_and_comments()?;
            match self.peek() {
                None => break,
                Some(b'}') => return Err(KvError::UnbalancedBrace(self.pos)),
                Some(b'{') => {
                    let opening = self.pos;
                    self.pos += 1;
                    let obj = self.parse_object_body(1, opening)?;
                    root.entries.push((String::new(), KvValue::Object(obj)));
                }
                Some(_) => {
                    let key = self.parse_string_token()?;
                    let value = self.parse_value(0)?;
                    root.entries.push((key, value));
                }
            }
        }
        Ok(KvDocument { root })
    }
}

#[cfg(test)]
mod tests {
    use super::{KvError, MAX_DEPTH, parse, parse_bytes};

    #[test]
    fn vmt_named_root_shape() {
        let doc = parse(
            r#""LightmappedGeneric"
            {
                "$basetexture" "dev/dev_measuregeneric01b"
                "$surfaceprop" "metal"
                "$mostlyopaque" "1"
            }"#,
        )
        .unwrap();
        assert_eq!(doc.root.entries.len(), 1);
        assert_eq!(doc.root.entries[0].0, "LightmappedGeneric");
        assert_eq!(doc.root_name(), Some("LightmappedGeneric"));
        let params = doc.root_object();
        assert_eq!(
            params.get_str("$basetexture"),
            Some("dev/dev_measuregeneric01b")
        );
        assert_eq!(params.get_str("$SURFACEPROP"), Some("metal"));
        assert_eq!(params.get_bool("$mostlyopaque"), Some(true));
        // The faithful top-level view is reachable too.
        assert!(doc.root.get_object("lightmappedgeneric").is_some());
    }

    #[test]
    fn entity_lump_shape_worldspawn_first() {
        let doc = parse(
            "{\n\
             \"world_maxs\" \"4144 2496 2560\"\n\
             \"skyname\" \"sky_day01_01_hdr\"\n\
             \"classname\" \"worldspawn\"\n\
             \"mapversion\" \"5366\"\n\
             }\n\
             {\n\
             \"origin\" \"-7424 -4608 924\"\n\
             \"classname\" \"light_environment\"\n\
             \"hammerid\" \"168830\"\n\
             }\n",
        )
        .unwrap();
        assert_eq!(doc.root.entries.len(), 2);
        assert_eq!(doc.root_name(), None);
        let entities: Vec<_> = doc.entities().collect();
        assert_eq!(entities.len(), 2);
        assert_eq!(entities[0].get_str("classname"), Some("worldspawn"));
        assert_eq!(entities[0].get_i64("mapversion"), Some(5366));
        assert_eq!(entities[1].get_str("classname"), Some("light_environment"));
        // Anonymous blocks are stored under the empty key, in order.
        assert_eq!(doc.root.entries[0].0, "");
        assert_eq!(doc.root.entries[1].0, "");
    }

    #[test]
    fn single_anonymous_block_is_one_entity() {
        let doc = parse(r#"{ "classname" "worldspawn" }"#).unwrap();
        assert_eq!(doc.entities().count(), 1);
        assert_eq!(doc.root_name(), None);
        assert_eq!(
            doc.entities().next().unwrap().get_str("classname"),
            Some("worldspawn")
        );
    }

    #[test]
    fn bare_pairs_top_level() {
        let doc = parse(r#""a" "1" b 2 "c" { "d" "3" }"#).unwrap();
        assert_eq!(doc.root.entries.len(), 3);
        assert_eq!(doc.root.get_str("a"), Some("1"));
        assert_eq!(doc.root.get_i64("b"), Some(2));
        assert_eq!(doc.root.get_object("c").unwrap().get_str("d"), Some("3"));
        assert_eq!(doc.root_name(), None);
    }

    #[test]
    fn nested_objects() {
        let doc = parse(
            r#""cfg" { "node" { "a" "1" "deep" { "b" "2" } } "connections" { "onspawn" "x,y" } }"#,
        )
        .unwrap();
        let cfg = doc.root_object();
        assert_eq!(cfg.get_object("node").unwrap().get_str("a"), Some("1"));
        assert_eq!(
            cfg.get_object("node")
                .unwrap()
                .get_object("deep")
                .unwrap()
                .get_str("b"),
            Some("2")
        );
        assert_eq!(
            cfg.get_object("connections").unwrap().get_str("onspawn"),
            Some("x,y")
        );
    }

    #[test]
    fn escapes_in_quoted_strings() {
        let doc = parse(r#""k\"ey" "a\"b\\c\nd\te\rf\'g""#).unwrap();
        assert_eq!(doc.root.entries.len(), 1);
        assert_eq!(doc.root.entries[0].0, "k\"ey");
        assert_eq!(doc.root.get_str("k\"ey"), Some("a\"b\\c\nd\te\rf'g"));
    }

    #[test]
    fn unknown_escape_preserved_verbatim() {
        // Windows-style single backslashes in a quoted path must survive.
        let doc = parse(r#""path" "models\props\foo""#).unwrap();
        assert_eq!(doc.root.get_str("path"), Some(r"models\props\foo"));
    }

    #[test]
    fn comments_bom_and_crlf() {
        let input = "\u{FEFF}\"a\" // trailing comment\r\n \"1\" /* block\r\n spanning */ \"b\"\t\"2\" // final comment, no newline";
        let doc = parse(input).unwrap();
        assert_eq!(doc.root.get_str("a"), Some("1"));
        assert_eq!(doc.root.get_str("b"), Some("2"));
        assert_eq!(doc.root.entries.len(), 2);
    }

    #[test]
    fn comment_between_key_and_value_and_adjacent() {
        let doc = parse("\"a\"//adjacent\n\"1\" \"b\" /* mid */ \"2\"").unwrap();
        assert_eq!(doc.root.get_str("a"), Some("1"));
        assert_eq!(doc.root.get_str("b"), Some("2"));
    }

    #[test]
    fn directives_are_plain_tokens() {
        let doc = parse(
            r#"#base "shared.vmt" %keywords { "k" "v" } "root" { "$basetexture" foo/bar "$surfaceprop" "water" }"#,
        )
        .unwrap();
        // More than one top-level item: nothing is unwrapped.
        assert_eq!(doc.root_name(), None);
        assert_eq!(doc.root.get_str("#base"), Some("shared.vmt"));
        assert_eq!(
            doc.root.get_object("%keywords").unwrap().get_str("k"),
            Some("v")
        );
        assert_eq!(
            doc.root.get_object("root").unwrap().get_str("$basetexture"),
            Some("foo/bar")
        );
    }

    #[test]
    fn duplicate_keys_preserved_in_order() {
        let doc = parse(r#""obj" { "dup" "1" "Dup" "2" "other" "x" "dup" "3" }"#).unwrap();
        let obj = doc.root_object();
        // First match wins for get(); entries preserve all duplicates in
        // order, with original casing; get_all returns them in order.
        assert_eq!(obj.get_str("dup"), Some("1"));
        let keys: Vec<&str> = obj.entries.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["dup", "Dup", "other", "dup"]);
        let values: Vec<Option<&str>> = obj.get_all("DUP").map(|v| v.as_str()).collect();
        assert_eq!(values, [Some("1"), Some("2"), Some("3")]);
        assert_eq!(obj.len(), 4);
    }

    #[test]
    fn case_insensitive_lookup_preserves_casing() {
        let doc = parse(r#""ClassName" "worldspawn""#).unwrap();
        assert_eq!(doc.root.entries[0].0, "ClassName");
        assert_eq!(doc.root.get_str("classname"), Some("worldspawn"));
        assert_eq!(doc.root.get_str("CLASSNAME"), Some("worldspawn"));
        assert!(doc.root.contains_key("cLaSsNaMe"));
        assert!(!doc.root.contains_key("missing"));
    }

    #[test]
    fn scalar_text_preserved_and_typed_getters_parse() {
        let doc = parse(
            r#""ints" "5366" "float" "7900.0" "trailingzero" "0.70" "exp" 1e3 "neg" "-1" "half" ".7" "bad" "abc" "vec" "237 218 143 800""#,
        )
        .unwrap();
        // Original text is preserved exactly, never reformatted.
        assert_eq!(doc.root.get_str("trailingzero"), Some("0.70"));
        assert_eq!(doc.root.get_str("exp"), Some("1e3"));
        assert_eq!(doc.root.get_str("float"), Some("7900.0"));
        // Typed getters parse on demand.
        assert_eq!(doc.root.get_i64("ints"), Some(5366));
        assert_eq!(doc.root.get_f32("float"), Some(7900.0));
        assert_eq!(doc.root.get_f32("exp"), Some(1000.0));
        assert_eq!(doc.root.get_i64("neg"), Some(-1));
        assert_eq!(doc.root.get_f32("half"), Some(0.7));
        // A float string truncates for get_i64 (stub Float semantics).
        assert_eq!(doc.root.get_i64("float"), Some(7900));
        // Non-numerics, and whole-vector strings, are not scalar numbers.
        assert_eq!(doc.root.get_f32("bad"), None);
        assert_eq!(doc.root.get_i64("bad"), None);
        assert_eq!(doc.root.get_f32("vec"), None);
    }

    #[test]
    fn typed_getters_tolerate_trailing_letter_quirk() {
        // noclip.website drops a trailing garbage letter from unquoted
        // numbers at parse time (the printout_sheet.vmt "y"). We preserve
        // the text but tolerate it at conversion time.
        let doc = parse(r#""x" 1y "f" "1.5f""#).unwrap();
        assert_eq!(doc.root.get_str("x"), Some("1y"));
        assert_eq!(doc.root.get_f32("x"), Some(1.0));
        assert_eq!(doc.root.get_i64("x"), Some(1));
        assert_eq!(doc.root.get_f32("f"), Some(1.5));
    }

    #[test]
    fn typed_getters_on_wrong_variant_return_none() {
        let doc = parse(r#""obj" { "a" "1" } "s" "text""#).unwrap();
        assert_eq!(doc.root.get_str("obj"), None);
        assert_eq!(doc.root.get_object("s"), None);
        assert_eq!(doc.root.get_f32("obj"), None);
        assert_eq!(doc.root.get_bool("s"), None);
        assert_eq!(doc.root.get_bool("missing"), None);
    }

    #[test]
    fn get_bool_variants() {
        let doc = parse(r#""a" "yes" "b" "OFF" "c" "0" "d" "maybe""#).unwrap();
        assert_eq!(doc.root.get_bool("a"), Some(true));
        assert_eq!(doc.root.get_bool("b"), Some(false));
        assert_eq!(doc.root.get_bool("c"), Some(false));
        assert_eq!(doc.root.get_bool("d"), None);
    }

    #[test]
    fn empty_values_objects_and_input() {
        let doc = parse(r#""empty" "" "obj" {}"#).unwrap();
        assert_eq!(doc.root.get_str("empty"), Some(""));
        assert_eq!(doc.root.get_object("obj").unwrap().len(), 0);
        assert!(doc.root.get_object("obj").unwrap().is_empty());

        for input in [
            "",
            "   \n\t  ",
            "// only a comment",
            "/* only this */",
            "\u{0}\r\n",
        ] {
            let doc = parse(input).unwrap();
            assert!(doc.root.is_empty(), "input {input:?} should be empty");
            assert_eq!(doc.root_name(), None);
            assert_eq!(doc.entities().count(), 0);
        }
    }

    #[test]
    fn unterminated_string_error_has_offset() {
        let input = r#""a" "unterminated"#;
        let value_quote = input.rfind("\"unterminated").unwrap();
        assert_eq!(parse(input), Err(KvError::UnterminatedString(value_quote)));
        // Backslash at EOF is also an unterminated string, not a panic.
        assert_eq!(
            parse(r#""a" "ends with slash\"#),
            Err(KvError::UnterminatedString(4))
        );
    }

    #[test]
    fn unbalanced_brace_errors() {
        // EOF inside an object: error points at the opening brace.
        let input = r#""root" { "a" "1""#;
        assert_eq!(parse(input), Err(KvError::UnbalancedBrace(7)));
        // A stray closing brace at top level is unbalanced too.
        let input = r#""a" "1" }"#;
        assert_eq!(
            parse(input),
            Err(KvError::UnbalancedBrace(input.rfind('}').unwrap()))
        );
    }

    #[test]
    fn missing_value_errors() {
        assert_eq!(parse("\"a\""), Err(KvError::UnexpectedEof(3)));
        assert_eq!(
            parse(r#""a" }"#),
            Err(KvError::UnexpectedToken {
                token: "}".to_string(),
                pos: 4,
            })
        );
        assert_eq!(parse("{"), Err(KvError::UnbalancedBrace(0)));
    }

    #[test]
    fn unterminated_block_comment_error_has_offset() {
        let input = r#""a" "1" /* never closed"#;
        assert_eq!(
            parse(input),
            Err(KvError::UnterminatedComment(input.find("/*").unwrap()))
        );
    }

    #[test]
    fn nesting_depth_limit_is_an_error_not_overflow() {
        // Moderately deep nesting parses fine. The document below has
        // 1 + 16 opening braces ("r" plus sixteen "a" objects).
        let mut ok = String::from("\"r\" {");
        for _ in 0..16 {
            ok.push_str(" \"a\" {");
        }
        ok.push_str(" \"leaf\" \"1\"");
        for _ in 0..17 {
            ok.push('}');
        }
        assert!(parse(&ok).is_ok(), "moderately nested doc should parse");

        // Beyond MAX_DEPTH: typed error, no stack overflow.
        let mut deep = String::from("\"r\" {");
        for _ in 0..(MAX_DEPTH + 16) {
            deep.push_str(" \"a\" {");
        }
        deep.push_str(" \"leaf\" \"1\"");
        for _ in 0..(MAX_DEPTH + 17) {
            deep.push('}');
        }
        match parse(&deep) {
            Err(KvError::NestingTooDeep { pos, depth }) => {
                assert_eq!(depth, MAX_DEPTH);
                assert!(deep.as_bytes()[pos] == b'{');
            }
            other => panic!("expected NestingTooDeep, got {other:?}"),
        }
    }

    #[test]
    fn trailing_garbage_policy() {
        // Well-formed extra pairs after a root object are data, parsed as
        // further top-level items (and therefore disable root unwrapping).
        let doc = parse(r#""Root" { "a" "1" } "extra" "x""#).unwrap();
        assert_eq!(doc.root.entries.len(), 2);
        assert_eq!(doc.root_name(), None);
        assert_eq!(doc.root.get_str("extra"), Some("x"));

        // Malformed trailing input is an error, never silently dropped:
        // a dangling key at EOF...
        let dangling = r#""Root" { "a" "1" } "dangling""#;
        assert_eq!(parse(dangling), Err(KvError::UnexpectedEof(dangling.len())));
        // ...and a stray closing brace (checked just below).
        assert!(matches!(
            parse(r#""Root" { "a" "1" }}"#),
            Err(KvError::UnbalancedBrace(_))
        ));

        // Trailing whitespace/comments are fine.
        assert!(parse("\"Root\" { \"a\" \"1\" } // done\n").is_ok());
    }

    #[test]
    fn parse_bytes_is_lossy_and_never_panics() {
        let mut bytes = vec![0xEF, 0xBB, 0xBF];
        bytes.extend_from_slice(b"\"a\" \"");
        bytes.push(0xFF);
        bytes.extend_from_slice(b"\"");
        let doc = parse_bytes(&bytes).unwrap();
        assert_eq!(doc.root.get_str("a"), Some("\u{FFFD}"));
        assert!(parse_bytes(b"").unwrap().root.is_empty());
        // Lone invalid bytes decode lossily to a dangling bare key token:
        // a clean error (or empty result), never a panic.
        assert!(parse_bytes(&[0xFF, 0xFE]).is_err());
    }

    #[test]
    fn mutation_fuzz_never_panics() {
        // Deterministic pseudo-random mutations of a valid document: parse
        // must always return (Ok or Err), never panic or hang.
        const BASE: &str = "\"LightmappedGeneric\" { \"$basetexture\" \"dev/dev_measure01\" \
            // comment\n \"$surfaceprop\" \"metal\" \"dup\" \"1\" \"dup\" \"2\" \
            \"sub\" { \"k\" \"a\\\"b\\\\c\" } } /* block */";
        const ALPHABET: &[u8] = b"\"{}/\\*ab17 \n\t\x00.eE$-";
        let mut lcg = Lcg(0x853c_49e6_748f_ea9b);
        for _ in 0..4000 {
            let mut bytes = BASE.as_bytes().to_vec();
            let mutations = 1 + (lcg.next() % 8) as usize;
            for _ in 0..mutations {
                let at = (lcg.next() as usize) % bytes.len();
                let ch = ALPHABET[(lcg.next() as usize) % ALPHABET.len()];
                bytes[at] = ch;
            }
            // Occasionally truncate at an arbitrary (ASCII) boundary.
            if lcg.next() % 3 == 0 {
                let at = (lcg.next() as usize) % bytes.len();
                bytes.truncate(at);
            }
            let text = String::from_utf8(bytes).expect("mutations stay ASCII");
            let _ = parse(&text);
        }
        // Pure token soup from the same generator also just returns.
        for _ in 0..1000 {
            let len = (lcg.next() % 64) as usize;
            let mut bytes = Vec::with_capacity(len);
            for _ in 0..len {
                bytes.push(ALPHABET[(lcg.next() as usize) % ALPHABET.len()]);
            }
            let text = String::from_utf8(bytes).expect("alphabet stays ASCII");
            let _ = parse(&text);
        }
    }

    /// Minimal LCG (Knuth MMIX constants) so the mutation test needs no dep.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
    }
}
