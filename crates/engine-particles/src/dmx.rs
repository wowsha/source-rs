//! Minimal binary DMX reader.
//!
//! Source 1 particle files (`.pcf`) are stored as binary DMX v2 ("pcf" format
//! version 1). This parser reads the generic DMX element/attribute tree:
//! magic header, string table, element table and attribute values (scalars,
//! vectors, colours, arrays, element references). Layout verified against
//! shipped HL2 PCFs and the noclip DMX reader (MIT); this implementation is
//! original Rust with bounds checks on every read.

use std::collections::HashMap;

/// An attribute value in a DMX element tree.
#[derive(Debug, Clone, PartialEq)]
pub enum DmxValue {
    /// Reference to an element index in [`DmxFile::elements`].
    Element(usize),
    Int(u32),
    Float(f32),
    Bool(bool),
    String(String),
    Void(Vec<u8>),
    /// Time in seconds (`u32` ticks of 1/10000 s).
    Time(f32),
    /// Normalized RGBA colour, 0..1.
    Color([f32; 4]),
    Vector2([f32; 2]),
    Vector3([f32; 3]),
    Vector4([f32; 4]),
    QAngle([f32; 3]),
    Quaternion([f32; 4]),
    VMatrix([f32; 16]),
    Array(Vec<DmxValue>),
}

impl DmxValue {
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            DmxValue::Float(v) => Some(*v),
            DmxValue::Int(v) => Some(*v as f32),
            DmxValue::Time(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            DmxValue::Int(v) => Some(i64::from(*v)),
            DmxValue::Float(v) => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            DmxValue::Bool(v) => Some(*v),
            DmxValue::Int(v) => Some(*v != 0),
            DmxValue::Float(v) => Some(*v != 0.0),
            DmxValue::String(s) => {
                Some(!s.is_empty() && s != "0" && !s.eq_ignore_ascii_case("false"))
            }
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            DmxValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_vec3(&self) -> Option<[f32; 3]> {
        match self {
            DmxValue::Vector3(v) => Some(*v),
            DmxValue::QAngle(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_vec4(&self) -> Option<[f32; 4]> {
        match self {
            DmxValue::Vector4(v) => Some(*v),
            DmxValue::Color(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_color(&self) -> Option<[f32; 4]> {
        match self {
            DmxValue::Color(v) => Some(*v),
            DmxValue::Vector4(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[DmxValue]> {
        match self {
            DmxValue::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// One named attribute on a DMX element.
#[derive(Debug, Clone)]
pub struct DmxAttribute {
    pub name: String,
    pub value: DmxValue,
}

/// One DMX element (type, name, attributes).
#[derive(Debug, Clone)]
pub struct DmxElement {
    pub type_name: String,
    pub name: String,
    pub attributes: Vec<DmxAttribute>,
}

impl DmxElement {
    pub fn attr(&self, name: &str) -> Option<&DmxValue> {
        self.attributes
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case(name))
            .map(|a| &a.value)
    }

    pub fn f32(&self, name: &str, default: f32) -> f32 {
        self.attr(name)
            .and_then(DmxValue::as_f32)
            .unwrap_or(default)
    }

    pub fn i64(&self, name: &str, default: i64) -> i64 {
        self.attr(name)
            .and_then(DmxValue::as_i64)
            .unwrap_or(default)
    }

    pub fn u32(&self, name: &str, default: u32) -> u32 {
        self.i64(name, i64::from(default))
            .clamp(0, i64::from(u32::MAX)) as u32
    }

    pub fn bool(&self, name: &str, default: bool) -> bool {
        self.attr(name)
            .and_then(DmxValue::as_bool)
            .unwrap_or(default)
    }

    pub fn str(&self, name: &str) -> Option<&str> {
        self.attr(name).and_then(DmxValue::as_str)
    }

    pub fn vec3(&self, name: &str, default: [f32; 3]) -> [f32; 3] {
        self.attr(name)
            .and_then(DmxValue::as_vec3)
            .unwrap_or(default)
    }

    pub fn vec4(&self, name: &str, default: [f32; 4]) -> [f32; 4] {
        self.attr(name)
            .and_then(DmxValue::as_vec4)
            .unwrap_or(default)
    }

    pub fn color(&self, name: &str, default: [f32; 4]) -> [f32; 4] {
        self.attr(name)
            .and_then(DmxValue::as_color)
            .unwrap_or(default)
    }
}

/// A parsed DMX file.
#[derive(Debug, Clone)]
pub struct DmxFile {
    pub version: u32,
    pub format: String,
    pub format_version: u32,
    pub elements: Vec<DmxElement>,
}

impl DmxFile {
    /// Root element (element 0).
    pub fn root(&self) -> Option<&DmxElement> {
        self.elements.first()
    }

    pub fn element(&self, index: usize) -> Option<&DmxElement> {
        self.elements.get(index)
    }

    /// Resolve a `DmxValue::Element` value to the referenced element.
    pub fn element_ref(&self, value: &DmxValue) -> Option<&DmxElement> {
        match value {
            DmxValue::Element(i) => self.element(*i),
            _ => None,
        }
    }
}

/// Parser error message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DmxError(pub String);

impl std::fmt::Display for DmxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DmxError {}

fn err(msg: impl Into<String>) -> DmxError {
    DmxError(msg.into())
}

struct Reader<'a> {
    bytes: &'a [u8],
    off: usize,
    version: u32,
    strings: Vec<String>,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], DmxError> {
        let end = self
            .off
            .checked_add(n)
            .ok_or_else(|| err("DMX offset overflow"))?;
        if end > self.bytes.len() {
            return Err(err(format!(
                "truncated DMX at byte {} (need {n} bytes, file is {})",
                self.off,
                self.bytes.len()
            )));
        }
        let slice = &self.bytes[self.off..end];
        self.off = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, DmxError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, DmxError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, DmxError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, DmxError> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn cstr(&mut self) -> Result<String, DmxError> {
        let rest = &self.bytes[self.off..];
        let Some(len) = rest.iter().position(|&b| b == 0) else {
            return Err(err("unterminated DMX string"));
        };
        let s = String::from_utf8_lossy(&rest[..len]).into_owned();
        self.off += len + 1;
        Ok(s)
    }

    fn table_str(&mut self) -> Result<String, DmxError> {
        let index = if self.version >= 5 {
            self.u32()? as usize
        } else {
            usize::from(self.u16()?)
        };
        self.strings
            .get(index)
            .cloned()
            .ok_or_else(|| err(format!("DMX string index {index} out of range")))
    }

    fn attr_str(&mut self, in_array: bool) -> Result<String, DmxError> {
        if self.version >= 4 && !in_array {
            self.table_str()
        } else {
            self.cstr()
        }
    }

    fn parse_value(&mut self, ty: u8, in_array: bool, depth: u32) -> Result<DmxValue, DmxError> {
        if depth > 64 {
            return Err(err("DMX value nesting too deep"));
        }
        if ty >= 15 {
            let value_ty = ty - 15 + 1;
            let count = self.u32()? as usize;
            // Each array element is at least one byte; guard against huge bogus counts.
            if count > self.bytes.len().saturating_sub(self.off) + 1 {
                return Err(err(format!(
                    "DMX array count {count} exceeds remaining data"
                )));
            }
            let mut out = Vec::with_capacity(count.min(1 << 20));
            for _ in 0..count {
                out.push(self.parse_value(value_ty, true, depth + 1)?);
            }
            return Ok(DmxValue::Array(out));
        }
        Ok(match ty {
            1 => DmxValue::Element(self.u32()? as usize),
            2 => DmxValue::Int(self.u32()?),
            3 => DmxValue::Float(self.f32()?),
            4 => DmxValue::Bool(self.u8()? != 0),
            5 => DmxValue::String(self.attr_str(in_array)?),
            6 => {
                let len = self.u32()? as usize;
                DmxValue::Void(self.take(len)?.to_vec())
            }
            7 => DmxValue::Time(self.u32()? as f32 / 10000.0),
            8 => {
                let b = self.take(4)?;
                DmxValue::Color([
                    f32::from(b[0]) / 255.0,
                    f32::from(b[1]) / 255.0,
                    f32::from(b[2]) / 255.0,
                    f32::from(b[3]) / 255.0,
                ])
            }
            9 => DmxValue::Vector2([self.f32()?, self.f32()?]),
            10 => DmxValue::Vector3([self.f32()?, self.f32()?, self.f32()?]),
            11 => DmxValue::Vector4([self.f32()?, self.f32()?, self.f32()?, self.f32()?]),
            12 => DmxValue::QAngle([self.f32()?, self.f32()?, self.f32()?]),
            13 => DmxValue::Quaternion([self.f32()?, self.f32()?, self.f32()?, self.f32()?]),
            14 => {
                let mut m = [0.0f32; 16];
                for v in &mut m {
                    *v = self.f32()?;
                }
                DmxValue::VMatrix(m)
            }
            other => return Err(err(format!("unknown DMX attribute type {other}"))),
        })
    }
}

/// Parse a binary DMX document (version >= 2).
pub fn parse(bytes: &[u8]) -> Result<DmxFile, DmxError> {
    let mut r = Reader {
        bytes,
        off: 0,
        version: 2,
        strings: Vec::new(),
    };
    let magic_line = r.cstr()?;
    let tokens: Vec<&str> = magic_line.split_whitespace().collect();
    // Expected: <!-- dmx encoding binary <version> format <name> <version> -->
    if tokens.len() < 8
        || tokens[0] != "<!--"
        || tokens[1] != "dmx"
        || tokens[2] != "encoding"
        || tokens[3] != "binary"
    {
        return Err(err(format!("not a binary DMX file: {magic_line:?}")));
    }
    let version: u32 = tokens[4]
        .parse()
        .map_err(|_| err(format!("bad DMX version {:?}", tokens[4])))?;
    if version < 2 {
        return Err(err(format!("unsupported DMX version {version}")));
    }
    if tokens[5] != "format" {
        return Err(err(format!("missing DMX format token: {magic_line:?}")));
    }
    let format = tokens[6].to_string();
    let format_version: u32 = tokens[7]
        .parse()
        .map_err(|_| err(format!("bad DMX format version {:?}", tokens[7])))?;
    r.version = version;

    let string_count = if version >= 4 {
        r.u32()? as usize
    } else {
        usize::from(r.u16()?)
    };
    if string_count > bytes.len() {
        return Err(err(format!(
            "DMX string count {string_count} exceeds file size"
        )));
    }
    let mut strings = Vec::with_capacity(string_count);
    for _ in 0..string_count {
        strings.push(r.cstr()?);
    }
    r.strings = strings;

    let elem_count = r.u32()? as usize;
    if elem_count > bytes.len() / 4 + 1 {
        return Err(err(format!(
            "DMX element count {elem_count} exceeds file size"
        )));
    }
    let mut elements = Vec::with_capacity(elem_count);
    for _ in 0..elem_count {
        let type_name = if version >= 2 {
            r.table_str()?
        } else {
            r.cstr()?
        };
        let name = if version >= 4 {
            r.table_str()?
        } else {
            r.cstr()?
        };
        // GUID: 16 bytes, not used.
        r.take(16)?;
        elements.push(DmxElement {
            type_name,
            name,
            attributes: Vec::new(),
        });
    }

    for element in &mut elements {
        let attr_count = r.u32()? as usize;
        if attr_count > bytes.len() {
            return Err(err(format!(
                "DMX attribute count {attr_count} exceeds file size"
            )));
        }
        element.attributes.reserve(attr_count);
        for _ in 0..attr_count {
            let name = r.table_str()?;
            let ty = r.u8()?;
            let value = r.parse_value(ty, false, 0)?;
            element.attributes.push(DmxAttribute { name, value });
        }
    }

    Ok(DmxFile {
        version,
        format,
        format_version,
        elements,
    })
}

/// Attribute lookup helper for parsing typed modules.
pub fn attr_map(elem: &DmxElement) -> HashMap<String, DmxValue> {
    elem.attributes
        .iter()
        .map(|a| (a.name.to_ascii_lowercase(), a.value.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
    }

    fn put_u16(buf: &mut Vec<u8>, v: u16) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn put_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn put_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Build a tiny valid DMX v2 file with one element and a few attributes.
    fn build_minimal() -> Vec<u8> {
        let mut b = Vec::new();
        put_str(&mut b, "<!-- dmx encoding binary 2 format pcf 1 -->\n");
        // string table (v2 uses u16 count + cstrs)
        let strings = ["DmElement", "root", "value", "name", "arr"];
        put_u16(&mut b, strings.len() as u16);
        for s in strings {
            put_str(&mut b, s);
        }
        put_u32(&mut b, 1); // one element
        put_u16(&mut b, 0); // type "DmElement"
        put_str(&mut b, "root"); // v2 name is inline
        b.extend_from_slice(&[0u8; 16]); // guid
        // attributes: value float, name string, arr int array
        put_u32(&mut b, 3);
        put_u16(&mut b, 2); // "value"
        b.push(3); // float
        put_f32(&mut b, 1.5);
        put_u16(&mut b, 3); // "name"
        b.push(5); // string (inline in v2)
        put_str(&mut b, "hello");
        put_u16(&mut b, 4); // "arr"
        b.push(15 + 2 - 1); // IntArray (type 16)
        put_u32(&mut b, 3);
        put_u32(&mut b, 7);
        put_u32(&mut b, 8);
        put_u32(&mut b, 9);
        b
    }

    #[test]
    fn parses_minimal_dmx() {
        let file = parse(&build_minimal()).expect("parse");
        assert_eq!(file.version, 2);
        assert_eq!(file.format, "pcf");
        assert_eq!(file.format_version, 1);
        let root = file.root().expect("root");
        assert_eq!(root.name, "root");
        assert_eq!(root.f32("value", 0.0), 1.5);
        assert_eq!(root.str("name"), Some("hello"));
        let arr = root.attr("arr").and_then(DmxValue::as_array).expect("arr");
        assert_eq!(
            arr.iter().filter_map(DmxValue::as_i64).collect::<Vec<_>>(),
            vec![7, 8, 9]
        );
    }

    #[test]
    fn dmx_truncated_and_garbage_error() {
        assert!(parse(b"").is_err());
        assert!(parse(b"not a dmx file\0").is_err());
        let valid = build_minimal();
        for cut in [10, 25, 40, valid.len() - 1] {
            assert!(parse(&valid[..cut]).is_err(), "cut at {cut} should error");
        }
    }

    #[test]
    fn value_helpers() {
        assert_eq!(DmxValue::Int(4).as_f32(), Some(4.0));
        assert_eq!(DmxValue::String("0".into()).as_bool(), Some(false));
        assert_eq!(DmxValue::String("1".into()).as_bool(), Some(true));
        assert_eq!(DmxValue::Color([1.0; 4]).as_color(), Some([1.0; 4]));
        assert_eq!(
            DmxValue::Vector3([1.0, 2.0, 3.0]).as_vec3(),
            Some([1.0, 2.0, 3.0])
        );
    }
}
