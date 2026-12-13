//! KeyValues v1 parser shared by VMT materials, BSP entity lumps and config files.
//!
//! Grammar notes (see `docs/FORMATS.md`):
//! - quoted strings with `\"`, `\\`, `\n`, `\t` escapes; unquoted tokens also legal
//! - `//` line comments and `/* */` block comments
//! - nested objects in braces; duplicate keys must be preserved in order
//! - top level may be a stream of key/value pairs and/or brace objects
//!   (entity lump) or a single named root object (VMT)
//!
//! Implemented by the `kv` agent. Public surface is a contract: extend, do not rename.

use thiserror::Error;

#[derive(Debug, Clone, PartialEq)]
pub enum KvValue {
    Str(String),
    Int(i64),
    Float(f32),
    Object(KvObject),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct KvObject {
    /// Order-preserving; duplicate keys are legal in Source data.
    pub entries: Vec<(String, KvValue)>,
}

impl KvObject {
    pub fn get(&self, key: &str) -> Option<&KvValue> {
        self.entries
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v)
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
            KvValue::Str(s) => s.trim().parse().ok(),
            _ => None,
        }
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        match self.get(key)? {
            KvValue::Int(i) => Some(*i),
            KvValue::Float(f) => Some(*f as i64),
            KvValue::Str(s) => s.trim().parse().ok(),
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
    pub root: KvObject,
}

#[derive(Debug, Error)]
pub enum KvError {
    #[error("unexpected end of input at byte {0}")]
    UnexpectedEof(usize),
    #[error("unbalanced brace at byte {0}")]
    UnbalancedBrace(usize),
    #[error("unterminated string at byte {0}")]
    UnterminatedString(usize),
    #[error("unexpected token {token:?} at byte {pos}")]
    UnexpectedToken { token: String, pos: usize },
}

/// Parse a KeyValues document. Accepts both a single root object (VMT) and a
/// bare sequence of pairs/objects (entity lump).
pub fn parse(_input: &str) -> Result<KvDocument, KvError> {
    todo!("implemented by the kv agent")
}
