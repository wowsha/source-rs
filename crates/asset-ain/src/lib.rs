#![forbid(unsafe_code)]
//! Half-Life 2 AI node graph (`.ain`) binary parser.
//!
//! Shipped HL2 maps navigate on an authored node graph stored as
//! `maps/graphs/<map>.ain` inside `hl2_pak_dir.vpk` (78 entries in the
//! retail install). HL2's NPC code uses `CAI_Network` nodes/links, not
//! `.nav`/CNavMesh, so this crate parses the binary `CAI_Network` format
//! (`AINET_VERSION_NUMBER = 37`).
//!
//! Layout (all little-endian, spec: SDK 2013 `ai_networkmanager.cpp`
//! `CAI_NetworkManager::LoadNetworkGraph`, verified against the shipped
//! files):
//!
//! ```text
//! i32 version            (must be 37)
//! i32 mapversion
//! i32 numNodes
//! numNodes * {
//!     f32 x, y, z, yaw
//!     f32 v_offset[10]   (NUM_HULLS hull vertical offsets)
//!     u8  node_type
//!     u16 node_info
//!     i16 zone
//! }
//! i32 totalLinks
//! totalLinks * {
//!     i16 src, i16 dest
//!     u8  accepted_move_types[10]  (per-hull Navigation_t bitmask)
//! }
//! i32 editor_ids[numNodes]   (Hammer node ids; optional in older files)
//! ```
//!
//! The parser is defensive: every count and offset is bounds-checked,
//! allocation is capped, and malformed input returns [`AinError`] instead
//! of panicking. This crate is a pure L1 parser: no pathfinding and no
//! engine state live here (see `engine-ai` for A* over [`AiGraph`]).

use thiserror::Error;

/// Binary `.ain` format version shipped with HL2 (SDK `AINET_VERSION_NUMBER`).
pub const AIN_VERSION: i32 = 37;
/// Number of collision/navigation hulls in Source (`NUM_HULLS` in `ai_hull.h`):
/// human, small-centred, wide-human, tiny, wide-short, medium,
/// tiny-centred, large, large-centred, medium-tall.
/// (`HULL_NONE` comes after `NUM_HULLS` and is not serialized.)
pub const NUM_HULLS: usize = 10;
/// Upper bound on nodes accepted by the parser (defensive; shipped graphs
/// stay well below this, SDK `MAX_NODES` is 1500).
pub const MAX_NODES: usize = 8192;
/// Upper bound on links accepted by the parser.
pub const MAX_LINKS: usize = 65_536;
/// Size of one serialized node record: 4*4 + 11*4 + 1 + 2 + 2 = 61 bytes.
pub const NODE_RECORD_SIZE: usize = 61;
/// Size of one serialized link record: 2 + 2 + 10 = 14 bytes.
pub const LINK_RECORD_SIZE: usize = 14;

/// Navigation move types (`Navigation_t` in `ai_navtype.h`). The `.ain`
/// `accepted_move_types[hull]` byte is a bitmask of `1 << NavType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NavType {
    Ground = 0,
    Jump = 1,
    Fly = 2,
    Climb = 3,
}

impl NavType {
    pub fn bit(self) -> u8 {
        1u8 << (self as u8)
    }
}

/// Raw `NodeType_e` value for ground nodes (`NODE_GROUND` in Source).
pub const NODE_GROUND: u8 = 2;
/// Raw `NodeType_e` value for air nodes (`NODE_AIR` in Source).
pub const NODE_AIR: u8 = 3;
/// Raw `NodeType_e` value for climb nodes (`NODE_CLIMB` in Source).
pub const NODE_CLIMB: u8 = 4;
/// Raw `NodeType_e` value for water nodes (`NODE_WATER` in Source).
pub const NODE_WATER: u8 = 5;

/// One AI graph node: world position, facing yaw, per-hull vertical
/// offsets, node type/info hint bits, and zone id.
#[derive(Debug, Clone, PartialEq)]
pub struct AiNode {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    /// Node yaw in degrees (Source convention: 0 = +X, CCW positive).
    pub yaw: f32,
    /// Added to the node position for hulls whose origin is off the ground
    /// (`m_flVOffset[NUM_HULLS]`).
    pub v_offset: [f32; NUM_HULLS],
    /// `NodeType_e` (`NODE_GROUND`, `NODE_AIR`, `NODE_CLIMB`, ...; stored as
    /// the raw byte for forward compatibility).
    pub node_type: u8,
    /// `NodeInfo_e` hint flags (`bits_NODE_*`).
    pub node_info: u16,
    /// Node zone id (`m_zone`); used by Source for opportunistic links.
    pub zone: i16,
}

impl AiNode {
    pub fn position(&self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    /// Whether the node is a ground node (`NODE_GROUND`).
    ///
    /// Source's `NodeType_e` starts at `NODE_ANY = 0`, `NODE_DELETED = 1`,
    /// then `NODE_GROUND = 2`, `NODE_AIR = 3`, `NODE_CLIMB = 4`,
    /// `NODE_WATER = 5`; the raw byte is stored in the `.ain` node record.
    pub fn is_ground(&self) -> bool {
        self.node_type == NODE_GROUND
    }

    /// Whether the node carries any `node_info` hint flag (`bits_NODE_*`).
    pub fn has_hints(&self) -> bool {
        self.node_info != 0
    }
}

/// One directed AI graph link with per-hull accepted move-type bitmasks.
///
/// A link can appear in both directions as two separate records; the
/// parser stores exactly what is on disk and warns nothing. `src`/`dest`
/// are validated against the node count at parse time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AiLink {
    pub src: u16,
    pub dest: u16,
    pub accepted_move_types: [u8; NUM_HULLS],
}

impl AiLink {
    /// Whether this link accepts `nav` for collision hull `hull`
    /// (`HULL_HUMAN = 0`, `HULL_TINY = 3`, ...).
    pub fn accepts(&self, hull: usize, nav: NavType) -> bool {
        self.accepted_move_types
            .get(hull)
            .is_some_and(|mask| mask & nav.bit() != 0)
    }

    /// Whether the link accepts ground-both-ways for `hull`, i.e. the
    /// ground bit is set. (Directional links are separate records.)
    pub fn accepts_ground(&self, hull: usize) -> bool {
        self.accepts(hull, NavType::Ground)
    }
}

/// Parsed `.ain` node graph.
#[derive(Debug, Clone, PartialEq)]
pub struct AiGraph {
    /// Map version stored in the file (`mapversion`); compared by callers
    /// against the BSP revision if desired.
    pub map_version: i32,
    pub nodes: Vec<AiNode>,
    pub links: Vec<AiLink>,
    /// Hammer editor ids per node (parallel to `nodes`; may be empty if the
    /// file ends after the link table).
    pub editor_ids: Vec<i32>,
}

impl AiGraph {
    /// Total serialized bytes consumed by a canonical graph of this size.
    pub fn serialized_size(&self) -> usize {
        12 + self.nodes.len() * NODE_RECORD_SIZE
            + 4
            + self.links.len() * LINK_RECORD_SIZE
            + self.editor_ids.len() * 4
    }

    /// Distinct zone ids present in the graph (sorted ascending).
    pub fn zones(&self) -> Vec<i16> {
        let mut zones: Vec<i16> = self.nodes.iter().map(|n| n.zone).collect();
        zones.sort_unstable();
        zones.dedup();
        zones
    }

    /// Node indices belonging to `zone`, in node order. This is the `.ain`
    /// equivalent of an "area": Source zones partition graph nodes for
    /// opportunistic path shortcuts; our A* ignores zones and searches the
    /// whole graph, but zones are exposed for debug overlays and future
    /// locality optimisations.
    pub fn area(&self, zone: i16) -> impl Iterator<Item = usize> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .filter(move |(_, n)| n.zone == zone)
            .map(|(i, _)| i)
    }

    /// Adjacency view: outgoing links from `src` as `(dest, &AiLink)`.
    pub fn outgoing(&self, src: usize) -> impl Iterator<Item = &AiLink> + '_ {
        self.links
            .iter()
            .filter(move |link| usize::from(link.src) == src)
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AinError {
    #[error("ain file too short: need {needed} bytes, have {available}")]
    Truncated { needed: usize, available: usize },
    #[error("unsupported ain version {0} (expected {AIN_VERSION})")]
    UnsupportedVersion(i32),
    #[error("corrupt ain graph: {0}")]
    Corrupt(String),
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], AinError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| AinError::Corrupt("offset overflow".to_string()))?;
        if end > self.data.len() {
            return Err(AinError::Truncated {
                needed: end,
                available: self.data.len(),
            });
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn i32(&mut self) -> Result<i32, AinError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i16(&mut self) -> Result<i16, AinError> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn u16(&mut self) -> Result<u16, AinError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn f32(&mut self) -> Result<f32, AinError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u8(&mut self) -> Result<u8, AinError> {
        Ok(self.take(1)?[0])
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }
}

/// Parse a binary `.ain` node graph.
pub fn parse(data: &[u8]) -> Result<AiGraph, AinError> {
    if data.len() >= 3 && &data[..3] == b"Ver" {
        return Err(AinError::Corrupt(
            "text-format .ain graphs are not supported (expected binary v37)".to_string(),
        ));
    }
    let mut r = Reader::new(data);
    let version = r.i32()?;
    if version != AIN_VERSION {
        return Err(AinError::UnsupportedVersion(version));
    }
    let map_version = r.i32()?;
    let num_nodes_i = r.i32()?;
    if num_nodes_i < 0 {
        return Err(AinError::Corrupt(format!(
            "negative node count {num_nodes_i}"
        )));
    }
    let num_nodes = usize::try_from(num_nodes_i)
        .map_err(|_| AinError::Corrupt("node count overflow".to_string()))?;
    if num_nodes > MAX_NODES {
        return Err(AinError::Corrupt(format!(
            "node count {num_nodes} exceeds limit {MAX_NODES}"
        )));
    }
    // Reserve only what the remaining bytes can actually hold, so a corrupt
    // header cannot cause a huge allocation before truncation is detected.
    let addressable = (r.remaining() / NODE_RECORD_SIZE).min(num_nodes);
    let mut nodes = Vec::with_capacity(addressable);
    for index in 0..num_nodes {
        let x = r.f32().map_err(|e| node_truncated(e, index))?;
        let y = r.f32().map_err(|e| node_truncated(e, index))?;
        let z = r.f32().map_err(|e| node_truncated(e, index))?;
        let yaw = r.f32().map_err(|e| node_truncated(e, index))?;
        if !(x.is_finite() && y.is_finite() && z.is_finite() && yaw.is_finite()) {
            return Err(AinError::Corrupt(format!(
                "non-finite node {index} at ({x}, {y}, {z}) yaw {yaw}"
            )));
        }
        let mut v_offset = [0.0f32; NUM_HULLS];
        for slot in &mut v_offset {
            *slot = r.f32().map_err(|e| node_truncated(e, index))?;
            if !slot.is_finite() {
                return Err(AinError::Corrupt(format!(
                    "non-finite v_offset on node {index}"
                )));
            }
        }
        let node_type = r.u8().map_err(|e| node_truncated(e, index))?;
        let node_info = r.u16().map_err(|e| node_truncated(e, index))?;
        let zone = r.i16().map_err(|e| node_truncated(e, index))?;
        nodes.push(AiNode {
            x,
            y,
            z,
            yaw,
            v_offset,
            node_type,
            node_info,
            zone,
        });
    }

    let total_links_i = r.i32()?;
    if total_links_i < 0 {
        return Err(AinError::Corrupt(format!(
            "negative link count {total_links_i}"
        )));
    }
    let total_links = usize::try_from(total_links_i)
        .map_err(|_| AinError::Corrupt("link count overflow".to_string()))?;
    if total_links > MAX_LINKS {
        return Err(AinError::Corrupt(format!(
            "link count {total_links} exceeds limit {MAX_LINKS}"
        )));
    }
    let link_capacity = (r.remaining() / LINK_RECORD_SIZE).min(total_links);
    let mut links = Vec::with_capacity(link_capacity);
    for index in 0..total_links {
        let src = r.i16().map_err(|e| link_truncated(e, index))?;
        let dest = r.i16().map_err(|e| link_truncated(e, index))?;
        let mut accepted_move_types = [0u8; NUM_HULLS];
        for slot in &mut accepted_move_types {
            *slot = r.u8().map_err(|e| link_truncated(e, index))?;
        }
        if src < 0 || dest < 0 {
            return Err(AinError::Corrupt(format!(
                "link {index} has negative endpoint ({src} -> {dest})"
            )));
        }
        let src_u = src as usize;
        let dest_u = dest as usize;
        if src_u >= num_nodes || dest_u >= num_nodes {
            return Err(AinError::Corrupt(format!(
                "link {index} endpoint out of range ({src} -> {dest}, {num_nodes} nodes)"
            )));
        }
        if src_u == dest_u {
            // Self-links are useless for routing; reject as corrupt rather
            // than letting a pathfinder see zero-length cycles.
            return Err(AinError::Corrupt(format!(
                "link {index} is a self-link on node {src}"
            )));
        }
        links.push(AiLink {
            src: src as u16,
            dest: dest as u16,
            accepted_move_types,
        });
    }

    // The editor-id table is optional in older/trimmed files; parse it when
    // present, tolerate a clean EOF, and reject a partial table.
    let mut editor_ids = Vec::new();
    if r.remaining() >= num_nodes.saturating_mul(4) && num_nodes > 0 {
        editor_ids.reserve(num_nodes);
        for _ in 0..num_nodes {
            editor_ids.push(r.i32()?);
        }
    } else if r.remaining() != 0 {
        return Err(AinError::Corrupt(format!(
            "trailing {} bytes after link table (expected a {}-entry editor-id table)",
            r.remaining(),
            num_nodes
        )));
    }

    Ok(AiGraph {
        map_version,
        nodes,
        links,
        editor_ids,
    })
}

fn node_truncated(error: AinError, index: usize) -> AinError {
    match error {
        AinError::Truncated { needed, available } => AinError::Corrupt(format!(
            "truncated in node record {index}: need {needed} bytes, have {available}"
        )),
        other => other,
    }
}

fn link_truncated(error: AinError, index: usize) -> AinError {
    match error {
        AinError::Truncated { needed, available } => AinError::Corrupt(format!(
            "truncated in link record {index}: need {needed} bytes, have {available}"
        )),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_node(buf: &mut Vec<u8>, pos: [f32; 3], yaw: f32, node_type: u8) {
        for v in pos {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&yaw.to_le_bytes());
        for i in 0..NUM_HULLS {
            buf.extend_from_slice(&(i as f32 * 1.5).to_le_bytes());
        }
        buf.push(node_type);
        buf.extend_from_slice(&0x0024u16.to_le_bytes());
        buf.extend_from_slice(&(-3i16).to_le_bytes());
    }

    fn push_link(buf: &mut Vec<u8>, src: i16, dest: i16, ground_mask: u8) {
        buf.extend_from_slice(&src.to_le_bytes());
        buf.extend_from_slice(&dest.to_le_bytes());
        for hull in 0..NUM_HULLS {
            buf.push(if hull == 0 { ground_mask } else { 0 });
        }
    }

    fn synthetic_graph() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&AIN_VERSION.to_le_bytes());
        buf.extend_from_slice(&1234i32.to_le_bytes());
        buf.extend_from_slice(&2i32.to_le_bytes());
        push_node(&mut buf, [1.0, 2.0, 3.0], 45.0, NODE_GROUND);
        push_node(&mut buf, [10.0, 20.0, 30.0], 90.0, NODE_CLIMB);
        buf.extend_from_slice(&2i32.to_le_bytes());
        push_link(&mut buf, 0, 1, 1);
        push_link(&mut buf, 1, 0, 1);
        buf.extend_from_slice(&77i32.to_le_bytes());
        buf.extend_from_slice(&88i32.to_le_bytes());
        buf
    }

    #[test]
    fn parses_synthetic_graph() {
        let bytes = synthetic_graph();
        let graph = parse(&bytes).expect("parse");
        assert_eq!(graph.map_version, 1234);
        assert_eq!(graph.nodes.len(), 2);
        assert_eq!(graph.nodes[0].position(), [1.0, 2.0, 3.0]);
        assert_eq!(graph.nodes[0].yaw, 45.0);
        assert_eq!(graph.nodes[0].v_offset[2], 3.0);
        assert!(graph.nodes[0].is_ground());
        assert!(!graph.nodes[1].is_ground());
        assert!(graph.nodes[0].has_hints());
        assert_eq!(graph.nodes[0].zone, -3);
        assert_eq!(graph.links.len(), 2);
        assert!(graph.links[0].accepts(0, NavType::Ground));
        assert!(!graph.links[0].accepts(0, NavType::Jump));
        assert!(!graph.links[0].accepts(3, NavType::Ground));
        assert_eq!(graph.editor_ids, vec![77, 88]);
        assert_eq!(graph.zones(), vec![-3]);
        assert_eq!(graph.area(-3).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(
            graph.outgoing(0).map(|l| l.dest).collect::<Vec<_>>(),
            vec![1]
        );
        assert_eq!(graph.serialized_size(), bytes.len());
    }

    #[test]
    fn rejects_bad_version_and_short_input() {
        let mut bytes = synthetic_graph();
        bytes[0..4].copy_from_slice(&36i32.to_le_bytes());
        assert_eq!(parse(&bytes), Err(AinError::UnsupportedVersion(36)));
        assert!(matches!(
            parse(&synthetic_graph()[..8]),
            Err(AinError::Truncated { .. })
        ));
        assert!(matches!(parse(b"Version 37\n"), Err(AinError::Corrupt(_))));
    }

    #[test]
    fn rejects_truncated_node_link_and_bad_endpoints() {
        let bytes = synthetic_graph();
        // Cut inside the node records.
        assert!(parse(&bytes[..30]).is_err());
        // Cut inside the link table.
        let cut = 12 + 2 * NODE_RECORD_SIZE + 4 + 10;
        assert!(parse(&bytes[..cut]).is_err());

        let mut bad = Vec::new();
        bad.extend_from_slice(&AIN_VERSION.to_le_bytes());
        bad.extend_from_slice(&0i32.to_le_bytes());
        bad.extend_from_slice(&1i32.to_le_bytes());
        push_node(&mut bad, [0.0, 0.0, 0.0], 0.0, 0);
        bad.extend_from_slice(&1i32.to_le_bytes());
        push_link(&mut bad, 0, 5, 1);
        assert!(matches!(parse(&bad), Err(AinError::Corrupt(_))));

        let mut self_link = Vec::new();
        self_link.extend_from_slice(&AIN_VERSION.to_le_bytes());
        self_link.extend_from_slice(&0i32.to_le_bytes());
        self_link.extend_from_slice(&1i32.to_le_bytes());
        push_node(&mut self_link, [0.0, 0.0, 0.0], 0.0, 0);
        self_link.extend_from_slice(&1i32.to_le_bytes());
        push_link(&mut self_link, 0, 0, 1);
        assert!(matches!(parse(&self_link), Err(AinError::Corrupt(_))));
    }

    #[test]
    fn editor_table_is_optional() {
        let bytes = synthetic_graph();
        let without_ids = &bytes[..bytes.len() - 8];
        let graph = parse(without_ids).expect("parse without editor ids");
        assert!(graph.editor_ids.is_empty());
        assert_eq!(graph.nodes.len(), 2);
    }

    #[test]
    fn rejects_negative_and_excessive_counts() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&AIN_VERSION.to_le_bytes());
        bytes.extend_from_slice(&0i32.to_le_bytes());
        bytes.extend_from_slice(&(-1i32).to_le_bytes());
        assert!(matches!(parse(&bytes), Err(AinError::Corrupt(_))));

        let mut bytes = Vec::new();
        bytes.extend_from_slice(&AIN_VERSION.to_le_bytes());
        bytes.extend_from_slice(&0i32.to_le_bytes());
        bytes.extend_from_slice(&((MAX_NODES as i32) + 1).to_le_bytes());
        assert!(matches!(parse(&bytes), Err(AinError::Corrupt(_))));
    }

    // ---------- HL2_DIR-gated real content tests ----------

    fn hl2_dir() -> Option<std::path::PathBuf> {
        std::env::var_os("HL2_DIR")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
    }

    fn open_pak() -> Option<asset_vpk::VpkArchive> {
        let hl2 = hl2_dir()?;
        let dir_vpk = hl2.join("hl2").join("hl2_pak_dir.vpk");
        if !dir_vpk.is_file() {
            return None;
        }
        Some(
            asset_vpk::VpkArchive::open(&dir_vpk)
                .unwrap_or_else(|e| panic!("opening {}: {e}", dir_vpk.display())),
        )
    }

    #[test]
    fn shipped_ain_files_parse() {
        let Some(pak) = open_pak() else {
            eprintln!("HL2_DIR unset or hl2_pak_dir.vpk missing: skipping shipped .ain test");
            return;
        };
        let ain_entries: Vec<&str> = pak
            .entries
            .iter()
            .map(|e| e.path.as_str())
            .filter(|p| p.starts_with("maps/graphs/") && p.ends_with(".ain"))
            .collect();
        assert!(
            ain_entries.len() >= 70,
            "expected the shipped .ain graph set, found {}",
            ain_entries.len()
        );
        let mut checked = 0;
        for map in ["d1_trainstation_01", "d1_town_01", "d2_coast_01"] {
            let path = format!("maps/graphs/{map}.ain");
            let bytes = pak
                .read_path(&path)
                .unwrap_or_else(|e| panic!("reading {path}: {e}"));
            let graph = parse(&bytes).unwrap_or_else(|e| panic!("parsing {path}: {e}"));
            assert!(
                graph.nodes.len() > 20,
                "{map}: expected many nodes, got {}",
                graph.nodes.len()
            );
            assert!(!graph.links.is_empty(), "{map}: expected links");
            assert_eq!(
                graph.editor_ids.len(),
                graph.nodes.len(),
                "{map}: editor id table parallel to nodes"
            );
            for link in &graph.links {
                assert!(usize::from(link.src) < graph.nodes.len());
                assert!(usize::from(link.dest) < graph.nodes.len());
            }
            eprintln!(
                "{map}: {} nodes, {} links, {} zones, {} bytes",
                graph.nodes.len(),
                graph.links.len(),
                graph.zones().len(),
                bytes.len()
            );
            checked += 1;
        }
        assert_eq!(checked, 3);
    }
}
