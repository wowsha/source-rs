//! A* pathfinding over the shipped `.ain` node graph.
//!
//! [`asset_ain::AiGraph`] is the pure parsed graph; [`NavGraph`] adds an
//! adjacency index and a deterministic A* search respecting each link's
//! per-hull accepted movement types (ground links only in this slice).
//! Zones and `v_offset` hull offsets are preserved (node waypoints add the
//! requested hull's vertical offset).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use asset_ain::{AiGraph, NUM_HULLS, NavType};
use glam::Vec3;

/// Hull selector constants (`Hull_t` in SDK `ai_hull.h`), passed to
/// [`NavGraph`] search functions.
pub const HULL_HUMAN: usize = 0;
pub const HULL_SMALL_CENTERED: usize = 1;
pub const HULL_WIDE_HUMAN: usize = 2;
pub const HULL_TINY: usize = 3;
pub const HULL_WIDE_SHORT: usize = 4;
pub const HULL_MEDIUM: usize = 5;
pub const HULL_TINY_CENTERED: usize = 6;
pub const HULL_LARGE: usize = 7;
pub const HULL_LARGE_CENTERED: usize = 8;
pub const HULL_MEDIUM_TALL: usize = 9;

#[derive(Debug, Clone, Copy)]
struct AdjEdge {
    dest: u32,
    move_types: [u8; NUM_HULLS],
}

impl AdjEdge {
    fn accepts_ground(&self, hull: usize) -> bool {
        self.move_types
            .get(hull)
            .is_some_and(|mask| mask & NavType::Ground.bit() != 0)
    }
}

/// Indexed navigation graph over the shipped `.ain` nodes/links.
#[derive(Debug, Clone)]
pub struct NavGraph {
    graph: AiGraph,
    adjacency: Vec<Vec<AdjEdge>>,
}

impl NavGraph {
    pub fn new(graph: AiGraph) -> Self {
        let mut adjacency = vec![Vec::new(); graph.nodes.len()];
        for link in &graph.links {
            let src = usize::from(link.src);
            if let Some(list) = adjacency.get_mut(src) {
                list.push(AdjEdge {
                    dest: u32::from(link.dest),
                    move_types: link.accepted_move_types,
                });
            }
        }
        Self { graph, adjacency }
    }

    pub fn graph(&self) -> &AiGraph {
        &self.graph
    }

    pub fn node_count(&self) -> usize {
        self.graph.nodes.len()
    }

    pub fn link_count(&self) -> usize {
        self.graph.links.len()
    }

    /// World-space position of node `index` for collision `hull`: node
    /// origin plus that hull's vertical offset.
    pub fn node_position(&self, index: usize, hull: usize) -> Option<Vec3> {
        let node = self.graph.nodes.get(index)?;
        let v_offset = node
            .v_offset
            .get(hull.min(NUM_HULLS - 1))
            .copied()
            .unwrap_or(0.0);
        Some(Vec3::new(node.x, node.y, node.z + v_offset))
    }

    /// Brute-force nearest node to `pos` (graphs are at most a few thousand
    /// nodes; ties keep the lower node index).
    pub fn nearest_node(&self, pos: Vec3, hull: usize) -> Option<usize> {
        let mut best: Option<(f32, usize)> = None;
        for index in 0..self.graph.nodes.len() {
            let Some(node_pos) = self.node_position(index, hull) else {
                continue;
            };
            let d2 = node_pos.distance_squared(pos);
            if !d2.is_finite() {
                continue;
            }
            if best.is_none_or(|(best_d2, _)| d2 < best_d2) {
                best = Some((d2, index));
            }
        }
        best.map(|(_, index)| index)
    }

    /// A* node route from `start_index` to `goal_index` using only links
    /// whose `accepted_move_types[hull]` includes `NAV_GROUND`.
    pub fn route_nodes(
        &self,
        start_index: usize,
        goal_index: usize,
        hull: usize,
    ) -> Option<Vec<usize>> {
        let node_count = self.graph.nodes.len();
        if start_index >= node_count || goal_index >= node_count || hull >= NUM_HULLS {
            return None;
        }
        if start_index == goal_index {
            return Some(vec![start_index]);
        }
        let goal_pos = self.node_position(goal_index, hull)?;
        let start_pos = self.node_position(start_index, hull)?;

        let mut g_score = vec![f32::INFINITY; node_count];
        let mut came_from: Vec<Option<usize>> = vec![None; node_count];
        let mut closed = vec![false; node_count];
        let mut open: BinaryHeap<OpenState> = BinaryHeap::new();
        g_score[start_index] = 0.0;
        open.push(OpenState {
            f: start_pos.distance(goal_pos),
            g: 0.0,
            node: start_index,
        });

        while let Some(current) = open.pop() {
            let node = current.node;
            if closed[node] {
                continue;
            }
            closed[node] = true;
            if node == goal_index {
                let mut route = vec![node];
                let mut cursor = node;
                while let Some(prev) = came_from[cursor] {
                    route.push(prev);
                    cursor = prev;
                }
                route.reverse();
                return Some(route);
            }
            let Some(cur_pos) = self.node_position(node, hull) else {
                continue;
            };
            for edge in &self.adjacency[node] {
                if !edge.accepts_ground(hull) {
                    continue;
                }
                let next = edge.dest as usize;
                if next >= node_count || closed[next] {
                    continue;
                }
                let Some(next_pos) = self.node_position(next, hull) else {
                    continue;
                };
                let step = cur_pos.distance(next_pos);
                if !step.is_finite() {
                    continue;
                }
                let tentative = current.g + step;
                if tentative + 1e-4 < g_score[next] {
                    g_score[next] = tentative;
                    came_from[next] = Some(node);
                    let h = next_pos.distance(goal_pos);
                    open.push(OpenState {
                        f: tentative + h,
                        g: tentative,
                        node: next,
                    });
                }
            }
        }
        None
    }

    /// Full waypoint route from world point `from` to world point `to`:
    /// nearest start node, the A* node chain, then a direct finish to `to`
    /// (Source local-route-finish equivalent). Returns `None` when no route
    /// exists or the graph is empty.
    pub fn find_path(&self, from: Vec3, to: Vec3, hull: usize) -> Option<Vec<Vec3>> {
        if self.graph.nodes.is_empty() || hull >= NUM_HULLS {
            return None;
        }
        let start = self.nearest_node(from, hull)?;
        let goal = self.nearest_node(to, hull)?;
        let route = self.route_nodes(start, goal, hull)?;
        let mut path: Vec<Vec3> = Vec::with_capacity(route.len() + 1);
        for node in route {
            let pos = self.node_position(node, hull)?;
            // Skip the start node waypoint when we are already essentially
            // on it to avoid a zero-length first leg.
            if path.is_empty() && pos.distance(from) < 1.0 {
                continue;
            }
            if path.last().is_some_and(|last| last.distance(pos) < 1e-3) {
                continue;
            }
            path.push(pos);
        }
        if path.last().is_none_or(|last| last.distance(to) > 1.0) {
            path.push(to);
        }
        if path.is_empty() {
            path.push(to);
        }
        Some(path)
    }

    /// Total length in Hammer units of a waypoint list starting at `from`.
    pub fn path_length(from: Vec3, path: &[Vec3]) -> f32 {
        let mut cursor = from;
        let mut total = 0.0;
        for waypoint in path {
            total += cursor.distance(*waypoint);
            cursor = *waypoint;
        }
        total
    }
}

#[derive(Clone, Copy, Debug)]
struct OpenState {
    f: f32,
    g: f32,
    node: usize,
}

impl PartialEq for OpenState {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node && self.f.to_bits() == other.f.to_bits()
    }
}

impl Eq for OpenState {}

impl PartialOrd for OpenState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OpenState {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed ordering so BinaryHeap (a max-heap) pops the smallest f;
        // ties break on the lower node index for deterministic routes.
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| other.node.cmp(&self.node))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use asset_ain::AiNode;

    fn make_node(x: f32, y: f32, z: f32) -> AiNode {
        AiNode {
            x,
            y,
            z,
            yaw: 0.0,
            v_offset: [0.0; NUM_HULLS],
            node_type: 0,
            node_info: 0,
            zone: 0,
        }
    }

    fn make_link(src: u16, dest: u16, human_ground: bool, tiny_ground: bool) -> asset_ain::AiLink {
        let mut accepted = [0u8; NUM_HULLS];
        if human_ground {
            accepted[HULL_HUMAN] = NavType::Ground.bit();
        }
        if tiny_ground {
            accepted[HULL_TINY] = NavType::Ground.bit();
        }
        asset_ain::AiLink {
            src,
            dest,
            accepted_move_types: accepted,
        }
    }

    fn synthetic_graph() -> AiGraph {
        // Line 0 -- 1 -- 2 with a detour 0 -- 3 -- 2 where link 1->2 is
        // missing and 0->1 is tiny-only.
        let nodes = vec![
            make_node(0.0, 0.0, 0.0),
            make_node(100.0, 0.0, 0.0),
            make_node(200.0, 0.0, 0.0),
            make_node(100.0, 100.0, 0.0),
        ];
        let links = vec![
            make_link(0, 1, false, true),
            make_link(1, 2, true, true),
            make_link(0, 3, true, true),
            make_link(3, 2, true, true),
            make_link(2, 1, true, true),
            make_link(1, 0, true, true),
        ];
        AiGraph {
            map_version: 1,
            nodes,
            links,
            editor_ids: Vec::new(),
        }
    }

    #[test]
    fn human_route_uses_detour_around_tiny_only_link() {
        let nav = NavGraph::new(synthetic_graph());
        let route = nav.route_nodes(0, 2, HULL_HUMAN).expect("human route");
        assert_eq!(route, vec![0, 3, 2]);
        assert_eq!(
            nav.nearest_node(Vec3::new(12.0, 3.0, 0.0), HULL_HUMAN),
            Some(0)
        );
        let path = nav
            .find_path(
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(200.0, 0.0, 0.0),
                HULL_HUMAN,
            )
            .expect("path");
        // Waypoints: 0 (skipped: at start), 3, 2, then goal at 2 is collocated.
        assert_eq!(path.len(), 2);
        assert!(path[0].distance(Vec3::new(100.0, 100.0, 0.0)) < 1e-3);
        assert!(path[1].distance(Vec3::new(200.0, 0.0, 0.0)) < 1e-3);
        let length = NavGraph::path_length(Vec3::ZERO, &path);
        assert!((length - (2.0f32.sqrt() * 200.0)).abs() < 1.0, "{length}");
    }

    #[test]
    fn tiny_route_can_use_tiny_link_and_goal_offsets() {
        let nav = NavGraph::new(synthetic_graph());
        let route = nav.route_nodes(0, 1, HULL_TINY).expect("tiny route");
        assert_eq!(route, vec![0, 1]);
        // No human route when the only start edge is tiny-only.
        let no_route = NavGraph::new(AiGraph {
            map_version: 1,
            nodes: vec![make_node(0.0, 0.0, 0.0), make_node(60.0, 0.0, 0.0)],
            links: vec![make_link(0, 1, false, true)],
            editor_ids: Vec::new(),
        });
        assert!(no_route.route_nodes(0, 1, HULL_HUMAN).is_none());
        assert!(
            no_route
                .find_path(Vec3::ZERO, Vec3::new(60.0, 0.0, 0.0), HULL_HUMAN)
                .is_none()
        );
    }
}
