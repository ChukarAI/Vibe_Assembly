//! Desktop dependency graph view (ADR-093, live in ADR-096):
//! the ADR-082
//! `GraphData` drawn as a node-link view in the Changes pane.
//!
//! Layout is deterministic and cheap by construction: nodes are
//! grouped by crate/module (the `group` the RepoMap already
//! assigns), groups stack as bands in name order, nodes inside a
//! band sort by degree then path and fill a fixed 3-column grid.
//! No physics simulation, no animation — nothing moves, so
//! reduced-motion is respected trivially and idle cost is zero.
//! Shown nodes/edges are capped (strongest first); what the caps
//! hide is counted in the footer, and ambiguous symbol edges —
//! which claim no target file — are counted in the header,
//! never drawn as a guess. Dependency cycles and dead-code
//! candidates (ADR-100) badge in the header and list in a static
//! health panel under the board; candidates are never claimed
//! dead. Clicking a node selects it: its aggregated in/out
//! edges list below, and Open file jumps to the code view.

use std::collections::{BTreeMap, HashMap, HashSet};

use gpui::prelude::*;
use gpui::{canvas, div, point, px, Context, Div, PathBuilder, Rgba};
use va_harness::repomap::{EdgeConfidence, EdgeKind, GraphData};

use crate::design::icon::icon;
use crate::state::{EditorView, Workbench};
use crate::{theme, ui_kit, widgets};

/// Node chips shown at most; the rest are counted as hidden.
const MAX_NODES: usize = 144;
/// Aggregated edges drawn at most, strongest first.
const MAX_EDGES: usize = 360;
const COLS: usize = 3;
const CHIP_W: f32 = 130.0;
const CHIP_H: f32 = 28.0;
const CHIP_GAP: f32 = 8.0;
const ROW_GAP: f32 = 6.0;
const GROUP_HEADER_H: f32 = 24.0;
const GROUP_GAP: f32 = 14.0;

#[derive(Debug, Clone, PartialEq)]
pub struct PlacedNode {
    pub id: String,
    pub group: String,
    pub symbols: usize,
    pub degree: usize,
    pub x: f32,
    pub y: f32,
}

impl PlacedNode {
    fn center(&self) -> (f32, f32) {
        (self.x + CHIP_W / 2.0, self.y + CHIP_H / 2.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlacedEdge {
    pub from: String,
    pub to: String,
    pub kind: EdgeKind,
    pub confidence: EdgeConfidence,
    pub count: usize,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroupBand {
    pub name: String,
    pub y: f32,
    pub shown: usize,
    pub total: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GraphLayout {
    pub groups: Vec<GroupBand>,
    pub nodes: Vec<PlacedNode>,
    pub edges: Vec<PlacedEdge>,
    pub height: f32,
    pub hidden_nodes: usize,
    pub hidden_edges: usize,
}

/// Deterministic grouped layout. Pure: the same graph always
/// places identically, whatever order nodes/edges arrived in.
pub fn layout_graph(graph: &GraphData) -> GraphLayout {
    let mut degree: HashMap<&str, usize> = HashMap::new();
    for edge in &graph.edges {
        *degree.entry(edge.from.as_str()).or_default() += edge.count;
        *degree.entry(edge.to.as_str()).or_default() += edge.count;
    }
    let degree_of = |id: &str| degree.get(id).copied().unwrap_or(0);

    // Strongest nodes win the cap: degree first, then symbol
    // count (code over docs at equal degree), then path order,
    // so the choice never depends on input order.
    let mut ranked: Vec<&va_harness::repomap::GraphNode> = graph.nodes.iter().collect();
    ranked.sort_by(|a, b| {
        degree_of(&b.id)
            .cmp(&degree_of(&a.id))
            .then_with(|| b.symbols.cmp(&a.symbols))
            .then_with(|| a.id.cmp(&b.id))
    });
    let shown_ids: HashSet<&str> = ranked
        .iter()
        .take(MAX_NODES)
        .map(|node| node.id.as_str())
        .collect();
    let hidden_nodes = graph.nodes.len() - shown_ids.len();

    let mut by_group: BTreeMap<&str, Vec<&va_harness::repomap::GraphNode>> = BTreeMap::new();
    let mut group_totals: BTreeMap<&str, usize> = BTreeMap::new();
    for node in &graph.nodes {
        *group_totals.entry(node.group.as_str()).or_default() += 1;
        if shown_ids.contains(node.id.as_str()) {
            by_group.entry(node.group.as_str()).or_default().push(node);
        }
    }

    let mut groups = Vec::new();
    let mut nodes: Vec<PlacedNode> = Vec::new();
    let mut y = 0.0f32;
    for (group, mut members) in by_group {
        members.sort_by(|a, b| {
            degree_of(&b.id)
                .cmp(&degree_of(&a.id))
                .then_with(|| b.symbols.cmp(&a.symbols))
                .then_with(|| a.id.cmp(&b.id))
        });
        groups.push(GroupBand {
            name: group.to_string(),
            y,
            shown: members.len(),
            total: group_totals[group],
        });
        let rows_top = y + GROUP_HEADER_H;
        for (index, node) in members.iter().enumerate() {
            let col = index % COLS;
            let row = index / COLS;
            nodes.push(PlacedNode {
                id: node.id.clone(),
                group: node.group.clone(),
                symbols: node.symbols,
                degree: degree_of(&node.id),
                x: col as f32 * (CHIP_W + CHIP_GAP),
                y: rows_top + row as f32 * (CHIP_H + ROW_GAP),
            });
        }
        let rows = members.len().div_ceil(COLS) as f32;
        y = rows_top + rows * CHIP_H + (rows - 1.0).max(0.0) * ROW_GAP + GROUP_GAP;
    }
    let height = if groups.is_empty() {
        0.0
    } else {
        y - GROUP_GAP
    };

    let centers: HashMap<&str, (f32, f32)> = nodes
        .iter()
        .map(|node| (node.id.as_str(), node.center()))
        .collect();
    let mut drawable: Vec<&va_harness::repomap::GraphEdge> = graph
        .edges
        .iter()
        .filter(|edge| {
            centers.contains_key(edge.from.as_str()) && centers.contains_key(edge.to.as_str())
        })
        .collect();
    drawable.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.from.cmp(&b.from))
            .then_with(|| a.to.cmp(&b.to))
            .then_with(|| a.kind.as_str().cmp(b.kind.as_str()))
    });
    let hidden_edges = graph.edges.len() - drawable.len().min(MAX_EDGES);
    let edges = drawable
        .into_iter()
        .take(MAX_EDGES)
        .map(|edge| {
            let (x1, y1) = centers[edge.from.as_str()];
            let (x2, y2) = centers[edge.to.as_str()];
            PlacedEdge {
                from: edge.from.clone(),
                to: edge.to.clone(),
                kind: edge.kind,
                confidence: edge.confidence,
                count: edge.count,
                x1,
                y1,
                x2,
                y2,
            }
        })
        .collect();

    GraphLayout {
        groups,
        nodes,
        edges,
        height,
        hidden_nodes,
        hidden_edges,
    }
}

/// ADR-096 stable relayout: surviving nodes keep their exact
/// previous position (identity-keyed), removed nodes leave
/// gaps, new nodes append in fresh bands below the previous
/// board in deterministic group/path order. Degree changes
/// never move a node. The cap keeps previously shown nodes
/// first, then fills by the usual ranking.
pub fn layout_graph_stable(graph: &GraphData, previous: &GraphLayout) -> GraphLayout {
    if previous.nodes.is_empty() {
        return layout_graph(graph);
    }
    let mut degree: HashMap<&str, usize> = HashMap::new();
    for edge in &graph.edges {
        *degree.entry(edge.from.as_str()).or_default() += edge.count;
        *degree.entry(edge.to.as_str()).or_default() += edge.count;
    }
    let degree_of = |id: &str| degree.get(id).copied().unwrap_or(0);
    let by_id: HashMap<&str, &va_harness::repomap::GraphNode> = graph
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    let previous_pos: HashMap<&str, &PlacedNode> = previous
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();

    let mut shown_ids: Vec<&str> = Vec::new();
    for node in &previous.nodes {
        if by_id.contains_key(node.id.as_str()) && shown_ids.len() < MAX_NODES {
            shown_ids.push(node.id.as_str());
        }
    }
    let mut ranked: Vec<&va_harness::repomap::GraphNode> = graph
        .nodes
        .iter()
        .filter(|node| !shown_ids.contains(&node.id.as_str()))
        .collect();
    ranked.sort_by(|a, b| {
        degree_of(&b.id)
            .cmp(&degree_of(&a.id))
            .then_with(|| b.symbols.cmp(&a.symbols))
            .then_with(|| a.id.cmp(&b.id))
    });
    for node in ranked {
        if shown_ids.len() >= MAX_NODES {
            break;
        }
        shown_ids.push(node.id.as_str());
    }
    let hidden_nodes = graph.nodes.len() - shown_ids.len();
    let shown: HashSet<&str> = shown_ids.iter().copied().collect();

    let mut group_totals: BTreeMap<&str, usize> = BTreeMap::new();
    let mut group_shown: BTreeMap<&str, usize> = BTreeMap::new();
    for node in &graph.nodes {
        *group_totals.entry(node.group.as_str()).or_default() += 1;
        if shown.contains(node.id.as_str()) {
            *group_shown.entry(node.group.as_str()).or_default() += 1;
        }
    }

    let mut nodes: Vec<PlacedNode> = Vec::new();
    let mut new_nodes: Vec<&va_harness::repomap::GraphNode> = Vec::new();
    for id in &shown_ids {
        let node = by_id[id];
        match previous_pos.get(id) {
            Some(prev) => nodes.push(PlacedNode {
                id: node.id.clone(),
                group: node.group.clone(),
                symbols: node.symbols,
                degree: degree_of(id),
                x: prev.x,
                y: prev.y,
            }),
            None => new_nodes.push(node),
        }
    }
    // Previous bands stay where they were (counts refreshed);
    // new nodes append below in their own bands.
    let mut groups: Vec<GroupBand> = previous
        .groups
        .iter()
        .filter(|band| group_shown.contains_key(band.name.as_str()))
        .map(|band| GroupBand {
            name: band.name.clone(),
            y: band.y,
            shown: group_shown[band.name.as_str()],
            total: group_totals[band.name.as_str()],
        })
        .collect();
    let mut height = previous.height;
    if !new_nodes.is_empty() {
        new_nodes.sort_by(|a, b| a.group.cmp(&b.group).then_with(|| a.id.cmp(&b.id)));
        let mut y = if height > 0.0 {
            height + GROUP_GAP
        } else {
            0.0
        };
        let mut index = 0;
        while index < new_nodes.len() {
            let group = new_nodes[index].group.clone();
            let start = index;
            while index < new_nodes.len() && new_nodes[index].group == group {
                index += 1;
            }
            let members = &new_nodes[start..index];
            groups.push(GroupBand {
                name: group.clone(),
                y,
                shown: group_shown[group.as_str()],
                total: group_totals[group.as_str()],
            });
            let rows_top = y + GROUP_HEADER_H;
            for (offset, node) in members.iter().enumerate() {
                let col = offset % COLS;
                let row = offset / COLS;
                nodes.push(PlacedNode {
                    id: node.id.clone(),
                    group: node.group.clone(),
                    symbols: node.symbols,
                    degree: degree_of(&node.id),
                    x: col as f32 * (CHIP_W + CHIP_GAP),
                    y: rows_top + row as f32 * (CHIP_H + ROW_GAP),
                });
            }
            let rows = members.len().div_ceil(COLS) as f32;
            y = rows_top + rows * CHIP_H + (rows - 1.0).max(0.0) * ROW_GAP + GROUP_GAP;
        }
        height = y - GROUP_GAP;
    }

    let centers: HashMap<&str, (f32, f32)> = nodes
        .iter()
        .map(|node| (node.id.as_str(), node.center()))
        .collect();
    let mut drawable: Vec<&va_harness::repomap::GraphEdge> = graph
        .edges
        .iter()
        .filter(|edge| {
            centers.contains_key(edge.from.as_str()) && centers.contains_key(edge.to.as_str())
        })
        .collect();
    drawable.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.from.cmp(&b.from))
            .then_with(|| a.to.cmp(&b.to))
            .then_with(|| a.kind.as_str().cmp(b.kind.as_str()))
    });
    let hidden_edges = graph.edges.len() - drawable.len().min(MAX_EDGES);
    let edges = drawable
        .into_iter()
        .take(MAX_EDGES)
        .map(|edge| {
            let (x1, y1) = centers[edge.from.as_str()];
            let (x2, y2) = centers[edge.to.as_str()];
            PlacedEdge {
                from: edge.from.clone(),
                to: edge.to.clone(),
                kind: edge.kind,
                confidence: edge.confidence,
                count: edge.count,
                x1,
                y1,
                x2,
                y2,
            }
        })
        .collect();

    GraphLayout {
        groups,
        nodes,
        edges,
        height,
        hidden_nodes,
        hidden_edges,
    }
}

/// Aggregated neighbours of one node for the detail panel:
/// `(other file, kind, confidence, count)`, strongest first.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeDetail {
    pub outgoing: Vec<(String, EdgeKind, EdgeConfidence, usize)>,
    pub incoming: Vec<(String, EdgeKind, EdgeConfidence, usize)>,
    /// Dead-code candidate names in this file (ADR-100);
    /// candidates only, never claimed dead.
    pub dead_candidates: Vec<String>,
    /// Whether this file sits in a dependency cycle (ADR-100).
    pub in_cycle: bool,
}

pub fn node_detail(graph: &GraphData, id: &str) -> NodeDetail {
    let mut outgoing = Vec::new();
    let mut incoming = Vec::new();
    for edge in &graph.edges {
        if edge.from == id {
            outgoing.push((edge.to.clone(), edge.kind, edge.confidence, edge.count));
        }
        if edge.to == id {
            incoming.push((edge.from.clone(), edge.kind, edge.confidence, edge.count));
        }
    }
    let order = |a: &(String, EdgeKind, EdgeConfidence, usize),
                 b: &(String, EdgeKind, EdgeConfidence, usize)| {
        b.3.cmp(&a.3)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.as_str().cmp(b.1.as_str()))
    };
    outgoing.sort_by(order);
    incoming.sort_by(order);
    NodeDetail {
        outgoing,
        incoming,
        dead_candidates: graph
            .dead_candidates
            .iter()
            .filter(|c| c.file == id)
            .map(|c| c.name.clone())
            .collect(),
        in_cycle: graph
            .cycles
            .iter()
            .any(|cycle| cycle.iter().any(|m| m == id)),
    }
}

/// Bounded health lines for the panel under the board
/// (ADR-100): cycles first, then dead-code candidates, each
/// list capped with the omitted count stated. Empty when the
/// graph is clean, so the panel costs nothing then. Pure and
/// static — no animation, layout untouched.
pub fn graph_health_lines(graph: &GraphData) -> Vec<String> {
    let mut lines = Vec::new();
    for cycle in graph.cycles.iter().take(5) {
        lines.push(format!("cycle: {{{}}}", cycle.join(", ")));
    }
    if graph.cycles.len() > 5 {
        lines.push(format!("… {} more cycle(s)", graph.cycles.len() - 5));
    }
    for candidate in graph.dead_candidates.iter().take(8) {
        lines.push(format!(
            "dead-code candidate: {}:{} ({}){}",
            candidate.file,
            candidate.name,
            candidate.kind.as_str(),
            if candidate.ambiguous_inbound > 0 {
                format!(
                    " [ambiguous inbound ×{}, target not claimed]",
                    candidate.ambiguous_inbound
                )
            } else {
                String::new()
            }
        ));
    }
    if graph.dead_candidates.len() > 8 {
        lines.push(format!(
            "… {} more dead-code candidate(s) — candidates only, never proven dead",
            graph.dead_candidates.len() - 8
        ));
    }
    lines
}

/// Stable per-group dot colour from the theme palette.
fn group_color(group: &str) -> Rgba {
    let palette = [
        theme::brand_ink(),
        theme::cyan(),
        theme::purple(),
        theme::success(),
        theme::warning(),
        theme::info(),
    ];
    let mut hash: u32 = 0x811c_9dc5;
    for byte in group.bytes() {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    palette[(hash as usize) % palette.len()]
}

/// Human age of the graph generation for the header
/// (ADR-096): freshness is stated, never implied.
fn graph_age_label(updated_at_ms: u64) -> String {
    if updated_at_ms == 0 {
        return "age unknown".to_string();
    }
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(updated_at_ms);
    let age_s = now_ms.saturating_sub(updated_at_ms) / 1000;
    if age_s < 5 {
        "just updated".to_string()
    } else if age_s < 120 {
        format!("{age_s}s old")
    } else {
        format!("{}m old", age_s / 60)
    }
}

pub fn render(workbench: &Workbench, cx: &mut Context<Workbench>) -> Div {
    let state = &workbench.state;
    let graph = &state.graph;
    if graph.nodes.is_empty() {
        return ui_kit::empty_state(
            icon("network", 22.0, theme::brand_ink()),
            "No dependency graph yet",
            "Open a project or refresh to map its files and edges here.",
        );
    }
    let layout = &state.graph_layout;
    let selected = state
        .graph_selected
        .clone()
        .filter(|id| graph.nodes.iter().any(|node| &node.id == id));

    let mut header = div()
        .h(px(34.0))
        .flex_shrink_0()
        .flex()
        .items_center()
        .gap(px(8.0))
        .px(px(14.0))
        .text_size(px(theme::MICRO))
        .text_color(theme::text_muted())
        .child(format!(
            "{} files · {} edges · generation {} · {}",
            graph.nodes.len(),
            graph.edges.len(),
            graph.generation,
            graph_age_label(graph.updated_at_ms)
        ));
    if let Some(reason) = &graph.stale_reason {
        header = header.child(ui_kit::TintedBadge::render(
            format!("stale — {reason}"),
            theme::warning(),
        ));
    }
    if graph.ambiguous_edges > 0 {
        header = header.child(ui_kit::TintedBadge::render(
            format!("{} ambiguous — no target claimed", graph.ambiguous_edges),
            theme::warning(),
        ));
    }
    if !graph.cycles.is_empty() {
        header = header.child(ui_kit::TintedBadge::render(
            format!("{} dependency cycle(s)", graph.cycles.len()),
            theme::warning(),
        ));
    }
    if !graph.dead_candidates.is_empty() {
        header = header.child(ui_kit::TintedBadge::render(
            format!(
                "{} dead-code candidate(s) — not proven dead",
                graph.dead_candidates.len()
            ),
            theme::warning(),
        ));
    }

    // Edges first, chips over them: one canvas painting cheap
    // stroked curves, no per-edge elements.
    let edge_layer = {
        let edges = layout.edges.clone();
        let selected = selected.clone();
        canvas(
            |_bounds, _window, _cx| (),
            move |bounds, _prepaint, window, _cx| {
                for edge in &edges {
                    let incident = selected
                        .as_deref()
                        .is_some_and(|id| id == edge.from || id == edge.to);
                    let (color, width) = if incident {
                        (theme::wash(theme::brand_ink(), 0.85), 1.5)
                    } else if selected.is_some() {
                        (theme::wash(theme::text_muted(), 0.08), 1.0)
                    } else if edge.count >= 4 {
                        (theme::wash(theme::text_muted(), 0.32), 1.5)
                    } else {
                        (theme::wash(theme::text_muted(), 0.18), 1.0)
                    };
                    let start = point(bounds.origin.x + px(edge.x1), bounds.origin.y + px(edge.y1));
                    let end = point(bounds.origin.x + px(edge.x2), bounds.origin.y + px(edge.y2));
                    let mid = point(bounds.origin.x + px((edge.x1 + edge.x2) / 2.0), start.y);
                    let mut path = PathBuilder::stroke(px(width));
                    path.move_to(start);
                    path.curve_to(end, mid);
                    if let Ok(path) = path.build() {
                        window.paint_path(path, color);
                    }
                }
            },
        )
        .absolute()
        .top_0()
        .left_0()
        .size_full()
    };

    let mut board = div()
        .relative()
        .w(px(COLS as f32 * CHIP_W + (COLS - 1) as f32 * CHIP_GAP))
        .h(px(layout.height))
        .child(edge_layer);
    for band in &layout.groups {
        let label = if band.shown < band.total {
            format!("{} · {}/{}", band.name, band.shown, band.total)
        } else {
            format!("{} · {}", band.name, band.total)
        };
        board = board.child(
            div()
                .absolute()
                .left_0()
                .top(px(band.y))
                .h(px(GROUP_HEADER_H))
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(widgets::dot(group_color(&band.name)))
                .child(widgets::section_label(&label)),
        );
    }
    for (index, node) in layout.nodes.iter().enumerate() {
        let is_selected = selected.as_deref() == Some(node.id.as_str());
        let name = node.id.rsplit('/').next().unwrap_or(&node.id).to_string();
        let id = node.id.clone();
        board = board.child(
            div()
                .id(("graph-node", index))
                .absolute()
                .left(px(node.x))
                .top(px(node.y))
                .w(px(CHIP_W))
                .h(px(CHIP_H))
                .flex()
                .items_center()
                .gap(px(6.0))
                .px(px(8.0))
                .rounded(px(8.0))
                .bg(if is_selected {
                    theme::brand_soft()
                } else {
                    theme::elevated()
                })
                .border_1()
                .border_color(if is_selected {
                    theme::brand()
                } else {
                    theme::border()
                })
                .cursor_pointer()
                .hover(|style| style.bg(theme::elevated_alt()))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.state.graph_selected = Some(id.clone());
                    cx.notify();
                }))
                .child(widgets::dot(group_color(&node.group)))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_size(px(theme::MICRO))
                        .text_color(if is_selected {
                            theme::text_primary()
                        } else {
                            theme::text_secondary()
                        })
                        .child(name),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .text_size(px(10.0))
                        .text_color(theme::text_muted())
                        .child(format!("{}", node.symbols)),
                ),
        );
    }

    let mut body = div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .child(header)
        .child(
            div()
                .id("graph-scroll")
                .flex_1()
                .min_h_0()
                .overflow_scroll()
                .px(px(12.0))
                .pb(px(12.0))
                .child(board),
        );
    if layout.hidden_nodes > 0 || layout.hidden_edges > 0 {
        body = body.child(
            div()
                .flex_shrink_0()
                .px(px(14.0))
                .py(px(6.0))
                .border_t_1()
                .border_color(theme::border())
                .text_size(px(theme::MICRO))
                .text_color(theme::text_muted())
                .child(format!(
                    "Showing the strongest {} files and {} edges · {} files and {} edges hidden",
                    layout.nodes.len(),
                    layout.edges.len(),
                    layout.hidden_nodes,
                    layout.hidden_edges
                )),
        );
    }
    let health = graph_health_lines(graph);
    if !health.is_empty() {
        let mut panel = div()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .gap(px(2.0))
            .px(px(14.0))
            .py(px(6.0))
            .border_t_1()
            .border_color(theme::border())
            .text_size(px(theme::MICRO))
            .text_color(theme::text_muted());
        for line in health {
            panel = panel.child(div().truncate().child(line));
        }
        body = body.child(panel);
    }
    if let Some(id) = selected {
        body = body.child(detail_panel(workbench, &id, cx));
    }
    body
}

fn detail_panel(workbench: &Workbench, id: &str, cx: &mut Context<Workbench>) -> Div {
    let state = &workbench.state;
    let node = state.graph.nodes.iter().find(|node| node.id == id);
    let detail = node_detail(&state.graph, id);
    let open_id = id.to_string();
    let mut panel = div()
        .flex_shrink_0()
        .flex()
        .flex_col()
        .gap(px(6.0))
        .p(px(12.0))
        .border_t_1()
        .border_color(theme::border())
        .bg(theme::elevated())
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .font_family(theme::code_font())
                        .text_size(px(theme::BODY))
                        .text_color(theme::text_primary())
                        .child(id.to_string()),
                )
                .child(
                    ui_kit::button("graph-open-file", "Open file").on_click(cx.listener(
                        move |this, _, _, cx| {
                            let path = this.state.root.join(&open_id);
                            match this.state.open_file(&path) {
                                Ok(()) => this.state.set_editor_view(EditorView::Code),
                                Err(error) => this.state.status_message = error,
                            }
                            cx.notify();
                        },
                    )),
                ),
        );
    if let Some(node) = node {
        panel = panel.child(
            div()
                .text_size(px(theme::MICRO))
                .text_color(theme::text_muted())
                .child(format!(
                    "{} · {} symbols · {} out · {} in{}{}",
                    node.group,
                    node.symbols,
                    detail.outgoing.len(),
                    detail.incoming.len(),
                    if detail.in_cycle {
                        " · in a dependency cycle"
                    } else {
                        ""
                    },
                    if detail.dead_candidates.is_empty() {
                        String::new()
                    } else {
                        format!(
                            " · dead-code candidate(s): {}",
                            detail.dead_candidates.join(", ")
                        )
                    }
                )),
        );
    }
    for (label, neighbours) in [
        ("Depends on", &detail.outgoing),
        ("Used by", &detail.incoming),
    ] {
        if neighbours.is_empty() {
            continue;
        }
        panel = panel.child(widgets::section_label(label));
        for (other, kind, confidence, count) in neighbours.iter().take(4) {
            panel = panel.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .text_size(px(theme::MICRO))
                    .text_color(theme::text_secondary())
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .font_family(theme::code_font())
                            .child(other.clone()),
                    )
                    .child(format!(
                        "{} · {} · ×{}",
                        kind.as_str(),
                        confidence.as_str(),
                        count
                    )),
            );
        }
        if neighbours.len() > 4 {
            panel = panel.child(
                div()
                    .text_size(px(theme::MICRO))
                    .text_color(theme::text_muted())
                    .child(format!("… {} more", neighbours.len() - 4)),
            );
        }
    }
    panel
}

#[cfg(test)]
mod tests {
    use super::*;
    use va_harness::repomap::{GraphEdge, GraphNode};

    fn node(id: &str, group: &str) -> GraphNode {
        GraphNode {
            id: id.to_string(),
            group: group.to_string(),
            symbols: 3,
        }
    }

    fn edge(from: &str, to: &str, count: usize) -> GraphEdge {
        GraphEdge {
            from: from.to_string(),
            to: to.to_string(),
            kind: EdgeKind::Call,
            confidence: EdgeConfidence::Exact,
            count,
        }
    }

    fn sample() -> GraphData {
        GraphData {
            nodes: vec![
                node("crates/a/src/lib.rs", "crates/a"),
                node("crates/a/src/util.rs", "crates/a"),
                node("crates/b/src/main.rs", "crates/b"),
                node("README.md", "."),
            ],
            edges: vec![
                edge("crates/b/src/main.rs", "crates/a/src/lib.rs", 5),
                edge("crates/a/src/lib.rs", "crates/a/src/util.rs", 2),
                edge("crates/b/src/main.rs", "crates/a/src/util.rs", 1),
            ],
            ambiguous_edges: 7,
            generation: 1,
            updated_at_ms: 0,
            checked_at_ms: 0,
            stale_reason: None,
            dead_candidates: Vec::new(),
            cycles: Vec::new(),
            fingerprint: 1,
        }
    }

    #[test]
    fn layout_groups_by_crate_and_orders_by_degree() {
        let layout = layout_graph(&sample());
        let groups: Vec<&str> = layout.groups.iter().map(|g| g.name.as_str()).collect();
        assert_eq!(groups, vec![".", "crates/a", "crates/b"]);
        // lib.rs (degree 7) precedes util.rs (degree 3) in its band.
        let a_band: Vec<&str> = layout
            .nodes
            .iter()
            .filter(|n| n.group == "crates/a")
            .map(|n| n.id.as_str())
            .collect();
        assert_eq!(a_band, vec!["crates/a/src/lib.rs", "crates/a/src/util.rs"]);
        assert_eq!(layout.edges.len(), 3);
        assert_eq!(layout.hidden_nodes, 0);
        assert_eq!(layout.hidden_edges, 0);
        // Every edge endpoint is a placed node centre.
        for placed in &layout.edges {
            assert!(layout.nodes.iter().any(|n| n.id == placed.from));
            assert!(layout.nodes.iter().any(|n| n.id == placed.to));
        }
        assert!(layout.height > 0.0);
    }

    #[test]
    fn layout_is_deterministic_under_input_shuffle() {
        let mut shuffled = sample();
        shuffled.nodes.reverse();
        shuffled.edges.reverse();
        assert_eq!(layout_graph(&sample()), layout_graph(&shuffled));
    }

    #[test]
    fn layout_caps_nodes_and_edges_and_counts_the_hidden() {
        let nodes: Vec<GraphNode> = (0..MAX_NODES + 10)
            .map(|i| node(&format!("src/f{i:03}.rs"), "src"))
            .collect();
        // A hub every other file calls: it must survive the cap.
        let edges: Vec<GraphEdge> = (1..MAX_NODES + 10)
            .map(|i| edge(&format!("src/f{i:03}.rs"), "src/f000.rs", 1))
            .collect();
        let graph = GraphData {
            nodes,
            edges,
            ambiguous_edges: 0,
            generation: 1,
            updated_at_ms: 0,
            checked_at_ms: 0,
            stale_reason: None,
            dead_candidates: Vec::new(),
            cycles: Vec::new(),
            fingerprint: 2,
        };
        let layout = layout_graph(&graph);
        assert_eq!(layout.nodes.len(), MAX_NODES);
        assert_eq!(layout.hidden_nodes, 10);
        assert!(layout.nodes.iter().any(|n| n.id == "src/f000.rs"));
        assert_eq!(layout.edges.len() + layout.hidden_edges, MAX_NODES + 9);
        assert_eq!(layout.groups[0].shown, MAX_NODES);
        assert_eq!(layout.groups[0].total, MAX_NODES + 10);
    }

    #[test]
    fn stable_layout_keeps_surviving_nodes_in_place() {
        // ADR-096: refresh must not make nodes jump — degree
        // changes, a removal, and an addition leave every
        // surviving node at its exact previous position; the
        // new node appends below the old board.
        let before = layout_graph(&sample());
        let mut changed = sample();
        changed.generation = 2;
        changed.nodes.retain(|n| n.id != "README.md");
        changed.nodes.push(node("crates/a/src/new.rs", "crates/a"));
        changed.edges = vec![
            edge("crates/a/src/util.rs", "crates/a/src/lib.rs", 99),
            edge("crates/a/src/new.rs", "crates/a/src/util.rs", 1),
        ];
        let after = layout_graph_stable(&changed, &before);
        for placed in &after.nodes {
            if let Some(prev) = before.nodes.iter().find(|n| n.id == placed.id) {
                assert_eq!((placed.x, placed.y), (prev.x, prev.y), "{}", placed.id);
            }
        }
        let new_node = after
            .nodes
            .iter()
            .find(|n| n.id == "crates/a/src/new.rs")
            .expect("new node placed");
        assert!(new_node.y >= before.height, "appended below");
        assert!(!after.nodes.iter().any(|n| n.id == "README.md"));
    }

    #[test]
    fn node_detail_aggregates_neighbours_strongest_first() {
        let detail = node_detail(&sample(), "crates/a/src/util.rs");
        assert!(detail.outgoing.is_empty());
        let incoming: Vec<(&str, usize)> = detail
            .incoming
            .iter()
            .map(|(other, _, _, count)| (other.as_str(), *count))
            .collect();
        assert_eq!(
            incoming,
            vec![("crates/a/src/lib.rs", 2), ("crates/b/src/main.rs", 1)]
        );
        let detail = node_detail(&sample(), "crates/b/src/main.rs");
        assert_eq!(detail.outgoing[0].0, "crates/a/src/lib.rs");
        assert_eq!(detail.outgoing[0].3, 5);
    }

    #[test]
    fn health_lines_bounded_and_detail_flags_cycle_and_dead() {
        // ADR-100: cycles + dead-code candidates list bounded
        // with omitted counts; clean graph costs no panel.
        assert!(graph_health_lines(&sample()).is_empty());
        let mut graph = sample();
        graph.cycles = vec![vec![
            "crates/a/src/lib.rs".to_string(),
            "crates/a/src/util.rs".to_string(),
        ]];
        graph.dead_candidates = (0..10)
            .map(|i| va_harness::repomap::DeadCandidate {
                name: format!("orphan_{i}"),
                file: "crates/a/src/util.rs".to_string(),
                kind: va_harness::repomap::SymbolKind::Function,
                ambiguous_inbound: if i == 0 { 2 } else { 0 },
            })
            .collect();
        let lines = graph_health_lines(&graph);
        assert!(lines[0].contains("cycle:"), "{lines:?}");
        assert!(
            lines.iter().any(|l| l.contains("ambiguous inbound")),
            "{lines:?}"
        );
        assert!(
            lines
                .iter()
                .any(|l| l.contains("2 more dead-code candidate(s)")),
            "{lines:?}"
        );
        assert!(lines.len() <= 1 + 8 + 1, "{lines:?}");
        let detail = node_detail(&graph, "crates/a/src/util.rs");
        assert!(detail.in_cycle);
        assert_eq!(detail.dead_candidates.len(), 10);
        let clean = node_detail(&graph, "README.md");
        assert!(!clean.in_cycle);
        assert!(clean.dead_candidates.is_empty());
        // Health data never moves nodes: layout is identical
        // with and without it (identity-keyed stability).
        assert_eq!(layout_graph(&graph), layout_graph(&sample()));
    }
}
