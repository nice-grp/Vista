"""Hierarchical tree layout algorithm for directed graphs (flowcharts).

Implements a Sugiyama-style layered DAG drawing with four phases:
  1. Cycle removal    – DFS back-edge reversal
  2. Layer assignment  – Longest-path from root nodes
  3. Node ordering     – Barycenter heuristic (crossing reduction)
  4. X-positioning     – Tree centering (children centered under parent)

Public API
----------
  tree_layout(node_ids, edges)          -> {node_id: (row, col)}
  tree_layout_to_grid_plan(layout, cid) -> grid_plan dict

Backward-compatible aliases (used by grid_plan.py):
  layout_to_grid_plan(layout, container_id)
  smart_grid_plan(ir, container_id, max_cols)
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Dict, List, Set, Tuple

try:
    import networkx as nx
except Exception:
    nx = None

try:
    from vista.core.layout.planar_engine import hybrid_planar_layout as _hybrid_planar_layout
except ImportError:
    _hybrid_planar_layout = None  # type: ignore[assignment]


#  Union-Find Data Structure 

class UnionFind:
    """Union-Find (Disjoint Set Union) data structure for identifying connected components."""
    
    def __init__(self, elements: List[str]):
        """Initialize Union-Find with given elements."""
        self.parent: Dict[str, str] = {e: e for e in elements}
        self.rank: Dict[str, int] = {e: 0 for e in elements}
    
    def find(self, x: str) -> str:
        """Find the root of element x with path compression."""
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    
    def union(self, x: str, y: str) -> None:
        """Union two sets containing x and y."""
        root_x = self.find(x)
        root_y = self.find(y)
        
        if root_x == root_y:
            return
        
        # Union by rank
        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        elif self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1
    
    def get_components(self) -> List[List[str]]:
        """Get all connected components as a list of node lists."""
        components: Dict[str, List[str]] = defaultdict(list)
        for node in self.parent:
            root = self.find(node)
            components[root].append(node)
        return list(components.values())


#  Graph Construction 

def _build_dag(
    node_ids: List[str],
    edges: List[Dict[str, Any]],
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Build adjacency lists from directed edges.

    Filters to valid directed edges whose endpoints are in *node_ids*.
    Deduplicates (from, to) pairs.

    Returns (successors, predecessors) dicts.
    """
    node_set = set(node_ids)
    successors: Dict[str, List[str]] = {n: [] for n in node_ids}
    predecessors: Dict[str, List[str]] = {n: [] for n in node_ids}
    seen: Set[Tuple[str, str]] = set()

    for edge in edges:
        # Support both dict edges {"from": ..., "to": ...} and tuple edges (from, to)
        if isinstance(edge, (list, tuple)):
            from_id = str(edge[0]).strip()
            to_id = str(edge[1]).strip()
            link = "dir"
        else:
            from_id = str(edge.get("from", "")).strip()
            to_id = str(edge.get("to", "")).strip()
            link = edge.get("link", "dir")
        if link != "dir" or from_id not in node_set or to_id not in node_set:
            continue
        if from_id == to_id or (from_id, to_id) in seen:
            continue
        seen.add((from_id, to_id))
        successors[from_id].append(to_id)
        predecessors[to_id].append(from_id)

    return successors, predecessors


def _planar_rank(values: Dict[str, float], reverse: bool = False) -> Dict[str, int]:
    """Rank node coordinates to compact 0-based integer grid indices."""
    ordered = sorted(
        values.items(),
        key=lambda kv: ((-kv[1]) if reverse else kv[1], kv[0]),
    )
    return {node_id: idx for idx, (node_id, _) in enumerate(ordered)}


def _planar_layout_if_possible(
    node_ids: List[str],
    successors: Dict[str, List[str]],
    enable_sugiyama: bool = True,
) -> Dict[str, Tuple[int, int]] | None:
    """Return a planar / low-crossing grid layout.

    Hybrid planar strategy (by priority):
      1. Upward Planar Embedding - planar embedding for digraphs, strong zero-crossing guarantee
      2. Enhanced Sugiyama - enhanced layered layout + simulated annealing
      3. NetworkX planar_layout - undirected planarity fallback
      
     Dense graphs are disabled: graphs with edges > n^2/8 skip planar embedding and use standard layering
    """
    if len(node_ids) < 2:
        return None

    #  Check for dense graphs - if dense, skip planar algorithms
    n_nodes = len(node_ids)
    n_edges = sum(len(v) for v in successors.values())
    # For n_nodes < 4, n^2/8 < 2, so any single edge would be misjudged as dense; treat small graphs as sparse
    is_dense = n_edges > (n_nodes * n_nodes) / 8.0 if n_nodes >= 4 else False
    if is_dense:
        return None  # Dense graphs skip planar embedding; use standard layering

    #  Prefer the hybrid planar engine 
    if _hybrid_planar_layout is not None:
        result = _hybrid_planar_layout(node_ids, successors, enable_sugiyama=enable_sugiyama)
        if result is not None:
            return result

    #  Fall back to the original NetworkX logic (safety net) 
    if nx is None:
        return None

    undirected_edges: Set[Tuple[str, str]] = set()
    for u in node_ids:
        for v in successors.get(u, []):
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            undirected_edges.add((a, b))

    if not undirected_edges:
        return None

    graph = nx.Graph()
    graph.add_nodes_from(node_ids)
    graph.add_edges_from(sorted(undirected_edges))

    try:
        is_planar, _ = nx.check_planarity(graph, counterexample=False)
    except Exception:
        return None

    if not is_planar:
        return None

    try:
        pos = nx.planar_layout(graph, scale=1.0)
    except Exception:
        return None

    if not pos:
        return None

    x_values: Dict[str, float] = {}
    y_values: Dict[str, float] = {}
    for node_id in node_ids:
        if node_id not in pos:
            continue
        coord = pos[node_id]
        x_values[node_id] = float(coord[0])
        y_values[node_id] = float(coord[1])

    if len(x_values) != len(node_ids) or len(y_values) != len(node_ids):
        return None

    col_rank = _planar_rank(x_values, reverse=False)
    row_rank = _planar_rank(y_values, reverse=True)

    return {
        node_id: (row_rank.get(node_id, 0), col_rank.get(node_id, 0))
        for node_id in node_ids
    }


def _find_connected_components(
    node_ids: List[str],
    successors: Dict[str, List[str]],
    predecessors: Dict[str, List[str]],
) -> List[List[str]]:
    """Find all connected components using Union-Find.
    
    Treats the graph as undirected for connectivity purposes.
    
    Args:
        node_ids: List of all node identifiers.
        successors: Forward adjacency list.
        predecessors: Backward adjacency list.
    
    Returns:
        List of connected components, each as a list of node IDs.
    """
    if not node_ids:
        return []
    
    uf = UnionFind(node_ids)
    
    # Union nodes that are connected (treating edges as undirected)
    for node in node_ids:
        for neighbor in successors.get(node, []):
            if neighbor in uf.parent:
                uf.union(node, neighbor)
        for neighbor in predecessors.get(node, []):
            if neighbor in uf.parent:
                uf.union(node, neighbor)
    
    # Get components and sort by size (largest first) then by first node ID
    components = uf.get_components()
    components.sort(key=lambda comp: (-len(comp), sorted(comp)[0]))
    
    return components


def _is_forest_of_trees(
    node_ids: List[str],
    successors: Dict[str, List[str]],
    predecessors: Dict[str, List[str]],
    components: List[List[str]],
) -> bool:
    """Check whether the directed graph is a union of rooted trees.

    Criteria (per connected component, treating edges as undirected for acyclicity):
      - no self-loop
      - edge_count == node_count - 1
      - exactly one node with in-degree 0 (tree root)
      - all non-root nodes have in-degree 1
    """
    node_set = set(node_ids)

    for n in node_ids:
        for nxt in successors.get(n, []):
            if n == nxt:
                return False

    for comp in components:
        comp_set = set(comp)
        edge_count = 0
        indeg: Dict[str, int] = {n: 0 for n in comp}

        for u in comp:
            for v in successors.get(u, []):
                if v in comp_set:
                    edge_count += 1
                    indeg[v] = indeg.get(v, 0) + 1

        if len(comp) == 1:
            # Single node component is trivially a tree.
            continue

        if edge_count != len(comp) - 1:
            return False

        roots = [n for n in comp if indeg.get(n, 0) == 0]
        if len(roots) != 1:
            return False

        for n in comp:
            if n == roots[0]:
                continue
            if indeg.get(n, 0) != 1:
                return False

    return bool(node_set)


def _assign_layers_by_root_longest_path_on_tree(
    component_nodes: List[str],
    successors: Dict[str, List[str]],
    predecessors: Dict[str, List[str]],
) -> Dict[str, int]:
    """Assign layers by longest simple path distance from root on a tree component.

    For a tree, the root-to-node simple path is unique, so this equals depth.
    """
    comp_set = set(component_nodes)
    indeg = {
        n: sum(1 for p in predecessors.get(n, []) if p in comp_set)
        for n in component_nodes
    }
    roots = [n for n in component_nodes if indeg.get(n, 0) == 0]
    root = roots[0] if roots else component_nodes[0]

    undirected: Dict[str, List[str]] = {n: [] for n in component_nodes}
    for u in component_nodes:
        for v in successors.get(u, []):
            if v in comp_set:
                undirected[u].append(v)
                undirected[v].append(u)

    dist: Dict[str, int] = {root: 0}
    stack: List[Tuple[str, str | None]] = [(root, None)]
    while stack:
        node, parent = stack.pop()
        base = dist[node]
        for nxt in undirected.get(node, []):
            if nxt == parent:
                continue
            if nxt in dist:
                continue
            dist[nxt] = base + 1
            stack.append((nxt, node))

    max_d = max(dist.values(), default=0)
    for n in component_nodes:
        if n not in dist:
            max_d += 1
            dist[n] = max_d

    return dist


def _has_cycles(
    node_ids: List[str],
    successors: Dict[str, List[str]],
) -> bool:
    """Detect if the graph has any cycles.
    
    Uses DFS coloring to check for back edges.
    Returns True if any cycle is detected, False otherwise.
    """
    WHITE, GRAY, BLACK = 0, 1, 2
    color: Dict[str, int] = {n: WHITE for n in node_ids}
    
    for start in node_ids:
        if color[start] != WHITE:
            continue
        stack: List[Tuple[str, int]] = [(start, 0)]
        color[start] = GRAY
        while stack:
            u, idx = stack[-1]
            children = successors.get(u, [])
            if idx < len(children):
                stack[-1] = (u, idx + 1)
                v = children[idx]
                if color[v] == GRAY:
                    # Back edge found -> cycle exists
                    return True
                elif color[v] == WHITE:
                    color[v] = GRAY
                    stack.append((v, 0))
            else:
                color[u] = BLACK
                stack.pop()
    
    return False


def _remove_cycles(
    node_ids: List[str],
    successors: Dict[str, List[str]],
    predecessors: Dict[str, List[str]],
) -> None:
    """Remove cycles by reversing back-edges detected via iterative DFS.

    Modifies *successors* and *predecessors* in-place.
    """
    WHITE, GRAY, BLACK = 0, 1, 2
    color: Dict[str, int] = {n: WHITE for n in node_ids}
    back_edges: List[Tuple[str, str]] = []

    for start in node_ids:
        if color[start] != WHITE:
            continue
        stack: List[Tuple[str, int]] = [(start, 0)]
        color[start] = GRAY
        while stack:
            u, idx = stack[-1]
            children = successors[u]
            if idx < len(children):
                stack[-1] = (u, idx + 1)
                v = children[idx]
                if color[v] == GRAY:
                    back_edges.append((u, v))
                elif color[v] == WHITE:
                    color[v] = GRAY
                    stack.append((v, 0))
            else:
                color[u] = BLACK
                stack.pop()

    for u, v in back_edges:
        if v in successors[u]:
            successors[u].remove(v)
        if u in predecessors[v]:
            predecessors[v].remove(u)
        successors[v].append(u)
        predecessors[u].append(v)


#  Layer Assignment 

def _assign_layers(
    node_ids: List[str],
    successors: Dict[str, List[str]],
    predecessors: Dict[str, List[str]],
) -> Dict[str, int]:
    """Assign each node to a layer via longest-path from root nodes.

    Root nodes (in-degree 0) sit at layer 0.  Every other node's layer
    equals the length of the longest incoming path, guaranteeing all
    edges point downward.
    """
    roots = [n for n in node_ids if not predecessors.get(n)]
    if not roots:
        min_deg = min(len(predecessors.get(n, [])) for n in node_ids)
        roots = [n for n in node_ids if len(predecessors.get(n, [])) == min_deg][:1]

    layers: Dict[str, int] = {n: -1 for n in node_ids}
    queue: deque[str] = deque()
    for root in roots:
        layers[root] = 0
        queue.append(root)

    while queue:
        u = queue.popleft()
        for v in successors.get(u, []):
            proposed = layers[u] + 1
            if proposed > layers[v]:
                layers[v] = proposed
                queue.append(v)

    # Unreachable nodes -> append at the bottom
    max_layer = max((lv for lv in layers.values() if lv >= 0), default=0)
    for n in node_ids:
        if layers[n] < 0:
            layers[n] = max_layer + 1

    return layers


#  Crossing Reduction 

def _group_by_layer(
    node_ids: List[str],
    layers: Dict[str, int],
) -> Dict[int, List[str]]:
    """Group nodes by layer, preserving original order as initial ordering."""
    groups: Dict[int, List[str]] = defaultdict(list)
    for n in node_ids:
        groups[layers[n]].append(n)
    return groups


def _barycenter_ordering(
    layer_nodes: Dict[int, List[str]],
    successors: Dict[str, List[str]],
    predecessors: Dict[str, List[str]],
    layers: Dict[str, int],
    sweeps: int = 20,
) -> Dict[int, List[str]]:
    """Reduce edge crossings via the barycenter heuristic.

    Alternates top-down and bottom-up sweeps.  Each node is sorted
    within its layer by the average position of its neighbors in the
    adjacent layer.
    """
    ordered: Dict[int, List[str]] = {
        layer: list(nodes) for layer, nodes in layer_nodes.items()
    }
    if not ordered:
        return ordered

    max_layer = max(ordered.keys())

    def _pos_map(layer: int) -> Dict[str, float]:
        return {n: float(i) for i, n in enumerate(ordered.get(layer, []))}

    for _ in range(sweeps):
        # Top-down
        for layer in range(1, max_layer + 1):
            if layer not in ordered:
                continue
            pos_above = _pos_map(layer - 1)
            # Build the layer position dict outside the loop to avoid O(n) .index() lookups
            own_pos = {n: float(i) for i, n in enumerate(ordered[layer])}
            bary: Dict[str, float] = {}
            for node in ordered[layer]:
                parents = [
                    p for p in predecessors.get(node, [])
                    if layers.get(p) == layer - 1 and p in pos_above
                ]
                bary[node] = (
                    sum(pos_above[p] for p in parents) / len(parents)
                    if parents
                    else own_pos[node]
                )
            ordered[layer] = sorted(ordered[layer], key=lambda n: bary[n])

        # Bottom-up
        for layer in range(max_layer - 1, -1, -1):
            if layer not in ordered:
                continue
            pos_below = _pos_map(layer + 1)
            own_pos = {n: float(i) for i, n in enumerate(ordered[layer])}
            bary = {}
            for node in ordered[layer]:
                children = [
                    c for c in successors.get(node, [])
                    if layers.get(c) == layer + 1 and c in pos_below
                ]
                bary[node] = (
                    sum(pos_below[c] for c in children) / len(children)
                    if children
                    else own_pos[node]
                )
            ordered[layer] = sorted(ordered[layer], key=lambda n: bary[n])

    return ordered


#  X-Position Assignment 

def _assign_columns(
    ordered_layers: Dict[int, List[str]],
    successors: Dict[str, List[str]],
    layers: Dict[str, int],
) -> Dict[str, int]:
    """Assign column positions, centering parents above children.

    Bottom-up pass assigns initial x values (leaves get sequential
    positions; internal nodes get the center of their children).
    Top-down pass resolves collisions by enforcing minimum spacing.
    Final compaction removes empty columns.
    """
    if not ordered_layers:
        return {}

    max_layer = max(ordered_layers.keys())
    node_x: Dict[str, float] = {}
    MIN_SPACING = 1.0

    # Bottom-up: initial positions
    for layer in range(max_layer, -1, -1):
        nodes = ordered_layers.get(layer, [])
        for i, node in enumerate(nodes):
            child_xs = [
                node_x[c]
                for c in successors.get(node, [])
                if layers.get(c) == layer + 1 and c in node_x
            ]
            node_x[node] = (
                sum(child_xs) / len(child_xs) if child_xs else float(i)
            )

    # Resolve collisions within each layer
    for layer in range(max_layer + 1):
        nodes = ordered_layers.get(layer, [])
        if len(nodes) <= 1:
            continue
        # Build the position index dict outside the loop to avoid O(n) .index() lookups in the sort key
        order_index = {n: i for i, n in enumerate(nodes)}
        ranked = sorted(
            nodes, key=lambda n: (node_x.get(n, 0.0), order_index[n])
        )
        for i in range(1, len(ranked)):
            if node_x[ranked[i]] < node_x[ranked[i - 1]] + MIN_SPACING:
                node_x[ranked[i]] = node_x[ranked[i - 1]] + MIN_SPACING

    # Top-down re-centering: nudge children under parent if space allows
    for layer in range(max_layer + 1):
        nodes = ordered_layers.get(layer, [])
        for node in nodes:
            child_xs_list = [
                (c, node_x[c])
                for c in successors.get(node, [])
                if layers.get(c) == layer + 1 and c in node_x
            ]
            if len(child_xs_list) < 2:
                continue
            child_center = sum(x for _, x in child_xs_list) / len(child_xs_list)
            offset = node_x[node] - child_center
            if abs(offset) < 0.01:
                continue

            child_layer = layer + 1
            all_in_layer = ordered_layers.get(child_layer, [])
            child_ids = {c for c, _ in child_xs_list}

            can_shift = True
            for c in child_ids:
                new_x = node_x[c] + offset
                for other in all_in_layer:
                    if other not in child_ids and abs(new_x - node_x.get(other, 0)) < MIN_SPACING:
                        can_shift = False
                        break
                if not can_shift:
                    break

            if can_shift:
                for c in child_ids:
                    node_x[c] += offset

    # Normalize to 0-based integer columns and compact
    if not node_x:
        return {}
    min_val = min(node_x.values())
    for n in node_x:
        node_x[n] -= min_val
    columns = {n: int(round(x)) for n, x in node_x.items()}
    used = sorted(set(columns.values()))
    remap = {old: new for new, old in enumerate(used)}
    return {n: remap[c] for n, c in columns.items()}


def _spread_same_layer_columns(
    columns: Dict[str, int],
    layers: Dict[str, int],
    ordered_layers: Dict[int, List[str]],
    base_gap: int = 2,
) -> Dict[str, int]:
    """Spread nodes on the same layer to reduce overlap risk.

    The original column assignment may compact nodes too tightly after rounding.
    This pass enforces a minimum integer gap within each layer while preserving
    the relative left-to-right order. It then normalizes columns to start at 0.
    """
    if not columns:
        return columns

    gap = max(1, int(base_gap))
    spread = dict(columns)

    for layer, nodes in ordered_layers.items():
        if len(nodes) <= 1:
            continue

        # Build the position index dict outside the loop to avoid O(n) .index() lookups in the sort key
        order_index = {n: i for i, n in enumerate(nodes)}
        ranked = sorted(nodes, key=lambda n: (spread.get(n, 0), order_index[n]))
        first = ranked[0]
        current = spread.get(first, 0)
        spread[first] = current

        for node in ranked[1:]:
            target = spread.get(node, current + gap)
            current = max(target, current + gap)
            spread[node] = current

        # For very dense layers, add an extra dispersion pass.
        if len(ranked) >= 5:
            anchor = spread[ranked[0]]
            for idx, node in enumerate(ranked):
                spread[node] = anchor + idx * (gap + 1)

    min_col = min(spread.values()) if spread else 0
    if min_col != 0:
        for node in spread:
            spread[node] -= min_col
    return spread


def _separate_components(
    columns: Dict[str, int],
    node_ids: List[str],
    successors: Dict[str, List[str]],
    predecessors: Dict[str, List[str]],
    gap: int = 2,
) -> Dict[str, int]:
    """Insert spacing between weakly connected components (forest layout)."""
    if not columns or len(node_ids) <= 1:
        return columns

    adjacency: Dict[str, Set[str]] = {n: set() for n in node_ids}
    for n in node_ids:
        for nxt in successors.get(n, []):
            if nxt in adjacency:
                adjacency[n].add(nxt)
                adjacency[nxt].add(n)
        for prev in predecessors.get(n, []):
            if prev in adjacency:
                adjacency[n].add(prev)
                adjacency[prev].add(n)

    seen: Set[str] = set()
    components: List[List[str]] = []
    for n in node_ids:
        if n in seen:
            continue
        stack = [n]
        comp: List[str] = []
        seen.add(n)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nbr in adjacency.get(cur, set()):
                if nbr not in seen:
                    seen.add(nbr)
                    stack.append(nbr)
        components.append(comp)

    if len(components) <= 1:
        return columns

    comp_ranges: List[Tuple[int, int, List[str]]] = []
    for comp in components:
        comp_cols = [columns.get(n, 0) for n in comp]
        comp_ranges.append((min(comp_cols), max(comp_cols), comp))

    comp_ranges.sort(key=lambda item: (item[0], item[1], sorted(item[2])[0]))

    adjusted = dict(columns)
    cursor = 0
    for min_col, max_col, comp in comp_ranges:
        width = max_col - min_col + 1
        offset = cursor - min_col
        for n in comp:
            adjusted[n] = columns.get(n, 0) + offset
        cursor += width + max(0, gap)

    return adjusted


def _normalize_growth_direction(growth_direction: str | None) -> str:
    """Normalize layout growth direction to ``vertical`` or ``horizontal``."""
    raw = str(growth_direction or "horizontal").strip().lower()
    if raw in {"v", "vertical", "tb", "top-bottom", "top_to_bottom", "toptobottom"}:
        return "vertical"
    if raw in {"h", "horizontal", "lr", "left-right", "left_to_right", "lefttoright"}:
        return "horizontal"
    return "horizontal"


def _apply_growth_direction(
    layout: Dict[str, Tuple[int, int]],
    growth_direction: str | None,
) -> Dict[str, Tuple[int, int]]:
    """Transform layout coordinates based on growth direction.

    Vertical mode keeps ``(row, col)`` unchanged (top-to-bottom growth).
    Horizontal mode swaps axes so depth extends left-to-right.
    """
    direction = _normalize_growth_direction(growth_direction)
    if direction == "horizontal":
        return {node_id: (col, row) for node_id, (row, col) in layout.items()}
    return layout


#  Public API 

def _layout_single_component(
    node_ids: List[str],
    edges: List[Dict[str, Any]],
) -> Dict[str, Tuple[int, int]]:
    """Layout a single connected component.
    
    This is the core layout algorithm for a single tree/DAG.
    """
    if not node_ids:
        return {}
    if len(node_ids) == 1:
        return {node_ids[0]: (0, 0)}

    successors, predecessors = _build_dag(node_ids, edges)

    # No valid edges -> single column
    has_edges = any(bool(v) for v in successors.values())
    if not has_edges:
        return {n: (i, 0) for i, n in enumerate(node_ids)}

    _remove_cycles(node_ids, successors, predecessors)
    layers = _assign_layers(node_ids, successors, predecessors)
    groups = _group_by_layer(node_ids, layers)
    ordered = _barycenter_ordering(groups, successors, predecessors, layers)
    columns = _assign_columns(ordered, successors, layers)
    columns = _spread_same_layer_columns(columns, layers, ordered, base_gap=2)

    return {n: (layers[n], columns.get(n, 0)) for n in node_ids}


def tree_layout(
    node_ids: List[str],
    edges: List[Dict[str, Any]],
    prefer_forest_no_crossing: bool | None = None,
    prefer_planar_embedding: bool | None = None,
    disable_planar_embedding: bool = False,
    growth_direction: str | None = "horizontal",
) -> Dict[str, Tuple[int, int]]:
    """Compute hierarchical tree layout for a directed graph.

    Uses Union-Find to identify connected components and layouts each
    component independently, then arranges them side by side.

    Arranges nodes top-to-bottom so that edges point downward.

    Args:
        node_ids: List of node identifiers.
        edges:    Edge dicts with ``from``, ``to``, ``link`` keys.
        prefer_forest_no_crossing:
            - True:  if graph is a forest of trees, use root-distance layering strategy
            - False: never use forest no-crossing strategy
            - None:  auto mode, use forest no-crossing strategy only when graph is a forest
        prefer_planar_embedding:
            - True:  force planar-embedding layout when graph is planar
            - False: disable planar-embedding layout
            - None:  auto mode, enable for non-forest graphs
        disable_planar_embedding:
            - True:  completely disable planar embedding (used during refinement to avoid format issues)
            - False: respect prefer_planar_embedding setting (default)
        growth_direction:
            - "horizontal": left-to-right growth (default)
            - "vertical": top-to-bottom growth
            - aliases supported: v/h, tb/lr

    Returns:
        ``{node_id: (row, col)}`` with 0-based indices.
    """
    if not node_ids:
        return {}
    if len(node_ids) == 1:
        return _apply_growth_direction({node_ids[0]: (0, 0)}, growth_direction)

    successors, predecessors = _build_dag(node_ids, edges)

    # No valid edges -> single column
    has_edges = any(bool(v) for v in successors.values())
    if not has_edges:
        return _apply_growth_direction({n: (i, 0) for i, n in enumerate(node_ids)}, growth_direction)

    #  1. Connected components and tree detection 
    # Partition connected components with Union-Find
    components = _find_connected_components(node_ids, successors, predecessors)

    # Detect whether the graph is a forest (all components are trees)
    is_forest = _is_forest_of_trees(node_ids, successors, predecessors, components)
    
    #  2. Cycle and planar embedding detection 
    has_cycles = _has_cycles(node_ids, successors)
    will_use_planar_embedding = (
        not disable_planar_embedding
        and has_cycles
        and (
            prefer_planar_embedding is True
            or prefer_planar_embedding is None
        )
        and prefer_planar_embedding is not False
    )
    
    #  3. Forest layout enablement: all of the following must hold 
    # Condition A: the graph must be a forest (tree + no-crossing)
    # Condition B: forest layout not explicitly disabled (prefer_forest_no_crossing != False)
    # Condition C: planar embedding not in use (mutually exclusive)
    # Note: if is_forest is False, forest layout is disabled automatically
    use_forest_strategy = (
        is_forest  #  Condition A: must be a forest
        and prefer_forest_no_crossing is not False  # Condition B
        and not will_use_planar_embedding  # Condition C: mutually exclusive
    )

    # Forest-specific no-crossing strategy:
    # assign layers by root-to-node longest path (depth on tree).
    if use_forest_strategy:
        final_layout: Dict[str, Tuple[int, int]] = {}
        col_offset = 0
        component_gap = 3

        for comp_nodes in components:
            comp_set = set(comp_nodes)
            comp_succ = {
                n: [v for v in successors.get(n, []) if v in comp_set]
                for n in comp_nodes
            }
            comp_pred = {
                n: [v for v in predecessors.get(n, []) if v in comp_set]
                for n in comp_nodes
            }

            comp_layers = _assign_layers_by_root_longest_path_on_tree(comp_nodes, comp_succ, comp_pred)
            comp_groups = _group_by_layer(comp_nodes, comp_layers)
            comp_ordered = _barycenter_ordering(comp_groups, comp_succ, comp_pred, comp_layers)
            comp_columns = _assign_columns(comp_ordered, comp_succ, comp_layers)
            comp_columns = _spread_same_layer_columns(comp_columns, comp_layers, comp_ordered, base_gap=2)

            if not comp_columns:
                comp_columns = {n: i for i, n in enumerate(comp_nodes)}

            comp_col_values = [comp_columns.get(n, 0) for n in comp_nodes]
            min_col = min(comp_col_values) if comp_col_values else 0
            max_col = max(comp_col_values) if comp_col_values else 0
            comp_width = max_col - min_col + 1

            for n in comp_nodes:
                row = comp_layers.get(n, 0)
                col = comp_columns.get(n, 0) - min_col + col_offset
                final_layout[n] = (row, col)

            col_offset += comp_width + component_gap

        return _apply_growth_direction(final_layout, growth_direction)

    # Planar embedding logic (Boyer-Myrvold): enabled only when all of the following hold:
    # 1. not disabled by refinement (disable_planar_embedding=False)
    # 2. the graph actually contains cycles (has_cycles=True) - tree structures do not need it
    # 3. prefer_planar_embedding is not explicitly disabled
    # 4. the graph is not dense (edges <= n^2/8) - dense graphs skip planar embedding for performance
    # 
    # Planar embedding is disabled during refinement because:
    # - it may change the semantics of the graph structure (cycle order matters)
    # - JSON formatting issues in LLM output are more likely to surface after embedding
    
    #  Check for dense graphs (skip planar algorithms)
    n_nodes = len(node_ids)
    n_edges = sum(len(v) for v in successors.values())
    # For n_nodes < 4, n^2/8 < 2, so any single edge would be misjudged as dense; treat small graphs as sparse
    is_dense = n_edges > (n_nodes * n_nodes) / 8.0 if n_nodes >= 4 else False
    
    use_planar_embedding = will_use_planar_embedding and not is_dense  # dense graphs skip planar embedding

    if use_planar_embedding:
        planar_layout = _planar_layout_if_possible(
            node_ids,
            successors,
            enable_sugiyama=(prefer_forest_no_crossing is not True),
        )
        if planar_layout:
            return _apply_growth_direction(planar_layout, growth_direction)
    
    # If only one component, use the original algorithm
    if len(components) == 1:
        _remove_cycles(node_ids, successors, predecessors)
        layers = _assign_layers(node_ids, successors, predecessors)
        groups = _group_by_layer(node_ids, layers)
        ordered = _barycenter_ordering(groups, successors, predecessors, layers)
        columns = _assign_columns(ordered, successors, layers)
        columns = _spread_same_layer_columns(columns, layers, ordered, base_gap=2)
        return _apply_growth_direction(
            {n: (layers[n], columns.get(n, 0)) for n in node_ids},
            growth_direction,
        )
    
    # Layout each component independently
    final_layout: Dict[str, Tuple[int, int]] = {}
    col_offset = 0
    component_gap = 3  # Space between components
    
    for comp_nodes in components:
        # Pre-filter edges belonging to this component instead of passing all edges in
        comp_set = set(comp_nodes)
        comp_edges: List[Dict[str, Any]] = []
        for edge in edges:
            if isinstance(edge, (list, tuple)):
                from_id = str(edge[0]).strip()
                to_id = str(edge[1]).strip()
            else:
                from_id = str(edge.get("from", "")).strip()
                to_id = str(edge.get("to", "")).strip()
            if from_id in comp_set and to_id in comp_set:
                comp_edges.append(edge)

        # Layout this component
        comp_layout = _layout_single_component(comp_nodes, comp_edges)
        
        if not comp_layout:
            continue
        
        # Find the width of this component
        comp_cols = [col for _, col in comp_layout.values()]
        comp_width = max(comp_cols) - min(comp_cols) + 1 if comp_cols else 1
        
        # Add this component's layout with column offset
        for node, (row, col) in comp_layout.items():
            final_layout[node] = (row, col + col_offset)
        
        # Update column offset for next component
        col_offset += comp_width + component_gap
    
    return _apply_growth_direction(final_layout, growth_direction)


def tree_layout_to_grid_plan(
    layout: Dict[str, Tuple[int, int]],
    container_id: str = "0",
) -> Dict[str, Any]:
    """Convert a ``{node_id: (row, col)}`` mapping to grid_plan format."""
    if not layout:
        return {"containers": {}}

    max_row = max(r for r, _ in layout.values())
    max_col = max(c for _, c in layout.values())

    place = {
        nid: {"r": r, "c": c, "rs": 1, "cs": 1}
        for nid, (r, c) in layout.items()
    }

    return {
        "containers": {
            container_id: {
                "grid": {"rows": max_row + 1, "cols": max_col + 1},
                "place": place,
                "spacing": {"policy": "normal", "gap_x": 140, "gap_y": 110},
            }
        }
    }


#  Backward-Compatible Wrappers 

def layout_to_grid_plan(
    layout: Dict[str, Tuple[int, int]],
    container_id: str = "0",
) -> Dict[str, Any]:
    """Backward-compatible alias for :func:`tree_layout_to_grid_plan`."""
    return tree_layout_to_grid_plan(layout, container_id)


def smart_grid_plan(
    ir: Dict[str, Any],
    container_id: str = "0",
    max_cols: int = 3,
) -> Dict[str, Any]:
    """Generate a tree-based grid plan for a container."""
    nodes = ir.get("nodes", [])
    edges = ir.get("edges", [])
    container_nodes = [
        n for n in nodes
        if n.get("container_id") == container_id
        or (container_id == "0" and not n.get("container_id"))
    ]
    if not container_nodes:
        return {"containers": {}}

    node_ids = [n["id"] for n in container_nodes]
    layout = tree_layout(node_ids, edges)
    return tree_layout_to_grid_plan(layout, container_id)
