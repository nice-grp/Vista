"""Hybrid planar graph layout engine — Plan 1 (Upward Planar) + Plan 2 (Enhanced Sugiyama).

Strategy (by priority):
  1. Upward Planar Embedding — Strong guarantee: consistent arrow direction + zero crossings
     Applicable: DAG + underlying undirected graph is planar
  2. Enhanced Sugiyama — Enhanced hierarchical layout
     Improvements: high-iteration Barycenter + simulated annealing
     Applicable: any directed graph (break cycles first)
  3. NetworkX planar_layout — undirected graph detection fallback (original logic)

Public entry point:
  hybrid_planar_layout(node_ids, successors) -> {node_id: (row, col)} | None

Author: GitHub Copilot
Date: 2026-02-17
"""
from __future__ import annotations

import math
import random
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

try:
    import networkx as nx
except Exception:          # pragma: no cover – graceful degradation
    nx = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import networkx as nx  # type: ignore[no-redef]


# ====================================================================== #
#  Public entry point                                                               #
# ====================================================================== #

def hybrid_planar_layout(
    node_ids: List[str],
    successors: Dict[str, List[str]],
    enable_sugiyama: bool = True,
) -> Optional[Dict[str, Tuple[int, int]]]:
    """Hybrid planar graph layout - combination of Plan 1 + Plan 2.
    
     Dense graphs are disabled: graphs with edges > n^2/8 return None directly, skipping planar embedding

    Returns
    -------
    {node_id: (row, col)}, or None if all strategies fail or the graph is dense.
    """
    if not node_ids:
        return {}
    if len(node_ids) == 1:
        return {node_ids[0]: (0, 0)}

    #  Check for dense graphs - disable planar embedding for performance
    n_nodes = len(node_ids)
    n_edges = sum(len(v) for v in successors.values())
    # For n_nodes < 4, n^2/8 < 2, so any single edge would be misjudged as dense; treat small graphs as sparse
    is_dense = n_edges > (n_nodes * n_nodes) / 8.0 if n_nodes >= 4 else False
    if is_dense:
        return None  # Dense graphs skip planar algorithms

    #  Plan 1: Upward Planar Embedding 
    upward = _try_upward_planar_embedding(node_ids, successors)
    if upward is not None:
        return upward

    #  Plan 2: Enhanced Sugiyama (optional) 
    if enable_sugiyama:
        try:
            enhanced = _enhanced_sugiyama_layout(node_ids, successors)
            if enhanced is not None:
                return enhanced
        except Exception:
            pass

    #  Fallback: NetworkX planar_layout 
    return _networkx_planar_fallback(node_ids, successors)


# ====================================================================== #
#  Plan 1 - Upward Planar Embedding                                        #
# ====================================================================== #

def _try_upward_planar_embedding(
    node_ids: List[str],
    successors: Dict[str, List[str]],
) -> Optional[Dict[str, Tuple[int, int]]]:
    """Try an Upward Planar layout.

    Success conditions:
      - a directed acyclic graph (DAG)
      - the underlying undirected graph passes Boyer-Myrvold planarity testing
      - zero crossings after crossing minimization
    """
    # 1) Must be a DAG
    if not _is_dag(node_ids, successors):
        return None

    # 2) The underlying undirected graph must be planar (Boyer-Myrvold)
    if nx is None:
        return None
    G_undirected = _build_undirected_nx(node_ids, successors)
    try:
        is_planar, _ = nx.check_planarity(G_undirected, counterexample=False)
    except Exception:
        return None
    if not is_planar:
        return None

    # 3) Predecessor map
    predecessors = _build_predecessors(node_ids, successors)

    # 4) Topological layering (longest path: guarantees all edges point to deeper layers)
    layers = _longest_path_layering(node_ids, successors, predecessors)
    if not layers:
        return None

    # 5) Insert dummy nodes for long edges spanning multiple layers
    layers, aug_succ, dummy_nodes = _insert_dummy_nodes(layers, successors)
    aug_preds = _build_predecessors(
        _all_nodes(layers), aug_succ,
    )

    # 6) Barycentric crossing minimization (high iteration count)
    layer_order = _barycentric_minimize(layers, aug_succ, aug_preds, sweeps=24)

    # 7) Count crossings on real (non-dummy) edges
    crossings = _count_crossings(layer_order, aug_succ)
    if crossings > 0:
        # Simulated annealing refinement
        layer_order = _simulated_annealing_minimize(
            layer_order, aug_succ, aug_preds,
            max_iter=300, initial_temp=1.5,
        )
        crossings = _count_crossings(layer_order, aug_succ)

    # Check real-edge crossings after removing dummy nodes
    real_coords = _extract_real_coords(layer_order, dummy_nodes, node_ids)
    real_crossings = _count_real_crossings(real_coords, successors)
    if real_crossings > 0:
        return None  # Real edges still cross; let Plan 2 take over

    # 8) Return coordinates
    return real_coords


# ====================================================================== #
#  Plan 2 - Enhanced Sugiyama                                              #
# ====================================================================== #

def _enhanced_sugiyama_layout(
    node_ids: List[str],
    successors: Dict[str, List[str]],
) -> Optional[Dict[str, Tuple[int, int]]]:
    """Enhanced Sugiyama layered layout.

    Improvements:
      - DFS feedback-arc breaking to handle cyclic graphs
      - 20 sweeps (previously 4)
      - simulated annealing to escape local optima
      - dummy nodes for long edges
    """
    #  Handle cyclic graphs 
    clean_succ, _feedback = _break_cycles(node_ids, successors)
    predecessors = _build_predecessors(node_ids, clean_succ)

    #  Topological layering 
    layers = _longest_path_layering(node_ids, clean_succ, predecessors)
    if not layers:
        return None

    #  Insert dummy nodes 
    layers, aug_succ, dummy_nodes = _insert_dummy_nodes(layers, clean_succ)
    aug_preds = _build_predecessors(_all_nodes(layers), aug_succ)

    #  Crossing minimization 
    layer_order = _barycentric_minimize(layers, aug_succ, aug_preds, sweeps=20)
    layer_order = _simulated_annealing_minimize(
        layer_order, aug_succ, aug_preds,
        max_iter=400, initial_temp=1.5,
    )

    #  Remove dummy nodes and generate coordinates 
    return _extract_real_coords(layer_order, dummy_nodes, node_ids)


# ====================================================================== #
#  NetworkX fallback                                                          #
# ====================================================================== #

def _networkx_planar_fallback(
    node_ids: List[str],
    successors: Dict[str, List[str]],
) -> Optional[Dict[str, Tuple[int, int]]]:
    """Use NetworkX planar_layout as the final fallback."""
    if nx is None:
        return None

    G = _build_undirected_nx(node_ids, successors)
    try:
        is_planar, _ = nx.check_planarity(G, counterexample=False)
    except Exception:
        return None
    if not is_planar:
        return None

    try:
        pos = nx.planar_layout(G, scale=1.0)
    except Exception:
        return None

    x_values = {n: float(pos[n][0]) for n in node_ids if n in pos}
    y_values = {n: float(pos[n][1]) for n in node_ids if n in pos}
    if len(x_values) != len(node_ids):
        return None

    col_rank = _rank_values(x_values, reverse=False)
    row_rank = _rank_values(y_values, reverse=True)
    return {
        nid: (row_rank.get(nid, 0), col_rank.get(nid, 0))
        for nid in node_ids
    }


# ====================================================================== #
#  Graph structure utilities                                                              #
# ====================================================================== #

def _build_predecessors(
    node_ids: List[str],
    successors: Dict[str, List[str]],
) -> Dict[str, List[str]]:
    preds: Dict[str, List[str]] = defaultdict(list)
    for u in successors:
        for v in successors[u]:
            preds[v].append(u)
    return dict(preds)


def _build_undirected_nx(
    node_ids: List[str],
    successors: Dict[str, List[str]],
) -> Any:
    G = nx.Graph()
    G.add_nodes_from(node_ids)
    for u in node_ids:
        for v in successors.get(u, []):
            if u != v:
                G.add_edge(u, v)
    return G


def _all_nodes(layers: Dict[int, List[str]]) -> List[str]:
    """Return all nodes across all layers."""
    result: List[str] = []
    for ns in layers.values():
        result.extend(ns)
    return result


def _is_dag(
    node_ids: List[str],
    successors: Dict[str, List[str]],
) -> bool:
    """Detect a DAG via Kahn topological sort."""
    in_deg: Dict[str, int] = {n: 0 for n in node_ids}
    for u in node_ids:
        for v in successors.get(u, []):
            if v in in_deg:
                in_deg[v] += 1

    queue = deque(n for n in node_ids if in_deg[n] == 0)
    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        for v in successors.get(u, []):
            if v in in_deg:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue.append(v)
    return visited == len(node_ids)


def _break_cycles(
    node_ids: List[str],
    successors: Dict[str, List[str]],
) -> Tuple[Dict[str, List[str]], List[Tuple[str, str]]]:
    """Find and break feedback arcs via DFS.

    Returns (acyclic successors, list of removed edges).
    """
    WHITE, GRAY, BLACK = 0, 1, 2
    color: Dict[str, int] = {n: WHITE for n in node_ids}
    feedback_arcs: List[Tuple[str, str]] = []

    def _dfs(u: str) -> None:
        color[u] = GRAY
        for v in successors.get(u, []):
            if v not in color:
                continue
            if color[v] == GRAY:
                feedback_arcs.append((u, v))
            elif color[v] == WHITE:
                _dfs(v)
        color[u] = BLACK

    for n in node_ids:
        if color[n] == WHITE:
            _dfs(n)

    feedback_set = set(feedback_arcs)
    clean: Dict[str, List[str]] = {}
    for u in node_ids:
        clean[u] = [v for v in successors.get(u, []) if (u, v) not in feedback_set]

    return clean, feedback_arcs


# ====================================================================== #
#  Layering                                                                    #
# ====================================================================== #

def _longest_path_layering(
    node_ids: List[str],
    successors: Dict[str, List[str]],
    predecessors: Dict[str, List[str]],
) -> Optional[Dict[int, List[str]]]:
    """Longest-path layering.  Returns {layer_index: [node_ids]}."""

    in_deg: Dict[str, int] = {n: 0 for n in node_ids}
    for u in node_ids:
        for v in successors.get(u, []):
            if v in in_deg:
                in_deg[v] += 1

    queue = deque(n for n in node_ids if in_deg[n] == 0)
    if not queue:
        # All nodes have in-degree -> take the first one
        queue.append(node_ids[0])
        in_deg[node_ids[0]] = 0

    node_layer: Dict[str, int] = {}
    while queue:
        u = queue.popleft()
        pred_layers = [
            node_layer[p] for p in predecessors.get(u, []) if p in node_layer
        ]
        node_layer[u] = (max(pred_layers) + 1) if pred_layers else 0

        for v in successors.get(u, []):
            if v in in_deg:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue.append(v)

    # Unvisited nodes
    for n in node_ids:
        if n not in node_layer:
            node_layer[n] = 0

    layers: Dict[int, List[str]] = defaultdict(list)
    for n, lyr in node_layer.items():
        layers[lyr].append(n)
    return dict(layers)


# ====================================================================== #
#  Dummy nodes                                                                #
# ====================================================================== #

def _insert_dummy_nodes(
    layers: Dict[int, List[str]],
    successors: Dict[str, List[str]],
) -> Tuple[Dict[int, List[str]], Dict[str, List[str]], Set[str]]:
    """Insert dummy nodes for long edges spanning multiple layers.

    Returns (new_layers, new_successors, dummy_node_set).
    """
    node_layer: Dict[str, int] = {}
    for lyr, nodes in layers.items():
        for n in nodes:
            node_layer[n] = lyr

    new_layers: Dict[int, List[str]] = {l: list(ns) for l, ns in layers.items()}
    new_succ: Dict[str, List[str]] = {u: list(vs) for u, vs in successors.items()}
    dummy_nodes: Set[str] = set()
    dummy_counter = 0

    for u in list(successors.keys()):
        for v in list(successors.get(u, [])):
            if u not in node_layer or v not in node_layer:
                continue
            span = node_layer[v] - node_layer[u]
            if span <= 1:
                continue

            # Remove the original edge u->v
            new_succ[u] = [x for x in new_succ.get(u, []) if x != v]

            # Insert the dummy node chain
            prev = u
            for k in range(1, span):
                dummy_id = f"__dummy_{dummy_counter}__"
                dummy_counter += 1
                dummy_nodes.add(dummy_id)

                mid_layer = node_layer[u] + k
                if mid_layer not in new_layers:
                    new_layers[mid_layer] = []
                new_layers[mid_layer].append(dummy_id)
                node_layer[dummy_id] = mid_layer

                new_succ.setdefault(prev, []).append(dummy_id)
                new_succ[dummy_id] = []
                prev = dummy_id

            # Chain tail -> v
            new_succ[prev].append(v)

    return new_layers, new_succ, dummy_nodes


# ====================================================================== #
#  Crossing minimization                                                              #
# ====================================================================== #

def _barycentric_minimize(
    layers: Dict[int, List[str]],
    successors: Dict[str, List[str]],
    predecessors: Dict[str, List[str]],
    sweeps: int = 20,
) -> Dict[int, List[str]]:
    """Minimize crossings with bidirectional barycentric sweeps."""
    layer_order: Dict[int, List[str]] = {l: list(ns) for l, ns in layers.items()}
    sorted_layers = sorted(layer_order.keys())

    if len(sorted_layers) <= 1:
        return layer_order

    best_order = _deep_copy(layer_order)
    best_crossings = _count_crossings(best_order, successors)

    for _sweep in range(sweeps):
        # Downward sweep
        for i in range(1, len(sorted_layers)):
            cur = sorted_layers[i]
            ref = sorted_layers[i - 1]
            layer_order[cur] = _bary_sort(layer_order[cur], layer_order[ref], predecessors)

        # Upward sweep
        for i in range(len(sorted_layers) - 2, -1, -1):
            cur = sorted_layers[i]
            ref = sorted_layers[i + 1]
            layer_order[cur] = _bary_sort_succ(layer_order[cur], layer_order[ref], successors)

        crossings = _count_crossings(layer_order, successors)
        if crossings < best_crossings:
            best_crossings = crossings
            best_order = _deep_copy(layer_order)
        if best_crossings == 0:
            break

    return best_order


def _bary_sort(
    current: List[str],
    reference: List[str],
    predecessors: Dict[str, List[str]],
) -> List[str]:
    """Sort by the barycenter of predecessors in the reference layer."""
    ref_pos = {n: i for i, n in enumerate(reference)}

    def bary(node: str) -> float:
        preds = [p for p in predecessors.get(node, []) if p in ref_pos]
        return sum(ref_pos[p] for p in preds) / len(preds) if preds else float('inf')

    return sorted(current, key=bary)


def _bary_sort_succ(
    current: List[str],
    reference: List[str],
    successors: Dict[str, List[str]],
) -> List[str]:
    """Sort by the barycenter of successors in the reference layer."""
    ref_pos = {n: i for i, n in enumerate(reference)}

    def bary(node: str) -> float:
        succs = [s for s in successors.get(node, []) if s in ref_pos]
        return sum(ref_pos[s] for s in succs) / len(succs) if succs else float('inf')

    return sorted(current, key=bary)


def _simulated_annealing_minimize(
    layer_order: Dict[int, List[str]],
    successors: Dict[str, List[str]],
    predecessors: Dict[str, List[str]],
    max_iter: int = 300,
    initial_temp: float = 1.5,
) -> Dict[int, List[str]]:
    """Simulated annealing to reorder nodes within layers and reduce edge crossings."""
    best_order = _deep_copy(layer_order)
    best_crossings = _count_crossings(best_order, successors)

    if best_crossings == 0:
        return best_order

    current_order = _deep_copy(layer_order)
    current_crossings = best_crossings

    mutable_layers = [
        l for l in sorted(current_order.keys()) if len(current_order[l]) > 1
    ]
    if not mutable_layers:
        return best_order

    rng = random.Random(42)  # deterministic seed for reproducibility

    for iteration in range(max_iter):
        temp = initial_temp * (1.0 - iteration / max_iter)
        if temp <= 0:
            break

        layer_idx = rng.choice(mutable_layers)
        nodes = current_order[layer_idx]
        if len(nodes) < 2:
            continue

        i = rng.randint(0, len(nodes) - 2)
        # Swap adjacent nodes
        nodes[i], nodes[i + 1] = nodes[i + 1], nodes[i]

        new_crossings = _count_crossings(current_order, successors)
        delta = new_crossings - current_crossings

        if delta < 0:
            current_crossings = new_crossings
            if current_crossings < best_crossings:
                best_crossings = current_crossings
                best_order = _deep_copy(current_order)
                if best_crossings == 0:
                    return best_order
        else:
            accept_prob = math.exp(-delta / max(temp, 1e-10))
            if rng.random() < accept_prob:
                current_crossings = new_crossings
            else:
                # Revert
                nodes[i], nodes[i + 1] = nodes[i + 1], nodes[i]

    return best_order


def _count_crossings(
    layer_order: Dict[int, List[str]],
    successors: Dict[str, List[str]],
) -> int:
    """Count total edge crossings between adjacent layers."""
    crossings = 0
    sorted_layers = sorted(layer_order.keys())

    for idx in range(len(sorted_layers) - 1):
        cur_layer = sorted_layers[idx]
        next_layer = sorted_layers[idx + 1]

        cur_nodes = layer_order[cur_layer]
        next_nodes = layer_order[next_layer]

        cur_pos = {n: i for i, n in enumerate(cur_nodes)}
        next_pos = {n: i for i, n in enumerate(next_nodes)}

        edges: List[Tuple[int, int]] = []
        for u in cur_nodes:
            for v in successors.get(u, []):
                if v in next_pos:
                    edges.append((cur_pos[u], next_pos[v]))

        for i in range(len(edges)):
            for j in range(i + 1, len(edges)):
                u1, v1 = edges[i]
                u2, v2 = edges[j]
                if (u1 - u2) * (v1 - v2) < 0:
                    crossings += 1

    return crossings


def _count_real_crossings(
    coords: Dict[str, Tuple[int, int]],
    successors: Dict[str, List[str]],
) -> int:
    """Detect segment crossings among real edges from final coordinates.

    For each pair of directed edges (u1->v1) and (u2->v2), use the vector cross
    product to test segment intersection. Skips pairs sharing endpoints.
    """
    # Collect all real edges
    all_edges: List[Tuple[str, str]] = []
    for u in successors:
        for v in successors.get(u, []):
            if u != v and u in coords and v in coords:
                all_edges.append((u, v))

    crossings = 0
    for i in range(len(all_edges)):
        u1, v1 = all_edges[i]
        for j in range(i + 1, len(all_edges)):
            u2, v2 = all_edges[j]
            # Skip edges sharing endpoints
            if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                continue
            if _segments_cross(coords[u1], coords[v1], coords[u2], coords[v2]):
                crossings += 1

    return crossings


def _segments_cross(
    p1: Tuple[int, int], p2: Tuple[int, int],
    p3: Tuple[int, int], p4: Tuple[int, int],
) -> bool:
    """Whether segments p1-p2 and p3-p4 strictly intersect (no shared endpoints)."""
    def cross(o: Tuple[int, int], a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True

    return False


# ====================================================================== #
#  Coordinate extraction                                                                #
# ====================================================================== #

def _extract_real_coords(
    layer_order: Dict[int, List[str]],
    dummy_nodes: Set[str],
    node_ids: List[str],
) -> Dict[str, Tuple[int, int]]:
    """Remove dummy nodes and export (row, col) coordinates.

    After dummy removal, real-node column indices within each layer are re-compacted.
    """
    # Remove dummy nodes
    clean_layers: Dict[int, List[str]] = {}
    for lyr in sorted(layer_order.keys()):
        real = [n for n in layer_order[lyr] if n not in dummy_nodes]
        if real:
            clean_layers[lyr] = real

    # Renumber layers to consecutive integers
    sorted_keys = sorted(clean_layers.keys())
    renumbered: Dict[int, List[str]] = {
        i: clean_layers[k] for i, k in enumerate(sorted_keys)
    }

    coords: Dict[str, Tuple[int, int]] = {}
    for lyr_idx, nodes in renumbered.items():
        for col, node in enumerate(nodes):
            coords[node] = (lyr_idx, col)

    # Ensure every original node has coordinates
    for nid in node_ids:
        if nid not in coords:
            coords[nid] = (0, 0)

    return coords


# ====================================================================== #
#  Utilities                                                                  #
# ====================================================================== #

def _deep_copy(layers: Dict[int, List[str]]) -> Dict[int, List[str]]:
    return {k: list(v) for k, v in layers.items()}


def _rank_values(
    values: Dict[str, float],
    reverse: bool = False,
) -> Dict[str, int]:
    """Map float values to consecutive integer ranks."""
    if not values:
        return {}
    sorted_items = sorted(values.items(), key=lambda x: x[1], reverse=reverse)
    return {item[0]: rank for rank, item in enumerate(sorted_items)}
