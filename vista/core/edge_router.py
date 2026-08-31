"""Edge routing using curved polylines with obstacle-aware detours.

This module routes edges as curved polylines. It keeps deterministic
port assignment and computes lightweight control points so connectors can
detour around node rectangles instead of piercing through them.

Routing strategy depends on graph classification:
  - **Sparse acyclic graphs** (DAG with edges ≤ n²/8): port positions are
    ordered by spatial position to prevent edge crossings.
    - **Dense graphs** (edges > n²/8) or **cyclic graphs**: even port
        distribution with lightweight bend routing.

API:
- route_edges(ir, layout, params) -> dict with routing statistics. Edges in
    ``ir`` are updated in-place with ``exitX/Y`` and ``entryX/Y`` fields plus
    bend ``points`` waypoints for DrawIO.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple


#  Utility helpers (kept for backward compat) 

def _rect_inflate(
    rect: Tuple[float, float, float, float], pad: float,
) -> Tuple[float, float, float, float]:
    x, y, w, h = rect
    return (x - pad, y - pad, w + 2 * pad, h + 2 * pad)


#  Side / port helpers 

def _determine_side(
    rect: Tuple[float, float, float, float],
    target_rect: Tuple[float, float, float, float],
) -> str:
    """Determine which side of *rect* faces *target_rect*."""
    sx, sy, sw, sh = rect
    tx, ty, tw, th = target_rect
    dx = (tx + tw / 2.0) - (sx + sw / 2.0)
    dy = (ty + th / 2.0) - (sy + sh / 2.0)
    if abs(dy) > abs(dx):
        return "bottom" if dy > 0 else "top"
    return "right" if dx > 0 else "left"


def _determine_side_dag(
    rect: Tuple[float, float, float, float],
    target_rect: Tuple[float, float, float, float],
) -> str:
    """DAG-aware side selection: strongly prefer bottom/top for vertical flow.

    In a top-to-bottom DAG, edges should consistently exit from the bottom
    of the source node and enter from the top of the target node.  Only use
    left/right when nodes are on nearly the same Y level (within half the
    average node height).
    """
    sx, sy, sw, sh = rect
    tx, ty, tw, th = target_rect
    src_cy = sy + sh / 2.0
    tgt_cy = ty + th / 2.0
    dy = tgt_cy - src_cy
    # Threshold: if vertical distance exceeds half the average height,
    # treat it as different layers and prefer bottom/top connections.
    avg_h = (sh + th) / 2.0
    y_threshold = avg_h * 0.5
    if abs(dy) > y_threshold:
        return "bottom" if dy > 0 else "top"
    # Same horizontal level: use left/right
    dx = (tx + tw / 2.0) - (sx + sw / 2.0)
    if abs(dx) < 1e-3:
        return "bottom" if dy >= 0 else "top"
    return "right" if dx > 0 else "left"


def _relative_port(side: str, fraction: float) -> Tuple[float, float]:
    """Return (relX, relY) in [0,1]×[0,1] for a DrawIO entryX/exitX style."""
    if side == "top":
        return (fraction, 0.0)
    if side == "bottom":
        return (fraction, 1.0)
    if side == "left":
        return (0.0, fraction)
    return (1.0, fraction)  # right


def _assign_port_fractions(
    indices: List[int],
    min_offset: float,
    max_offset: float,
) -> Dict[int, float]:
    """Evenly distribute port fractions among *indices*."""
    if not indices:
        return {}
    ordered = sorted(indices)
    total = len(ordered)
    if total == 1:
        return {ordered[0]: 0.5}
    span = max(0.0, max_offset - min_offset)
    if total == 2:
        return {
            ordered[0]: min_offset + span * 0.33,
            ordered[1]: min_offset + span * 0.67,
        }
    step = span / float(total - 1)
    return {
        edge_idx: (min_offset + step * rank)
        for rank, edge_idx in enumerate(ordered)
    }


#  Segment intersection 

def _segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    p4: Tuple[float, float],
    eps: float = 1e-6,
) -> bool:
    """Return True if segment (p1-p2) intersects segment (p3-p4)."""

    def orient(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a, b, c) -> bool:
        return (
            min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps
        )

    o1 = orient(p1, p2, p3)
    o2 = orient(p1, p2, p4)
    o3 = orient(p3, p4, p1)
    o4 = orient(p3, p4, p2)

    if abs(o1) <= eps and on_segment(p1, p2, p3):
        return True
    if abs(o2) <= eps and on_segment(p1, p2, p4):
        return True
    if abs(o3) <= eps and on_segment(p3, p4, p1):
        return True
    if abs(o4) <= eps and on_segment(p3, p4, p2):
        return True

    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


#  Graph classification 

def _is_dag(edges: List[Dict[str, Any]], node_ids: set) -> bool:
    """Return ``True`` if the directed graph defined by *edges* is acyclic."""
    adj: Dict[str, List[str]] = {n: [] for n in node_ids}
    seen_pairs: set = set()
    for edge in edges:
        src = str(edge.get("from", "")).strip()
        dst = str(edge.get("to", "")).strip()
        link = str(edge.get("link", "dir")).lower()
        if link != "dir" or src not in node_ids or dst not in node_ids or src == dst:
            continue
        if (src, dst) in seen_pairs:
            continue
        seen_pairs.add((src, dst))
        adj.setdefault(src, []).append(dst)

    WHITE, GRAY, BLACK = 0, 1, 2
    color: Dict[str, int] = {n: WHITE for n in node_ids}

    for start in node_ids:
        if color[start] != WHITE:
            continue
        stack: List[Tuple[str, int]] = [(start, 0)]
        color[start] = GRAY
        while stack:
            u, idx = stack[-1]
            children = adj.get(u, [])
            if idx < len(children):
                stack[-1] = (u, idx + 1)
                v = children[idx]
                if color[v] == GRAY:
                    return False  # cycle found
                elif color[v] == WHITE:
                    color[v] = GRAY
                    stack.append((v, 0))
            else:
                color[u] = BLACK
                stack.pop()
    return True


#  Line-segment helper 

def _edge_line_segment(
    edge: Dict[str, Any],
    all_rects: Dict[str, Tuple[float, float, float, float]],
) -> Tuple[Tuple[float, float], Tuple[float, float]] | None:
    """Return the straight-line segment ``((sx,sy),(dx,dy))`` for *edge*."""
    src_id = edge.get("from")
    dst_id = edge.get("to")
    if not src_id or not dst_id or src_id not in all_rects or dst_id not in all_rects:
        return None
    sr = all_rects[src_id]
    dr = all_rects[dst_id]
    sx = sr[0] + sr[2] * edge.get("exitX", 0.5)
    sy = sr[1] + sr[3] * edge.get("exitY", 0.5)
    dx = dr[0] + dr[2] * edge.get("entryX", 0.5)
    dy = dr[1] + dr[3] * edge.get("entryY", 0.5)
    return ((sx, sy), (dx, dy))


def _edge_endpoints(
    edge: Dict[str, Any],
    all_rects: Dict[str, Tuple[float, float, float, float]],
) -> Tuple[float, float, float, float] | None:
    seg = _edge_line_segment(edge, all_rects)
    if seg is None:
        return None
    return seg[0][0], seg[0][1], seg[1][0], seg[1][1]


def _point_in_rect(
    x: float,
    y: float,
    rect: Tuple[float, float, float, float],
    eps: float = 1e-6,
) -> bool:
    rx, ry, rw, rh = rect
    return (rx + eps) < x < (rx + rw - eps) and (ry + eps) < y < (ry + rh - eps)


def _axis_segment_hits_rect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    rect: Tuple[float, float, float, float],
) -> bool:
    x1, y1 = p1
    x2, y2 = p2
    rx, ry, rw, rh = rect
    left = rx
    right = rx + rw
    top = ry
    bottom = ry + rh

    if abs(x1 - x2) <= 1e-6:
        x = x1
        if x <= left or x >= right:
            return False
        y_min, y_max = sorted((y1, y2))
        return not (y_max <= top or y_min >= bottom)

    if abs(y1 - y2) <= 1e-6:
        y = y1
        if y <= top or y >= bottom:
            return False
        x_min, x_max = sorted((x1, x2))
        return not (x_max <= left or x_min >= right)

    return _segments_intersect((x1, y1), (x2, y2), (left, top), (right, top)) or _segments_intersect((x1, y1), (x2, y2), (right, top), (right, bottom)) or _segments_intersect((x1, y1), (x2, y2), (right, bottom), (left, bottom)) or _segments_intersect((x1, y1), (x2, y2), (left, bottom), (left, top))


def _segment_hits_rects(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    obstacles: List[Tuple[float, float, float, float]],
) -> bool:
    for rect in obstacles:
        if _point_in_rect(p1[0], p1[1], rect) or _point_in_rect(p2[0], p2[1], rect):
            return True
        if _axis_segment_hits_rect(p1, p2, rect):
            return True
    return False


def _build_curved_path(
    edge: Dict[str, Any],
    all_rects: Dict[str, Tuple[float, float, float, float]],
    node_rects: Dict[str, Tuple[float, float, float, float]],
    clearance: float,
    curve_offset: float,
    min_curve_offset: float,
) -> List[Dict[str, float]] | None:
    endpoints = _edge_endpoints(edge, all_rects)
    if endpoints is None:
        return None

    src_id = edge.get("from")
    dst_id = edge.get("to")
    if not src_id or not dst_id or src_id == dst_id:
        return None

    sx, sy, dx, dy = endpoints
    vx = dx - sx
    vy = dy - sy
    length = (vx * vx + vy * vy) ** 0.5
    if length <= 1e-6:
        return None

    # Perpendicular unit vector
    px = -vy / length
    py = vx / length
    mid_x = (sx + dx) / 2.0
    mid_y = (sy + dy) / 2.0

    obstacles: List[Tuple[float, float, float, float]] = []
    for nid, rect in node_rects.items():
        if nid == src_id or nid == dst_id:
            continue
        obstacles.append(_rect_inflate(rect, clearance))

    base_offset = curve_offset if abs(curve_offset) > 1e-3 else min_curve_offset
    offsets = [base_offset, -base_offset]
    for mult in (1.2, 2.0, 3.0):
        step = clearance * mult
        offsets.append(base_offset + step)
        offsets.append(-(base_offset + step))

    for offset in offsets:
        cx = mid_x + px * offset
        cy = mid_y + py * offset
        if not _segment_hits_rects((sx, sy), (cx, cy), obstacles) and not _segment_hits_rects((cx, cy), (dx, dy), obstacles):
            return [{"x": round(cx, 2), "y": round(cy, 2)}]

    cx = mid_x + px * base_offset
    cy = mid_y + py * base_offset
    return [{"x": round(cx, 2), "y": round(cy, 2)}]


#  Shared edge-endpoint position helpers 

def _target_pos(
    idx: int,
    edges: List[Dict[str, Any]],
    all_rects: Dict[str, Tuple[float, float, float, float]],
    side: str,
) -> float:
    """Return the sort coordinate of the target node of *edges[idx]*."""
    dst_id = edges[idx].get("to")
    if dst_id not in all_rects:
        return 0.0
    r = all_rects[dst_id]
    if side in ("top", "bottom"):
        return r[0] + r[2] / 2.0  # x-centre
    return r[1] + r[3] / 2.0  # y-centre


def _source_pos(
    idx: int,
    edges: List[Dict[str, Any]],
    all_rects: Dict[str, Tuple[float, float, float, float]],
    side: str,
) -> float:
    """Return the sort coordinate of the source node of *edges[idx]*."""
    src_id = edges[idx].get("from")
    if src_id not in all_rects:
        return 0.0
    r = all_rects[src_id]
    if side in ("top", "bottom"):
        return r[0] + r[2] / 2.0
    return r[1] + r[3] / 2.0


#  Port-assignment strategies 

def _angular_port_assignment(
    edges: List[Dict[str, Any]],
    all_rects: Dict[str, Tuple[float, float, float, float]],
    src_groups: Dict[Tuple[str, str], List[int]],
    dst_groups: Dict[Tuple[str, str], List[int]],
    port_min: float,
    port_max: float,
) -> None:
    """Assign port fractions by spatial ordering to minimise crossings.

    For edges exiting the same side of a node the exit fractions are
    ordered by the position of their *target* nodes, and entry fractions
    by the position of their *source* nodes.  This naturally prevents
    crossings between edges that share a common node.
    """
    #  Source groups: order exit ports by target position 
    for (node_id, side), indices in src_groups.items():
        if not indices:
            continue
        if len(indices) == 1:
            idx = indices[0]
            rel = _relative_port(side, 0.5)
            edges[idx]["exitX"] = round(rel[0], 4)
            edges[idx]["exitY"] = round(rel[1], 4)
            continue

        sorted_indices = sorted(
            indices, key=lambda idx: _target_pos(idx, edges, all_rects, side)
        )
        fracs = _assign_port_fractions(sorted_indices, port_min, port_max)
        for idx, frac in fracs.items():
            rel = _relative_port(side, frac)
            edges[idx]["exitX"] = round(rel[0], 4)
            edges[idx]["exitY"] = round(rel[1], 4)

    #  Destination groups: order entry ports by source position 
    for (node_id, side), indices in dst_groups.items():
        if not indices:
            continue
        if len(indices) == 1:
            idx = indices[0]
            rel = _relative_port(side, 0.5)
            edges[idx]["entryX"] = round(rel[0], 4)
            edges[idx]["entryY"] = round(rel[1], 4)
            continue

        sorted_indices = sorted(
            indices, key=lambda idx: _source_pos(idx, edges, all_rects, side)
        )
        fracs = _assign_port_fractions(sorted_indices, port_min, port_max)
        for idx, frac in fracs.items():
            rel = _relative_port(side, frac)
            edges[idx]["entryX"] = round(rel[0], 4)
            edges[idx]["entryY"] = round(rel[1], 4)


def _simple_port_assignment(
    edges: List[Dict[str, Any]],
    src_groups: Dict[Tuple[str, str], List[int]],
    dst_groups: Dict[Tuple[str, str], List[int]],
    port_min: float,
    port_max: float,
) -> None:
    """Assign port fractions with even distribution (dense / cyclic)."""
    for (_, side), indices in src_groups.items():
        fracs = _assign_port_fractions(indices, port_min, port_max)
        for idx, frac in fracs.items():
            rel = _relative_port(side, frac)
            edges[idx]["exitX"] = round(rel[0], 4)
            edges[idx]["exitY"] = round(rel[1], 4)

    for (_, side), indices in dst_groups.items():
        fracs = _assign_port_fractions(indices, port_min, port_max)
        for idx, frac in fracs.items():
            rel = _relative_port(side, frac)
            edges[idx]["entryX"] = round(rel[0], 4)
            edges[idx]["entryY"] = round(rel[1], 4)


#  Crossing resolution for sparse DAGs 

def _fix_remaining_crossings(
    edges: List[Dict[str, Any]],
    all_rects: Dict[str, Tuple[float, float, float, float]],
    edge_meta: List[Dict[str, Any] | None],
) -> int:
    """Try to eliminate edge crossings by swapping port fractions.

    For each crossing pair of edges:
      - Same source node (and same exit side) -> swap exit port fractions
      - Same target node (and same entry side) -> swap entry port fractions

    Returns the number of crossings fixed.
    """
    fixed = 0
    max_passes = 5

    for _ in range(max_passes):
        any_fixed = False
        segments = [_edge_line_segment(e, all_rects) for e in edges]

        for i in range(len(edges)):
            if segments[i] is None:
                continue
            for j in range(i + 1, len(edges)):
                if segments[j] is None:
                    continue
                si, sj = segments[i], segments[j]
                if not _segments_intersect(si[0], si[1], sj[0], sj[1]):
                    continue

                ei, ej = edges[i], edges[j]
                meta_i = edge_meta[i] if i < len(edge_meta) else None
                meta_j = edge_meta[j] if j < len(edge_meta) else None

                #  Same source -> swap exit ports 
                if ei.get("from") == ej.get("from"):
                    # Side check: when the two edges exit on different sides,
                    # swapping would move ports to the wrong side; skip
                    if not (
                        meta_i
                        and meta_j
                        and meta_i.get("src_side") == meta_j.get("src_side")
                    ):
                        continue
                    ei["exitX"], ej["exitX"] = ej["exitX"], ei["exitX"]
                    ei["exitY"], ej["exitY"] = ej["exitY"], ei["exitY"]
                    new_si = _edge_line_segment(ei, all_rects)
                    new_sj = _edge_line_segment(ej, all_rects)
                    if (
                        new_si
                        and new_sj
                        and not _segments_intersect(
                            new_si[0], new_si[1], new_sj[0], new_sj[1]
                        )
                    ):
                        segments[i], segments[j] = new_si, new_sj
                        fixed += 1
                        any_fixed = True
                    else:
                        # revert
                        ei["exitX"], ej["exitX"] = ej["exitX"], ei["exitX"]
                        ei["exitY"], ej["exitY"] = ej["exitY"], ei["exitY"]

                #  Same target -> swap entry ports 
                elif ei.get("to") == ej.get("to"):
                    # Side check: when the two edges enter on different sides, skip the swap
                    if not (
                        meta_i
                        and meta_j
                        and meta_i.get("dst_side") == meta_j.get("dst_side")
                    ):
                        continue
                    ei["entryX"], ej["entryX"] = ej["entryX"], ei["entryX"]
                    ei["entryY"], ej["entryY"] = ej["entryY"], ei["entryY"]
                    new_si = _edge_line_segment(ei, all_rects)
                    new_sj = _edge_line_segment(ej, all_rects)
                    if (
                        new_si
                        and new_sj
                        and not _segments_intersect(
                            new_si[0], new_si[1], new_sj[0], new_sj[1]
                        )
                    ):
                        segments[i], segments[j] = new_si, new_sj
                        fixed += 1
                        any_fixed = True
                    else:
                        ei["entryX"], ej["entryX"] = ej["entryX"], ei["entryX"]
                        ei["entryY"], ej["entryY"] = ej["entryY"], ei["entryY"]

        if not any_fixed:
            break

    return fixed


#  Main entry point 

def route_edges(
    ir: Dict[str, Any],
    layout: Dict[str, Any],
    params: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Route edges using curved polylines.

    Graph classification determines the strategy:

    * **Sparse acyclic** (DAG with edges ≤ n²/8): port positions are
      ordered by spatial position to prevent edge crossings.
    * **Dense** (edges > n²/8) or **cyclic**: straight lines with even
      port distribution; crossings allowed, bends minimised.

    Updates each edge in *ir* in-place with ``exitX/Y`` and ``entryX/Y``
    relative port coordinates and obstacle-aware curved control points.

    Returns a statistics dict.
    """
    params = params or {}

    port_min_offset = float(params.get("port_min_offset", 0.18))
    port_max_offset = float(params.get("port_max_offset", 0.82))
    route_clearance = float(params.get("route_clearance", params.get("clearance", 16.0)))

    node_layout = layout.get("nodes", {})
    container_layout = layout.get("containers", {})
    edges = ir.get("edges", [])
    nodes = ir.get("nodes", [])

    if not edges:
        return {"routed": 0, "failed": 0, "graph_type": "empty"}

    #  Build rect map 
    all_rects: Dict[str, Tuple[float, float, float, float]] = {}
    for cid, geom in container_layout.items():
        all_rects[cid] = (
            float(geom["x"]),
            float(geom["y"]),
            float(geom["width"]),
            float(geom["height"]),
        )
    for nid, geom in node_layout.items():
        all_rects[nid] = (
            float(geom["x"]),
            float(geom["y"]),
            float(geom["width"]),
            float(geom["height"]),
        )
    node_rects: Dict[str, Tuple[float, float, float, float]] = {
        nid: all_rects[nid] for nid in node_layout.keys()
    }

    #  Classify graph 
    node_id_set = set(n["id"] for n in nodes)
    n_nodes = len(node_id_set)
    n_edges = len(edges)
    # For n_nodes < 4, n^2/8 < 2, so any single edge would be misjudged as dense
    # and the DAG no-crossing path would never run; treat small graphs as sparse
    is_dense = n_edges > (n_nodes * n_nodes) / 8.0 if n_nodes >= 4 else False
    is_dag = _is_dag(edges, node_id_set)
    no_crossing_required = is_dag and not is_dense

    crossing_policy = str(params.get("crossing_policy", "") or "").strip().lower()
    if crossing_policy in {"avoid", "no", "false", "disallow", "forbid", "no_cross", "no_crossing"}:
        no_crossing_required = True
    elif crossing_policy in {"allow", "yes", "true", "cross", "crossing"}:
        no_crossing_required = False
    graph_type = (
        "sparse_dag"
        if no_crossing_required
        else ("dense" if is_dense else "cyclic")
    )

    #  Phase 1: determine exit / entry sides 
    edge_meta: List[Dict[str, Any] | None] = []
    src_groups: Dict[Tuple[str, str], List[int]] = {}
    dst_groups: Dict[Tuple[str, str], List[int]] = {}

    # Choose side-determination function based on graph type
    _side_fn = _determine_side_dag if no_crossing_required else _determine_side

    for idx, edge in enumerate(edges):
        src_id = edge.get("from")
        dst_id = edge.get("to")
        if (
            not src_id
            or not dst_id
            or src_id not in all_rects
            or dst_id not in all_rects
        ):
            edge_meta.append(None)
            continue
        src_side = _side_fn(all_rects[src_id], all_rects[dst_id])
        dst_side = _side_fn(all_rects[dst_id], all_rects[src_id])
        edge_meta.append({"src_side": src_side, "dst_side": dst_side})
        src_groups.setdefault((src_id, src_side), []).append(idx)
        dst_groups.setdefault((dst_id, dst_side), []).append(idx)

    #  Phase 2: assign port fractions 
    if no_crossing_required:
        _angular_port_assignment(
            edges,
            all_rects,
            src_groups,
            dst_groups,
            port_min_offset,
            port_max_offset,
        )
    else:
        _simple_port_assignment(
            edges,
            src_groups,
            dst_groups,
            port_min_offset,
            port_max_offset,
        )

    #  Phase 2.5: assign curve offsets to reduce overlaps 
    curve_offset_step = float(
        params.get("curve_offset_step", max(12.0, route_clearance * 0.6))
    )
    curve_offset_min = float(
        params.get("curve_offset_min", max(8.0, route_clearance * 0.4))
    )
    curve_offsets: Dict[int, float] = {}

    for (node_id, side), indices in src_groups.items():
        if len(indices) <= 1:
            continue
        sorted_indices = sorted(
            indices, key=lambda idx: _target_pos(idx, edges, all_rects, side)
        )
        center = (len(sorted_indices) - 1) / 2.0
        for rank, idx in enumerate(sorted_indices):
            curve_offsets[idx] = (rank - center) * curve_offset_step

    for (node_id, side), indices in dst_groups.items():
        if len(indices) <= 1:
            continue
        sorted_indices = sorted(
            indices, key=lambda idx: _source_pos(idx, edges, all_rects, side)
        )
        center = (len(sorted_indices) - 1) / 2.0
        for rank, idx in enumerate(sorted_indices):
            if idx in curve_offsets:
                continue
            curve_offsets[idx] = (rank - center) * curve_offset_step

    for idx in range(len(edges)):
        if idx not in curve_offsets:
            curve_offsets[idx] = curve_offset_min if (idx % 2 == 0) else -curve_offset_min

    #  Phase 3: finalise edge attributes 
    stats: Dict[str, Any] = {
        "routed": 0,
        "failed": 0,
        "graph_type": graph_type,
    }

    for edge_idx, edge in enumerate(edges):
        meta = edge_meta[edge_idx]
        if meta is None:
            stats["failed"] += 1
            continue

        # Build curved control points with obstacle-aware detours.
        curve_offset = curve_offsets.get(edge_idx, curve_offset_min)
        points = _build_curved_path(
            edge,
            all_rects,
            node_rects,
            route_clearance,
            curve_offset,
            curve_offset_min,
        )
        if points:
            edge["points"] = points
        else:
            edge.pop("points", None)
        edge["curved"] = 1

        # Removed: crossing edges are no longer auto-assigned distinct colors

        stats["routed"] += 1

    #  Phase 4: for sparse DAGs, resolve remaining crossings 
    if no_crossing_required:
        crossings_fixed = _fix_remaining_crossings(edges, all_rects, edge_meta)
        stats["crossings_fixed"] = crossings_fixed

    return stats
