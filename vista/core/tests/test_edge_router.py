from __future__ import annotations

from vista.core.edge_router import route_edges, _rect_inflate


def test_simple_two_nodes_routing():
    ir = {
        "nodes": [
            {"id": "n1"},
            {"id": "n2"},
        ],
        "edges": [{"from": "n1", "to": "n2"}],
    }
    layout = {
        "nodes": {
            "n1": {"x": 100.0, "y": 100.0, "width": 80.0, "height": 40.0},
            "n2": {"x": 300.0, "y": 120.0, "width": 80.0, "height": 40.0},
        },
        "width": 600.0,
        "height": 400.0,
    }
    params = {"clearance": 12}
    stats = route_edges(ir, layout, params)
    assert stats["routed"] + stats["failed"] == 1
    edge = ir["edges"][0]
    # Routing sets explicit source/target ports
    assert "exitX" in edge and "exitY" in edge
    assert "entryX" in edge and "entryY" in edge
    # Curved routing should generate control points (single control point)
    assert "points" in edge
    assert isinstance(edge["points"], list)
    assert len(edge["points"]) >= 1
