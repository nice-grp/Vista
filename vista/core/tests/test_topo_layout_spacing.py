from __future__ import annotations

from vista.core.layout.topo_layout import tree_layout


def test_same_layer_nodes_are_spread_apart():
    nodes = ["A", "B", "C", "D", "E"]
    edges = [
        {"from": "A", "to": "B", "link": "dir"},
        {"from": "A", "to": "C", "link": "dir"},
        {"from": "A", "to": "D", "link": "dir"},
        {"from": "A", "to": "E", "link": "dir"},
    ]

    layout = tree_layout(nodes, edges, growth_direction="vertical")

    same_layer = ["B", "C", "D", "E"]
    cols = sorted(layout[n][1] for n in same_layer)

    assert len(set(cols)) == len(same_layer)
    min_gap = min(cols[i + 1] - cols[i] for i in range(len(cols) - 1))
    assert min_gap >= 2


def test_planar_embedding_mode_for_planar_graph_or_fallback():
    nodes = ["A", "B", "C", "D"]
    # K4 is planar
    edges = [
        {"from": "A", "to": "B", "link": "dir"},
        {"from": "A", "to": "C", "link": "dir"},
        {"from": "A", "to": "D", "link": "dir"},
        {"from": "B", "to": "C", "link": "dir"},
        {"from": "B", "to": "D", "link": "dir"},
        {"from": "C", "to": "D", "link": "dir"},
    ]

    layout = tree_layout(
        nodes,
        edges,
        prefer_forest_no_crossing=False,
        prefer_planar_embedding=True,
        growth_direction="vertical",
    )

    assert len(layout) == 4
    rows = {layout[n][0] for n in nodes}
    assert len(rows) >= 2


def test_planar_embedding_mode_handles_non_planar_graph():
    left = ["L1", "L2", "L3"]
    right = ["R1", "R2", "R3"]
    nodes = left + right
    edges = []
    for l in left:
        for r in right:
            edges.append({"from": l, "to": r, "link": "dir"})  # K3,3 non-planar

    layout = tree_layout(
        nodes,
        edges,
        prefer_forest_no_crossing=False,
        prefer_planar_embedding=True,
    )

    assert len(layout) == len(nodes)


def test_tree_layout_growth_direction_horizontal_default_chain():
    nodes = ["A", "B", "C"]
    edges = [
        {"from": "A", "to": "B", "link": "dir"},
        {"from": "B", "to": "C", "link": "dir"},
    ]

    layout = tree_layout(nodes, edges)

    assert layout["A"][1] < layout["B"][1] < layout["C"][1]


def test_tree_layout_growth_direction_horizontal_chain():
    nodes = ["A", "B", "C"]
    edges = [
        {"from": "A", "to": "B", "link": "dir"},
        {"from": "B", "to": "C", "link": "dir"},
    ]

    layout = tree_layout(nodes, edges, growth_direction="horizontal")

    assert layout["A"][1] < layout["B"][1] < layout["C"][1]


def test_tree_layout_growth_direction_vertical_chain():
    nodes = ["A", "B", "C"]
    edges = [
        {"from": "A", "to": "B", "link": "dir"},
        {"from": "B", "to": "C", "link": "dir"},
    ]

    layout = tree_layout(nodes, edges, growth_direction="vertical")

    assert layout["A"][0] < layout["B"][0] < layout["C"][0]
