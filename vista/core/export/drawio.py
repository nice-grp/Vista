"""DrawIO export module

Converts the intermediate representation (IR) into DrawIO XML format, supporting:
- Containers and swimlanes
- Nodes and connections
- Colors and styles
- Text layout
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Any

from vista.core.style.apply import resolve_fill, style_for_container, style_for_node, style_for_swimlane_bg, build_edge_style
from vista.util.text import estimate_text_box


def build_drawio_xml(
    ir: dict[str, Any],
    layout_data: dict[str, Any],
    style_cfg: dict[str, Any],
) -> str:
    # Build the DrawIO XML file content
    # Generate the complete diagram XML from the IR and layout data
    layout = layout_data.get("layout", {})
    nodes_geom = layout.get("nodes", {})
    containers_geom = layout.get("containers", {})
    parents = layout.get("parents", {})
    label_map = layout_data.get("labels", {})
    font_map = layout_data.get("fonts", {})

    nodes = {n["id"]: n for n in ir.get("nodes", [])}
    containers = {c["id"]: c for c in ir.get("containers", [])}

    node_id_map = {node_id: f"n_{node_id}" for node_id in nodes}
    container_id_map = {cid: f"c_{cid}" for cid in containers}

    root_container = containers.get("0")
    root_children = list((root_container or {}).get("children") or [])
    root_order = {cid: idx for idx, cid in enumerate(root_children)}

    def parent_container_id(item_id: str) -> str | None:
        if item_id in nodes:
            return nodes[item_id].get("container_id")
        return parents.get(item_id)

    def is_visible_container(container_id: str | None) -> bool:
        if not container_id:
            return False
        if container_id == "0":
            return False
        container = containers.get(container_id)
        if not container:
            return False
        return container.get("container_kind") != "root"

    def absolute_xy(item_id: str, geom: dict[str, float]) -> tuple[float, float]:
        parent_id = parent_container_id(item_id)
        if is_visible_container(parent_id):
            parent_geom = containers_geom.get(parent_id)
            if parent_geom:
                return geom["x"] - parent_geom["x"], geom["y"] - parent_geom["y"]
        return geom["x"], geom["y"] + global_title_offset

    def root_group_index(item_id: str) -> int:
        current = item_id
        if current in nodes:
            current = nodes[current].get("container_id")
        while current and current in containers and current != "0":
            parent_id = parents.get(current)
            if parent_id == "0" or not parent_id:
                break
            current = parent_id
        if current in root_order:
            return root_order[current]
        return 0

    def depth_in_group(item_id: str) -> int:
        depth = 1
        current = item_id
        if current in nodes:
            current = nodes[current].get("container_id")
            depth += 1
        while current and current in containers:
            parent_id = parents.get(current)
            if not parent_id or parent_id == "0":
                break
            depth += 1
            current = parent_id
        return depth

    swimlane_start_map = layout_data.get("swimlane_start", {})
    layout_params = layout_data.get("params", {})
    line_height_ratio = float(layout_params.get("line_height_ratio", 1.2))
    wrap_limit = layout_params.get("label_wrap_limit", layout_params.get("label_soft_limit", 28))
    wrap_limit = float(wrap_limit) if wrap_limit else None
    title_wrap = bool(layout_params.get("title_wrap", False))
    title_wrap_limit = layout_params.get("title_wrap_limit", wrap_limit)
    title_wrap_limit = float(title_wrap_limit) if title_wrap_limit else None
    diagram_title = str(ir.get("title") or "").strip()
    show_title = bool(diagram_title and diagram_title.lower() != "diagram")
    title_font_base = float(layout_params.get("font_size_title", 18))
    title_font_size = max(title_font_base, float(layout_params.get("font_size_base", 12)) + 12, 26.0)
    title_limit = title_wrap_limit if title_wrap else None
    title_text_w, title_text_h = estimate_text_box(diagram_title, title_font_size, 0.0, 0.0, line_height_ratio, title_limit)
    title_padding = float(layout_params.get("title_padding", 16))
    global_title_offset = (title_text_h + title_padding) if show_title else 0.0

    def swimlane_start_size(container_id: str, fallback: float) -> float:
        if container_id in swimlane_start_map:
            return float(swimlane_start_map[container_id])
        label = label_map.get(container_id, "")
        if not label:
            return fallback
        font_size = float(font_map.get(container_id, fallback))
        kind = str(containers.get(container_id, {}).get("container_kind") or "").lower()
        
        # Compute the actual size of the title text
        title_limit = title_wrap_limit if title_wrap else None
        text_w, text_h = estimate_text_box(label, font_size, 0.0, 0.0, line_height_ratio, title_limit)

        # DrawIO naming convention: swimlane_h has the title on top, swimlane_v on the left
        if kind == "swimlane_h":
            # Horizontal swimlane: title on top, needs enough height
            base = max(fallback, text_h + 20, font_size * 2.4)
        elif kind == "swimlane_v":
            # Vertical swimlane: title on the left, needs enough width
            base = max(fallback, text_w + 20, font_size * 2.4)
        else:
            base = max(fallback, font_size * 2.4)
            
        if kind in {"swimlane_h", "swimlane_v"}:
            return base
        return fallback

    # Dynamically size the canvas to fit the generated content
    # Get the layout width and height
    layout_width = float(layout_data.get("width", 800))
    layout_height = float(layout_data.get("height", 600)) + global_title_offset

    # Add margins (read from params or use defaults)
    margin = float(layout_params.get("margin", 60))

    # Compute the actual required canvas size
    # Keep a reasonable canvas ratio to avoid over-stretching that breaks centering
    canvas_width = int(layout_width + margin * 2)
    canvas_height = int(layout_height + margin * 2)

    # Leave a small extra buffer (~10%) so elements do not hug the edges
    padding_extra = 40
    canvas_width += padding_extra
    canvas_height += padding_extra

    # Make canvas dimensions multiples of 10 (DrawIO grid alignment)
    canvas_width = ((canvas_width + 9) // 10) * 10
    canvas_height = ((canvas_height + 9) // 10) * 10

    # Default view size (dx/dy)
    view_width = min(1200, canvas_width)
    view_height = min(900, canvas_height)
    
    mxfile = ET.Element(
        "mxfile",
        {
            "host": "app.diagrams.net",
            "modified": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "agent": "vista",
            "version": "20.1.0",
        },
    )
    diagram_el = ET.SubElement(mxfile, "diagram", {"name": "Page-1"})
    model = ET.SubElement(
        diagram_el,
        "mxGraphModel",
        {
            "dx": str(int(view_width)),
            "dy": str(int(view_height)),
            "grid": "1",
            "gridSize": "10",
            "guides": "1",
            "tooltips": "1",
            "connect": "1",
            "arrows": "1",
            "fold": "1",
            "page": "1",
            "pageScale": "1",
            "pageWidth": str(int(canvas_width)),
            "pageHeight": str(int(canvas_height)),
            "math": "0",
            "shadow": "0",
        },
    )
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})

    if show_title:
        # Compute the horizontal centering of the title
        # Set the title width to layout_width so it stays center-aligned with the content
        title_x = margin
        title_y = max(10.0, margin * 0.4)
        title_display_width = layout_width
        title_cell = ET.SubElement(
            root,
            "mxCell",
            {
                "id": "diagram_title",
                "value": diagram_title,
                "style": f"text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;fontSize={int(title_font_size)};fontStyle=1;fillColor=none;strokeColor=none;fontColor=#0F172A",
                "vertex": "1",
                "parent": "1",
            },
        )
        ET.SubElement(
            title_cell,
            "mxGeometry",
            {
                "x": str(title_x),
                "y": str(title_y),
                "width": str(title_display_width),
                "height": str(title_text_h),
                "as": "geometry",
            },
        )

    # Containers: outer to inner
    def container_depth(container_id: str) -> int:
        depth = 0
        current = container_id
        while current and current in parents:
            parent_id = parents.get(current)
            if not parent_id or parent_id == "0":
                break
            depth += 1
            current = parent_id
        return depth

    ordered_containers = sorted(
        [cid for cid in containers_geom.keys() if is_visible_container(cid)],
        key=container_depth,
    )

    def container_title_height(container_id: str) -> float:
        label = label_map.get(container_id, "")
        if not label or label == "__root__":
            return 0.0
        font_size = float(font_map.get(container_id, layout_params.get("font_size_group", 14)))
        title_limit = title_wrap_limit if title_wrap else None
        _, text_h = estimate_text_box(label, font_size, 0.0, 0.0, line_height_ratio, title_limit)
        return float(text_h)

    for cid in ordered_containers:
        container = containers[cid]
        geom = containers_geom.get(cid)
        if not geom:
            continue
        x, y = absolute_xy(cid, geom)
        kind = (container.get("container_kind") or "").lower()
        is_swimlane = kind.startswith("swimlane")
        if kind == "swimlane_h":
            horizontal = True
        elif kind == "swimlane_v":
            horizontal = False
        else:
            horizontal = kind.endswith("_h")
        root_idx = root_group_index(cid)
        depth = depth_in_group(cid)
        fill = resolve_fill(root_idx, depth)
        font_size = font_map.get(cid, 14)
        start_size = swimlane_start_size(cid, float(style_cfg.get("swimlane_start_size", 28)))

        parent_id = parent_container_id(cid)
        parent_val = container_id_map.get(parent_id, "1") if is_visible_container(parent_id) else "1"
        export_id = container_id_map.get(cid, cid)
        title_space = 0.0
        if not is_swimlane:
            title_space = max(4.0, float(layout_params.get("title_padding", 16)) * 0.5)

        cell = ET.SubElement(
            root,
            "mxCell",
            {
                "id": export_id,
                "value": "" if is_swimlane else label_map.get(cid, container.get("label", "")),
                "style": style_for_container(
                    font_size,
                    is_swimlane,
                    horizontal,
                    start_size,
                    wrap=title_wrap,
                    title_align_top=True,
                    title_spacing=title_space,
                ),
                "vertex": "1",
                "parent": parent_val,
            },
        )
        ET.SubElement(
            cell,
            "mxGeometry",
            {
                "x": str(x),
                "y": str(y),
                "width": str(geom["width"]),
                "height": str(geom["height"]),
                "as": "geometry",
            },
        )

        if is_swimlane:
            # Create the swimlane background
            bg_id = f"bg_{export_id}"
            if horizontal:
                bg_x = 0
                bg_y = start_size
                bg_w = geom["width"]
                bg_h = geom["height"] - start_size
                # Title area of a horizontal swimlane
                title_x = 0
                title_y = 0
                title_w = geom["width"]
                title_h = start_size
            else:
                bg_x = start_size
                bg_y = 0
                bg_w = geom["width"] - start_size
                bg_h = geom["height"]
                # Title area of a vertical swimlane
                title_x = 0
                title_y = 0
                title_w = start_size
                title_h = geom["height"]
            bg_w = max(0.0, bg_w)
            bg_h = max(0.0, bg_h)
            bg = ET.SubElement(
                root,
                "mxCell",
                {
                    "id": bg_id,
                    "value": "",
                    "style": style_for_swimlane_bg(fill),
                    "vertex": "1",
                    "parent": export_id,
                },
            )
            ET.SubElement(
                bg,
                "mxGeometry",
                {
                    "x": str(bg_x),
                    "y": str(bg_y),
                    "width": str(bg_w),
                    "height": str(bg_h),
                    "as": "geometry",
                },
            )
            
            # Add the swimlane title label
            label_text = label_map.get(cid, container.get("label", ""))
            if label_text and label_text != "__root__":
                title_id = f"title_{export_id}"
                # Note: use a local name here to avoid shadowing the outer title_font_size
                # used for the page-level title
                lane_title_font_size = font_size
                # Create the swimlane title cell
                title_cell = ET.SubElement(
                    root,
                    "mxCell",
                    {
                        "id": title_id,
                        "value": label_text,
                        "style": f"text;html=1;align=center;verticalAlign=middle;fontSize={int(lane_title_font_size)};fontStyle=1;fillColor=none;strokeColor=none;fontColor=#000000",
                        "vertex": "1",
                        "parent": export_id,
                    },
                )
                # The title occupies the swimlane's start region
                ET.SubElement(
                    title_cell,
                    "mxGeometry",
                    {
                        "x": str(title_x),
                        "y": str(title_y),
                        "width": str(title_w),
                        "height": str(title_h),
                        "as": "geometry",
                    },
                )

    for node_id, node in nodes.items():
        geom = nodes_geom.get(node_id)
        if not geom:
            continue
        x, y = absolute_xy(node_id, geom)
        root_idx = root_group_index(node_id)
        depth = depth_in_group(node_id)
        # Prefer the node's custom fill color (specified by the LLM); fall back to the default palette
        fill = node.get("fill") or resolve_fill(root_idx, depth)
        # Prefer a node-level fontSize (may be specified by the LLM); fall back to the default
        font_size = node.get("fontSize") or font_map.get(node_id, 12)
        is_text = (node.get("type") or "").lower() == "text"
        parent_id = parent_container_id(node_id)
        parent_val = container_id_map.get(parent_id, "1") if is_visible_container(parent_id) else "1"
        export_id = node_id_map.get(node_id, node_id)

        wrap = title_wrap if is_text else True
        
        # Compute the size required by the text so it stays inside the box
        label = label_map.get(node_id, node.get("label", ""))
        node_width = float(geom["width"])
        node_height = float(geom["height"])

        # Node dimensions were already computed with the same safety margins in the
        # layout engine; do not recompute here. Use the sizes passed in from the layout
        # engine directly to avoid overlap caused by inconsistent sizing.

        # Extract the node's optional style parameters (may be specified by the LLM)
        node_shape = node.get("shape")
        node_rounded = node.get("rounded")
        node_stroke_color = node.get("strokeColor")
        node_stroke_width = node.get("strokeWidth")
        node_opacity = node.get("opacity")
        node_shadow = node.get("shadow")
        node_dashed = node.get("dashed")
        node_font_color = node.get("fontColor")
        node_font_bold = node.get("fontBold")
        node_font_italic = node.get("fontItalic")
        node_rotation = node.get("rotation")
        
        cell = ET.SubElement(
            root,
            "mxCell",
            {
                "id": export_id,
                "value": label,
                "style": style_for_node(
                    fill, font_size, is_text, wrap=wrap,
                    shape=node_shape,
                    rounded=node_rounded,
                    stroke_color=node_stroke_color,
                    stroke_width=node_stroke_width,
                    opacity=node_opacity,
                    shadow=node_shadow,
                    dashed=node_dashed,
                    font_color=node_font_color,
                    font_bold=node_font_bold,
                    font_italic=node_font_italic,
                    rotation=node_rotation,
                ),
                "vertex": "1",
                "parent": parent_val,
            },
        )
        ET.SubElement(
            cell,
            "mxGeometry",
            {
                "x": str(x),
                "y": str(y),
                "width": str(node_width),
                "height": str(node_height),
                "as": "geometry",
            },
        )

    # Add edges to the DrawIO XML
    edges = ir.get("edges", [])

    def _edge_endpoint(item_id: str) -> tuple[str, dict[str, float] | None]:
        # Check nodes first
        if item_id in nodes:
            export_id = node_id_map.get(item_id, item_id)
            geom = nodes_geom.get(item_id)
            # Missing geometry while the node exists must not cause the edge to be skipped;
            # DrawIO can handle missing geometry automatically
            return export_id, geom
        # Then check containers
        if item_id in containers:
            export_id = container_id_map.get(item_id, item_id)
            geom = containers_geom.get(item_id)
            return export_id, geom
        # Neither a node nor a container: return the raw ID
        return str(item_id), None

    for idx, edge in enumerate(edges):
        from_node = edge.get("from")
        to_node = edge.get("to")
        if from_node and to_node:
            from_export_id, src_geom = _edge_endpoint(from_node)
            to_export_id, dst_geom = _edge_endpoint(to_node)
            edge_id = f"e_{from_node}_{to_node}_{idx}"
            
            # Build a dynamic edge style, supporting LLM-provided customization
            # Extract style parameters from the edge object
            link_type = edge.get("link", "dir")
            arrow_style = edge.get("arrowStyle", "classicThin")
            line_style = edge.get("lineStyle", "solid")
            line_color = edge.get("lineColor")
            arrow_start = edge.get("arrowStart")
            line_width = edge.get("lineWidth")
            curved = edge.get("curved")
            opacity = edge.get("opacity")
            # The LLM may emit "yes"/"true"/1 variants; check robustly as strings to avoid int() raising
            use_curved = str(curved).strip().lower() in ("1", "true", "yes")

            # Build the style with the build_edge_style helper
            edge_style = build_edge_style(
                link_type,
                arrow_style,
                line_style,
                line_color,
                arrow_start=arrow_start,
                line_width=line_width,
                curved=curved,
                opacity=opacity,
            )

            # Inject explicit exit/entry points so edges never share a port
            if "exitX" in edge and "exitY" in edge:
                edge_style += (
                    f";exitX={edge['exitX']};exitY={edge['exitY']}"
                    ";exitDx=0;exitDy=0;exitPerimeter=0"
                )
            if "entryX" in edge and "entryY" in edge:
                edge_style += (
                    f";entryX={edge['entryX']};entryY={edge['entryY']}"
                    ";entryDx=0;entryDy=0;entryPerimeter=0"
                )

            # Extract the edge label (if any)
            edge_label = edge.get("label", "")

            # Build the attribute dict for the mxCell
            edge_cell_attrs = {
                "id": edge_id,
                "edge": "1",
                "parent": "1",
                "source": from_export_id,
                "target": to_export_id,
                "style": edge_style,
            }
            
            # If there is a label, add it to the edge attributes
            if edge_label:
                edge_cell_attrs["value"] = edge_label
                # Append label style attributes
                label_font_size = int(layout_params.get("edge_label_font_size", 14))
                label_font_color = layout_params.get("edge_label_font_color", "#000000")
                edge_cell_attrs["style"] += f";fontSize={label_font_size};fontColor={label_font_color}"
            
            edge_cell = ET.SubElement(root, "mxCell", edge_cell_attrs)
            geom_elem = ET.SubElement(edge_cell, "mxGeometry", {"relative": "1", "as": "geometry"})
            
            # Calculate source and target points
            if src_geom and dst_geom:
                pts = edge.get("points") or []
                if len(pts) >= 2:
                    try:
                        src_x = float(pts[0].get("x"))
                        src_y = float(pts[0].get("y")) + global_title_offset
                        dst_x = float(pts[-1].get("x"))
                        dst_y = float(pts[-1].get("y")) + global_title_offset
                    except Exception:
                        # If a route point is missing or malformed (pts element is not a dict /
                        # x or y cannot be converted to float), fall back to approximate
                        # source/target geometry centers so the edge is still exported
                        src_x = float(src_geom.get("x", 0)) + float(src_geom.get("width", 0)) / 2.0
                        src_y = float(src_geom.get("y", 0)) + float(src_geom.get("height", 0)) / 2.0 + global_title_offset
                        dst_x = float(dst_geom.get("x", 0)) + float(dst_geom.get("width", 0)) / 2.0
                        dst_y = float(dst_geom.get("y", 0)) + float(dst_geom.get("height", 0)) / 2.0 + global_title_offset
                else:
                    src_x = float(src_geom.get("x", 0)) + float(src_geom.get("width", 0)) / 2.0
                    src_y = float(src_geom.get("y", 0)) + float(src_geom.get("height", 0)) / 2.0 + global_title_offset
                    dst_x = float(dst_geom.get("x", 0)) + float(dst_geom.get("width", 0)) / 2.0
                    dst_y = float(dst_geom.get("y", 0)) + float(dst_geom.get("height", 0)) / 2.0 + global_title_offset

                # sourcePoint/targetPoint must be mxPoint child elements of mxGeometry;
                # writing them as comma-separated string attributes is silently ignored by DrawIO
                ET.SubElement(
                    geom_elem,
                    "mxPoint",
                    {"x": str(src_x), "y": str(src_y), "as": "sourcePoint"},
                )
                ET.SubElement(
                    geom_elem,
                    "mxPoint",
                    {"x": str(dst_x), "y": str(dst_y), "as": "targetPoint"},
                )

            points = edge.get("points") or []
            points_offset = False
            # The router writes points (polyline path); DrawIO renders the polyline arrows from it

            # Add all intermediate path points as waypoints (if any)
            if len(points) >= 2:
                array_elem = ET.SubElement(geom_elem, "Array", {"as": "points"})
                # Add all intermediate points (skip the first and last; source/target covers those)
                for p in points[1:-1]:
                    try:
                        px = float(p.get("x"))
                        py = float(p.get("y")) + (0.0 if points_offset else global_title_offset)
                        ET.SubElement(array_elem, "mxPoint", {"x": str(px), "y": str(py)})
                    except Exception:
                        # Skip a single malformed route point (p not a dict or missing x/y);
                        # the remaining waypoints and the edge itself are unaffected
                        continue

    try:
        ET.indent(mxfile, space="  ")
    except AttributeError:
        pass
    return ET.tostring(mxfile, encoding="utf-8", xml_declaration=True).decode("utf-8")
