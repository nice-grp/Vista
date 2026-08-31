"""Structure JSON to intermediate representation module

Convert structure JSON output from LLM to internal intermediate representation (IR), containing:
- nodes: Nodes in the diagram
- containers: Containers/groups
- edges: Connections between nodes
- metadata: Style, layout and other information

Main features:
1. Normalize layout direction (horizontal/vertical)
2. Recursively process hierarchical structure, converting it to flattened nodes and containers list
3. Generate ID mapping table to track relationship between original data and IR
4. Apply style rules to assign corresponding layout strategy for each container
"""
from __future__ import annotations

import re
from typing import Any

from vista.core.style_rules import resolve_container_style
from vista.core.layout.topo_layout import tree_layout

# Matches the first number in a string (supports negatives and decimals); used to parse LLM output such as "120px"
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
# Common boolean wordings from LLM output (for flag fields like rounded/shadow/curved)
_BOOL_WORDS = {"true": 1, "yes": 1, "on": 1, "false": 0, "no": 0, "off": 0}


def _safe_float(value: Any, default: float | None) -> float | None:
    """Safely convert LLM output to float, returning default on failure (no exception).

    Supports unit-suffixed strings such as "120px" or "1.5em" (extracts the numeric part).
    """
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = _NUMBER_RE.search(value)
        if match:
            try:
                return float(match.group(0))
            except ValueError:
                pass
    return default


def _safe_int(value: Any, default: int | None) -> int | None:
    """Safely convert LLM output to int, returning default on failure (no exception).

    Besides numbers, also accepts boolean wordings like "yes"/"true"/"no"/"false".
    """
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(round(value))
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _BOOL_WORDS:
            return _BOOL_WORDS[text]
        match = _NUMBER_RE.search(text)
        if match:
            try:
                return int(round(float(match.group(0))))
            except ValueError:
                pass
    return default


def _normalize_edges(value: Any) -> list[Any]:
    """Normalize the edges field from LLM output (defensive against malformed input, no exceptions).

    A list is returned as-is; a single dict is treated as one edge; other types
    (str/None/numbers) are treated as no edges.
    """
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return [value]
    return []


def _is_edge_dominated(structure: dict[str, Any]) -> bool:
    """Detect if structure is edge-dominated (like state machines, flowcharts with directed graphs)
    
    When the edges in structure connect most nodes, the graph is edge-core,
    should not use containers/swimlanes to organize, but use tree layout algorithm
    to directly arrange all nodes.
    
    Args:
        structure: Structure dictionary containing hierarchy and edges
        
    Returns:
        True if structure is edge-dominated (>= 50% of nodes participate in edge connections)
    """
    edges = _normalize_edges(structure.get("edges"))
    if not edges:
        return False

    # Count unique nodes involved in edges
    edge_nodes: set[str] = set()
    for edge in edges:
        # Defensive: an edge must be a dict to read from/to
        if not isinstance(edge, dict):
            continue
        f = str(edge.get("from", "") or "").strip()
        t = str(edge.get("to", "") or "").strip()
        if f:
            edge_nodes.add(f)
        if t:
            edge_nodes.add(t)
    
    if not edge_nodes:
        return False
    
    # Count total leaf nodes in hierarchical structure
    def _count_leaves(items: list[Any]) -> int:
        total = 0
        for item in items:
            if isinstance(item, str):
                total += 1
            elif isinstance(item, dict):
                if "node" in item:
                    total += 1
            elif "container" in item:
                # Recursively extract container children (remove container wrapper)
                # Defensive: the container value must be a dict
                if isinstance(item["container"], dict):
                    total += _count_leaves(_as_list(item["container"].get("children")))
                else:
                    for _, children in item.items():
                        if isinstance(children, list):
                            total += _count_leaves(children)
                        elif isinstance(children, dict):
                            total += _count_leaves([children])
                        elif isinstance(children, str):
                            total += 1
        return total
    
    hierarchy = structure.get("hierarchy") or []
    # Support dict format of hierarchy (LLM may generate {"group_name": {...}} instead of [...])
    if isinstance(hierarchy, dict):
        hierarchy = [hierarchy]
    elif not isinstance(hierarchy, list):
        return False
    total_nodes = _count_leaves(hierarchy)
    if total_nodes == 0:
        return False
    
    # If >= 50% of nodes participate in edge relationships, consider it edge-dominated graph
    return len(edge_nodes) / total_nodes >= 0.5


def _flatten_hierarchy(hierarchy: list[Any] | dict[str, Any]) -> list[Any]:
    """Flatten nested hierarchical structure, extracting all leaf nodes
    
    Recursively traverse the hierarchical structure, remove all intermediate container layers,
    keeping only leaf nodes (strings or custom node definitions).
    This is used for edge-dominated diagrams (state machines, etc.), placing all nodes
    under the root container for tree layout algorithm to handle uniformly.
    
    Supports both list and dict formats for hierarchy.
    
    Args:
        hierarchy: Nested hierarchical structure list or dictionary
        
    Returns:
        Flattened list of leaf nodes
    """
    # If input is dict, first wrap it as list
    if isinstance(hierarchy, dict):
        hierarchy = [hierarchy]
    if not isinstance(hierarchy, list):
        return []
    
    result: list[Any] = []
    for item in hierarchy:
        if isinstance(item, str):
            result.append(item)
        elif isinstance(item, dict):
            if "node" in item:
                # Keep custom node definitions
                result.append(item)
            elif "container" in item:
                # Recursively extract container children (remove container wrapper)
                # Defensive: the container value must be a dict
                if isinstance(item["container"], dict):
                    result.extend(_flatten_hierarchy(_as_list(item["container"].get("children"))))
            else:
                # Dictionary entries {label: [children...]} or {label: {nested...}} — recursively extract children
                for _, children in item.items():
                    if isinstance(children, list):
                        result.extend(_flatten_hierarchy(children))
                    elif isinstance(children, dict):
                        result.extend(_flatten_hierarchy([children]))
                    elif isinstance(children, str):
                        result.append(children)
    return result


def _normalize_root_layout(value: str | None) -> tuple[str, str]:
    """Normalize root container layout direction
    
    Convert various layout direction representations from user input to unified format
    Supported inputs:
    - Horizontal: "h", "row", "horizontal"
    - Vertical: "v", "column", "vertical"
    
    Args:
        value: User-specified layout direction string, may be None
    
    Returns:
        tuple[str, str]: Returns a two-element tuple (full_name, abbreviation)
            - Horizontal: ("row", "h")
            - Vertical: ("column", "v"), default value
    """
    # Convert to lowercase and remove spaces
    raw = (value or "").strip().lower()
    
    # Check if it's horizontal layout
    if raw in {"h", "row", "horizontal"}:
        return "row", "h"
    
    # Check if it's vertical layout
    if raw in {"v", "column", "vertical"}:
        return "column", "v"
    
    # Default return vertical layout
    return "column", "v"


def _as_list(value: Any) -> list[Any]:
    """Convert any value to a list
    
    If input is already a list, return directly;
    If None, return empty list;
    For other values, wrap in single-element list.
    
    Args:
        value: Any type of value
    
    Returns:
        list[Any]: Converted list
    """
    # If None, return empty list
    if value is None:
        return []
    
    # If already is list, return directly
    if isinstance(value, list):
        return value
    
    # Other cases, wrap value in single-element list
    return [value]


def structure_to_ir(structure: dict[str, Any], style_cfg: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    """Convert structure data to intermediate representation (IR)
    
    Core function that converts hierarchical structure output from LLM to flattened IR format,
    enabling easy processing by layout engines.
    
    Processing flow:
    1. Extract and validate input hierarchy field
    2. Configure style and layout parameters (container scheme, root direction, etc)
    3. Initialize data structures for storing nodes, containers, ID mappings
    4. Recursively traverse the entire hierarchy tree, generating unique IDs for each element
    5. Create root container and place top-level elements as its children
    6. Optimize alignment strategy (enable bi-directional alignment when all children of container are leaf nodes)
    7. Return complete IR and ID mapping table
    
    Args:
        structure: Structure dictionary containing hierarchy field, hierarchy should be list format
        style_cfg: Style configuration dictionary containing options like container_scheme and root_layout
    
    Returns:
        tuple[dict[str, Any], dict[str, str]]: Returns two-element tuple
            - ir: Intermediate representation dictionary containing nodes, containers, edges and other fields
            - id_map: ID mapping dictionary where keys are internal IDs and values are original label text
    
    Example:
        structure = {
            "hierarchy": [
                "node1",
                {
                    "container1": [
                        "child_node1",
                        "child_node2"
                    ]
                }
            ]
        }
        ir, id_map = structure_to_ir(structure)
    """
    # Extract hierarchy field, use empty list if not present or None
    hierarchy = structure.get("hierarchy") or []
    # Support dict format of hierarchy (LLM might generate {"group_name": {...}} instead of [...])
    if isinstance(hierarchy, dict):
        hierarchy = [hierarchy]
    elif not isinstance(hierarchy, list):
        hierarchy = []
    
    # ============================================================
    # Edge-dominated graph detection: if most nodes are connected through edges
    # (e.g. state machines, flowcharts), flatten the hierarchical structure,
    # do not create intermediate containers, let tree_layout algorithm
    # directly handle layout of all nodes
    # ============================================================
    is_edge_graph = _is_edge_dominated(structure)
    if is_edge_graph:
        hierarchy = _flatten_hierarchy(hierarchy)
    
    # Extract title (if present), remove from hierarchy
    diagram_title = structure.get("title", "Diagram")
    if isinstance(diagram_title, str) and diagram_title.strip():
        diagram_title = diagram_title.strip()
    else:
        diagram_title = "Diagram"

    # Extract global layout and style configuration (if present)
    global_layout = structure.get("layout")
    if not isinstance(global_layout, dict):
        global_layout = None
    
    global_style = structure.get("style")
    if not isinstance(global_style, dict):
        global_style = None

    # Configure style parameters, use provided parameters or defaults
    style_cfg = style_cfg or {}
    
    # If structure has style definition, merge it with style_cfg (structure takes priority)
    if global_style:
        for key in ["container_scheme", "root_layout", "swimlane_start_size"]:
            if key in global_style and global_style[key] is not None:
                style_cfg[key] = global_style[key]
    
    container_scheme = str(style_cfg.get("container_scheme", "swimlane_alt") or "swimlane_alt")
    root_layout_raw = str(style_cfg.get("root_layout", "v") or "v")
    root_layout, root_axis = _normalize_root_layout(root_layout_raw)

    # For edge-dominated graphs, force not using containers (no swimlanes, no groups)
    if is_edge_graph:
        container_scheme = "none"

    # Initialize data structures
    nodes: list[dict[str, Any]] = []  # Store all nodes
    containers: list[dict[str, Any]] = []  # Store all containers
    id_map: dict[str, str] = {}  # Mapping from ID to label

    def _apply_container_overrides(container_entry: dict[str, Any], label: str) -> None:
        if not global_style or not isinstance(global_style, dict):
            return
        overrides = global_style.get(label)
        if not isinstance(overrides, dict):
            return
        if "layout_type" in overrides:
            container_entry["layout_type"] = str(overrides["layout_type"])
        if "layout_lock" in overrides:
            container_entry["layout_lock"] = bool(overrides["layout_lock"])
        if "layoutLock" in overrides:
            container_entry["layout_lock"] = bool(overrides["layoutLock"])
        if "align_policy" in overrides:
            container_entry["align_policy"] = str(overrides["align_policy"])
        if "spacing" in overrides and isinstance(overrides["spacing"], dict):
            container_entry["spacing"] = dict(overrides["spacing"])
        spacing_keys = {"gap_x", "gap_y", "padding_x", "padding_y", "font_size_base"}
        if any(key in overrides for key in spacing_keys):
            spacing = container_entry.get("spacing")
            if not isinstance(spacing, dict):
                spacing = {}
            for key in spacing_keys:
                if key in overrides and overrides[key] is not None:
                    spacing[key] = overrides[key]
            container_entry["spacing"] = spacing

    def process_entries(
        entries: list[Any],
        prefix: str | None,
        depth: int,
        parent_container_id: str | None,
    ) -> list[str]:
        """Recursively process elements at each level in hierarchical structure
        
        This internal function is key to processing tree structures, it will:
        1. Traverse all elements at current level
        2. Create nodes for string-type elements
        3. Create containers for dict-type elements and recursively process their children
        4. Generate unique IDs and maintain ID mapping table
        
        Args:
            entries: List of elements at current level to process
            prefix: ID prefix for generating unique hierarchical IDs (e.g. "1-2-3")
            depth: Depth of current element (root container is 0, direct children are 1, etc)
            parent_container_id: ID of parent container
        
        Returns:
            list[str]: List of all child element IDs generated at this level
        """
        children_ids: list[str] = []
        
        # Traverse all elements at current level
        for idx, entry in enumerate(entries, start=1):
            # Generate unique ID for element
            base_id = str(idx) if prefix is None else f"{prefix}-{idx}"
            
            # Handle string-type elements(i.e. nodes)
            if isinstance(entry, str):
                # Default to regular node. Previous implementation would mark root container's first
                # Direct child elements as "text" (no border). This causes elements like order steps
                # to display outside boxes. To ensure consistency, remove special handling.
                # All elements rendered as regular nodes (with boxes) unless input explicitly specifies.
                node_type = "node"

                # Create node object
                nodes.append(
                    {
                        "id": base_id,
                        "label": entry,  # Node display text
                        "type": node_type,  # Node type (text or node)
                        "level": depth,  # Node depth level
                        "container_id": parent_container_id,  # ID of parent container
                        "priority": depth,  # Priority (usually equals depth)
                        "order_index": idx - 1,  # Order index among siblings (0-based)
                    }
                )
                # Record ID to label mapping
                id_map[base_id] = entry

                # Add to children list of this level
                children_ids.append(base_id)
                continue
            
                # Handle dict-type elements (containers or nodes with custom attributes)
            if isinstance(entry, dict):
                # Check for node definition with custom attributes
                # Format: {"node": {"label": "...", "width": ..., "height": ..., "fontSize": ..., "fill": "#RRGGBB", "style": {...}}}
                if "node" in entry and isinstance(entry["node"], dict):
                    node_def = entry["node"]
                    label = str(node_def.get("label", ""))
                    node_obj = {
                        "id": base_id,
                        "label": label,
                        "type": "node",
                        "level": depth,
                        "container_id": parent_container_id,
                        "priority": depth,
                        "order_index": idx - 1,
                    }
                    # Add optional custom LLM parameters
                    # Numeric fields use _safe_float/_safe_int to guard against malformed LLM
                    # output (e.g. "120px", "yes"); on conversion failure the field is omitted
                    # and downstream (layout engine/styles) applies defaults. For normal input
                    # the IR structure is identical to the previous behavior
                    if "width" in node_def:
                        width_val = _safe_float(node_def["width"], None)
                        if width_val is not None:
                            node_obj["width"] = width_val
                    if "height" in node_def:
                        height_val = _safe_float(node_def["height"], None)
                        if height_val is not None:
                            node_obj["height"] = height_val
                    if "fontSize" in node_def:
                        font_size_val = _safe_float(node_def["fontSize"], None)
                        if font_size_val is not None:
                            node_obj["fontSize"] = font_size_val
                    # Add optional color parameters
                    if "fill" in node_def and node_def["fill"]:
                        node_obj["fill"] = str(node_def["fill"])
                    # Add optional stroke parameters
                    if "strokeColor" in node_def and node_def["strokeColor"]:
                        node_obj["strokeColor"] = str(node_def["strokeColor"])
                    if "strokeWidth" in node_def:
                        stroke_width_val = _safe_float(node_def["strokeWidth"], None)
                        if stroke_width_val is not None:
                            node_obj["strokeWidth"] = stroke_width_val
                    # Add optional shape parameters (shape: rect, circle, diamond, hexagon, triangle, etc.)
                    if "shape" in node_def and node_def["shape"]:
                        node_obj["shape"] = str(node_def["shape"]).lower()
                    # Add optional rounded corner parameter (rounded: 0 or 1)
                    if "rounded" in node_def:
                        rounded_val = _safe_int(node_def["rounded"], None)
                        if rounded_val is not None:
                            node_obj["rounded"] = rounded_val
                    # Add optional opacity/shadow/dashed/font/rotation parameters
                    if "opacity" in node_def:
                        opacity_val = _safe_float(node_def["opacity"], None)
                        if opacity_val is not None:
                            node_obj["opacity"] = opacity_val
                    if "shadow" in node_def:
                        shadow_val = _safe_int(node_def["shadow"], None)
                        if shadow_val is not None:
                            node_obj["shadow"] = shadow_val
                    if "dashed" in node_def:
                        dashed_val = _safe_int(node_def["dashed"], None)
                        if dashed_val is not None:
                            node_obj["dashed"] = dashed_val
                    if "fontColor" in node_def and node_def["fontColor"]:
                        node_obj["fontColor"] = str(node_def["fontColor"])
                    if "fontBold" in node_def:
                        font_bold_val = _safe_int(node_def["fontBold"], None)
                        if font_bold_val is not None:
                            node_obj["fontBold"] = font_bold_val
                    if "fontItalic" in node_def:
                        font_italic_val = _safe_int(node_def["fontItalic"], None)
                        if font_italic_val is not None:
                            node_obj["fontItalic"] = font_italic_val
                    if "rotation" in node_def:
                        rotation_val = _safe_int(node_def["rotation"], None)
                        if rotation_val is not None:
                            node_obj["rotation"] = rotation_val
                    # Add optional style parameters (such as stroke, fontSize, etc.)
                    if "style" in node_def and isinstance(node_def["style"], dict):
                        node_obj["style"] = node_def["style"]
                    nodes.append(node_obj)
                    id_map[base_id] = label
                    children_ids.append(base_id)
                    continue
                
                # Check for container definition with custom attributes
                # Format: {"container": {"label": "...", "spacing": {...}, "children": [...]}}
                if "container" in entry and isinstance(entry["container"], dict):
                    container_def = entry["container"]
                    label = str(container_def.get("label", ""))
                    container_id = base_id
                    
                    # Convert child elements to list
                    child_list = _as_list(container_def.get("children"))
                    
                    # Get container style information based on current depth and configuration
                    style = resolve_container_style(depth, container_scheme, root_axis)
                    
                    # Create container object
                    container_entry = {
                        "id": container_id,
                        "label": label,
                        "layout_type": style["layout_type"],
                        "children": [],
                        "order_index": idx - 1,
                        "container_kind": style["container_kind"],
                        "align_policy": style.get("align_policy"),
                    }
                    
                    # If spacing definition exists, add to container
                    if "spacing" in container_def and isinstance(container_def["spacing"], dict):
                        container_entry["spacing"] = container_def["spacing"]
                    
                    # If layout_type is explicitly specified
                    if "layout_type" in container_def:
                        container_entry["layout_type"] = str(container_def["layout_type"])

                    # If layout_lock is explicitly specified
                    if "layout_lock" in container_def:
                        container_entry["layout_lock"] = bool(container_def["layout_lock"])
                    if "layoutLock" in container_def:
                        container_entry["layout_lock"] = bool(container_def["layoutLock"])
                    if "layout_locked" in container_def:
                        container_entry["layout_lock"] = bool(container_def["layout_locked"])
                    
                    # If align_policy is explicitly specified
                    if "align_policy" in container_def:
                        container_entry["align_policy"] = str(container_def["align_policy"])

                    _apply_container_overrides(container_entry, label)
                    
                    containers.append(container_entry)
                    id_map[container_id] = label
                    
                    # Recursively process this container's children
                    child_ids = process_entries(child_list, container_id, depth + 1, container_id)
                    container_entry["children"] = child_ids
                    children_ids.append(container_id)
                    continue
                
                # Each item in dictionary is {container_label: children}
                items = list(entry.items())
                if not items:
                    continue
                
                # Iterate through each item in dictionary
                for key_idx, (label, raw_children) in enumerate(items, start=1):
                    # Generate unique ID for each container
                    container_id = base_id if key_idx == 1 else f"{base_id}-{key_idx}"
                    
                    # Convert child elements to list (handle non-list cases)
                    child_list = _as_list(raw_children)
                    
                    # Get container style information based on current depth and configuration
                    style = resolve_container_style(depth, container_scheme, root_axis)
                    
                    # Create container object
                    container_entry = {
                        "id": container_id,
                        "label": str(label),  # Container display text
                        "layout_type": style["layout_type"],  # Layout method for container children (row/column)
                        "children": [],  # List of child element IDs (will be filled later)
                        "order_index": idx - 1,  # Order index among siblings
                        "container_kind": style["container_kind"],  # Container type (e.g., swimlane)
                        "align_policy": style.get("align_policy"),  # Alignment policy
                    }

                    _apply_container_overrides(container_entry, str(label))
                    
                    # Add container to container list
                    containers.append(container_entry)
                    
                    # Record ID to label mapping
                    id_map[container_id] = str(label)
                    
                    # Recursively process this container's children
                    child_ids = process_entries(child_list, container_id, depth + 1, container_id)
                    
                    # Update container's child element list
                    container_entry["children"] = child_ids
                    
                    # Add to children list of this level
                    children_ids.append(container_id)
                continue
        
        return children_ids

    # Create root container
    # Root container is the top-level container, ID is fixed to "0"
    root_container_id = "0"
    
    # Set alignment policy based on root container's layout direction
    if root_layout == "row":
        # Horizontal layout: children should have uniform height
        root_align = "uniform_height"
    elif root_layout == "column":
        # Vertical layout: children should have uniform width
        root_align = "uniform_width"
    else:
        root_align = "none"
    
    # Create and add root container
    containers.append(
        {
            "id": root_container_id,
            "label": "__root__",  # Special marker for root container
            "layout_type": root_layout,  # Root container layout direction
            "children": [],  # Will be filled later
            "order_index": 0,
            "container_kind": "root",  # Mark as root container
            "align_policy": root_align,
        }
    )

    # Process top-level elements and connect to root container
    top_children = process_entries(hierarchy, None, 1, root_container_id)
    
    # Update root container's child element list
    containers[0]["children"] = top_children

    # Optimize alignment strategy: when all child nodes of container are leaf nodes (i.e., all are nodes),
    # Enable uniform alignment (uniform_both). This allows leaf nodes to align neatly
    node_id_set = {node["id"] for node in nodes}
    for container in containers:
        children = container.get("children") or []
        # Check if all children are nodes (not containers)
        if children and all(child_id in node_id_set for child_id in children):
            container["align_policy"] = "uniform_both"

    # Set priority for all nodes
    for node in nodes:
        node["priority"] = node["level"]

    # Process edge relationships
    # Extract edges from input structure and map their labels to node IDs in generated IR
    # Defensive: when edges is not a list (e.g. LLM emitted dict/str), normalize to a parsable form or ignore
    edges_from_structure = _normalize_edges(structure.get("edges"))
    processed_edges = []

    # To support edge processing, need to establish reverse mapping from labels to IDs
    label_to_node_id = {label: node_id for node_id, label in id_map.items()}

    for edge in edges_from_structure:
        # Defensive: an edge must be a dict; otherwise skip it and continue with the rest
        if not isinstance(edge, dict):
            continue
        # Extract edge source, target, and link type
        # from/to may be numbers or other types: convert to strings before matching labels
        from_raw = edge.get("from", "")
        to_raw = edge.get("to", "")
        from_label = (str(from_raw) if from_raw is not None else "").strip()
        to_label = (str(to_raw) if to_raw is not None else "").strip()
        link_type = edge.get("link", "dir")  # Default to directed edge
        if link_type is None:
            link_type = "dir"
        elif not isinstance(link_type, str):
            link_type = str(link_type)

        # Find corresponding node ID in ID mapping table
        from_id = label_to_node_id.get(from_label)
        to_id = label_to_node_id.get(to_label)
        
        # Only create edge when both source and target nodes exist
        if from_id and to_id:
            edge_obj = {
                "from": from_id,
                "to": to_id,
                "link": link_type,
                "label": ""
            }
            # Add optional arrow style parameter
            if "arrowStyle" in edge and edge["arrowStyle"]:
                edge_obj["arrowStyle"] = str(edge["arrowStyle"]).lower()
            # Add optional line style parameter (solid, dashed, dotted)
            if "lineStyle" in edge and edge["lineStyle"]:
                edge_obj["lineStyle"] = str(edge["lineStyle"]).lower()
            # Add optional line color parameter
            if "lineColor" in edge and edge["lineColor"]:
                edge_obj["lineColor"] = str(edge["lineColor"])
            # Add optional start arrow style parameter
            if "arrowStart" in edge and edge["arrowStart"]:
                edge_obj["arrowStart"] = str(edge["arrowStart"]).lower()
            # Add optional line width parameter
            if "lineWidth" in edge:
                line_width_val = _safe_float(edge["lineWidth"], None)
                if line_width_val is not None:
                    edge_obj["lineWidth"] = line_width_val
            # Add optional curved parameter
            if "curved" in edge:
                curved_val = _safe_int(edge["curved"], None)
                if curved_val is not None:
                    edge_obj["curved"] = curved_val
            # Add optional opacity parameter
            if "opacity" in edge:
                opacity_val = _safe_float(edge["opacity"], None)
                if opacity_val is not None:
                    edge_obj["opacity"] = opacity_val
            # Add optional edge label parameter
            # Support two formats: label (from structure) and edgeLabel (explicitly specified)
            edge_label = ""
            if "label" in edge and edge["label"]:
                edge_label = str(edge["label"]).strip()
            elif "edgeLabel" in edge and edge["edgeLabel"]:
                edge_label = str(edge["edgeLabel"]).strip()
            
            if edge_label:
                edge_obj["label"] = edge_label
            processed_edges.append(edge_obj)

    # ============================================================
    # Use tree layout to reorder nodes within each container so that
    # edges flow top-to-bottom in the final diagram.
    # ============================================================
    if processed_edges:
        edge_node_ids = set()
        for edge in processed_edges:
            edge_node_ids.add(edge["from"])
            edge_node_ids.add(edge["to"])

        # Group connected nodes by container
        container_nodes: dict[str | None, list[str]] = {}
        for node in nodes:
            cid = node.get("container_id")
            if node["id"] in edge_node_ids:
                container_nodes.setdefault(cid, []).append(node["id"])

        node_id_to_node = {n["id"]: n for n in nodes}

        for container_id, node_ids_in_container in container_nodes.items():
            if len(node_ids_in_container) <= 1:
                continue

            # Run tree layout to get row-ordered positions
            growth_direction = "horizontal" if root_axis == "h" else "vertical"
            positions = tree_layout(
                node_ids_in_container,
                processed_edges,
                growth_direction=growth_direction,
            )
            if not positions:
                continue

            # Sort nodes by (row, col) from tree layout
            ordered = sorted(
                node_ids_in_container,
                key=lambda nid: positions.get(nid, (9999, 9999)),
            )

            # Update order_index
            for new_order, node_id in enumerate(ordered):
                if node_id in node_id_to_node:
                    node_id_to_node[node_id]["order_index"] = new_order

            # Update container children list
            for container in containers:
                if container["id"] == container_id:
                    old_children = container.get("children") or []
                    ordered_set = set(ordered)
                    non_ordered = [c for c in old_children if c not in ordered_set]
                    container["children"] = ordered + non_ordered
                    break

    # Build intermediate representation (IR) dictionary
    ir = {
        "title": diagram_title,  # Diagram title (extracted from input)
        "direction": "LR",  # Diagram direction (left-to-right)
        "nodes": nodes,  # List of all nodes
        "edges": processed_edges,  # List of edges (contains processed edge relationships)
        "containers": containers,  # List of all containers
    }
    
    # If global layout configuration exists, add to IR
    if global_layout:
        ir["global_layout"] = global_layout
    
    # Return IR and ID mapping table
    return ir, id_map
