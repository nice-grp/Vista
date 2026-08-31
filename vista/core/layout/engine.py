from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from vista.util.text import estimate_text_box

logger = logging.getLogger(__name__)

# Text safety margin factors shared by measure_node and the label overflow check (kept consistent)
TEXT_SAFETY_BASE = 1.25  # 25% base safety margin
TEXT_SAFETY_CHINESE = 1.10  # extra 10% for Chinese text
TEXT_SAFETY_LARGE_FONT = 1.05  # extra 5% for large fonts


def _text_safety_factor(label: str, font_size: float) -> float:
    # Same safety margin logic as the drawio export; measure_node and the overflow
    # check must share it, otherwise the overflow check would almost never trigger
    has_chinese = any(ord(ch) > 127 for ch in label) if label else False
    chinese_safety = TEXT_SAFETY_CHINESE if has_chinese else 1.0
    font_safety = TEXT_SAFETY_LARGE_FONT if font_size > 20 else 1.0
    return TEXT_SAFETY_BASE * chinese_safety * font_safety


@dataclass
class LayoutNode:
    # Position and size of a single layout node
    x: float  # X coordinate
    y: float  # Y coordinate
    width: float  # Width
    height: float  # Height

    def to_dict(self) -> dict[str, float]:
        # Convert to dict format
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class LayoutResult:
    # Complete layout result
    nodes: dict[str, LayoutNode]  # Layout of all nodes
    containers: dict[str, LayoutNode]  # Layout of all containers
    parents: dict[str, str | None]  # Parent container mapping
    width: float  # Overall width
    height: float  # Overall height

    def to_dict(self) -> dict[str, Any]:
        # Convert to dict format
        return {
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "containers": {k: v.to_dict() for k, v in self.containers.items()},
            "parents": self.parents,
            "width": self.width,
            "height": self.height,
        }


def layout_ir(ir: dict[str, Any], params: dict[str, Any], grid_plan: dict[str, Any] | None = None) -> dict[str, Any]:
    nodes = ir.get("nodes", [])
    containers = ir.get("containers", [])
    edges = ir.get("edges", [])
    # has_edges removed: layout is no longer restricted by arrow presence

    node_map = {n["id"]: n for n in nodes}
    container_map = {c["id"]: c for c in containers}

    children_map: dict[str, list[str]] = {}
    warned_dangling_ids: set[str] = set()
    for c in containers:
        # Filter dangling child ids (neither node nor container) to avoid KeyError during layout
        valid_children: list[str] = []
        for child_id in c.get("children") or []:
            if child_id in node_map or child_id in container_map:
                valid_children.append(child_id)
            elif child_id not in warned_dangling_ids:
                warned_dangling_ids.add(child_id)
                logger.warning("layout_ir: container %s references nonexistent child %s; ignored", c["id"], child_id)
        children_map[c["id"]] = valid_children
    for node in nodes:
        cid = node.get("container_id")
        if cid and cid in children_map:
            if node["id"] not in children_map[cid]:
                children_map[cid].append(node["id"])

    parents: dict[str, str | None] = {c_id: None for c_id in container_map}
    for parent_id, children in children_map.items():
        for child_id in children:
            if child_id in container_map:
                parents[child_id] = parent_id

    def child_order(children: list[str]) -> list[str]:
        def order_key(item_id: str) -> tuple[int, str]:
            if item_id in node_map:
                idx = node_map[item_id].get("order_index")
            else:
                idx = container_map.get(item_id, {}).get("order_index")
            return (idx if idx is not None else 9999, item_id)

        return sorted(children, key=order_key)

    def _container_level(container_id: str) -> int:
        level = 1
        current = container_id
        visited: set[str] = {container_id}
        while current and current in parents:
            parent = parents.get(current)
            if not parent:
                break
            if parent in visited:
                # Container parents form a cycle (malformed LLM output): break out and use the current depth to avoid an infinite loop
                break
            level += 1
            visited.add(parent)
            current = parent
        return level

    label_map: dict[str, str] = {}
    font_map: dict[str, float] = {}

    for node_id, node in node_map.items():
        label_map[node_id] = str(node.get("label") or "")

    for container_id, container in container_map.items():
        label_map[container_id] = str(container.get("label") or "")

    base_size = float(params.get("font_size_base", 12))
    min_title = base_size + 2
    max_title = base_size + 6

    # Helper: if a container has spacing.font_size_base, prefer that as its base
    def _container_font_base(cid: str | None) -> float:
        if not cid:
            return base_size
        cont = container_map.get(cid, {})
        spacing = cont.get("spacing") if isinstance(cont.get("spacing"), dict) else {}
        if spacing and spacing.get("font_size_base") is not None:
            try:
                return float(spacing.get("font_size_base"))
            except Exception:
                pass
        return base_size

    container_levels = sorted(
        {
            _container_level(cid)
            for cid, container in container_map.items()
            if cid != "0" and container.get("container_kind") != "root"
        }
    )
    level_size_map: dict[int, float] = {}
    if container_levels:
        if len(container_levels) == 1:
            level_size_map[container_levels[0]] = max_title
        else:
            step = (max_title - min_title) / (len(container_levels) - 1)
            for idx, level in enumerate(container_levels):
                level_size_map[level] = max(min_title, max_title - step * idx)

    for node_id, node in node_map.items():
        node_type = str(node.get("type") or "").lower()
        cbase = _container_font_base(node.get("container_id"))
        if node_type == "text":
            # text nodes/titles get a larger size relative to container base
            font_map[node_id] = max(float(params.get("font_size_title", 18)), cbase + 6)
        else:
            font_map[node_id] = cbase

    for container_id, container in container_map.items():
        if container_id == "0" or container.get("container_kind") == "root":
            font_map[container_id] = _container_font_base(container_id)
            continue
        level = _container_level(container_id)
        cbase = _container_font_base(container_id)
        group_size = float(params.get("font_size_group", 14))
        title_size = float(params.get("font_size_title", 18))
        min_container = max(group_size + 4, base_size + 10)
        if level <= 1:
            min_container = max(min_container, title_size + 8, base_size + 16)
        # preserve relative level sizing but anchored to container base
        font_map[container_id] = max(cbase + (level_size_map.get(level, min_title) - base_size), min_container)

    node_min_w = float(params.get("node_min_width", 0))
    node_min_h = float(params.get("node_min_height", 0))
    padding_x = float(params.get("padding_x", 40))  # Increased to 40 to prevent overlaps
    padding_y = float(params.get("padding_y", 35))  # Increased to 35
    base_gap_x = float(params.get("gap_x", 120))  # Increased to 120 for more node spacing
    base_gap_y = float(params.get("gap_y", 140))  # Increased to 140 for more vertical spacing
    title_padding = float(params.get("title_padding", 20))  # Simple spacing below titles
    line_height_ratio = float(params.get("line_height_ratio", 1.2))
    margin = float(params.get("margin", 120))  # Canvas margin increased to 120
    swimlane_start = float(params.get("swimlane_start_size", 28))
    wrap_limit = params.get("label_wrap_limit", params.get("label_soft_limit", 28))
    wrap_limit = float(wrap_limit) if wrap_limit else None
    title_wrap = bool(params.get("title_wrap", False))
    title_wrap_limit = params.get("title_wrap_limit", wrap_limit)
    title_wrap_limit = float(title_wrap_limit) if title_wrap_limit else None
    max_linear_items = int(params.get("max_linear_items", 4))  # Lowered to 4 so grid layout triggers more easily
    leaf_column_max = int(params.get("leaf_column_max", 8))
    max_linear_ratio = float(params.get("max_linear_ratio", 1.6))

    measure_cache: dict[str, tuple[float, float]] = {}
    grid_plan = grid_plan or {}
    grid_plan_map = grid_plan.get("containers", {}) if isinstance(grid_plan, dict) else {}
    overflow_items: list[dict[str, Any]] = []
    overflow_titles: list[dict[str, Any]] = []

    def _row_size(sizes: dict[str, tuple[float, float]], gap_x: float) -> tuple[float, float]:
        if not sizes:
            return 0.0, 0.0
        width = sum(w for w, _ in sizes.values()) + gap_x * max(0, len(sizes) - 1)
        height = max(h for _, h in sizes.values())
        return width, height

    def _column_size(sizes: dict[str, tuple[float, float]], gap_y: float) -> tuple[float, float]:
        if not sizes:
            return 0.0, 0.0
        width = max(w for w, _ in sizes.values())
        height = sum(h for _, h in sizes.values()) + gap_y * max(0, len(sizes) - 1)
        return width, height

    def _align_for_layout(layout_type: str, current: str) -> str:
        if current == "uniform_both":
            return current
        if layout_type == "row":
            return "uniform_height"
        if layout_type == "column":
            return "uniform_width"
        return current

    def _gap_for(container_id: str, base: float, axis: str = "x") -> float:
        # Prefer a spacing override from grid_plan for this container when present
        plan_entry = grid_plan_map.get(container_id) if grid_plan_map else None
        override_base = None
        if isinstance(plan_entry, dict):
            spacing = plan_entry.get("spacing")
            if isinstance(spacing, dict):
                if axis == "x" and spacing.get("gap_x") is not None:
                    override_base = float(spacing.get("gap_x"))
                if axis == "y" and spacing.get("gap_y") is not None:
                    override_base = float(spacing.get("gap_y"))
        
        # Without a grid_plan override, check the container's own spacing definition
        if override_base is None:
            container = container_map.get(container_id)
            if container and isinstance(container, dict):
                spacing = container.get("spacing")
                if isinstance(spacing, dict):
                    if axis == "x" and spacing.get("gap_x") is not None:
                        override_base = float(spacing.get("gap_x"))
                    if axis == "y" and spacing.get("gap_y") is not None:
                        override_base = float(spacing.get("gap_y"))
        
        use_base = override_base if override_base is not None else base
        level = _container_level(container_id)
        # Reduce level scaling further to keep reasonable spacing for nested containers
        scale = 0.98 ** max(0, level - 1)  # 0.98 instead of 0.95: nearly no scaling
        return max(30.0, use_base * scale)  # Minimum gap raised from 20.0 to 30.0

    def _is_leaf_container(container_id: str) -> bool:
        children = children_map.get(container_id, [])
        return bool(children) and all(child_id in node_map for child_id in children)

    def effective_layout(container_id: str, layout_type: str, align_policy: str, sizes: dict[str, tuple[float, float]]) -> tuple[str, str]:
        if container_id == "0":
            # Root container uses the given layout type without auto adjustment
            return layout_type, align_policy

        child_count = len(sizes)
        chosen_layout = layout_type

        # Swimlane containers keep their original layout
        container = container_map.get(container_id, {})
        container_kind = str(container.get("container_kind") or "").lower()
        is_swimlane = container_kind.startswith("swimlane")
        if is_swimlane:
            # Swimlane containers must keep their specified direction (row or column)
            return layout_type, align_policy
        
        # Keep the specified layout when explicitly locked
        if bool(container.get("layout_lock")):
            return layout_type, align_policy

        # Leaf-node containers: force column layout to avoid scattered children
        if _is_leaf_container(container_id) and child_count <= leaf_column_max:
            return "column", "uniform_width"

        # Enhanced auto layout switching: prefer grid layout more aggressively
        if chosen_layout in {"row", "column"}:
            # Condition 1: too many children, force grid
            if child_count > max_linear_items:
                chosen_layout = "grid"
            else:
                # Condition 2: check whether content exceeds the container
                gap_x = _gap_for(container_id, base_gap_x, axis="x")
                gap_y = _gap_for(container_id, base_gap_y, axis="y")
                
                if chosen_layout == "row":
                    row_w, row_h = _row_size(sizes, gap_x)
                    # Reference container width
                    max_width = params.get("max_layout_width", 1000)
                    # Switch to grid when row width exceeds 70% of the reference width, or when 3+ children exceed 45%
                    if (row_w > max_width * 0.7) or (child_count >= 3 and row_w > max_width * 0.45):
                        chosen_layout = "grid"
                
                elif chosen_layout == "column":
                    col_w, col_h = _column_size(sizes, gap_y)
                    # Switch to grid when the column becomes too tall
                    max_height = params.get("max_layout_height", 800)
                    if col_h > max_height * 0.6:
                        chosen_layout = "grid"

        chosen_align = _align_for_layout(chosen_layout, align_policy)
        return chosen_layout, chosen_align

    swimlane_start_map: dict[str, float] = {}

    def swimlane_start_size(container_id: str) -> float:
        if container_id in swimlane_start_map:
            return swimlane_start_map[container_id]
        kind = str(container_map.get(container_id, {}).get("container_kind") or "").lower()
        if kind not in {"swimlane_h", "swimlane_v"}:
            swimlane_start_map[container_id] = 0.0
            return 0.0
        label = label_map.get(container_id, "")
        if not label:
            swimlane_start_map[container_id] = swimlane_start
            return swimlane_start
        size = font_map.get(container_id, params.get("font_size_group", 14))
        
        # Measure the actual title text size
        title_limit = title_wrap_limit if title_wrap else None
        text_w, text_h = estimate_text_box(label, size, 0.0, 0.0, line_height_ratio, title_limit)
        
        # DrawIO naming conventions:
        # - swimlane_h: content flows horizontally, title on top (consumes height)
        # - swimlane_v: content flows vertically, title on the left (consumes width)
        if kind == "swimlane_h":
            # Horizontal swimlane: title on top, needs enough height + padding
            base = max(swimlane_start, text_h + 20, size * 2.4)
        elif kind == "swimlane_v":
            # Vertical swimlane: title on the left, needs enough width + padding
            base = max(swimlane_start, text_w + 20, size * 2.4)
        else:
            base = max(swimlane_start, size * 2.4)
        
        swimlane_start_map[container_id] = base
        return base

    def title_offsets(container_id: str) -> tuple[float, float, float, float]:
        label = label_map.get(container_id, "")
        if not label:
            return 0.0, 0.0, 0.0, 0.0
        size = font_map.get(container_id, params.get("font_size_group", 14))
        title_limit = title_wrap_limit if title_wrap else None
        text_w, text_h = estimate_text_box(label, size, 0.0, 0.0, line_height_ratio, title_limit)
        kind = str(container_map.get(container_id, {}).get("container_kind") or "").lower()
        
        # DrawIO logic: swimlane_h titles sit on top (vertical offset), swimlane_v titles on the left (horizontal offset)
        if kind == "swimlane_h":
            # Horizontal swimlane: title on top, needs a vertical offset
            offset_y = swimlane_start_size(container_id)
            if text_h > offset_y:
                overflow_titles.append(
                    {
                        "container_id": container_id,
                        "title_height": text_h,
                        "available": offset_y,
                        "direction": "top",
                    }
                )
            return 0.0, offset_y, text_w, text_h
        if kind == "swimlane_v":
            # Vertical swimlane: title on the left, needs a horizontal offset
            offset_x = swimlane_start_size(container_id)
            if text_w > offset_x:
                overflow_titles.append(
                    {
                        "container_id": container_id,
                        "title_width": text_w,
                        "available": offset_x,
                        "direction": "left",
                    }
                )
            return offset_x, 0.0, text_w, text_h
        return 0.0, text_h + title_padding, text_w, text_h

    def container_padding(container_id: str) -> tuple[float, float]:
        # First try to read padding from the container's spacing definition
        container = container_map.get(container_id)
        base_pad_x = padding_x
        base_pad_y = padding_y
        
        if container and isinstance(container, dict):
            spacing = container.get("spacing")
            if isinstance(spacing, dict):
                if spacing.get("padding_x") is not None:
                    base_pad_x = float(spacing.get("padding_x"))
                if spacing.get("padding_y") is not None:
                    base_pad_y = float(spacing.get("padding_y"))
        
        # Then adjust by container kind.
        # Note: the swimlane title area is already handled via offset_x/offset_y,
        # so this padding applies to the content area only
        kind = str(container_map.get(container_id, {}).get("container_kind") or "").lower()
        if kind == "swimlane_h":
            # Horizontal swimlane: title area on the left (offset_x), so only moderate
            # right padding is needed, but keep enough top and bottom padding
            return max(10.0, base_pad_x * 0.7), base_pad_y
        if kind == "swimlane_v":
            # Vertical swimlane: title area on top (offset_y), so only moderate
            # bottom padding is needed, but keep enough left and right padding
            return base_pad_x, max(10.0, base_pad_y * 0.7)
        return base_pad_x, base_pad_y

    def measure_node(node_id: str) -> tuple[float, float]:
        if node_id in measure_cache:
            return measure_cache[node_id]
        label = label_map.get(node_id, "")
        font_size = font_map.get(node_id, params.get("font_size_base", 12))
        node_type = str(node_map.get(node_id, {}).get("type") or "").lower()
        if node_type == "text":
            node_wrap = title_wrap_limit if title_wrap else None
        else:
            node_wrap = wrap_limit
        node_pad_y = padding_y if node_type == "text" else max(2.0, padding_y * 0.6)
        
        # Compute the minimum size required by the text (improved estimate_text_box)
        text_w, text_h = estimate_text_box(label, font_size, padding_x, node_pad_y, line_height_ratio, node_wrap)
        
        # Use the same safety margin logic as the drawio export so layout and export
        # agree; this prevents the export from enlarging nodes again and causing
        # overlaps. The factor is a module-level constant shared with the label
        # overflow check
        safety_factor = _text_safety_factor(label, font_size)
        
        # Compute the required minimum size
        min_text_width = text_w * safety_factor
        min_text_height = text_h * safety_factor
        
        # Ensure the minimum size scales with the font size
        min_text_width = max(min_text_width, font_size * 3)
        min_text_height = max(min_text_height, font_size * 1.5)
        
        # Enforce the minimum size
        width = min_text_width
        height = min_text_height
        
        if node_min_w > 0:
            width = max(width, node_min_w)
        if node_min_h > 0:
            height = max(height, node_min_h)
        
        # Check for LLM-provided custom width/height
        node = node_map.get(node_id, {})
        if "width" in node:
            custom_width = float(node["width"])
            # Only use the custom width when it exceeds the minimum width
            if custom_width >= min_text_width:
                width = custom_width
        
        if "height" in node:
            custom_height = float(node["height"])
            if custom_height >= min_text_height:
                height = custom_height
        
        measure_cache[node_id] = (width, height)
        return width, height

    def apply_align_policy(sizes: dict[str, tuple[float, float]], policy: str) -> dict[str, tuple[float, float]]:
        if not sizes:
            return sizes
        max_w = max(w for w, _ in sizes.values())
        max_h = max(h for _, h in sizes.values())
        aligned: dict[str, tuple[float, float]] = {}
        for child_id, (w, h) in sizes.items():
            new_w = max_w if policy in {"uniform_width", "uniform_both"} else w
            new_h = max_h if policy in {"uniform_height", "uniform_both"} else h
            aligned[child_id] = (new_w, new_h)
        return aligned

    measure_in_progress: set[str] = set()

    def measure_container(container_id: str) -> tuple[float, float]:
        if container_id in measure_cache:
            return measure_cache[container_id]
        if container_id in measure_in_progress:
            # Nested containers form a cycle (malformed LLM output): treat in-progress containers as leaves to avoid infinite recursion
            return (0.0, 0.0)
        measure_in_progress.add(container_id)
        container = container_map[container_id]
        layout_type = str(container.get("layout_type") or "grid").lower()
        align_policy = str(container.get("align_policy") or "none").lower()
        children = child_order(children_map.get(container_id, []))
        pad_x, pad_y = container_padding(container_id)
        gap_x = _gap_for(container_id, base_gap_x, axis="x")
        gap_y = _gap_for(container_id, base_gap_y, axis="y")
        child_sizes: dict[str, tuple[float, float]] = {}
        for child_id in children:
            if child_id in node_map:
                child_sizes[child_id] = measure_node(child_id)
            elif child_id in container_map:
                child_sizes[child_id] = measure_container(child_id)
        raw_child_sizes = dict(child_sizes)
        layout_type, align_policy = effective_layout(container_id, layout_type, align_policy, child_sizes)
        child_sizes = apply_align_policy(child_sizes, align_policy)

        plan_entry = grid_plan_map.get(container_id) if grid_plan_map else None
        plan_grid = plan_entry.get("grid") if isinstance(plan_entry, dict) else None
        plan_place = plan_entry.get("place") if isinstance(plan_entry, dict) else None
        layout_mode = plan_entry.get("layout_mode") if isinstance(plan_entry, dict) else None
        use_plan = isinstance(plan_grid, dict) and isinstance(plan_place, dict)
        if bool(container.get("layout_lock")):
            use_plan = False
        
        # For absolute coordinate mode, compute the container bounding box directly
        if layout_mode == "absolute" and isinstance(plan_place, dict):
            # Compute the bounding box of all children
            min_x, min_y = float('inf'), float('inf')
            max_x, max_y = float('-inf'), float('-inf')
            
            for child_id in children:
                child_pos = plan_place.get(child_id, {})
                if not isinstance(child_pos, dict) or "x" not in child_pos or "y" not in child_pos:
                    continue
                    
                x = float(child_pos.get("x", 0))
                y = float(child_pos.get("y", 0))
                w, h = child_sizes.get(child_id, (node_min_w, node_min_h))
                
                min_x = min(min_x, x - w / 2)
                min_y = min(min_y, y - h / 2)
                max_x = max(max_x, x + w / 2)
                max_y = max(max_y, y + h / 2)
            
            # Fall back to the default size when no valid children exist
            if min_x == float('inf'):
                content_w = 800.0
                content_h = 600.0
            else:
                # Consistent with the non-absolute branch below: content covers only the
                # children bounding box; padding is added separately
                content_w = max_x - min_x
                content_h = max_y - min_y

            # Title offsets (swimlane_v titles consume width, swimlane_h titles consume height)
            offset_x, offset_y, title_w, title_h = title_offsets(container_id)
            total_w = content_w + pad_x * 2 + offset_x
            total_h = content_h + pad_y * 2 + offset_y
            if offset_y > 0:
                total_w = max(total_w, title_w + pad_x * 2)
            if offset_x > 0:
                total_h = max(total_h, title_h + pad_y * 2)
            measure_cache[container_id] = (total_w, total_h)
            measure_in_progress.discard(container_id)
            return total_w, total_h

        def grid_dimensions() -> tuple[list[float], list[float]]:
            plan_cols = int(plan_grid.get("cols", 0)) if use_plan else 0
            plan_rows = int(plan_grid.get("rows", 0)) if use_plan else 0
            # No longer restricted by arrow presence (has_edges removed)
            plan_cols = max(1, plan_cols) if plan_cols > 0 else max(1, int(len(children) ** 0.5))
            plan_rows = max(1, plan_rows)

            used_rows = 0
            used_cols = 0
            for child_id in children:
                cell = plan_place.get(child_id) if use_plan else None
                if not isinstance(cell, dict):
                    continue
                r = int(cell.get("r", 0))
                c = int(cell.get("c", 0))
                rs = max(1, int(cell.get("rs", 1)))
                cs = max(1, int(cell.get("cs", 1)))
                used_rows = max(used_rows, r + rs)
                used_cols = max(used_cols, c + cs)

            cols = max(1, min(plan_cols, used_cols or plan_cols))
            rows = max(1, min(plan_rows, used_rows or plan_rows))
            col_units = [0.0 for _ in range(cols)]
            row_units = [0.0 for _ in range(rows)]

            for child_id in children:
                cell = plan_place.get(child_id) if use_plan else None
                if not isinstance(cell, dict):
                    continue
                r = int(cell.get("r", 0))
                c = int(cell.get("c", 0))
                rs = max(1, int(cell.get("rs", 1)))
                cs = max(1, int(cell.get("cs", 1)))
                w, h = child_sizes.get(child_id, (0.0, 0.0))
                unit_w = w / cs
                unit_h = h / rs
                for idx in range(c, min(c + cs, cols)):
                    col_units[idx] = max(col_units[idx], unit_w)
                for idx in range(r, min(r + rs, rows)):
                    row_units[idx] = max(row_units[idx], unit_h)

            fallback_w = max(node_min_w, 1.0)
            fallback_h = max(node_min_h, 1.0)
            if any(col_units):
                non_zero = [w for w in col_units if w > 0]
                fallback_w = sum(non_zero) / len(non_zero)
            if any(row_units):
                non_zero = [h for h in row_units if h > 0]
                fallback_h = sum(non_zero) / len(non_zero)
            col_w = [w if w > 0 else fallback_w for w in col_units]
            row_h = [h if h > 0 else fallback_h for h in row_units]
            return col_w, row_h

        content_w = 0.0
        content_h = 0.0
        if use_plan:
            col_w, row_h = grid_dimensions()
            content_w = sum(col_w) + gap_x * max(0, len(col_w) - 1)
            content_h = sum(row_h) + gap_y * max(0, len(row_h) - 1)
        elif layout_type == "row":
            content_w = sum(w for w, _ in child_sizes.values()) + gap_x * max(0, len(child_sizes) - 1)
            content_h = max((h for _, h in child_sizes.values()), default=0.0)
        elif layout_type == "column":
            content_w = max((w for w, _ in child_sizes.values()), default=0.0)
            content_h = sum(h for _, h in child_sizes.values()) + gap_y * max(0, len(child_sizes) - 1)
        else:
            count = len(child_sizes)
            # Force at most 2 columns
            columns = min(2, int(params.get("grid_columns", 0)) or max(1, min(2, int(count ** 0.5))))
            rows = (count + columns - 1) // columns if columns else 1
            cell_w = max((w for w, _ in child_sizes.values()), default=node_min_w)
            cell_h = max((h for _, h in child_sizes.values()), default=node_min_h)
            content_w = columns * cell_w + gap_x * max(0, columns - 1)
            content_h = rows * cell_h + gap_y * max(0, rows - 1)

        offset_x, offset_y, title_w, title_h = title_offsets(container_id)
        width = content_w + pad_x * 2 + offset_x
        height = content_h + pad_y * 2 + offset_y
        if offset_y > 0:
            width = max(width, title_w + pad_x * 2)
        if offset_x > 0:
            height = max(height, title_h + pad_y * 2)
        measure_cache[container_id] = (width, height)
        measure_in_progress.discard(container_id)
        return width, height

    def compute_child_targets(
        children: list[str],
        child_sizes: dict[str, tuple[float, float]],
        layout_type: str,
        align_policy: str,
    ) -> dict[str, tuple[float, float]]:
        targets = dict(child_sizes)
        if not children:
            return targets

        if layout_type == "row":
            max_h = max((h for _, h in targets.values()), default=0.0)
            for child_id, (w, h) in targets.items():
                new_w = w
                new_h = h
                if align_policy in {"uniform_height", "uniform_both"}:
                    new_h = max_h
                targets[child_id] = (new_w, new_h)
            return targets

        if layout_type == "column":
            max_w = max((w for w, _ in targets.values()), default=0.0)
            for child_id, (w, h) in targets.items():
                new_h = h
                new_w = w
                if align_policy in {"uniform_width", "uniform_both"}:
                    new_w = max_w
                targets[child_id] = (new_w, new_h)
            return targets

        count = len(children)
        # Improved grid column count: adjust dynamically based on content size and
        # available space. Priority: 1. grid_columns param 2. square-root heuristic 3. count-based buckets
        explicit_cols = int(params.get("grid_columns", 0))
        if explicit_cols > 0:
            columns = explicit_cols
        else:
            # Auto column count by item count:
            # 3-4 items use 2 columns, 5-9 use 3, 10+ use 4
            if count <= 2:
                columns = 1
            elif count <= 4:
                columns = 2
            elif count <= 9:
                columns = 3
            else:
                columns = 4
        
        rows = (count + columns - 1) // columns if columns else 1
        cell_w = max((w for w, _ in targets.values()), default=node_min_w)
        cell_h = max((h for _, h in targets.values()), default=node_min_h)
        # Do not force uniform sizes; align_policy handles that
        for child_id in targets:
            targets[child_id] = (cell_w, cell_h)
        return targets

    layout_nodes: dict[str, LayoutNode] = {}
    layout_containers: dict[str, LayoutNode] = {}

    def layout_item(item_id: str, x: float, y: float, target_w: float, target_h: float, allow_shrink: bool = False) -> None:
        if item_id in node_map:
            layout_nodes[item_id] = LayoutNode(x=x, y=y, width=target_w, height=target_h)
            return
        if item_id in container_map:
            layout_container(item_id, x, y, target_w, target_h, allow_shrink=allow_shrink)

    def layout_container(container_id: str, x: float, y: float, target_w: float, target_h: float, allow_shrink: bool = False) -> None:
        min_w, min_h = measure_cache.get(container_id, (0.0, 0.0))
        if not allow_shrink:
            target_w = max(target_w, min_w)
            target_h = max(target_h, min_h)

        layout_containers[container_id] = LayoutNode(x=x, y=y, width=target_w, height=target_h)
        layout_type = str(container_map[container_id].get("layout_type") or "grid").lower()
        align_policy = str(container_map[container_id].get("align_policy") or "none").lower()
        offset_x, offset_y, _, _ = title_offsets(container_id)
        pad_x, pad_y = container_padding(container_id)
        gap_x = _gap_for(container_id, base_gap_x, axis="x")
        gap_y = _gap_for(container_id, base_gap_y, axis="y")

        content_x = x + pad_x + offset_x
        content_y = y + pad_y + offset_y
        content_w = max(0.0, target_w - pad_x * 2 - offset_x)
        content_h = max(0.0, target_h - pad_y * 2 - offset_y)

        children = child_order(children_map.get(container_id, []))
        if not children:
            return

        child_sizes: dict[str, tuple[float, float]] = {}
        for child_id in children:
            if child_id in node_map:
                child_sizes[child_id] = measure_node(child_id)
            elif child_id in container_map:
                child_sizes[child_id] = measure_container(child_id)
        raw_child_sizes = dict(child_sizes)
        layout_type, align_policy = effective_layout(container_id, layout_type, align_policy, child_sizes)
        child_sizes = apply_align_policy(child_sizes, align_policy)
        plan_entry = grid_plan_map.get(container_id) if grid_plan_map else None
        plan_grid = plan_entry.get("grid") if isinstance(plan_entry, dict) else None
        plan_place = plan_entry.get("place") if isinstance(plan_entry, dict) else None
        layout_mode = plan_entry.get("layout_mode") if isinstance(plan_entry, dict) else None
        use_plan = isinstance(plan_grid, dict) and isinstance(plan_place, dict)
        if bool(container_map.get(container_id, {}).get("layout_lock")):
            use_plan = False
        
        # For absolute coordinate mode, place children directly by coordinates
        if layout_mode == "absolute" and isinstance(plan_place, dict):
            # Absolute coordinates denote node centers; place children using them directly
            for child_id in children:
                child_pos = plan_place.get(child_id, {})
                if not isinstance(child_pos, dict) or "x" not in child_pos or "y" not in child_pos:
                    continue
                
                # Coordinates in grid_plan are absolute node centers
                center_x = float(child_pos["x"])
                center_y = float(child_pos["y"])
                w, h = child_sizes.get(child_id, (node_min_w, node_min_h))
                
                # DrawIO uses top-left coordinates, so convert:
                # top-left = center - (width/2, height/2),
                # then add the container offset
                left_x = content_x + center_x - w / 2
                top_y = content_y + center_y - h / 2
                
                layout_item(child_id, left_x, top_y, w, h)
            
            return

        def grid_layout(target_content_w: float, target_content_h: float) -> tuple[list[float], list[float], dict[str, tuple[float, float]]]:
            plan_cols = int(plan_grid.get("cols", 0)) if use_plan else 0
            plan_rows = int(plan_grid.get("rows", 0)) if use_plan else 0
            
            # Arrow restriction removed; all containers may use multi-column layouts
            plan_cols = max(1, plan_cols)
            plan_rows = max(1, plan_rows)

            used_rows = 0
            used_cols = 0
            for child_id in children:
                cell = plan_place.get(child_id) if use_plan else None
                if not isinstance(cell, dict):
                    continue
                r = int(cell.get("r", 0))
                c = int(cell.get("c", 0))
                rs = max(1, int(cell.get("rs", 1)))
                cs = max(1, int(cell.get("cs", 1)))
                used_rows = max(used_rows, r + rs)
                used_cols = max(used_cols, c + cs)

            # Use rows/cols from the plan
            rows = max(1, min(plan_rows, used_rows or plan_rows))
            cols = max(1, min(plan_cols, used_cols or plan_cols))
            col_units = [0.0 for _ in range(cols)]
            row_units = [0.0 for _ in range(rows)]

            # Compute each child's size normally
            for child_id in children:
                    cell = plan_place.get(child_id) if use_plan else None
                    if not isinstance(cell, dict):
                        continue
                    r = int(cell.get("r", 0))
                    c = int(cell.get("c", 0))
                    rs = max(1, int(cell.get("rs", 1)))
                    cs = max(1, int(cell.get("cs", 1)))
                    w, h = child_sizes.get(child_id, (0.0, 0.0))
                    unit_w = w / cs
                    unit_h = h / rs
                    for idx in range(c, min(c + cs, cols)):
                        col_units[idx] = max(col_units[idx], unit_w)
                    for idx in range(r, min(r + rs, rows)):
                        row_units[idx] = max(row_units[idx], unit_h)

            fallback_w = max(node_min_w, 1.0)
            fallback_h = max(node_min_h, 1.0)
            if any(col_units):
                non_zero = [w for w in col_units if w > 0]
                fallback_w = sum(non_zero) / len(non_zero)
            if any(row_units):
                non_zero = [h for h in row_units if h > 0]
                fallback_h = sum(non_zero) / len(non_zero)

            col_w = [w if w > 0 else fallback_w for w in col_units]
            row_h = [h if h > 0 else fallback_h for h in row_units]
            base_w = sum(col_w) + gap_x * max(0, cols - 1)
            base_h = sum(row_h) + gap_y * max(0, rows - 1)

            scale_x = target_content_w / base_w if base_w > 0 else 1.0
            scale_y = target_content_h / base_h if base_h > 0 else 1.0
            col_w = [w * scale_x for w in col_w]
            row_h = [h * scale_y for h in row_h]

            targets: dict[str, tuple[float, float]] = {}
            
            # Assign target sizes to each child
            for child_id in children:
                    cell = plan_place.get(child_id) if use_plan else None
                    if not isinstance(cell, dict):
                        continue
                    r = int(cell.get("r", 0))
                    c = int(cell.get("c", 0))
                    rs = int(cell.get("rs", 1))
                    cs = int(cell.get("cs", 1))
                    if r < 0 or c < 0 or r + rs > rows or c + cs > cols:
                        continue
                    span_w = sum(col_w[c : c + cs]) + gap_x * max(0, cs - 1)
                    span_h = sum(row_h[r : r + rs]) + gap_y * max(0, rs - 1)
                    targets[child_id] = (span_w, span_h)
                    min_w, min_h = raw_child_sizes.get(child_id, child_sizes.get(child_id, (0.0, 0.0)))
                    if min_w > span_w or min_h > span_h:
                        overflow_items.append(
                            {
                                "container_id": container_id,
                                "child_id": child_id,
                                "min_width": min_w,
                                "min_height": min_h,
                                "target_width": span_w,
                                "target_height": span_h,
                            }
                        )
            return col_w, row_h, targets

        targets = compute_child_targets(children, child_sizes, layout_type, align_policy)

        def record_overflow(targets_map: dict[str, tuple[float, float]]) -> bool:
            needs_shrink = False
            for child_id, (tw, th) in targets_map.items():
                min_w, min_h = raw_child_sizes.get(child_id, (0.0, 0.0))
                if min_w > tw or min_h > th:
                    needs_shrink = True
                    overflow_items.append(
                        {
                            "container_id": container_id,
                            "child_id": child_id,
                            "min_width": min_w,
                            "min_height": min_h,
                            "target_width": tw,
                            "target_height": th,
                        }
                    )
            return needs_shrink

        def needs_shrink_only(targets_map: dict[str, tuple[float, float]]) -> bool:
            for child_id, (tw, th) in targets_map.items():
                min_w, min_h = raw_child_sizes.get(child_id, (0.0, 0.0))
                if min_w > tw or min_h > th:
                    return True
            return False

        def scale_targets(
            targets_map: dict[str, tuple[float, float]],
            layout_kind: str,
        ) -> tuple[dict[str, tuple[float, float]], bool]:
            if not targets_map:
                return targets_map, False
            count = len(targets_map)
            if layout_kind == "row":
                base_sum_w = sum(w for w, _ in targets_map.values())
                base_max_h = max(h for _, h in targets_map.values())
                avail_w = content_w - gap_x * max(0, count - 1)
                avail_h = content_h
                scale_x = avail_w / base_sum_w if base_sum_w > 0 and avail_w > 0 else 1.0
                scale_y = avail_h / base_max_h if base_max_h > 0 and avail_h > 0 else 1.0
                scaled = {
                    child_id: (w * scale_x, h * scale_y)
                    for child_id, (w, h) in targets_map.items()
                }
                return scaled, scale_x < 1.0 or scale_y < 1.0
            if layout_kind == "column":
                base_sum_h = sum(h for _, h in targets_map.values())
                base_max_w = max(w for w, _ in targets_map.values())
                avail_h = content_h - gap_y * max(0, count - 1)
                avail_w = content_w
                scale_y = avail_h / base_sum_h if base_sum_h > 0 and avail_h > 0 else 1.0
                scale_x = avail_w / base_max_w if base_max_w > 0 and avail_w > 0 else 1.0
                scaled = {
                    child_id: (w * scale_x, h * scale_y)
                    for child_id, (w, h) in targets_map.items()
                }
                return scaled, scale_x < 1.0 or scale_y < 1.0
            if layout_kind == "grid":
                # Auto-compute a reasonable column count from the item count (arrow restriction removed)
                columns = int(params.get("grid_columns", 0)) or max(1, int(count ** 0.5))
                rows = (count + columns - 1) // columns if columns else 1
                base_cell_w = max((w for w, _ in targets_map.values()), default=node_min_w)
                base_cell_h = max((h for _, h in targets_map.values()), default=node_min_h)
                base_grid_w = base_cell_w * columns + gap_x * max(0, columns - 1)
                base_grid_h = base_cell_h * rows + gap_y * max(0, rows - 1)
                scale_x = content_w / base_grid_w if base_grid_w > 0 and content_w > 0 else 1.0
                scale_y = content_h / base_grid_h if base_grid_h > 0 and content_h > 0 else 1.0
                cell_w = base_cell_w * scale_x
                cell_h = base_cell_h * scale_y
                scaled = {child_id: (cell_w, cell_h) for child_id in targets_map}
                return scaled, scale_x < 1.0 or scale_y < 1.0
            return targets_map, False

        if use_plan:
            col_w, row_h, targets = grid_layout(content_w, content_h)
            shrink_children = needs_shrink_only(targets)
            
            # Container horizontal centerline used for center alignment
            container_center_x = content_x + content_w / 2.0
            
            # Handle single-column and multi-column layouts uniformly
            if len(col_w) == 1:
                # Single column: center all nodes on the container centerline
                cursor_y = content_y
                for idx, child_id in enumerate(children):
                    if child_id not in targets:
                        continue
                    w, h = targets[child_id]
                    child_x = container_center_x - w / 2.0
                    child_y = cursor_y
                    layout_item(child_id, child_x, child_y, w, h, allow_shrink=shrink_children)
                    cursor_y += h + gap_y
            else:
                    # Multi-column: use the original grid placement logic
                    for child_id in children:
                        cell = plan_place.get(child_id) if use_plan else None
                        if not isinstance(cell, dict):
                            continue
                        r = int(cell.get("r", 0))
                        c = int(cell.get("c", 0))
                        if child_id not in targets:
                            continue
                        child_x = content_x + sum(col_w[:c]) + gap_x * c
                        child_y = content_y + sum(row_h[:r]) + gap_y * r
                        w, h = targets[child_id]
                        layout_item(child_id, child_x, child_y, w, h, allow_shrink=shrink_children)
        elif layout_type == "row":
            targets, shrink_children = scale_targets(targets, "row")
            shrink_children = record_overflow(targets) or shrink_children
            cursor_x = content_x
            for child_id in children:
                w, h = targets[child_id]
                layout_item(child_id, cursor_x, content_y, w, h, allow_shrink=shrink_children)
                cursor_x += w + gap_x
        elif layout_type == "column":
            targets, shrink_children = scale_targets(targets, "column")
            shrink_children = record_overflow(targets) or shrink_children
            cursor_y = content_y
            # Force absolute centering: compute the container's horizontal center
            container_center_x = content_x + content_w / 2.0
            for child_id in children:
                w, h = targets[child_id]
                # Center each child on the container's center point
                child_x = container_center_x - w / 2.0
                layout_item(child_id, child_x, cursor_y, w, h, allow_shrink=shrink_children)
                cursor_y += h + gap_y
        else:
            targets, shrink_children = scale_targets(targets, "grid")
            shrink_children = record_overflow(targets) or shrink_children
            count = len(children)
            # Improved grid column count
            explicit_cols = int(params.get("grid_columns", 0))
            if explicit_cols > 0:
                columns = explicit_cols
            else:
                # Adjust the column count by item count and available width
                if count <= 2:
                    columns = 1
                elif count <= 4:
                    columns = 2
                elif count <= 9:
                    columns = 3
                else:
                    columns = min(4, max(2, int(count ** 0.5)))
            
            # Compute per-column widths
            col_widths = []
            for col_idx in range(columns):
                col_items = [child_id for idx, child_id in enumerate(children) if idx % columns == col_idx]
                if col_items:
                    col_max_w = max(targets.get(child_id, (node_min_w, node_min_h))[0] for child_id in col_items)
                    col_widths.append(col_max_w)
                else:
                    col_widths.append(0)
            
            # Prevent container overflow: check the total width
            total_grid_w = sum(col_widths) + gap_x * max(0, columns - 1)
            scaled_down = False
            if total_grid_w > content_w and content_w > 0:
                # Scale the column widths
                scale_factor = content_w / total_grid_w
                col_widths = [w * scale_factor for w in col_widths]
                scaled_down = True

            # Place the children
            positions = {}  # Track placed positions for collision detection
            for idx, child_id in enumerate(children):
                row = idx // columns
                col = idx % columns
                w, h = targets.get(child_id, (node_min_w, node_min_h))

                # Compute positions using per-column widths
                child_x = content_x + sum(col_widths[:col]) + gap_x * col
                child_y = content_y + row * (h + gap_y)

                # When column widths are scaled, let children shrink too to avoid horizontal overflow and overlapping columns
                layout_item(child_id, child_x, child_y, w, h, allow_shrink=shrink_children or scaled_down)
                positions[child_id] = (child_x, child_y, w, h)

    def _root_containers() -> list[str]:
        # All top-level containers (no parent); normal single-root diagrams have one, behavior unchanged
        return [cid for cid, parent in parents.items() if parent is None]

    def _top_level_nodes() -> list[str]:
        # Top-level nodes without a parent: empty container_id or one pointing to a missing container
        result: list[str] = []
        for nid, node in node_map.items():
            cid = node.get("container_id")
            if not cid or cid not in container_map:
                result.append(nid)
        return result

    root_container_ids = _root_containers()
    top_node_ids = _top_level_nodes()
    if not root_container_ids and not top_node_ids:
        return {
            "layout": LayoutResult(nodes={}, containers={}, parents=parents, width=0, height=0).to_dict(),
            "labels": label_map,
            "fonts": font_map,
            "params": params,
        }

    if len(root_container_ids) == 1 and not top_node_ids:
        # Single root: keep the original behavior
        root_id = root_container_ids[0]
        measure_container(root_id)
        root_w, root_h = measure_cache[root_id]
        layout_container(root_id, margin, margin, root_w, root_h)
    else:
        # Multiple roots (several top-level containers or parentless top-level nodes):
        # arrange all top-level items as children of an implicit root in a column
        # (vertical stacking with gaps, horizontally centered), so that not just the
        # first root but every top-level subtree gets laid out
        measured_roots: list[tuple[str, float, float]] = []
        for cid in root_container_ids:
            measure_container(cid)
            w, h = measure_cache[cid]
            measured_roots.append((cid, w, h))
        for nid in top_node_ids:
            w, h = measure_node(nid)
            measured_roots.append((nid, w, h))
        column_w = max(w for _, w, _ in measured_roots)
        cursor_y = margin
        for item_id, w, h in measured_roots:
            item_x = margin + (column_w - w) / 2.0
            if item_id in container_map:
                layout_container(item_id, item_x, cursor_y, w, h)
            else:
                layout_nodes[item_id] = LayoutNode(x=item_x, y=cursor_y, width=w, height=h)
            cursor_y += h + base_gap_y

    label_overflow: list[dict[str, Any]] = []
    for node_id, node in layout_nodes.items():
        label = label_map.get(node_id, "")
        if not label:
            continue
        font_size = font_map.get(node_id, params.get("font_size_base", 12))
        node_type = str(node_map.get(node_id, {}).get("type") or "").lower()
        if node_type == "text":
            node_wrap = title_wrap_limit if title_wrap else None
        else:
            node_wrap = wrap_limit
        node_pad_y = padding_y if node_type == "text" else max(2.0, padding_y * 0.6)
        
        # Compute the required text size with the improved estimate_text_box
        text_w, text_h = estimate_text_box(label, font_size, padding_x, node_pad_y, line_height_ratio, node_wrap)
        
        # Safety factor shared with measure_node (otherwise the check would almost never trigger)
        safety_factor = _text_safety_factor(label, font_size)
        safe_text_w = text_w * safety_factor
        safe_text_h = text_h * safety_factor
        
        # Check whether the text overflows the box
        if safe_text_w > node.width or safe_text_h > node.height:
            # Record the overflow
            label_overflow.append(
                {
                    "id": node_id,
                    "kind": "node",
                    "text_width": safe_text_w,
                    "text_height": safe_text_h,
                    "box_width": node.width,
                    "box_height": node.height,
                }
            )
            
            # Auto-resize the node to avoid text overflow
            # Compute the required size increase
            width_needed = max(0, safe_text_w - node.width)
            height_needed = max(0, safe_text_h - node.height)
            
            if width_needed > 0 or height_needed > 0:
                # Resize the node
                new_width = node.width + width_needed
                new_height = node.height + height_needed
                
                # Update the node size in the layout
                layout_nodes[node_id] = LayoutNode(
                    x=node.x,
                    y=node.y,
                    width=new_width,
                    height=new_height
                )
                
                # Update measure_cache for later use
                measure_cache[node_id] = (new_width, new_height)
                
                # Record the adjustment info
                label_overflow[-1]["adjusted"] = True
                label_overflow[-1]["new_width"] = new_width
                label_overflow[-1]["new_height"] = new_height

    for container_id, box in layout_containers.items():
        if container_id == "0" or container_map.get(container_id, {}).get("container_kind") == "root":
            continue
        label = label_map.get(container_id, "")
        if not label:
            continue
        font_size = font_map.get(container_id, params.get("font_size_group", 14))
        kind = str(container_map.get(container_id, {}).get("container_kind") or "").lower()
        pad_x, pad_y = container_padding(container_id)
        title_limit = title_wrap_limit if title_wrap else None
        text_w, text_h = estimate_text_box(label, font_size, 0.0, 0.0, line_height_ratio, title_limit)
        if kind == "swimlane_h":
            avail_w = min(swimlane_start_size(container_id), max(0.0, box.width - pad_x * 2))
            avail_h = max(0.0, box.height - pad_y * 2)
        elif kind == "swimlane_v":
            avail_w = max(0.0, box.width - pad_x * 2)
            avail_h = min(swimlane_start_size(container_id), max(0.0, box.height - pad_y * 2))
        else:
            offset_y = title_offsets(container_id)[1]
            avail_w = max(0.0, box.width - pad_x * 2)
            avail_h = max(0.0, min(offset_y - title_padding, box.height - pad_y * 2))
        if text_w > avail_w or text_h > avail_h:
            label_overflow.append(
                {
                    "id": container_id,
                    "kind": "container_title",
                    "text_width": text_w,
                    "text_height": text_h,
                    "box_width": avail_w,
                    "box_height": avail_h,
                }
            )

    # Overlap detection and resolution
    def detect_and_resolve_overlaps(nodes_dict: dict[str, LayoutNode], min_spacing: float = 0) -> dict[str, LayoutNode]:
        """Detect and resolve node overlaps."""
        if not nodes_dict:
            return nodes_dict
        
        # Convert the dict to a list for processing
        node_items = list(nodes_dict.items())
        resolved = False
        max_iterations = 20  # At most 20 iterations
        iteration = 0
        
        # Use the actual gap values as the minimum spacing
        actual_min_spacing = max(min_spacing, base_gap_x * 0.5, base_gap_y * 0.5)
        
        while not resolved and iteration < max_iterations:
            resolved = True
            iteration += 1
            
            for i in range(len(node_items)):
                node_id_i, node_i = node_items[i]

                for j in range(i + 1, len(node_items)):
                    node_id_j, node_j = node_items[j]

                    # Only push siblings within the same parent container;
                    # nodes in different swimlanes/containers do not affect each other
                    parent_i = str(node_map.get(node_id_i, {}).get("container_id") or "")
                    parent_j = str(node_map.get(node_id_j, {}).get("container_id") or "")
                    if parent_i != parent_j:
                        continue

                    # Check for overlap or insufficient spacing
                    if is_overlapping(node_i, node_j, actual_min_spacing):
                        # Resolve the overlap: move the second node
                        resolve_overlap(node_i, node_j, actual_min_spacing)
                        resolved = False
        
        return nodes_dict
    
    def is_overlapping(node1: LayoutNode, node2: LayoutNode, safe_margin: float) -> bool:
        """Check whether two nodes overlap or are too close."""
        # Bounds of both nodes
        x1_min, x1_max = node1.x, node1.x + node1.width
        y1_min, y1_max = node1.y, node1.y + node1.height
        x2_min, x2_max = node2.x, node2.x + node2.width
        y2_min, y2_max = node2.y, node2.y + node2.height
        
        # Check for overlap or proximity (including the safety margin)
        return not (x1_max + safe_margin <= x2_min or 
                   x2_max + safe_margin <= x1_min or
                   y1_max + safe_margin <= y2_min or
                   y2_max + safe_margin <= y1_min)
    
    def resolve_overlap(node1: LayoutNode, node2: LayoutNode, min_spacing: float) -> None:
        """Resolve node overlap: move node2 away from node1."""
        # Distance between the node centers
        center1_x = node1.x + node1.width / 2
        center1_y = node1.y + node1.height / 2
        center2_x = node2.x + node2.width / 2
        center2_y = node2.y + node2.height / 2
        
        dx = center2_x - center1_x
        dy = center2_y - center1_y
        
        # Choose the move direction from the center delta
        if abs(dx) > abs(dy):
            # Mostly horizontal overlap: move horizontally
            if dx > 0:
                # node2 is right of node1: move right
                node2.x = node1.x + node1.width + min_spacing
            else:
                # node2 is left of node1: move left
                node2.x = node1.x - node2.width - min_spacing
        else:
            # Mostly vertical overlap: move vertically
            if dy > 0:
                # node2 is below node1: move down
                node2.y = node1.y + node1.height + min_spacing
            else:
                # node2 is above node1: move up
                node2.y = node1.y - node2.height - min_spacing
        
        # Keep nodes from moving to negative coordinates
        node2.x = max(margin, node2.x)
        node2.y = max(margin, node2.y)
    
    # Run overlap detection and resolution on all nodes.
    # Use a larger minimum spacing to keep nodes well separated
    min_node_spacing = min(base_gap_x, base_gap_y) * 0.8
    layout_nodes = detect_and_resolve_overlaps(layout_nodes, min_node_spacing)
    
    # Center only root-level nodes so nodes inside child containers are not shifted out of bounds
    root_level_nodes = [
        (node_id, node)
        for node_id, node in layout_nodes.items()
        if str(node_map.get(node_id, {}).get("container_id") or "") in {"", "0"}
    ]
    if root_level_nodes:
        min_node_x = min(node.x for _, node in root_level_nodes)
        max_node_right = max(node.x + node.width for _, node in root_level_nodes)
        nodes_current_center = (min_node_x + max_node_right) / 2.0
        if "0" in layout_containers:
            root_container = layout_containers["0"]
            container_center_x = root_container.x + root_container.width / 2.0
        else:
            container_center_x = nodes_current_center
        offset_x = container_center_x - nodes_current_center
        for _, node in root_level_nodes:
            node.x += offset_x

    def _container_content_bounds(container_id: str) -> tuple[float, float, float, float] | None:
        if container_id not in layout_containers:
            return None
        container_box = layout_containers[container_id]
        offset_x, offset_y, _, _ = title_offsets(container_id)
        pad_x, pad_y = container_padding(container_id)
        content_x = container_box.x + pad_x + offset_x
        content_y = container_box.y + pad_y + offset_y
        content_w = max(0.0, container_box.width - pad_x * 2 - offset_x)
        content_h = max(0.0, container_box.height - pad_y * 2 - offset_y)
        return content_x, content_y, content_w, content_h

    def _clamp_item_to_parent(item_id: str, item: LayoutNode, parent_id: str | None) -> None:
        if not parent_id:
            return
        bounds = _container_content_bounds(parent_id)
        if not bounds:
            return
        content_x, content_y, content_w, content_h = bounds
        if content_w <= 0.0 or content_h <= 0.0:
            return
        if item.width > content_w:
            item.x = content_x
        else:
            item.x = min(max(item.x, content_x), content_x + content_w - item.width)
        if item.height > content_h:
            item.y = content_y
        else:
            item.y = min(max(item.y, content_y), content_y + content_h - item.height)

    # Clamp nodes and containers to their parent's content area
    for node_id, node in layout_nodes.items():
        parent_id = node_map.get(node_id, {}).get("container_id")
        _clamp_item_to_parent(node_id, node, parent_id)

    for container_id, container in layout_containers.items():
        if container_id == "0":
            continue
        parent_id = parents.get(container_id)
        _clamp_item_to_parent(container_id, container, parent_id)
    
    # Recompute the canvas size (nodes may have been moved)
    max_x = 0.0
    max_y = 0.0
    for node in list(layout_nodes.values()) + list(layout_containers.values()):
        max_x = max(max_x, node.x + node.width)
        max_y = max(max_y, node.y + node.height)

    result = LayoutResult(
        nodes=layout_nodes,
        containers=layout_containers,
        parents=parents,
        width=max_x + margin,
        height=max_y + margin,
    )
    return {
        "layout": result.to_dict(),
        "labels": label_map,
        "fonts": font_map,
        "swimlane_start": swimlane_start_map,
        "grid_plan": grid_plan,
        "overflow": {
            "items": overflow_items,
            "titles": overflow_titles,
            "labels": label_overflow,
        },
        "params": params,
    }
