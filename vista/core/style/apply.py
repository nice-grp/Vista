"""Style application module

Generates style strings for DrawIO elements, including:
- Node styles (color, font, alignment)
- Container styles (including swimlanes)
- Swimlane background styles
- Color computation (fill, border, text colors)
"""
from __future__ import annotations

import re
from typing import Any

from vista.core.style.palette import adjust_color, luminance, pick_fill_color

# Match the first number in a string, to parse LLM output like "1.5px"
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _as_int(value: Any, default: int | None = None) -> int | None:
    # Robust integer conversion: the LLM may emit 1/0, "yes", "true", "1.5px", etc.
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(round(value))
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "yes", "on", "bold"):
            return 1
        if text in ("false", "no", "off", "none", ""):
            return 0
        match = _NUMBER_RE.search(text)
        if match:
            return int(round(float(match.group(0))))
    return default


def _as_float(value: Any, default: float | None = None) -> float | None:
    # Robust float conversion: supports "0.9", "1.5px", etc.; returns default on failure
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


def _truthy(value: Any) -> bool:
    # Robust truthiness check: the LLM may emit 1/0, "bold", "yes", "true", etc.
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on", "bold", "italic"):
            return True
        if text in ("0", "false", "no", "off", "none", ""):
            return False
        # Other numeric strings (e.g., "2") are judged by value
        try:
            return float(text) != 0
        except ValueError:
            return False
    return bool(value)


def _style_dict_to_string(style: dict[str, Any], wrap: bool = True) -> str:
    # Convert a style dict into a DrawIO-format style string
    parts = []
    for key, value in style.items():
        parts.append(f"{key}={value}")
    parts.append("html=1")
    parts.append("whiteSpace=wrap" if wrap else "whiteSpace=nowrap")
    return ";".join(parts)


def text_color_for(fill: str) -> str:
    # Pick an appropriate text color (dark or light) based on the background color
    return "#0F172A" if luminance(fill) > 0.65 else "#FFFFFF"


def style_for_node(
    fill: str,
    font_size: float,
    is_text: bool,
    wrap: bool,
    shape: str | None = None,
    rounded: int | None = None,
    stroke_color: str | None = None,
    stroke_width: float | None = None,
    opacity: float | None = None,
    shadow: int | None = None,
    dashed: int | None = None,
    font_color: str | None = None,
    font_bold: int | None = None,
    font_italic: int | None = None,
    rotation: int | None = None,
) -> str:
    style = {
        # "rounded" may arrive as a string like "yes"; convert robustly with _as_int
        "rounded": str(_as_int(rounded, 0)),
        "fontSize": str(int(font_size)),
    }

    # Support custom shapes (rect, circle, diamond, hexagon, triangle, etc.)
    shape_to_drawio = {
        "rect": "rectangle",
        "rectangle": "rectangle",
        "circle": "ellipse",
        "ellipse": "ellipse",
        "diamond": "rhombus",
        "rhombus": "rhombus",
        "hexagon": "hexagon",
        "triangle": "triangle",
        "trapezoid": "trapezoid",
        "parallelogram": "parallelogram",
        "folder": "folder",
        "cloud": "cloud",
        "cylinder": "cylinder",
        "document": "document",
        "actor": "actor",
    }

    # Thick arrow shape (text-friendly block arrow)
    arrow_shapes = {"arrow", "block_arrow", "blockarrow", "thick_arrow", "arrow_block"}

    if shape:
        shape_key = shape.lower().replace(" ", "_").replace("-", "_")
        if shape_key in arrow_shapes:
            # Prefer block arrow stencil for better compatibility
            style["shape"] = "mxgraph.arrows2.blockArrow"
            style["direction"] = "east"
        elif shape_key in shape_to_drawio:
            style["shape"] = shape_to_drawio[shape_key]
    
    if is_text:
        style.update({
            "fillColor": "none",
            "strokeColor": "none",
            "fontColor": "#0F172A",
            "align": "center",
            "verticalAlign": "middle",
        })
    else:
        style.update({
            "fillColor": fill,
            "strokeColor": stroke_color if stroke_color else adjust_color(fill, -0.25),
            "fontColor": text_color_for(fill),
            "align": "center",
            "verticalAlign": "middle",
        })
        
        # If a stroke width was specified, add it to the style
        if stroke_width is not None:
            stroke_width_val = _as_float(stroke_width)
            if stroke_width_val is not None:
                style["strokeWidth"] = str(stroke_width_val)

    # Opacity (0-1); DrawIO uses 0-100
    if opacity is not None:
        opacity_val = _as_float(opacity)
        if opacity_val is not None:
            opacity_val = max(0.0, min(1.0, opacity_val))
            style["opacity"] = str(int(round(opacity_val * 100)))

    # Shadow (0 or 1)
    if shadow is not None:
        shadow_val = _as_int(shadow, 0)
        style["shadow"] = str(shadow_val)

    # Dashed border (0 or 1)
    if dashed is not None:
        dashed_val = _as_int(dashed, 0)
        style["dashed"] = str(dashed_val)

    # Font color override
    if font_color:
        style["fontColor"] = str(font_color)

    # Font style: bold=1, italic=2 (guard against LLM string values like "bold" via _truthy)
    if font_bold is not None or font_italic is not None:
        bold_flag = 1 if _truthy(font_bold) else 0
        italic_flag = 2 if _truthy(font_italic) else 0
        style["fontStyle"] = str(bold_flag + italic_flag)

    # Rotation angle
    if rotation is not None:
        rotation_val = _as_int(rotation, 0)
        style["rotation"] = str(rotation_val)
    
    return _style_dict_to_string(style, wrap=wrap)


def style_for_container(
    font_size: float,
    is_swimlane: bool,
    horizontal: bool,
    start_size: float,
    wrap: bool,
    title_align_top: bool = True,
    title_spacing: float | None = None,
) -> str:
    style = {
        "rounded": "0",
        "fontSize": str(int(font_size)),
        "align": "center",
        "verticalAlign": "middle",
        "strokeColor": "none",
        "fillColor": "none",
    }
    if not is_swimlane and title_align_top:
        style["verticalAlign"] = "top"
        if title_spacing is not None:
            style["spacingTop"] = str(int(title_spacing))
    if is_swimlane:
        style.update({
            "shape": "swimlane",
            "startSize": str(int(start_size)),
            "horizontal": "1" if horizontal else "0",
            "swimlaneFillColor": "none",
            "swimlaneLine": "0",
        })
    return _style_dict_to_string(style, wrap=wrap)


def style_for_swimlane_bg(fill: str) -> str:
    style = {
        "rounded": "0",
        "fillColor": fill,
        "strokeColor": "none",
        "align": "center",
        "verticalAlign": "middle",
    }
    return _style_dict_to_string(style, wrap=False)


def resolve_fill(
    root_index: int,
    depth: int,
) -> str:
    return pick_fill_color(root_index, depth)


def build_edge_style(
    link_type: str | None = None,
    arrow_style: str | None = None,
    line_style: str | None = None,
    line_color: str | None = None,
    arrow_start: str | None = None,
    line_width: float | None = None,
    curved: int | None = None,
    opacity: float | None = None,
) -> str:
    """Build a DrawIO edge style string

    Supports edge style parameters customized by the LLM:
    - link_type: "dir" (directed), "undir" (undirected), "loose" (loose connection)
    - arrow_style: "classicThin", "classic", "block", "open", "oval", "diamond", etc.
    - line_style: "solid", "dashed", "dotted"
    - line_color: hex color, e.g. "#FF0000"

    Args:
        link_type: edge type (from edge["link"])
        arrow_style: arrow type, defaults to "classicThin"
        line_style: line style, defaults to "solid"
        line_color: line color, defaults to black "#000000"

    Returns:
        A DrawIO-format edge style string
    """
    # Normalize parameters
    link_type = (link_type or "dir").lower()
    arrow_style_raw = str(arrow_style or "classicThin").strip()
    line_style = (line_style or "solid").lower()
    line_color = line_color or "#000000"
    arrow_start = str(arrow_start).strip() if isinstance(arrow_start, str) else None
    if curved is None:
        curved = 1

    if curved is not None:
        # The LLM may emit "yes"/"true"/1 variants; check robustly as strings to avoid int() raising
        curved_on = str(curved).strip().lower() in ("1", "true", "yes")
    else:
        curved_on = False

    arrow_map = {
        "classicthin": "classicThin",
        "classic": "classic",
        "block": "block",
        "open": "open",
        "oval": "oval",
        "diamond": "diamond",
        "none": "none",
    }
    arrow_style_key = arrow_style_raw.lower()
    arrow_style = arrow_map.get(arrow_style_key, arrow_style_raw)
    if link_type != "loose" and (not arrow_style or arrow_style_key == "none"):
        arrow_style = "classicThin"
    
    # Build the base style - default to curved edges to avoid orthogonal routing
    parts = [
        "html=1",
        "edgeStyle=curvedEdgeStyle",
        "rounded=0",
    ]
    if curved_on:
        parts.append("curved=1")
    
    # Set the arrows according to the link type
    if link_type == "undir":
        # Undirected edge: arrows on both ends
        parts.append(f"startArrow={arrow_style}")
        parts.append("startFill=1")
        parts.append(f"endArrow={arrow_style}")
        parts.append("endFill=1")
    elif link_type == "loose":
        # Loose connection: dashed with no arrows
        parts.append("startArrow=none")
        parts.append("endArrow=none")
        parts.append("dashed=1")
        line_style = "dashed"  # force dashed
    else:  # link_type == "dir" or anything else; directed by default
        # Directed edge: arrow only at the target, none at the source
        parts.append("startArrow=none")
        parts.append(f"endArrow={arrow_style}")
        parts.append("endFill=1")

    # If a start arrow was explicitly specified, it overrides the default behavior
    if arrow_start is not None:
        arrow_start_key = arrow_start.lower()
        start_arrow = arrow_map.get(arrow_start_key, arrow_start)
        parts.append(f"startArrow={start_arrow}")
        if start_arrow.lower() != "none":
            parts.append("startFill=1")
    
    # Apply the line style
    if line_style == "dashed":
        parts.append("dashed=1")
    elif line_style == "dotted":
        parts.append("dashed=1")
        parts.append("dashPattern=1 3")

    # Line width
    if line_width is not None:
        line_width_val = _as_float(line_width)
        if line_width_val is not None:
            parts.append(f"strokeWidth={line_width_val}")

    # Apply the line color
    if line_color:
        parts.append(f"strokeColor={line_color}")

    # Opacity (0-1); DrawIO uses 0-100
    if opacity is not None:
        opacity_val = _as_float(opacity)
        if opacity_val is not None:
            opacity_val = max(0.0, min(1.0, opacity_val))
            parts.append(f"opacity={int(round(opacity_val * 100))}")
    
    return ";".join(parts) + ";"
