"""Container style rules module

Generate appropriate style rules for containers based on their depth and selected scheme.
Supported schemes:
- swimlane_alt: Alternately use horizontal and vertical swimlanes
- llm: LLM-generated styles
- group: Simple grouping
"""
from __future__ import annotations

from typing import Any


def resolve_container_style(depth: int, scheme: str, root_layout: str = "v") -> dict[str, Any]:
    # Parse container style based on depth and scheme
    # Returns: Dictionary containing container_kind, layout_type, align_policy
    
    # "none"/"flat" scheme: Do not create visible containers
    # Used for edge-dominated directed graphs (state machines, flowcharts, etc.) to avoid
    # containers interfering with tree layout
    if scheme in ("none", "flat"):
        return {
            "container_kind": "group",
            "layout_type": "grid",
            "align_policy": "none",
        }

    if scheme == "llm":
        return {
            "container_kind": None,
            "layout_type": "grid",
            "align_policy": "none",
        }

    if scheme == "swimlane_alt":
        # Alternately use horizontal and vertical swimlanes
        root_layout = (root_layout or "v").lower()
        root_is_horizontal = root_layout in {"h", "row", "horizontal"}
        horizontal = (depth % 2 == 0) if root_is_horizontal else (depth % 2 == 1)
        return {
            "container_kind": "swimlane_h" if horizontal else "swimlane_v",
            "layout_type": "row" if horizontal else "column",  # Fixed: Corrected horizontal/vertical layout logic
            "align_policy": "uniform_width" if horizontal else "uniform_height",
        }

    return {
        "container_kind": "group",
        "layout_type": "grid",
        "align_policy": "none",
    }
