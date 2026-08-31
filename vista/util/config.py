"""Configuration management module

Load and manage VISTA configuration files, including:
- LLM model configuration
- Style configuration
- Layout parameters
- Export options
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Optional


DEFAULT_CONFIG: dict[str, Any] = {
    # Default configuration containing default values for all configurable items
    "llm": {
        "models": {
            "default": {
                "api_key": "",
                "model": "",
                "base_url": "",
                "sdk": "auto",
                "force_json": True,
                "temperature": 0.1,
                "timeout": 120,
                "max_retries": 1,
                "max_tokens": 0,
                "max_completion_tokens": 0,
            }
        },
        "sessions": [
            {
                "name": "structure_generation",
                "model_ref": "default",
            },
            {
                "name": "grid_plan",
                "model_ref": "default",
            },
        ],
    },
    "style": {
        "container_scheme": "swimlane_alt",  # Container style scheme
        "root_layout": "v",  # Root container layout direction (h/v)
        "swimlane_start_size": 28,  # Swimlane starting size
    },
    "layout": {
        "margin": 120,  # Canvas margin (increased to 120 to avoid nodes near edge)
        "gap_x": 120,  # Horizontal spacing (increased to 120 to avoid horizontal crowding)
        "gap_y": 140,  # Vertical spacing (increased to 140 to avoid vertical crowding)
        "padding_x": 40,  # Horizontal padding (increased to 40 for more text space)
        "padding_y": 35,  # Vertical padding (increased to 35 for more text space)
        "title_padding": 20,  # Title padding (increased to 20)
        "node_min_width": 100,  # Node minimum width (increased to 100 to ensure content not crowded)
        "node_min_height": 50,  # Node minimum height (increased to 50 to ensure content not crowded)
        "font_size_title": 18,  # Title font size
        "font_size_group": 14,  # Group font size
        "font_size_base": 12,  # Base font size
        "font_size_min": 10,  # Minimum font size
        "font_size_max": 18,  # Maximum font size
        "line_height_ratio": 1.3,  # Line height ratio (increased from 1.1 to 1.3 for more line spacing)
        "label_soft_limit": 24,  # Label soft limit (reduced from 28 to 24 for earlier line wrapping to avoid too-long text)
        "label_hard_limit": 40,  # Label hard limit (reduced from 48 to 40)
        "label_wrap_limit": 20,  # Label wrapping limit (increased from 16 to 20 to reduce unnecessary wrapping)
        "title_wrap": True,  # New: Whether title allows wrapping
        "title_wrap_limit": 18,  # New: Title wrapping limit
        "edge_label_font_size": 16,  # Edge label font size (increased from 14 to 16)
        "edge_label_font_color": "#000000",  # Edge label color
        "max_linear_items": 4,  # Max linear items (reduced to 4 to more easily trigger grid)
        "max_linear_ratio": 1.4,  # Max linear ratio
        "leaf_column_max": 8,  # Leaf node column layout threshold (avoid scattered internal elements)
        "grid_columns": 0,  # Grid columns (0 for auto)
        "max_layout_width": 1600,  # Max layout width (increased to 1600 to support wider layout)
        "max_layout_height": 800,  # New: Max layout height (used to determine if multi-column needed)
        # spacing safety bounds (used to normalize LLM spacing suggestions)
        "spacing_min_gap_x": 40,  # Increased to 40 to ensure sufficient minimum spacing
        "spacing_max_gap_x": 200,  # Increased to 200 to allow larger spacing
        "spacing_min_gap_y": 50,  # Increased to 50 to ensure sufficient minimum spacing
        "spacing_max_gap_y": 250,  # Increased to 250 to allow larger spacing
        "spacing_retry_limit": 2,  # LLM replan retry limit
        # Default values for large model custom parameters
        "default_node_width": 120.0,    # Node default width (increased from 97.92 to 120.0 for more text space)
        "default_node_height": 50.0,    # Node default height (increased from 40.4 to 50.0)
        "default_font_size": 24,        # Node default font size (reduced from 28 to 24 to avoid too-large font)
    },
    "export": {
        "enable_png": True,  # Whether to enable PNG export
        "drawio_cli": "drawio"  # DrawIO CLI path
    },
    "router": {
        # Improved edge router (enhanced grid + optimized A*) parameters
        "clearance": 30,            # Node outward expansion gap for obstacle avoidance (increased to 30 to prevent arrow piercing nodes)
        "grid_cell_size": 8.0,      # Grid cell size (changed to 8.0 for finer precision)
        "safety_margin": 12.0,      # Safety distance around nodes (increased to 12 to prevent arrow piercing)
        "bend_penalty": 20.0,       # Turn penalty (increased to 20.0 to encourage straight paths)
        "proximity_penalty": 8.0,   # Penalty for being close to obstacles (increased to 8.0 to avoid getting close to nodes)
        "arrow_gap": 4.0,           # Gap between arrow and node
        "arrow_head_length": 12.0,  # Arrow head length
        "max_expansions": 100000,   # A* max expansion nodes (increased to 100k to support more complex routing)
        "flow_alignment_reward": 2.0,  # Reward for flow alignment (prioritize paths with consistent direction)
        "orthogonal_only": False,   # Orthogonal routing disabled, using straight diagonal arrows
        "respect_edge_curved": True,  # If edge specifies curved=1, skip orthogonal routing
        "port_min_offset": 0.18,    # Port minimum offset ratio to avoid concentration at midpoint
        "port_max_offset": 0.82,    # Port maximum offset ratio
        "min_bend_distance": 20.0,  # Minimum bend distance to preserve necessary turning points
        "fallback_detour": 48.0,    # Fallback path detour distance
    },
}

CONFIG_NAME = "vista.config.json"
CONFIG_ENV = "VISTA_CONFIG"
API_KEY_ENV = "VISTA_API_KEY"


def resolve_llm_session(config: dict[str, Any], session_name: str) -> tuple[dict[str, Any] | None, str | None]:
    llm_cfg = config.get("llm", {})
    models = llm_cfg.get("models", {})
    sessions = llm_cfg.get("sessions", [])
    target = session_name.strip().lower()
    session_cfg = None
    for session in sessions:
        if str(session.get("name", "") or "").strip().lower() == target:
            session_cfg = session
            break
    if not isinstance(session_cfg, dict):
        return None, f"LLM session not found: {session_name}"

    model_ref = str(session_cfg.get("model_ref", "") or "").strip()
    if not model_ref:
        model_ref = str(session_cfg.get("model", "") or "").strip()
    if not model_ref:
        return None, f"LLM session missing model_ref: {session_name}"

    model_cfg = models.get(model_ref)
    if not isinstance(model_cfg, dict):
        return None, f"Unknown model_ref: {model_ref}"

    merged = dict(model_cfg)
    for key, value in session_cfg.items():
        if key in {"name", "model_ref"}:
            continue
        merged[key] = value
    merged["model_ref"] = model_ref
    merged["name"] = session_cfg.get("name")
    return merged, None


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _merge(base[key], value)
        else:
            base[key] = value
    return base


def _load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_config_path(search_dirs: list[str]) -> Optional[str]:
    env_path = os.environ.get(CONFIG_ENV, "").strip()
    if env_path and os.path.isfile(env_path):
        return env_path
    for base in search_dirs:
        if not base:
            continue
        candidate = os.path.join(base, CONFIG_NAME)
        if os.path.isfile(candidate):
            return candidate
    return None


def load_config(search_dirs: list[str]) -> tuple[dict[str, Any], Optional[str]]:
    config = copy.deepcopy(DEFAULT_CONFIG)
    config_path = find_config_path(search_dirs)
    if config_path:
        try:
            override = _load_json(config_path)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Invalid JSON in config file {config_path}: {e}"
            ) from e
        if isinstance(override, dict):
            config = _merge(config, override)
    env_key = os.environ.get(API_KEY_ENV, "").strip()
    if env_key:
        for model_cfg in config.get("llm", {}).get("models", {}).values():
            if isinstance(model_cfg, dict) and not str(model_cfg.get("api_key", "") or "").strip():
                model_cfg["api_key"] = env_key
    return config, config_path
