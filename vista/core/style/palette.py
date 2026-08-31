"""Color palette module

Manages the diagram color schemes, including:
- Predefined palettes
- RGB and hex color conversion
- Color luminance computation
- Color adjustment (lighten/darken)
"""
from __future__ import annotations

from typing import Iterable


PALETTES: list[list[str]] = [
    ["#EFF6FF", "#DBEAFE", "#BFDBFE", "#93C5FD"],  # blue palette
    ["#F0FDFA", "#CCFBF1", "#99F6E4", "#5EEAD4"],  # teal palette
    ["#FFFBEB", "#FEF3C7", "#FDE68A", "#FCD34D"],  # amber palette
    ["#ECFDF3", "#D1FAE5", "#A7F3D0", "#6EE7B7"],  # green palette
    ["#FFF1F2", "#FFE4E6", "#FECDD3", "#FDA4AF"],  # rose palette
]


def _clamp(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    # Handle "none" or other invalid color values
    if not hex_color or hex_color.lower() in ("none", "transparent", "auto"):
        return 255, 255, 255  # default to white

    value = hex_color.lstrip("#")

    # Support 3-digit hex shorthand (#FFF -> #FFFFFF)
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)

    # Validate the length and validity of the hex color
    if len(value) != 6:
        # Silently fall back to white on parse failure so the export flow
        # is never interrupted (fallback behavior is intentional)
        return 255, 255, 255  # default to white

    try:
        return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    except ValueError:
        # Silently fall back to white on parse failure so the export flow
        # is never interrupted (fallback behavior is intentional)
        return 255, 255, 255  # default to white


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def adjust_color(hex_color: str, factor: float) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    if factor >= 0:
        r = _clamp(r + (255 - r) * factor)
        g = _clamp(g + (255 - g) * factor)
        b = _clamp(b + (255 - b) * factor)
    else:
        r = _clamp(r * (1 + factor))
        g = _clamp(g * (1 + factor))
        b = _clamp(b * (1 + factor))
    return _rgb_to_hex((r, g, b))


def luminance(hex_color: str) -> float:
    r, g, b = _hex_to_rgb(hex_color)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0


def pick_palette(index: int) -> list[str]:
    return PALETTES[index % len(PALETTES)]


def pick_fill_color(root_index: int, depth: int) -> str:
    palette = pick_palette(root_index)
    idx = max(0, min(depth - 1, len(palette) - 1))
    return palette[idx]
