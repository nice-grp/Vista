"""Text processing and measurement module

Handles text rendering metrics and calculations, including:
- Calculate character width (considering Chinese characters)
- Estimate text box size
- Calculate appropriate font size
- Text wrapping handling
"""
from __future__ import annotations

import math


def _unit_count(text: str) -> float:
    # Calculate text unit count: Chinese characters count as 1.3, English as 1.0
    # Increase Chinese character proportion to ensure sufficient space
    count = 0.0
    for ch in text:
        # Chinese characters (including full-width punctuation) use higher proportion
        if ord(ch) > 127:
            count += 1.3  # Increased from 1.1 to 1.3 for more space
        else:
            # English characters and digits
            if ch.isupper():
                count += 1.1  # Uppercase letters slightly wider
            elif ch.isdigit():
                count += 0.9  # Digits slightly narrower
            else:
                count += 1.0  # Lowercase letters
    return count


def text_metrics(label: str) -> tuple[float, int]:
    # Calculate maximum text width and line count
    lines = label.split("\n") if label else [""]
    max_units = 0.0
    for line in lines:
        max_units = max(max_units, _unit_count(line))
    return max_units, len(lines)


def estimate_text_box(
    label: str,
    font_size: float,
    padding_x: float,
    padding_y: float,
    line_height_ratio: float,
    wrap_limit: float | None = None,
) -> tuple[float, float]:
    """Estimate text box size with safety margin to prevent font overflow
    
    Args:
        label: Text label
        font_size: Font size
        padding_x: Horizontal inner padding
        padding_y: Vertical inner padding
        line_height_ratio: Line height ratio
        wrap_limit: Line wrapping limit
    
    Returns:
        (width, height) including safety margin
    """
    lines = label.split("\n") if label else [""]
    max_units = 0.0
    total_lines = 0
    
    for line in lines:
        units = _unit_count(line)
        if wrap_limit and wrap_limit > 0 and units > wrap_limit:
            # Text needs wrapping
            wrapped = int(math.ceil(units / wrap_limit))
            total_lines += wrapped
            max_units = max(max_units, wrap_limit)
        else:
            total_lines += 1
            max_units = max(max_units, units)
    
    # Increase unit width calculation from 0.6 to 0.7 to ensure sufficient space
    # Also consider font size impact: larger fonts need more space
    unit_width_factor = 0.7 + (font_size / 100.0) * 0.1  # Dynamic adjustment: larger font means higher ratio
    unit_width = font_size * min(0.75, unit_width_factor)  # Maximum not exceeding 0.75
    
    # Add extra horizontal safety margin (15% of text width)
    text_width = max_units * unit_width
    safety_margin_x = text_width * 0.15
    
    # Calculate width: text width + padding * 2 + safety margin
    width = text_width + padding_x * 2 + safety_margin_x
    
    # Add maximum width constraint: prevent extremely wide nodes
    # Maximum width is 20 times font size (ensuring reasonable node size)
    max_width = font_size * 20
    width = min(width, max_width)
    
    # Increase line height ratio to ensure sufficient vertical space
    adjusted_line_height_ratio = max(line_height_ratio, 1.2)  # Minimum line height ratio 1.2
    
    # Calculate text height
    text_height = total_lines * font_size * adjusted_line_height_ratio
    
    # Add extra vertical safety margin (10% of text height)
    safety_margin_y = text_height * 0.1
    
    # Calculate height: text height + padding * 2 + safety margin
    height = text_height + padding_y * 2 + safety_margin_y
    
    # Ensure minimum size
    min_width = font_size * 3  # Minimum width is 3 times font size
    min_height = font_size * 1.5  # Minimum height is 1.5 times font size
    
    width = max(width, min_width)
    height = max(height, min_height)
    
    return width, height


def fit_font_size(
    label: str,
    base_size: float,
    max_size: float,
    width: float,
    height: float,
    padding_x: float,
    padding_y: float,
    line_height_ratio: float,
    wrap_limit: float | None = None,
) -> float:
    """Calculate maximum font size fitting in given box, ensuring font doesn't exceed box
    
    Args:
        label: Text label
        base_size: Base font size
        max_size: Maximum font size
        width: Box width
        height: Box height
        padding_x: Horizontal inner padding
        padding_y: Vertical inner padding
        line_height_ratio: Line height ratio
        wrap_limit: Line wrapping limit
    
    Returns:
        Appropriate font size
    """
    if not label.strip():
        return base_size
    if max_size < base_size:
        max_size = base_size

    lo = int(base_size)
    hi = int(max_size)
    best = base_size
    found = False

    # Add conservative coefficient: actual available space reduced by 10% as safety margin
    safe_width = width * 0.9
    safe_height = height * 0.9

    while lo <= hi:
        mid = (lo + hi) // 2
        w, h = estimate_text_box(label, mid, padding_x, padding_y, line_height_ratio, wrap_limit)
        if w <= safe_width and h <= safe_height:
            best = float(mid)
            found = True
            lo = mid + 1
        else:
            hi = mid - 1

    # Only when nothing in [base_size, max_size] fits (base size itself overflows)
    # do we search downward for a smaller font. If base_size fits but cannot be
    # enlarged (capped by max_size), we must return base_size as-is instead of
    # shrinking it by one extra step.
    if not found:
        # Try using smaller font
        for size in range(int(base_size) - 1, 8, -1):  # Down to size 8
            w, h = estimate_text_box(label, size, padding_x, padding_y, line_height_ratio, wrap_limit)
            if w <= safe_width and h <= safe_height:
                return float(size)

    return best


def _apply_length_penalty(
    font_size: float,
    units: float,
    min_size: float,
    soft_limit: int,
    hard_limit: int,
) -> float:
    # Length penalty: reduce by 1 size beyond soft_limit; by an extra 2 beyond hard_limit
    # (the hard_limit penalty must be clearly larger than soft_limit's, otherwise it is toothless)
    if units > soft_limit:
        font_size = max(min_size, font_size - 1)
    if units > hard_limit:
        font_size = max(min_size, font_size - 2)
    return font_size


def resolve_font_size(
    label: str,
    level: int,
    node_type: str,
    params: dict[str, float],
) -> float:
    base_size = float(params.get("font_size_base", 12))
    title_size = float(params.get("font_size_title", 18))
    group_size = float(params.get("font_size_group", 14))
    min_size = float(params.get("font_size_min", 10))

    node_type = (node_type or "").lower()
    if node_type == "text" or level <= 1:
        font_size = title_size
    elif level == 2:
        font_size = group_size
    else:
        font_size = max(min_size, base_size - min(2, max(0, level - 3)))

    soft_limit = int(params.get("label_soft_limit", 28))
    hard_limit = int(params.get("label_hard_limit", 48))
    units, _ = text_metrics(label)
    return _apply_length_penalty(font_size, units, min_size, soft_limit, hard_limit)


def resolve_font_size_for_units(
    units: float,
    level: int,
    node_type: str,
    params: dict[str, float],
) -> float:
    base_size = float(params.get("font_size_base", 12))
    title_size = float(params.get("font_size_title", 18))
    group_size = float(params.get("font_size_group", 14))
    min_size = float(params.get("font_size_min", 10))

    node_type = (node_type or "").lower()
    if node_type == "text" or level <= 1:
        font_size = title_size
    elif level == 2:
        font_size = group_size
    else:
        font_size = max(min_size, base_size - min(2, max(0, level - 3)))

    soft_limit = int(params.get("label_soft_limit", 28))
    hard_limit = int(params.get("label_hard_limit", 48))
    return _apply_length_penalty(font_size, units, min_size, soft_limit, hard_limit)
