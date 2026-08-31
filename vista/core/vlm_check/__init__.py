"""VLM-based visual verification and repair."""
from vista.core.vlm_check.vlm_check_png import (
    analyze_and_fix_drawio,
    analyze_image_with_vlm,
    fix_drawio_syntax_error,
)

__all__ = ["analyze_image_with_vlm", "analyze_and_fix_drawio", "fix_drawio_syntax_error"]
