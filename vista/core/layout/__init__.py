"""Layout module

Handles position calculation and arrangement of diagram elements.

Main features:
- layout_ir: Calculate layout coordinates from intermediate representation
- engine: Complex layout calculation engine
- grid_plan: Grid planning and optimization
"""

__all__ = ["layout_ir"]

from vista.core.layout.engine import layout_ir
