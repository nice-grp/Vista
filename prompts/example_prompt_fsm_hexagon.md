# Symmetric Hexagonal FSM Diagram - Function State Transitions

Generate a symmetric hexagonal finite state machine diagram.

## 7 nodes (all must be included)

Center: f1, f2, f3
Top-right: f1, f2
Bottom-right: f1
Bottom-left: f3
Top-left: f2, f3
Left: f2
Right: f1, f3

## Transition relations and labels

All directed edges (source -> target [label]):

From the center:
- f1, f2, f3 -> f1, f2 [f3]
- f1, f2, f3 -> f1, f3 [f2]
- f1, f2, f3 -> f2 [f1]
- f1, f2, f3 -> f3 [f1]

From top-right:
- f1, f2 -> f1 [f2]
- f1, f2 -> f2 [f1]

From bottom-right:
- f1 -> f1, f3 [f3]
- f1 -> f2 [f3]

From bottom-left:
- f3 -> f1, f3 [f1]
- f3 -> f2 [f3]

From top-left:
- f2, f3 -> f3 [f2]
- f2, f3 -> f2 [f1]

From left:
- f2 -> f1, f2 [f1]
- f2 -> f1, f3 [f3]

From right:
- f1, f3 -> f1 [f3]
- f1, f3 -> f3 [f1]

## Layout requirements

- The center node sits exactly at the center
- The 6 outer nodes are evenly spaced forming a regular hexagon
- All nodes are circles with white background and centered black text
- All connectors are solid black lines with solid triangular arrowheads
- Edge labels are clear, with no crossings
