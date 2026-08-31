Generate a complete diagram structure from the following finite state machine description:

## Finite State Machine (FSM) - 33 state nodes

This is a state transition diagram containing 33 state nodes (S1 through S33). Please generate a diagram that strictly follows the relations below:

All nodes: S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15, S16, S17, S18, S19, S20, S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33

State transition edges (with transition labels 0 or 1):
- S1 -> S2 (0)
- S1 -> S17 (1)
- S1 -> S18 (1)
- S2 -> S19 (1)
- S17 -> S27 (1)
- S4 -> S3 (0)
- S4 -> S4 (0, self-loop)
- S5 -> S5 (0, self-loop)
- S3 -> S12 (0)
- S12 -> S6 (0)
- S12 -> S7 (0)
- S12 -> S8 (0)
- S6 -> S20 (1)
- S7 -> S20 (1)
- S7 -> S21 (1)
- S8 -> S22 (1)
- S20 -> S10 (0)
- S28 -> S12 (0)
- S28 -> S30 (1)
- S30 -> S31 (1)
- S31 -> S13 (0)
- S31 -> S14 (0)
- S31 -> S15 (0)
- S13 -> S23 (1)
- S15 -> S24 (1)
- S24 -> S28 (1, feedback arc)
- S32 -> S16 (0)
- S32 -> S33 (1)
- S32 -> S32 (1, self-loop)
- S16 -> S9 (0)
- S16 -> S25 (1)
- S16 -> S26 (1)
- S25 -> S11 (0)
- S26 -> S29 (1)

Notes:
- This diagram contains several independent branches rooted at S1, S4, S5, S28, and S32
- Nodes with self-loops: S4 (0), S5 (0), S32 (1)
- Feedback loop: S24 -> S28 forms a cycle
- All edges are labeled (0 or 1), representing state transition conditions
