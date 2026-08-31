"""Prompt helpers for VISTA."""
from __future__ import annotations


def load_system_prompt(prompt_path: str) -> str:
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def build_user_prompt(input_text: str) -> str:
    return (
        "Convert the input into one JSON object for VISTA.\n"
        "Return only valid JSON with this shape:\n"
        "{"
        "\"title\":\"Diagram Title\","
        "\"hierarchy\":[],"
        "\"edges\":[],"
        "\"style\":{\"container_scheme\":\"swimlane_alt\",\"root_layout\":\"v\"},"
        "\"layout\":{\"tree_growth_direction\":\"horizontal\",\"gap_x\":80,\"gap_y\":100,\"margin\":80}"
        "}\n\n"
        "Rules:\n"
        "- Use the highest-level heading as title when present.\n"
        "- Do not include the title itself inside hierarchy.\n"
        "- hierarchy may contain strings, {\"Group\":[...]}, or {\"node\":{\"label\":\"...\",\"width\":N,\"height\":N,\"fontSize\":28}}.\n"
        "- Keep labels faithful to the input.\n"
        "- Add edges only when explicitly described.\n"
        "- Edge format: {\"from\":\"A\",\"to\":\"B\",\"link\":\"dir\"}; use link values dir, undir, or loose.\n"
        "- For labels longer than 4 chars, prefer node objects and estimate width as chars * fontSize * 0.6 + 32, height as fontSize * 1.1 + 8, rounded to nearest 5.\n"
        "- Prefer simple hierarchy. Use containers only when the input clearly groups items.\n"
        "- No markdown, no code fences, no explanation.\n\n"
        "Input:\n"
        "\"\"\"\n"
        f"{input_text}\n"
        "\"\"\"\n"
    )


def build_grid_prompt(context_json: str, layout_overrides: dict | None = None, original_prompt: str = "") -> str:
    note = ""
    if layout_overrides and layout_overrides.get("force_font_size"):
        note = f"\nUse spacing.font_size_base = {layout_overrides['force_font_size']}.\n"

    return (
        "Create a grid-plan JSON for the provided VISTA context.\n"
        "Return only valid JSON.\n"
        "Required shape:\n"
        "{"
        "\"containers\":{},"
        "\"layout\":{\"gap_x\":80,\"gap_y\":100,\"margin\":80}"
        "}\n\n"
        "Rules:\n"
        "- Respect hierarchy and container intent from the context.\n"
        "- For linear flows, prefer one main direction and avoid crossings.\n"
        "- For side-by-side groups, use rows; for sequences, use columns.\n"
        "- Keep placements simple and consistent.\n"
        "- Include per-container placement only when needed.\n"
        "- No markdown, no code fences, no explanation.\n"
        f"{note}\n"
        "Context:\n"
        "\"\"\"\n"
        f"{context_json}\n"
        "\"\"\"\n"
    )


def build_refinement_prompt(original_prompt: str, gemini_feedback: str) -> str:
    return (
        "Regenerate the diagram structure as valid JSON.\n"
        "Apply the feedback to improve layout clarity, spacing, and edge readability.\n"
        "Return only one JSON object with fields: title, hierarchy, edges, optional style, optional layout.\n"
        "Do not include markdown or explanation.\n\n"
        "Original input:\n"
        "\"\"\"\n"
        f"{original_prompt}\n"
        "\"\"\"\n\n"
        "Feedback:\n"
        "\"\"\"\n"
        f"{gemini_feedback}\n"
        "\"\"\"\n"
    )
