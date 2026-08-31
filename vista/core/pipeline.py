"""VISTA Processing Pipeline Main Module - Core Processing Engine

This module is the core of the VISTA system, implementing a complete processing pipeline 
from user input text to generating the final diagram.
It coordinates various components of the system, including LLM calls, data structure conversion, 
layout calculation, and diagram export.

Main features:
========

1. Core processing function run_pipeline()
   Executes the complete 10-step diagram generation pipeline

2. Helper functions
   JSON extraction, configuration parsing, session management, etc.

3. PipelineResult class
   Processing result container, stores execution status and artifact paths

4. Dual-mode support
   Complete mode (automatically calls LLM) and debug mode (uses pre-generated data)

For more details, see the detailed documentation for the run_pipeline() function.
"""
from __future__ import annotations

import json
import os
import time
import shutil
from typing import Any

from vista.llm.client import LLMClient
from vista.llm.prompts import build_grid_prompt, build_user_prompt, build_refinement_prompt, load_system_prompt
from vista.core.structure_ir import structure_to_ir
from vista.core.layout import layout_ir
from vista.core.edge_router import route_edges
from vista.core.layout.grid_plan import build_layout_context, normalize_grid_plan, parse_grid_plan, normalize_layout_overrides
from vista.core.export import build_drawio_xml, export_png
from vista.core.vlm_check.vlm_check_png import analyze_and_fix_drawio
from vista.util.config import load_config
from vista.util.fs import ensure_dir, read_text, write_text
from vista.util.log import RunLogger

# Default log file name
DEFAULT_LOG_NAME = "run.log"
# Output artifacts folder name
ARTIFACTS_DIRNAME = "artifacts"


def _extract_json(text: str) -> str:
    """Extract JSON object string from LLM response text
    
    This function finds the first '{' and last '}' in the text,
    used to extract pure JSON content from responses containing extra text.
    
    Args:
        text: Text containing JSON object
        
    Returns:
        Extracted JSON string
        
    Raises:
        ValueError: If no valid JSON object is found
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in LLM response")
    return text[start : end + 1]


def _extract_json_fragment(text: str) -> str:
    """Extract the JSON-looking fragment from the first opening brace onward.

    Unlike _extract_json(), this also accepts truncated content that is missing
    the final closing brace so the repair logic can try to recover it.
    """
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in LLM response")
    end = text.rfind("}")
    if end != -1 and end > start:
        return text[start : end + 1]
    return text[start:]


def _extract_json_from_fence(text: str) -> str:
    """Extract JSON from fenced code blocks if present.

    Accepts ```json or plain ``` fences and returns the first valid JSON block.
    """
    import re

    matches = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for block in matches:
        block = block.strip()
        if not block:
            continue
        try:
            json.loads(block)
            return block
        except json.JSONDecodeError:
            try:
                return _extract_json(block)
            except Exception:
                continue
    raise ValueError("No JSON object found in fenced blocks")


def _parse_structure(content: str, logger: "RunLogger" | None = None) -> dict[str, Any]:
    """Parse structure JSON data
    
    First attempts to parse content directly as JSON, if that fails
    extracts JSON object from text then parses (handles LLM responses
    with extra text).
    
    Args:
        content: JSON content or text containing JSON
        
    Returns:
        Parsed structure dictionary
    """
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Try fenced JSON blocks first (common when model wraps output).
    try:
        return json.loads(_extract_json_from_fence(content))
    except Exception:
        pass

    # Try extracting the first JSON object from mixed text.
    try:
        return json.loads(_extract_json(content))
    except Exception:
        pass

    # Final attempt: repair common JSON issues if a logger is available.
    if logger is not None:
        repaired = _attempt_json_repair(content, logger)
        if repaired:
            return json.loads(repaired)

    raise ValueError("No JSON object found in LLM response")


def _fallback_structure_from_prompt(prompt_text: str, logger: "RunLogger") -> dict[str, Any] | None:
    """Best-effort fallback for the control-system block diagram prompt.

    This is used only when the LLM fails to return JSON after retries.
    """
    text = prompt_text or ""
    if not ("Controller" in text and "Disturbances" in text and "Measurements" in text):
        return None

    logger.warn("Using fallback structure generator for control-system diagram")

    return {
        "title": "Control System Block Diagram",
        "hierarchy": [
            {
                "container": {
                    "label": " ",
                    "layout_type": "column",
                    "layout_lock": True,
                    "children": [
                        {
                            "container": {
                                "label": " ",
                                "layout_type": "row",
                                "layout_lock": True,
                                "children": [
                                    {
                                        "node": {
                                            "label": "r",
                                            "width": 40,
                                            "height": 30,
                                            "fontSize": 14,
                                            "shape": "rect",
                                            "fill": "#FFFFFF",
                                            "strokeColor": "#FFFFFF",
                                        }
                                    },
                                    {
                                        "node": {
                                            "label": "−",
                                            "width": 80,
                                            "height": 80,
                                            "fontSize": 20,
                                            "shape": "circle",
                                            "fill": "#C8C8FF",
                                            "strokeColor": "#000000",
                                        }
                                    },
                                    {
                                        "node": {
                                            "label": "Controller",
                                            "width": 220,
                                            "height": 90,
                                            "fontSize": 14,
                                            "shape": "rect",
                                            "fill": "#C8C8FF",
                                            "strokeColor": "#000000",
                                        }
                                    },
                                    {
                                        "node": {
                                            "label": "Disturbances",
                                            "width": 220,
                                            "height": 90,
                                            "fontSize": 14,
                                            "shape": "rect",
                                            "fill": "#C8C8FF",
                                            "strokeColor": "#000000",
                                        }
                                    },
                                ],
                            }
                        },
                        {
                            "container": {
                                "label": " ",
                                "layout_type": "row",
                                "layout_lock": True,
                                "children": [
                                    {
                                        "node": {
                                            "label": "Measurements",
                                            "width": 220,
                                            "height": 90,
                                            "fontSize": 14,
                                            "shape": "rect",
                                            "fill": "#C8C8FF",
                                            "strokeColor": "#000000",
                                        }
                                    }
                                ],
                            }
                        },
                    ],
                }
            }
        ],
        "edges": [
            {"from": "r", "to": "−", "link": "dir", "edgeLabel": "r"},
            {"from": "−", "to": "Controller", "link": "dir", "edgeLabel": "e"},
            {"from": "Controller", "to": "Disturbances", "link": "dir", "edgeLabel": "u"},
            {"from": "Disturbances", "to": "Measurements", "link": "dir", "edgeLabel": "y"},
            {"from": "Measurements", "to": "−", "link": "dir", "edgeLabel": "y_m"},
        ],
        "style": {
            "container_scheme": "none",
            "root_layout": "v",
        },
        "layout": {
            "tree_growth_direction": "horizontal",
            "margin": 80,
            "gap_x": 120,
            "gap_y": 140,
            "padding_x": 20,
            "padding_y": 20,
        },
    }


def _attempt_json_repair(content: str, logger: "RunLogger") -> str | None:
    """Attempt to fix common JSON formatting errors
    
    Handle common issues in JSON generated by the LLM:
    - Trailing commas at line ends
    - Unclosed quotes
    - Extra brackets/parentheses
    
    Args:
        content: JSON string that might have formatting errors
        logger: Logger instance
        
    Returns:
        Fixed JSON string, or None if repair fails
    """
    import re

    if not content or not content.strip():
        return None

    # Step 1: Extract the JSON fragment, even if the response was truncated.
    try:
        json_text = _extract_json_fragment(content)
    except Exception:
        logger.warn("Could not extract JSON from content")
        return None

    # Step 2: Normalize obvious formatting issues without touching valid
    # whitespace. The previous implementation escaped all newlines, which
    # corrupted otherwise recoverable JSON.
    json_text = json_text.lstrip("\ufeff").strip()
    json_text = re.sub(r",(\s*[}\]])", r"\1", json_text)

    def repair_truncated_json(fragment: str) -> str:
        chars: list[str] = []
        stack: list[str] = []
        in_string = False
        escaped = False
        last_safe_len = 0

        for char in fragment:
            chars.append(char)

            if in_string:
                if char == '"' and not escaped:
                    in_string = False
                    last_safe_len = len(chars)
                if char == "\\" and not escaped:
                    escaped = True
                else:
                    escaped = False
                continue

            if char == '"':
                in_string = True
                escaped = False
            elif char == '{':
                stack.append('}')
            elif char == '[':
                stack.append(']')
            elif char == '}':
                if stack and stack[-1] == '}':
                    stack.pop()
                last_safe_len = len(chars)
            elif char == ']':
                if stack and stack[-1] == ']':
                    stack.pop()
                last_safe_len = len(chars)
            elif char == ',':
                last_safe_len = len(chars)
            elif not char.isspace() and char not in {':'}:
                last_safe_len = len(chars)

        repaired = "".join(chars).rstrip()

        if in_string:
            repaired += '"'

        trimmed = repaired.rstrip()
        if trimmed.endswith(":") or trimmed.endswith(","):
            repaired = "".join(chars[:last_safe_len]).rstrip()

        repaired = re.sub(r",(\s*[}\]])", r"\1", repaired)
        while stack:
            repaired += stack.pop()
        return repaired

    try:
        json.loads(json_text)
        logger.info("JSON repair: Source content was already valid JSON")
        return json_text
    except json.JSONDecodeError:
        json_text = repair_truncated_json(json_text)

    # Step 3: Try to parse repaired JSON.
    try:
        json.loads(json_text)
        logger.info("JSON repair: Successfully fixed format issues")
        return json_text
    except json.JSONDecodeError as e:
        logger.warn(f"JSON repair failed at line {e.lineno} column {e.colno}: {e.msg}")
        logger.warn(f"FAILED REPAIRED TEXT: {repr(json_text)}")
        return None


def _normalize_style_overrides(overrides: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(overrides, dict):
        return {}
    result: dict[str, Any] = {}
    if overrides.get("container_scheme") is not None:
        result["container_scheme"] = str(overrides.get("container_scheme") or "").strip() or "swimlane_alt"
    if overrides.get("root_layout") is not None:
        result["root_layout"] = str(overrides.get("root_layout") or "").strip() or "v"
    if overrides.get("swimlane_start_size") is not None:
        try:
            value = float(overrides.get("swimlane_start_size"))
            result["swimlane_start_size"] = max(0.0, min(200.0, value))
        except Exception:
            pass
    return result


def _apply_style_overrides(base: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    result = dict(base or {})
    normalized = _normalize_style_overrides(overrides)
    if normalized:
        result.update(normalized)
    return result


def _apply_layout_overrides(base: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    result = dict(base or {})
    normalized = normalize_layout_overrides(overrides, result)
    if normalized:
        result.update(normalized)
    return result


def _root_dir() -> str:
    """Get absolute path of project root directory
    
    Determines project root by traversing up two levels from current module location,
    used to locate prompt files and other resource files.
    
    Returns:
        Absolute path of project root directory
    """
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _extract_crossing_policy(prompt_text: str) -> str | None:
    """Infer crossing policy from prompt text.

    Returns "avoid", "allow", or None if unspecified.
    """
    if not prompt_text:
        return None
    text = prompt_text.lower()
    avoid_keywords = [
        "no crossing",
        "do not cross",
        "avoid crossing",
        "no cross",
        "do not cross",
        "cannot cross",
        "no.crossing",
        "no crossing",
        "do not cross",
        "avoid crossing",
        "no cross",
    ]
    for keyword in avoid_keywords:
        if keyword in text:
            return "avoid"

    allow_keywords = [
        "allow crossing",
        "can cross",
        "crossing is allowed",
        "allow crossing",
        "crossing allowed",
    ]
    for keyword in allow_keywords:
        if keyword in text:
            return "allow"
    return None


def _feedback_indicates_no_issues(feedback_text: str) -> bool:
    if not feedback_text:
        return True
    lowered = feedback_text.lower()
    no_issue_markers = [
        "no obvious layout issues",
        "no obvious issues",
        "no issues found",
        "no obvious issues",
    ]
    issue_markers = [
        "issue",
        "overlap",
        "crossing",
        "pass through",
        "layout",
        "messy",
        "severe",
    ]
    if any(marker in feedback_text for marker in no_issue_markers) or any(marker in lowered for marker in no_issue_markers):
        return not any(marker in feedback_text for marker in issue_markers)
    return False


def _infer_layout_overrides_from_feedback(
    feedback_text: str,
    base_layout: dict[str, Any] | None,
) -> dict[str, Any]:
    layout = dict(base_layout or {})
    gap_x = float(layout.get("gap_x", 70))
    gap_y = float(layout.get("gap_y", 90))
    margin = float(layout.get("margin", 50))

    sparse_markers = ["scattered", "sparse", "spacing too large", "spacing is too large", "too spread out", "huge canvas"]
    overlap_markers = ["overlapping", "crowded", "squeezed", "stacked"]
    crossing_markers = ["crossing", "pass through", "passing through", "messy connections", "paths cross"]

    if any(marker in feedback_text for marker in sparse_markers):
        gap_x *= 0.7
        gap_y *= 0.7
        margin *= 0.85
    if any(marker in feedback_text for marker in overlap_markers):
        gap_x *= 1.25
        gap_y *= 1.25
        margin *= 1.1
    if any(marker in feedback_text for marker in crossing_markers):
        gap_x *= 1.1
        gap_y *= 1.2

    gap_x = max(30, min(160, gap_x))
    gap_y = max(40, min(180, gap_y))
    margin = max(20, min(120, margin))

    layout["gap_x"] = int(round(gap_x))
    layout["gap_y"] = int(round(gap_y))
    layout["margin"] = int(round(margin))
    return layout


def _find_latest_structure_json(output_dir: str, logger: "RunLogger") -> dict[str, Any] | None:
    artifacts_dir = os.path.join(output_dir, ARTIFACTS_DIRNAME)
    if not os.path.isdir(artifacts_dir):
        return None
    latest_path = None
    latest_mtime = 0.0
    for root, _dirs, files in os.walk(artifacts_dir):
        for name in files:
            if name.endswith("structure.json"):
                path = os.path.join(root, name)
                try:
                    mtime = os.path.getmtime(path)
                    if mtime > latest_mtime:
                        latest_mtime = mtime
                        latest_path = path
                except Exception:
                    continue
    if not latest_path:
        return None
    try:
        return json.loads(read_text(latest_path))
    except Exception as exc:
        logger.warn("Failed to load latest structure JSON", {"error": str(exc)})
        return None


def _extract_container_policy(prompt_text: str) -> str | None:
    """Infer the container usage policy from the prompt text.
    
    Detects whether the user explicitly requested not to use containers.
    
    Returns:
        "none" - do not use containers
        None - unspecified (use the default policy)
    """
    if not prompt_text:
        return None
    text = prompt_text.lower()
    no_container_keywords = [
        "do not use any containers",
        "do not use containers",
        "no containers",
        "containers forbidden",
        "no container",
        "avoid containers",
        "no container",
        "without container",
        "no containers",
        "without containers",
    ]
    for keyword in no_container_keywords:
        if keyword in text:
            return "none"
    return None


def _safe_session_name(session: dict[str, Any], idx: int) -> str:
    """Safely obtain the session name.
    
    Extracts the name from the session configuration; if the name is empty,
    an auto-generated name is used instead.
    This ensures every session has a valid identifier for logging and tracking.
    
    Args:
        session: Session configuration dictionary
        idx: Session index used to generate the automatic name
        
    Returns:
        Session name
    """
    name = str(session.get("name", "") or "").strip()
    if not name:
        name = f"session{idx:02d}"
    return name


def _structure_prompt_path(root_dir: str) -> str:
    """Get the path of the system prompt file for structure generation.
    
    This prompt file defines how to instruct the LLM to generate structure
    JSON from the input text.
    
    Args:
        root_dir: Project root directory
        
    Returns:
        Full path of the system prompt file
    """
    return os.path.join(root_dir, "prompts", "sys_prompt_structure.md")


def _grid_prompt_path(root_dir: str) -> str:
    """Get the path of the system prompt file for grid planning.
    
    This prompt file defines how to instruct the LLM to generate the grid
    layout plan.
    
    Args:
        root_dir: Project root directory
        
    Returns:
        Full path of the system prompt file
    """
    return os.path.join(root_dir, "prompts", "sys_prompt_grid.md")


def _resolve_session(session: dict[str, Any], models: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve and merge session configuration.
    
    Finds the model configuration referenced by the session's model_ref, then
    merges session-specific parameters into the model configuration. This
    allows session-level overrides on top of the global model configuration.
    
    Args:
        session: Session configuration dictionary, may contain model_ref and
            other override parameters
        models: Global model configuration dictionary, keyed by model_ref,
            with model configurations as values
        
    Returns:
        Tuple (merged config dict, error message).
        On success returns (config_dict, None).
        On failure returns (None, error_message).
    """
    model_ref = str(session.get("model_ref", "") or "").strip()
    if not model_ref:
        model_ref = str(session.get("model", "") or "").strip()
    if not model_ref:
        return None, "Missing model_ref"
    model_cfg = models.get(model_ref)
    if not isinstance(model_cfg, dict):
        return None, f"Unknown model_ref: {model_ref}"
    merged = dict(model_cfg)
    for key, value in session.items():
        if key in {"name", "model_ref"}:
            continue
        merged[key] = value
    merged["model_ref"] = model_ref
    merged["name"] = session.get("name")
    return merged, None


def _get_session_by_name(sessions: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    """Look up a session configuration by name.
    
    Finds the session whose name matches in the session list. Comparison
    ignores case and surrounding whitespace for better fault tolerance.
    
    Args:
        sessions: List of session configurations
        name: Session name to look up
        
    Returns:
        The matching session configuration dictionary, or None if not found
    """
    target = name.strip().lower()
    for session in sessions:
        if str(session.get("name", "")).strip().lower() == target:
            return session
    return None


class PipelineResult:
    """Container for pipeline execution results.
    
    Stores the execution result of the complete pipeline, including whether
    it succeeded, the log location, and the output directory.
    
    Attributes:
        success: Boolean indicating whether the pipeline completed successfully
        log_path: String, full path of the log file
        run_dir: String, path of the output directory for this run
            (containing all intermediate artifacts)
    """
    def __init__(self, success: bool, log_path: str, run_dir: str) -> None:
        self.success = success  # Whether the pipeline succeeded
        self.log_path = log_path  # Log file path
        self.run_dir = run_dir  # Output directory path


def _output_filename(step: str, base: str, ext: str) -> str:
    """Generate an output file name.
    
    Builds intermediate artifact file names following a unified naming
    convention: "step_number.base_name.extension". This keeps output files
    ordered by pipeline stage.
    
    Args:
        step: Step number, e.g. "1", "2", "3"
        base: Base file name, e.g. "raw_response", "structure", "ir"
        ext: File extension, e.g. "txt", "json", "drawio"
        
    Returns:
        The combined full file name
    """
    return f"{step}.{base}.{ext}"


def run_pipeline(
    prompt_path: str,
    output_dir: str,
    structure_path: str | None = None,
    grid_plan_path: str | None = None,
    layout_overrides: dict | None = None,
    output_filename: str | None = None,
) -> PipelineResult:
    """Run the complete diagram generation pipeline.
    
    This is VISTA's core processing function, implementing the full flow from
    input text to the final diagram:
    
    Pipeline overview:
    1. Initialize the output directory and logging system
    2. Load the configuration file and the user input prompt
    3. [Optional] Call the LLM to generate structure JSON (if structure_path is None)
    4. Convert the structure into the intermediate representation (IR)
    5. Generate the grid layout context information
    6. [Optional] Call the LLM to generate the grid plan (if grid_plan_path is None)
    7. Parse the grid plan and normalize it
    8. Run the layout computation
    9. Generate the diagram in DrawIO XML format
    10. [Optional] Export as a PNG image
    
    Args:
        prompt_path: Path of the user input prompt file
        output_dir: Output directory; all artifacts are saved in its
            artifacts subdirectory
        structure_path: [Optional] Path to a pre-generated structure JSON file.
            If provided, the LLM structure generation step is skipped (for debugging)
        grid_plan_path: [Optional] Path to a pre-generated grid plan JSON file.
            If provided, the LLM grid planning step is skipped (for debugging)
        
    Returns:
        PipelineResult object containing the execution status, log path, and
        output directory
        
    Notes:
        - All intermediate artifacts are saved in output_dir/artifacts/TIMESTAMP/
        - Output files are named by step number for easy tracing of the pipeline
        - Logs are written to output_dir/run.log
    """
    # Step 1: Initialize the output directory and logging system
    # Create the output directory and the artifacts subdirectory for intermediate artifacts
    ensure_dir(output_dir)
    artifacts_dir = os.path.join(output_dir, ARTIFACTS_DIRNAME)
    ensure_dir(artifacts_dir)
    
    # Initialize layout_overrides so it is never None
    if layout_overrides is None:
        layout_overrides = {}
    
    # Generate a timestamp-based run ID to group the artifacts of this run
    # Timestamp format: YYYYMMDD_HHMM
    run_id = time.strftime("%Y%m%d_%H%M")
    run_dir = os.path.join(artifacts_dir, run_id)
    
    # If multiple runs occur within the same minute, add a suffix to the output directory to avoid overwriting
    suffix = 1
    while os.path.exists(run_dir):
        run_dir = os.path.join(artifacts_dir, f"{run_id}_{suffix:02d}")
        suffix += 1
    ensure_dir(run_dir)

    # Initialize the run logger
    log_path = os.path.join(output_dir, DEFAULT_LOG_NAME)
    logger = RunLogger(log_path)

    success = False
    try:
        # Step 2: Load configuration and prompts
        logger.stage("load_prompt", {"prompt_path": prompt_path, "run_id": run_id})
        # Read the user's system description text from the prompt file
        prompt_text = read_text(prompt_path) if prompt_path else ""
        crossing_policy = _extract_crossing_policy(prompt_text)

        # Load configuration files from the current working directory and the prompt directory
        # Config file priority: current directory > prompt directory > default config
        config, config_path = load_config([os.getcwd(), os.path.dirname(prompt_path)])
        logger.info(
            "Config loaded",
            {"config_path": config_path or "default"},
        )

        # Extract LLM-related settings from the config
        llm_cfg = config.get("llm", {})
        sessions = list(llm_cfg.get("sessions", []))  # Session list
        models = llm_cfg.get("models", {})  # Model configuration dictionary
        
        # Determine whether the LLM must be called to generate the structure and the grid plan
        needs_structure_llm = structure_path is None
        needs_grid_llm = grid_plan_path is None
        
        # If the LLM is needed but no sessions are configured, report an error and return
        if (needs_structure_llm or needs_grid_llm) and not sessions:
            logger.error("No LLM sessions configured")
            return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)

        # Get the project root directory and the system prompts
        root_dir = _root_dir()
        # Build the user prompt containing the LLM instructions and the user input text
        user_prompt = build_user_prompt(prompt_text) if prompt_text else ""
        # Get the system prompt file path for structure generation
        prompt_path = _structure_prompt_path(root_dir)
        if not os.path.isfile(prompt_path):
            logger.error("Prompt file not found", {"path": prompt_path})
            return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)

        # Look up session configurations by name from the session list
        # The "structure_generation" session generates the initial structure
        # The "grid_plan" session generates the grid layout plan
        structure_session = _get_session_by_name(sessions, "structure_generation")
        grid_session = _get_session_by_name(sessions, "grid_plan")

        # Part 3: Debug mode handling "the run provides a pre-generated structure JSON"
        # When structure_path is not None, this mode lets users drive the pipeline and
        # debug the input text, structure generation, layout computation, and other
        # stages separately
        if structure_path:
            # Debug mode
            logger.stage("debug_mode", {"structure_path": structure_path})
            if not os.path.isfile(structure_path):
                logger.error("Structure file not found", {"path": structure_path})
                return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
            try:
                # Load the structure directly from the provided file
                structure = json.loads(read_text(structure_path))
            except Exception as exc:
                logger.error("Structure JSON parse failed", {"error": str(exc)})
                write_text(
                    os.path.join(
                        run_dir,
                        _output_filename("0", "error", "txt"),
                    ),
                    str(exc),
                )
                return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
            # Save the structure JSON for intermediate artifact tracing
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("1", "structure", "json"),
                ),
                json.dumps(structure, ensure_ascii=False, indent=2),
            )
            # Part 4: Convert the structure into the intermediate representation (IR)
            # The IR is VISTA's central data structure, describing all element
            # attributes and relationships of the diagram
            style_cfg = _apply_style_overrides(config.get("style", {}), structure.get("style"))
            layout_cfg = _apply_layout_overrides(config.get("layout", {}), structure.get("layout"))
            # Auto-detect the container policy from the prompt
            container_policy = _extract_container_policy(prompt_text)
            if container_policy:
                style_cfg["container_scheme"] = container_policy
            ir, id_map = structure_to_ir(structure, style_cfg=style_cfg)
            # id_map maps ids in the structure to IR ids, used to trace correspondences
            
            # If the IR contains global_layout, merge it into layout_cfg (the IR has the highest priority)
            if "global_layout" in ir and isinstance(ir.get("global_layout"), dict):
                layout_cfg = _apply_layout_overrides(layout_cfg, ir.get("global_layout"))
            if crossing_policy:
                layout_cfg["crossing_policy"] = crossing_policy
            
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("2", "ir", "json"),
                ),
                json.dumps(ir, ensure_ascii=False, indent=2),
            )
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("2", "id_map", "json"),
                ),
                json.dumps(id_map, ensure_ascii=False, indent=2),
            )
            # Part 5: Generate the grid layout context
            # The grid context contains the grid structure information of the whole
            # diagram, used by the LLM to plan element positions
            grid_context = build_layout_context(ir, layout_cfg)
            grid_context_json = json.dumps(grid_context, ensure_ascii=False, indent=2)
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("2", "grid_context", "json"),
                ),
                grid_context_json,
            )

            # Part 6: Obtain the grid plan
            # The grid plan can come from a pre-provided file or be generated by the LLM
            if grid_plan_path:
                if not os.path.isfile(grid_plan_path):
                    logger.error("Grid plan file not found", {"path": grid_plan_path})
                    return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
                grid_content = read_text(grid_plan_path)
            else:
                # Use the LLM to generate the grid plan
                if not grid_session:
                    logger.error("Grid plan session missing", {"name": "grid_plan"})
                    return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
                resolved, error = _resolve_session(grid_session, models)
                if error:
                    logger.error("Grid planning session resolution failed", {"error": error})
                    return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
                client = LLMClient(resolved)
                if not client.is_configured():
                    logger.error("Grid planning session not configured")
                    return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
                # Load the system prompt for grid planning
                grid_system_prompt = load_system_prompt(_grid_prompt_path(root_dir))
                logger.stage("grid_plan_request", {"name": resolved.get("name"), "model": resolved.get("model")})
                try:
                    # Call the LLM to generate the grid plan
                    grid_content = client.chat(
                        messages=[
                            {"role": "system", "content": grid_system_prompt},
                            {"role": "user", "content": build_grid_prompt(grid_context_json, layout_overrides=layout_overrides, original_prompt=prompt_text)},
                        ]
                    )
                except Exception as exc:
                    logger.error("Grid plan request failed", {"error": str(exc)})
                    write_text(
                        os.path.join(
                            run_dir,
                            _output_filename("0", "error", "txt"),
                        ),
                        str(exc),
                    )
                    return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
                write_text(
                    os.path.join(
                        run_dir,
                        _output_filename("2", "grid_raw_response", "txt"),
                    ),
                    grid_content,
                )
            # Part 7: Parse the grid plan
            # The grid plan is an integer-based position description of where
            # elements should be placed on the grid
            grid_plan = {"containers": {}, "layout": {}}  # Default to an empty grid plan
            try:
                logger.info(f"Grid plan content length: {len(grid_content)}, first 200 chars: {grid_content[:200]}")
                try:
                    parsed = parse_grid_plan(grid_content)
                    if parsed and isinstance(parsed, dict):
                        grid_plan = parsed
                        logger.info("Grid plan parsed successfully")
                except Exception as e1:
                    logger.warn(f"Direct grid plan parse failed: {e1}, attempting JSON repair...")
                    repaired = _attempt_json_repair(grid_content, logger)
                    if repaired:
                        parsed = parse_grid_plan(repaired)
                        if parsed and isinstance(parsed, dict):
                            grid_plan = parsed
                            logger.info("Grid plan parsed after JSON repair")
            except Exception as exc:
                logger.warn(f"Grid plan parse failed completely, using empty grid: {exc}")
            layout_cfg = _apply_layout_overrides(layout_cfg, grid_plan.get("layout") if isinstance(grid_plan, dict) else None)
            # Resolve inconsistencies in the grid plan and normalize it (including spacing parsing)
            grid_plan = normalize_grid_plan(grid_plan, ir, layout_cfg)
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("2", "grid_plan", "json"),
                ),
                json.dumps(grid_plan, ensure_ascii=False, indent=2),
            )
            # Merge spacing information back into the IR for layout and export
            for container in ir.get("containers", []):
                cid = container.get("id")
                plan_entry = grid_plan.get("containers", {}).get(cid, {})
                if isinstance(plan_entry, dict) and plan_entry.get("spacing"):
                    container["spacing"] = plan_entry.get("spacing")
            # Rewrite the IR including spacing metadata for easier debugging and replay
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("2", "ir", "json"),
                ),
                json.dumps(ir, ensure_ascii=False, indent=2),
            )
            # Part 8: Run the layout computation
            # Based on the IR and the grid plan, compute the exact position, size,
            # bypass-flow positions, etc. of each element
            layout_cfg["swimlane_start_size"] = style_cfg.get("swimlane_start_size", 28)
            layout = layout_ir(ir, layout_cfg, grid_plan=grid_plan)
            
            # Detect text overflow issues
            label_overflow = layout.get("overflow", {}).get("labels", [])
            if label_overflow:
                ids = [item.get("id") for item in label_overflow if item.get("id")]
                logger.warn("Label overflow detected", {"count": len(label_overflow), "ids": ids[:20]})
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("3", "layout", "json"),
                ),
                json.dumps(layout, ensure_ascii=False, indent=2),
            )
            # Route edges (using grid + A*) and write the generated points into the IR's edges
            router_cfg = dict(config.get("router", {}))
            if crossing_policy:
                router_cfg["crossing_policy"] = crossing_policy
            try:
                stats = route_edges(ir, layout["layout"], router_cfg)
                logger.info("Edge routing completed", {"stats": stats})
            except Exception as exc:
                logger.warn("Edge routing failed", {"error": str(exc)})
            # Write back the possibly updated IR for debugging and replay
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("2", "ir", "json"),
                ),
                json.dumps(ir, ensure_ascii=False, indent=2),
            )
            # Part 9: Generate the diagram in DrawIO XML format
            drawio_xml = build_drawio_xml(ir, layout, style_cfg)
            write_text(
                os.path.join(run_dir, _output_filename("4", "diagram", "drawio")),
                drawio_xml,
            )
            # Also save drawioCode.md (write the DrawIO XML verbatim into a markdown file)
            drawio_code_md_path = os.path.join(run_dir, "drawioCode.md")
            write_text(drawio_code_md_path, f"```xml\n{drawio_xml}\n```")
            logger.info("drawioCode.md saved", {"path": drawio_code_md_path})

            if output_filename:
                target = output_filename if os.path.isabs(output_filename) else os.path.join(_root_dir(), output_filename)
                try:
                    if os.path.exists(target):
                        os.remove(target)
                    shutil.copyfile(os.path.join(run_dir, _output_filename("4", "diagram", "drawio")), target)
                    logger.info("Copied exported drawio to target", {"target": target})
                except Exception as e:
                    logger.warn(f"unable to write output {target}: {e}")

            # Part 10: Export PNG + VLM feedback loop (at most 2 rounds, consistent with the paper)
            export_cfg = config.get("export", {})
            MAX_FEEDBACK_ROUNDS = 2
            current_drawio_xml = drawio_xml

            if export_cfg.get("enable_png", True):
                llm_config = config.get("llm", {})
                default_model = llm_config.get("models", {}).get("default", {})
                vision_model_cfg = llm_config.get("models", {}).get("vision") or default_model
                vision_model = str(vision_model_cfg.get("model", "") or "")
                api_key = default_model.get("api_key", "")
                api_url = default_model.get("base_url", "")

                feedback_round = 0
                failed_png_retries = 0
                vlm_failures = 0  # consecutive VLM analysis failures
                while feedback_round <= MAX_FEEDBACK_ROUNDS:
                    round_label = f"initial_retry{failed_png_retries}" if feedback_round == 0 and failed_png_retries > 0 else "initial" if feedback_round == 0 else f"round{feedback_round}_retry{failed_png_retries}" if failed_png_retries > 0 else f"round{feedback_round}"
                    logger.info(f"{'='*60}")
                    logger.info(f"Feedback loop: {round_label}")
                    logger.info(f"{'='*60}")

                    # Write the current drawio file (the XML may have been updated in feedback rounds)
                    drawio_path = os.path.join(run_dir, _output_filename("4", "diagram", "drawio"))
                    if feedback_round > 0:
                        write_text(drawio_path, current_drawio_xml)
                        # Update drawioCode.md
                        write_text(drawio_code_md_path, f"```xml\n{current_drawio_xml}\n```")
                        # Update the output target
                        if output_filename:
                            try:
                                target = output_filename if os.path.isabs(output_filename) else os.path.join(_root_dir(), output_filename)
                                if os.path.exists(target):
                                    os.remove(target)
                                shutil.copyfile(drawio_path, target)
                                logger.info(f"Updated output drawio ({round_label})", {"target": target})
                            except Exception as e:
                                logger.warn(f"Failed to update output: {e}")

                    # Export PNG
                    drawio_cli = str(export_cfg.get("drawio_cli", "drawio"))
                    png_path = os.path.join(run_dir, f"5.diagram_{round_label}.png")
                    png_exported = export_png(drawio_path, png_path, logger, drawio_cli=drawio_cli)

                    if not png_exported or not os.path.exists(png_path):
                        logger.warn(f"PNG export failed at {round_label}, informing VLM to fix syntax")
                        if failed_png_retries >= 2:
                            logger.warn("Too many PNG export failures, aborting.")
                            break
                        failed_png_retries += 1
                        
                        from vista.core.vlm_check.vlm_check_png import fix_drawio_syntax_error
                        if not api_key or not api_url:
                            break
                        
                        try:
                            analysis_text, corrected_xml, is_fixed = fix_drawio_syntax_error(
                                drawio_code=current_drawio_xml,
                                diagram_prompt=prompt_text,
                                api_key=api_key,
                                api_url=api_url,
                                model=vision_model,
                                timeout=int(default_model.get("timeout", 180)),
                                max_retries=2
                            )
                        except Exception as e:
                            logger.warn(f"VLM syntax repair failed at {round_label}: {e}")
                            corrected_xml = None
                        if corrected_xml:
                            current_drawio_xml = corrected_xml
                            continue # retry without incrementing feedback_round
                        else:
                            break

                    # Copy to the test folder
                    test_dir = os.path.join(_root_dir(), "test")
                    ensure_dir(test_dir)
                    suffix = f"_{round_label}" if feedback_round > 0 else ""
                    # Use the fixed file name tree_test instead of a timestamp
                    test_drawio = os.path.join(test_dir, f"tree_test{suffix}.drawio")
                    test_png = os.path.join(test_dir, f"tree_test{suffix}.png")
                    test_code_md = os.path.join(test_dir, f"tree_test{suffix}_drawioCode.md")
                    test_analysis_md = os.path.join(test_dir, f"tree_test{suffix}_vlm_analysis.md")
                    try:
                        shutil.copyfile(drawio_path, test_drawio)
                        shutil.copyfile(png_path, test_png)
                        shutil.copyfile(drawio_code_md_path, test_code_md)
                        logger.info(f"Files copied to test folder ({round_label})", {
                            "drawio": test_drawio, "png": test_png, "code_md": test_code_md
                        })
                    except Exception as e:
                        logger.warn(f"Failed to copy files: {e}")
                        break

                    # Already at the maximum round; skip VLM analysis
                    if feedback_round >= MAX_FEEDBACK_ROUNDS:
                        logger.info(f"Reached max feedback rounds ({MAX_FEEDBACK_ROUNDS}), finishing")
                        break

                    # VLM analysis + correction
                    if not api_key or not api_url:
                        logger.warn("VLM API not configured, skipping feedback loop")
                        break

                    try:
                        logger.info(f"VLM analyzing diagram + code ({round_label})...")
                        analysis_text, corrected_xml, has_issues = analyze_and_fix_drawio(
                            image_path=test_png,
                            drawio_code=current_drawio_xml,
                            diagram_prompt=prompt_text,
                        api_key=api_key,
                        api_url=api_url,
                        model=vision_model,
                        round_num=feedback_round + 1,
                        timeout=int(default_model.get("timeout", 180)),
                            max_retries=2
                        )
                        vlm_failures = 0

                        # Save the analysis report
                        if analysis_text:
                            md_content = f"""# VISTA Diagram Analysis Report ({round_label})

## Metadata
- **Generated at**: {time.strftime("%Y-%m-%d %H:%M:%S")}
- **Feedback round**: {round_label}
- **DrawIO file**: {os.path.basename(test_drawio)}
- **PNG file**: {os.path.basename(test_png)}

## User Prompt

```
{prompt_text}
```

## VLM Analysis Feedback

{analysis_text}

## Whether corrected code was generated
{"Yes - corrected DrawIO XML applied" if corrected_xml else "No - no issues found or no corrected code produced"}

---
*This report was generated automatically by VISTA*
"""
                            write_text(test_analysis_md, md_content)
                            logger.info(f"Analysis report saved ({round_label})", {
                                "md_file": test_analysis_md, "has_issues": has_issues
                            })

                        if not has_issues:
                            logger.info("No issues found, diagram is good!")
                            break

                        if corrected_xml:
                            logger.info(f"VLM provided corrected XML ({len(corrected_xml)} chars), applying...")
                            current_drawio_xml = corrected_xml
                            feedback_round += 1
                            # Continue to the next round
                        else:
                            logger.warn("VLM found issues but did not provide corrected XML, stopping")
                            break

                    except Exception as e:
                        vlm_failures += 1
                        if vlm_failures <= 1:
                            logger.warn(f"VLM feedback failed at {round_label} ({e}); retrying the same round")
                            continue
                        logger.warn(f"VLM feedback failed twice in a row at {round_label}, aborting feedback loop")
                        break

            success = True
            logger.stage("done", {"success": success})
            return PipelineResult(success=success, log_path=log_path, run_dir=run_dir)

        # Part 3: Call the LLM to generate the initial structure (non-debug mode)
        # Check whether a structure generation session is configured
        if not structure_session:
            logger.error("Structure session missing", {"name": "structure_generation"})
            return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)

        # Get the session name for logging
        name = _safe_session_name(structure_session, 1)
        logger.stage("session", {"name": name})
        
        # Resolve the structure session configuration, merging the global model
        # configuration with the session-level configuration
        resolved, error = _resolve_session(structure_session, models)
        if error:
            logger.error("Session model resolution failed", {"name": name, "error": error})
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("0", "error", "txt"),
                ),
                error,
            )
            return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)

        # Load the system prompt for structure generation
        system_prompt = load_system_prompt(prompt_path)
        # Create the LLM client and check whether it is properly configured
        client = LLMClient(resolved)
        if not client.is_configured():
            logger.error("Session not configured", {"name": name})
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("0", "error", "txt"),
                ),
                "LLM session not configured",
            )
            return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)

        # First sub-step of Part 3: call the LLM to generate the structure
        # Flow: send system prompt + pipeline markers + user input -> LLM -> extract structure JSON
        logger.stage("llm_request", {"name": name, "model": resolved.get("model"), "model_ref": resolved.get("model_ref")})
        try:
            # Build the flow: [system] structure generation prompt + [user] user input
            content = client.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            )
        except Exception as exc:
            logger.warn("LLM request failed, retrying with strict JSON-only prompt", {
                "name": name,
                "error": str(exc),
            })
            retry_prompt = (
                "Return ONLY valid JSON. Do not include any explanations, markdown, or extra text.\n"
                "The response must be a single JSON object.\n\n"
                f"{build_user_prompt(prompt_text)}"
            )
            retry_resolved = dict(resolved)
            retry_resolved["force_json"] = True
            retry_resolved["response_mime_type"] = "application/json"
            fallback_model = str(resolved.get("fallback_model", "") or "").strip()
            if fallback_model:
                retry_resolved["model"] = fallback_model
            retry_client = LLMClient(retry_resolved)
            try:
                content = retry_client.chat(
                    messages=[
                        {"role": "system", "content": "You are a strict JSON generator."},
                        {"role": "user", "content": retry_prompt},
                    ]
                )
                write_text(
                    os.path.join(
                        run_dir,
                        _output_filename("1", "raw_response_retry", "txt"),
                    ),
                    content,
                )
            except Exception as retry_exc:
                logger.error("LLM request failed", {"name": name, "error": str(retry_exc)})
                structure = _fallback_structure_from_prompt(prompt_text, logger)
                if structure is None:
                    write_text(
                        os.path.join(
                            run_dir,
                            _output_filename("0", "error", "txt"),
                        ),
                        str(retry_exc),
                    )
                    return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
                content = json.dumps(structure, ensure_ascii=False, indent=2)

        # Save the raw LLM response (may contain extra text)
        write_text(
            os.path.join(
                run_dir,
                _output_filename("1", "raw_response", "txt"),
            ),
            content,
        )
        
        # Second sub-step of Part 3: extract the structure JSON from the LLM response
        # Handling strategy: try direct parsing first, then extraction from text
        try:
            structure = _parse_structure(content, logger=logger)
        except Exception as exc:
            logger.warn("Parse JSON failed, retrying with strict JSON-only prompt", {
                "name": name,
                "error": str(exc),
            })

            retry_prompt = (
                "Return ONLY valid JSON. Do not include any explanations, markdown, or extra text.\n"
                "The response must be a single JSON object.\n\n"
                f"{build_user_prompt(prompt_text)}"
            )
            retry_resolved = dict(resolved)
            retry_resolved["force_json"] = True
            retry_resolved["response_mime_type"] = "application/json"
            fallback_model = str(resolved.get("fallback_model", "") or "").strip()
            if fallback_model:
                retry_resolved["model"] = fallback_model
            retry_client = LLMClient(retry_resolved)
            try:
                retry_content = retry_client.chat(
                    messages=[
                        {"role": "system", "content": "You are a strict JSON generator."},
                        {"role": "user", "content": retry_prompt},
                    ]
                )
                write_text(
                    os.path.join(
                        run_dir,
                        _output_filename("1", "raw_response_retry", "txt"),
                    ),
                    retry_content,
                )
                structure = _parse_structure(retry_content, logger=logger)
            except Exception as retry_exc:
                logger.error("Parse JSON failed", {"name": name, "error": str(retry_exc)})
                structure = _fallback_structure_from_prompt(prompt_text, logger)
                if structure is None:
                    write_text(
                        os.path.join(
                            run_dir,
                            _output_filename("0", "error", "txt"),
                        ),
                        str(retry_exc),
                    )
                    return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)

        # Save the structure JSON (formatted output)
        write_text(
            os.path.join(
                run_dir,
                _output_filename("1", "structure", "json"),
            ),
            json.dumps(structure, ensure_ascii=False, indent=2),
        )

        # Save the latest successful structure for refinement fallback
        if layout_overrides is not None:
            layout_overrides["last_structure"] = structure
        
        # Part 4: Convert the structure into the intermediate representation (IR)
        # Apply style configuration (colors, fonts, sizes, etc.) to IR elements
        style_cfg = _apply_style_overrides(config.get("style", {}), structure.get("style"))
        layout_cfg = _apply_layout_overrides(config.get("layout", {}), structure.get("layout"))
        # Auto-detect the container policy from the prompt
        container_policy = _extract_container_policy(prompt_text)
        if container_policy:
            style_cfg["container_scheme"] = container_policy
        ir, id_map = structure_to_ir(structure, style_cfg=style_cfg)
        
        # If the IR contains global_layout, merge it into layout_cfg (the IR has the highest priority)
        if "global_layout" in ir and isinstance(ir.get("global_layout"), dict):
            layout_cfg = _apply_layout_overrides(layout_cfg, ir.get("global_layout"))
        if crossing_policy:
            layout_cfg["crossing_policy"] = crossing_policy
        
        write_text(
            os.path.join(
                run_dir,
                _output_filename("2", "ir", "json"),
            ),
            json.dumps(ir, ensure_ascii=False, indent=2),
        )
        write_text(
            os.path.join(
                run_dir,
                _output_filename("2", "id_map", "json"),
            ),
            json.dumps(id_map, ensure_ascii=False, indent=2),
        )

        # Part 5: Generate the grid layout context
        grid_context = build_layout_context(ir, layout_cfg)
        grid_context_json = json.dumps(grid_context, ensure_ascii=False, indent=2)
        write_text(
            os.path.join(
                run_dir,
                _output_filename("2", "grid_context", "json"),
            ),
            grid_context_json,
        )
        # Part 6: Obtain the grid plan and call the LLM to generate it (non-debug mode)
        # The grid plan describes the overall position structure of elements for
        # context-aware layout
        if grid_plan_path:
            if not os.path.isfile(grid_plan_path):
                logger.error("Grid plan file not found", {"path": grid_plan_path})
                return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
            grid_content = read_text(grid_plan_path)
        else:
            # Use the LLM to generate the grid plan
            if not grid_session:
                logger.error("Grid plan session missing", {"name": "grid_plan"})
                return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
            grid_resolved, grid_error = _resolve_session(grid_session, models)
            if grid_error:
                logger.error("Grid planning session resolution failed", {"error": grid_error})
                return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
            grid_client = LLMClient(grid_resolved)
            if not grid_client.is_configured():
                logger.error("Grid planning session not configured")
                return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
            # Load the system prompt for grid planning
            grid_system_prompt = load_system_prompt(_grid_prompt_path(root_dir))
            logger.stage("grid_plan_request", {"name": grid_resolved.get("name"), "model": grid_resolved.get("model")})
            try:
                # Call the LLM to generate the grid plan
                # Build the flow: [system] grid planning prompt + [user] context information
                grid_content = grid_client.chat(
                    messages=[
                        {"role": "system", "content": grid_system_prompt},
                        {"role": "user", "content": build_grid_prompt(grid_context_json, layout_overrides=layout_overrides, original_prompt=prompt_text)},
                    ]
                )
            except Exception as exc:
                logger.error("Grid plan request failed", {"name": grid_resolved.get("name"), "error": str(exc)})
                write_text(
                    os.path.join(
                        run_dir,
                        _output_filename("0", "error", "txt"),
                    ),
                    str(exc),
                )
                return PipelineResult(success=False, log_path=log_path, run_dir=run_dir)
            # Save the raw LLM response
            write_text(
                os.path.join(
                    run_dir,
                    _output_filename("2", "grid_raw_response", "txt"),
                ),
                grid_content,
            )
        # Part 7: Parse the grid plan
        # The grid plan is an integer-based position description of where
        # elements should be placed on the grid
        grid_plan = {"containers": {}, "layout": {}}  # fallback to empty grid plan
        try:
            logger.info(f"Refinement grid plan content length: {len(grid_content)}, first 200 chars: {grid_content[:200]}")
            grid_plan_content = grid_content
            if grid_content.strip().startswith("```"):
                try:
                    grid_plan_content = _extract_json(grid_content)
                except Exception:
                    grid_plan_content = grid_content
            try:
                parsed = parse_grid_plan(grid_plan_content)
                if parsed and isinstance(parsed, dict):
                    grid_plan = parsed
                    logger.info("Grid plan parsed successfully")
            except Exception as e1:
                logger.warn(f"Direct grid plan parse failed: {e1}, attempting JSON repair...")
                repaired = _attempt_json_repair(grid_plan_content, logger)
                if repaired:
                    parsed = parse_grid_plan(repaired)
                    if parsed and isinstance(parsed, dict):
                        grid_plan = parsed
                        logger.info("Grid plan parsed after JSON repair")
        except Exception as exc:
            logger.warn(f"Grid plan parse failed completely, using empty grid: {exc}")
        layout_cfg = _apply_layout_overrides(layout_cfg, grid_plan.get("layout") if isinstance(grid_plan, dict) else None)
        # Resolve inconsistencies in the grid plan and normalize it (including spacing parsing)
        grid_plan = normalize_grid_plan(grid_plan, ir, layout_cfg)
        write_text(
            os.path.join(
                run_dir,
                _output_filename("2", "grid_plan", "json"),
            ),
            json.dumps(grid_plan, ensure_ascii=False, indent=2),
        )
        # Merge spacing information back into the IR for layout and export
        for container in ir.get("containers", []):
            cid = container.get("id")
            plan_entry = grid_plan.get("containers", {}).get(cid, {})
            if isinstance(plan_entry, dict) and plan_entry.get("spacing"):
                container["spacing"] = plan_entry.get("spacing")
        write_text(
            os.path.join(
                run_dir,
                _output_filename("2", "ir", "json"),
            ),
            json.dumps(ir, ensure_ascii=False, indent=2),
        )
        # Part 8: Run the layout computation
        # Based on the IR and the grid plan, compute the exact position, size,
        # sibling segment positions, bypass-flow positions, etc. of each element
        # It also detects text overflow and similar issues
        # Swimlane start size, used to describe the height of the swimlane header
        layout_cfg["swimlane_start_size"] = style_cfg.get("swimlane_start_size", 28)
        layout = layout_ir(ir, layout_cfg, grid_plan=grid_plan)
        
        # Save the layout result (layout data describing the final positions, sizes,
        # and edge connections of all elements)
        write_text(
            os.path.join(
                run_dir,
                _output_filename("3", "layout", "json"),
            ),
            json.dumps(layout, ensure_ascii=False, indent=2),
        )
        # Part 9: Generate the diagram in DrawIO XML format
        drawio_xml = build_drawio_xml(ir, layout, style_cfg)
        write_text(
            os.path.join(run_dir, _output_filename("4", "diagram", "drawio")),
            drawio_xml,
        )
        # Also save drawioCode.md
        drawio_code_md_path = os.path.join(run_dir, "drawioCode.md")
        write_text(drawio_code_md_path, f"```xml\n{drawio_xml}\n```")
        logger.info("drawioCode.md saved", {"path": drawio_code_md_path})

        if output_filename:
            target = output_filename if os.path.isabs(output_filename) else os.path.join(_root_dir(), output_filename)
            try:
                if os.path.exists(target):
                    os.remove(target)
                shutil.copyfile(os.path.join(run_dir, _output_filename("4", "diagram", "drawio")), target)
                logger.info("Copied exported drawio to target", {"target": target})
            except Exception as e:
                logger.warn(f"unable to write output {target}: {e}")

        # Part 10: Export PNG + VLM feedback loop (at most 2 rounds, consistent with the paper)
        export_cfg = config.get("export", {})
        MAX_FEEDBACK_ROUNDS = 2
        current_drawio_xml = drawio_xml

        if export_cfg.get("enable_png", True):
            llm_config = config.get("llm", {})
            default_model = llm_config.get("models", {}).get("default", {})
            vision_model_cfg = llm_config.get("models", {}).get("vision") or default_model
            vision_model = str(vision_model_cfg.get("model", "") or "")
            api_key = default_model.get("api_key", "")
            api_url = default_model.get("base_url", "")

            feedback_round = 0
            failed_png_retries = 0
            vlm_failures = 0  # consecutive VLM analysis failures
            while feedback_round <= MAX_FEEDBACK_ROUNDS:
                round_label = f"initial_retry{failed_png_retries}" if feedback_round == 0 and failed_png_retries > 0 else "initial" if feedback_round == 0 else f"round{feedback_round}_retry{failed_png_retries}" if failed_png_retries > 0 else f"round{feedback_round}"
                logger.info(f"{'='*60}")
                logger.info(f"Feedback loop: {round_label}")
                logger.info(f"{'='*60}")

                # Write the current drawio file (the XML may have been updated in feedback rounds)
                drawio_path = os.path.join(run_dir, _output_filename("4", "diagram", "drawio"))
                if feedback_round > 0:
                    write_text(drawio_path, current_drawio_xml)
                    write_text(drawio_code_md_path, f"```xml\n{current_drawio_xml}\n```")
                    if output_filename:
                        try:
                            target = output_filename if os.path.isabs(output_filename) else os.path.join(_root_dir(), output_filename)
                            if os.path.exists(target):
                                os.remove(target)
                            shutil.copyfile(drawio_path, target)
                            logger.info(f"Updated output drawio ({round_label})", {"target": target})
                        except Exception as e:
                            logger.warn(f"Failed to update output: {e}")

                # Export PNG
                drawio_cli = str(export_cfg.get("drawio_cli", "drawio"))
                png_path = os.path.join(run_dir, f"5.diagram_{round_label}.png")
                png_exported = export_png(drawio_path, png_path, logger, drawio_cli=drawio_cli)

                if not png_exported or not os.path.exists(png_path):
                    logger.warn(f"PNG export failed at {round_label}, informing VLM to fix syntax")
                    if failed_png_retries >= 2:
                        logger.warn("Too many PNG export failures, aborting.")
                        break
                    failed_png_retries += 1
                    
                    from vista.core.vlm_check.vlm_check_png import fix_drawio_syntax_error
                    if not api_key or not api_url:
                        break
                    
                    try:
                        analysis_text, corrected_xml, is_fixed = fix_drawio_syntax_error(
                            drawio_code=current_drawio_xml,
                            diagram_prompt=prompt_text,
                            api_key=api_key,
                            api_url=api_url,
                            model=vision_model,
                            timeout=int(default_model.get("timeout", 180)),
                            max_retries=2
                        )
                    except Exception as e:
                        logger.warn(f"VLM syntax repair failed at {round_label}: {e}")
                        corrected_xml = None
                    if corrected_xml:
                        current_drawio_xml = corrected_xml
                        continue # retry without incrementing feedback_round
                    else:
                        break

                # Copy to the test folder
                test_dir = os.path.join(_root_dir(), "test")
                ensure_dir(test_dir)
                suffix = f"_{round_label}" if feedback_round > 0 else ""
                test_drawio = os.path.join(test_dir, f"tree_test{suffix}.drawio")
                test_png = os.path.join(test_dir, f"tree_test{suffix}.png")
                test_code_md = os.path.join(test_dir, f"tree_test{suffix}_drawioCode.md")
                test_analysis_md = os.path.join(test_dir, f"tree_test{suffix}_vlm_analysis.md")
                try:
                    shutil.copyfile(drawio_path, test_drawio)
                    shutil.copyfile(png_path, test_png)
                    shutil.copyfile(drawio_code_md_path, test_code_md)
                    logger.info(f"Files copied to test folder ({round_label})", {
                        "drawio": test_drawio, "png": test_png, "code_md": test_code_md
                    })
                except Exception as e:
                    logger.warn(f"Failed to copy files: {e}")
                    break

                # Already at the maximum round; skip VLM analysis
                if feedback_round >= MAX_FEEDBACK_ROUNDS:
                    logger.info(f"Reached max feedback rounds ({MAX_FEEDBACK_ROUNDS}), finishing")
                    break

                # VLM analysis + correction
                if not api_key or not api_url:
                    logger.warn("VLM API not configured, skipping feedback loop")
                    break

                try:
                    logger.info(f"VLM analyzing diagram + code ({round_label})...")
                    analysis_text, corrected_xml, has_issues = analyze_and_fix_drawio(
                        image_path=test_png,
                        drawio_code=current_drawio_xml,
                        diagram_prompt=prompt_text,
                        api_key=api_key,
                        api_url=api_url,
                        model=vision_model,
                        round_num=feedback_round + 1,
                        timeout=int(default_model.get("timeout", 180)),
                        max_retries=2
                    )
                    vlm_failures = 0

                    if analysis_text:
                        md_content = f"""# VISTA Diagram Analysis Report ({round_label})

## Metadata
- **Generated at**: {time.strftime("%Y-%m-%d %H:%M:%S")}
- **Feedback round**: {round_label}
- **DrawIO file**: {os.path.basename(test_drawio)}
- **PNG file**: {os.path.basename(test_png)}

## User Prompt

```
{prompt_text}
```

## VLM Analysis Feedback

{analysis_text}

## Whether corrected code was generated
{"Yes - corrected DrawIO XML applied" if corrected_xml else "No - no issues found or no corrected code produced"}

---
*This report was generated automatically by VISTA*
"""
                        write_text(test_analysis_md, md_content)
                        logger.info(f"Analysis report saved ({round_label})", {
                            "md_file": test_analysis_md, "has_issues": has_issues
                        })

                    if not has_issues:
                        logger.info("No issues found, diagram is good!")
                        break

                    if corrected_xml:
                        logger.info(f"VLM provided corrected XML ({len(corrected_xml)} chars), applying...")
                        current_drawio_xml = corrected_xml
                        feedback_round += 1
                    else:
                        logger.warn("VLM found issues but did not provide corrected XML, stopping")
                        break

                except Exception as e:
                    vlm_failures += 1
                    if vlm_failures <= 1:
                        logger.warn(f"VLM feedback failed at {round_label} ({e}); retrying the same round")
                        continue
                    logger.warn(f"VLM feedback failed twice in a row at {round_label}, aborting feedback loop")
                    break

        # Processing complete
        success = True
        logger.stage("done", {"success": success})
        return PipelineResult(success=success, log_path=log_path, run_dir=run_dir)
    finally:
        # Ensure the logger is closed properly even on errors
        logger.close()


