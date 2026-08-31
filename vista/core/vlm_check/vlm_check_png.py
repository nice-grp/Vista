import json
import os
import base64
import time
import urllib.parse
import requests
from typing import Optional


def _uses_google_protocol(api_url: str) -> bool:
    """Only use the Google Gemini wire format for clearly Google endpoints.

    Everything else (OpenAI-compatible endpoints, including DeepSeek) goes
    through the standard /chat/completions protocol.
    """
    url = (api_url or "").lower()
    return "googleapis.com" in url or "/google/" in url


def _normalize_openai_chat_url(api_url: str) -> str:
    url = (api_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme and parsed.netloc and not parsed.path:
        return f"{parsed.scheme}://{parsed.netloc}/v1/chat/completions"
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def _build_openai_payload(model: str, prompt: str, image_base64: Optional[str] = None) -> dict:
    content = [{"type": "text", "text": prompt}]
    if image_base64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_base64}"},
        })
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 1.0,
    }


def _build_google_payload(prompt: str, image_base64: Optional[str] = None) -> dict:
    parts = [{"text": prompt}]
    if image_base64:
        parts.append({
            "inline_data": {
                "mime_type": "image/png",
                "data": image_base64
            }
        })
    return {"contents": [{"parts": parts}]}


def _extract_text(result: dict) -> Optional[str]:
    if "choices" in result and result["choices"]:
        content = result["choices"][0].get("message", {}).get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
            return text or None
    if "candidates" in result and result["candidates"]:
        candidate = result["candidates"][0]
        if "content" in candidate and "parts" in candidate["content"]:
            parts = candidate["content"]["parts"]
            if parts and "text" in parts[0]:
                return parts[0]["text"]
    return None


def _track_usage(result: dict) -> None:
    from vista.util.token_tracker import get_tracker
    usage = result.get("usage", {})
    if usage:
        get_tracker().add_vision_tokens(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        return
    usage_meta = result.get("usageMetadata", {})
    get_tracker().add_vision_tokens(usage_meta.get("promptTokenCount", 0), usage_meta.get("candidatesTokenCount", 0))

def analyze_image_with_vlm(
    image_path: str,
    api_key: str = "",
    diagram_prompt: Optional[str] = None,
    node_positions: Optional[dict] = None,
    api_url: str = "https://api.deepseek.com",
    model: str = "",
    timeout: int = 180,
    max_retries: int = 3
) -> tuple[Optional[str], bool]:
    api_key = api_key or os.environ.get("VISTA_API_KEY", "")
    try:
        _node_positions = node_positions
        with open(image_path, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")
        
        analysis_prompt = r"""You are a diagram layout QA assistant. Based on the 'diagram generation prompt' below and the provided PNG image,
analyze the layout problems of this diagram and provide a detailed revision plan.

 Important notice: The issues and revision plans you produce will be consumed by the diagram repair module to automatically improve the diagram.
Therefore, make sure your feedback is detailed, specific, and actionable so that another model can understand and execute the improvements accurately. Also, if the diagram layout is already sufficiently clear, avoid over-analyzing or making unnecessary suggestions; keep your feedback concise and targeted.

 **Key checkpoints (you must check these items):**
===============================================================
Before analyzing, focus on the following common problems:
0. **Missing or incorrect elements**
    - Check whether key elements are missing from the diagram (e.g., nodes, connectors, labels)
    - Check whether elements were wrongly replaced or misconnected (e.g., wrong node label, connector pointing to the wrong target)

1. **Node overlapping (NODE OVERLAPPING):**
   - Check whether any node (box) physically overlaps with other nodes
   - Check whether node edges touch each other or exceed the view boundary
   - Check whether text inside a node overlaps other nodes
   - Identify exactly which node pairs overlap

2. **Arrow crossing (ARROW CROSSING):**
   - Check whether connectors (arrows) cross each other unnecessarily
   - Pay special attention to the position and number of crossing points
   - Determine whether the crossings could be avoided by adjusting node positions
   - Identify exactly which two arrows cross

3. **Arrow through box (ARROW THROUGH BOX):**
   - Check whether any arrow passes through other nodes (boxes)
   - Note whether an arrow intersects nodes that are neither its source nor its target
   - Determine whether an arrow touches the boundary of another node mid-route
   - Identify exactly which arrow passes through which node

4. **Text fitting (TEXT FITTING):**
   - Check whether text inside a node is too large, overlapping the node boundary or extending beyond it
   - Check whether text overlaps other nodes or arrows
   - Identify exactly which nodes have text-fitting problems

 Core principle: **Prioritize solving layout problems by re-planning box positions**
===============================================================
When analyzing each problem, first consider:
1. **Can this problem be solved by modifying layout parameters?**
   - Adjust node coordinates (x, y) to avoid overlaps and crossings
   - Adjust gap_x, gap_y (node spacing)
   - Adjust margin (overall page margin)
   - Change root_layout ('h' for horizontal or 'v' for vertical growth direction)
   - Adjust the container's layout direction
   - Change the canvas size and shift some components

2. **Can this problem be solved by changing arrow styles?**
   - Adjust the curvature of arrows (curve)
   - Change the connection points (e.g., from center connection to perimeter connection)
   - Use a different line type (straight, curved, orthogonal, etc.)

3. **Can this problem be solved by adjusting the node/container hierarchy?**
   - For example: move some nodes into or out of containers
   - Reorganize the nested container structure
   - Change the node's position within the hierarchy


4. **Can this problem be solved by adjusting node grouping?**
   - Create new logical group containers
   - Split or merge existing containers
   - Change which container a node belongs to

**Only consider other solutions when position re-planning and layout parameter tuning both fail to solve the problem.**

Analysis requirements:
1. **Problem identification**: List all layout defects of the diagram, using numbering or bullet points. Pay special attention to these three categories:
   - Node overlapping (NODE OVERLAPPING): specify exactly which node pairs overlap
   - Arrow crossing (ARROW CROSSING): specify exactly which two arrows cross and where the crossing point is
   - Arrow through box (ARROW THROUGH BOX): specify exactly which arrow passes through which node

2. **Detailed revision plans (must follow the priority order)**: For each problem, provide revision plans in the following priority order:

   **Priority 1 - Position re-planning (highest priority)**:
   - Concrete manifestation of the problem
   - **Box position adjustment plan**: explain in detail how to reorganize the hierarchy structure
     * Which nodes should be moved into which container
     * Which containers should be created/deleted/merged
     * How the hierarchical relationships of nodes should be adjusted
     * Provide an example of the revised hierarchy structure (JSON format)
   - Expected improvement

   **Priority 2 - Layout parameter tuning**:
   - Concrete layout parameter change suggestions
     * gap_x: current value -> suggested value (e.g., 30 -> 60)
     * gap_y: current value -> suggested value
     * margin: current value -> suggested value
     * root_layout: current value -> suggested value ('h' or 'v')
   - Explain why these parameters would solve the problem

   **Priority 3 - Other solutions** (only when the above plans cannot solve the problem):
   - Line routing, colors, labels, and other adjustments

3. **Priority ordering**: Sort problems from highest to lowest impact on user experience.
4. Do not restate the image content or the generation prompt.
5. If no obvious layout issues are found, output exactly: No obvious layout issues found.

Output format example:
1. **Problem**: Multiple service nodes are crowded together, edges overlap, and they are hard to distinguish

   **Revision plan (Priority 1 - position re-planning)**:
   - Goal: spread the nodes apart by reorganizing the container structure, creating clear logical partitions
   - Current structural problem: all service nodes are laid out flat in the same container
   - **Detailed position adjustment plan**:
     * Create two sub-containers: "Frontend Services" and "Backend Services"
     * Move API Gateway and Web Server into "Frontend Services"
     * Move Order Service, Payment Service, and Inventory Service into "Backend Services"
     * Example of the revised hierarchy structure:
       ```json
       {"Services": [
         {"Frontend Services": ["API Gateway", "Web Server"]},
         {"Backend Services": ["Order Service", "Payment Service", "Inventory Service"]}
       ]}
       ```
   - Expected effect: nodes are naturally separated into different regions, spacing increases automatically, and edges no longer overlap

   **Revision plan (Priority 2 - layout parameter tuning)**:
   - If you prefer not to change the structure, adjust the layout parameters instead:
     * gap_x: 30 -> 80 (increase horizontal spacing)
     * gap_y: 20 -> 60 (increase vertical spacing)
     * Set in the layout object: {"gap_x": 80, "gap_y": 60}
   - This directly increases the physical distance between nodes

2. **Problem**: Arrow lines cross chaotically and the flow direction is unclear

   **Revision plan (Priority 1 - position re-planning)**:
   - Goal: reduce line crossings by adjusting the node layout order
   - Current problem: the node ordering does not match the data flow direction
   - **Detailed position adjustment plan**:
     * Reorder the nodes in the hierarchy according to the data flow direction
     * For example, an order like ["User Input", "Data Processing", "Result Output"]
     * Place frequently connected nodes adjacent to each other
     * Revised hierarchy order (in flow order):
       ["Node A", "Node B", "Node C", "Node D"]
   - Expected effect: lines connect along the natural flow direction, greatly reducing crossings

   **Revision plan (Priority 2 - layout parameter tuning)**:
   - Change the layout direction to match the flow:
     * root_layout: "v" -> "h" (switch to horizontal layout)
     * Or set the container layout direction in style
   - This makes the flow proceed along one main direction
"""
        
        if _node_positions:
            node_coords_str = json.dumps(_node_positions, indent=2, ensure_ascii=False)
            analysis_prompt += f"""

## Current node coordinate information of the diagram (for precisely locating problems)

Below are the exact coordinates of all nodes in the current diagram (to help the AI accurately identify and correlate problems):
```json
{node_coords_str}
```

**Coordinate format notes**:
- x, y: coordinates of the node's top-left corner (pixels)
- width, height: node dimensions
- Using this coordinate information, you can precisely:
  * Identify which nodes are too close together (possibly overlapping)
  * Trace arrow positions and potential crossing points
  * Suggest concrete move distances (e.g., move a node from (500, 300) to (600, 350))

**In your improvement suggestions, please:**
1. Explicitly state the current coordinates of the problematic nodes
2. Suggest new coordinates (even if you cannot determine the exact values, propose a direction and estimated distance based on the layout spacing)
3. This helps the automated tools execute the improvements more precisely
"""

        analysis_prompt += f"\n\nDiagram generation prompt:\n{diagram_prompt or '(not provided)'}"
        
        use_google = _uses_google_protocol(api_url)
        request_url = api_url if use_google else _normalize_openai_chat_url(api_url)
        data = _build_google_payload(analysis_prompt, image_base64) if use_google else _build_openai_payload(model, analysis_prompt, image_base64)
        headers = {"Content-Type": "application/json"}
        if use_google:
            headers["X-goog-api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"
        
        for attempt in range(max_retries):
            try:
                print(f"[INFO] Requesting VLM API... (attempt {attempt + 1}/{max_retries})")
                response = requests.post(request_url, headers=headers, json=data, timeout=timeout)
                response.raise_for_status()
                break
            except requests.Timeout as e:
                print(f"[WARN] VLM API request timed out (attempt {attempt + 1}/{max_retries}): {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise RuntimeError(f"VLM API request timed out after {max_retries} retries") from e
            except requests.RequestException as e:
                print(f"[WARN] VLM API request failed (attempt {attempt + 1}/{max_retries}): {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise RuntimeError(f"VLM API request failed after {max_retries} retries: {str(e)}") from e
        
        if response is None:
            raise RuntimeError("VLM request failed: no response obtained")
        result = response.json()

        _track_usage(result)
        analysis_text = _extract_text(result)
        
        if not analysis_text:
            analysis_text = str(result)
        
        has_issues = not _check_no_issues(analysis_text)
        return analysis_text, has_issues
        
    except FileNotFoundError:
        print(f"Error: image file not found {image_path}")
        return None, False
    except requests.RequestException as e:
        print(f"Error: VLM API request failed - {str(e)}")
        return None, False
    except Exception as e:
        print(f"Error: image analysis failed - {str(e)}")
        return None, False

def _check_no_issues(text: str) -> bool:
    if not text:
        return True
    text_lower = text.lower()
    no_issue_keywords = [
        "no obvious layout issues found",
        "no layout issues",
        "no issues found",
        "no obvious issues",
        "no problems",
        "looks good",
        "layout is good",
        "no issues"
    ]
    for keyword in no_issue_keywords:
        if keyword in text_lower:
            return True
    return False

def analyze_and_fix_drawio(
    image_path: str,
    drawio_code: str,
    diagram_prompt: str,
    api_key: str,
    api_url: str,
    model: str = "",
    round_num: int = 1,
    timeout: int = 180,
    max_retries: int = 2
) -> tuple[Optional[str], Optional[str], bool]:
    try:
        with open(image_path, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")

        prompt = f"""You are a diagram layout QA assistant (feedback round {round_num}).

## Task
Based on the PNG image below and the DrawIO XML source, analyze the diagram's layout problems and directly output the corrected full DrawIO XML code.

## User's diagram generation prompt
{diagram_prompt}

## Current DrawIO XML source
```xml
{drawio_code}
```

## Checkpoints
1. **Node overlapping (NODE OVERLAPPING)**: any box physically overlapping other boxes
2. **Arrow crossing (ARROW CROSSING)**: unnecessary crossings between connectors
3. **Arrow through box (ARROW THROUGH BOX)**: an arrow passing through nodes that are not its endpoints

## Output format requirements (strictly follow)

Output in the following format, split into two parts by the separator line:

### Part 1: Revision suggestions
List the problems found and revision notes (concise and clear).

If no obvious layout issues are found, output exactly: No obvious layout issues found. In that case, do not output the second part.

---CORRECTED_CODE---

### Part 2: Corrected full DrawIO XML
Directly output the corrected full DrawIO XML code (do not wrap it in ```xml; output the raw XML).
When correcting, only adjust node coordinates (x, y) and dimensions (width, height) to resolve layout problems; keep the node structure, connections, and styles unchanged.
It must be complete XML that can be saved directly as a .drawio file.
"""

        use_google = _uses_google_protocol(api_url)
        request_url = api_url if use_google else _normalize_openai_chat_url(api_url)
        data = _build_google_payload(prompt, image_base64) if use_google else _build_openai_payload(model, prompt, image_base64)
        headers = {"Content-Type": "application/json"}
        if use_google:
            headers["X-goog-api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"

        for attempt in range(max_retries):
            try:
                print(f"[INFO] VLM analyze-and-fix request... (round {round_num}, attempt {attempt + 1}/{max_retries})")
                response = requests.post(request_url, headers=headers, json=data, timeout=timeout)
                response.raise_for_status()
                break
            except (requests.Timeout, requests.RequestException) as e:
                print(f"[WARN] VLM API request failed (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise RuntimeError(f"VLM API request failed after {max_retries} retries: {e}") from e

        if response is None:
            raise RuntimeError("VLM request failed: no response obtained")
        result = response.json()

        _track_usage(result)
        full_text = _extract_text(result)

        if not full_text:
            # An empty response is a failure (e.g. reasoning consumed the whole
            # output budget), not a clean verdict - surface it as an error so
            # the caller does not stop the feedback loop on a fake "no issues".
            raise RuntimeError(
                "VLM returned an empty response (content was empty; "
                "likely the output budget was consumed by reasoning tokens)."
            )

        has_issues = not _check_no_issues(full_text)

        separator = "---CORRECTED_CODE---"
        if separator in full_text:
            parts = full_text.split(separator, 1)
            analysis_text = parts[0].strip()
            corrected_raw = parts[1].strip()
            corrected_xml = _extract_xml_from_text(corrected_raw)
        else:
            analysis_text = full_text
            corrected_xml = _extract_xml_from_text(full_text) if has_issues else None

        return analysis_text, corrected_xml, has_issues

    except FileNotFoundError:
        print(f"Error: image file not found {image_path}")
        return None, None, False
    except RuntimeError:
        # Propagate explicit failures so the caller can distinguish them
        # from a genuine "no issues found" verdict.
        raise
    except Exception as e:
        print(f"Error: VLM analyze-and-fix error - {e}")
        return None, None, False

def _extract_xml_from_text(text: str) -> Optional[str]:
    import re
    m = re.search(r'```xml\s*\n(.*?)```', text, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r'(<mxfile[\s\S]*?</mxfile>)', text)
    if m:
        return m.group(1).strip()
    m = re.search(r'(<mxGraphModel[\s\S]*?</mxGraphModel>)', text)
    if m:
        return m.group(1).strip()
    return None

def fix_drawio_syntax_error(
    drawio_code: str,
    diagram_prompt: str,
    api_key: str,
    api_url: str,
    model: str = "",
    timeout: int = 180,
    max_retries: int = 2
) -> tuple[Optional[str], Optional[str], bool]:
    try:
        prompt = f"""The DrawIO XML code generated earlier contained illegal syntax or unsupported node structures, which caused the draw.io renderer to fail to parse and crash, so the PNG export failed.
Because the export failed, no image is provided to you in this round.
Please inspect the original requirement and the crashed XML code below, and fix the tag or syntax errors in the XML. For example: do not use illegal attributes like <Array points="...">; instead use standard draw.io syntax structures such as <Array as="points"><mxPoint x="..." y="..."/></Array>.

[Original requirement]
{diagram_prompt or "(not provided)"}

[DrawIO XML code that caused the rendering crash]
```xml
{drawio_code}
```

Output the analysis and the corrected full code in the following format:

### Part 1: Analysis
Describe the XML syntax/tag format problems you found that caused the crash, and briefly explain how to fix them.

---CORRECTED_CODE---

### Part 2: Corrected full DrawIO XML
Directly output the corrected full DrawIO XML code with the rendering crash fixed (do not wrap it in ```xml).
It must be complete XML that draw.io can open or export directly. Keep all correct coordinates and structures unchanged; only fix the syntax errors."""
        use_google = _uses_google_protocol(api_url)
        request_url = api_url if use_google else _normalize_openai_chat_url(api_url)
        data = _build_google_payload(prompt) if use_google else _build_openai_payload(model, prompt)
        headers = {"Content-Type": "application/json"}
        if use_google:
            headers["X-goog-api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"
        response = None
        for attempt in range(max_retries):
            try:
                print(f"[INFO] VLM syntax-fix request... (attempt {attempt + 1}/{max_retries})")
                response = requests.post(request_url, headers=headers, json=data, timeout=timeout)
                response.raise_for_status()
                break
            except (requests.Timeout, requests.RequestException) as e:
                print(f"[WARN] VLM API request failed (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise RuntimeError(f"VLM API request failed after {max_retries} retries: {e}") from e
        
        if response is None:
            raise RuntimeError("VLM request failed: no response obtained")
        result = response.json()

        _track_usage(result)
        full_text = _extract_text(result)

        if not full_text:
            raise RuntimeError(
                "VLM returned an empty response while repairing XML syntax."
            )

        separator = "---CORRECTED_CODE---"
        if separator in full_text:
            parts = full_text.split(separator, 1)
            analysis_text = parts[0].strip()
            corrected_xml = _extract_xml_from_text(parts[1].strip())
        else:
            analysis_text = full_text
            corrected_xml = _extract_xml_from_text(full_text)
            
        return analysis_text, corrected_xml, True
    except RuntimeError:
        raise
    except Exception as e:
        print(f"Error: syntax fix failed - {e}")
        return None, None, False
