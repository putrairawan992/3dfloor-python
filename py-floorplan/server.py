"""FastAPI service for floor plan image -> Blueprint3D JSON conversion.

Endpoints:
    GET  /              → redirect to upload page
    GET  /health        → backend status
    POST /convert       → multipart upload + form options
    POST /llm/chat      → LLM chat with floor plan context

Run:
    .venv\\Scripts\\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8007 --reload
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from floorplan_ai import convert_image
from floorplan_ai.backends import normalize_backend
from floorplan_ai.pixel_to_json import pixel_mask_to_blueprint3d

app = FastAPI(
    title="Floorplan AI",
    description="Convert image floor plans to Blueprint3D JSON",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (upload page, viewer JS/CSS)
static_dir = Path(__file__).parent / "static"
if static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
def root():
    """Redirect to the upload page."""
    return RedirectResponse(url="/static/upload.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "floorplan-ai",
        "backends": {
            "classical": {"ready": True},
            "reconstruct": {"ready": True},
            "deepseek": {"ready": bool(os.environ.get("LLM_API_KEY"))},
        },
    }


@app.post("/convert/pixel")
async def convert_pixel_endpoint(
    image: UploadFile = File(..., description="B&W floor plan PNG"),
    cm_per_pixel: Optional[float] = Form(None),
):
    """Direct pixel-to-JSON conversion for clean B&W floor plans.

    Black pixels become Blueprint3D walls — no line detection needed.
    """
    if image.filename is None:
        raise HTTPException(400, "Missing filename")

    raw = await image.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise HTTPException(400, "Cannot decode image")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    try:
        result = pixel_mask_to_blueprint3d(
            image_path=tmp_path,
            cm_per_pixel=cm_per_pixel,
        )
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    fp = result["floorplan"]
    return JSONResponse({
        "blueprint3d": result,
        "stats": {
            "corners": len(fp["corners"]),
            "walls": len(fp["walls"]),
            "backend": "pixel",
            "scale_method": "fallback" if cm_per_pixel is None else "manual",
            "cm_per_pixel": cm_per_pixel or 0,
        },
    })


@app.post("/convert")
async def convert_endpoint(
    image: UploadFile = File(..., description="Floor plan image (png/jpg)"),
    backend: str = Form("classical"),
    scale_mode: str = Form("fallback"),
    cm_per_pixel: Optional[float] = Form(None),
    calib_x1: Optional[float] = Form(None),
    calib_y1: Optional[float] = Form(None),
    calib_x2: Optional[float] = Form(None),
    calib_y2: Optional[float] = Form(None),
    calib_cm: Optional[float] = Form(None),
):
    """Convert an uploaded image to Blueprint3D JSON.

    Returns the JSON document plus diagnostic info (corners/walls count,
    chosen scale, debug summary).
    """
    if image.filename is None:
        raise HTTPException(400, "Missing filename")

    return _do_convert(
        raw_bytes=await image.read(),
        suffix=Path(image.filename).suffix or ".png",
        backend=backend,
        scale_mode=scale_mode,
        cm_per_pixel=cm_per_pixel,
        calib_x1=calib_x1, calib_y1=calib_y1,
        calib_x2=calib_x2, calib_y2=calib_y2,
        calib_cm=calib_cm,
    )


class ConvertJsonRequest(BaseModel):
    image_base64: str = Field(..., description="base64-encoded image bytes")
    image_format: str = Field("png", description="png|jpg|jpeg")
    backend: str = "classical"
    scale_mode: str = "fallback"
    cm_per_pixel: Optional[float] = None
    calib_x1: Optional[float] = None
    calib_y1: Optional[float] = None
    calib_x2: Optional[float] = None
    calib_y2: Optional[float] = None
    calib_cm: Optional[float] = None


@app.post("/convert/json")
def convert_json_endpoint(req: ConvertJsonRequest):
    """JSON-only variant for backends that prefer base64 over multipart."""
    try:
        raw = base64.b64decode(req.image_base64, validate=True)
    except Exception as exc:
        raise HTTPException(400, f"Invalid base64 image: {exc}") from exc

    return _do_convert(
        raw_bytes=raw,
        suffix="." + req.image_format.lstrip("."),
        backend=req.backend,
        scale_mode=req.scale_mode,
        cm_per_pixel=req.cm_per_pixel,
        calib_x1=req.calib_x1, calib_y1=req.calib_y1,
        calib_x2=req.calib_x2, calib_y2=req.calib_y2,
        calib_cm=req.calib_cm,
    )


def _do_convert(
    *,
    raw_bytes: bytes,
    suffix: str,
    backend: str,
    scale_mode: str,
    cm_per_pixel: Optional[float],
    calib_x1: Optional[float], calib_y1: Optional[float],
    calib_x2: Optional[float], calib_y2: Optional[float],
    calib_cm: Optional[float],
) -> JSONResponse:
    # Quick sanity check that bytes are decodable.
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Cannot decode image")

    calib_points = None
    if None not in (calib_x1, calib_y1, calib_x2, calib_y2):
        calib_points = ((calib_x1, calib_y1), (calib_x2, calib_y2))

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        backend_norm = normalize_backend(backend)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    try:
        result = convert_image(
            image_path=tmp_path,
            backend=backend_norm,
            scale_mode=scale_mode,
            cm_per_pixel=cm_per_pixel,
            calibration_points=calib_points,
            calibration_real_cm=calib_cm,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(501, str(exc)) from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    fp = result.blueprint3d_json["floorplan"]

    # Generate debug overlay image (wall graph drawn on original)
    debug_overlay_b64 = ""
    try:
        overlay_img = vectorize.render_overlay(img, result.graph_px)
        success, overlay_png = cv2.imencode(".png", overlay_img)
        if success:
            debug_overlay_b64 = base64.b64encode(overlay_png.tobytes()).decode()
    except Exception:
        pass

    # Sanitize debug info: remove numpy arrays (not JSON serializable)
    safe_debug: dict[str, Any] = {}
    for key, value in result.debug.items():
        if isinstance(value, dict):
            safe_debug[key] = {
                k: (v if not isinstance(v, np.ndarray) else f"<ndarray shape={v.shape}>")
                for k, v in value.items()
                if not isinstance(v, np.ndarray)
            }
        else:
            safe_debug[key] = str(value) if isinstance(value, np.ndarray) else value

    response_data = {
        "blueprint3d": result.blueprint3d_json,
        "stats": {
            "corners": len(fp["corners"]),
            "walls": len(fp["walls"]),
            "backend": result.backend,
            "scale_method": result.scale_method,
            "cm_per_pixel": result.cm_per_pixel,
        },
        "debug": safe_debug,
        "overlay_base64": debug_overlay_b64,
    }
    if result.debug.get("detection", {}).get("auto_fallback"):
        response_data["warning"] = result.debug["detection"]["auto_fallback_reason"]
    return JSONResponse(response_data)


# ═══════════════════════════════════════════
#  LLM Chat Endpoint
# ═══════════════════════════════════════════

class LLMChatRequest(BaseModel):
    messages: list[dict]  # [{"role":"user","content":"..."}]
    floorplan: dict | None = None  # current floorplan JSON context
    model: str = "gpt-3.5-turbo"
    api_url: str = ""  # override config


def _build_llm_prompt(messages: list[dict], floorplan: dict | None) -> list[dict]:
    """Build system prompt with floor plan context."""
    system_msg = {
        "role": "system",
        "content": (
            "You are an AI assistant for a 3D floor plan editor. "
            "You help users understand and modify their floor plans. "
            "You can suggest furniture placement, room layout improvements, "
            "and explain the floor plan structure. "
            "Keep responses short and practical. "
            "Use metric units (cm, m)."
        ),
    }
    if floorplan:
        fp = floorplan.get("floorplan", floorplan)
        walls = fp.get("walls", [])
        corners = fp.get("corners", {})
        items = floorplan.get("items", [])
        ctx = (
            f"\n\nCurrent floor plan has {len(walls)} walls, "
            f"{len(corners)} corners, {len(items)} items "
            f"(doors, windows, furniture). "
            f"Wall thickness: 15cm. Floor height: 3m."
        )
        system_msg["content"] += ctx
    return [system_msg] + messages


@app.post("/llm/chat")
async def llm_chat(req: LLMChatRequest):
    """Proxy chat messages to an LLM API with floor plan context.

    Set env var LLM_API_URL to your OpenAI-compatible endpoint.
    Default: http://localhost:11434/v1 (Ollama)
    """
    api_url = req.api_url or os.environ.get(
        "LLM_API_URL", "https://api.deepseek.com/v1/chat/completions"
    )
    api_key = os.environ.get("LLM_API_KEY", "")
    model = req.model or os.environ.get("LLM_MODEL", "deepseek-chat")

    messages = _build_llm_prompt(req.messages, req.floorplan)

    try:
        import requests as http_requests
        resp = http_requests.post(
            api_url,
            json={
                "model": model,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 500,
            },
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        if resp.status_code != 200:
            return JSONResponse({
                "reply": f"LLM API error ({resp.status_code}): {resp.text[:200]}",
                "error": True,
            })
        data = resp.json()
        reply = data["choices"][0]["message"]["content"]
        return JSONResponse({"reply": reply, "error": False})
    except Exception as e:
        return JSONResponse({
            "reply": f"Cannot reach DeepSeek API. Set LLM_API_KEY env var.\nError: {e}",
            "error": True,
        })


# ═══════════════════════════════════════════
#  DeepSeek AI: Line Analysis → Wall Positions
# ═══════════════════════════════════════════

DEEPSEEK_WALL_SYSTEM = """You are a precise geometric analyzer for floor plan images.
You receive line segments detected from a floor plan. Your job: separate walls from
furniture and exclude image borders.

CRITICAL RULES:

1. IMAGE BORDER/FRAME — Lines at the very edge of the image (within 3% of width/height
   from edges) are the OUTER FRAME/BOUNDARY of the floor plan image. DO NOT include
   these as walls. They are not real walls — they are just the image border.

2. INTERIOR WALLS — Lines that form rooms (rectangles, L-shapes, T-junctions) INSIDE
   the frame are real walls. Include them. Walls are typically long (>50px), straight,
   and connect at corners.

3. FURNITURE — Small rectangular objects like toilets, sinks, tables, chairs, beds,
   cabinets, showers are FURNITURE, not walls. Put them in the "furniture" array with
   type name. Furniture forms small closed rectangles (usually <150px per side).

4. DOORS — Gaps in walls (20-80px) where a door would be. Put in "doors" array.

5. WINDOWS — Thin rectangles on exterior walls. Put in "windows" array.

6. Merge parallel lines closer than 15px. Connect collinear lines with gaps <25px.

Return ONLY valid JSON (no markdown, no explanation):
{
  "walls": [{"x1":100,"y1":50,"x2":400,"y2":50}, ...],
  "doors": [{"x":200,"y":50,"w":30,"rot":0}],
  "windows": [{"x":300,"y":100,"w":40,"rot":90}],
  "furniture": [{"name":"toilet","x":150,"y":200,"w":45,"d":65,"rot":0}]
}"""


def _extract_line_candidates(image_bytes: bytes) -> tuple[list[dict], int, int]:
    """Extract all line segments from image using HoughLinesP.

    Returns (lines, img_width, img_height) where lines is list of
    {"x1","y1","x2","y2","len"} dicts sorted by length descending.
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return [], 0, 0

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Invert if needed (black walls on white bg)
    if np.mean(gray) > 128:
        gray = 255 - gray

    # Edge detection
    edges = cv2.Canny(gray, 30, 100)

    # HoughLinesP with generous params to catch all candidates
    lines_p = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=15, minLineLength=15, maxLineGap=20,
    )

    candidates: list[dict] = []
    if lines_p is not None:
        for line in lines_p:
            x1, y1, x2, y2 = line[0].tolist()
            length = np.hypot(x2 - x1, y2 - y1)
            if length >= 12:  # filter tiny noise
                candidates.append({
                    "x1": x1, "y1": y1,
                    "x2": x2, "y2": y2,
                    "len": round(length, 1),
                })

    # Sort by length descending
    candidates.sort(key=lambda L: L["len"], reverse=True)
    return candidates, w, h


def _lines_to_text(lines: list[dict], w: int, h: int, max_lines: int = 80) -> str:
    """Convert line candidates to compact text for LLM."""
    top = lines[:max_lines]
    text = f"Image size: {w}x{h}px. {len(top)} longest line segments:\n"
    for i, L in enumerate(top):
        text += (
            f"  L{i}: ({L['x1']},{L['y1']})→({L['x2']},{L['y2']}) "
            f"len={L['len']:.0f}px"
        )
        # Add orientation hint
        dx = abs(L["x2"] - L["x1"])
        dy = abs(L["y2"] - L["y1"])
        if dy < 3:
            text += " [H]"
        elif dx < 3:
            text += " [V]"
        text += "\n"
    return text


def _parse_deepseek_json(reply: str) -> dict | None:
    """Extract JSON from DeepSeek reply (may have markdown fences or be truncated)."""
    import re

    # Strategy 1: Extract from ```json ... ``` code block
    m = re.search(r'```(?:json)?\s*([\s\S]*?)```', reply)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Strategy 1b: Extract from ```json ... (truncated — no closing ```)
    m = re.search(r'```(?:json)?\s*([\s\S]*)', reply)
    if m:
        candidate = _repair_truncated_json(m.group(1).strip())
        if candidate:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    # Strategy 2: Find outermost { } with "walls" key (brace matching)
    for m in re.finditer(r'\{', reply):
        start = m.start()
        depth = 0
        end = start
        for i, ch in enumerate(reply[start:], start):
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        candidate = reply[start:end]
        if '"walls"' in candidate:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    # Strategy 3: Try repairing truncated JSON (no fences, unbalanced braces)
    candidate = _repair_truncated_json(reply.strip())
    if candidate and '"walls"' in candidate:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Strategy 4: Raw parse
    try:
        return json.loads(reply.strip())
    except json.JSONDecodeError:
        pass

    return None


def _repair_truncated_json(text: str) -> str | None:
    """Attempt to repair truncated JSON by closing unmatched braces/brackets."""
    # Remove trailing comma before repair
    text = text.rstrip()
    if text.endswith(','):
        text = text[:-1]

    # Count open/close
    braces = text.count('{') - text.count('}')
    brackets = text.count('[') - text.count(']')

    if braces <= 0 and brackets <= 0:
        return None  # not truncated, or already balanced

    # Check if last meaningful char is part of an incomplete structure
    if not text.endswith(('}', ']', '"')):
        # Try to find the last complete item and close
        # Remove incomplete last line/item
        last_comma = text.rfind(',')
        last_close = max(text.rfind('}'), text.rfind(']'))
        if last_close > last_comma:
            # Looks like we're mid-structure; try closing
            pass

    # Close brackets then braces
    repair = text
    repair += ']' * brackets
    repair += '}' * braces

    if repair != text:
        return repair
    return None


def _is_boundary_wall(x1: int, y1: int, x2: int, y2: int, w: int, h: int, margin_pct: float = 0.04) -> bool:
    """Check if a wall segment is on the image border/frame.

    A wall is considered a boundary if BOTH endpoints are within
    margin_pct of the same image edge.
    """
    margin_x = int(w * margin_pct)
    margin_y = int(h * margin_pct)

    # Top edge
    if y1 <= margin_y and y2 <= margin_y:
        return True
    # Bottom edge
    if y1 >= h - margin_y and y2 >= h - margin_y:
        return True
    # Left edge
    if x1 <= margin_x and x2 <= margin_x:
        return True
    # Right edge
    if x1 >= w - margin_x and x2 >= w - margin_x:
        return True

    return False


def _classify_furniture_type(name: str) -> int:
    """Map furniture name to Blueprint3D item_type."""
    n = name.lower().strip()
    if "toilet" in n or "wc" in n:
        return 4
    if "sink" in n or "wash" in n:
        return 5
    if "shower" in n or "bath" in n:
        return 6
    if "door" in n:
        return 7
    if "window" in n:
        return 3
    if "table" in n:
        return 8
    if "chair" in n:
        return 9
    if "bed" in n:
        return 10
    if "sofa" in n or "couch" in n:
        return 11
    if "plant" in n:
        return 12
    if "stair" in n:
        return 13
    if "cabinet" in n or "cupboard" in n:
        return 14
    return 99  # generic furniture


def _deepseek_walls_to_blueprint3d(ds_json: dict, img_w: int = 0, img_h: int = 0) -> dict:
    """Convert DeepSeek wall JSON to Blueprint3D format.

    - Filters out boundary/frame walls
    - Converts furniture items to proper objects
    - Handles walls as {"x1","y1","x2","y2"} dicts
    """
    walls_raw = ds_json.get("walls", [])
    corners: dict[str, dict] = {}
    walls: list[dict] = []
    corner_idx: dict[tuple[int, int], str] = {}
    cid = 0
    boundary_skipped = 0

    for w in walls_raw:
        try:
            x1 = int(w.get("x1", 0))
            y1 = int(w.get("y1", 0))
            x2 = int(w.get("x2", 0))
            y2 = int(w.get("y2", 0))
        except (ValueError, TypeError):
            continue

        # Skip zero-length or near-zero walls
        if abs(x2 - x1) < 3 and abs(y2 - y1) < 3:
            continue

        # SKIP boundary/frame walls
        if img_w > 0 and img_h > 0:
            if _is_boundary_wall(x1, y1, x2, y2, img_w, img_h):
                boundary_skipped += 1
                continue

        p1 = (x1, y1)
        p2 = (x2, y2)

        for pt in (p1, p2):
            if pt not in corner_idx:
                cid += 1
                key = f"c{cid}"
                corner_idx[pt] = key
                corners[key] = {"x": pt[0], "y": pt[1]}

        walls.append({
            "corner1": corner_idx[p1],
            "corner2": corner_idx[p2],
            "thickness": 15.0,
        })

    items: list[dict] = []
    # Doors
    for d in ds_json.get("doors", []):
        try:
            items.append({
                "item_type": 7,
                "item_name": "Door",
                "xpos": int(d.get("x", 0)),
                "ypos": int(d.get("y", 0)),
                "width": int(d.get("w", 30)),
                "rotation": int(d.get("rot", 0)),
            })
        except (ValueError, TypeError):
            pass
    # Windows
    for win in ds_json.get("windows", []):
        try:
            items.append({
                "item_type": 3,
                "item_name": "Window",
                "xpos": int(win.get("x", 0)),
                "ypos": int(win.get("y", 0)),
                "width": int(win.get("w", 40)),
                "rotation": int(win.get("rot", 0)),
            })
        except (ValueError, TypeError):
            pass
    # Furniture — convert lines to 3D objects
    for furn in ds_json.get("furniture", []):
        try:
            name = str(furn.get("name", "Furniture"))
            ftype = _classify_furniture_type(name)
            x = int(furn.get("x", 0))
            y = int(furn.get("y", 0))
            w_val = int(furn.get("w", furn.get("width", 40)))
            d_val = int(furn.get("d", furn.get("depth", 40)))
            rot = int(furn.get("rot", furn.get("rotation", 0)))
            items.append({
                "item_type": ftype,
                "item_name": name.capitalize(),
                "xpos": x,
                "ypos": y,
                "width": w_val,
                "depth": d_val,
                "rotation": rot,
            })
        except (ValueError, TypeError):
            pass

    return {
        "floorplan": {
            "corners": corners,
            "walls": walls,
        },
        "items": items,
        "_meta": {"boundary_walls_skipped": boundary_skipped},
    }


@app.post("/convert/deepseek")
async def convert_deepseek(image: UploadFile = File(...)):
    """DeepSeek AI wall detection — sends line candidates to LLM for analysis.

    Pipeline:
    1. Extract line segments from image (HoughLinesP)
    2. Send as text to DeepSeek for wall identification
    3. Parse JSON response → Blueprint3D format
    Falls back to Classical if DeepSeek unavailable or fails.
    """
    raw = await image.read()
    api_key = os.environ.get("LLM_API_KEY", "")

    # ── Fallback: no API key → Classical ──
    if not api_key:
        return await _classical_fallback(raw, "Set LLM_API_KEY for DeepSeek AI detection")

    # ── Step 1: Extract line candidates ──
    candidates, img_w, img_h = _extract_line_candidates(raw)
    if len(candidates) < 3:
        return await _classical_fallback(raw, "Too few lines detected for AI analysis")

    lines_text = _lines_to_text(candidates, img_w, img_h)

    # ── Step 2: Send to DeepSeek ──
    try:
        import requests as http_requests
        api_url = os.environ.get("LLM_API_URL", "https://api.deepseek.com/v1/chat/completions")
        model = os.environ.get("LLM_MODEL", "deepseek-chat")

        resp = http_requests.post(
            api_url,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": DEEPSEEK_WALL_SYSTEM},
                    {"role": "user", "content": (
                        f"Image {img_w}x{img_h}px. "
                        f"IMPORTANT: Exclude the outer frame/border lines (within ~{int(img_w*0.04)}px of edges). "
                        f"Only include interior walls that form actual rooms. "
                        f"Classify furniture (toilet, sink, table, bed, etc.) as furniture items, NOT walls. "
                        f"Merge nearby parallel/collinear walls.\n\n{lines_text}"
                    )},
                ],
                "temperature": 0.1,
                "max_tokens": 8192,
            },
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60,
        )

        if resp.status_code != 200:
            return await _classical_fallback(
                raw, f"DeepSeek API error {resp.status_code}"
            )

        data = resp.json()
        choice = data["choices"][0]
        reply = choice["message"]["content"]
        finish = choice.get("finish_reason", "unknown")

        ds_json = _parse_deepseek_json(reply)

        if ds_json is None:
            # Log full reply for debugging
            return await _classical_fallback(
                raw,
                f"JSON parse failed (finish={finish}, reply_len={len(reply)}). "
                f"First 300: {reply[:300]}"
            )

        if not ds_json.get("walls"):
            return await _classical_fallback(
                raw, f"DeepSeek returned empty walls. Reply: {reply[:300]}"
            )

        try:
            bp3d = _deepseek_walls_to_blueprint3d(ds_json, img_w, img_h)
        except Exception as conv_err:
            return await _classical_fallback(
                raw, f"Blueprint3D conversion error: {conv_err}"
            )
        fp = bp3d["floorplan"]
        walls_count = len(fp.get("walls", []))
        corners_count = len(fp.get("corners", {}))

        return JSONResponse({
            "blueprint3d": bp3d,
            "stats": {
                "corners": corners_count, "walls": walls_count,
                "backend": "deepseek", "scale_method": "ai-detected",
                "cm_per_pixel": 1.0,
            },
            "debug": {
                "ai_raw_reply": reply[:500],
                "line_candidates": len(candidates),
                "ai_parsed": ds_json is not None,
            },
        })

    except Exception as exc:
        return await _classical_fallback(raw, f"DeepSeek error: {exc}")


async def _classical_fallback(raw: bytes, reason: str) -> JSONResponse:
    """Run Classical detection and return results with fallback note."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    try:
        result = convert_image(image_path=tmp_path, backend="classical")
    except Exception:
        raise HTTPException(500, "All detection methods failed")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    fp = result.blueprint3d_json["floorplan"]
    return JSONResponse({
        "blueprint3d": result.blueprint3d_json,
        "stats": {
            "corners": len(fp.get("corners", {})),
            "walls": len(fp.get("walls", [])),
            "backend": "deepseek (fallback: classical)",
            "scale_method": "fallback", "cm_per_pixel": 1.0,
        },
        "debug": {"fallback_reason": reason},
    })
