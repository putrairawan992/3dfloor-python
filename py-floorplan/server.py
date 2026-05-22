"""FastAPI service for floor plan image -> Blueprint3D JSON conversion.

Endpoints:
    GET  /health
    POST /convert    (multipart upload + form options)
    POST /convert/json (JSON body with base64 image - useful from Laravel)

Run:
    .venv\\Scripts\\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8001 --reload
"""

from __future__ import annotations

import base64
import io
import tempfile
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from floorplan_ai import convert_image
from floorplan_ai.backends import normalize_backend
from floorplan_ai.wall_detect_cubicasa import (
    CubiCasaConfigError,
    CubiCasaNotInstalled,
    availability_status as cubicasa_status,
)
from floorplan_ai.wall_detect_roomformer import (
    RoomFormerConfigError,
    RoomFormerNotInstalled,
    availability_status as roomformer_status,
)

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


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "floorplan-ai",
        "version": "0.1.0",
        "backends": {
            "classical": {"ready": True},
            "cubicasa": cubicasa_status(),
            "roomformer": roomformer_status(),
        },
        "cubicasa": cubicasa_status(),
        "roomformer": roomformer_status(),
    }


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
    except CubiCasaConfigError as exc:
        raise HTTPException(503, str(exc)) from exc
    except CubiCasaNotInstalled as exc:
        raise HTTPException(503, str(exc)) from exc
    except RoomFormerConfigError as exc:
        raise HTTPException(503, str(exc)) from exc
    except RoomFormerNotInstalled as exc:
        raise HTTPException(503, str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(501, str(exc)) from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    fp = result.blueprint3d_json["floorplan"]
    return JSONResponse(
        {
            "blueprint3d": result.blueprint3d_json,
            "stats": {
                "corners": len(fp["corners"]),
                "walls": len(fp["walls"]),
                "backend": result.backend,
                "scale_method": result.scale_method,
                "cm_per_pixel": result.cm_per_pixel,
            },
            "debug": result.debug,
        }
    )
