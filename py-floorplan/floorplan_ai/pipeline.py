"""End-to-end pipeline orchestrator.

Usage:
    from floorplan_ai import convert_image

    result = convert_image(
        image_path="samples/simple-stylish.png",
        backend="classical",
        scale_mode="manual",
        cm_per_pixel=1.0,
    )
    print(result.blueprint3d_json)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import preprocess, vectorize, scale as scale_mod, blueprint3d_format
from . import wall_detect_classical, wall_detect_cubicasa, wall_detect_roomformer
from .backends import normalize_backend


@dataclass
class ConvertResult:
    blueprint3d_json: dict[str, Any]
    graph_px: dict[str, Any]
    cm_per_pixel: float
    scale_method: str
    backend: str
    debug: dict[str, Any] = field(default_factory=dict)


def convert_image(
    image_path: str | Path,
    *,
    backend: str = "classical",
    scale_mode: str = "fallback",
    cm_per_pixel: float | None = None,
    calibration_points: tuple[tuple[float, float], tuple[float, float]] | None = None,
    calibration_real_cm: float | None = None,
    debug_dir: str | Path | None = None,
) -> ConvertResult:
    """Convert an image floor plan to a Blueprint3D-ready JSON document.

    Args:
        image_path: path to the floor plan image.
        backend: "classical", "cubicasa", or "roomformer" (alias: structuredformer).
        scale_mode:
            "manual"   -> use cm_per_pixel directly.
            "points"   -> use (calibration_points, calibration_real_cm).
            "ocr"      -> EasyOCR auto, fallback if missing.
            "fallback" -> assume longest wall ~ 6 m.
        cm_per_pixel: manual scale.
        calibration_points: ((x1,y1), (x2,y2)) in image pixel coords.
        calibration_real_cm: actual distance in cm between calibration points.
        debug_dir: optional folder to dump intermediate images.

    Returns:
        ConvertResult with blueprint3d_json + diagnostics.
    """
    img = preprocess.load_image(image_path)
    backend = normalize_backend(backend)

    if backend == "classical":
        mask, det_info = wall_detect_classical.detect_walls(img)
    elif backend == "cubicasa":
        mask, det_info = wall_detect_cubicasa.detect_walls(img)
    elif backend == "roomformer":
        mask, det_info = wall_detect_roomformer.detect_walls(img)
    else:
        raise ValueError(f"Unknown backend: {backend!r}")

    # The detector already filters the mask to structural wall pixels.
    # Avoid running Hough over the raw image here: technical drawings contain
    # dimensions, title blocks, labels, and door arcs that can otherwise be
    # converted into false walls.
    graph_px = vectorize.mask_to_graph(mask)

    cal = _resolve_scale(
        img=img,
        graph=graph_px,
        scale_mode=scale_mode,
        cm_per_pixel=cm_per_pixel,
        calibration_points=calibration_points,
        calibration_real_cm=calibration_real_cm,
    )

    bp3d_doc = blueprint3d_format.graph_to_blueprint3d(graph_px, cal.cm_per_pixel)

    debug = {"detection": det_info, "scale_details": cal.details}

    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / "01_mask.png"), mask)
        overlay = vectorize.render_overlay(img, graph_px)
        cv2.imwrite(str(debug_dir / "02_overlay.png"), overlay)
        (debug_dir / "03_graph_px.json").write_text(json.dumps(graph_px, indent=2))
        (debug_dir / "04_blueprint3d.json").write_text(json.dumps(bp3d_doc, indent=2))

    return ConvertResult(
        blueprint3d_json=bp3d_doc,
        graph_px=graph_px,
        cm_per_pixel=cal.cm_per_pixel,
        scale_method=cal.method,
        backend=backend,
        debug=debug,
    )


def _resolve_scale(
    *,
    img: np.ndarray,
    graph: dict,
    scale_mode: str,
    cm_per_pixel: float | None,
    calibration_points: tuple | None,
    calibration_real_cm: float | None,
) -> scale_mod.CalibrationResult:
    if scale_mode == "manual":
        if cm_per_pixel is None:
            raise ValueError("scale_mode='manual' requires cm_per_pixel")
        return scale_mod.manual_calibration(cm_per_pixel)

    if scale_mode == "points":
        if not calibration_points or calibration_real_cm is None:
            raise ValueError(
                "scale_mode='points' requires calibration_points + calibration_real_cm"
            )
        return scale_mod.from_two_points(
            calibration_points[0], calibration_points[1], calibration_real_cm
        )

    if scale_mode == "ocr":
        result = scale_mod.ocr_calibration(img, graph)
        if result is not None:
            return result
        return scale_mod.fallback_calibration(graph)

    if scale_mode == "fallback":
        return scale_mod.fallback_calibration(graph)

    raise ValueError(f"Unknown scale_mode: {scale_mode!r}")
