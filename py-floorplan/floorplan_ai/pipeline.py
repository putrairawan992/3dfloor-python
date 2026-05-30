"""End-to-end pipeline orchestrator.

Usage:
    from floorplan_ai import convert_image

    result = convert_image("samples/floorplan.png", backend="classical")
    print(result.blueprint3d_json)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import preprocess, scale as scale_mod
from . import pixel_to_json
from . import wall_reconstruction
from .backends import normalize_backend


@dataclass
class ConvertResult:
    blueprint3d_json: dict[str, Any]
    graph_px: dict[str, Any]
    cm_per_pixel: float
    scale_method: str
    backend: str
    debug: dict[str, Any] = field(default_factory=dict)


def _reconstruct_pipeline(
    img: np.ndarray,
    image_path: str | Path,
    cm_per_pixel: float | None,
    scale_mode: str,
    calibration_points: tuple | None,
    calibration_real_cm: float | None,
) -> ConvertResult:
    """Centerline reconstruction pipeline for clean geometric output."""
    from .pixel_to_json import _filter_non_walls

    gray = preprocess.to_gray(img)
    _, mask = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)
    mask = _filter_non_walls(mask)

    if cm_per_pixel is not None:
        cal = scale_mod.manual_calibration(cm_per_pixel)
    else:
        cal = scale_mod.manual_calibration(1.0)
        cal.method = "fallback"

    result = wall_reconstruction.reconstruct_walls(
        mask=mask, cm_per_pixel=cal.cm_per_pixel,
        wall_thickness_cm=15.0, min_wall_px=10, snap_radius=12.0,
    )

    return ConvertResult(
        blueprint3d_json=result,
        graph_px={"corners": {}, "walls": [], "method": "centerline"},
        cm_per_pixel=cal.cm_per_pixel, scale_method=cal.method,
        backend="reconstruct",
        debug={"detection": {
            "type": "centerline_reconstruction",
            "junctions": result.get("metadata", {}).get("num_junctions", 0),
        }},
    )


def convert_image(
    image_path: str | Path,
    *,
    backend: str = "classical",
    scale_mode: str = "fallback",
    cm_per_pixel: float | None = None,
    calibration_points: tuple | None = None,
    calibration_real_cm: float | None = None,
    debug_dir: str | Path | None = None,
) -> ConvertResult:
    """Convert a floor plan image to Blueprint3D JSON.

    Backends:
        classical   — pixel-direct (best for clean B&W plans)
        reconstruct — centerline + junction detection (CAD-like)
    """
    img = preprocess.load_image(image_path)
    backend = normalize_backend(backend)

    if backend == "reconstruct":
        return _reconstruct_pipeline(
            img=img, image_path=image_path,
            cm_per_pixel=cm_per_pixel, scale_mode=scale_mode,
            calibration_points=calibration_points,
            calibration_real_cm=calibration_real_cm,
        )

    # Classical: centerline reconstruction for all images (fast + accurate)
    return _reconstruct_pipeline(
        img=img, image_path=image_path,
        cm_per_pixel=cm_per_pixel, scale_mode=scale_mode,
        calibration_points=calibration_points,
        calibration_real_cm=calibration_real_cm,
    )
