"""Scale calibration: convert pixel coordinates to centimeters.

Two modes:
    - manual: caller provides `cm_per_pixel` directly (most reliable).
    - ocr: use EasyOCR to read dimension labels in the image, then fit a
      pixel-to-cm ratio. EasyOCR is optional - import is lazy.

Heuristics for OCR mode:
    * Detect tokens like '12'5"', '4.20m', '420cm', '350 cm', '15-0'.
    * Parse to centimeters.
    * Map each label to its nearest detected wall and use median ratio.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- #
# Manual mode
# --------------------------------------------------------------------------- #


@dataclass
class CalibrationResult:
    cm_per_pixel: float
    method: str               # "manual" | "ocr" | "fallback"
    details: dict | None = None


def manual_calibration(cm_per_pixel: float) -> CalibrationResult:
    if cm_per_pixel <= 0:
        raise ValueError("cm_per_pixel must be > 0")
    return CalibrationResult(cm_per_pixel=cm_per_pixel, method="manual")


def from_two_points(
    p1_xy: tuple[float, float],
    p2_xy: tuple[float, float],
    real_distance_cm: float,
) -> CalibrationResult:
    """Calibrate from a user-clicked pair of points and the real distance."""
    px = math.hypot(p2_xy[0] - p1_xy[0], p2_xy[1] - p1_xy[1])
    if px < 1e-6:
        raise ValueError("Two calibration points are identical")
    return CalibrationResult(
        cm_per_pixel=real_distance_cm / px,
        method="manual",
        details={"pixel_distance": px, "real_cm": real_distance_cm},
    )


# --------------------------------------------------------------------------- #
# OCR mode (EasyOCR, optional)
# --------------------------------------------------------------------------- #


_DIM_PATTERNS = [
    # 12'5"  or  12' 5"
    (re.compile(r"(\d+)\s*'\s*(\d+)\s*\""), lambda m: (int(m[1]) * 12 + int(m[2])) * 2.54),
    # 12'  alone (feet)
    (re.compile(r"(\d+)\s*'"), lambda m: int(m[1]) * 12 * 2.54),
    # 4.20m or 4,20m or 4 m
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*m\b", re.IGNORECASE), lambda m: float(m[1].replace(",", ".")) * 100),
    # 420cm or 420 cm
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*cm\b", re.IGNORECASE), lambda m: float(m[1].replace(",", "."))),
    # 4200mm
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*mm\b", re.IGNORECASE), lambda m: float(m[1].replace(",", ".")) / 10),
]


def parse_dimension(text: str) -> float | None:
    """Parse a dimension string into centimeters. Returns None if no match."""
    s = text.strip()
    for pattern, conv in _DIM_PATTERNS:
        m = pattern.search(s)
        if m:
            try:
                return conv(m)
            except (ValueError, IndexError):
                continue
    return None


def ocr_calibration(img_bgr: np.ndarray, graph: dict) -> CalibrationResult | None:
    """Try to calibrate by OCR'ing dimension text near wall midpoints.

    Returns None if EasyOCR is not installed or no dimension is found.
    """
    try:
        import easyocr  # type: ignore
    except ImportError:
        return None

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    results = reader.readtext(img_bgr)

    candidates: list[tuple[float, float]] = []  # (cm_per_pixel, weight)
    corners = graph.get("corners", {})

    for bbox, text, conf in results:
        cm = parse_dimension(text)
        if cm is None or cm <= 0:
            continue
        if conf < 0.4:
            continue
        # Center of OCR box.
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        cx, cy = sum(xs) / 4, sum(ys) / 4
        # Find nearest wall and use its length in pixels.
        nearest = _nearest_wall(graph, cx, cy)
        if nearest is None:
            continue
        px_len = nearest
        if px_len < 20:
            continue
        candidates.append((cm / px_len, conf))

    if not candidates:
        return None

    weights = np.array([c[1] for c in candidates])
    ratios = np.array([c[0] for c in candidates])
    ratio = float(np.average(ratios, weights=weights))

    return CalibrationResult(
        cm_per_pixel=ratio,
        method="ocr",
        details={"num_labels_used": len(candidates), "samples": candidates},
    )


def _nearest_wall(graph: dict, x: float, y: float) -> float | None:
    """Return the pixel length of the wall whose midpoint is closest to (x,y)."""
    corners = graph["corners"]
    best_d = math.inf
    best_len = None
    for wall in graph["walls"]:
        c1 = corners[wall["corner1"]]
        c2 = corners[wall["corner2"]]
        mx = (c1["x"] + c2["x"]) / 2
        my = (c1["y"] + c2["y"]) / 2
        d = math.hypot(mx - x, my - y)
        if d < best_d:
            best_d = d
            best_len = math.hypot(c2["x"] - c1["x"], c2["y"] - c1["y"])
    if best_len is None or best_d > 80:
        return None
    return best_len


# --------------------------------------------------------------------------- #
# Fallback
# --------------------------------------------------------------------------- #


def fallback_calibration(graph: dict, assumed_longest_wall_cm: float = 600.0) -> CalibrationResult:
    """If no scale info available, assume the longest detected wall ~ 6 m.

    This is a last-resort guess and should NOT be used for production -
    surface it in the UI so the user can correct.
    """
    corners = graph.get("corners", {})
    walls = graph.get("walls", [])
    if not walls:
        return CalibrationResult(cm_per_pixel=1.0, method="fallback", details={"note": "no walls"})
    lengths = []
    for wall in walls:
        c1 = corners[wall["corner1"]]
        c2 = corners[wall["corner2"]]
        L = math.hypot(c2["x"] - c1["x"], c2["y"] - c1["y"])
        lengths.append(L)
    lengths.sort()
    # Use 90th percentile — robust against outlier measurement lines
    # that might be detected as a single very long "wall".
    robust_longest = lengths[min(int(len(lengths) * 0.9), len(lengths) - 1)]
    if robust_longest < 1:
        return CalibrationResult(cm_per_pixel=1.0, method="fallback")
    return CalibrationResult(
        cm_per_pixel=assumed_longest_wall_cm / robust_longest,
        method="fallback",
        details={"robust_longest_wall_px": robust_longest, "assumed_cm": assumed_longest_wall_cm},
    )
