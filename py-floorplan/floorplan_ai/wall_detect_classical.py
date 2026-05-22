"""Classical OpenCV wall detection (no deep learning).

Handles two floor plan drawing styles:
  A) Filled-rectangle walls (solid black blocks) — simple/stylish plans.
  B) Thin-line walls (1-3 px outlines) — technical/HDB/CAD plans.

Style is auto-detected in preprocess.extract_thick_walls.

Output: a binary mask (uint8, 0/255) representing wall pixels only.
"""

from __future__ import annotations

import cv2
import numpy as np

from .preprocess import extract_thick_walls, to_gray


def detect_walls(
    img_bgr: np.ndarray,
    keep_long_lines_only: bool = True,
) -> tuple[np.ndarray, dict]:
    """Detect walls and return a binary mask.

    Returns:
        (wall_mask, debug_info)
    """
    gray = to_gray(img_bgr)
    mask, thickness = extract_thick_walls(gray)

    if keep_long_lines_only:
        min_length = max(28, int(thickness * 2.5))
        mask = _keep_elongated(mask, min_length=min_length)

    # Light close connects tiny raster gaps, but keeps door openings open.
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

    return mask, {"wall_thickness_px": thickness}


def _keep_elongated(mask: np.ndarray, min_length: int = 15) -> np.ndarray:
    """Keep connected components that look like wall segments.

    Walls are elongated; furniture icons and text blobs are roughly square.
    The thresholds are intentionally stricter because this backend is now
    wall-only: items, labels, dimensions, and fixtures should not survive.
    """
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        long_side = max(w, h)
        short_side = max(min(w, h), 1)
        aspect = long_side / short_side

        # Unambiguously long — always keep.
        if long_side >= min_length * 2 and aspect >= 1.4:
            out[labels == i] = 255
            continue

        # Shorter but clearly elongated — keep.
        if long_side >= min_length and aspect >= 2.8:
            out[labels == i] = 255

    return out
