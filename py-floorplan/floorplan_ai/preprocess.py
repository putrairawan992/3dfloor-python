"""Image loading + binarization helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as BGR (cv2 default). Raises if unreadable."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def binarize_walls(
    gray: np.ndarray,
    block_size: int = 25,
    C: int = 8,
) -> np.ndarray:
    """Return a binary mask: dark pixels = 255, background = 0."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    bs = block_size if block_size % 2 == 1 else block_size + 1
    adaptive = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        bs, C,
    )
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return cv2.bitwise_and(adaptive, otsu)


def extract_thick_walls(
    gray: np.ndarray,
    min_thickness_px: int = 4,
) -> tuple[np.ndarray, int]:
    """Isolate structural wall pixels from a floor plan image.

    Strategy: anchor + connectivity.

    1. Detect "wall anchors": thick filled dark components (filled wall ends,
       columns, door frames). These are high-confidence wall positions in
       technical floor plans such as HDB drawings.
    2. Extract long axis-aligned (H/V) lines from the binarized image. These
       capture the wall outlines but also dimension lines and other annotations.
    3. Keep only connected components of (anchors | H/V lines) that physically
       contain at least one anchor pixel. Standalone dimension lines and
       isolated text strokes have no anchors and are rejected.

    Returns:
        (wall_mask, estimated_wall_thickness_px)
    """
    height, width = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, dark_hard = cv2.threshold(blur, 80, 255, cv2.THRESH_BINARY_INV)

    anchors, thickness_px = _detect_wall_anchors(dark_hard, height, min_thickness_px)

    # Axis-aligned line extraction over the full image (no hard ROI crop).
    # Components outside the actual plan area will be removed later by the
    # anchor-connectivity filter.
    raw = binarize_walls(gray)
    h_len = max(20, min(60, int(width * 0.035)))
    v_len = max(20, min(60, int(height * 0.035)))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    horizontal = cv2.morphologyEx(raw, cv2.MORPH_OPEN, h_kernel, iterations=1)
    vertical = cv2.morphologyEx(raw, cv2.MORPH_OPEN, v_kernel, iterations=1)
    axis_lines = cv2.bitwise_or(horizontal, vertical)

    # Combine anchors and axis-aligned lines, then bridge tiny raster gaps
    # so that the connectivity filter sees a continuous wall network.
    candidate = cv2.bitwise_or(anchors, axis_lines)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, close_kernel)

    # Drop the footer band entirely. Anything below the floor plan drawing
    # is title text or metadata and is never a wall.
    footer_cut = int(height * 0.88)
    candidate[footer_cut:, :] = 0

    # Dilate the anchor mask slightly so wall lines that pass very close to a
    # filled column block are still treated as connected to that anchor.
    anchor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    anchors_dilated = cv2.dilate(anchors, anchor_kernel, iterations=1)

    wall_mask = _filter_by_anchor_connectivity(candidate, anchors_dilated)
    wall_mask = _remove_small_components(wall_mask, min_area=60)

    # Walls in technical drawings are usually drawn as two parallel outlines
    # with a small gap between them (the wall thickness). Skeletonising this
    # double-line pattern produces two parallel centerlines per wall, which
    # then become many short, parallel segments after Hough vectorisation.
    # Closing across the wall thickness merges the two outlines into a single
    # solid wall blob, so that skeletonise yields one centerline per wall.
    wall_mask = _fill_double_line_walls(wall_mask, thickness_px)

    return wall_mask, thickness_px


def _fill_double_line_walls(mask: np.ndarray, thickness_px: int) -> np.ndarray:
    """Close gaps between parallel wall outlines along their thin axis."""
    if np.count_nonzero(mask) == 0:
        return mask

    fill_size = int(np.clip(thickness_px + 4, 8, 18))
    h_fill = cv2.getStructuringElement(cv2.MORPH_RECT, (1, fill_size))
    v_fill = cv2.getStructuringElement(cv2.MORPH_RECT, (fill_size, 1))
    filled_h = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, h_fill, iterations=1)
    filled_v = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, v_fill, iterations=1)

    # Only keep the fill where it actually bridges between detected wall
    # pixels along that single axis. Intersecting H-fill with V-fill avoids
    # creating false closings across open doorways.
    return cv2.bitwise_or(filled_h, filled_v)


def _detect_wall_anchors(
    dark: np.ndarray,
    image_height: int,
    min_thickness_px: int,
) -> tuple[np.ndarray, int]:
    """Find thick filled components that mark reliable wall positions.

    Filled wall blocks at corners, columns, and door frames are characterised
    by a thick short side (typically 6+ pixels) and substantial pixel area.
    Thin dimension lines, text glyphs, and tick marks are rejected.
    """
    num, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    anchor = np.zeros_like(dark)
    thicknesses: list[int] = []

    for i in range(1, num):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        cy = y + h / 2

        if cy > image_height * 0.88:
            continue

        short_side = min(w, h)
        long_side = max(w, h)
        # Wall fragments and filled blocks have a thick short side (>= 4 px)
        # and reasonable area. Pure dimension/tick lines have short side <= 2.
        if short_side >= 4 and long_side >= 8 and area >= 60:
            anchor[labels == i] = 255
            thicknesses.append(short_side)

    thickness_px = max(min_thickness_px * 2, int(np.median(thicknesses) * 2) if thicknesses else min_thickness_px * 2)
    return anchor, thickness_px


def _filter_by_anchor_connectivity(
    candidate: np.ndarray,
    anchors: np.ndarray,
) -> np.ndarray:
    """Keep only candidate components that overlap at least one anchor pixel."""
    if np.count_nonzero(anchors) == 0 or np.count_nonzero(candidate) == 0:
        return candidate.copy()

    num, labels, _, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    out = np.zeros_like(candidate)
    for i in range(1, num):
        comp_mask = labels == i
        if np.any(anchors[comp_mask]):
            out[comp_mask] = 255
    return out


def _estimate_structural_bbox(
    dark: np.ndarray,
    shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Estimate the floor-plan drawing area, excluding title/dimension blocks.

    We derive the ROI from larger dark components (wall ends, columns, filled
    corners). Dimension lines are usually long but very thin, while text/title
    blocks sit below or outside this component cluster.
    """
    height, width = shape
    num, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    image_area = height * width
    min_area = max(30, int(image_area * 0.00008))

    xs: list[int] = []
    ys: list[int] = []
    for i in range(1, num):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        cy = y + h / 2
        short_side = min(w, h)
        long_side = max(w, h)

        # Footer/title text is commonly placed below the actual plan. Do not
        # let those glyphs expand the structural ROI.
        if cy > height * 0.85:
            continue

        # ROI estimation must be based on thick structural marks only.
        # Thin dimension lines are often very long, but their short side is
        # only 1-2 px, so they should not define the plan bounding box.
        if area >= min_area and short_side >= 4 and long_side >= 8:
            xs.extend([x, x + w])
            ys.extend([y, y + h])

    if not xs:
        return (0, 0, width, height)

    pad_x = max(12, int(width * 0.015))
    pad_y = max(12, int(height * 0.015))
    x1 = max(0, min(xs) - pad_x)
    y1 = max(0, min(ys) - pad_y)
    x2 = min(width, max(xs) + pad_x)
    y2 = min(height, max(ys) + pad_y)

    # If the bbox is suspiciously tiny, fallback to the whole image.
    if (x2 - x1) < width * 0.25 or (y2 - y1) < height * 0.25:
        return (0, 0, width, height)

    return (x1, y1, x2, y2)


def _extract_axis_aligned_lines(
    gray: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    """Extract long horizontal/vertical wall strokes from technical drawings."""
    x1, y1, x2, y2 = bbox
    raw = binarize_walls(gray)
    roi = raw[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return np.zeros_like(raw)

    h_len = max(18, min(60, int(w * 0.045)))
    v_len = max(18, min(60, int(h * 0.045)))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))

    horizontal = cv2.morphologyEx(roi, cv2.MORPH_OPEN, h_kernel, iterations=1)
    vertical = cv2.morphologyEx(roi, cv2.MORPH_OPEN, v_kernel, iterations=1)
    lines = cv2.bitwise_or(horizontal, vertical)

    # Bridge small rasterization gaps without closing large door openings.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    out = np.zeros_like(raw)
    out[y1:y2, x1:x2] = lines
    return out


def _extract_filled_walls(
    blur: np.ndarray,
    dark: np.ndarray,
    min_thickness_px: int,
) -> tuple[np.ndarray, int]:
    """Style A: solid filled wall rectangles."""
    dist = cv2.distanceTransform(dark, cv2.DIST_L2, 3)
    vals = dist[dist > 0.5]
    if vals.size == 0:
        return dark, min_thickness_px * 2

    half_t = float(np.percentile(vals, 85))
    thickness_px = max(int(half_t * 2), min_thickness_px * 2)
    erode_r = int(np.clip(half_t * 0.4, 1, 2))

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * erode_r + 1, 2 * erode_r + 1))
    eroded = cv2.erode(dark, k, iterations=1)
    if np.count_nonzero(eroded) == 0:
        return dark, thickness_px

    reconstructed = cv2.dilate(eroded, k, iterations=1)
    wall_mask = cv2.bitwise_and(reconstructed, dark)

    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    wall_mask = cv2.morphologyEx(wall_mask, cv2.MORPH_CLOSE, k_close, iterations=1)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(wall_mask, connectivity=8)
    min_area = max(40, erode_r * erode_r * 10)
    out = np.zeros_like(wall_mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255

    return out, thickness_px


def _extract_thin_line_walls(
    gray: np.ndarray,
    min_thickness_px: int,
) -> tuple[np.ndarray, int]:
    """Style B: thin-line CAD/technical plans.

    For these plans the walls are 1-3 px outlines. We use adaptive+Otsu
    binarization to capture them, then a light morphological open to remove
    1-px noise (text strokes, dimension ticks). We do NOT filter by connected
    components here because the walls form one large connected network —
    the Hough transform in vectorize.py does the line extraction.
    """
    raw = binarize_walls(gray)

    # Open with 2×2: removes isolated 1-px specks and very thin text strokes
    # without destroying 2-3 px wall lines.
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_open, iterations=1)

    return cleaned, min_thickness_px * 2


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def clean_mask(mask: np.ndarray, min_wall_thickness_px: int = 3) -> np.ndarray:
    """Legacy cleanup — kept for compatibility."""
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close, iterations=1)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    min_area = max(80, min_wall_thickness_px * min_wall_thickness_px * 25)
    out = np.zeros_like(closed)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def estimate_wall_thickness(mask: np.ndarray) -> int:
    """Rough estimate of dominant wall thickness via distance transform."""
    if mask.max() == 0:
        return 4
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    vals = dist[dist > 1.5]
    if vals.size == 0:
        return 4
    half = int(np.clip(np.median(vals), 1, 20))
    return max(2, half * 2)
