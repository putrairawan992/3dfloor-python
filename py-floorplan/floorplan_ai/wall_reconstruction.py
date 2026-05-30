#!/usr/bin/env python3
"""Wall Reconstruction — Centerline Extraction & Junction Cleanup.

Phase 1.1: Accurate Wall Geometry

Pipeline:
    mask → skeletonize → centerline segments → junction detection
    → snap/clean junctions → normalize thickness → geometric JSON

Algorithm Stack:
    1. cv2.ximgproc.thinning (Zhang-Suen C++ impl) — 1px centerlines
    2. HoughLinesP with adaptive threshold — line segment detection
    3. Collinear merge with angle/gap tolerance
    4. Endpoint clustering → L/T/Cross junction classification
    5. Snap-to-junction for clean corners
    6. Wall thickness estimation from mask profile
    7. Blueprint3D-compatible JSON output

This produces clean, CAD-like wall geometry instead of raw pixel contours.
"""

from __future__ import annotations

import math
import uuid
from typing import Any

import cv2
import numpy as np


# ═══════════════════════════════════════════════════════════════════
# 1. Centerline Extraction (Skeletonization + Hough)
# ═══════════════════════════════════════════════════════════════════

def extract_centerlines(
    mask: np.ndarray,
    min_wall_length_px: int = 15,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Extract 1-pixel centerlines from a binary wall mask.

    Pipeline:
        1. Morphological cleanup (2×2 close, 1 iteration)
        2. Edge ruler removal (3% margin from image border)
        3. Zhang-Suen skeletonization (cv2.ximgproc.thinning)
        4. HoughLinesP with adaptive threshold
        5. Collinear segment merging

    Args:
        mask: Binary wall mask (255=wall, 0=background)
        min_wall_length_px: Minimum wall segment length in pixels

    Returns:
        List of ((x1,y1), (x2,y2)) centerline segments in pixel coordinates.
    """
    if mask is None or mask.sum() == 0:
        return []

    # ── 1a. Morphological cleanup ──
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # ── 1b. Remove edge ruler/measurement artifacts ──
    h, w = cleaned.shape
    edge_margin = max(1, int(min(h, w) * 0.03))
    cleaned[:edge_margin, :] = 0
    cleaned[-edge_margin:, :] = 0
    cleaned[:, :edge_margin] = 0
    cleaned[:, -edge_margin:] = 0

    # ── 1c. Skeletonization ──
    skeleton = _skeletonize(cleaned)

    # ── 1d. Hough line detection with adaptive threshold ──
    # Lower threshold for complex plans, higher for simple ones
    skeleton_density = skeleton.sum() / (h * w * 255)
    threshold = 10 if skeleton_density > 0.02 else 15

    min_len = max(min_wall_length_px, int(min(h, w) * 0.01))
    lines = cv2.HoughLinesP(
        skeleton, rho=1, theta=np.pi / 180,
        threshold=threshold,
        minLineLength=min_len,
        maxLineGap=max(20, min_len // 2),
    )

    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0].tolist()
            length = math.hypot(x2 - x1, y2 - y1)
            if length >= min_wall_length_px:
                segments.append(((float(x1), float(y1)), (float(x2), float(y2))))

    # ── 1e. Merge collinear segments ──
    segments = _merge_collinear_segments(segments, angle_tol=5.0, gap_tol=25.0)

    return segments


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen skeletonization via OpenCV thinning (fast C++).

    Falls back to distance-transform skeleton if ximgproc unavailable.
    """
    bin_img = (mask > 0).astype(np.uint8) * 255

    # Primary: OpenCV contrib thinning (C++ impl, very fast)
    try:
        from cv2.ximgproc import thinning
        return thinning(bin_img, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    except (ImportError, AttributeError):
        pass

    # Secondary fallback: distance-transform based medial axis
    # More robust than pure Python Zhang-Suen loop
    dist = cv2.distanceTransform(bin_img, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
    _, skel = cv2.threshold(dist_norm, 0.5, 1.0, cv2.THRESH_BINARY)
    return (skel * 255).astype(np.uint8)


def _merge_collinear_segments(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    angle_tol: float = 5.0,
    gap_tol: float = 25.0,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Merge collinear, adjacent centerline segments into longer lines."""
    if len(segments) <= 1:
        return segments

    def seg_angle(s: tuple) -> float:
        dx = s[1][0] - s[0][0]
        dy = s[1][1] - s[0][1]
        return math.atan2(dy, dx)

    def angle_diff(a1: float, a2: float) -> float:
        d = abs(a1 - a2) % math.pi
        return min(d, math.pi - d)

    def endpoint_dist(p1: tuple, p2: tuple) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def min_distance(s1: tuple, s2: tuple) -> float:
        return min(
            endpoint_dist(s1[0], s2[0]),
            endpoint_dist(s1[0], s2[1]),
            endpoint_dist(s1[1], s2[0]),
            endpoint_dist(s1[1], s2[1]),
        )

    merged = list(segments)
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            if merged[i] is None:
                continue
            for j in range(i + 1, len(merged)):
                if merged[j] is None:
                    continue
                if angle_diff(seg_angle(merged[i]), seg_angle(merged[j])) > math.radians(angle_tol):
                    continue
                if min_distance(merged[i], merged[j]) > gap_tol:
                    continue
                # Merge: find two farthest endpoints of the 4
                pts = [merged[i][0], merged[i][1], merged[j][0], merged[j][1]]
                max_d = 0.0
                best_a, best_b = 0, 1
                for a in range(4):
                    for b in range(a + 1, 4):
                        d = endpoint_dist(pts[a], pts[b])
                        if d > max_d:
                            max_d = d
                            best_a, best_b = a, b
                merged[i] = (pts[best_a], pts[best_b])
                merged[j] = None
                changed = True
                break
            if changed:
                break
        merged = [s for s in merged if s is not None]
    return merged


# ═══════════════════════════════════════════════════════════════════
# 2. Junction Detection (L, T, Cross + Angle Classification)
# ═══════════════════════════════════════════════════════════════════

def detect_junctions(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    snap_radius: float = 15.0,
    angle_l_tol: float = 15.0,  # tolerance for L-corner 90° check
) -> list[dict]:
    """Detect wall junctions (L, T, Cross) from centerline segments.

    Algorithm:
        1. Collect all segment endpoints: (seg_idx, ep_idx, x, y)
        2. Cluster endpoints within snap_radius (spatial hashing)
        3. Classify each cluster by number of unique walls connected
        4. Compute centroid of cluster for junction position
        5. For L-junctions: verify walls meet at ~90° (±angle_l_tol)

    Returns list of junction dicts:
        {type, x, y, walls, angles, endpoints}
    """
    if not segments:
        return []

    n = len(segments)
    # Collect all endpoints: (seg_idx, 0|1, x, y)
    endpoints: list[tuple[int, int, float, float]] = []
    for si, (p1, p2) in enumerate(segments):
        endpoints.append((si, 0, p1[0], p1[1]))
        endpoints.append((si, 1, p2[0], p2[1]))

    # ── Greedy clustering of nearby endpoints ──
    n_eps = len(endpoints)
    visited = [False] * n_eps
    clusters: list[list[int]] = []  # each cluster = list of endpoint indices

    for i in range(n_eps):
        if visited[i]:
            continue
        cluster = [i]
        visited[i] = True
        # Find all endpoints within snap_radius of ANY point in current cluster
        changed = True
        while changed:
            changed = False
            for j in range(n_eps):
                if visited[j]:
                    continue
                xi, yi = endpoints[j][2], endpoints[j][3]
                for ci in cluster:
                    xc, yc = endpoints[ci][2], endpoints[ci][3]
                    if math.hypot(xi - xc, yi - yc) < snap_radius:
                        cluster.append(j)
                        visited[j] = True
                        changed = True
                        break
        if len(cluster) >= 2:
            clusters.append(cluster)

    # ── Classify each cluster as L / T / Cross ──
    junctions: list[dict] = []
    for cluster_indices in clusters:
        # Collect unique wall indices (different segments)
        unique_walls: dict[int, list[int]] = {}  # seg_idx → [ep_idx]
        for idx in cluster_indices:
            si, ep, _, _ = endpoints[idx]
            if si < n:  # safety check
                unique_walls.setdefault(si, []).append(ep)

        n_walls = len(unique_walls)
        if n_walls < 2:
            continue  # not a junction

        # ── Compute centroid ──
        xs = [endpoints[idx][2] for idx in cluster_indices]
        ys = [endpoints[idx][3] for idx in cluster_indices]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)

        # ── Classify junction type ──
        if n_walls == 2:
            jtype = "L"
        elif n_walls == 3:
            jtype = "T"
        elif n_walls >= 4:
            jtype = "Cross"
        else:
            jtype = "End"
            continue  # skip dead ends

        # ── For L-junctions: compute wall angles ──
        angles: list[float] = []
        if n_walls == 2:
            wall_ids = list(unique_walls.keys())
            for wid in wall_ids:
                p1, p2 = segments[wid]
                # Angle of the wall segment (direction towards junction)
                if math.hypot(cx - p1[0], cy - p1[1]) < math.hypot(cx - p2[0], cy - p2[1]):
                    ang = math.degrees(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
                else:
                    ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
                angles.append(round(ang % 360, 1))
            # Check if walls are roughly perpendicular (90° ± tolerance)
            if len(angles) == 2:
                diff = abs(angles[0] - angles[1]) % 180
                if diff > 90:
                    diff = 180 - diff
                if diff > angle_l_tol * 2:
                    # Not a clean L-corner; could be almost collinear
                    jtype = "L_weak"

        # ── Build endpoint info for snapping ──
        ep_list: list[tuple[int, int]] = []
        for idx in cluster_indices:
            si, ep, _, _ = endpoints[idx]
            if si < n:
                ep_list.append((si, ep))

        junctions.append({
            "type": jtype,
            "x": round(cx, 2),
            "y": round(cy, 2),
            "walls": list(unique_walls.keys()),
            "n_walls": n_walls,
            "angles": angles,
            "endpoints": ep_list,
        })

    return junctions


# ═══════════════════════════════════════════════════════════════════
# 3. Junction Snap
# ═══════════════════════════════════════════════════════════════════

def snap_to_junctions(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    junctions: list[dict],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Snap wall endpoints to junction centers for clean corners."""
    result = list(segments)

    for jn in junctions:
        jx, jy = jn["x"], jn["y"]
        for si, ep in jn["endpoints"]:
            p1, p2 = result[si]
            if ep == 0:
                result[si] = ((jx, jy), p2)
            else:
                result[si] = (p1, (jx, jy))

    return result


# ═══════════════════════════════════════════════════════════════════
# 3. Wall Thickness Normalization
# ═══════════════════════════════════════════════════════════════════

def estimate_wall_thickness(
    mask: np.ndarray,
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    default_cm: float = 15.0,
    cm_per_pixel: float = 1.0,
    sample_count: int = 50,
) -> float:
    """Estimate average wall thickness from mask along detected centerlines.

    For each wall segment, samples perpendicular profiles at intervals,
    measures the width of white pixels, and returns the median.

    Args:
        mask: Binary wall mask (255=wall)
        segments: Centerline segments
        default_cm: Fallback thickness in cm
        cm_per_pixel: Pixel-to-cm conversion factor
        sample_count: Max number of sample points across all segments

    Returns:
        Wall thickness in cm.
    """
    if mask is None or not segments:
        return default_cm

    h, w = mask.shape
    thicknesses: list[float] = []
    samples_per_seg = max(1, sample_count // len(segments))

    for (x1, y1), (x2, y2) in segments:
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < 3:
            continue

        # Unit perpendicular vector
        ux = -dy / length
        uy = dx / length

        n_samples = min(samples_per_seg, int(length))
        for t in np.linspace(0, 1, max(2, n_samples)):
            # Center point along segment
            cx = int(x1 + t * (x2 - x1))
            cy = int(y1 + t * (y2 - y1))

            # Scan 30px in each perpendicular direction
            scan_range = 30
            left = right = 0
            for offset in range(1, scan_range):
                px_l = int(cx + ux * offset)
                py_l = int(cy + uy * offset)
                if 0 <= px_l < w and 0 <= py_l < h and mask[py_l, px_l] > 0:
                    left = offset
                else:
                    break
            for offset in range(1, scan_range):
                px_r = int(cx - ux * offset)
                py_r = int(cy - uy * offset)
                if 0 <= px_r < w and 0 <= py_r < h and mask[py_r, px_r] > 0:
                    right = offset
                else:
                    break

            thickness_px = left + right
            if thickness_px >= 2:
                thicknesses.append(thickness_px)

    if not thicknesses:
        return default_cm

    # Use median to be robust against outliers (doors, windows)
    median_px = float(np.median(thicknesses))
    thickness_cm = median_px * cm_per_pixel

    # Clamp to reasonable range
    return max(8.0, min(40.0, thickness_cm))


# ═══════════════════════════════════════════════════════════════════
# 4. Geometric JSON Output
# ═══════════════════════════════════════════════════════════════════

def segments_to_geometric_json(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    thickness: float = 15.0,
    cm_per_pixel: float = 1.0,
    junctions: list[dict] | None = None,
) -> dict[str, Any]:
    """Convert centerline segments to clean Blueprint3D-compatible JSON.

    Builds a corner dictionary and wall list. Each wall references
    two corner IDs. Adjacent walls share corners when endpoints match.

    Args:
        segments: Centerline segments in pixel coordinates
        thickness: Uniform wall thickness in cm
        cm_per_pixel: Scale factor (pixels → cm)
        junctions: Optional junction list for metadata

    Returns:
        Blueprint3D JSON dict with floorplan, items, metadata.
    """
    corners: dict[str, dict] = {}
    walls: list[dict] = []
    corner_map: dict[tuple[int, int], str] = {}  # (x_px, y_px) → corner_id

    def get_corner(x: float, y: float) -> str:
        """Get or create a corner ID for pixel coordinates (x, y)."""
        # Snap to 2px grid to share corners between adjacent walls
        key = (round(x / 2) * 2, round(y / 2) * 2)
        if key not in corner_map:
            cid = uuid.uuid4().hex[:8]
            corner_map[key] = cid
            # Convert to cm for JSON output
            corners[cid] = {
                "x": round(x * cm_per_pixel, 2),
                "y": round(y * cm_per_pixel, 2),
            }
        return corner_map[key]

    for (x1, y1), (x2, y2) in segments:
        c1 = get_corner(x1, y1)
        c2 = get_corner(x2, y2)
        if c1 != c2:  # skip zero-length walls
            walls.append({
                "corner1": c1,
                "corner2": c2,
                "thickness": thickness,
            })

    # ── Build metadata ──
    junction_counts = {"L": 0, "T": 0, "Cross": 0, "L_weak": 0}
    if junctions:
        for jn in junctions:
            jtype = jn.get("type", "?")
            if jtype in junction_counts:
                junction_counts[jtype] += 1

    return {
        "floorplan": {
            "corners": corners,
            "walls": walls,
            "wallThickness": thickness,
            "wallTextures": [
                {"url": "wallmap_yellow.png", "stretch": True, "scale": 0},
                {"url": "wallmap.png", "stretch": True, "scale": 0},
            ],
            "floorTextures": {
                "default": {"url": "hardwood.png", "scale": 100},
            },
            "newFloorTextures": {},
        },
        "items": [],
        "metadata": {
            "method": "centerline_reconstruction",
            "wall_thickness_cm": round(thickness, 1),
            "num_walls": len(walls),
            "num_corners": len(corners),
            "num_junctions": len(junctions) if junctions else 0,
            "junction_types": junction_counts,
        },
    }


# ═══════════════════════════════════════════════════════════════════
# 5. Full Pipeline
# ═══════════════════════════════════════════════════════════════════

def reconstruct_walls(
    mask: np.ndarray,
    cm_per_pixel: float = 1.0,
    wall_thickness_cm: float | None = None,
    min_wall_px: int = 10,
    snap_radius: float = 12.0,
    normalize_thickness: bool = True,
) -> dict[str, Any]:
    """Full wall reconstruction pipeline — mask → Blueprint3D JSON.

    Steps:
        1. Skeletonize mask → 1px centerlines
        2. HoughLinesP → line segments
        3. Merge collinear segments
        4. Detect junctions (L/T/Cross) with angle classification
        5. Snap endpoints to junction centers
        6. Deduplicate overlapping segments
        7. Estimate wall thickness from mask profile (or use provided)
        8. Output clean geometric JSON

    Args:
        mask: Binary wall mask (255=wall, 0=bg)
        cm_per_pixel: Scale factor (pixels → cm)
        wall_thickness_cm: Override thickness; auto-estimated if None
        min_wall_px: Minimum wall length in pixels
        snap_radius: Junction clustering radius in pixels
        normalize_thickness: If True, estimate thickness from mask

    Returns:
        Blueprint3D-compatible dict with floorplan, items, metadata.
    """
    # Step 1: Centerline extraction
    segments = extract_centerlines(mask, min_wall_length_px=min_wall_px)

    if not segments:
        return _empty_result()

    # Step 2: Junction detection
    junctions = detect_junctions(segments, snap_radius=snap_radius)

    # Step 3: Snap to junctions
    segments = snap_to_junctions(segments, junctions)

    # Step 4: Deduplicate (snapping can create duplicates)
    segments = _deduplicate_segments(segments)

    # Step 5: Estimate wall thickness from mask
    if wall_thickness_cm is None and normalize_thickness:
        thickness = estimate_wall_thickness(
            mask, segments,
            default_cm=15.0,
            cm_per_pixel=cm_per_pixel,
        )
    elif wall_thickness_cm is not None:
        thickness = wall_thickness_cm
    else:
        thickness = 15.0

    # Step 6: Geometric JSON output
    result = segments_to_geometric_json(
        segments,
        thickness=thickness,
        cm_per_pixel=cm_per_pixel,
        junctions=junctions,
    )

    return result


def _deduplicate_segments(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    tol: float = 2.0,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Remove duplicate/overlapping segments after junction snapping."""
    if len(segments) <= 1:
        return segments

    def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    unique: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for s in segments:
        is_dup = False
        for u in unique:
            if (_dist(s[0], u[0]) < tol and _dist(s[1], u[1]) < tol) or \
               (_dist(s[0], u[1]) < tol and _dist(s[1], u[0]) < tol):
                is_dup = True
                break
        if not is_dup:
            unique.append(s)
    return unique


def _empty_result() -> dict[str, Any]:
    """Return a valid but empty Blueprint3D JSON structure."""
    return {
        "floorplan": {
            "corners": {}, "walls": [],
            "wallThickness": 15.0,
            "wallTextures": [],
            "floorTextures": {},
            "newFloorTextures": {},
        },
        "items": [],
        "metadata": {
            "method": "centerline_reconstruction",
            "wall_thickness_cm": 15.0,
            "num_walls": 0,
            "num_corners": 0,
            "num_junctions": 0,
        },
    }
