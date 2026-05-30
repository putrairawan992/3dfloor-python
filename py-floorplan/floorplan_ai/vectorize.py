"""Vectorize a wall mask into a graph: corners + wall segments (pixel coords).

Pipeline:
    1. Skeletonize the wall mask to 1-pixel centerlines.
    2. Run probabilistic Hough on the filtered wall skeleton.
    3. Cluster collinear segments into single straight walls.
    4. Filter: drop short stubs and diagonal segments.
    5. Axis-align near-H/V walls.
    6. Snap nearby endpoints into shared corners.
    7. Snap T-junction endpoints onto wall bodies.
    8. Prune isolated 2-corner noise components.

Output graph schema:
    {
        "corners": { "<id>": {"x": px, "y": px}, ... },
        "walls":   [ {"corner1": "<id>", "corner2": "<id>"}, ... ],
        "bbox":    [xmin, ymin, xmax, ymax]
    }
"""

from __future__ import annotations

import collections
import math
import uuid
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize


@dataclass
class VectorizeConfig:
    hough_threshold: int = 12  # lower = more lines detected
    hough_min_line_length: int = 15
    hough_max_line_gap: int = 15
    merge_angle_tol_deg: float = 5.0
    merge_distance_tol_px: float = 12.0
    merge_gap_tol_px: float = 38.0
    snap_corner_radius_px: float = 22.0
    axis_align_tol_deg: float = 8.0
    min_wall_length_px: float = 15.0  # lower = keep short walls
    drop_diagonal: bool = False  # keep all orientations for better coverage
    tjunction_snap_px: float = 28.0
    # Wall endpoint extension toward perpendicular walls so corners actually
    # coincide at intersections (needed for Blueprint3D to form room loops).
    perpendicular_snap_px: float = 38.0
    # Optional second-pass Hough on a raw binarized mask. This is disabled by
    # the main pipeline because raw technical drawings often contain dimension
    # lines and text. Keep it available only for controlled experiments.
    second_pass_min_line_length: int = 50
    second_pass_threshold: int = 35
    # Contour-based fallback for curved / non-rectilinear walls.
    allow_curves: bool = True
    contour_epsilon: float = 1.5  # Douglas-Peucker accuracy (px) — lower = more precise
    contour_fallback_min_segments: int = 10  # use contours when Hough < this


# --------------------------------------------------------------------------- #
# Core entry
# --------------------------------------------------------------------------- #


def mask_to_graph(
    mask: np.ndarray,
    cfg: VectorizeConfig | None = None,
    raw_mask: np.ndarray | None = None,
) -> dict:
    """Convert a wall mask to a graph of corners and walls.

    Args:
        mask:     Wall mask from wall_detect_classical (filled-wall detection).
        cfg:      Vectorization config.
        raw_mask: Optional full binarized mask (adaptive+Otsu). When provided,
                  a second Hough pass is run on its skeleton with a high
                  min_line_length to catch thin partition walls that the
                  thickness filter missed, while rejecting short stubs.
    """
    cfg = cfg or VectorizeConfig()

    # Scale distance-based parameters to image size.
    # Length thresholds stay fixed — Hough won't find shorter lines anyway.
    h, w = mask.shape[:2]
    img_diag = math.hypot(w, h)
    scale = max(img_diag / 1000.0, 1.0)

    cfg = VectorizeConfig(
        hough_threshold=cfg.hough_threshold,
        hough_min_line_length=cfg.hough_min_line_length,
        hough_max_line_gap=int(cfg.hough_max_line_gap * scale),
        merge_angle_tol_deg=cfg.merge_angle_tol_deg,
        merge_distance_tol_px=cfg.merge_distance_tol_px * scale,
        merge_gap_tol_px=cfg.merge_gap_tol_px * scale,
        snap_corner_radius_px=cfg.snap_corner_radius_px * scale,
        axis_align_tol_deg=cfg.axis_align_tol_deg,
        min_wall_length_px=cfg.min_wall_length_px,
        drop_diagonal=cfg.drop_diagonal,
        tjunction_snap_px=cfg.tjunction_snap_px * scale,
        perpendicular_snap_px=cfg.perpendicular_snap_px * scale,
        second_pass_min_line_length=cfg.second_pass_min_line_length,
        second_pass_threshold=cfg.second_pass_threshold,
        allow_curves=cfg.allow_curves,
        contour_epsilon=cfg.contour_epsilon,
        contour_fallback_min_segments=cfg.contour_fallback_min_segments,
    )

    # --- Primary Hough pass on the thickness-filtered mask ---
    skel = _skeletonize(mask)
    raw_segments = _hough_segments(skel, cfg)

    # --- Secondary Hough pass on the raw binarized mask ---
    # Catches thin partition walls that the thickness filter missed.
    # Lines are spatially filtered to the floor plan's interior bounding box
    # to reject dimension lines and annotations outside the plan boundary.
    if raw_mask is not None and np.count_nonzero(raw_mask) > 0:
        # Estimate the floor plan's interior bbox from the primary Hough segments.
        # Use the bounding box of the primary segments (before merging) to get
        # a tight estimate of where the actual walls are.
        if raw_segments:
            seg_xs = [c for seg in raw_segments for c in (seg[0], seg[2])]
            seg_ys = [c for seg in raw_segments for c in (seg[1], seg[3])]
            pad = 20 * scale
            x_min = float(min(seg_xs)) - pad
            x_max = float(max(seg_xs)) + pad
            y_min = float(min(seg_ys)) - pad
            y_max = float(max(seg_ys)) + pad
        else:
            x_min, y_min, x_max, y_max = 0, 0, w, h

        # Crop the raw mask to the floor plan bbox before skeletonizing.
        # This avoids running skeletonize on the full image (which is slow
        # when the raw mask is one large connected blob).
        bx1 = max(0, int(x_min))
        by1 = max(0, int(y_min))
        bx2 = min(w, int(x_max))
        by2 = min(h, int(y_max))
        raw_crop = raw_mask[by1:by2, bx1:bx2]

        if np.count_nonzero(raw_crop) > 0:
            skel2 = _skeletonize(raw_crop)
            cfg2 = VectorizeConfig(
                hough_threshold=cfg.second_pass_threshold,
                hough_min_line_length=cfg.second_pass_min_line_length,
                hough_max_line_gap=int(8 * scale),
                merge_angle_tol_deg=cfg.merge_angle_tol_deg,
                merge_distance_tol_px=cfg.merge_distance_tol_px,
                merge_gap_tol_px=cfg.merge_gap_tol_px,
                snap_corner_radius_px=cfg.snap_corner_radius_px,
                axis_align_tol_deg=cfg.axis_align_tol_deg,
                min_wall_length_px=float(cfg.second_pass_min_line_length),
                drop_diagonal=True,
                tjunction_snap_px=cfg.tjunction_snap_px,
                perpendicular_snap_px=cfg.perpendicular_snap_px,
            )
            extra_crop = _hough_segments(skel2, cfg2)
            # Translate crop-space coordinates back to full-image space.
            extra = [
                (seg[0] + bx1, seg[1] + by1, seg[2] + bx1, seg[3] + by1)
                for seg in extra_crop
            ]
            raw_segments = raw_segments + extra

    # --- Contour pass for curved / non-rectilinear walls ---
    # For hand-drawn images, contours follow actual wall edges better than
    # Hough lines which can drift from true wall positions.
    contour_segments: list = []
    if cfg.allow_curves:
        contour_segments = _contour_segments(skel, cfg)

    # --- Decide: Hough-only, contour-only, or combined ---
    # If Hough found very few segments, contours are the primary method.
    if len(raw_segments) < max(5, len(contour_segments) * 0.3) and contour_segments:
        # Hand-drawn mode: contours first, Hough as supplement
        all_segments = contour_segments + raw_segments
    elif raw_segments and contour_segments:
        all_segments = raw_segments + contour_segments
    elif contour_segments:
        all_segments = contour_segments
    else:
        all_segments = raw_segments

    if not all_segments:
        return {"corners": {}, "walls": [], "bbox": [0, 0, 0, 0]}

    # Merge Hough segments (collinear clustering), keep contour segments as-is.
    if raw_segments:
        merged = _merge_collinear(raw_segments, cfg)
        if contour_segments:
            merged = merged + list(contour_segments)
    else:
        merged = list(all_segments)

    # --- Connectivity filter: keep only the wall network ---
    # Measurement lines, text, and isolated symbols are not connected to
    # the main wall graph. Keep only segments in the largest connected cluster.
    merged = _filter_isolated_segments(merged, cfg)

    # When curves are present, don't drop diagonal segments.
    if contour_segments:
        cfg.drop_diagonal = False

    merged = _filter_segments(merged, cfg)
    if not merged:
        return {"corners": {}, "walls": [], "bbox": [0, 0, 0, 0]}

    # Skip axis alignment when contour is primary (would distort walls).
    if contour_segments and len(contour_segments) > len(raw_segments):
        axis_aligned = merged
    else:
        axis_aligned = _axis_align(merged, cfg)
    # Snap nearly-collinear walls onto common axis grids. Two horizontal walls
    # whose Y differ by a small amount (e.g. 10 px) but are separated by a
    # large X gap (so collinear merge skipped them) are still part of the
    # same outer wall and must share a Y value.
    axis_aligned = _grid_snap_axes(axis_aligned, cfg)
    # Bridge gaps between nearly-collinear wall segments to form longer walls.
    axis_aligned = _bridge_gaps(axis_aligned, cfg)
    # Extend axis-aligned wall endpoints to meet perpendicular walls so that
    # intersection corners actually coincide after snapping.
    axis_aligned = _extend_to_perpendicular(axis_aligned, cfg)
    corners, walls = _snap_corners(axis_aligned, cfg)
    corners, walls = _snap_tjunctions(corners, walls, cfg)
    walls = [w for w in walls if w["corner1"] != w["corner2"]]
    # Close small gaps: merge corners that are very close together.
    # This helps form closed room loops for Blueprint3D.
    corners, walls = _merge_close_corners(corners, walls, max(cfg.snap_corner_radius_px * 0.5, 3.0))
    # Drop walls shorter than 30% of min_wall_length — these are noise fragments
    # that don't contribute to room formation.
    _min_wall = max(1.0, cfg.min_wall_length_px * 0.3)
    walls = [
        w for w in walls
        if math.hypot(
            corners[w["corner1"]]["x"] - corners[w["corner2"]]["x"],
            corners[w["corner1"]]["y"] - corners[w["corner2"]]["y"],
        ) >= _min_wall
    ]
    corners, walls = _prune_noise_components(corners, walls)

    return {
        "corners": corners,
        "walls": walls,
        "bbox": _bbox(corners),
    }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    return skeletonize(binary).astype(np.uint8) * 255


def filter_short_skeleton_components(
    mask: np.ndarray, min_skeleton_px: int = 35
) -> np.ndarray:
    """Remove short skeleton fragments (text, symbols, dots) from a wall mask.

    Skeletonizes the mask, finds connected skeleton components, and keeps
    only those longer than min_skeleton_px AND elongated (not circular dots).
    Hand-drawn floor plan photos contain text labels, dimension ticks, and
    furniture symbols — this filter rejects them while preserving wall lines.
    """
    if np.count_nonzero(mask) < 100:
        return mask
    skel = _skeletonize(mask)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(skel, connectivity=8)
    out = np.zeros_like(skel)
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        long_side = max(w, h)
        short_side = max(min(w, h), 1)
        aspect = long_side / short_side
        # Keep only components that are LONG enough OR elongated (wall-like).
        # Reject dots/blobs: aspect < 1.3 (roughly circular) AND area < min*2.
        is_long = area >= min_skeleton_px
        is_elongated = aspect >= 1.3
        is_big = area >= min_skeleton_px * 2
        if is_long and (is_elongated or is_big):
            out[labels == i] = 255
    # Dilate back to approximate wall thickness (thin lines → ~3px)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.dilate(out, kernel, iterations=2)


def _contour_segments(
    skel: np.ndarray, cfg: VectorizeConfig
) -> list[tuple[float, float, float, float]]:
    """Extract wall segments from skeleton contours (curved wall fallback).

    Uses findContours + Douglas-Peucker approximation to convert curved
    wall centerlines into short straight segments.
    """
    contours, _ = cv2.findContours(skel, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    segments: list[tuple[float, float, float, float]] = []
    for cnt in contours:
        if len(cnt) < 2:
            continue
        # Douglas-Peucker polyline approximation
        epsilon = cfg.contour_epsilon
        approx = cv2.approxPolyDP(cnt, epsilon, closed=False)
        pts = approx.reshape(-1, 2)
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            seg_len = math.hypot(x2 - x1, y2 - y1)
            if seg_len >= cfg.min_wall_length_px:
                segments.append((float(x1), float(y1), float(x2), float(y2)))
    return segments


def _hough_segments(
    skel: np.ndarray, cfg: VectorizeConfig
) -> list[tuple[float, float, float, float]]:
    lines = cv2.HoughLinesP(
        skel,
        rho=1,
        theta=np.pi / 360,
        threshold=cfg.hough_threshold,
        minLineLength=cfg.hough_min_line_length,
        maxLineGap=cfg.hough_max_line_gap,
    )
    if lines is None:
        return []
    return [tuple(map(float, l[0])) for l in lines]


def _segment_angle(seg: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = seg
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0


def _segment_length(seg: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = seg
    return math.hypot(x2 - x1, y2 - y1)


def _point_line_distance(px: float, py: float, seg: tuple) -> float:
    x1, y1, x2, y2 = seg
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1e-6:
        return math.hypot(px - x1, py - y1)
    return abs((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1) / L


def _project_interval(seg: tuple, anchor: tuple) -> tuple[float, float]:
    """Project a segment onto an anchor segment axis and return [min, max]."""
    ax1, ay1, ax2, ay2 = anchor
    dx, dy = ax2 - ax1, ay2 - ay1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return (0.0, 0.0)
    ux, uy = dx / length, dy / length
    vals = []
    for px, py in ((seg[0], seg[1]), (seg[2], seg[3])):
        vals.append((px - ax1) * ux + (py - ay1) * uy)
    return (min(vals), max(vals))


def _interval_gap(a: tuple[float, float], b: tuple[float, float]) -> float:
    if a[1] < b[0]:
        return b[0] - a[1]
    if b[1] < a[0]:
        return a[0] - b[1]
    return 0.0


def _merge_collinear(
    segments: list[tuple[float, float, float, float]],
    cfg: VectorizeConfig,
) -> list[tuple[float, float, float, float]]:
    remaining = list(segments)
    remaining.sort(key=_segment_length, reverse=True)
    clusters: list[list[tuple]] = []
    assigned = [False] * len(remaining)

    for i, seg in enumerate(remaining):
        if assigned[i]:
            continue
        anchor_angle = _segment_angle(seg)
        cluster = [seg]
        assigned[i] = True
        for j in range(i + 1, len(remaining)):
            if assigned[j]:
                continue
            cand = remaining[j]
            a = _segment_angle(cand)
            d_ang = min(abs(a - anchor_angle), 180 - abs(a - anchor_angle))
            if d_ang > cfg.merge_angle_tol_deg:
                continue
            mid_x = (cand[0] + cand[2]) / 2
            mid_y = (cand[1] + cand[3]) / 2
            if _point_line_distance(mid_x, mid_y, seg) > cfg.merge_distance_tol_px:
                continue
            anchor_interval = _project_interval(seg, seg)
            candidate_interval = _project_interval(cand, seg)
            if _interval_gap(anchor_interval, candidate_interval) > cfg.merge_gap_tol_px:
                continue
            cluster.append(cand)
            assigned[j] = True
        clusters.append(cluster)

    return [_collapse_cluster(c) for c in clusters]


def _collapse_cluster(cluster: list[tuple]) -> tuple[float, float, float, float]:
    anchor = max(cluster, key=_segment_length)
    ax1, ay1, ax2, ay2 = anchor
    dx, dy = ax2 - ax1, ay2 - ay1
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    ts = []
    for seg in cluster:
        for px, py in ((seg[0], seg[1]), (seg[2], seg[3])):
            ts.append((px - ax1) * ux + (py - ay1) * uy)
    t_min, t_max = min(ts), max(ts)
    return (ax1 + ux * t_min, ay1 + uy * t_min,
            ax1 + ux * t_max, ay1 + uy * t_max)


def _filter_isolated_segments(
    segments: list[tuple[float, float, float, float]],
    cfg: VectorizeConfig,
) -> list[tuple[float, float, float, float]]:
    """Remove segments not connected to the main wall network.

    Wall segments form a connected graph. Measurement lines, dimension ticks,
    and text strokes are isolated — they don't share endpoints with other
    wall segments. Keep only segments in the largest connected cluster.
    """
    if len(segments) < 3:
        return segments

    n = len(segments)
    # Build adjacency: two segments are connected if their endpoints
    # are within snap distance (they share a corner).
    snap_dist = cfg.snap_corner_radius_px * 0.8
    adj: list[list[int]] = [[] for _ in range(n)]

    for i in range(n):
        s1 = segments[i]
        for j in range(i + 1, n):
            s2 = segments[j]
            # Check if any endpoint of s1 is close to any endpoint of s2
            for ep1 in ((s1[0], s1[1]), (s1[2], s1[3])):
                for ep2 in ((s2[0], s2[1]), (s2[2], s2[3])):
                    if math.hypot(ep1[0] - ep2[0], ep1[1] - ep2[1]) <= snap_dist:
                        adj[i].append(j)
                        adj[j].append(i)
                        break
                else:
                    continue
                break

    # Find connected components via DFS
    visited = [False] * n
    components: list[list[int]] = []

    for i in range(n):
        if not visited[i]:
            comp: list[int] = []
            stack = [i]
            visited[i] = True
            while stack:
                v = stack.pop()
                comp.append(v)
                for nb in adj[v]:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            components.append(comp)

    if not components:
        return segments

    # Keep only the largest component (the wall network).
    # Everything else is measurement lines, text, or symbols.
    largest = max(components, key=len)
    if len(largest) < 3:
        return segments  # too fragmented, keep all

    keep = set(largest)
    return [segments[i] for i in range(n) if i in keep]


def _filter_segments(
    segments: list[tuple[float, float, float, float]],
    cfg: VectorizeConfig,
) -> list[tuple[float, float, float, float]]:
    out = []
    for seg in segments:
        if _segment_length(seg) < cfg.min_wall_length_px:
            continue
        if cfg.drop_diagonal:
            a = _segment_angle(seg)
            d_h = min(abs(a - 0), abs(a - 180))
            d_v = abs(a - 90)
            if d_h > cfg.axis_align_tol_deg and d_v > cfg.axis_align_tol_deg:
                continue
        out.append(seg)
    return out


def _grid_snap_axes(
    segments: list[tuple[float, float, float, float]],
    cfg: VectorizeConfig,
) -> list[tuple[float, float, float, float]]:
    """Cluster H-wall Y values and V-wall X values, snap to cluster centers.

    This catches the case where two segments belong to the same physical wall
    but are far apart in the long axis (so `_merge_collinear` skipped them
    because of the X/Y gap). Their perpendicular distance is still small, so
    they should share a common axis value.

    Tolerance is the perpendicular-snap distance: large enough to merge wall
    drift introduced by Hough endpoints, small enough to keep adjacent walls
    that are intentionally separated.
    """
    tol = cfg.perpendicular_snap_px
    align_tol = cfg.axis_align_tol_deg

    h_indices: list[int] = []
    h_keys: list[float] = []
    v_indices: list[int] = []
    v_keys: list[float] = []

    for idx, seg in enumerate(segments):
        a = _segment_angle(seg)
        d_h = min(abs(a - 0), abs(a - 180))
        d_v = abs(a - 90)
        if d_h <= align_tol:
            h_indices.append(idx)
            h_keys.append((seg[1] + seg[3]) / 2.0)
        elif d_v <= align_tol:
            v_indices.append(idx)
            v_keys.append((seg[0] + seg[2]) / 2.0)

    out = list(segments)

    y_snap = _cluster_centers(h_keys, tol)
    for k, idx in enumerate(h_indices):
        snapped_y = y_snap[k]
        x1, _, x2, _ = out[idx]
        out[idx] = (x1, snapped_y, x2, snapped_y)

    x_snap = _cluster_centers(v_keys, tol)
    for k, idx in enumerate(v_indices):
        snapped_x = x_snap[k]
        _, y1, _, y2 = out[idx]
        out[idx] = (snapped_x, y1, snapped_x, y2)

    return out


def _bridge_gaps(
    segments: list[tuple[float, float, float, float]],
    cfg: VectorizeConfig,
) -> list[tuple[float, float, float, float]]:
    """Merge nearly-collinear segments separated by small gaps into longer walls.

    This is critical for hand-drawn photos where walls break into fragments.
    Two segments of similar angle that are close end-to-end get merged into
    one spanning segment, bridging the detection gap.
    """
    if len(segments) < 2:
        return segments

    merge_gap = cfg.merge_gap_tol_px * 4.0  # very generous for hand-drawn
    angle_tol = cfg.merge_angle_tol_deg * 1.5
    dist_tol = cfg.merge_distance_tol_px * 3.0

    n = len(segments)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    for i in range(n):
        for j in range(i + 1, n):
            s1 = segments[i]
            s2 = segments[j]
            a1 = _segment_angle(s1)
            a2 = _segment_angle(s2)
            da = min(abs(a1 - a2), 180 - abs(a1 - a2))
            if da > angle_tol:
                continue
            # Check if they're on the same line (perpendicular distance)
            mid_x = (s2[0] + s2[2]) / 2
            mid_y = (s2[1] + s2[3]) / 2
            if _point_line_distance(mid_x, mid_y, s1) > dist_tol:
                continue
            # Check end-to-end gap
            iv1 = _project_interval(s1, s1)
            iv2 = _project_interval(s2, s1)
            gap = _interval_gap(iv1, iv2)
            if gap <= merge_gap:
                union(i, j)

    # Group by root
    groups: dict[int, list[int]] = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)

    out: list[tuple[float, float, float, float]] = []
    for indices in groups.values():
        if len(indices) == 1:
            out.append(segments[indices[0]])
        else:
            cluster = [segments[k] for k in indices]
            out.append(_collapse_cluster(cluster))

    return out


def _cluster_centers(values: list[float], tol: float) -> list[float]:
    """1D clustering: greedy by sort order. Returns per-input cluster center."""
    if not values:
        return []
    order = sorted(range(len(values)), key=lambda i: values[i])
    cluster_id_for_index: list[int] = [0] * len(values)
    cluster_members: list[list[int]] = []
    current_cluster: list[int] = []
    current_cluster_start = values[order[0]]

    for k, orig_idx in enumerate(order):
        v = values[orig_idx]
        if not current_cluster or v - current_cluster_start <= tol:
            current_cluster.append(orig_idx)
            if not current_cluster:
                current_cluster_start = v
        else:
            cluster_members.append(current_cluster)
            current_cluster = [orig_idx]
            current_cluster_start = v
        cluster_id_for_index[orig_idx] = len(cluster_members)
    if current_cluster:
        cluster_members.append(current_cluster)

    centers_per_cluster: list[float] = []
    for members in cluster_members:
        centers_per_cluster.append(float(np.median([values[i] for i in members])))

    out = [0.0] * len(values)
    for cluster_idx, members in enumerate(cluster_members):
        c = centers_per_cluster[cluster_idx]
        for m in members:
            out[m] = c
    return out


def _extend_to_perpendicular(
    segments: list[tuple[float, float, float, float]],
    cfg: VectorizeConfig,
) -> list[tuple[float, float, float, float]]:
    """Snap H/V wall endpoints to the centerline of nearby perpendicular walls.

    After axis-alignment, each wall is either horizontal (y1 == y2) or vertical
    (x1 == x2). At a corner, Hough often stops the H wall a few pixels short
    of the V wall's center, and vice-versa, leaving a gap that prevents
    corner merging downstream. This pass extends each endpoint to the
    perpendicular wall's centerline if it is within `perpendicular_snap_px`.
    """
    tol = cfg.perpendicular_snap_px
    align_tol = cfg.axis_align_tol_deg
    horizontals: list[tuple[int, float, float, float]] = []
    verticals: list[tuple[int, float, float, float]] = []

    for idx, seg in enumerate(segments):
        x1, y1, x2, y2 = seg
        a = _segment_angle(seg)
        d_h = min(abs(a - 0), abs(a - 180))
        d_v = abs(a - 90)
        if d_h <= align_tol:
            y_center = (y1 + y2) / 2
            x_lo, x_hi = sorted([x1, x2])
            horizontals.append((idx, y_center, x_lo, x_hi))
        elif d_v <= align_tol:
            x_center = (x1 + x2) / 2
            y_lo, y_hi = sorted([y1, y2])
            verticals.append((idx, x_center, y_lo, y_hi))

    out = list(segments)

    for idx, y_h, x_lo, x_hi in horizontals:
        new_x_lo = x_lo
        new_x_hi = x_hi
        for _, x_v, y_lo_v, y_hi_v in verticals:
            if y_lo_v - tol <= y_h <= y_hi_v + tol:
                if abs(x_v - x_lo) <= tol and (x_v < x_hi or abs(x_v - x_hi) > 1):
                    new_x_lo = min(new_x_lo, x_v)
                if abs(x_v - x_hi) <= tol and (x_v > x_lo or abs(x_v - x_lo) > 1):
                    new_x_hi = max(new_x_hi, x_v)
        out[idx] = (new_x_lo, y_h, new_x_hi, y_h)

    for idx, x_v, y_lo, y_hi in verticals:
        new_y_lo = y_lo
        new_y_hi = y_hi
        for _, y_h, x_lo_h, x_hi_h in horizontals:
            if x_lo_h - tol <= x_v <= x_hi_h + tol:
                if abs(y_h - y_lo) <= tol and (y_h < y_hi or abs(y_h - y_hi) > 1):
                    new_y_lo = min(new_y_lo, y_h)
                if abs(y_h - y_hi) <= tol and (y_h > y_lo or abs(y_h - y_lo) > 1):
                    new_y_hi = max(new_y_hi, y_h)
        out[idx] = (x_v, new_y_lo, x_v, new_y_hi)

    return out


def _axis_align(
    segments: list[tuple[float, float, float, float]],
    cfg: VectorizeConfig,
) -> list[tuple[float, float, float, float]]:
    out: list[tuple] = []
    for seg in segments:
        a = _segment_angle(seg)
        x1, y1, x2, y2 = seg
        d_h = min(abs(a - 0), abs(a - 180))
        d_v = abs(a - 90)
        if d_h <= cfg.axis_align_tol_deg:
            y_avg = (y1 + y2) / 2
            seg = (x1, y_avg, x2, y_avg)
        elif d_v <= cfg.axis_align_tol_deg:
            x_avg = (x1 + x2) / 2
            seg = (x_avg, y1, x_avg, y2)
        out.append(seg)
    return out


def _snap_corners(
    segments: list[tuple[float, float, float, float]],
    cfg: VectorizeConfig,
) -> tuple[dict, list[dict]]:
    endpoints: list[tuple[float, float]] = []
    for seg in segments:
        endpoints.append((seg[0], seg[1]))
        endpoints.append((seg[2], seg[3]))

    parent = list(range(len(endpoints)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    r2 = cfg.snap_corner_radius_px ** 2
    for i in range(len(endpoints)):
        xi, yi = endpoints[i]
        for j in range(i + 1, len(endpoints)):
            xj, yj = endpoints[j]
            if (xi - xj) ** 2 + (yi - yj) ** 2 <= r2:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(len(endpoints)):
        groups.setdefault(find(i), []).append(i)

    group_to_id: dict[int, str] = {}
    corners: dict[str, dict] = {}
    for root, indices in groups.items():
        xs = [endpoints[i][0] for i in indices]
        ys = [endpoints[i][1] for i in indices]
        cid = str(uuid.uuid4())
        group_to_id[root] = cid
        corners[cid] = {"x": float(np.mean(xs)), "y": float(np.mean(ys))}

    walls: list[dict] = []
    seen_pairs: set[frozenset] = set()
    for k, seg in enumerate(segments):
        c1 = group_to_id[find(2 * k)]
        c2 = group_to_id[find(2 * k + 1)]
        if c1 == c2:
            continue
        key = frozenset({c1, c2})
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        walls.append({"corner1": c1, "corner2": c2})

    return corners, walls


def _snap_tjunctions(
    corners: dict,
    walls: list[dict],
    cfg: VectorizeConfig,
) -> tuple[dict, list[dict]]:
    tol = cfg.tjunction_snap_px
    tol2 = tol * tol
    corners = dict(corners)
    walls = list(walls)

    changed = True
    passes = 0
    while changed and passes < 5:
        changed = False
        passes += 1
        new_walls: list[dict] = []
        walls_to_remove: set[int] = set()

        for wi, wall in enumerate(walls):
            if wi in walls_to_remove:
                continue
            c1 = corners[wall["corner1"]]
            c2 = corners[wall["corner2"]]
            wx1, wy1 = c1["x"], c1["y"]
            wx2, wy2 = c2["x"], c2["y"]
            wdx, wdy = wx2 - wx1, wy2 - wy1
            wL2 = wdx * wdx + wdy * wdy
            if wL2 < 1.0:
                continue

            for cid, corner in list(corners.items()):
                if cid == wall["corner1"] or cid == wall["corner2"]:
                    continue
                px, py = corner["x"], corner["y"]
                perp = abs(wdy * px - wdx * py + wx2 * wy1 - wy2 * wx1) / math.sqrt(wL2)
                if perp > tol:
                    continue
                t = ((px - wx1) * wdx + (py - wy1) * wdy) / wL2
                if t <= 0.05 or t >= 0.95:
                    continue
                proj_x = wx1 + t * wdx
                proj_y = wy1 + t * wdy
                if (px - proj_x) ** 2 + (py - proj_y) ** 2 > tol2:
                    continue
                corners[cid] = {"x": proj_x, "y": proj_y}
                walls_to_remove.add(wi)
                new_walls.append({"corner1": wall["corner1"], "corner2": cid})
                new_walls.append({"corner1": cid, "corner2": wall["corner2"]})
                changed = True
                break

        walls = [w for i, w in enumerate(walls) if i not in walls_to_remove] + new_walls

    seen: set[frozenset] = set()
    deduped: list[dict] = []
    for w in walls:
        key = frozenset({w["corner1"], w["corner2"]})
        if key not in seen:
            seen.add(key)
            deduped.append(w)

    return corners, deduped


def _merge_close_corners(
    corners: dict, walls: list[dict], max_dist: float
) -> tuple[dict, list[dict]]:
    """Merge corners within max_dist pixels — closes small wall gaps for room formation."""
    if len(corners) < 2:
        return corners, walls

    cids = list(corners.keys())
    n = len(cids)

    # Build adjacency: corners closer than max_dist
    parent = {cid: cid for cid in cids}

    def find(cid):
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        ci = corners[cids[i]]
        for j in range(i + 1, n):
            cj = corners[cids[j]]
            d = math.hypot(ci["x"] - cj["x"], ci["y"] - cj["y"])
            if d <= max_dist:
                union(cids[i], cids[j])

    # Group by root, compute centroid
    groups: dict[str, list[str]] = {}
    for cid in cids:
        root = find(cid)
        groups.setdefault(root, []).append(cid)

    if len(groups) == len(corners):
        return corners, walls  # nothing to merge

    # Build merge map: each corner → its canonical id
    merge_map: dict[str, str] = {}
    new_corners: dict = {}
    for root, members in groups.items():
        canonical = members[0]  # keep first id
        xs = [corners[m]["x"] for m in members]
        ys = [corners[m]["y"] for m in members]
        new_corners[canonical] = {"x": sum(xs) / len(xs), "y": sum(ys) / len(ys)}
        for m in members:
            merge_map[m] = canonical

    # Update walls
    new_walls = []
    seen = set()
    for w in walls:
        c1 = merge_map.get(w["corner1"], w["corner1"])
        c2 = merge_map.get(w["corner2"], w["corner2"])
        if c1 == c2:
            continue
        key = (min(c1, c2), max(c1, c2))
        if key in seen:
            continue
        seen.add(key)
        new_walls.append({"corner1": c1, "corner2": c2,
                          "frontTexture": w.get("frontTexture"),
                          "backTexture": w.get("backTexture")})

    return new_corners, new_walls


def _prune_noise_components(
    corners: dict,
    walls: list[dict],
) -> tuple[dict, list[dict]]:
    """Drop isolated 2-corner stubs only when the main component is >= 6 corners."""
    if not corners:
        return corners, walls

    adj: dict[str, list[str]] = collections.defaultdict(list)
    for w in walls:
        adj[w["corner1"]].append(w["corner2"])
        adj[w["corner2"]].append(w["corner1"])

    visited: set[str] = set()
    components: list[list[str]] = []
    for start in corners:
        if start in visited:
            continue
        comp: list[str] = []
        queue = [start]
        while queue:
            n = queue.pop()
            if n in visited:
                continue
            visited.add(n)
            comp.append(n)
            queue.extend(adj[n])
        components.append(comp)

    max_size = max(len(c) for c in components)
    if max_size < 6:
        return corners, walls

    keep_ids: set[str] = set()
    for comp in components:
        # Keep the largest component always.
        # Keep secondary components only if they are at least 20% of the
        # main component size — smaller ones are annotation artefacts.
        threshold = max(3, int(max_size * 0.25))
        if len(comp) == max_size or len(comp) >= threshold:
            keep_ids.update(comp)

    new_corners = {cid: v for cid, v in corners.items() if cid in keep_ids}
    new_walls = [
        w for w in walls
        if w["corner1"] in keep_ids and w["corner2"] in keep_ids
    ]
    return new_corners, new_walls


def _bbox(corners: dict) -> list[float]:
    if not corners:
        return [0, 0, 0, 0]
    xs = [c["x"] for c in corners.values()]
    ys = [c["y"] for c in corners.values()]
    return [min(xs), min(ys), max(xs), max(ys)]


# --------------------------------------------------------------------------- #
# Debug overlay
# --------------------------------------------------------------------------- #


def render_overlay(img_bgr: np.ndarray, graph: dict) -> np.ndarray:
    out = img_bgr.copy()
    corners = graph["corners"]
    for wall in graph["walls"]:
        c1 = corners[wall["corner1"]]
        c2 = corners[wall["corner2"]]
        cv2.line(out, (int(c1["x"]), int(c1["y"])), (int(c2["x"]), int(c2["y"])),
                 (0, 0, 255), 2, cv2.LINE_AA)
    for c in corners.values():
        cv2.circle(out, (int(c["x"]), int(c["y"])), 5, (0, 200, 0), -1, cv2.LINE_AA)
    return out
