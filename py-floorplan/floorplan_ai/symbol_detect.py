"""Architectural symbol detection: doors, windows from wall mask.

Door detection:
  - Uses convexity defects on room (hole) contours in the wall mask.
  - Door arcs appear as indentations in room boundaries.
  - Filters by depth, width, depth/width ratio, and arc curvature.

Window detection:
  - Subtracts wall skeleton from mask to isolate thin rectangular marks.
  - Filters by high aspect ratio, proximity to wall skeleton, and
    surrounding white-space density.

Blueprint3D items use numeric item_type:
  1 = FloorItem (furniture), 3 = InWallItem (windows), 7 = InWallFloorItem (doors).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dilate(img: np.ndarray, ks: int = 3) -> np.ndarray:
    k = np.ones((ks, ks), np.uint8)
    return cv2.dilate(img, k)


def _erode(img: np.ndarray, ks: int = 3) -> np.ndarray:
    k = np.ones((ks, ks), np.uint8)
    return cv2.erode(img, k)


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    """Morphological skeleton — safe and fast via distance transform."""
    # Use OpenCV thinning if available, else morphological skeleton
    try:
        from cv2.ximgproc import thinning
        bin_img = (mask > 0).astype(np.uint8) * 255
        return thinning(bin_img)
    except ImportError:
        pass

    # Fallback: morphological skeleton via distance transform
    bin_img = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(bin_img, cv2.DIST_L2, 5)
    # Adaptive threshold on distance to get skeleton
    skel = np.zeros_like(bin_img)
    max_iter = 50
    for i in range(max_iter):
        erode = cv2.erode(bin_img, np.ones((3, 3), np.uint8))
        dilate = cv2.dilate(erode, np.ones((3, 3), np.uint8))
        diff = bin_img - dilate
        skel = np.bitwise_or(skel, diff)
        bin_img = erode.copy()
        if cv2.countNonZero(bin_img) == 0:
            break
    return (skel * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Door detection
# ---------------------------------------------------------------------------

def detect_doors(
    mask: np.ndarray, wall_skeleton: np.ndarray | None = None
) -> list[dict]:
    """Detect door arcs via convexity defects on room (hole) contours.

    Rooms are white holes in the black wall mask.  Convexity defects on
    room contours correspond to door arcs protruding into the room.
    """
    # Find room contours (holes in the wall mask)
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )

    items: list[dict] = []

    for i, (cnt, h) in enumerate(zip(contours, hierarchy[0])):
        parent = h[3]
        # Only process child contours (holes = rooms)
        if parent < 0:
            continue

        area = cv2.contourArea(cnt)
        if area < 500 or area > 1000000:
            continue

        hull = cv2.convexHull(cnt, returnPoints=False)
        if hull is None or len(hull) < 3:
            continue

        defects = cv2.convexityDefects(cnt, hull)
        if defects is None:
            continue

        for j in range(defects.shape[0]):
            s, e, f, d = defects[j, 0]
            depth = d / 256.0

            if depth < 4 or depth > 100:
                continue

            start_pt = tuple(cnt[s][0])
            end_pt = tuple(cnt[e][0])
            far_pt = tuple(cnt[f][0])

            arc_width = math.hypot(
                end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]
            )
            if arc_width < 8 or arc_width > 150:
                continue

            # Depth-to-width ratio: door arc protrusions
            ratio = depth / max(arc_width, 1)
            if ratio < 0.08 or ratio > 1.2:
                continue

            # Verify the defect points form an arc (not straight line)
            line_vec = np.array(
                [end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]],
                dtype=np.float64,
            )
            line_len = np.linalg.norm(line_vec)
            if line_len < 1:
                continue
            line_unit = line_vec / line_len

            far_vec = np.array(
                [far_pt[0] - start_pt[0], far_pt[1] - start_pt[1]],
                dtype=np.float64,
            )
            proj = float(np.dot(far_vec, line_unit))
            proj_pt = (
                start_pt[0] + line_unit[0] * proj,
                start_pt[1] + line_unit[1] * proj,
            )
            dev = math.hypot(far_pt[0] - proj_pt[0], far_pt[1] - proj_pt[1])

            if dev < 3 or dev < depth * 0.25:
                continue

            # Place door at the midpoint of the arc
            mx = (
                start_pt[0] + end_pt[0]
                + (far_pt[0] - proj_pt[0])
            ) / 3 * 1.5
            my = (
                start_pt[1] + end_pt[1]
                + (far_pt[1] - proj_pt[1])
            ) / 3 * 1.5

            items.append({
                "item_name": "Door",
                "item_type": 7,
                "model_url": "/bp3d/models/js/closed-door28x80_baked.js",
                "xpos": round(float(mx), 2),
                "ypos": round(float(my), 2),
                "zpos": 0.0,
                "rotation": 0.0,
                "scale_x": 1.0,
                "scale_y": 1.0,
                "scale_z": 1.0,
                "fixed": False,
            })

    # Deduplicate: merge doors within 30px of each other
    items = _deduplicate_items(items, min_dist=30)

    # Bounds check: remove doors outside the image bounds
    # Also exclude doors near image edges (likely frame/measurement artifacts)
    h, w = mask.shape
    edge_margin = min(w, h) * 0.04
    items = [
        it for it in items
        if edge_margin < it["xpos"] < w - edge_margin
        and edge_margin < it["ypos"] < h - edge_margin
    ]

    return items


def _deduplicate_items(items: list[dict], min_dist: float = 25) -> list[dict]:
    """Merge items that are within min_dist pixels of each other."""
    if len(items) <= 1:
        return items

    kept: list[dict] = []
    used = [False] * len(items)

    for i, a in enumerate(items):
        if used[i]:
            continue
        # Find all items near this one
        cluster = [a]
        used[i] = True
        for j, b in enumerate(items):
            if used[j]:
                continue
            dist = math.hypot(a["xpos"] - b["xpos"], a["ypos"] - b["ypos"])
            if dist < min_dist:
                cluster.append(b)
                used[j] = True
        # Average the cluster
        if len(cluster) == 1:
            kept.append(a)
        else:
            avg_x = sum(c["xpos"] for c in cluster) / len(cluster)
            avg_y = sum(c["ypos"] for c in cluster) / len(cluster)
            avg_sx = sum(c["scale_x"] for c in cluster) / len(cluster)
            avg_sz = sum(c["scale_z"] for c in cluster) / len(cluster)
            merged = dict(cluster[0])
            merged["xpos"] = round(avg_x, 2)
            merged["ypos"] = round(avg_y, 2)
            merged["scale_x"] = round(avg_sx, 2)
            merged["scale_z"] = round(avg_sz, 2)
            kept.append(merged)

    return kept


# ---------------------------------------------------------------------------
# Window detection
# ---------------------------------------------------------------------------

def detect_windows(
    mask: np.ndarray,
    walls: list[dict],
    corners: dict[str, dict],
    wall_skeleton: np.ndarray | None = None,
) -> list[dict]:
    """Detect windows as thin rectangular marks along walls.

    Windows are thin black rectangles (high aspect ratio) attached to
    or very near wall segments.  We find them by:
      1. Subtracting the wall skeleton from the mask.
      2. Finding remaining contours with high aspect ratio (≥3:1).
      3. Verifying they are near the wall skeleton.
    """
    if wall_skeleton is None:
        wall_skeleton = _skeletonize(mask)

    skel_dilated = _dilate(wall_skeleton, ks=2)
    remaining = cv2.subtract(mask, skel_dilated)
    remaining = cv2.medianBlur(remaining, 3)

    contours, _ = cv2.findContours(
        remaining, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    wall_skel_bin = (wall_skeleton > 0).astype(np.uint8)
    h, w = mask.shape
    items: list[dict] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 30 or area > 2000:
            continue

        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect = max(cw, ch) / max(min(cw, ch), 1)

        # Windows are thin and long
        if aspect < 2.5:
            continue
        if cw < 6 or ch < 6:
            continue

        # Near wall skeleton?
        cnt_mask = np.zeros_like(wall_skel_bin)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, 2)
        cnt_d = cv2.dilate(cnt_mask, np.ones((4, 4), np.uint8))
        near_wall = cv2.countNonZero(cnt_d & wall_skel_bin)
        if near_wall < 5:
            continue

        # Should be mostly surrounded by white space (inside room), not
        # inside a thick wall blob
        roi_x1 = max(0, x - 4)
        roi_y1 = max(0, y - 4)
        roi_x2 = min(w, x + cw + 5)
        roi_y2 = min(h, y + ch + 5)
        roi = mask[roi_y1:roi_y2, roi_x1:roi_x2]
        dark_pct = np.count_nonzero(roi > 0) / max(roi.size, 1)

        # Window surrounded mostly by white (background), not dense wall
        if dark_pct > 0.6:
            continue

        items.append({
            "item_name": "Window",
            "item_type": 3,
            "model_url": "/bp3d/models/js/whitewindow.js",
            "xpos": round(float(x + cw / 2), 2),
            "ypos": round(float(y + ch / 2), 2),
            "zpos": 50.0,
            "rotation": 0.0,
            "scale_x": 1.0,
            "scale_y": 1.0,
            "scale_z": 1.0,
            "fixed": False,
        })

    # Deduplicate windows that are very close
    items = _deduplicate_items(items, min_dist=20)

    # Remove windows near image edges (frame/measurement artifacts)
    h, w = mask.shape
    edge_margin = min(w, h) * 0.04
    items = [
        it for it in items
        if edge_margin < it["xpos"] < w - edge_margin
        and edge_margin < it["ypos"] < h - edge_margin
    ]

    return items


# ---------------------------------------------------------------------------
# Furniture detection
# ---------------------------------------------------------------------------

# Available 3D model URLs (must exist in bp3d/models/js/)
_FURNITURE_MODELS = {
    "circle": "/bp3d/models/js/ik-ekero-orange_baked.js",     # round: toilet bowl, sink
    "rectangle": "/bp3d/models/js/cb-scholartable_baked.js",  # elongated: bathtub, counter
    "compact": "/bp3d/models/js/DWR_MATERA_DRESSER2.js",      # square: cabinet, dresser
}


def _is_text_like(
    labels: np.ndarray,
    stats: np.ndarray,
    comp_idx: int,
    max_neighbors: int = 3,
) -> bool:
    """Check if a component is likely a text character.

    Text characters appear in horizontal lines: multiple similar-sized
    components with similar y-position and close x-spacing.
    """
    x, y, bw, bh = (
        stats[comp_idx, 0],
        stats[comp_idx, 1],
        stats[comp_idx, 2],
        stats[comp_idx, 3],
    )
    area = stats[comp_idx, cv2.CC_STAT_AREA]

    # Find nearby components with similar height and y-position
    neighbors = 0
    for j in range(1, len(stats)):
        if j == comp_idx:
            continue
        xj, yj, bwj, bhj = stats[j, 0], stats[j, 1], stats[j, 2], stats[j, 3]
        areaj = stats[j, cv2.CC_STAT_AREA]

        # Similar height (±40%) and y-position (±50% of height)
        if abs(yj - y) > bh * 0.6:
            continue
        if abs(bhj - bh) > bh * 0.5:
            continue
        if abs(areaj - area) > area * 0.5:
            continue

        # Close horizontally (within 3x width)
        dist_x = abs(xj - x)
        if dist_x < max(bw, bwj) * 3 and dist_x > 1:
            neighbors += 1

    return neighbors >= max_neighbors


def detect_furniture(
    mask: np.ndarray,
    wall_skeleton: np.ndarray | None = None,
) -> list[dict]:
    """Detect furniture symbols inside rooms.

    Strategy: find white room interiors (holes in the mask), then look
    for isolated dark shapes inside each room that are:
      - Not wall-connected (checked via eroded room mask)
      - Moderate area (100–5000 px²)
      - High solidity (filled shape, not outline)
      - Not part of a text line (nearby similar-sized components)
    """
    h, w = mask.shape
    if wall_skeleton is None:
        wall_skeleton = _skeletonize(mask)

    # Find room contours (white holes in the dark wall mask)
    white_mask = cv2.bitwise_not(mask)
    cnts_room, hierarchy = cv2.findContours(
        white_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    items: list[dict] = []

    for i, (cnt, hh) in enumerate(zip(cnts_room, hierarchy[0])):
        parent = hh[3]
        if parent < 0:
            continue  # not a hole = not a room

        room_area = cv2.contourArea(cnt)
        if room_area < 500 or room_area > 500000:
            continue

        # Create room mask
        room_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(room_mask, [cnt], -1, 255, -1)

        # Eroded room mask — interior away from walls
        room_eroded = cv2.erode(room_mask, np.ones((5, 5), np.uint8))
        if cv2.countNonZero(room_eroded) < 100:
            continue  # room too small after erosion

        # Dark objects inside the FULL room (includes wall-adjacent objects)
        dark_in_room = cv2.bitwise_and(mask, room_mask)

        num, labels, stats, _ = cv2.connectedComponentsWithStats(
            dark_in_room, connectivity=8
        )

        for j in range(1, num):
            obj_area = float(stats[j, cv2.CC_STAT_AREA])
            if obj_area < 120 or obj_area > 5000:
                continue

            ox = int(stats[j, 0])
            oy = int(stats[j, 1])
            obw = int(stats[j, 2])
            obh = int(stats[j, 3])

            aspect = max(obw, obh) / max(min(obw, obh), 1)
            if aspect > 5.0:
                continue

            # Object mask
            obj_mask = np.zeros((h, w), dtype=np.uint8)
            obj_mask[labels == j] = 255

            # Must be MOSTLY inside the room interior (eroded), not on walls.
            # Wall-connected objects have most pixels near the room boundary.
            obj_in_eroded = cv2.countNonZero(
                cv2.bitwise_and(obj_mask, room_eroded)
            )
            if obj_in_eroded < obj_area * 0.25:
                continue  # mostly on wall, not furniture

            # Solidity
            cnts_obj, _ = cv2.findContours(
                obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not cnts_obj:
                continue
            hull = cv2.convexHull(cnts_obj[0])
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0:
                continue
            solidity = obj_area / hull_area
            if solidity < 0.35:
                continue

            # Exclude text-like patterns (check within this room only)
            if _is_text_like(labels, stats, j, max_neighbors=2):
                continue

            # Skip items in very large "rooms" (likely the plan outline,
            # legend area, or title block, not an actual room)
            if room_area > 100000:
                continue

            # Skip items near the very top of the image (title/legend)
            if oy < h * 0.12:
                continue

            # Circularity
            peri = cv2.arcLength(cnts_obj[0], True)
            circularity = 0.0
            if peri > 0:
                circularity = 4 * math.pi * obj_area / (peri * peri)

            # Classify shape
            if circularity > 0.55:
                shape = "circle"
            elif aspect > 2.0:
                shape = "rectangle"
            else:
                shape = "compact"

            model_url = _FURNITURE_MODELS.get(
                shape, _FURNITURE_MODELS["compact"]
            )

            items.append({
                "item_name": "Furniture",
                "item_type": 1,
                "model_url": model_url,
                "xpos": round(float(ox + obw / 2), 2),
                "ypos": round(float(oy + obh / 2), 2),
                "zpos": 0.0,
                "rotation": 0.0,
                "scale_x": 1.0,
                "scale_y": 1.0,
                "scale_z": 1.0,
                "fixed": False,
            })

    return items


# ---------------------------------------------------------------------------
# Unified API
# ---------------------------------------------------------------------------

def detect_all_items(
    mask: np.ndarray,
    corners: dict[str, dict],
    walls: list[dict],
    cm_per_pixel: float = 1.0,
) -> list[dict]:
    """Detect doors and windows with orientation. Scale to world units."""
    wall_skeleton = _skeletonize(mask)
    items: list[dict] = []

    # Detect doors
    doors = detect_doors(mask, wall_skeleton)
    for d in doors:
        d["xpos"] = round(d["xpos"] * cm_per_pixel, 2)
        d["ypos"] = round(d["ypos"] * cm_per_pixel, 2)
        # Door: perpendicular to nearest wall (+90 deg)
        orient = _get_orientation(d["xpos"] / cm_per_pixel,
                                  d["ypos"] / cm_per_pixel, walls, corners)
        d["rotation"] = round(orient + 90, 2)
        d["type"] = "door"
    items.extend(doors)

    # Detect windows
    windows = detect_windows(mask, walls, corners, wall_skeleton)
    for w_ in windows:
        w_["xpos"] = round(w_["xpos"] * cm_per_pixel, 2)
        w_["ypos"] = round(w_["ypos"] * cm_per_pixel, 2)
        # Window: parallel to wall
        orient = _get_orientation(w_["xpos"] / cm_per_pixel,
                                  w_["ypos"] / cm_per_pixel, walls, corners)
        w_["rotation"] = round(orient, 2)
        w_["type"] = "window"
    items.extend(windows)

    # Furniture detection — enabled for Phase 3
    furniture = detect_furniture(mask, wall_skeleton)
    for f in furniture:
        f["xpos"] = round(f["xpos"] * cm_per_pixel, 2)
        f["ypos"] = round(f["ypos"] * cm_per_pixel, 2)
        f["type"] = "furniture"
    items.extend(furniture)

    return items


def _get_orientation(
    px: float, py: float,
    walls: list[dict], corners: dict[str, dict],
) -> float:
    """Calculate orientation (degrees) based on nearest wall segment.

    For doors: perpendicular to wall (wall_angle + 90°)
    For windows: parallel to wall (wall_angle)
    """
    if not walls:
        return 0.0

    # Find nearest wall
    best_dist = float("inf")
    best_angle = 0.0
    for w in walls:
        c1 = corners.get(w.get("corner1", ""), {})
        c2 = corners.get(w.get("corner2", ""), {})
        if not c1 or not c2:
            continue
        x1, y1 = c1.get("x", 0), c1.get("y", 0)
        x2, y2 = c2.get("x", 0), c2.get("y", 0)

        # Distance from point to line segment
        dx, dy = x2 - x1, y2 - y1
        seg_len2 = dx * dx + dy * dy
        if seg_len2 < 1:
            continue
        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / seg_len2))
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        dist = math.hypot(px - proj_x, py - proj_y)

        if dist < best_dist:
            best_dist = dist
            best_angle = math.degrees(math.atan2(dy, dx))

    return round(best_angle, 2)
