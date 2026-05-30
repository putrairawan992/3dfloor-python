"""Convert B&W pixel mask directly to Blueprint3D JSON.

Filters: text, symbols, furniture icons, door arcs removed. Only wall-like
(elongated) components kept.
"""

from __future__ import annotations

import math
import uuid
from pathlib import Path

import cv2
import numpy as np

from . import symbol_detect


def _filter_non_walls(mask: np.ndarray) -> np.ndarray:
    """Keep wall-like components: any connected dark region ≥10px in one dimension.
    
    Less aggressive than before — preserves wall junctions (L/T shapes)
    that would be filtered out by strict elongation checks.
    """
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        # Keep anything with significant size in at least one dimension
        if max(w, h) >= 8 and area >= 10:
            out[labels == i] = 255
    return out


def pixel_mask_to_blueprint3d(
    image_path: str | Path,
    cm_per_pixel: float | None = None,
    wall_threshold: int = 128,
    min_wall_px: int = 15,
) -> dict:
    """Convert a B&W floor plan image directly to Blueprint3D JSON.

    Args:
        image_path: Path to B&W PNG floor plan.
        cm_per_pixel: Scale (None = fallback: assume 6m longest wall).
        wall_threshold: Pixels darker than this are walls.
        min_wall_px: Minimum wall segment length in pixels.

    Returns:
        Blueprint3D-compatible JSON document.
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")

    h, w = img.shape[:2]

    # Black pixels = walls
    _, mask = cv2.threshold(img, wall_threshold, 255, cv2.THRESH_BINARY_INV)

    # Minimal border cleanup: only 1% strip to remove edge artifacts.
    bm_h = max(2, int(h * 0.05))
    bm_w = max(2, int(w * 0.05))
    mask[:bm_h, :] = 0
    mask[-bm_h:, :] = 0
    mask[:, :bm_w] = 0
    mask[:, -bm_w:] = 0

    # Remove frame lines, measurement lines, and exterior artifacts.
    # Uses building interior detection to define the building footprint.
    mask = _keep_main_cluster(mask)

    # Save copy for symbol detection BEFORE wall-only filtering
    mask_for_symbols = mask.copy()

    # Remove non-wall components: text, symbols, furniture, door arcs
    mask = _filter_non_walls(mask)

    # Find wall contours
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_TC89_L1)

    # Convert contours to wall segments
    corners: dict[str, dict] = {}
    walls: list[dict] = []
    corner_idx: dict[tuple[int, int], str] = {}

    def get_corner(x: float, y: float) -> str:
        # Snap to grid (3px bucket) + check neighbors for proximity
        gx, gy = round(x / 3) * 3, round(y / 3) * 3
        key = (int(gx), int(gy))
        if key in corner_idx:
            return corner_idx[key]
        # Check adjacent grid cells
        for dx in (-3, 0, 3):
            for dy in (-3, 0, 3):
                nk = (int(gx + dx), int(gy + dy))
                if nk in corner_idx:
                    c = corners[corner_idx[nk]]
                    if abs(c["x"] - x) < 8 and abs(c["y"] - y) < 8:
                        return corner_idx[nk]
        cid = uuid.uuid4().hex[:8]
        corner_idx[key] = cid
        corners[cid] = {"x": float(x), "y": float(y)}
        return cid

    for cnt in contours:
        if len(cnt) < 2:
            continue
        # Adaptive epsilon: 1% of perimeter, min 5px for cleaner walls
        peri = cv2.arcLength(cnt, False)
        epsilon = max(5.0, peri * 0.01)
        approx = cv2.approxPolyDP(cnt, epsilon, closed=False)
        pts = approx.reshape(-1, 2)

        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            seg_len = math.hypot(x2 - x1, y2 - y1)
            if seg_len >= min_wall_px:
                c1 = get_corner(float(x1), float(y1))
                c2 = get_corner(float(x2), float(y2))
                if c1 != c2:
                    walls.append({"corner1": c1, "corner2": c2})

    if not corners:
        return _empty_bp3d()

    # Remove measurement lines: very long isolated segments near edges.
    # Real walls connect to other walls; measurement lines are alone.
    walls = _remove_measurement_lines(walls, corners, w, h)

    # Merge collinear adjacent wall segments into longer walls.
    # This reduces fragmentation: 31 segments → ~15-20 longer walls.
    walls, corners = _merge_collinear_walls(walls, corners)

    # Clean up: remove walls referencing missing corners
    walls = [w for w in walls if w["corner1"] in corners and w["corner2"] in corners and w["corner1"] != w["corner2"]]

    # Detect doors: significant gaps between collinear merged walls.
    # Doors are inserted as items with type "door".
    door_items = _detect_doors_from_gaps(walls, corners)

    # Scale: pixels → cm
    x_vals = [c["x"] for c in corners.values()]
    y_vals = [c["y"] for c in corners.values()]

    if cm_per_pixel is None:
        # Fallback: longest wall ≈ 6m
        longest = 0.0
        for w in walls:
            c1 = corners[w["corner1"]]
            c2 = corners[w["corner2"]]
            L = math.hypot(c2["x"] - c1["x"], c2["y"] - c1["y"])
            longest = max(longest, L)
        cm_per_pixel = 600.0 / max(longest, 1)

    cx = (min(x_vals) + max(x_vals)) / 2
    cy = (min(y_vals) + max(y_vals)) / 2

    out_corners = {}
    for cid, pt in corners.items():
        out_corners[cid] = {
            "x": round((pt["x"] - cx) * cm_per_pixel, 2),
            "y": round((pt["y"] - cy) * cm_per_pixel, 2),
        }

    # Walls reference corner pairs only — textures from wallTextures array
    out_walls = []
    for w in walls:
        out_walls.append({
            "corner1": w["corner1"],
            "corner2": w["corner2"],
        })

    # Detect symbols: doors, windows (use pre-filter mask for better detection)
    items = symbol_detect.detect_all_items(mask_for_symbols, corners, walls, cm_per_pixel)

    # Merge detected door items from gaps with symbol-detected items
    for di in door_items:
        # Avoid duplicates near existing detected doors
        is_dup = False
        for it in items:
            if it.get("type") == "door" or it.get("item_name") == "Door":
                dist = math.hypot(di["xpos"] - it["xpos"], di["ypos"] - it["ypos"])
                if dist < 30:
                    is_dup = True
                    break
        if not is_dup:
            items.append(di)

    # Center items to match wall coordinate system
    for it in items:
        it["xpos"] = round(it["xpos"] - cx * cm_per_pixel, 2)
        it["ypos"] = round(it["ypos"] - cy * cm_per_pixel, 2)

    return {
        "floorplan": {
            "corners": out_corners,
            "walls": out_walls,
            "wallTextures": [
                {"url": "wallmap_yellow.png", "stretch": True, "scale": 0},
                {"url": "wallmap.png", "stretch": True, "scale": 0},
                {"url": "walllightmap.png", "stretch": True, "scale": 0},
                {"url": "light_brick.jpg", "stretch": True, "scale": 0},
                {"url": "marbletiles.jpg", "stretch": True, "scale": 0},
            ],
            "floorTextures": {
                "default": {"url": "hardwood.png", "scale": 100},
            },
            "newFloorTextures": {},
        },
        "items": items,
    }


def _remove_measurement_lines(
    walls: list[dict], corners: dict[str, dict], img_w: int, img_h: int
) -> list[dict]:
    """Remove long isolated segments (measurement lines, borders).

    Measurement lines are long, near the image edge, and have few
    connections to other walls. Real walls form a connected network.
    """
    if len(walls) < 3:
        return walls

    # Count connections per corner
    conn_count: dict[str, int] = {}
    for w in walls:
        conn_count[w["corner1"]] = conn_count.get(w["corner1"], 0) + 1
        conn_count[w["corner2"]] = conn_count.get(w["corner2"], 0) + 1

    # Filter: keep walls where both corners connect to ≥2 other walls
    # (real wall junctions), OR the wall is not near the image edge.
    edge_margin = min(img_w, img_h) * 0.08
    out = []
    for w in walls:
        c1 = corners.get(w["corner1"])
        c2 = corners.get(w["corner2"])
        if c1 is None or c2 is None:
            continue
        near_edge = (
            c1["x"] < edge_margin or c1["x"] > img_w - edge_margin or
            c1["y"] < edge_margin or c1["y"] > img_h - edge_margin or
            c2["x"] < edge_margin or c2["x"] > img_w - edge_margin or
            c2["y"] < edge_margin or c2["y"] > img_h - edge_margin
        )
        well_connected = (
            conn_count.get(w["corner1"], 0) >= 2 and
            conn_count.get(w["corner2"], 0) >= 2
        )
        # Keep if: well-connected (junction) OR not near edge
        if well_connected or not near_edge:
            out.append(w)

    return out if out else walls  # don't remove everything


def _keep_main_cluster(mask: np.ndarray) -> np.ndarray:
    """Keep only wall pixels inside the building footprint. Remove frame
    lines, measurement lines, and other exterior artifacts.

    Strategy:
      1. Invert the mask: white = background/rooms, black = walls.
      2. Find the largest white component that is NOT the full-image
         background. This is the building interior (all rooms + hallways).
      3. Use the interior's bounding box, expanded by 6%, as the building
         footprint. Anything outside is frame/ruler/measurement.
      4. Also merge in smaller white areas (rooms) within the footprint
         to capture all interior walls.
    """
    h, w = mask.shape
    white_mask = cv2.bitwise_not(mask)

    num_w, labels_w, stats_w, _ = cv2.connectedComponentsWithStats(
        white_mask, connectivity=4
    )
    if num_w <= 2:
        return mask

    # Find white components, sorted by area (largest first)
    white_areas = [
        (stats_w[i, cv2.CC_STAT_AREA], i) for i in range(1, num_w)
    ]
    white_areas.sort(reverse=True)

    # The largest is the full-image background (outside the floor plan).
    # The second-largest is the building interior.
    if len(white_areas) < 2:
        return mask

    building_interior_id = white_areas[1][1]
    ix, iy, ibw, ibh = (
        int(stats_w[building_interior_id, 0]),
        int(stats_w[building_interior_id, 1]),
        int(stats_w[building_interior_id, 2]),
        int(stats_w[building_interior_id, 3]),
    )

    # Build a mask of all significant white spaces (rooms) that are
    # inside or near the building interior. This captures walls between
    # rooms that might be in separate white components.
    combined_white = np.zeros_like(mask)
    for area, idx in white_areas[1:]:  # skip full-image background
        if area < 2000:  # skip tiny gaps
            break
        cx = stats_w[idx, 0] + stats_w[idx, 2] / 2
        cy = stats_w[idx, 1] + stats_w[idx, 3] / 2
        # Include if center is within or near the building interior
        margin = max(ibw, ibh) * 0.15
        if (ix - margin <= cx <= ix + ibw + margin and
            iy - margin <= cy <= iy + ibh + margin):
            combined_white[labels_w == idx] = 255

    # Expand the combined white area to capture the building's outer walls.
    # Wall thickness is typically 4-8px; use a generous dilation.
    kernel = np.ones((15, 15), np.uint8)
    interior_dilated = cv2.dilate(combined_white, kernel)

    # Keep only wall pixels that fall inside the dilated interior
    out = cv2.bitwise_and(mask, interior_dilated)

    return out


def _remove_frame_contour(mask: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Remove frame lines: edge-hugging, long+thin, AND isolated."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    edge_margin = max(3, int(min(img_w, img_h) * 0.03))

    # First pass: build adjacency graph between components
    # Two components are connected if their bounding boxes touch or overlap
    adj = {i: set() for i in range(1, num)}
    for i in range(1, num):
        xi, yi, wi, hi = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
        for j in range(i + 1, num):
            xj, yj, wj, hj = stats[j, 0], stats[j, 1], stats[j, 2], stats[j, 3]
            # Check overlap with padding
            pad = 5
            if (xi - pad < xj + wj + pad and xi + wi + pad > xj - pad and
                yi - pad < yj + hj + pad and yi + hi + pad > yj - pad):
                adj[i].add(j)
                adj[j].add(i)

    # Second pass: remove edge-hugging components with few connections
    for i in range(1, num):
        x, y, bw, bh = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
        touches_edge = (y <= edge_margin or y + bh >= img_h - edge_margin or
                        x <= edge_margin or x + bw >= img_w - edge_margin)
        is_long_thin = max(bw, bh) > min(img_w, img_h) * 0.4 and (bw < 6 or bh < 6)
        is_isolated = len(adj[i]) <= 1
        if touches_edge and is_long_thin and is_isolated:
            mask[labels == i] = 0

    return mask


def _empty_bp3d() -> dict:
    return {
        "floorplan": {
            "corners": {}, "walls": [],
            "wallTextures": [], "floorTextures": {},
            "newFloorTextures": {},
        },
        "items": [],
    }


def _merge_collinear_walls(
    walls: list[dict], corners: dict[str, dict],
    angle_tol_deg: float = 5.0, gap_tol_px: float = 25.0,
    snap_dist_px: float = 8.0,
) -> tuple[list[dict], dict[str, dict]]:
    """Merge adjacent collinear wall segments into longer walls.

    Uses proximity-based matching: corners within snap_dist_px are
    considered the same point. Walls sharing a corner and pointing
    in the same direction are merged.
    """
    if len(walls) <= 1:
        return walls, corners

    # Build corner index for proximity lookup
    corner_list = [(cid, c) for cid, c in corners.items()]

    def find_nearby(cid: str, exclude: set[str]) -> set[str]:
        """Find corners within snap_dist_px of cid."""
        c = corners.get(cid)
        if c is None:
            return set()
        nearby = set()
        for ocid, oc in corner_list:
            if ocid == cid or ocid in exclude:
                continue
            if math.hypot(c["x"] - oc["x"], c["y"] - oc["y"]) < snap_dist_px:
                nearby.add(ocid)
        return nearby

    def wall_angle(w: dict) -> float:
        c1 = corners.get(w["corner1"])
        c2 = corners.get(w["corner2"])
        if c1 is None or c2 is None:
            return 0.0
        return math.atan2(c2["y"] - c1["y"], c2["x"] - c1["x"])

    def angle_diff(a1: float, a2: float) -> float:
        d = abs(a1 - a2) % math.pi
        return min(d, math.pi - d)

    merged = list(walls)
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                wi, wj = merged[i], merged[j]
                if wi is None or wj is None:
                    continue
                # Check if any corner of wi is near any corner of wj
                shared_i = shared_j = None
                for ci in (wi["corner1"], wi["corner2"]):
                    nearby = find_nearby(ci, set())
                    for cj in (wj["corner1"], wj["corner2"]):
                        if cj in nearby or cj == ci:
                            shared_i, shared_j = ci, cj
                            break
                    if shared_i:
                        break
                if shared_i is None:
                    continue
                # Check collinearity
                a1 = wall_angle(wi)
                a2 = wall_angle(wj)
                if angle_diff(a1, a2) > math.radians(angle_tol_deg):
                    continue
                # Merge: keep shared_i, get non-shared endpoints
                c1 = wi["corner1"] if wi["corner1"] != shared_i else wi["corner2"]
                c2 = wj["corner1"] if wj["corner1"] != shared_j else wj["corner2"]
                if c1 == c2:
                    continue
                # Update: redirect shared_j references to shared_i
                shared_pos = corners.get(shared_i, {})
                shared_j_pos = corners.get(shared_j, {})
                if shared_pos and shared_j_pos:
                    corners[shared_i] = {
                        "x": (shared_pos["x"] + shared_j_pos["x"]) / 2,
                        "y": (shared_pos["y"] + shared_j_pos["y"]) / 2,
                    }
                # Remove shared_j corner
                corners.pop(shared_j, None)
                # Update all wall references from shared_j to shared_i
                for wk in merged:
                    if wk is None:
                        continue
                    if wk["corner1"] == shared_j:
                        wk["corner1"] = shared_i
                    if wk["corner2"] == shared_j:
                        wk["corner2"] = shared_i
                # Don't remove shared_j yet — other walls may reference it.
                # Cleanup happens after the merge loop.
                # Create merged wall using shared_i
                merged[i] = {"corner1": c1, "corner2": c2}
                merged[j] = None
                changed = True
                break
            if changed:
                break
        merged = [w for w in merged if w is not None]

    # Remove orphaned corners (not referenced by any wall)
    referenced = set()
    for w in merged:
        referenced.add(w["corner1"])
        referenced.add(w["corner2"])
    corners = {cid: c for cid, c in corners.items() if cid in referenced}
    return merged, corners


def _detect_doors_from_gaps(
    walls: list[dict], corners: dict[str, dict],
    min_door_px: float = 18.0, max_door_px: float = 55.0,
    angle_tol_deg: float = 8.0,
) -> list[dict]:
    """Detect doors as gaps between collinear, non-adjacent wall segments.

    Two walls that are nearly collinear, roughly aligned, and have a gap
    between their endpoints in the 18-55px range → likely a doorway.
    """
    items: list[dict] = []
    if len(walls) < 2:
        return items

    def wall_angle(w: dict) -> float:
        c1 = corners[w["corner1"]]
        c2 = corners[w["corner2"]]
        return math.atan2(c2["y"] - c1["y"], c2["x"] - c1["x"])

    def angle_diff(a1: float, a2: float) -> float:
        d = abs(a1 - a2) % math.pi
        return min(d, math.pi - d)

    for i in range(len(walls)):
        for j in range(i + 1, len(walls)):
            wi, wj = walls[i], walls[j]
            a1 = wall_angle(wi)
            a2 = wall_angle(wj)
            if angle_diff(a1, a2) > math.radians(angle_tol_deg):
                continue

            # Check gaps between endpoint pairs
            for ci in (wi["corner1"], wi["corner2"]):
                for cj in (wj["corner1"], wj["corner2"]):
                    pi = corners[ci]
                    pj = corners[cj]
                    gap = math.hypot(pi["x"] - pj["x"], pi["y"] - pj["y"])
                    if min_door_px <= gap <= max_door_px:
                        door_x = (pi["x"] + pj["x"]) / 2
                        door_y = (pi["y"] + pj["y"]) / 2
                        items.append({
                            "item_name": "Door",
                            "item_type": "door",
                            "type": "door",
                            "xpos": door_x,
                            "ypos": door_y,
                            "rotation": math.degrees(a1),
                            "scale": 1.0,
                        })
    return items
