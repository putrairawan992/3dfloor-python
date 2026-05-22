"""Convert pixel-coord graph + scale into Blueprint3D JSON.

Output schema (matches furnishup/blueprint3d's `model.loadSerialized` input):

    {
      "floorplan": {
        "corners":         { "<id>": {"x": cm, "y": cm}, ... },
        "walls":           [ {"corner1", "corner2", "frontTexture", "backTexture"}, ... ],
        "wallTextures":    [],
        "floorTextures":   {},
        "newFloorTextures": {}
      },
      "items": []
    }

Notes:
    * Blueprint3D uses centimeters internally.
    * The Blueprint3D 2D editor uses screen coordinates (Y grows downward),
      so we keep the image Y axis as-is. The top of the original floor plan
      stays at the top of the editor; the bottom stays at the bottom.
"""

from __future__ import annotations

from typing import Any

DEFAULT_WALL_TEXTURE = {
    "url": "rooms/textures/wallmap.png",
    "stretch": True,
    "scale": 0,
}


def graph_to_blueprint3d(
    graph: dict,
    cm_per_pixel: float,
    center_origin: bool = True,
    flip_y: bool = False,
    front_texture: dict | None = None,
    back_texture: dict | None = None,
) -> dict[str, Any]:
    """Build the Blueprint3D JSON document.

    Args:
        graph: output of vectorize.mask_to_graph (pixel coords).
        cm_per_pixel: scale factor.
        center_origin: shift so the plan is centered around (0,0).
        flip_y: invert the Y axis (default False - the Blueprint3D editor uses
                screen coordinates so the original image orientation is kept).
        front_texture / back_texture: wall textures to apply.
    """
    front = front_texture or DEFAULT_WALL_TEXTURE
    back = back_texture or DEFAULT_WALL_TEXTURE

    corners_px = graph.get("corners", {})
    walls_in = graph.get("walls", [])

    if not corners_px:
        return _empty_doc()

    xs = [c["x"] for c in corners_px.values()]
    ys = [c["y"] for c in corners_px.values()]
    if center_origin:
        cx = (min(xs) + max(xs)) / 2
        cy = (min(ys) + max(ys)) / 2
    else:
        cx = cy = 0.0

    out_corners: dict[str, dict] = {}
    for cid, p in corners_px.items():
        x_cm = (p["x"] - cx) * cm_per_pixel
        y_cm = (p["y"] - cy) * cm_per_pixel
        if flip_y:
            y_cm = -y_cm
        out_corners[cid] = {"x": round(x_cm, 2), "y": round(y_cm, 2)}

    out_walls = []
    for w in walls_in:
        out_walls.append(
            {
                "corner1": w["corner1"],
                "corner2": w["corner2"],
                "frontTexture": front,
                "backTexture": back,
            }
        )

    return {
        "floorplan": {
            "corners": out_corners,
            "walls": out_walls,
            "wallTextures": [],
            "floorTextures": {},
            "newFloorTextures": {},
        },
        "items": [],
    }


def _empty_doc() -> dict[str, Any]:
    return {
        "floorplan": {
            "corners": {},
            "walls": [],
            "wallTextures": [],
            "floorTextures": {},
            "newFloorTextures": {},
        },
        "items": [],
    }
