"""Generate wall overlay for accuracy check."""
from floorplan_ai.pipeline import convert_image
import cv2

for img_name in ["simple-stylish.png", "sample-image.png"]:
    img = cv2.imread(f"samples/{img_name}")
    if img is None:
        print(f"Cannot read {img_name}")
        continue
    r = convert_image(f"samples/{img_name}", backend="classical")
    fp = r.blueprint3d_json["floorplan"]
    walls = fp["walls"]
    corners = fp["corners"]
    h, w = img.shape[:2]
    overlay = img.copy()
    for wl in walls:
        c1 = corners.get(wl["corner1"], {})
        c2 = corners.get(wl["corner2"], {})
        if c1 and c2:
            pt1 = (int(c1["x"]), int(c1["y"]))
            pt2 = (int(c2["x"]), int(c2["y"]))
            cv2.line(overlay, pt1, pt2, (0, 255, 0), 2)
    out_path = f"output/{img_name.replace('.png','')}_overlay.png"
    cv2.imwrite(out_path, overlay)
    print(f"{img_name}: {len(walls)} walls → {out_path}")
