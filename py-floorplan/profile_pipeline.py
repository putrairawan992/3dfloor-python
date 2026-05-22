"""Quick per-step timing of the conversion pipeline."""
import time
import cv2
import numpy as np

IMG = (
    "C:/Users/putra.irawan/Documents/trae_code/blueprint3d/"
    "laravel-app/storage/sources/2327451c-7979-412d-a056-8d1c4d653cec.jpg"
)

def t(label, fn):
    t0 = time.perf_counter()
    result = fn()
    ms = (time.perf_counter() - t0) * 1000
    print(f"  {label:<40s} {ms:7.1f} ms")
    return result

print("=== Pipeline timing ===")

img   = t("load_image",          lambda: cv2.imread(IMG))
gray  = t("to_gray",             lambda: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

from floorplan_ai.preprocess import binarize_walls, extract_thick_walls
raw   = t("binarize_walls",      lambda: binarize_walls(gray))
mask, th = t("extract_thick_walls", lambda: extract_thick_walls(gray)) or (None, None)

# Re-run to get the tuple properly
mask, th = extract_thick_walls(gray)

from floorplan_ai import wall_detect_classical
mask2, info = t("detect_walls",  lambda: wall_detect_classical.detect_walls(img))

from skimage.morphology import skeletonize
skel1 = t("skeletonize(mask)",   lambda: skeletonize((mask2>0).astype(np.uint8)).astype(np.uint8)*255)

# Simulate the crop for second pass
import math
from floorplan_ai import vectorize
cfg = vectorize.VectorizeConfig()
h, w = mask2.shape[:2]
scale = max(math.hypot(w,h)/1000.0, 1.0)
lines = cv2.HoughLinesP(skel1, 1, np.pi/360, threshold=cfg.hough_threshold,
                         minLineLength=cfg.hough_min_line_length,
                         maxLineGap=int(cfg.hough_max_line_gap*scale))
segs = [tuple(l[0]) for l in lines] if lines is not None else []
if segs:
    xs = [c for s in segs for c in (s[0],s[2])]
    ys = [c for s in segs for c in (s[1],s[3])]
    pad = 20*scale
    bx1=max(0,int(min(xs)-pad)); by1=max(0,int(min(ys)-pad))
    bx2=min(w,int(max(xs)+pad)); by2=min(h,int(max(ys)+pad))
    raw_crop = raw[by1:by2, bx1:bx2]
    skel2 = t("skeletonize(raw_crop)", lambda: skeletonize((raw_crop>0).astype(np.uint8)).astype(np.uint8)*255)
    print(f"    crop size: {raw_crop.shape[1]}x{raw_crop.shape[0]}  "
          f"pixels: {np.count_nonzero(raw_crop)}")

from floorplan_ai.pipeline import convert_image
t0 = time.perf_counter()
r = convert_image(IMG)
total = (time.perf_counter()-t0)*1000
print(f"\n  {'TOTAL convert_image':<40s} {total:7.1f} ms")
print(f"  corners={len(r.blueprint3d_json['floorplan']['corners'])} "
      f"walls={len(r.blueprint3d_json['floorplan']['walls'])}")
