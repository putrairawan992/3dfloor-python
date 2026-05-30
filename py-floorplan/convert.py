"""CLI: convert a floor plan image to Blueprint3D JSON.

Examples:

    # Fastest path (classical + fallback scale guess):
    python convert.py samples/sample-image.png -o output/plan.json --debug output/

    # Manual scale:
    python convert.py samples/sample-image.png -o output/plan.json --cm-per-pixel 0.85

    # Two-point calibration (image-pixel coords + real distance in cm):
    python convert.py samples/sample-image.png -o output/plan.json \
        --calib 120 200 540 200 --calib-cm 400

    # OCR auto + fallback (requires easyocr installed):
    python convert.py samples/sample-image.png -o output/plan.json --scale ocr
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from floorplan_ai import convert_image


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", help="Path to input floor plan image")
    p.add_argument("-o", "--output", default="plan.json", help="Output JSON path")
    p.add_argument(
        "--backend",
        choices=["classical", "cubicasa", "roomformer", "structuredformer", "yolo", "maskrcnn"],
        default="classical",
        help="Wall detection backend (structuredformer = roomformer; maskrcnn = Mask R-CNN)",
    )
    p.add_argument(
        "--scale",
        choices=["manual", "points", "ocr", "fallback"],
        default="fallback",
        help="Scale calibration mode",
    )
    p.add_argument("--cm-per-pixel", type=float, default=None, help="For --scale manual")
    p.add_argument(
        "--calib",
        nargs=4,
        type=float,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="For --scale points: two pixel coords",
    )
    p.add_argument("--calib-cm", type=float, help="Real-world distance in cm for --calib")
    p.add_argument("--debug", help="Directory for debug artifacts (mask, overlay, graph)")
    args = p.parse_args()

    calib_points = None
    if args.calib:
        calib_points = ((args.calib[0], args.calib[1]), (args.calib[2], args.calib[3]))

    result = convert_image(
        image_path=args.image,
        backend=args.backend,
        scale_mode=args.scale,
        cm_per_pixel=args.cm_per_pixel,
        calibration_points=calib_points,
        calibration_real_cm=args.calib_cm,
        debug_dir=args.debug,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result.blueprint3d_json, indent=2))

    fp = result.blueprint3d_json["floorplan"]
    print(f"[OK] Backend       : {result.backend}")
    if result.debug.get("detection", {}).get("auto_fallback"):
        print(f"[WARN] {result.debug['detection'].get('auto_fallback_reason', 'Auto-fallback to classical')}")
    print(f"[OK] Scale method  : {result.scale_method}  (cm/px = {result.cm_per_pixel:.4f})")
    print(f"[OK] Corners       : {len(fp['corners'])}")
    print(f"[OK] Walls         : {len(fp['walls'])}")
    print(f"[OK] Output JSON   : {out_path}")
    if args.debug:
        print(f"[OK] Debug artifacts -> {args.debug}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
