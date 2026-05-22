#!/usr/bin/env python3
"""Download CubiCasa5K pretrained weights into py-floorplan/models/.

Official link (Google Drive):
  https://drive.google.com/file/d/1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK/view

Usage:
  python scripts/download_cubicasa_weights.py
  python scripts/download_cubicasa_weights.py --output models/model_best_val_loss_var.pkl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "models" / "model_best_val_loss_var.pkl"
GDRIVE_ID = "1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT,
        help="Destination .pkl path",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.output.is_file():
        print(f"[OK] Weights already exist: {args.output}")
        return 0

    print(f"Downloading CubiCasa5K weights to {args.output} ...")
    print("(File ~200MB — may take several minutes)")

    try:
        import gdown

        url = f"https://drive.google.com/uc?id={GDRIVE_ID}"
        gdown.download(url, str(args.output), quiet=False)
    except ImportError:
        print(
            "Install gdown first:\n"
            "  pip install gdown\n"
            "Or download manually from:\n"
            f"  https://drive.google.com/file/d/{GDRIVE_ID}/view\n"
            f"  → save as {args.output}",
            file=sys.stderr,
        )
        return 1

    if not args.output.is_file():
        print("Download failed.", file=sys.stderr)
        return 1

    print(f"[OK] Saved: {args.output} ({args.output.stat().st_size // (1024*1024)} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
