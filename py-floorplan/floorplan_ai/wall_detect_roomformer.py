"""RoomFormer (Structured3D) backend — polygon floorplan from density maps.

Designed for top-down density maps (typically from 3D scans). For 2D
architectural drawings we synthesize a pseudo-density map from the image,
then run RoomFormer when the vendor repo + checkpoint are configured.

Requires:
  - vendor/RoomFormer (clone https://github.com/ywyue/RoomFormer)
  - checkpoint from the authors (Structured3D pretrained)
  - pip install -r requirements-roomformer.txt

Config: py-floorplan/config.yaml (roomformer section)
Env: FLOORPLAN_ROOMFORMER_*
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import RoomFormerConfig, get_config

_MODEL = None
_DEVICE = None


class RoomFormerNotInstalled(RuntimeError):
    """Missing repo, checkpoint, PyTorch, or inference not wired yet."""


class RoomFormerConfigError(RuntimeError):
    """Invalid configuration paths."""


def is_available() -> bool:
    try:
        cfg = get_config().roomformer
        _check_paths(cfg)
        import torch  # noqa: F401
        return cfg.inference_enabled
    except Exception:
        return False


def availability_status() -> dict[str, Any]:
    cfg = get_config().roomformer
    status: dict[str, Any] = {
        "repo_path": str(cfg.repo_path),
        "repo_exists": cfg.repo_path.is_dir(),
        "checkpoint_path": str(cfg.checkpoint_path),
        "checkpoint_exists": cfg.checkpoint_path.is_file(),
        "density_size": cfg.density_size,
        "device": cfg.device,
        "inference_enabled": cfg.inference_enabled,
        "note": (
            "RoomFormer expects density maps from 3D scans; 2D drawings use a "
            "synthetic density fallback. Set inference_enabled: true after installing "
            "vendor/RoomFormer and weights."
        ),
    }
    try:
        import torch

        status["torch_version"] = torch.__version__
        status["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        status["torch_version"] = None
        status["cuda_available"] = False
    status["ready"] = is_available()
    return status


def detect_walls(img_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Run RoomFormer and return a binary wall mask (0/255) for vectorize."""
    cfg = get_config().roomformer
    _check_paths(cfg)

    if not cfg.inference_enabled:
        raise RoomFormerNotInstalled(
            "RoomFormer inference is disabled in config (roomformer.inference_enabled: false). "
            "Clone vendor/RoomFormer, download a Structured3D checkpoint, set "
            "roomformer.checkpoint_path, then set inference_enabled: true."
        )

    density = image_to_density(img_bgr, size=cfg.density_size)
    polys_norm = _run_inference(density, cfg)
    mask = polygons_to_wall_mask(polys_norm, img_bgr.shape[:2], cfg.density_size)

    debug = {
        "backend": "roomformer",
        "density_size": cfg.density_size,
        "num_polygons": len(polys_norm),
        "checkpoint": str(cfg.checkpoint_path),
        "device": str(_DEVICE),
        "synthetic_density": True,
    }
    return mask, debug


def image_to_density(img_bgr: np.ndarray, *, size: int = 256) -> np.ndarray:
    """Approximate a RoomFormer-style density map from a 2D floor plan image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Emphasize strokes (walls) similar to projected point density.
    edges = cv2.Canny(bw, 50, 150)
    combined = cv2.max(bw, edges)
    density = cv2.resize(combined, (size, size), interpolation=cv2.INTER_AREA)
    return density.astype(np.uint8)


def polygons_to_wall_mask(
    polygons_norm: list[np.ndarray],
    orig_size: tuple[int, int],
    density_size: int,
) -> np.ndarray:
    """Draw normalized [0,1] room polygons as wall lines on full-resolution mask."""
    orig_h, orig_w = orig_size
    mask = np.zeros((density_size, density_size), dtype=np.uint8)
    for poly in polygons_norm:
        if poly is None or len(poly) < 3:
            continue
        pts = np.asarray(poly, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 2:
            continue
        px = np.clip(pts[:, 0] * (density_size - 1), 0, density_size - 1)
        py = np.clip(pts[:, 1] * (density_size - 1), 0, density_size - 1)
        int_pts = np.stack([px, py], axis=1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [int_pts], isClosed=True, color=255, thickness=2)
    if (orig_h, orig_w) != (density_size, density_size):
        mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return mask


def _check_paths(cfg: RoomFormerConfig) -> None:
    if not cfg.repo_path.is_dir():
        raise RoomFormerConfigError(
            f"RoomFormer repo not found: {cfg.repo_path}. "
            "Clone https://github.com/ywyue/RoomFormer into vendor/RoomFormer "
            "or set roomformer.repo_path in config.yaml"
        )
    if not cfg.checkpoint_path.is_file():
        raise RoomFormerNotInstalled(
            f"Checkpoint not found: {cfg.checkpoint_path}. "
            "Download Structured3D pretrained weights from the RoomFormer README."
        )


def _ensure_import_path(repo_path: Path) -> None:
    repo = str(repo_path.resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)


def _run_inference(density_u8: np.ndarray, cfg: RoomFormerConfig) -> list[np.ndarray]:
    """Run RoomFormer model; returns list of (N,2) polygons in normalized coords."""
    global _MODEL, _DEVICE

    import torch

    _ensure_import_path(cfg.repo_path)

    if _MODEL is None:
        device_str = cfg.device
        if device_str.startswith("cuda") and not torch.cuda.is_available():
            device_str = "cpu"
        _DEVICE = torch.device(device_str)
        _MODEL = _load_roomformer_model(cfg, _DEVICE)

    # Full eval loop depends on RoomFormer dataset loaders / deformable attention.
    # Until vendored, fail with an actionable message.
    raise RoomFormerNotInstalled(
        "RoomFormer repo and checkpoint are present, but automatic inference from "
        "this service is not bundled yet. Enable after installing RoomFormer deps "
        "(requirements-roomformer.txt) and wiring models/ in vendor/RoomFormer. "
        "Use backend=cubicasa or classical for 2D drawings in the meantime."
    )


def _load_roomformer_model(cfg: RoomFormerConfig, device: Any) -> Any:
    """Placeholder for torch.load + model build from vendor/RoomFormer."""
    torch.load(str(cfg.checkpoint_path), map_location=device, weights_only=False)
    return object()


def reset_model_cache() -> None:
    global _MODEL, _DEVICE
    _MODEL = None
    _DEVICE = None
