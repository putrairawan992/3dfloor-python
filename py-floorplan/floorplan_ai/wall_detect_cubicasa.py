"""CubiCasa5K wall detection backend.

Requires:
  - vendor/CubiCasa5k (or path in config.yaml)
  - model weights at config cubicasa.weights_path
  - pip install -r requirements-cubicasa.txt

Config: py-floorplan/config.yaml (see config.example.yaml)
Env overrides: FLOORPLAN_CUBICASA_* (see floorplan_ai/config.py)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import CubiCasaConfig, get_config

_MODEL = None
_DEVICE = None


class CubiCasaNotInstalled(RuntimeError):
    """Missing repo, weights, or PyTorch."""


class CubiCasaConfigError(RuntimeError):
    """Invalid configuration paths."""


def is_available() -> bool:
    """True when repo, weights, and torch are all present."""
    try:
        cfg = get_config().cubicasa
        _check_paths(cfg)
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def availability_status() -> dict[str, Any]:
    """Diagnostic dict for /health and debugging."""
    cfg = get_config().cubicasa
    status: dict[str, Any] = {
        "repo_path": str(cfg.repo_path),
        "repo_exists": cfg.repo_path.is_dir(),
        "weights_path": str(cfg.weights_path),
        "weights_exists": cfg.weights_path.is_file(),
        "device": cfg.device,
        "use_tta": cfg.use_tta,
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
    """Run CubiCasa5K room segmentation and return a binary wall mask (0/255)."""
    cfg = get_config().cubicasa
    _check_paths(cfg)

    import torch
    import torch.nn.functional as F
    from floortrans.loaders.augmentations import RotateNTurns
    from floortrans.models import get_model
    from floortrans import post_prosessing

    model = _get_model(cfg)
    device = _DEVICE

    orig_h, orig_w = img_bgr.shape[:2]
    tensor, infer_h, infer_w = _preprocess_bgr(img_bgr, cfg)

    with torch.no_grad():
        if cfg.use_tta:
            rot = RotateNTurns()
            rotations = [(0, 0), (1, -1), (2, 2), (-1, 1)]
            preds = []
            for forward, back in rotations:
                rot_img = rot(tensor.to(device), "tensor", forward)
                pred = model(rot_img)
                pred = rot(pred, "tensor", back)
                pred = rot(pred, "points", back)
                pred = F.interpolate(
                    pred,
                    size=(infer_h, infer_w),
                    mode="bilinear",
                    align_corners=True,
                )
                preds.append(pred[0])
            prediction = torch.mean(torch.stack(preds, dim=0), dim=0, keepdim=True)
        else:
            prediction = model(tensor.to(device))

    _, rooms, _icons = post_prosessing.split_prediction(
        prediction.cpu(),
        (infer_h, infer_w),
        cfg.split,
    )
    rooms_seg = np.argmax(rooms, axis=0).astype(np.uint8)
    wall_mask = (rooms_seg == cfg.wall_room_class).astype(np.uint8) * 255

    if cfg.morphology_close and cfg.morphology_kernel > 1:
        k = cfg.morphology_kernel
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        wall_mask = cv2.morphologyEx(wall_mask, cv2.MORPH_CLOSE, kernel)

    if (infer_h, infer_w) != (orig_h, orig_w):
        wall_mask = cv2.resize(
            wall_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        )

    debug = {
        "backend": "cubicasa",
        "device": str(device),
        "use_tta": cfg.use_tta,
        "inference_size": [infer_w, infer_h],
        "original_size": [orig_w, orig_h],
        "wall_room_class": cfg.wall_room_class,
        "weights": str(cfg.weights_path),
    }
    return wall_mask, debug


def _check_paths(cfg: CubiCasaConfig) -> None:
    if not cfg.repo_path.is_dir():
        raise CubiCasaConfigError(
            f"CubiCasa repo not found: {cfg.repo_path}. "
            "Clone https://github.com/CubiCasa/CubiCasa5k or set cubicasa.repo_path in config.yaml"
        )
    if not cfg.weights_path.is_file():
        raise CubiCasaNotInstalled(
            f"Weights not found: {cfg.weights_path}. "
            "Run: python scripts/download_cubicasa_weights.py"
        )
    floortrans = cfg.repo_path / "floortrans"
    if not floortrans.is_dir():
        raise CubiCasaConfigError(f"Invalid CubiCasa repo (no floortrans/): {cfg.repo_path}")


def _ensure_import_path(repo_path: Path) -> None:
    repo = str(repo_path.resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)


def _get_model(cfg: CubiCasaConfig):
    global _MODEL, _DEVICE
    if _MODEL is not None:
        return _MODEL

    import torch
    from floortrans.models import get_model

    _ensure_import_path(cfg.repo_path)

    device_str = cfg.device
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        device_str = "cpu"
    _DEVICE = torch.device(device_str)

    model = get_model(cfg.arch, 51)
    model.conv4_ = torch.nn.Conv2d(256, cfg.n_classes, bias=True, kernel_size=1)
    model.upsample = torch.nn.ConvTranspose2d(
        cfg.n_classes, cfg.n_classes, kernel_size=4, stride=4
    )

    checkpoint = torch.load(
        str(cfg.weights_path),
        map_location=_DEVICE,
        weights_only=False,
    )
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    model.to(_DEVICE)
    model.eval()
    _MODEL = model
    return _MODEL


def _preprocess_bgr(
    img_bgr: np.ndarray, cfg: CubiCasaConfig
) -> tuple[Any, int, int]:
    """BGR image -> normalized CHW tensor; returns (tensor, h, w) used for inference."""
    import torch

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    if cfg.max_inference_size and max(h, w) > cfg.max_inference_size:
        scale = cfg.max_inference_size / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = new_h, new_w

    chw = np.moveaxis(rgb.astype(np.float32), -1, 0)
    chw = 2.0 * (chw / 255.0) - 1.0
    tensor = torch.from_numpy(chw).unsqueeze(0)
    return tensor, h, w


def reset_model_cache() -> None:
    """Drop cached model (e.g. after config reload)."""
    global _MODEL, _DEVICE
    _MODEL = None
    _DEVICE = None
