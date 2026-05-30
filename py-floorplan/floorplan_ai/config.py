"""Load floorplan-ai settings from config.yaml + environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def _parse_int_list(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


@dataclass
class CubiCasaConfig:
    repo_path: Path
    weights_path: Path
    arch: str = "hg_furukawa_original"
    n_classes: int = 44
    split: list[int] = field(default_factory=lambda: [21, 12, 11])
    device: str = "cpu"
    use_tta: bool = True
    max_inference_size: int = 1024
    wall_room_class: int = 2
    morphology_close: bool = True
    morphology_kernel: int = 3

    def resolve_paths(self, root: Path | None = None) -> "CubiCasaConfig":
        root = root or _ROOT
        if not self.repo_path.is_absolute():
            self.repo_path = (root / self.repo_path).resolve()
        if not self.weights_path.is_absolute():
            candidate = (root / self.weights_path).resolve()
            if candidate.is_file():
                self.weights_path = candidate
            else:
                alt = (self.repo_path / self.weights_path).resolve()
                if alt.is_file():
                    self.weights_path = alt
                else:
                    self.weights_path = candidate
        return self


@dataclass
class RoomFormerConfig:
    repo_path: Path
    checkpoint_path: Path
    density_size: int = 256
    device: str = "cpu"
    inference_enabled: bool = False
    morphology_close: bool = True
    morphology_kernel: int = 3

    def resolve_paths(self, root: Path | None = None) -> "RoomFormerConfig":
        root = root or _ROOT
        if not self.repo_path.is_absolute():
            self.repo_path = (root / self.repo_path).resolve()
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = (root / self.checkpoint_path).resolve()
        return self


@dataclass
class YoloConfig:
    weights_path: Path
    device: str = "cpu"
    inference_enabled: bool = False
    conf_threshold: float = 0.25
    morphology_close: bool = True
    morphology_kernel: int = 3

    def resolve_paths(self, root: Path | None = None) -> "YoloConfig":
        root = root or _ROOT
        if not self.weights_path.is_absolute():
            self.weights_path = (root / self.weights_path).resolve()
        return self


@dataclass
class AppConfig:
    root: Path
    cubicasa: CubiCasaConfig
    roomformer: RoomFormerConfig
    yolo: YoloConfig

    @classmethod
    def load(cls, config_path: Path | None = None) -> "AppConfig":
        root = _ROOT
        path = config_path or Path(os.environ.get("FLOORPLAN_CONFIG", root / "config.yaml"))
        data: dict[str, Any] = {}
        if path.is_file():
            data = _load_yaml(path)

        cubicasa_raw = {**(data.get("cubicasa") or {})}
        cubicasa_raw = _apply_env_overrides(cubicasa_raw)

        cubicasa = CubiCasaConfig(
            repo_path=Path(cubicasa_raw.get("repo_path", "vendor/CubiCasa5k")),
            weights_path=Path(
                cubicasa_raw.get("weights_path", "models/model_best_val_loss_var.pkl")
            ),
            arch=str(cubicasa_raw.get("arch", "hg_furukawa_original")),
            n_classes=int(cubicasa_raw.get("n_classes", 44)),
            split=list(cubicasa_raw.get("split", [21, 12, 11])),
            device=str(cubicasa_raw.get("device", "cpu")),
            use_tta=bool(cubicasa_raw.get("use_tta", True)),
            max_inference_size=int(cubicasa_raw.get("max_inference_size", 1024)),
            wall_room_class=int(cubicasa_raw.get("wall_room_class", 2)),
            morphology_close=bool(cubicasa_raw.get("morphology_close", True)),
            morphology_kernel=int(cubicasa_raw.get("morphology_kernel", 3)),
        ).resolve_paths(root)

        roomformer_raw = {**(data.get("roomformer") or {})}
        roomformer_raw = _apply_roomformer_env_overrides(roomformer_raw)

        roomformer = RoomFormerConfig(
            repo_path=Path(roomformer_raw.get("repo_path", "vendor/RoomFormer")),
            checkpoint_path=Path(
                roomformer_raw.get(
                    "checkpoint_path", "models/roomformer_structured3d.pth"
                )
            ),
            density_size=int(roomformer_raw.get("density_size", 256)),
            device=str(roomformer_raw.get("device", "cpu")),
            inference_enabled=bool(roomformer_raw.get("inference_enabled", False)),
            morphology_close=bool(roomformer_raw.get("morphology_close", True)),
            morphology_kernel=int(roomformer_raw.get("morphology_kernel", 3)),
        ).resolve_paths(root)

        yolo_raw = {**(data.get("yolo") or {})}
        yolo = YoloConfig(
            weights_path=Path(yolo_raw.get("weights_path", "models/yolo/floorplan_walls.pt")),
            device=str(yolo_raw.get("device", "cpu")),
            inference_enabled=bool(yolo_raw.get("inference_enabled", False)),
            conf_threshold=float(yolo_raw.get("conf_threshold", 0.25)),
            morphology_close=bool(yolo_raw.get("morphology_close", True)),
            morphology_kernel=int(yolo_raw.get("morphology_kernel", 3)),
        ).resolve_paths(root)

        return cls(root=root, cubicasa=cubicasa, roomformer=roomformer, yolo=yolo)


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError:
        return _load_yaml_minimal(path)
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_yaml_minimal(path: Path) -> dict[str, Any]:
    """Tiny YAML subset when PyYAML is not installed."""
    cubicasa: dict[str, Any] = {}
    in_cubicasa = False
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "cubicasa:":
            in_cubicasa = True
            continue
        if in_cubicasa and not line.startswith(" ") and not line.startswith("\t"):
            break
        if in_cubicasa and ":" in stripped:
            key, _, val = stripped.partition(":")
            val = val.strip().strip("'\"")
            if val.startswith("[") and val.endswith("]"):
                cubicasa[key] = [int(x) for x in val[1:-1].split(",") if x.strip()]
            elif val.lower() in ("true", "false"):
                cubicasa[key] = val.lower() == "true"
            elif val.isdigit():
                cubicasa[key] = int(val)
            else:
                cubicasa[key] = val
    return {"cubicasa": cubicasa}


def _apply_env_overrides(cubicasa: dict[str, Any]) -> dict[str, Any]:
    mapping = {
        "FLOORPLAN_CUBICASA_REPO": "repo_path",
        "FLOORPLAN_CUBICASA_WEIGHTS": "weights_path",
        "FLOORPLAN_CUBICASA_ARCH": "arch",
        "FLOORPLAN_CUBICASA_DEVICE": "device",
        "FLOORPLAN_CUBICASA_N_CLASSES": ("n_classes", int),
        "FLOORPLAN_CUBICASA_SPLIT": ("split", _parse_int_list),
        "FLOORPLAN_CUBICASA_USE_TTA": ("use_tta", _parse_bool),
        "FLOORPLAN_CUBICASA_MAX_SIZE": ("max_inference_size", int),
        "FLOORPLAN_CUBICASA_WALL_CLASS": ("wall_room_class", int),
    }
    out = dict(cubicasa)
    for env_key, spec in mapping.items():
        raw = os.environ.get(env_key)
        if raw is None:
            continue
        if isinstance(spec, tuple):
            key, caster = spec
            out[key] = caster(raw)
        else:
            out[spec] = raw
    return out


def _apply_roomformer_env_overrides(roomformer: dict[str, Any]) -> dict[str, Any]:
    mapping = {
        "FLOORPLAN_ROOMFORMER_REPO": "repo_path",
        "FLOORPLAN_ROOMFORMER_CHECKPOINT": "checkpoint_path",
        "FLOORPLAN_ROOMFORMER_DEVICE": "device",
        "FLOORPLAN_ROOMFORMER_DENSITY_SIZE": ("density_size", int),
        "FLOORPLAN_ROOMFORMER_INFERENCE": ("inference_enabled", _parse_bool),
    }
    out = dict(roomformer)
    for env_key, spec in mapping.items():
        raw = os.environ.get(env_key)
        if raw is None:
            continue
        if isinstance(spec, tuple):
            key, caster = spec
            out[key] = caster(raw)
        else:
            out[spec] = raw
    return out


# Module-level singleton (lazy reload via reload_config).
_config: AppConfig | None = None


def get_config() -> AppConfig:
    global _config
    if _config is None:
        _config = AppConfig.load()
    return _config


def reload_config(config_path: Path | None = None) -> AppConfig:
    global _config
    _config = AppConfig.load(config_path)
    return _config
