"""Backend names and aliases for the conversion pipeline."""

from __future__ import annotations

BACKENDS: frozenset[str] = frozenset({"classical", "cubicasa", "roomformer"})

_ALIASES: dict[str, str] = {
    "cubicasa5k": "cubicasa",
    "cubi-casa": "cubicasa",
    "structuredformer": "roomformer",
    "structured-former": "roomformer",
    "structured_former": "roomformer",
    "room-former": "roomformer",
}


def normalize_backend(name: str) -> str:
    """Map UI/CLI names to canonical backend ids."""
    key = name.lower().strip().replace("_", "-")
    if key in _ALIASES:
        key = _ALIASES[key]
    if key not in BACKENDS:
        raise ValueError(
            f"Unknown backend {name!r}. Choose one of: {', '.join(sorted(BACKENDS))}"
        )
    return key


def backend_labels() -> dict[str, str]:
    return {
        "classical": "Classical OpenCV",
        "cubicasa": "CubiCasa5K",
        "roomformer": "StructuredFormer / RoomFormer",
    }
