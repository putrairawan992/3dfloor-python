"""Backend names and aliases for the conversion pipeline."""

from __future__ import annotations

BACKENDS: frozenset[str] = frozenset({"classical", "reconstruct", "deepseek"})

_ALIASES: dict[str, str] = {
    "pixel": "classical",
    "centerline": "reconstruct",
    "reconstruction": "reconstruct",
    "ai": "deepseek",
    "deep-seek": "deepseek",
}


def normalize_backend(name: str) -> str:
    """Normalize backend name to canonical form."""
    name = name.lower().strip()
    if name in BACKENDS:
        return name
    if name in _ALIASES:
        return _ALIASES[name]
    raise ValueError(
        f"Unknown backend: {name!r}. Available: {sorted(BACKENDS)}"
    )


def describe_backend(name: str) -> str:
    """Human-readable backend description."""
    descriptions = {
        "classical": "Pixel-direct wall detection",
        "reconstruct": "Centerline + junction reconstruction",
    }
    return descriptions.get(normalize_backend(name), "Unknown")
