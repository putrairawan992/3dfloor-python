"""Floorplan AI: convert raster floor plan image to Blueprint3D JSON.

Pipeline stages:
    1. preprocess  - load + binarize the image
    2. wall_detect - produce a wall mask (classical OpenCV, or CubiCasa5K backend)
    3. vectorize   - mask -> graph of corners + wall segments (px coords)
    4. scale       - estimate cm-per-pixel (OCR or manual override)
    5. blueprint3d - graph + scale -> Blueprint3D JSON

Public entry: floorplan_ai.pipeline.convert_image
"""

from .pipeline import convert_image, ConvertResult

__all__ = ["convert_image", "ConvertResult"]
