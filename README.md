# FloorPlan → 3D

Convert floor plan images into **interactive 3D web viewer** with wall detection, door/window placement, and drag-and-drop furniture editing.

Powered by **py-floorplan** (Python/FastAPI) with multiple AI backends + **Three.js** 3D client.

---

## Quick Start

```powershell
cd py-floorplan
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy config.example.yaml config.yaml
python -m uvicorn server:app --host 127.0.0.1 --port 8007
```

Open: **http://127.0.0.1:8007/static/client3d.html**

---

## Features

### 🏗️ Wall Detection (Phase 1)
- **Classical** — pixel-direct for clean B&W floor plans (13 walls, fastest)
- **Reconstruct (Centerline)** — skeleton → centerline → junction detection (28 walls, CAD-like)
- **CubiCasa5K** — neural segmentation for colored plans (87 walls)

### 🚪 Door & Window Detection (Phase 2)
- Convexity defect detection for doors (4+ doors with orientation)
- Thin rectangle detection for windows (2+ windows with wall-parallel rotation)

### 🪑 Furniture & Symbols (Phase 3)
- Toilet, sink, shower, bathtub detection from room interiors
- YOLOv8 symbol detection (8 classes: door, window, toilet, sink, etc.)

### ✏️ Interior Editing (Phase 4)
- **Click-to-place** furniture palette (chair, table, sofa, bed, toilet, sink, shower, plant)
- **Delete mode** — click to remove
- **Rotate 90°** — R key or button
- Auto-rotate camera, orbit controls, view presets

---

## Backends

| Backend | Walls | Doors | Windows | Best For |
|---------|-------|-------|---------|----------|
| **Classical** | 13 | 4 | 2 | Clean B&W plans |
| **Reconstruct** | 28 + 9 junctions | — | — | Geometric accuracy |
| **CubiCasa5K** | 87 | — | — | Colored/photo plans |
| **YOLOv11** | auto-fallback | — | — | Photos (auto-fb to Classical) |

---

## Project Structure

```
blueprint3d/
├── py-floorplan/
│   ├── floorplan_ai/          # Core: pipeline, detection, reconstruction
│   │   ├── pipeline.py        # End-to-end orchestrator
│   │   ├── pixel_to_json.py   # B&W → Blueprint3D (wall merging + doors)
│   │   ├── wall_reconstruction.py  # Centerline + junction engine
│   │   ├── symbol_detect.py   # Door, window, furniture detection
│   │   ├── wall_detect_yolo.py        # YOLOv11 wall detection
│   │   ├── wall_detect_yolo_symbols.py # YOLOv8 symbol detection
│   │   ├── wall_detect_cubicasa.py    # CubiCasa5K segmentation
│   │   └── bbox_to_blueprint3d.py     # BBox → wall graph converter
│   ├── static/
│   │   └── client3d.html      # 3D viewer + furniture editor
│   ├── server.py              # FastAPI (port 8007)
│   ├── convert.py             # CLI converter
│   └── config.yaml             # Local config
├── laravel-app/               # PHP web layer (optional)
└── README.md
```

---

## API

### `POST /convert`
| Field | Type | Description |
|-------|------|-------------|
| `image` | file | PNG/JPG floor plan |
| `backend` | string | `classical`, `reconstruct`, `cubicasa`, `yolo` |
| `scale_mode` | string | `fallback` (default) |

### `GET /health`
Returns backend availability status.

---

## Setup Options

### Optional: CubiCasa5K
```powershell
pip install -r requirements-cubicasa.txt
git clone https://github.com/CubiCasa/CubiCasa5k vendor/CubiCasa5k
python scripts/download_cubicasa_weights.py
```

### Optional: YOLO Training
```powershell
pip install ultralytics
python scripts/augment_yolo.py      # Balance H/V data
python scripts/train_yolo.py --epochs 50
```

