# Floor Plan → Blueprint3D (Wall Conversion Prototype)

Convert raster floor plan images into **Blueprint3D-compatible JSON** (`corners` + `walls` in centimeters). This phase is **walls only** — furniture, doors, and items are out of scope until wall quality is stable.

**Output format** matches [Blueprint3D](https://github.com/furnishup/blueprint3d) `model.loadSerialized(...)`. Rooms are inferred automatically from the wall graph in the viewer.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Project Structure](#project-structure)
3. [Prerequisites](#prerequisites)
4. [Setup](#setup)
5. [Running Locally](#running-locally)
6. [Web Demo Workflow](#web-demo-workflow)
7. [CLI Conversion](#cli-conversion)
8. [Detection Backends](#detection-backends)
9. [Scale Calibration](#scale-calibration)
10. [Configuration](#configuration)
11. [FastAPI API](#fastapi-api)
12. [Laravel Integration](#laravel-integration)
13. [Troubleshooting](#troubleshooting)
14. [Limitations & Next Steps](#limitations--next-steps)

---

## Architecture

```text
┌─────────────┐     upload      ┌──────────────────┐    HTTP POST     ┌─────────────────────┐
│   Browser   │ ──────────────► │  PHP demo /      │ ───────────────► │  Python FastAPI     │
│             │                 │  Laravel         │   /convert       │  (py-floorplan)     │
└─────────────┘                 └────────┬─────────┘                  └──────────┬──────────┘
       ▲                                 │                                        │
       │                                 │ store                                  │ pipeline
       │                                 ▼                                        ▼
       │                        sources/{id}.png                          mask → graph → JSON
       │                        plans/{id}.json                                      │
       └──────────────── viewer /viewer/{id} ◄────────────────────────────────────┘
                    Blueprint3D.js (2D edit + 3D view)
```

| Layer | Role |
|-------|------|
| **Python** | Preprocess image → wall detection → vectorize → scale (cm) → Blueprint3D JSON |
| **PHP / Laravel** | Upload UI, call Python, persist source + JSON, serve viewer |
| **Blueprint3D** | Load JSON, render 2D floor planner + 3D walls |

**Default ports (local):**

| Service | URL |
|---------|-----|
| Python FastAPI | `http://127.0.0.1:8007` |
| PHP standalone demo | `http://127.0.0.1:8001` |

---

## Project Structure

```text
blueprint3d/
│
├── py-floorplan/                    # Python conversion service
│   ├── floorplan_ai/                # Core library
│   │   ├── __init__.py
│   │   ├── backends.py            # Backend names & aliases (structuredformer → roomformer)
│   │   ├── pipeline.py            # End-to-end orchestrator
│   │   ├── preprocess.py          # Load image, binarize, anchor/connectivity filters
│   │   ├── wall_detect_classical.py
│   │   ├── wall_detect_cubicasa.py
│   │   ├── wall_detect_roomformer.py
│   │   ├── vectorize.py           # Wall mask → corner/wall graph (pixels)
│   │   ├── scale.py               # fallback | manual | points | OCR
│   │   ├── blueprint3d_format.py  # Graph → Blueprint3D JSON (cm)
│   │   └── config.py              # config.yaml + env overrides
│   │
│   ├── convert.py                   # CLI entry point
│   ├── server.py                    # FastAPI app (GET /health, POST /convert)
│   ├── config.yaml                  # Local config (gitignored; copy from example)
│   ├── config.example.yaml
│   ├── requirements.txt             # Core (OpenCV, FastAPI, …)
│   ├── requirements-ocr.txt         # Optional EasyOCR
│   ├── requirements-cubicasa.txt  # Optional PyTorch + CubiCasa
│   ├── requirements-roomformer.txt  # Optional RoomFormer
│   │
│   ├── scripts/
│   │   └── download_cubicasa_weights.py
│   ├── models/                      # Place downloaded .pkl / .pth weights here
│   ├── vendor/                      # Cloned third-party repos (CubiCasa5k, RoomFormer)
│   ├── samples/                     # Test floor plan images
│   └── output/                      # CLI debug artifacts (local runs)
│
├── laravel-app/                     # Web layer
│   ├── public/
│   │   ├── index.php                # Standalone router (no Composer)
│   │   ├── router.php               # PHP built-in server router (static assets)
│   │   └── bp3d/                    # Blueprint3D JS/CSS/textures (copied from viewer)
│   ├── views/
│   │   ├── upload.html              # Upload form + backend selector
│   │   └── viewer.html              # Side-by-side source + 2D/3D viewer
│   ├── storage/
│   │   ├── sources/{uuid}.{ext}     # Uploaded originals
│   │   └── plans/{uuid}.json        # Generated Blueprint3D JSON + .meta.json
│   └── templates/                   # Laravel-ready files (see templates/README.md)
│       ├── app/                     # Controller, Job, Model, FloorPlanAi service
│       ├── config/floorplan.php
│       ├── database/migrations/
│       ├── resources/views/floorplan/
│       └── routes/web.php
│
└── viewer/
    └── blueprint3d/                 # Upstream Blueprint3D source + example build
        ├── src/                       # TypeScript sources
        └── example/                   # Prebuilt example (js, css, rooms, models)
```

### Pipeline stages (Python)

```text
image (PNG/JPG)
  → preprocess.load_image
  → wall_detect_* .detect_walls        → binary mask
  → vectorize.mask_to_graph            → { corners, walls } in pixels
  → scale.*                            → cm_per_pixel
  → blueprint3d_format.graph_to_*      → { floorplan: { corners, walls, items: [] } }
```

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|--------|
| **Python** | 3.10+ | Virtualenv under `py-floorplan/.venv` |
| **PHP** | 8.1+ | Built-in server for demo; Laravel 10+ for full app |
| **Git** | any | Clone vendor repos for ML backends |
| **GPU** | optional | Speeds up CubiCasa / RoomFormer; classical runs on CPU |

**Windows (PowerShell)** commands are used below. On Linux/macOS, replace `.venv\Scripts\python.exe` with `.venv/bin/python` and path separators accordingly.

---

## Setup

### 1. Clone and enter the repository

```powershell
cd C:\path\to\blueprint3d
```

### 2. Python environment (required)

```powershell
cd py-floorplan

# Create virtualenv (once)
python -m venv .venv

# Activate (each new terminal)
.\.venv\Scripts\Activate.ps1

# Core dependencies
pip install -r requirements.txt
```

### 3. Configuration file

```powershell
copy config.example.yaml config.yaml
```

Edit `config.yaml` if you use CubiCasa or RoomFormer (paths, device, weights). Environment variables override YAML (see [Configuration](#configuration)).

### 4. Blueprint3D assets for the PHP demo (once)

If `laravel-app/public/bp3d/` is missing or outdated, copy from the viewer example:

```powershell
cd ..\laravel-app\public
# Example (adjust if you maintain bp3d manually):
# xcopy /E /I ..\..\viewer\blueprint3d\example\js bp3d\js
# xcopy /E /I ..\..\viewer\blueprint3d\example\css bp3d\css
# xcopy /E /I ..\..\viewer\blueprint3d\example\rooms bp3d\rooms
```

The repo may already include `public/bp3d/` — only recopy after upgrading `viewer/blueprint3d`.

### 5. Storage directories (PHP demo)

Created automatically on first upload; you can pre-create:

```powershell
mkdir ..\laravel-app\storage\sources, ..\laravel-app\storage\plans -Force
```

### 6. Optional backends

| Backend | Extra install | See section |
|---------|---------------|-------------|
| Classical | none (included) | [Classical](#classical-opencv-default) |
| CubiCasa5K | `requirements-cubicasa.txt` + weights | [CubiCasa5K](#cubicasa5k-backend) |
| RoomFormer | `requirements-roomformer.txt` + vendor clone | [RoomFormer](#structuredformer--roomformer-backend) |
| OCR scale | `requirements-ocr.txt` | [Scale](#scale-calibration) |

---

## Running Locally

You need **two terminals**: Python API first, then PHP demo.

### Terminal 1 — Python FastAPI

```powershell
cd py-floorplan
.\.venv\Scripts\Activate.ps1
python -m uvicorn server:app --host 127.0.0.1 --port 8007 --reload
```

Verify:

```powershell
curl http://127.0.0.1:8007/health
```

Example response fields:

```json
{
  "status": "ok",
  "backends": {
    "classical": { "ready": true },
    "cubicasa": { "ready": false, ... },
    "roomformer": { "ready": false, ... }
  }
}
```

### Terminal 2 — PHP standalone demo

```powershell
cd laravel-app\public
php -S 127.0.0.1:8001 router.php
```

> Use `router.php` so static files under `/bp3d/` are served efficiently.

### Open the app

| Page | URL |
|------|-----|
| Upload | http://127.0.0.1:8001/ |
| Viewer | http://127.0.0.1:8001/viewer/{plan-id} (redirect after upload) |
| Plan JSON | http://127.0.0.1:8001/plan/{plan-id} |

**PHP → Python URL** is set in `laravel-app/public/index.php`:

```php
const PY_SERVICE_URL = 'http://127.0.0.1:8007';
```

Change this if your FastAPI port differs.

---

## Web Demo Workflow

1. Start Python (`8007`) and PHP (`8001`) as above.
2. Open http://127.0.0.1:8001/
3. Choose **Backend**:
   - **Classical OpenCV** — default, no extra setup
   - **CubiCasa5K** — needs weights (`/health` → `cubicasa.ready: true`)
   - **StructuredFormer / RoomFormer** — needs vendor + checkpoint (usually 503 until configured)
4. Choose **Scale mode** (see [Scale Calibration](#scale-calibration)).
5. Upload the **original floor plan image** (not a screenshot of the viewer).
6. After conversion, you are redirected to the viewer:
   - Left: source image
   - Right: 3D view (toggle **2D Edit** for floor planner)

---

## CLI Conversion

Run without the web UI — best for tuning quality and inspecting debug images.

```powershell
cd py-floorplan
.\.venv\Scripts\Activate.ps1

python convert.py path\to\floorplan.png ^
  -o output\plan.json ^
  --backend classical ^
  --scale fallback ^
  --debug output\debug-run
```

### Debug artifacts (`--debug <dir>`)

| File | Meaning |
|------|---------|
| `01_mask.png` | Detected wall pixels |
| `02_overlay.png` | Wall graph drawn on source — **validate this first** |
| `03_graph_px.json` | Pixel-space corners and walls |
| `04_blueprint3d.json` | Final Blueprint3D document |

If `02_overlay.png` is wrong, fix detection/vectorization before checking the 3D viewer.

### Important input rule

Use the **original architectural drawing** (PNG/JPG export). Do **not** upload screenshots of the web UI — buttons, labels, and 3D renders can be detected as false walls.

---

## Detection Backends

| UI / API value | Canonical | Status |
|----------------|-----------|--------|
| `classical` | `classical` | Ready out of the box |
| `cubicasa` | `cubicasa` | Needs weights + PyTorch |
| `structuredformer` | `roomformer` | Alias; needs vendor + checkpoint |

CLI also accepts `roomformer` and `structuredformer`.

### Classical OpenCV (default)

Fast, CPU-only. Good for prototyping on 2D technical drawings.

```powershell
python convert.py samples\your-plan.png -o output\plan.json --backend classical --debug output\classical
```

Steps (summary): binarize → structural ROI → wall blobs/lines → Hough → merge/snap → JSON.

### CubiCasa5K backend

Neural segmentation for floor-plan-style images.

```powershell
# 1. Optional deps
pip install -r requirements-cubicasa.txt

# 2. Clone upstream (if not in vendor/)
git clone https://github.com/CubiCasa/CubiCasa5k vendor/CubiCasa5k

# 3. Download weights
python scripts\download_cubicasa_weights.py

# 4. config.yaml — ensure weights_path points to:
#    models/model_best_val_loss_var.pkl

python convert.py floorplan.png -o output\plan-cubicasa.json --backend cubicasa --debug output\cubicasa
```

Check: `curl http://127.0.0.1:8007/health` → `backends.cubicasa.ready: true`.

### StructuredFormer / RoomFormer backend

[RoomFormer](https://github.com/ywyue/RoomFormer) (CVPR 2023) — trained on **density maps from 3D scans** (Structured3D). The service exposes it for future use; 2D drawings use a synthetic density fallback when inference is enabled.

```powershell
git clone https://github.com/ywyue/RoomFormer vendor/RoomFormer
pip install -r requirements-roomformer.txt
```

In `config.yaml`:

```yaml
roomformer:
  repo_path: vendor/RoomFormer
  checkpoint_path: models/roomformer_structured3d.pth   # download from RoomFormer README
  inference_enabled: false   # set true when inference is fully wired
```

Until `inference_enabled: true` and weights exist, the UI option returns **HTTP 503** with setup hints. For 2D floor plans today, prefer **classical** or **cubicasa**.

---

## Scale Calibration

Blueprint3D uses **centimeters**. Modes:

| Mode | When to use | Parameters |
|------|-------------|------------|
| `fallback` | Quick tests only | Assumes longest wall ≈ 6 m |
| `manual` | Known scale | `cm_per_pixel` |
| `points` | Production | Two pixel points + real distance (cm) |
| `ocr` | Annotated drawings | EasyOCR (`requirements-ocr.txt`); verify manually |

**Two-point example (CLI):**

```powershell
python convert.py floorplan.png -o output\plan.json ^
  --scale points ^
  --calib 120 200 540 200 ^
  --calib-cm 400
```

**Web form:** enable fields under Scale mode when selecting `manual` or `points`.

---

## Configuration

File: `py-floorplan/config.yaml` (copy from `config.example.yaml`).

### Environment overrides

| Variable | Effect |
|----------|--------|
| `FLOORPLAN_CONFIG` | Path to alternate YAML |
| `FLOORPLAN_CUBICASA_REPO` | CubiCasa repo path |
| `FLOORPLAN_CUBICASA_WEIGHTS` | Weights `.pkl` path |
| `FLOORPLAN_CUBICASA_DEVICE` | `cpu` / `cuda` |
| `FLOORPLAN_ROOMFORMER_REPO` | RoomFormer repo path |
| `FLOORPLAN_ROOMFORMER_CHECKPOINT` | Checkpoint `.pth` |
| `FLOORPLAN_ROOMFORMER_INFERENCE` | `true` / `false` |

---

## FastAPI API

Base URL: `http://127.0.0.1:8007`

### `GET /health`

Returns service status and per-backend readiness.

### `POST /convert` (multipart)

| Field | Type | Description |
|-------|------|-------------|
| `image` | file | Floor plan PNG/JPG |
| `backend` | string | `classical`, `cubicasa`, `roomformer`, or `structuredformer` |
| `scale_mode` | string | `fallback`, `manual`, `points`, `ocr` |
| `cm_per_pixel` | float | Required if `scale_mode=manual` |
| `calib_x1` … `calib_cm` | float | Required if `scale_mode=points` |

**Response:** `{ "blueprint3d": {...}, "stats": { "corners", "walls", "backend", "scale_method", "cm_per_pixel" }, "debug": {...} }`

### `POST /convert/json`

JSON body with `image_base64`, `backend`, `scale_mode`, etc. — for Laravel jobs without multipart files on disk.

---

## Laravel Integration

Full Laravel scaffolding lives in `laravel-app/templates/`. See **`laravel-app/templates/README.md`** for:

- File copy map into a Laravel 10+ project
- `.env` variables (`FLOORPLAN_AI_URL`, queue, storage)
- `php artisan queue:work` for async conversion
- `FloorPlanAi` HTTP client wrapping `/convert`

Quick `.env` snippet:

```env
FLOORPLAN_AI_URL=http://127.0.0.1:8007
FLOORPLAN_AI_BACKEND=classical
FLOORPLAN_AI_SCALE_MODE=fallback
QUEUE_CONNECTION=database
```

The standalone PHP demo in `laravel-app/public/index.php` mirrors the same flow without Composer.

---

## Troubleshooting

| Problem | Check |
|---------|--------|
| `502` / connection error from PHP | Is uvicorn running on port **8007**? `curl /health` |
| `503` CubiCasa / RoomFormer | `GET /health` → `ready: false`; install weights/vendor |
| Empty or wrong 3D layout | Open CLI `--debug` → fix `02_overlay.png` first |
| Upside-down / mirrored plan | Re-upload after Python `flip_y` fix; use original image |
| 3D view too zoomed in | Hard refresh viewer; OrbitControls `maxDistance` patched in `viewer.html` |
| Conversion slow on CPU | Use `classical`; reduce CubiCasa `max_inference_size` or disable `use_tta` |

---

## Limitations & Next Steps

**Current limitations**

- Wall-only: `items` always `[]`; doors/windows not modeled as openings.
- Classical backend sensitive to scan quality and dimension lines.
- RoomFormer not production-ready for 2D drawings without fine-tuning.
- OCR scale should be verified manually.

**Recommended workflow**

1. Collect 5–10 **original** floor plan images (not UI screenshots).
2. Run CLI with `--debug` per image; review `02_overlay.png`.
3. Compare `classical` vs `cubicasa` when weights are installed.
4. Use `points` scale calibration before trusting dimensions.
5. Port to Laravel queue when moving beyond the PHP demo.

**Suggested improvements**

- Finish RoomFormer inference wiring in `wall_detect_roomformer.py`
- Two-point calibration UI on the upload/viewer page
- Door/window openings in Blueprint3D format
- Furniture phase after wall accuracy is acceptable

---

## License & References

- [Blueprint3D](https://github.com/furnishup/blueprint3d) — viewer format
- [CubiCasa5K](https://github.com/CubiCasa/CubiCasa5k) — optional segmentation backend
- [RoomFormer](https://github.com/ywyue/RoomFormer) — optional polygon backend (Structured3D)
