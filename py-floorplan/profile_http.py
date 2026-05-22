"""Time the full HTTP round-trip to the FastAPI server."""
import time, requests, pathlib

IMG = pathlib.Path(
    "C:/Users/putra.irawan/Documents/trae_code/blueprint3d/"
    "laravel-app/storage/sources/2327451c-7979-412d-a056-8d1c4d653cec.jpg"
)

print("Testing HTTP round-trip to http://127.0.0.1:8001 ...")

# Warmup
try:
    r = requests.get("http://127.0.0.1:8001/health", timeout=5)
    print(f"Health: {r.json()['status']}")
except Exception as e:
    print(f"Server not reachable: {e}")
    exit(1)

# Time the /convert endpoint
with open(IMG, "rb") as f:
    img_bytes = f.read()

print(f"Image size: {len(img_bytes)/1024:.0f} KB")

for i in range(3):
    t0 = time.perf_counter()
    resp = requests.post(
        "http://127.0.0.1:8001/convert",
        files={"image": ("plan.jpg", img_bytes, "image/jpeg")},
        data={"backend": "classical", "scale_mode": "fallback"},
        timeout=60,
    )
    ms = (time.perf_counter() - t0) * 1000
    d = resp.json()
    corners = len(d.get("blueprint3d", {}).get("floorplan", {}).get("corners", {}))
    walls   = len(d.get("blueprint3d", {}).get("floorplan", {}).get("walls", []))
    print(f"  Run {i+1}: {ms:.0f}ms  corners={corners} walls={walls}")
