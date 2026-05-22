"""Simulate what PHP's curl does — measure full upload + response time."""
import time, urllib.request, urllib.parse, pathlib, io, mimetypes

IMG = pathlib.Path(
    "C:/Users/putra.irawan/Documents/trae_code/blueprint3d/"
    "laravel-app/storage/sources/2327451c-7979-412d-a056-8d1c4d653cec.jpg"
)

img_bytes = IMG.read_bytes()
print(f"Image: {len(img_bytes)/1024:.0f} KB")

# Build multipart body manually (same as PHP curl)
boundary = "----PythonBoundary"
body = (
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="backend"\r\n\r\nclassical\r\n'
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="scale_mode"\r\n\r\nfallback\r\n'
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="image"; filename="plan.jpg"\r\n'
    f"Content-Type: image/jpeg\r\n\r\n"
).encode() + img_bytes + f"\r\n--{boundary}--\r\n".encode()

for i in range(3):
    t0 = time.perf_counter()
    req = urllib.request.Request(
        "http://127.0.0.1:8001/convert",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    ms = (time.perf_counter() - t0) * 1000
    print(f"  Run {i+1}: {ms:.0f}ms  response={len(data)} bytes")

# Now check: how long does PHP itself take to process?
# Time the full PHP page load via HTTP
print("\nTesting PHP standalone server at http://127.0.0.1:8000 ...")
try:
    t0 = time.perf_counter()
    req2 = urllib.request.Request("http://127.0.0.1:8000/", method="GET")
    with urllib.request.urlopen(req2, timeout=5) as resp:
        html = resp.read()
    ms2 = (time.perf_counter() - t0) * 1000
    print(f"  GET / : {ms2:.0f}ms  ({len(html)} bytes)")
except Exception as e:
    print(f"  PHP server not reachable: {e}")
