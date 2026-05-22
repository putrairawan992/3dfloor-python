import cv2, numpy as np
from floorplan_ai.preprocess import to_gray

img = cv2.imread(
    'C:/Users/putra.irawan/Documents/trae_code/blueprint3d/'
    'laravel-app/storage/sources/2327451c-7979-412d-a056-8d1c4d653cec.jpg'
)
gray = to_gray(img)

# The right outer wall of the store room should be around x=835
# Check a column of pixels there
print("Gray values at x=835, y=100-600:")
for y in range(100, 600, 10):
    v = int(gray[y, 835])
    bar = '#' * (v // 20)
    print(f"  y={y:3d}: {v:3d} {bar}")

# Try different binarization approaches for the right side
blur = cv2.GaussianBlur(gray, (3,3), 0)

# Hard threshold
for t in [30, 40, 50, 60]:
    _, dark = cv2.threshold(blur, t, 255, cv2.THRESH_BINARY_INV)
    col = dark[:, 835]
    dark_px = np.count_nonzero(col)
    print(f"Hard thresh<{t} at x=835: {dark_px} dark pixels")

# Adaptive with smaller block
for bs in [11, 15, 21, 25]:
    adaptive = cv2.adaptiveThreshold(blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, bs, 5)
    col = adaptive[:, 835]
    dark_px = np.count_nonzero(col)
    print(f"Adaptive bs={bs} C=5 at x=835: {dark_px} dark pixels")

# Save crops around x=835
crop = img[:, 800:870]
cv2.imwrite('output/debug_crop_x835.png', crop)

# Try adaptive with smaller block on full image
adaptive_small = cv2.adaptiveThreshold(blur, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 5)
_, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
combined = cv2.bitwise_and(adaptive_small, otsu)
cv2.imwrite('output/debug_binarize_bs11.png', combined)
print("\nSaved debug images")
