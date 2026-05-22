import cv2, numpy as np
from floorplan_ai.preprocess import to_gray, extract_thick_walls, binarize_walls
from floorplan_ai import wall_detect_classical

img = cv2.imread(
    'C:/Users/putra.irawan/Documents/trae_code/blueprint3d/'
    'laravel-app/storage/sources/2327451c-7979-412d-a056-8d1c4d653cec.jpg'
)
gray = to_gray(img)

# Check what's in the right side of the image (x > 700)
mask, info = wall_detect_classical.detect_walls(img)
raw = binarize_walls(gray)

# Crop to right side
right_mask = mask[:, 700:]
right_raw  = raw[:, 700:]

print(f"Right side mask pixels (x>700): {np.count_nonzero(right_mask)}")
print(f"Right side raw pixels (x>700): {np.count_nonzero(right_raw)}")

# Show what's in the right side of the raw binarized image
num, _, stats, _ = cv2.connectedComponentsWithStats(right_raw, connectivity=8)
big = [(stats[i,cv2.CC_STAT_AREA], stats[i,cv2.CC_STAT_WIDTH], stats[i,cv2.CC_STAT_HEIGHT],
        stats[i,cv2.CC_STAT_LEFT]+700, stats[i,cv2.CC_STAT_TOP])
       for i in range(1,num) if stats[i,cv2.CC_STAT_AREA] >= 50]
big.sort(reverse=True)
print(f"\nRight side raw components (area>=50): {len(big)}")
for a,w,h,x,y in big[:20]:
    print(f"  [{x},{y}] {w}x{h} area={a}")

# Save right-side crops
cv2.imwrite('output/debug_right_mask.png', mask[:, 650:])
cv2.imwrite('output/debug_right_raw.png', raw[:, 650:])

# Also check: what does the full image look like at x=800-880?
print(f"\nPixel values at x=835 (expected outer right wall):")
for y in range(50, 600, 30):
    print(f"  gray[{y},835]={int(gray[y,835])}  mask={int(mask[y,835])}")
