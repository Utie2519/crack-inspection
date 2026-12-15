import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, cv2
from measure import measure_cracks

def bar(L, W, angle_deg, shape=(900, 900)):
    """Exact filled rectangle of length L, width W at an angle, centred."""
    m = np.zeros(shape, np.uint8)
    rect = ((shape[1]/2, shape[0]/2), (L, W), angle_deg)
    cv2.fillPoly(m, [np.round(cv2.boxPoints(rect)).astype(np.int32)], 1)
    return m

print(f"{'angle':>5} {'W':>3} | {'len err %':>9} {'width':>6}")
for W in (3, 7, 15):
    for ang in (0, 15, 33, 45, 70):
        c = measure_cracks(bar(500, W, ang))[0]
        # skeleton stops ~W/2 short of each end, so expected length ~ L - W
        exp = 500 - W
        print(f"{ang:5d} {W:3d} | {100*(c.length_px-exp)/exp:9.1f} {c.mean_width_px:6.2f}")

# Curved crack: arc of a circle, radius 300, 90 degrees -> length 471
m = np.zeros((900, 900), np.uint8)
cv2.ellipse(m, (450, 450), (300, 300), 0, 0, 90, 1, 5)
c = measure_cracks(m)[0]
print("arc: measured", round(c.length_px, 1), "true ~", round(np.pi*300/2, 1))
# Two separate cracks + noise speck
m = bar(400, 5, 10); m[50:53, 50:53] = 1; m[800:806, 100:400] = 1
print("components found:", len(measure_cracks(m)), "(expect 2; 3x3 speck filtered)")
