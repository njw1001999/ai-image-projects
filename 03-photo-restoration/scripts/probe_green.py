import sys, cv2, numpy as np
sys.path.insert(0, "backend")
from app.lab import rgb_to_lab

im = cv2.cvtColor(cv2.imread("demo_web/after.png"), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
lab = rgb_to_lab(im); L = lab[..., 0]; a = lab[..., 1]; b = lab[..., 2]
h, w = L.shape
print("size", w, h)
# 找"绿"= a 明显负 且 有 chroma 的区域
green = (a < -4) & (np.hypot(a, b) > 8)
print("green px", int(green.sum()), "ratio", round(float(green.mean()), 4))
if green.sum():
    ys, xs = np.nonzero(green)
    print("bbox x", xs.min(), xs.max(), "y", ys.min(), ys.max())
    print("center frac x", round(float(xs.mean()) / w, 2), "y", round(float(ys.mean()) / h, 2))
    print("mean LAB in green", round(float(L[green].mean()), 1), round(float(a[green].mean()), 1), round(float(b[green].mean()), 1))

# 分块扫描 6x6，找 chroma 最大的暗块
print("tile scan (L,a,b,chroma):")
for iy in range(6):
    row = []
    for ix in range(6):
        yy0, yy1 = int(iy * h / 6), int((iy + 1) * h / 6)
        xx0, xx1 = int(ix * w / 6), int((ix + 1) * w / 6)
        p = lab[yy0:yy1, xx0:xx1]
        row.append(f"{p[...,0].mean():4.0f},{p[...,1].mean():5.1f},{p[...,2].mean():5.1f}")
    print(" | ".join(row))