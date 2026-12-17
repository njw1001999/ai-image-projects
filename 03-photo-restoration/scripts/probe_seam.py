import sys, cv2, numpy as np
sys.path.insert(0, "backend")
from app.lab import rgb_to_lab

im = cv2.cvtColor(cv2.imread("demo_web/after.png"), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
lab = rgb_to_lab(im); L = lab[..., 0]
h, w = L.shape

# 行/列方向的阶跃：取中位差，找"整条边"而非局部边缘
row_step = np.median(np.abs(np.diff(L, axis=0)), axis=1)
col_step = np.median(np.abs(np.diff(L, axis=1)), axis=0)
for name, arr, n in (("row", row_step, h), ("col", col_step, w)):
    idx = np.argsort(arr)[-5:][::-1]
    print(name, [(int(i), round(float(arr[i]), 2), round(i / n, 3)) for i in idx])

# 右侧 Mint 带
for (x0f, y0f, x1f, y1f, tag) in ((0.75, 0.60, 1.0, 0.85, "right-mid"),
                                  (0.75, 0.85, 1.0, 1.0, "right-bot"),
                                  (0.80, 0.10, 1.0, 0.40, "right-top")):
    p = lab[int(y0f*h):int(y1f*h), int(x0f*w):int(x1f*w)]
    print(f"{tag}: L={p[...,0].mean():.0f} a={p[...,1].mean():.1f} b={p[...,2].mean():.1f} "
          f"C={np.hypot(p[...,1], p[...,2]).mean():.1f}")
p = lab[int(0.30*h):int(0.45*h), int(0.35*w):int(0.50*w)]   # 脸颊
print(f"cheek: L={p[...,0].mean():.0f} a={p[...,1].mean():.1f} b={p[...,2].mean():.1f}")