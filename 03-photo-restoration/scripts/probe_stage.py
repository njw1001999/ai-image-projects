import sys, cv2, numpy as np
sys.path.insert(0, "backend")
from app.lab import rgb_to_lab

paths = {"composite": "demo_web/composite.png", "after": "demo_web/after.png"}
boxes = [(0.84, 0.60, 0.90, 0.66), (0.93, 0.50, 0.98, 0.56), (0.82, 0.72, 0.88, 0.78)]
for name, p in paths.items():
    im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    lab = rgb_to_lab(im)
    h, w = lab.shape[:2]
    print(name, im.shape)
    for (x0, y0, x1, y1) in boxes:
        q = lab[int(y0*h):int(y1*h), int(x0*w):int(x1*w)]
        print(f"  ({x0},{y0}): L={q[...,0].mean():.1f} a={q[...,1].mean():.1f} b={q[...,2].mean():.1f} "
              f"C={np.hypot(q[...,1], q[...,2]).mean():.1f}")