import sys
sys.path.insert(0, "backend")
import numpy as np
from app.colorfix import confidence_map

yy, xx = np.mgrid[0:96, 0:96]
L_tex = (60 + 18 * np.sin(xx / 2.0) * np.cos(yy / 2.0)).astype(np.float32)
ab_tex = np.stack([np.full_like(L_tex, 8.0), np.full_like(L_tex, 12.0)], -1)
c1, p1 = confidence_map(L_tex, ab_tex, skin_protect=0.0)

L_flat = np.full((96, 96), 70.0, np.float32)
ab_flat = np.stack([np.full((96, 96), 8.0, np.float32), np.full((96, 96), 12.0, np.float32)], -1)
c2, p2 = confidence_map(L_flat, ab_flat, skin_protect=0.0)
print("tex ", round(float(c1.mean()), 3), {k: (round(v, 2) if isinstance(v, float) else v) for k, v in p1.items()})
print("flat", round(float(c2.mean()), 3), {k: (round(v, 2) if isinstance(v, float) else v) for k, v in p2.items()})