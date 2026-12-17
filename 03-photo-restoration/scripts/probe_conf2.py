import sys, sqlite3, cv2, numpy as np
sys.path.insert(0, "backend")
from app.config import Settings
from app.storage import ArtifactStore

s = Settings(); store = ArtifactStore(s.artifact_dir)
con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", ""))); con.row_factory = sqlite3.Row
tid = con.execute("select id from tasks order by rowid desc limit 1").fetchone()["id"]
r = con.execute("select output_key from stage_runs where task_id=? and stage='colorize' and status='done' order by id desc limit 1", (tid,)).fetchone()
ab = store.get(r["output_key"], "ab").astype(np.float32)
L = store.get(r["output_key"], "l_low").astype(np.float32)
h, w = L.shape

def grad(x):
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, 3); gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, 3)
    return np.hypot(gx, gy) / 8.0

gL = grad(L)
ga = grad(ab[..., 0]); gb = grad(ab[..., 1])
gC = np.hypot(ga, gb)
print("gL p50/p90", round(float(np.percentile(gL, 50)), 2), round(float(np.percentile(gL, 90)), 2))
print("gC p50/p90", round(float(np.percentile(gC, 50)), 2), round(float(np.percentile(gC, 90)), 2))

# 色边界 vs 亮边界：色差大而亮度平 -> 幻觉边界
cand = (gC > 1.2) & (gL < 1.5)
print("color-only edges", int(cand.sum()), "ratio", round(float(cand.mean()), 4))

# 区域检查：右带（绿斑）
x0 = int(0.80 * w)
band = (slice(None), slice(x0, w))
print("right band L", round(float(L[band].mean()), 1), "a", round(float(ab[band][:, 0].mean()), 1), "b", round(float(ab[band][:, 1].mean()), 1))
print("right band gL", round(float(gL[band].mean()), 2), "gC", round(float(gC[band].mean()), 2))

# 把色边界向内扩散：距离变换后按距离衰减
m = cand.astype(np.uint8)
m = cv2.dilate(m, np.ones((5, 5), np.uint8))
dist = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)   # 到最近边界的距离
print("dist max", round(float(dist.max()), 1))
pen = np.exp(-dist / 12.0) * 0.9
print("right band penalty", round(float(pen[band].mean()), 3))
np.save("demo_web/_probe_pen.npy", pen)
cv2.imwrite("demo_web/_probe_edges.png", (cand * 255).astype(np.uint8))
cv2.imwrite("demo_web/_probe_pen.png", (np.clip(pen, 0, 1) * 255).astype(np.uint8))