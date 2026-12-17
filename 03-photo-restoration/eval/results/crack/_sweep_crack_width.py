"""离线试 LaMa 对裂纹候选掩码宽度：不同线宽下残留亮脊多少（只看 inpaint 一步，不跑 SR）。"""
import sys, io
sys.path.insert(0, "backend")
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw

from app.config import Settings
from app.db import DB
from app.storage import ArtifactStore

s = Settings(data_dir=Path("data")); db = DB(s.resolved_db_url); st = ArtifactStore(s.artifact_dir)
tid = "1d17a8e499064a8f91a7a19c9c228db8"
runs = [r for r in db.runs(tid) if r["status"] == "done"]
pre = [r for r in runs if r["stage"] == "preprocess"][0]
wb = np.array(Image.open(io.BytesIO(st.read_bytes(pre["output_key"], "wb.png"))).convert("RGB"))
auto = np.array(Image.open(io.BytesIO(st.read_bytes(pre["output_key"], "mask.png"))).convert("L")) > 127
cands = st.meta(pre["output_key"])["cracks"]["candidates"]
p0, p1 = cands[0]["points"]
print("wb", wb.shape, "auto mask", auto.mean(), "cand", cands[0]["points"])

import os
os.environ["LAMA_MODEL"] = str(Path("weights/lama.pt").resolve())
from simple_lama_inpainting import SimpleLama
model = SimpleLama()

h, w = auto.shape
ys, xs = np.nonzero(auto)
# 评估区：裂纹走廊（沿线 ±30px，避开 auto mask）
out_imgs = {}
for width in (13, 17, 21, 25):
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).line([tuple(p0), tuple(p1)], fill=255, width=width)
    mk = (np.array(m) > 127) | auto
    mk_d = cv2.dilate(mk.astype(np.uint8) * 255, np.ones((5, 5), np.uint8)) > 127
    res = np.array(model(Image.fromarray(wb), Image.fromarray((mk_d * 255).astype(np.uint8))))[:h, :w, :3]
    out_imgs[width] = res
    gray = cv2.cvtColor(res, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g0 = cv2.cvtColor(wb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # 走廊内（新增线带内）残差
    inside = (np.array(m) > 127)
    # 用白顶帽看还有没有亮细线残留：沿线带内 top-hat > 12 的像素比例
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    th0 = cv2.morphologyEx(g0, cv2.MORPH_TOPHAT, k)
    print(f"width={width}: top-hat>12 inside band: before={float((th0[inside]>12).mean()):.4f} after={float((th[inside]>12).mean()):.4f} "
          f"max|Δ| in band={float(np.abs(gray[inside]-g0[inside]).mean()):.1f}")

# 拼图：原图 | 13 | 17 | 21 | 25 的裂纹区域
x0, x1, y0, y1 = 0, 489, 420, 694
def bgr(a): return cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
sep = np.full((y1 - y0, 4, 3), 255, np.uint8)
panel = np.concatenate([bgr(wb), sep, bgr(out_imgs[13]), sep, bgr(out_imgs[17]), sep, bgr(out_imgs[21]), sep, bgr(out_imgs[25])], axis=1)
cv2.imwrite("eval/results/crack/_mask_width_sweep.png", panel)
print("saved sweep")