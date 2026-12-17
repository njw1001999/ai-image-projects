"""带羽化（与 LamaAdapter.run 相同的 GaussianBlur(k=9) 软融合）下，扫掩码带宽 W。"""
import sys, io, os
sys.path.insert(0, "backend")
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw
from app.config import Settings
from app.db import DB
from app.storage import ArtifactStore
from app.cracks import extend_to_bounds

s = Settings(data_dir=Path("data")); db = DB(s.resolved_db_url); st = ArtifactStore(s.artifact_dir)
tid = "3c014f3f30c34b8a8ea117211f41ec53"
runs = [r for r in db.runs(tid) if r["status"] == "done"]
pre = [r for r in runs if r["stage"] == "preprocess"][0]
wb = np.array(Image.open(io.BytesIO(st.read_bytes(pre["output_key"], "wb.png"))).convert("RGB"))
auto = np.array(Image.open(io.BytesIO(st.read_bytes(pre["output_key"], "mask.png"))).convert("L")) > 127
h, w = auto.shape
q0, q1 = extend_to_bounds([475, 430], [38, 681], w, h)

def lm(points, width):
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).line([tuple(points[0]), tuple(points[1])], fill=255, width=width)
    return np.array(m) > 127
def dil(a, k=5): return cv2.dilate(a.astype(np.uint8)*255, np.ones((k,k),np.uint8)) > 127

corridor = dil(lm([q0, q1], 21), 13) & ~auto   # 裂纹走廊：线带外扩 6px（更宽容）
k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
def metric(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k_th)
    return float((th[corridor] > 12).mean()), float((th[corridor] > 20).mean())
print("wb:", metric(wb))

os.environ["LAMA_MODEL"] = str(Path("weights/lama.pt").resolve())
from simple_lama_inpainting import SimpleLama
model = SimpleLama()
f = wb.astype(np.float32) / 255.0
outs = {}
for W in (21, 25, 29, 33):
    mask = (auto | lm([q0, q1], W))
    mask_d = dil(mask)
    out = np.array(model(Image.fromarray((wb * 255).astype(np.uint8)), Image.fromarray((mask_d * 255).astype(np.uint8))))[:h, :w, :3].astype(np.float32) / 255.0
    soft = cv2.GaussianBlur(mask_d.astype(np.float32), (9, 9), 0)[..., None]
    blended = np.clip(f * (1 - soft) + out * soft, 0, 1)
    outs[W] = blended
    print(f"W={W} feather-blend: {metric(blended)}")

x0, x1, y0, y1 = 0, 489, 420, 694
def bgr(a): return cv2.cvtColor((np.clip(a[y0:y1, x0:x1], 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
sep = np.full((y1 - y0, 4, 3), 255, np.uint8)
cv2.imwrite("eval/results/crack/_w_sweep_feather.png",
            np.concatenate([bgr(f), sep, bgr(outs[21]), sep, bgr(outs[25]), sep, bgr(outs[29]), sep, bgr(outs[33])], axis=1))