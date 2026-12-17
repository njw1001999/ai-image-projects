"""对比三种掩码下 LaMa 对裂纹的清理效果：
A 增量口径：base=v0，mask=dilate(line21_ext) 去掉 auto 掩码（流水线 v1 实际做法）
B 离线扫描口径：base=wb，mask=auto | line21
C 完整口径：base=wb，mask=auto | dilate(line21_ext)
指标：裂纹走廊内（线带外扩 4px、排除 auto 掩码）top-hat>12 的像素比例（越低越干净）
"""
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
inps = [r for r in runs if r["stage"] == "inpaint"]
wb = np.array(Image.open(io.BytesIO(st.read_bytes(pre["output_key"], "wb.png"))).convert("RGB"))
v0 = np.array(Image.open(io.BytesIO(st.read_bytes(inps[0]["output_key"], "image.png"))).convert("RGB"))
v1 = np.array(Image.open(io.BytesIO(st.read_bytes(inps[1]["output_key"], "image.png"))).convert("RGB"))
auto = np.array(Image.open(io.BytesIO(st.read_bytes(pre["output_key"], "mask.png"))).convert("L")) > 127
h, w = auto.shape
p0, p1 = [475, 430], [38, 681]
q0, q1 = extend_to_bounds(p0, p1, w, h)


def line_mask(points, width):
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).line([tuple(points[0]), tuple(points[1])], fill=255, width=width)
    return np.array(m) > 127


def dil(m, k=5):
    return cv2.dilate(m.astype(np.uint8) * 255, np.ones((k, k), np.uint8)) > 127


band = line_mask([q0, q1], 21) | line_mask([p0, p1], 21)
corridor = dil(line_mask([q0, q1], 21), 9) & ~auto      # 走廊：线带外扩 4px，排除 auto 掩码
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

def metric(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
    return float((th[corridor] > 12).mean()), float((th[corridor] > 20).mean())

print("wb :", metric(wb), " v0:", metric(v0), " v1(pipeline):", metric(v1))

os.environ["LAMA_MODEL"] = str(Path("weights/lama.pt").resolve())
from simple_lama_inpainting import SimpleLama
model = SimpleLama()

def run(base, mask):
    out = np.array(model(Image.fromarray(base), Image.fromarray((mask * 255).astype(np.uint8))))[:h, :w, :3]
    return out

maskA = dil(line_mask([q0, q1], 21)) & ~dil(auto)
maskB = auto | line_mask([p0, p1], 21)
maskC = auto | dil(line_mask([q0, q1], 21))
resA = run(v0, maskA); print("A incremental-like (base=v0, delta only):", metric(resA), "maskA ratio", maskA.mean())
resB = run(wb, maskB); print("B sweep (base=wb, auto|line21):", metric(resB), "maskB ratio", maskB.mean())
resC = run(wb, maskC); print("C full (base=wb, auto|dil(line21_ext)):", metric(resC), "maskC ratio", maskC.mean())

x0, x1, y0, y1 = 0, 489, 420, 694
def bgr(a): return cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
sep = np.full((y1 - y0, 4, 3), 255, np.uint8)
cv2.imwrite("eval/results/crack/_abc_compare.png", np.concatenate([bgr(wb), sep, bgr(resA), sep, bgr(resB), sep, bgr(resC)], axis=1))