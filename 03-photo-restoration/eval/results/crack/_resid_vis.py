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

def lm(pts, width):
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).line([tuple(pts[0]), tuple(pts[1])], fill=255, width=width)
    return np.array(m) > 127
def dil(m, k=5): return cv2.dilate(m.astype(np.uint8)*255, np.ones((k,k),np.uint8)) > 127

delta = dil(lm([q0,q1],21)) & ~dil(auto)
corridor = dil(lm([q0,q1],21), 9)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11,11))
def resid(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
    return (th > 12) & corridor & ~auto
# 可视化：red = 残留亮脊，blue = delta 掩码
def vis(img):
    o = img.copy()
    r = resid(img)
    ov = o.copy(); ov[delta] = (0.6*ov[delta] + 0.4*np.array([0,80,255])).astype(np.uint8)
    ov[r] = [255,0,0]
    return ov
panel = np.concatenate([vis(wb), np.full((h,4,3),255,np.uint8), vis(v0), np.full((h,4,3),255,np.uint8), vis(v1)], axis=1)
cv2.imwrite("eval/results/crack/_resid_vis.png", cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
print("resid px: wb", int(resid(wb).sum()), "v0", int(resid(v0).sum()), "v1", int(resid(v1).sum()), "corridor px", int((corridor & ~auto).sum()))
# 再看 delta 掩码几何：是不是两端延长方向有误/中间偏了？输出 delta 在走廊内的覆盖率
print("delta covers corridor ratio:", float((delta & corridor).sum() / (corridor & ~auto).sum()))