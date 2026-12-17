import sys, io, json
sys.path.insert(0, "backend")
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from app.config import Settings
from app.db import DB
from app.storage import ArtifactStore

s = Settings(data_dir=Path("data")); db = DB(s.resolved_db_url); st = ArtifactStore(s.artifact_dir)
tid = "1d17a8e499064a8f91a7a19c9c228db8"
runs = [r for r in db.runs(tid) if r["status"] == "done"]
pre_k = [r for r in runs if r["stage"] == "preprocess"][0]["output_key"]
inps = [r for r in runs if r["stage"] == "inpaint"]
restored = cv2.imdecode(np.frombuffer(st.read_bytes([r for r in runs if r["stage"] == "post"][-1]["output_key"], "image.png"), np.uint8), cv2.IMREAD_COLOR)
for i, r in enumerate(inps):
    m = st.meta(r["output_key"])
    print(i, r["output_key"], "inc=", m.get("incremental"), "delta=", m.get("delta_ratio"), "mask=", m.get("mask_ratio"))
wb = np.array(Image.open(io.BytesIO(st.read_bytes(pre_k, "wb.png"))).convert("RGB"))
k = inps[1]["output_key"]
inp = np.array(Image.open(io.BytesIO(st.read_bytes(k, "image.png"))).convert("RGB"))
mk = st.get(k, "mask") > 127
print("mask ratio", mk.mean())
x0, x1, y0, y1 = 0, 489, 420, 694


def crop(a):
    c = a[y0:y1, x0:x1]
    return cv2.cvtColor(c if c.ndim == 3 else c, cv2.COLOR_RGB2BGR)


ov = wb.copy(); ov[mk] = (0.5 * ov[mk] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
panel = np.concatenate([crop(wb), np.full((y1 - y0, 6, 3), 255, np.uint8), crop(ov),
                        np.full((y1 - y0, 6, 3), 255, np.uint8), crop(inp)], axis=1)
cv2.imwrite("eval/results/crack/_v3_zoom_inpaint.png", panel)

# 看 LaMa 单步：直接对 wb 用 user 13px 带（不含 auto 掩码）做一次完整修复，量化
from app.adapters import LamaAdapter
ad = LamaAdapter({}, Path("weights"))
ad.__init__({}, Path("weights")) if False else None
# 复用已保存的 v1 mask 直接看结果差异：inpaint 输出相对 wb 改动范围
d = np.abs(inp.astype(np.int16) - wb.astype(np.int16)).max(-1)
print("changed outside mask:", int(((d > 0) & ~mk).sum()), "changed inside:", int((d[mk] > 8).sum()), "/", int(mk.sum()))
cv2.imwrite("eval/results/crack/_v3_final.png", restored)