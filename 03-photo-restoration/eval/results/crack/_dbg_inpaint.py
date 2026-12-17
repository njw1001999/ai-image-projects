import sys, io
sys.path.insert(0, "backend")
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from app.config import Settings
from app.storage import ArtifactStore

st = ArtifactStore(Settings(data_dir=Path("data")).artifact_dir)
pre = "preprocess:1:a0299d88a7235640d47bce56"
inp = "inpaint:1:27f2a927a04ad7d6b70eefbe"

wb = np.array(Image.open(io.BytesIO(st.read_bytes(pre, "wb.png"))).convert("RGB"))
out = np.array(Image.open(io.BytesIO(st.read_bytes(inp, "image.png"))).convert("RGB"))
um = np.array(Image.open(io.BytesIO(st.read_bytes("mask:1:24e5e5e9d3f3e8f69e65", "mask.png"))).convert("L")) if False else None
m = st.get(inp, "mask") > 127
# 差值图：增量修复相对底图改了哪些像素
d = np.abs(out.astype(np.int16) - wb.astype(np.int16)).max(-1)
print("inpaint vs wb: changed px ratio=%.4f, mask ratio=%.4f" % ((d > 0).mean(), m.mean()))
# mask 内是否“修干净”：mask 内亮度标准差
L = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY).astype(np.float32)
L0 = cv2.cvtColor(wb, cv2.COLOR_RGB2GRAY).astype(np.float32)
print("mask 内灰度 std: before=%.1f after=%.1f | 外: before=%.1f after=%.1f" % (
    L0[m].std(), L[m].std(), L0[~m].std(), L[~m].std()))

# 裁裂纹中段 x 150..370, y 470..640
x0, x1, y0, y1 = 130, 380, 470, 650
def crop(a): return cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
ov = wb.copy(); ov[m] = (0.5 * ov[m] + 0.5 * np.array([255, 0, 0], np.uint8)).astype(np.uint8)
panel = np.concatenate([crop(wb), np.full((y1-y0, 6, 3), 255, np.uint8), crop(ov),
                        np.full((y1-y0, 6, 3), 255, np.uint8), crop(out)], axis=1)
cv2.imwrite("eval/results/crack/_e2e2_zoom.png", panel)
cv2.imwrite("eval/results/crack/_e2e2_mask.png", (m * 255).astype(np.uint8))
print("mask rows in crack zone:", m[y0:y1].sum())