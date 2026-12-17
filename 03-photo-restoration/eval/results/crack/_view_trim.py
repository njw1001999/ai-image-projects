import sys
sys.path.insert(0, "backend")
import numpy as np, cv2
from app.lab import imread_rgb
from app.stages import _trim_frame
from app.cracks import detect_cracks, overlay_candidates


def u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def write_rgb(path, rgb):
    cv2.imwrite(path, cv2.cvtColor(u8(rgb), cv2.COLOR_RGB2BGR))


rgb = imread_rgb("demo_higginson/before.png")
x0, y0, x1, y1, meta = _trim_frame(rgb)
crop = rgb[y0:y1, x0:x1]
write_rgb("eval/results/crack/_trim_higg.png", crop)
print("higginson trim:", meta, "keep=%.1f%%" % (100 * crop.shape[0] * crop.shape[1] / (rgb.shape[0] * rgb.shape[1])))

# 顶部 40 行：原图 | 裁后，同宽并排
tw = min(rgb.shape[1], crop.shape[1])
top0 = u8(rgb[:40, :tw])
top1_raw = u8(crop[:40, :tw])
top1 = np.zeros_like(top0); top1[:top1_raw.shape[0]] = top1_raw
sep = np.full((40, 6, 3), 255, np.uint8)
cv2.imwrite("eval/results/crack/_trim_top_compare.png",
            cv2.cvtColor(np.concatenate([top0, sep, top1], axis=1), cv2.COLOR_RGB2BGR))

s = imread_rgb("data/demo/crack/crack_school.jpg")
o = detect_cracks(s)
write_rgb("eval/results/crack/_school_after_dedupe.png", overlay_candidates(s, o["candidates"]))
print("school pts:", [c["points"] for c in o["candidates"]])

# 负样本回归
for p in ["data/demo/web/vilma.jpg", "data/demo/web/hessling.jpg", "data/demo/ref_color/c1.jpg", "data/demo/ref_color/c2.jpg"]:
    r = imread_rgb(p)
    t = _trim_frame(r)
    print(p.split("/")[-1], "trim:", t[:4], list(t[4]["sides"].keys()), "keep=%.1f%%" % (100 * (t[2]-t[0]) * (t[3]-t[1]) / (r.shape[0] * r.shape[1])))