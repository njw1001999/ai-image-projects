import sys, sqlite3, cv2, numpy as np
sys.path.insert(0, "backend")
from app.config import Settings
from app.storage import ArtifactStore
from app.colorfix import confidence_map, suppress_blotches, confidence_to_png

s = Settings(); store = ArtifactStore(s.artifact_dir)
con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", ""))); con.row_factory = sqlite3.Row
tid = con.execute("select id from tasks order by rowid desc limit 1").fetchone()["id"]

def get(stage, name):
    r = con.execute("select output_key from stage_runs where task_id=? and stage=? and status='done' order by id desc limit 1", (tid, stage)).fetchone()
    return store.get(r["output_key"], name).astype(np.float32)

ab = get("colorize", "ab"); L = get("colorize", "l_low")
h, w = L.shape
conf, parts = confidence_map(L, ab)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in parts.items()})

x0 = int(0.70 * w)
band = conf[:, x0:]
print(f"green band conf={float(band.mean()):.2f}  left band={float(conf[:, :int(0.3*w)].mean()):.2f}")
print(f"low_ratio={float((conf<0.35).mean()):.3f}")
gL = np.abs(cv2.Sobel(L, cv2.CV_32F, 1, 0, 3)) / 4
print(f"texture conf={float(conf[gL>4].mean()):.2f}  smooth conf={float(conf[gL<1].mean()):.2f}")

fix = suppress_blotches(ab, conf, 0.85, 0.10, 0.15, 0.35)
print(f"band ab before=({float(ab[:,x0:][...,0].mean()):.1f},{float(ab[:,x0:][...,1].mean()):.1f})")
print(f"band ab after =({float(fix[:,x0:][...,0].mean()):.1f},{float(fix[:,x0:][...,1].mean()):.1f})")
print(f"all ab mean before=({float(ab[...,0].mean()):.1f},{float(ab[...,1].mean()):.1f})"
      f" after=({float(fix[...,0].mean()):.1f},{float(fix[...,1].mean()):.1f})")

open("demo_web/_conf_v3.png", "wb").write(confidence_to_png(conf))
from app.lab import lab_to_rgb
prev = lab_to_rgb(np.stack([L, fix[..., 0], fix[..., 1]], -1))
cv2.imwrite("demo_web/_prev_fixed.png", cv2.cvtColor((np.clip(prev, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))