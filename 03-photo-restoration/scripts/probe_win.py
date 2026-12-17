import sys, sqlite3, numpy as np
sys.path.insert(0, "backend")
from app.config import Settings
from app.storage import ArtifactStore
from app.colorfix import confidence_map, suppress_blotches

s = Settings(); store = ArtifactStore(s.artifact_dir)
con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", ""))); con.row_factory = sqlite3.Row
tid = con.execute("select id from tasks order by rowid desc limit 1").fetchone()["id"]

def get(stage, name):
    r = con.execute("select output_key from stage_runs where task_id=? and stage=? and status='done' order by id desc limit 1", (tid, stage)).fetchone()
    return store.get(r["output_key"], name).astype(np.float32)

ab = get("colorize", "ab"); L = get("colorize", "l_low")
conf, parts, aux = confidence_map(L, ab, return_aux=True)
fix = suppress_blotches(ab, conf, 0.85, 0.10, 0.15, 0.45, aux["hue_opp"], 0.70)
h, w = L.shape
win = (slice(int(0.35 * h), int(0.95 * h)), slice(int(0.80 * w), w))
print("window", win[0], win[1], "size", ab[win].shape)
print(f"conf={conf[win].mean():.2f} flat={aux['flat'][win].mean():.2f} hue_opp={aux['hue_opp'][win].mean():.2f} "
      f"skin={aux['skin'][win].mean():.2f} L={L[win].mean():.0f}")
print(f"ab  before a={ab[win][...,0].mean():.1f} b={ab[win][...,1].mean():.1f}")
print(f"ab  after  a={fix[win][...,0].mean():.1f} b={fix[win][...,1].mean():.1f}")
print("conf 分位", [round(float(np.percentile(conf[win], q)), 2) for q in (10, 50, 90)])
print("a_ref", parts["a_ref"])
# 高置信邻域长什么样
wt = conf ** 2
print("window 内 conf>0.7 占比", round(float((conf[win] > 0.7).mean()), 2))