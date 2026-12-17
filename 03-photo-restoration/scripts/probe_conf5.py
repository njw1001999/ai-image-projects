import sys, sqlite3, numpy as np, cv2
sys.path.insert(0, "backend")
from app.config import Settings
from app.storage import ArtifactStore

s = Settings(); store = ArtifactStore(s.artifact_dir)
con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", ""))); con.row_factory = sqlite3.Row
tid = con.execute("select id from tasks order by rowid desc limit 1").fetchone()["id"]

def get(stage, name):
    r = con.execute("select output_key from stage_runs where task_id=? and stage=? and status='done' order by id desc limit 1", (tid, stage)).fetchone()
    return store.get(r["output_key"], name).astype(np.float32)

meta = store.meta(con.execute("select output_key from stage_runs where task_id=? and stage='composite' and status='done' order by id desc", (tid,)).fetchone()["output_key"])
print("confidence meta:", {k: v for k, v in meta.get("confidence", {}).items()})

conf = get("composite", "conf")     # high-res
ab_h = get("composite", "ab_h")
h, w = conf.shape
for x0f, x1f in ((0.85, 1.0), (0.70, 0.85), (0.0, 0.30)):
    c = conf[:, int(x0f*w):int(x1f*w)]
    p = ab_h[:, int(x0f*w):int(x1f*w)]
    print(f"x {x0f}-{x1f}: conf={c.mean():.2f} low%={float((c<0.35).mean())*100:.0f} "
          f"a={p[...,0].mean():.1f} b={p[...,1].mean():.1f}")