import sys, sqlite3, cv2, numpy as np
sys.path.insert(0, "backend")
from app.config import Settings
from app.storage import ArtifactStore
from app.lab import lab_to_rgb

s = Settings(); store = ArtifactStore(s.artifact_dir)
con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", ""))); con.row_factory = sqlite3.Row
tid = con.execute("select id from tasks order by rowid desc limit 1").fetchone()["id"]
print("task", tid)

def out(stage):
    r = con.execute("select output_key from stage_runs where task_id=? and stage=? and status='done' order by id desc limit 1", (tid, stage)).fetchone()
    return store.get(r["output_key"], "ab" if stage == "colorize" else "ab_h").astype(np.float32), \
           store.get(r["output_key"], "l_low" if stage == "colorize" else "l_h").astype(np.float32)

for stage in ("colorize", "composite"):
    ab, L = out(stage)
    h, w = L.shape
    print(f"== {stage} {ab.shape} ==")
    for iy in range(4):
        row = []
        for ix in range(5):
            p = ab[int(iy*h/4):int((iy+1)*h/4), int(ix*w/5):int((ix+1)*w/5)]
            row.append(f"a{p[...,0].mean():5.1f}/b{p[...,1].mean():5.1f}")
        print("  " + " | ".join(row))
    prev = lab_to_rgb(np.stack([L, ab[..., 0], ab[..., 1]], -1))
    cv2.imwrite(f"demo_web/_prev_{stage}.png", cv2.cvtColor((np.clip(prev, 0, 1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print("  wrote", f"demo_web/_prev_{stage}.png")