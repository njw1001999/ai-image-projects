import sys, sqlite3, cv2, numpy as np
sys.path.insert(0, "backend")
from app.config import Settings
from app.storage import ArtifactStore
from app.colorfix import confidence_map, confidence_to_png, suppress_blotches

s = Settings(); store = ArtifactStore(s.artifact_dir)
con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", ""))); con.row_factory = sqlite3.Row
tid = con.execute("select id from tasks order by rowid desc limit 1").fetchone()["id"]
r = con.execute("select output_key from stage_runs where task_id=? and stage='colorize' and status='done' order by id desc limit 1", (tid,)).fetchone()
ab = store.get(r["output_key"], "ab") if False else store.get(r["output_key"], "ab")
L = store.get(r["output_key"], "l_low").astype(np.float32)
print("grid", ab.shape, "ab", round(float(ab.min()), 1), round(float(ab.max()), 1))

conf, parts = confidence_map(L, ab)
print({k: round(v, 3) for k, v in parts.items()})
low = conf < 0.35
print("low px", int(low.sum()), "/", conf.size)
print("low-conf ab", round(float(ab[low][:, 0].mean()), 1), round(float(ab[low][:, 1].mean()), 1))
print("high-conf ab", round(float(ab[~low][:, 0].mean()), 1), round(float(ab[~low][:, 1].mean()), 1))
fix = suppress_blotches(ab, conf, 0.85)
print("after fix low-conf ab", round(float(fix[low][:, 0].mean()), 1), round(float(fix[low][:, 1].mean()), 1))

open("demo_web/conf_lowres.png", "wb").write(confidence_to_png(conf))
print("wrote conf_lowres.png")