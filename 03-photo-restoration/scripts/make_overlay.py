"""把置信度热区叠到成图上，生成一张给评审/前端对照用的图。"""
import sys, sqlite3
sys.path.insert(0, "backend")
import cv2
import numpy as np
from app.config import Settings
from app.storage import ArtifactStore

s = Settings(); st = ArtifactStore(s.artifact_dir)
con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", ""))); con.row_factory = sqlite3.Row
tid = con.execute("select id from tasks order by rowid desc limit 1").fetchone()["id"]
key = con.execute("select output_key from stage_runs where task_id=? and stage='composite' and status='done' order by id desc limit 1", (tid,)).fetchone()["output_key"]
conf = cv2.imread(str(st.path(key) / "confidence.png"), cv2.IMREAD_UNCHANGED)

after = cv2.imread("demo_web/after.png")
after = cv2.resize(after, (conf.shape[1], conf.shape[0]), interpolation=cv2.INTER_AREA)
a = conf[..., 3:4].astype(np.float32) / 255.0
over = after.astype(np.float32) * (1 - a) + conf[..., :3].astype(np.float32) * a
cv2.imwrite("demo_web/overlay_conf.png", over.astype(np.uint8))
print("wrote overlay_conf.png", over.shape)