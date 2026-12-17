import sys, sqlite3, shutil
sys.path.insert(0, "backend")
from app.config import Settings
from app.storage import ArtifactStore

s = Settings(); st = ArtifactStore(s.artifact_dir)
con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", ""))); con.row_factory = sqlite3.Row
tid = con.execute("select id from tasks order by rowid desc limit 1").fetchone()["id"]
key = con.execute("select output_key from stage_runs where task_id=? and stage='composite' and status='done' order by id desc limit 1", (tid,)).fetchone()["output_key"]
for name in ("confidence.png", "preview.png"):
    dst = "demo_web/" + ("confidence.png" if name.startswith("confidence") else "composite.png")
    shutil.copy(st.path(key) / name, dst)
    print("copied", dst)