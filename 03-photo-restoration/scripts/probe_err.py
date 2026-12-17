import sys, sqlite3
sys.path.insert(0, "backend")
from app.config import Settings
s = Settings()
con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", ""))); con.row_factory = sqlite3.Row
tid = con.execute("select id, state from tasks order by rowid desc limit 1").fetchone()
print("task", tid["id"], tid["state"])
for r in con.execute("select stage, status, error, output_key from stage_runs where task_id=? order by id", (tid["id"],)):
    print(f"  {r['stage']:<10} {r['status']:<8} {(r['error'] or '')[:400]}")