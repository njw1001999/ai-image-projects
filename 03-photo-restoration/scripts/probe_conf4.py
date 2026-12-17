import sys, sqlite3, cv2, numpy as np
sys.path.insert(0, "backend")
from app.config import Settings
from app.storage import ArtifactStore
from app.colorfix import _blur, _grad_mag

s = Settings(); store = ArtifactStore(s.artifact_dir)
con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", ""))); con.row_factory = sqlite3.Row
tid = con.execute("select id from tasks order by rowid desc limit 1").fetchone()["id"]
r = con.execute("select output_key from stage_runs where task_id=? and stage='colorize' and status='done' order by id desc limit 1", (tid,)).fetchone()
ab = store.get(r["output_key"], "ab").astype(np.float32)
L = store.get(r["output_key"], "l_low").astype(np.float32)
h, w = L.shape

energy = _blur(_grad_mag(L), 1.5)
flat = np.exp(-(energy / 2.2 * 2.0) ** 2)
trust = np.clip(1.0 - flat, 0, 1) ** 2          # 平方：只有明确有结构才当证据

for sig_ratio in (0.18, 0.28, 0.40):
    sig = sig_ratio * max(h, w)
    num = np.stack([_blur(ab[..., 0] * trust, sig), _blur(ab[..., 1] * trust, sig)], -1)
    den = _blur(trust, sig)[..., None] + 1e-6
    prior = num / den
    dev = np.linalg.norm(ab - prior, axis=-1)
    x0 = int(0.70 * w)
    print(f"sig={sig_ratio}: prior band=({prior[:,x0:][...,0].mean():.1f},{prior[:,x0:][...,1].mean():.1f})"
          f"  dev band={dev[:,x0:].mean():.1f}  dev left={dev[:,:int(.3*w)].mean():.1f}"
          f"  dev tex={dev[trust>0.5].mean():.1f}  dev smooth={dev[trust<0.2].mean():.1f}")

sig = 0.28 * max(h, w)
num = np.stack([_blur(ab[..., 0] * trust, sig), _blur(ab[..., 1] * trust, sig)], -1)
prior = num / (_blur(trust, sig)[..., None] + 1e-6)
np.save("demo_web/_prior_far.npy", prior)
from app.lab import lab_to_rgb
cv2.imwrite("demo_web/_prior_far.png", cv2.cvtColor((np.clip(lab_to_rgb(np.stack([L, prior[...,0], prior[...,1]], -1)),0,1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR))