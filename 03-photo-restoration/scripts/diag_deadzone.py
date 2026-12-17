"""死区机制检验：0.6|a_ref|+1 在低对比图上会不会塌缩，塌缩后会不会误伤正常色。

用真实 colorize 输出（vilma）做底，按 scale 缩放色度模拟"低对比老照片"
（整图色度同步变淡、主色调幅度同步变小 —— 这就是 a_ref≈0 的成因）。
对每个 scale 比较四组：
  现状            dead_min=0, neutral_skip=0
  只加死区下限    dead_min=5
  只加近中性跳过  neutral_skip=5
  两者都加
看 hue_opp 命中率、低置信占比、以及抑制后保留了多少色度 (c_keep)。
另注入墨绿块 (a=-11.2,b=9) 检验 ε 是否会让真色斑逃逸。
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np

from app.config import Settings, default_params
from app.colorfix import confidence_map, suppress_blotches
from app.storage import ArtifactStore

CFG = default_params()["composite"]


def load_vilma():
    s = Settings(); st = ArtifactStore(s.artifact_dir)
    con = sqlite3.connect(str(s.resolved_db_url.replace("sqlite:///", "")))
    con.row_factory = sqlite3.Row
    rows = con.execute("select id, source_key from tasks order by rowid desc").fetchall()
    tid = None
    for r in rows:
        try:
            if st.meta(r["source_key"]).get("filename") == "vilma.jpg":
                tid = r["id"]; break
        except Exception:
            pass
    key = con.execute(
        "select output_key from stage_runs where task_id=? and stage='colorize' and status='done' "
        "order by id desc limit 1", (tid,)).fetchone()["output_key"]
    return st.get(key, "ab").astype(np.float32), st.get(key, "l_low").astype(np.float32)


def run_case(ab, L, dead_min=0.0, neutral_skip=0.0, return_parts=False):
    conf, parts, aux = confidence_map(
        L, ab,
        edge_ref=CFG["conf_edge"], tau=CFG["conf_tau"], sat_ref=CFG["conf_sat"],
        med_k=CFG["conf_med"], flat_gain=CFG["conf_flat_gain"],
        pal_w=CFG["conf_hue_opp"], seam_w=CFG["conf_seam"], white_w=CFG["conf_white"],
        seam_sigma=CFG["conf_seam_sigma"], skin_protect=CFG["conf_skin_protect"],
        hue_multi=CFG["blotch_hue_multi"], peak_k=CFG["hue_peaks"],
        bc_thresh=CFG["hue_bc_thresh"], dead_min=dead_min,
        return_aux=True)
    strength = CFG["blotch_strength"] * (0.4 if parts["multi_peak"] else 1.0)
    out = suppress_blotches(ab, conf, strength=strength,
                            sigma_ratio=CFG["blotch_sigma"], neutral_w=CFG["blotch_neutral"],
                            hue_opp=aux["hue_opp"], neutral_hue=CFG["blotch_neutral_hue"],
                            hue_anchor=aux["anchor"],
                            hue_lock=0.0 if parts["multi_peak"] else CFG["blotch_hue_lock"],
                            neutral_skip=neutral_skip)
    C = np.hypot(ab[..., 0], ab[..., 1])
    C2 = np.hypot(out[..., 0], out[..., 1])
    r = {"fire": round(float((aux["hue_opp"] > 0.05).mean()) * 100, 2),
         "lowconf": round(float((conf < 0.35).mean()) * 100, 2),
         "c_keep": round(float(C2.mean() / max(float(C.mean()), 1e-6)), 3),
         "a_ref": parts["a_ref"]}
    if return_parts:
        return r, out, conf, aux, parts
    return r


def main():
    ab0, L0 = load_vilma()
    print("vilma colorize ab:", ab0.shape, " mean|ab|", round(float(np.hypot(ab0[..., 0], ab0[..., 1]).mean()), 2))
    print(f"\n{'scale':>5} {'组':<10} {'a_ref':>6} {'opp_fire%':>9} {'lowconf%':>9} {'c_keep':>7}")
    for scale in (1.0, 0.6, 0.4, 0.25):
        ab = ab0 * scale
        for name, kw in (("现状", {}), ("dead_min", {"dead_min": 5.0}),
                         ("neutral", {"neutral_skip": 5.0}), ("both", {"dead_min": 5.0, "neutral_skip": 5.0})):
            r = run_case(ab, L0, **kw)
            print(f"{scale:>5} {name:<10} {r['a_ref']:>6.1f} {r['fire']:>9} {r['lowconf']:>9} {r['c_keep']:>7}")

    print("\n--- 注入墨绿块 (a=-11.2,b=9, 占 4% 面积) ---")
    h, w = ab0.shape[:2]
    y0, y1, x0, x1 = int(h * 0.35), int(h * 0.55), int(w * 0.70), int(w * 0.90)
    for scale in (1.0, 0.4):
        for name, kw in (("现状", {}), ("dead_min5", {"dead_min": 5.0}), ("both", {"dead_min": 5.0, "neutral_skip": 5.0})):
            ab = (ab0 * scale).copy()
            ab[y0:y1, x0:x1, 0] = -11.2
            ab[y0:y1, x0:x1, 1] = 9.0
            r, out, conf, aux, parts = run_case(ab, L0, return_parts=True, **kw)
            c_b = float(np.hypot(ab[y0:y1, x0:x1, 0], ab[y0:y1, x0:x1, 1]).mean())
            c_a = float(np.hypot(out[y0:y1, x0:x1, 0], out[y0:y1, x0:x1, 1]).mean())
            print(f"  scale={scale:<4} {name:<10} 斑块 hue_opp={aux['hue_opp'][y0:y1, x0:x1].mean():.3f} "
                  f"conf={conf[y0:y1, x0:x1].mean():.3f} |ab| {c_b:.1f}->{c_a:.1f}")


if __name__ == "__main__":
    main()