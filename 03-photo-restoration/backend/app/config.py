from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "1"
GPU_LOCK_ID = 42


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("PHOTO_DATA", str(ROOT / "data"))))
    db_url: str = field(default_factory=lambda: _env("PHOTO_DB_URL", ""))
    schema_version: str = SCHEMA_VERSION

    @property
    def artifact_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def resolved_db_url(self) -> str:
        return self.db_url or f"sqlite:///{self.data_dir / 'app.db'}"

    def ensure(self) -> None:
        for p in (self.data_dir, self.artifact_dir, self.upload_dir):
            p.mkdir(parents=True, exist_ok=True)


DEFAULT_PARAMS: dict = {
    "preprocess": {"crop": True, "wb": "gray_world", "wb_strength": 1.0, "preserve_l": True,
                   "trim_border": False, "clip_limit": 200,
                   "crack_hough": True, "crack_auto": False},
    "inpaint": {"dilate": 2, "radius": 3},
    "colorize": {"model": "ddcolor-imgnet", "size": 256},
    # tile=256：比 Real-ESRGAN 默认 512 细一档，换来 tile 级缓存的局部性
    # （整图 6 tile，实测 6.1s/tile；改一小块只重算被碰到的 tile）。512 时整图 2 tile、16.4s/tile，
    # 对 489×694 这类小图一条裂纹跨两块 → 缓存几乎不省时间。
    "sr": {"model": "realesrgan-x4plus", "scale": 2, "tile": 256},
    "composite": {"blotch_fix": True, "blotch_strength": 0.85, "blotch_sigma": 0.10,
                  "blotch_neutral": 0.15, "blotch_neutral_hue": 0.25, "blotch_hue_lock": 1.0, "conf_edge": 4.0, "conf_tau": 10.0,
                  "conf_sat": 22.0,
                  "conf_med": 15, "conf_flat_gain": 1.0, "conf_hue_opp": 1.05, "conf_seam": 0.45,
                  "conf_white": 0.40, "conf_seam_sigma": 14.0, "conf_skin_protect": 0.85,
                  "conf_ui_frac": 0.04, "hint_protect": 0.08,
                  "blotch_hue_multi": True, "hue_peaks": 2, "hue_bc_thresh": 0.55,
                  "hue_dead_min": 5.0, "hue_neutral_skip": 0.0},
    "face": {"model": "gfpgan-v1.4", "id_low": 0.35, "id_high": 0.65, "max_faces": 4, "enabled": True,
             "color_fix": True, "lift": 0.55, "target_L": 63.0, "skin_strength": 0.75,
             "hair_strength": 0.55, "feather": 0.06},
    "post": {"skin": 0.15, "chroma_clip": 60.0, "balance": 0.10, "enabled": True,
             "flat_unify": 0.55, "flat_thresh": 0.6, "unify_sigma": 0.06,
             "white_lo": 78.0, "white_hi": 92.0, "white_anchor": [0.0, 6.0],
             "hl_taper": True, "conf_taper": 0.35},
}


def default_params() -> dict:
    return json.loads(json.dumps(DEFAULT_PARAMS))


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
