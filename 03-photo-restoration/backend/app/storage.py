"""内容寻址 artifact store。

key = "{stage}:{schema}:{sha256(输入 key 集合 + 规范化参数)[:24]}"
同一个 key 必然对应同一份输入与参数，所以"命中"是天然安全的，不需要额外版本表。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


def make_key(stage: str, schema: str, inputs: dict[str, str], params: dict, extra: dict | None = None) -> str:
    payload = json.dumps(
        {"stage": stage, "inputs": inputs, "params": params, "extra": extra or {}},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"{stage}:{schema}:{digest}"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


class ArtifactStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, key: str) -> Path:
        stage, _, rest = key.partition(":")
        digest = rest.partition(":")[2] or rest  # 去掉 schema 段
        return self.root / _safe(stage) / _safe(digest or "root")

    def path(self, key: str) -> Path:
        return self._dir(key)

    def exists(self, key: str) -> bool:
        return (self._dir(key) / "meta.json").exists()

    def meta(self, key: str) -> dict:
        p = self._dir(key) / "meta.json"
        return json.loads(p.read_text("utf-8")) if p.exists() else {}

    def file(self, key: str, name: str) -> Path:
        p = self._dir(key) / name
        if not p.exists():
            raise FileNotFoundError(f"{key}/{name}")
        return p

    def put(self, key: str, arrays: dict[str, np.ndarray] | None = None,
            files: dict[str, bytes] | None = None, meta: dict | None = None) -> str:
        d = self._dir(key)
        d.mkdir(parents=True, exist_ok=True)
        for name, arr in (arrays or {}).items():
            np.save(d / f"{name}.npy", arr)
        for name, blob in (files or {}).items():
            (d / name).write_bytes(blob)
        payload = dict(meta or {})
        payload.setdefault("key", key)
        (d / "meta.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
        return str(d)

    def get(self, key: str, name: str) -> Any:
        return np.load(self._dir(key) / f"{name}.npy", allow_pickle=False)

    def read_bytes(self, key: str, name: str) -> bytes:
        return (self._dir(key) / name).read_bytes()


class StoreTileCache:
    """SR 分块推断的 tile 级缓存：key = 内容哈希(该 tile 的输入像素 + 模型/尺度/块参数)。

    画笔/裂纹确认只改局部像素时，inpaint 产物里没被改到的 tile 输入逐字节相同 →
    直接命中；被改到的 tile 重算。和 hint 只重算 ab 是同一套「内容寻址」哲学，
    只是把局部性从颜色域推到了空间域。
    """

    def __init__(self, store: ArtifactStore):
        self.store = store
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(tile_u8: np.ndarray, tag: str) -> str:
        h = hashlib.sha256(np.ascontiguousarray(tile_u8).tobytes() + b"|" + tag.encode()).hexdigest()[:24]
        return f"srtile:1:{h}"

    def get(self, key: str) -> np.ndarray | None:
        if self.store.exists(key):
            self.hits += 1
            return self.store.get(key, "tile")
        return None

    def put(self, key: str, tile: np.ndarray, meta: dict | None = None) -> None:
        self.misses += 1
        self.store.put(key, arrays={"tile": tile}, meta=meta or {})