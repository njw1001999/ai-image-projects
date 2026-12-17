"""清空内容寻址缓存与任务库。

切 stub/real、换权重、改 adapter 实现之后都应该跑一次；正常情况下不跑也不会
命中错产物（key 里已含 mode/model_ver/weights_sha），这里只是回收磁盘并清任务。
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main() -> None:
    removed = []
    for p in [DATA / "artifacts", DATA / "app.db", DATA / "app.db-wal", DATA / "app.db-shm", DATA / "gpu.lock"]:
        if p.is_dir():
            shutil.rmtree(p)
            removed.append(str(p))
        elif p.exists():
            p.unlink()
            removed.append(str(p))
    print("removed:", ", ".join(removed) or "nothing")


if __name__ == "__main__":
    main()