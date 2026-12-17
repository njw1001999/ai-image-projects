"""单卡全局串行。

注意：这是**全局**一把锁，不是每个模型队列一把。四个队列各自 concurrency=1
仍然会让四个模型进程同时抢显存，直接 OOM。所有 stage 在执行推理前都必须拿这把锁。
"""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

from .config import GPU_LOCK_ID
from .db import DB


@contextlib.contextmanager
def gpu_slot(db: DB, data_dir: Path):
    if db.is_pg:
        import psycopg

        conn = psycopg.connect(db.url, autocommit=True)
        try:
            conn.execute("SELECT pg_advisory_lock(%s)", (GPU_LOCK_ID,))
            yield
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (GPU_LOCK_ID,))
            conn.close()
        return

    lock_path = Path(data_dir) / "gpu.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            if sys.platform == "win32":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)