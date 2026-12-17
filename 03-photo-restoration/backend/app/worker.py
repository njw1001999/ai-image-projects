"""独立 worker：按阶段轮询 DB，拿全局 GPU 锁后执行。

之所以不是每个模型一个 Celery 队列各自跑：那样四个队列会同时消费，
四个模型同时占显存。这里顺序轮询 + 全局锁，单卡天然串行；
真要多卡时把 gpu_slot 换成按卡分片的信号量即可。
"""
from __future__ import annotations

import argparse
import time

from .config import Settings, default_params
from .db import DB
from .gpu import gpu_slot
from .orchestrator import ORDER, advance, execute, finalize
from .stages import make_ctx
from .storage import ArtifactStore


def build_ctx(settings: Settings):
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    ctx = make_ctx(db, store, default_params(), settings.data_dir)
    return db, store, ctx


def loop(settings: Settings, stages: list[str] | None = None, idle_sleep: float = 0.4, once: bool = False) -> None:
    db, store, ctx = build_ctx(settings)
    order = stages or ORDER
    print(f"[worker] db={settings.resolved_db_url}")
    print(f"[worker] stages={','.join(order)}")
    print(f"[worker] adapters=" + ", ".join(f"{k}:{v.info.version}" for k, v in ctx.adapters.items()))
    while True:
        worked = False
        for stage in order:
            run = db.claim(stage)
            if not run:
                continue
            worked = True
            try:
                with gpu_slot(db, settings.data_dir):
                    execute(ctx, run)
                advance(ctx, run["task_id"])
                finalize(ctx, run["task_id"])
            except Exception as exc:  # noqa: BLE001
                status = db.fail(run["id"], f"{type(exc).__name__}: {exc}")
                print(f"[worker] {stage} failed -> {status}: {exc}")
                advance(ctx, run["task_id"])
        if once and not worked:
            return
        if not worked:
            time.sleep(idle_sleep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--stages", default="", help="只跑指定阶段，逗号分隔；用于一模型一容器的部署")
    args = ap.parse_args()
    settings = Settings()
    settings.ensure()
    stages = [s for s in args.stages.split(",") if s] or None
    loop(settings, stages=stages, once=args.once)


if __name__ == "__main__":
    main()