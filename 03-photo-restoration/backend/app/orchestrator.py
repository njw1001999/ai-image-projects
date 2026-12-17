"""编排：内容寻址 + 缓存命中 + 统一派发。

advance() 是唯一决定"下一步跑什么"的地方：
1. 按拓扑序找依赖齐全的阶段；
2. 用父产物 key + 参数（含 hint 集、用户掩码）算内容 key；
3. key 已存在 artifact → 直接落 done（跨任务缓存命中）；已有 run → 跳过；否则入队。
重试、换 hint、换掩码都只是让 key 变化，不需要额外的失效逻辑。
"""
from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

from .config import SCHEMA_VERSION, default_params
from .db import DB
from .geometry import canonical_to_source_points
from .hints import HINT_VERSION
from .stages import DAG, STAGES, Ctx
from .storage import ArtifactStore, make_key
from .versioning import code_hash

ORDER = ["preprocess", "inpaint", "sr", "colorize", "composite", "face", "post"]


def _ancestors() -> dict[str, set[str]]:
    """每个阶段的所有上游（传递闭包），用于避免“半代产物”被下游拼在一起。"""
    memo: dict[str, set[str]] = {}

    def rec(s: str) -> set[str]:
        if s not in memo:
            acc: set[str] = set()
            for p in DAG[s]:
                acc.add(p)
                acc |= rec(p)
            memo[s] = acc
        return memo[s]

    return {s: rec(s) for s in DAG}


ANCESTORS = _ancestors()


ADAPTER_STAGES = {"inpaint", "colorize", "sr", "face"}


def stage_params(params: dict, stage: str, adapter_version: str | None = None) -> dict:
    p = dict(params.get(stage, {}))
    if stage == "inpaint":
        p["user_mask"] = params.get("user_mask")
    if stage == "colorize":
        hints = params.get("hints") or []
        p["hints_hash"] = hashlib.sha256(
            json.dumps(hints, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
        p["hint_algo"] = HINT_VERSION
    if stage in ADAPTER_STAGES and adapter_version:
        p["_adapter"] = adapter_version  # 换权重/换 stub 实现必须让 key 失效
    p["_code"] = code_hash(stage)  # 代码内容哈希：改实现即改 key，不再依赖手工 bump
    return p


def save_source(store: ArtifactStore, data: bytes, filename: str) -> str:
    digest = hashlib.sha256(data).hexdigest()[:24]
    key = f"source:{SCHEMA_VERSION}:{digest}"
    if not store.exists(key):
        store.put(key, files={"source.png": data}, meta={"filename": filename, "bytes": len(data)})
    return key


def create_task(db: DB, store: ArtifactStore, data: bytes, filename: str, overrides: dict | None = None) -> str:
    params = default_params()
    params.update({"user_mask": None, "hints": []})
    for group, values in (overrides or {}).items():
        if group in params and isinstance(params[group], dict):
            params[group].update(values)
        else:
            params[group] = values
    task_id = uuid.uuid4().hex
    source = save_source(store, data, filename)
    db.create_task(task_id, source, params)
    return task_id


def _input_key(stage: str, params: dict, deps: dict[str, str], source_key: str | None,
               adapter_version: str | None = None) -> tuple[str, dict[str, str]]:
    inputs = dict(deps)
    if stage == "preprocess":
        inputs = {"source": source_key or ""}
    return make_key(stage, SCHEMA_VERSION, inputs, stage_params(params, stage, adapter_version)), inputs


def advance(ctx: Ctx, task_id: str) -> list[dict]:
    task = ctx.db.get_task(task_id)
    if not task:
        return []
    params = task["params"]
    actions: list[dict] = []
    # 若某个上游还在排队/运行，先不派发它的下游：否则会出现“新 sr + 旧 colorize”这类
    # 半代组合被算成合法 key 并执行（例如 composite 用新 sr 的尺寸配旧 sr 的 ab_h，
    # 到 face 阶段才因尺寸不一致崩掉）。上游完成后下一轮 advance 会自然派发。
    pending = {r["stage"] for r in ctx.db.q(
        "SELECT DISTINCT stage FROM stage_runs WHERE task_id=? AND status IN ('queued','running')",
        (task_id,), fetch="all")}
    for stage in ORDER:
        if any(p in pending for p in ANCESTORS[stage]):
            continue
        if any(not ctx.db.latest_done(task_id, p) for p in DAG[stage]):
            continue
        deps = {p: ctx.db.latest_done(task_id, p)["output_key"] for p in DAG[stage]}
        key, inputs = _input_key(stage, params, deps, task["source_key"],
                                 ctx.adapters[stage].fingerprint() if stage in ctx.adapters else None)
        if ctx.db.has_run(task_id, stage, key):
            continue
        if ctx.store.exists(key):
            ctx.db.mark_done_direct(task_id, stage, key, inputs, key)
            ctx.db.add_artifact(key, task_id, stage, str(ctx.store.path(key)), ctx.store.meta(key))
            actions.append({"stage": stage, "action": "cache_hit", "key": key})
            continue
        ctx.db.enqueue(task_id, stage, key, inputs)
        pending.add(stage)   # 本轮刚入队的阶段也要挡住它的下游，避免同轮拼半代 key
        actions.append({"stage": stage, "action": "enqueued", "key": key})
    if any(a["action"] == "enqueued" for a in actions):
        ctx.db.update_task(task_id, state="running")
    return actions


def _parents(stage: str) -> list[str]:
    return DAG[stage]


def execute(ctx: Ctx, run: dict) -> dict:
    stage = run["stage"]
    task = ctx.db.get_task(run["task_id"])
    ctx.params = task["params"]  # 每个任务自己的参数（hint / 掩码 / 模型选择）
    deps = json.loads(run["deps"])
    key, meta = STAGES[stage](ctx, task, run, deps)
    ctx.db.complete(run["id"], key)
    ctx.db.add_artifact(key, run["task_id"], stage, str(ctx.store.path(key)), meta or {})
    return {"stage": stage, "key": key, "meta": meta}


def finalize(ctx: Ctx, task_id: str) -> dict:
    task = ctx.db.get_task(task_id)
    runs = ctx.db.runs(task_id)
    if not runs:
        return task
    if any(r["status"] in ("queued", "running") for r in runs):
        return task  # 还有新版本在跑，不能提前标记完成
    if any(r["status"] == "dead" for r in runs):
        ctx.db.update_task(task_id, state="failed", error="stage dead")
        return ctx.db.get_task(task_id)
    post = ctx.db.latest_done(task_id, "post")
    if post:
        ctx.db.update_task(task_id, state="done", result_key=post["output_key"], error=None)
    return ctx.db.get_task(task_id)


def run_task_inline(ctx: Ctx, task_id: str, max_steps: int = 64) -> dict:
    for _ in range(max_steps):
        advance(ctx, task_id)
        queued = ctx.db.q(
            "SELECT id FROM stage_runs WHERE task_id=? AND status='queued' ORDER BY id",
            (task_id,), fetch="all")
        if not queued:
            break
        for row in queued:
            run = ctx.db.claim_one(int(row["id"]))
            if not run:
                continue
            try:
                execute(ctx, run)
            except Exception as exc:  # noqa: BLE001
                ctx.db.fail(run["id"], f"{type(exc).__name__}: {exc}")
                advance(ctx, task_id)
    return finalize(ctx, task_id)


def add_hints(ctx: Ctx, task_id: str, points: list[dict], replace: bool = True) -> dict:
    """points 用当前 canonical 画布坐标（前端点选坐标）；落库统一换成源图坐标系。

    和掩码同一套约定：params["hints"] 存的是源图坐标，供 colorize / composite 消费时
    按当前 preprocess 的 crop_rect 用 geometry.source_to_canonical_points 换算回
    canonical。所以开/关裁边之后，同一批 hint 仍落在同一语义位置，不需要额外偏移补丁。
    """
    task = ctx.db.get_task(task_id)
    params = task["params"]
    clean = [{"x": float(p["x"]), "y": float(p["y"]), "color": str(p["color"])} for p in points]
    pre = ctx.db.latest_done(task_id, "preprocess")
    rect = ctx.store.meta(pre["output_key"]).get("crop_rect") if pre else None
    if clean and rect:
        src_pts = canonical_to_source_points([[p["x"], p["y"]] for p in clean], rect)
        for p, xy in zip(clean, src_pts):
            p["x"], p["y"] = round(float(xy[0]), 2), round(float(xy[1]), 2)
    params["hints"] = clean if replace else (params.get("hints") or []) + clean
    ctx.db.update_task(task_id, params=json.dumps(params, ensure_ascii=False), version=task["version"] + 1)
    return params