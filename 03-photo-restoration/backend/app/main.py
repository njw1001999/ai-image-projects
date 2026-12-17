from __future__ import annotations

import base64
import hashlib
import io
import json
import threading

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageDraw, ImageOps
from pydantic import BaseModel, Field

from .config import SCHEMA_VERSION, Settings, default_params
from .cracks import MASK_WIDTH, extend_to_bounds
from .db import DB
from .detect import detect_faces
from .geometry import canonical_mask_to_source
from .lab import imread_rgb, rgb_to_lab
from .orchestrator import ORDER, add_hints, advance, create_task, finalize, run_task_inline
from .semantic import check_patches, check_patches_clip, overlay_png
from .stages import make_ctx
from .storage import ArtifactStore

MAX_PIXELS = 40_000_000
RUN_LOCK = threading.Lock()


class HintPoint(BaseModel):
    x: float
    y: float
    color: str = Field(pattern=r"^#?[0-9a-fA-F]{3,6}$")


class HintRequest(BaseModel):
    points: list[HintPoint]
    replace: bool = True


class ColorFixRequest(BaseModel):
    """自动修复色斑：只改 composite 的参数，命中上游缓存，秒级返回。"""
    strength: float = Field(default=0.9, ge=0.0, le=1.0)
    enabled: bool = True


class SemanticRequest(BaseModel):
    """语义颜色校验：默认关闭，用户点按钮才跑；不重算任何上游阶段。"""
    grid: int = Field(default=16, ge=4, le=64)
    tol: float = Field(default=6.0, ge=0.0, le=40.0)
    backend: str = Field(default="template", pattern="^(template|clip)$")


class CrackConfirmRequest(BaseModel):
    """确认「疑似裂纹」候选：ids 为空 = 全部确认。确认后并入 user_mask 重跑 inpaint 下游。"""
    ids: list[int] | None = None


class PreprocessRequest(BaseModel):
    """预处理开关：自动裁边（切相框伪影）/ 裂纹候选自动并入掩码。"""
    trim_border: bool | None = None
    crack_auto: bool | None = None


def normalize_upload(data: bytes) -> bytes:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.width * img.height > MAX_PIXELS:
        raise HTTPException(413, f"image too large: {img.width}x{img.height}")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.ensure()
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    ctx = make_ctx(db, store, default_params(), settings.data_dir)

    app = FastAPI(title="老照片修复与彩色化", version="0.1.0")
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
    )

    def run_task(task_id: str) -> None:
        with RUN_LOCK:
            run_task_inline(ctx, task_id)
            finalize(ctx, task_id)

    def require_task(task_id: str) -> dict:
        task = db.get_task(task_id)
        if not task:
            raise HTTPException(404, "task not found")
        return task

    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "schema": SCHEMA_VERSION,
            "db": settings.resolved_db_url,
            "adapters": {k: v.info.__dict__ for k, v in ctx.adapters.items()},
            "stats": db.stats(),
        }

    @app.post("/api/tasks")
    async def create(background: BackgroundTasks, file: UploadFile = File(...),
                     params: str | None = Form(default=None)):
        raw = await file.read()
        if not raw:
            raise HTTPException(400, "empty file")
        png = normalize_upload(raw)
        overrides = json.loads(params) if params else {}
        task_id = create_task(db, store, png, file.filename or "upload.png", overrides)
        advance(ctx, task_id)
        background.add_task(run_task, task_id)
        return {"task_id": task_id, "stages": ORDER}

    @app.post("/api/tasks/{task_id}/run")
    def run_sync(task_id: str):
        require_task(task_id)
        advance(ctx, task_id)
        run_task(task_id)
        return task_payload(task_id)

    @app.get("/api/tasks/{task_id}")
    def get_task(task_id: str):
        return task_payload(task_id)

    @app.get("/api/tasks/{task_id}/stages")
    def stages(task_id: str):
        require_task(task_id)
        out = []
        for r in db.runs(task_id):
            out.append({
                "stage": r["stage"], "status": r["status"], "attempts": r["attempts"],
                "key": r["input_key"], "output_key": r["output_key"],
                "started_at": r["started_at"], "ended_at": r["ended_at"], "err": r["err"],
            })
        return {"stages": out}

    @app.get("/api/tasks/{task_id}/result.png")
    def result(task_id: str):
        task = require_task(task_id)
        if not task.get("result_key"):
            raise HTTPException(409, "result not ready")
        path = store.path(task["result_key"]) / "image.png"
        if not path.exists():
            raise HTTPException(404, "artifact missing")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/tasks/{task_id}/original.png")
    def original(task_id: str):
        require_task(task_id)
        run = db.latest_done(task_id, "preprocess")
        if not run:
            raise HTTPException(409, "preprocess not ready")
        return FileResponse(store.path(run["output_key"]) / "image.png", media_type="image/png",
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/tasks/{task_id}/stage/{stage}.png")
    def stage_image(task_id: str, stage: str):
        require_task(task_id)
        if stage not in ORDER:
            raise HTTPException(400, "unknown stage")
        run = db.latest_done(task_id, stage)
        if not run:
            raise HTTPException(409, f"{stage} not ready")
        name = "preview.png" if stage == "composite" else "image.png"
        path = store.path(run["output_key"]) / name
        if not path.exists():
            raise HTTPException(404, "artifact missing")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/tasks/{task_id}/mask_overlay.png")
    def mask_overlay(task_id: str):
        require_task(task_id)
        run = db.latest_done(task_id, "preprocess")
        if not run:
            raise HTTPException(409, "preprocess not ready")
        key = run["output_key"]
        img = Image.open(io.BytesIO(store.read_bytes(key, "image.png"))).convert("RGB")
        mask = Image.open(io.BytesIO(store.read_bytes(key, "mask.png"))).convert("L")
        red = Image.new("RGB", img.size, (255, 40, 40))
        alpha = mask.point(lambda p: 150 if p > 127 else 0)
        overlay = Image.composite(red, img, alpha)
        buf = io.BytesIO()
        overlay.save(buf, "PNG")
        return Response(content=buf.getvalue(), media_type="image/png",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/tasks/{task_id}/confidence.png")
    def confidence(task_id: str):
        require_task(task_id)
        run = db.latest_done(task_id, "composite")
        if not run:
            raise HTTPException(409, "composite not ready")
        path = store.path(run["output_key"]) / "confidence.png"
        if not path.exists():
            raise HTTPException(404, "confidence map missing")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/tasks/{task_id}/colorfix")
    def colorfix(task_id: str, req: ColorFixRequest, background: BackgroundTasks):
        """自动修复色斑：调 composite 的抑制强度，重算 composite→face→post 三个轻阶段。"""
        task = require_task(task_id)
        if not db.latest_done(task_id, "sr"):
            raise HTTPException(409, "pipeline not ready")
        params = task["params"]
        params.setdefault("composite", {}).update({
            "blotch_fix": bool(req.enabled), "blotch_strength": float(req.strength)})
        db.update_task(task_id, params=json.dumps(params, ensure_ascii=False),
                       version=task["version"] + 1)
        acted = advance(ctx, task_id)
        background.add_task(run_task, task_id)
        return {"version": task["version"] + 1, "enqueued": [a["stage"] for a in acted],
                "confidence": store.meta(db.latest_done(task_id, "composite")["output_key"]).get("confidence")}

    @app.post("/api/tasks/{task_id}/semantic")
    def semantic(task_id: str, req: SemanticRequest):
        """语义颜色校验（按需）：跑在最终图 `post` 上，只读不写流水线。

        缓存键 = 后处理产物 key + 网格/阈值/后端，所以同一张图反复点只会读缓存；
        换 hint 之后 post key 变了，报告自然跟着重算。
        """
        task = require_task(task_id)
        if not task.get("result_key"):
            raise HTTPException(409, "result not ready")
        post_key = task["result_key"]
        payload = json.dumps({"post": post_key, "grid": req.grid, "tol": req.tol,
                              "backend": req.backend}, sort_keys=True)
        key = f"semantic:{SCHEMA_VERSION}:{hashlib.sha256(payload.encode()).hexdigest()[:20]}"

        if store.exists(key):
            report = json.loads(store.read_bytes(key, "report.json"))
            png = store.read_bytes(key, "overlay.png")
            return {**report, "cached": True,
                    "overlay": "data:image/png;base64," + base64.b64encode(png).decode()}

        rgb = imread_rgb(store.path(post_key) / "image.png")
        lab = rgb_to_lab(rgb)
        # 有人脸 → 用人像材质先验 + 肤色轨迹；没脸 → 通用材质表
        boxes = detect_faces(lab[..., 0], min_size=int(min(lab.shape[:2]) * 0.05))
        report = None
        if req.backend == "clip":
            report = check_patches_clip(rgb, grid=req.grid, tol=req.tol)
        if report is None:            # 没装 transformers / 没权重 → 模板兜底，写明后端
            report = check_patches(lab, grid=req.grid, tol=req.tol, face_boxes=boxes)
        png = overlay_png(rgb, report)
        store.put(key, files={"report.json": json.dumps(report, ensure_ascii=False).encode(),
                              "overlay.png": png})
        return {**report, "cached": False,
                "overlay": "data:image/png;base64," + base64.b64encode(png).decode()}

    @app.post("/api/tasks/{task_id}/hints")
    def hints(task_id: str, req: HintRequest, background: BackgroundTasks):
        task = require_task(task_id)
        if not db.latest_done(task_id, "inpaint"):
            raise HTTPException(409, "pipeline not ready for hints")
        add_hints(ctx, task_id, [p.model_dump() for p in req.points], replace=req.replace)
        acted = advance(ctx, task_id)
        background.add_task(run_task, task_id)
        return {"version": task["version"] + 1, "enqueued": [a["stage"] for a in acted]}

    @app.post("/api/tasks/{task_id}/mask")
    async def upload_mask(task_id: str, background: BackgroundTasks, file: UploadFile = File(...)):
        require_task(task_id)
        pre = db.latest_done(task_id, "preprocess")
        if not pre:
            raise HTTPException(409, "preprocess not ready")
        mask = Image.open(io.BytesIO(await file.read())).convert("L")
        meta = store.meta(pre["output_key"])
        w, h = meta["size"]
        if mask.size != (w, h):
            raise HTTPException(400, f"mask must be {w}x{h}, got {mask.size}")
        # 前端画布是当前 canonical；落盘统一换成源图坐标系（整张原图大小的画幅，
        # 把这份 canonical 掩码贴到 crop_rect 处），meta 标 frame="source"。
        # 之后开/关裁边，inpaint 都用 geometry.source_mask_to_canonical 按当前
        # crop_rect 裁一次即可对齐，不再依赖“画掩码时那一代 canonical”的尺寸。
        rect = meta.get("crop_rect") or [0, 0, w, h]
        orig_w, orig_h = (meta.get("orig_size") or [w, h])[:2]
        src_arr = canonical_mask_to_source(np.asarray(mask, dtype=np.uint8), rect, (orig_w, orig_h))
        buf = io.BytesIO()
        Image.fromarray(src_arr).save(buf, "PNG")
        blob = buf.getvalue()
        key = f"mask:{SCHEMA_VERSION}:{hashlib.sha256(blob).hexdigest()[:20]}"
        store.put(key, files={"mask.png": blob},
                  meta={"size": [int(orig_w), int(orig_h)], "frame": "source", "crop_rect": rect})
        task = db.get_task(task_id)
        params = task["params"]
        params["user_mask"] = key
        db.update_task(task_id, params=json.dumps(params, ensure_ascii=False), version=task["version"] + 1)
        acted = advance(ctx, task_id)
        background.add_task(run_task, task_id)
        return {"mask_key": key, "enqueued": [a["stage"] for a in acted]}

    @app.get("/api/tasks/{task_id}/cracks.png")
    def cracks_overlay(task_id: str):
        """「疑似裂纹」图层：预处理原图 + 橙色候选线段（编号圆点），只读不重算。"""
        require_task(task_id)
        pre = db.latest_done(task_id, "preprocess")
        if not pre:
            raise HTTPException(409, "preprocess not ready")
        path = store.path(pre["output_key"]) / "cracks_overlay.png"
        if not path.exists():
            raise HTTPException(404, "no crack layer")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/tasks/{task_id}/cracks")
    def cracks_json(task_id: str):
        require_task(task_id)
        pre = db.latest_done(task_id, "preprocess")
        if not pre:
            raise HTTPException(409, "preprocess not ready")
        return (store.meta(pre["output_key"]).get("cracks") or {"n": 0, "candidates": []})

    @app.post("/api/tasks/{task_id}/cracks/confirm")
    def cracks_confirm(task_id: str, req: CrackConfirmRequest, background: BackgroundTasks):
        """用户在前端「疑似裂纹」图层点确认：把选中候选画进 user_mask（与已有掩码取并集）重跑。"""
        task = require_task(task_id)
        pre = db.latest_done(task_id, "preprocess")
        if not pre:
            raise HTTPException(409, "preprocess not ready")
        meta = store.meta(pre["output_key"])
        cands = (meta.get("cracks") or {}).get("candidates") or []
        sel = cands if req.ids is None else [c for c in cands if c["id"] in set(req.ids)]
        if not sel:
            raise HTTPException(400, "no crack candidates to confirm")
        w, h = meta["size"]
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        for c in sel:
            p0, p1 = c["points"]
            q0, q1 = extend_to_bounds(p0, p1, w, h)
            draw.line([tuple(q0), tuple(q1)], fill=255, width=MASK_WIDTH)  # 21px + 两端延到画幅边
        # 同上：候选画在当前 canonical 上，落盘前换成源图坐标画幅，和 /mask 共用一套 frame="source"
        rect = meta.get("crop_rect") or [0, 0, w, h]
        orig_w, orig_h = (meta.get("orig_size") or [w, h])[:2]
        cur = canonical_mask_to_source(np.asarray(mask, dtype=np.uint8), rect, (orig_w, orig_h))
        old = (task.get("params") or {}).get("user_mask")
        if old and store.exists(old):
            om = store.meta(old)
            prev = np.asarray(Image.open(io.BytesIO(store.read_bytes(old, "mask.png"))).convert("L"), np.uint8)
            prev_src = None
            if om.get("frame") == "source" and prev.shape[:2] == (orig_h, orig_w):
                prev_src = prev
            elif om.get("crop_rect") and prev.shape[1] > 0:
                # 兼容旧 artifact（当时存的是旧 canonical 坐标）：先放回源图坐标再取并集
                prev_src = canonical_mask_to_source(prev, om["crop_rect"], (orig_w, orig_h))
            elif prev.shape[:2] == (orig_h, orig_w):
                prev_src = prev
            if prev_src is not None:
                cur = np.maximum(cur, prev_src)
        buf = io.BytesIO()
        Image.fromarray(cur).save(buf, "PNG")
        blob = buf.getvalue()
        key = f"mask:{SCHEMA_VERSION}:{hashlib.sha256(blob).hexdigest()[:20]}"
        store.put(key, files={"mask.png": blob}, meta={"size": [int(orig_w), int(orig_h)], "frame": "source",
                                                       "crop_rect": rect,
                                                       "from_cracks": [c["id"] for c in sel]})
        params = task["params"]
        params["user_mask"] = key
        db.update_task(task_id, params=json.dumps(params, ensure_ascii=False), version=task["version"] + 1)
        acted = advance(ctx, task_id)
        background.add_task(run_task, task_id)
        return {"mask_key": key, "confirmed": [c["id"] for c in sel],
                "version": task["version"] + 1, "enqueued": [a["stage"] for a in acted]}

    @app.post("/api/tasks/{task_id}/preprocess")
    def preprocess_params(task_id: str, req: PreprocessRequest, background: BackgroundTasks):
        """预处理开关（自动裁边 / 裂纹候选自动并入）：改 preprocess 参数，重算 key 变化的阶段。"""
        task = require_task(task_id)
        p = task["params"].setdefault("preprocess", {})
        changed = []
        if req.trim_border is not None and bool(p.get("trim_border", False)) != req.trim_border:
            p["trim_border"] = bool(req.trim_border)
            changed.append("trim_border")
        if req.crack_auto is not None and bool(p.get("crack_auto", False)) != req.crack_auto:
            p["crack_auto"] = bool(req.crack_auto)
            changed.append("crack_auto")
        if not changed:
            return {"version": task["version"], "enqueued": []}
        db.update_task(task_id, params=json.dumps(task["params"], ensure_ascii=False),
                       version=task["version"] + 1)
        acted = advance(ctx, task_id)
        background.add_task(run_task, task_id)
        return {"version": task["version"] + 1, "changed": changed,
                "enqueued": [a["stage"] for a in acted]}

    def task_payload(task_id: str) -> dict:
        task = require_task(task_id)
        runs = db.runs(task_id)
        latest: dict[str, dict] = {}
        for r in runs:
            if r["status"] == "done":
                latest[r["stage"]] = r
        timings = {}
        for r in runs:
            if r["started_at"] and r["ended_at"]:
                from datetime import datetime

                t0 = datetime.fromisoformat(r["started_at"])
                t1 = datetime.fromisoformat(r["ended_at"])
                timings.setdefault(r["stage"], []).append(round((t1 - t0).total_seconds() * 1000))
        return {
            "task_id": task_id,
            "state": task["state"],
            "version": task["version"],
            "params": task["params"],
            "result_key": task["result_key"],
            "error": task["error"],
            "done_stages": [s for s in ORDER if s in latest],
            # 前端缓存键用 artifact key（内容哈希）而不是 task.version：version 在重算开始时就 +1，
            # 此时新产物还没算完，用 ?v=version 会把上一代图缓存到新 URL 上（切裁边后画布仍显示旧尺寸）。
            "outputs": {s: latest[s]["output_key"] for s in ORDER if s in latest},
            "progress": round(len([s for s in ORDER if s in latest]) / len(ORDER), 3),
            "timings_ms": timings,
            "faces": (store.meta(latest["face"]["output_key"]).get("faces") if "face" in latest else []),
            "confidence": (store.meta(latest["composite"]["output_key"]).get("confidence")
                           if "composite" in latest else None),
            "sr_tiles": (store.meta(latest["sr"]["output_key"]).get("tiles") if "sr" in latest else None),
            "cracks": (store.meta(latest["preprocess"]["output_key"]).get("cracks")
                       if "preprocess" in latest else None),
            "trim": (store.meta(latest["preprocess"]["output_key"]).get("trim")
                     if "preprocess" in latest else None),
            "crop_rect": (store.meta(latest["preprocess"]["output_key"]).get("crop_rect")
                          if "preprocess" in latest else None),
            "orig_size": (store.meta(latest["preprocess"]["output_key"]).get("orig_size")
                          if "preprocess" in latest else None),
            "adapters": {k: v.info.__dict__ for k, v in ctx.adapters.items()},
        }

    return app


app = create_app()