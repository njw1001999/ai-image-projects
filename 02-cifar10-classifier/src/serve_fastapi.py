"""FastAPI 推理服务：单图/批量预测，返回 Top-5 与延迟统计。

启动：
    uvicorn src.serve_fastapi:app --host 127.0.0.1 --port 8000
调用：
    curl -X POST http://127.0.0.1:8000/predict -F "file=@cat.png"
"""
from __future__ import annotations

import io
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from torchvision import transforms

from evaluate import load_checkpoint
from train import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "outputs_v5" / "best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TF = transforms.Compose([
    transforms.Resize(32, antialias=True),
    transforms.CenterCrop(32),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])

state = {"model": None, "latencies": []}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    model, _ = load_checkpoint(CKPT, DEVICE)
    model.eval()
    state["model"] = model
    yield


app = FastAPI(title="CIFAR-10 分类服务", lifespan=lifespan)


def to_tensor(img: Image.Image) -> torch.Tensor:
    return TF(img.convert("RGB")).unsqueeze(0).to(DEVICE)


@torch.no_grad()
def infer(batch: torch.Tensor) -> np.ndarray:
    logits = state["model"](batch)
    probs = F.softmax(logits.float(), 1)
    if batch.size(0) > 0:
        probs = (probs + F.softmax(state["model"](torch.flip(batch, dims=[3])).float(), 1)) / 2
    return probs.cpu().numpy()


@app.get("/health")
def health():
    lat = state["latencies"]
    p99 = float(np.percentile(lat, 99)) if lat else 0.0
    return {"status": "ok", "device": str(DEVICE), "requests": len(lat), "p99_ms": round(p99, 2)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read()))
    x = to_tensor(img)
    t0 = time.perf_counter()
    probs = infer(x)[0]
    ms = (time.perf_counter() - t0) * 1000
    state["latencies"].append(ms)
    top = probs.argsort()[::-1][:5]
    return {
        "top1": CLASS_NAMES[top[0]],
        "confidence": round(float(probs[top[0]]), 4),
        "top5": [{"class": CLASS_NAMES[i], "prob": round(float(probs[i]), 4)} for i in top],
        "latency_ms": round(ms, 2),
    }


@app.post("/predict_batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    imgs = [Image.open(io.BytesIO(await f.read())) for f in files]
    batch = torch.cat([to_tensor(i) for i in imgs])
    t0 = time.perf_counter()
    probs = infer(batch)
    ms = (time.perf_counter() - t0) * 1000
    state["latencies"].extend([ms / len(imgs)] * len(imgs))
    out = []
    for p in probs:
        top = p.argsort()[::-1][:5]
        out.append({
            "top1": CLASS_NAMES[top[0]],
            "confidence": round(float(p[top[0]]), 4),
            "top5": [{"class": CLASS_NAMES[k], "prob": round(float(p[k]), 4)} for k in top],
        })
    return {"results": out, "batch_size": len(imgs), "latency_ms": round(ms, 2), "per_image_ms": round(ms / len(imgs), 2)}