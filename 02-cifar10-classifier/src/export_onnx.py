"""导出 ONNX（FP32）→ INT8 动态量化 → 体积/延迟/精度对比。

用法：
    python src/export_onnx.py --ckpt outputs_v5/best_model.pth --out-dir outputs_deploy
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from evaluate import load_checkpoint, wilson_ci
from train import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES


def preprocess(images: np.ndarray) -> np.ndarray:
    """uint8 图像 → float32 NCHW 归一化，兼容 NHWC 与 NCHW 输入。"""
    mean = np.array(CIFAR_MEAN, dtype=np.float32)
    std = np.array(CIFAR_STD, dtype=np.float32)
    x = images.astype(np.float32) / 255.0
    if x.ndim == 4 and x.shape[1] == 3 and x.shape[-1] != 3:  # NCHW
        x = (x - mean[:, None, None]) / std[:, None, None]
        return np.ascontiguousarray(x)
    x = (x - mean) / std
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


class ValReader(CalibrationDataReader):
    """用验证集子集做静态量化校准。"""

    def __init__(self, x: np.ndarray, input_name: str, n: int = 500, batch: int = 32):
        self.batches = [x[i : i + batch] for i in range(0, min(n, len(x)), batch)]
        self.input_name = input_name
        self._iter = iter(self.batches)

    def get_next(self):
        batch = next(self._iter, None)
        return {self.input_name: batch} if batch is not None else None


def make_session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_probs(sess: ort.InferenceSession, x: np.ndarray, batch: int = 256) -> np.ndarray:
    name = sess.get_inputs()[0].name
    out = []
    for i in range(0, len(x), batch):
        logits = sess.run(None, {name: x[i : i + batch]})[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        out.append(e / e.sum(axis=1, keepdims=True))
    return np.concatenate(out)


def latency_ms(sess: ort.InferenceSession, x: np.ndarray, warmup: int = 20, runs: int = 200) -> dict:
    name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "mean_ms": round(statistics.mean(times), 2),
        "p50_ms": round(times[len(times) // 2], 2),
        "p99_ms": round(times[int(len(times) * 0.99)], 2),
        "batch": int(x.shape[0]),
    }


def torch_gpu_latency(model, x_np: np.ndarray, runs: int = 100) -> dict:
    if not torch.cuda.is_available():
        return {}
    x = torch.from_numpy(x_np).cuda()
    with torch.no_grad():
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {"mean_ms": round(statistics.mean(times), 2), "p99_ms": round(times[int(len(times) * 0.99)], 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="outputs_v5/best_model.pth")
    parser.add_argument("--out-dir", default="outputs_deploy")
    parser.add_argument("--holdout-npz", default="data/raw/test_holdout.npz")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, ckpt = load_checkpoint(root / args.ckpt, device)
    fp32_path = out_dir / "cifar10_wrn_fp32.onnx"
    int8_path = out_dir / "cifar10_wrn_int8.onnx"

    dummy = torch.randn(1, 3, 32, 32, device=device)
    torch.onnx.export(
        model, dummy, fp32_path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print(f"ONNX FP32 导出完成：{fp32_path.name} {fp32_path.stat().st_size / 1e6:.2f} MB")

    # 精度对齐检查（PyTorch vs ORT）
    val = np.load(root / "data" / "cifar10_full" / "cache.npz")
    x_val = preprocess(val["X_val"])
    y_val = val["y_val"]

    sess_fp32 = make_session(fp32_path)
    p_ort = ort_probs(sess_fp32, x_val)
    with torch.no_grad():
        p_torch = torch.softmax(model(torch.from_numpy(x_val).to(device)).float(), 1).cpu().numpy()
    agree = float((p_ort.argmax(1) == p_torch.argmax(1)).mean())
    max_diff = float(np.abs(p_ort - p_torch).max())
    print(f"ORT vs PyTorch：预测一致率 {agree * 100:.2f}%，最大概率差 {max_diff:.2e}")

    # INT8 静态量化（QDQ，验证集 500 张校准）
    reader = ValReader(x_val, sess_fp32.get_inputs()[0].name, n=500, batch=32)
    quantize_static(
        fp32_path, int8_path, reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        reduce_range=False,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    print(f"INT8 静态量化完成：{int8_path.stat().st_size / 1e6:.2f} MB")
    sess_int8 = make_session(int8_path)

    # 留出集精度
    hold = np.load(root / args.holdout_npz)
    x_h = preprocess(hold["images"])
    y_h = hold["labels"]
    results = {}
    for tag, sess in (("fp32", sess_fp32), ("int8", sess_int8)):
        pred = ort_probs(sess, x_h).argmax(1)
        correct = int((pred == y_h).sum())
        lo, hi = wilson_ci(correct, len(y_h))
        results[tag] = {
            "acc": round(correct / len(y_h), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }
        print(f"{tag.upper()} 留出集：{correct}/{len(y_h)} = {correct / len(y_h) * 100:.2f}% (CI {lo * 100:.2f}–{hi * 100:.2f}%)")

    # 延迟：批 1 / 批 32
    bench = {}
    for tag, sess in (("fp32", sess_fp32), ("int8", sess_int8)):
        bench[tag] = {
            "bs1": latency_ms(sess, x_val[:1], runs=300),
            "bs32": latency_ms(sess, x_val[:32], runs=150),
        }
    gpu = torch_gpu_latency(model, x_val[:1], runs=100)
    gpu_batch = torch_gpu_latency(model, x_val[:32], runs=100)

    def size_mb(p: Path) -> float:
        return round(p.stat().st_size / 1e6, 2)

    summary = {
        "checkpoint": str(args.ckpt),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "size_mb": {"pt_fp32": size_mb(root / args.ckpt), "onnx_fp32": size_mb(fp32_path), "onnx_int8": size_mb(int8_path)},
        "ort_torch_agreement": agree,
        "accuracy_holdout": results,
        "latency": bench,
        "torch_gpu": {"bs1": gpu, "bs32": gpu_batch},
        "compression_ratio": round(size_mb(fp32_path) / size_mb(int8_path), 2),
    }
    with open(out_dir / "deploy_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()