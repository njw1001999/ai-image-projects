"""CIFAR-10 演示页（课程口径 10k）：识别 + Grad-CAM 三态 + 错例画廊 + 混淆矩阵 + 模型卡 + 难例回流 + 缓存/日志。

启动：
    python src/demo_app.py --port 7860
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from demo_gradio import GradCAM
from evaluate import load_checkpoint
from train import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = json.loads((ROOT / "results" / "official.json").read_text(encoding="utf-8"))
CKPT = ROOT / OFFICIAL["demo_model"]["ckpt"]
VAL_DIR = ROOT / "data" / "cifar10_subset" / "val"
CONFUSION_PNG = ROOT / "outputs_v4" / "holdout_confusion_matrix.png"
PRED_CSV = ROOT / "outputs_v4" / "predictions.csv"
CACHE_DIR = ROOT / "demo_cache"
LOG_DIR = ROOT / "demo_logs"
HARD_DIR = ROOT / "hard_examples"
LOG_PATH = LOG_DIR / "predictions.jsonl"

MODEL_TAG = f"v4-wrn16-8:{CKPT.stat().st_size}:{int(CKPT.stat().st_mtime)}"
LOW_CONF = 0.6

TF = transforms.Compose([
    transforms.Resize(32, antialias=True),
    transforms.CenterCrop(32),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])

_model = None
_cam = None
_device = None


def get_model():
    global _model, _cam, _device
    if _model is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _model, _ = load_checkpoint(CKPT, _device)
        _cam = GradCAM(_model, _model.group3[-1].conv2)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 32, 32, device=_device)
            for _ in range(3):
                _model(dummy)
        if _device.type == "cuda":
            torch.cuda.synchronize()
    return _model, _cam, _device


def md5_of(img: Image.Image) -> str:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return hashlib.md5(arr.tobytes()).hexdigest()


def load_cache() -> dict:
    p = CACHE_DIR / "cache.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("model") == MODEL_TAG:
                return d
        except json.JSONDecodeError:
            pass
    return {"model": MODEL_TAG, "entries": {}}


CACHE = load_cache()


def save_cache() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_DIR / "cache.json.tmp"
    tmp.write_text(json.dumps(CACHE, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CACHE_DIR / "cache.json")


_last_log = {"md5": None, "ts": 0.0}


def log_prediction(entry: dict) -> None:
    now = time.time()
    if entry["md5"] == _last_log["md5"] and now - _last_log["ts"] < 3:
        return
    _last_log.update(md5=entry["md5"], ts=now)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def cam_maps(img: Image.Image, cam_map: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = np.array(img.resize((160, 160), Image.BICUBIC), dtype=np.float32) / 255.0
    heat = plt.get_cmap("jet")(cam_map)[..., :3]
    heat = np.array(
        Image.fromarray((heat * 255).astype(np.uint8)).resize((160, 160), Image.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    over = np.clip(0.55 * base + 0.45 * heat, 0, 1)
    orig = np.array(img.resize((160, 160), Image.NEAREST))
    return orig, (heat * 255).astype(np.uint8), (over * 255).astype(np.uint8)


def infer(img: Image.Image) -> dict:
    model, cam, device = get_model()
    key = md5_of(img)
    entry = CACHE["entries"].get(key)
    cache_hit = entry is not None

    t0 = time.perf_counter()
    x = TF(img.convert("RGB")).unsqueeze(0).to(device)
    t1 = time.perf_counter()

    if cache_hit:
        probs = np.array(entry["probs"], dtype=np.float32)
        cam_map = np.array(entry["cam"], dtype=np.float32).reshape(32, 32)
        forward_ms = 0.0
        cam_ms = 0.0
    else:
        with torch.enable_grad():
            logits = model(x)
        probs = torch.softmax(logits.detach().float(), 1)[0].cpu().numpy()
        t2 = time.perf_counter()
        top1 = int(probs.argmax())
        cam_map = cam(x, top1)
        t3 = time.perf_counter()
        forward_ms = (t2 - t1) * 1000
        cam_ms = (t3 - t2) * 1000
        CACHE["entries"][key] = {
            "probs": [round(float(p), 6) for p in probs],
            "cam": [int(round(float(v) * 255)) for v in cam_map.ravel()],
            "ts": datetime.now().isoformat(timespec="seconds"),
        }
        save_cache()

    total_ms = (time.perf_counter() - t0) * 1000
    return {
        "md5": key,
        "probs": probs,
        "cam": cam_map,
        "cache_hit": cache_hit,
        "preprocess_ms": (t1 - t0) * 1000,
        "forward_ms": forward_ms,
        "cam_ms": cam_ms,
        "total_ms": total_ms,
        "device": str(device),
    }


def verdict_html(probs: np.ndarray) -> str:
    order = probs.argsort()[::-1]
    top1, conf = int(order[0]), float(probs[order[0]])
    second, conf2 = int(order[1]), float(probs[order[1]])
    if conf < LOW_CONF:
        return f"""
        <div style="padding:14px 16px;border-radius:10px;background:#fff4e5;border:1px solid #ffb74d">
          <div style="font-size:13px;color:#8a5a00;letter-spacing:.5px">低置信度 · 建议人工复核</div>
          <div style="font-size:22px;font-weight:700;color:#8a5a00;margin-top:6px">
            Top-1 仅 {conf*100:.1f}%，不直接判定类别
          </div>
          <div style="font-size:13px;color:#8a5a00;margin-top:4px">
            候选：{CLASS_NAMES[top1]}（{conf*100:.1f}%）／次选 {CLASS_NAMES[second]}（{conf2*100:.1f}%）。
            这类样本更可能是标注噪声或细粒度混淆，建议人工确认后再入库。
          </div>
        </div>"""
    return f"""
    <div style="padding:14px 16px;border-radius:10px;background:#eef6ee;border:1px solid #81c784">
      <div style="font-size:13px;color:#2e6b30;letter-spacing:.5px">预测结果</div>
      <div style="font-size:26px;font-weight:700;color:#1b5e20;margin-top:4px">
        {CLASS_NAMES[top1]} <span style="font-size:16px;font-weight:600">{conf*100:.1f}%</span>
      </div>
      <div style="font-size:13px;color:#2e6b30;margin-top:4px">次选：{CLASS_NAMES[second]}（{conf2*100:.1f}%）</div>
    </div>"""


def timing_md(info: dict) -> str:
    cache = "缓存命中（MD5）" if info["cache_hit"] else "首次推理"
    return (
        f"**推理计时** ｜ 预处理 {info['preprocess_ms']:.1f} ms · 前向 {info['forward_ms']:.1f} ms · "
        f"Grad-CAM {info['cam_ms']:.1f} ms · 合计 **{info['total_ms']:.1f} ms** ｜ "
        f"{info['device']} ｜ {cache} ｜ MD5 `{info['md5'][:8]}…`"
    )


def predict_ui(img: Image.Image | None):
    if img is None:
        return (
            "<div style='padding:12px;color:#666'>请先上传图片或选择示例。</div>",
            {},
            "",
            None,
            None,
        )
    info = infer(img)
    probs = info["probs"]
    top = probs.argsort()[::-1][:5]
    label = {CLASS_NAMES[int(i)]: float(probs[i]) for i in top}
    verdict = verdict_html(probs)

    log_prediction({
        "ts": datetime.now().isoformat(timespec="seconds"),
        "md5": info["md5"],
        "pred": CLASS_NAMES[int(top[0])],
        "conf": round(float(probs[top[0]]), 4),
        "low_conf": bool(probs[top[0]] < LOW_CONF),
        "latency_ms": round(info["total_ms"], 2),
        "cache_hit": info["cache_hit"],
        "device": info["device"],
        "model": MODEL_TAG,
        "top5": [[CLASS_NAMES[int(i)], round(float(probs[i]), 4)] for i in top],
    })

    orig, heat, over = cam_maps(img.convert("RGB"), info["cam"])
    state = {"orig": orig, "heat": heat, "over": over, "cam": info["cam"], "md5": info["md5"]}
    return verdict, label, timing_md(info), state, over


def cam_view(state: dict | None, mode: str):
    if not state:
        return None
    if mode == "原图":
        return state["orig"]
    if mode == "热力图":
        return state["heat"]
    return state["over"]


def feedback_ui(img: Image.Image | None, true_label: str, note: str):
    if img is None:
        return "⚠️ 请先上传图片并完成一次识别。"
    key = md5_of(img)
    entry = CACHE["entries"].get(key)
    if entry is None:
        info = infer(img)
        probs = info["probs"]
    else:
        probs = np.array(entry["probs"], dtype=np.float32)
    pred = CLASS_NAMES[int(probs.argmax())]
    conf = float(probs.max())
    label = true_label if true_label and true_label != "不确定" else ""

    HARD_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = HARD_DIR / "images"
    img_dir.mkdir(exist_ok=True)
    img_path = img_dir / f"{key}.png"
    if not img_path.exists():
        img.convert("RGB").save(img_path)

    rec = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "md5": key,
        "file": str(img_path.relative_to(ROOT)),
        "true_label": label,
        "pred": pred,
        "confidence": round(conf, 4),
        "note": note.strip(),
        "model": MODEL_TAG,
    }
    with open(HARD_DIR / "feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    csv_path = HARD_DIR / "labels.csv"
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["md5", "file", "true_label", "pred", "confidence", "note", "ts"])
        w.writerow([key, rec["file"], label, pred, f"{conf:.4f}", note.strip(), rec["ts"]])

    total = sum(1 for _ in open(HARD_DIR / "feedback.jsonl", encoding="utf-8"))
    return f"✅ 已回流到 `hard_examples/`（第 {total} 条）。文件：`{rec['file']}`，预测 {pred}（{conf*100:.1f}%），真实标签：{label or '未标注'}。"


def read_logs() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    rows = []
    for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def stats_ui():
    rows = read_logs()
    if not rows:
        return "还没有预测日志。先在上面识别几张图，这里会出现监控统计。", pd.DataFrame()

    df = pd.DataFrame(rows)
    total = len(df)
    low_rate = df["low_conf"].mean()
    cache_rate = df["cache_hit"].mean() if "cache_hit" in df else 0.0
    p95 = float(np.percentile(df["latency_ms"], 95))
    recent = df.tail(50)
    recent_low = recent["low_conf"].mean()
    drift = recent["pred"].value_counts(normalize=True)
    overall = df["pred"].value_counts(normalize=True)
    table = pd.DataFrame({
        "类别": CLASS_NAMES,
    })
    table["整体占比"] = [round(float(overall.get(c, 0)) * 100, 1) for c in CLASS_NAMES]
    table["近 50 条占比"] = [round(float(drift.get(c, 0)) * 100, 1) for c in CLASS_NAMES]
    table["漂移(pp)"] = (table["近 50 条占比"] - table["整体占比"]).round(1)

    md = f"""### 预测监控
- 累计预测 **{total}** 条，独立图片 **{df['md5'].nunique()}** 张，缓存命中率 **{cache_rate*100:.1f}%**
- 低置信度占比：整体 **{low_rate*100:.1f}%**，最近 50 条 **{recent_low*100:.1f}%**
- 单图延迟：均值 **{df['latency_ms'].mean():.1f} ms**，P95 **{p95:.1f} ms**
- 日志：`demo_logs/predictions.jsonl`（JSONL，可直接接监控）

> 漂移看“近 50 条占比 − 整体占比”：某一类连续升高说明输入分布在变，需要触发复核或补数据。
"""
    return md, table


def gallery_items(limit: int = 12):
    if not PRED_CSV.exists():
        return []
    rows = list(csv.DictReader(open(PRED_CSV, encoding="utf-8-sig")))
    errors = [r for r in rows if r["correct"] == "0"]
    errors.sort(key=lambda r: float(r["confidence"]), reverse=True)
    items = []
    for r in errors[:limit]:
        p = VAL_DIR / r["true_name"] / r["filename"]
        if p.exists():
            items.append((str(p), f"真值 {r['true_name']} → 预测 {r['pred_name']}（{float(r['confidence'])*100:.1f}%）"))
    return items


def header_md() -> str:
    m = OFFICIAL["demo_model"]
    h = OFFICIAL["headline"]
    return f"""
# CIFAR-10 图像分类演示

**课程口径：10,000 张训练 · 1,000 张验证集选模 · 9,000 张留出集只评一次**

最佳系统（集成）留出集 **{h['holdout_acc']*100:.2f}%**（95% CI {h['holdout_ci'][0]*100:.2f}–{h['holdout_ci'][1]*100:.2f}） ｜
本页单模型 v4（WRN-16-8）**{m['holdout_acc']*100:.2f}%**（{m['holdout_ci'][0]*100:.2f}–{m['holdout_ci'][1]*100:.2f}），TTA {m['holdout_tta']*100:.2f}%

> 验证集 1,000 张的 95% CI ≈ ±1.7 点；EMA、TTA 各变体 0.2–0.5 点的差异都在噪声内，不作为真实提升。Top-1 低于 {LOW_CONF:.0%} 时不直接给类别，改为人工复核提示。
"""


def model_card_md() -> str:
    m = OFFICIAL["demo_model"]
    return f"""### 模型卡

| 项目 | 内容 |
| --- | --- |
| 模型 | {m['name']}（自建 WideResNet，预激活残差块） |
| 参数量 | {m['params_m']} M |
| 训练数据 | 10,000 张（官方 train 集，1000/类） |
| 验证集 | 1,000 张（仅用于选模/调参）：**{m['val_acc']*100:.2f}%**（{m['val_ci'][0]*100:.2f}–{m['val_ci'][1]*100:.2f}） |
| 留出集 | 9,000 张（未参与任何选择）：**{m['holdout_acc']*100:.2f}%**（{m['holdout_ci'][0]*100:.2f}–{m['holdout_ci'][1]*100:.2f}） |
| + 翻转 TTA | {m['holdout_tta']*100:.2f}%（{m['tta_ci'][0]*100:.2f}–{m['tta_ci'][1]*100:.2f}） |
| 训练配方 | SGD 0.15 + cosine，batch 256，label smoothing 0.1，RandAugment，MixUp/CutMix，EMA 0.998，早停 patience=30 |
| 已知弱点 | cat（81.3%）、dog（86.4%）等细粒度类；32×32 输入信息量有限；约 0.6% 标注噪声 |
| 适用场景 | 课程演示、离线小图分类；不建议直接用于生产决策 |
| 口径说明 | 验证集来自官方 test 集，选模后改用剩余 9,000 张报告最终指标；50k 实验仅作附录，不混用 |

**为什么不用 50k 结果做本页指标**：课程交付口径是 10k 训练；50k（留出集 95.51%）作为附加实验记录在报告附录，等汇报结束后再决定是否升级口径。
"""


def build_app():
    get_model()
    h = OFFICIAL["headline"]
    m = OFFICIAL["demo_model"]

    examples = []
    for cls, name in (
        ("airplane", "val_airplane_0000.png"),
        ("automobile", "val_automobile_0000.png"),
        ("cat", "val_cat_0005.png"),
        ("dog", "val_dog_0000.png"),
        ("frog", "val_frog_0000.png"),
        ("ship", "val_ship_0001.png"),
        ("cat", "val_cat_0000.png"),
        ("bird", "val_bird_0049.png"),
    ):
        p = VAL_DIR / cls / name
        if p.exists():
            examples.append([str(p), cls])

    with gr.Blocks(title="CIFAR-10 分类演示（课程口径）") as demo:
        gr.Markdown(header_md())

        with gr.Tabs():
            with gr.Tab("单图识别"):
                with gr.Row():
                    with gr.Column(scale=4):
                        image = gr.Image(type="pil", label="输入图片（任意尺寸，中心裁剪到 32×32）")
                        true_label = gr.Dropdown(
                            choices=["不确定"] + CLASS_NAMES, value="不确定", label="真实类别（可选，用于难例回流）"
                        )
                        with gr.Row():
                            btn = gr.Button("开始识别", variant="primary")
                            wrong_btn = gr.Button("预测错了，回流难例", variant="secondary")
                        note = gr.Textbox(label="备注（可选）", placeholder="例如：这张其实是狗 / 标注可能错了", lines=1)
                    with gr.Column(scale=8):
                        verdict = gr.HTML("<div style='padding:12px;color:#666'>等待输入…</div>")
                        timing = gr.Markdown("")
                        label = gr.Label(num_top_classes=5, label="Top-5 概率")
                        mode = gr.Radio(choices=["叠加", "热力图", "原图"], value="叠加", label="显示模式")
                        cam_img = gr.Image(label="Grad-CAM 可视化", type="numpy", height=240)
                        state = gr.State(None)
                        feedback_status = gr.Markdown("")
                gr.Examples(
                    examples=examples,
                    inputs=[image, true_label],
                    examples_per_page=8,
                    label="示例：6 张正常样本 + 2 张真实错例（cat→dog、bird→frog）",
                )

                btn.click(predict_ui, inputs=image, outputs=[verdict, label, timing, state, cam_img])
                image.change(predict_ui, inputs=image, outputs=[verdict, label, timing, state, cam_img])
                mode.change(cam_view, inputs=[state, mode], outputs=cam_img)
                wrong_btn.click(feedback_ui, inputs=[image, true_label, note], outputs=feedback_status)

            with gr.Tab("错例画廊"):
                gr.Markdown(
                    "### 留出集 / 验证集高置信错例\n"
                    "按置信度从高到低排列。高置信错例里混着标注噪声（CIFAR-10 约 0.6%），"
                    "也是后续微调最值得优先复核的样本。"
                )
                gr.Gallery(value=gallery_items(12), columns=4, object_fit="contain", height=560, label="Top-12 错例")
                gr.Markdown(
                    "反馈闭环：在“单图识别”页勾选真实类别后点 **预测错了，回流难例**，"
                    "图片会存到 `hard_examples/images/`，清单写入 `hard_examples/labels.csv`，可直接用于后续微调。"
                )

            with gr.Tab("混淆矩阵与模型卡"):
                with gr.Row():
                    with gr.Column(scale=6):
                        gr.Image(
                            value=str(CONFUSION_PNG),
                            label="留出集 9,000 张混淆矩阵（未参与选模）",
                            type="filepath",
                        )
                        gr.Markdown(
                            f"主要残余错误：cat→dog、dog→cat、truck→automobile、airplane→ship。"
                            f"留出集准确率 {m['holdout_acc']*100:.2f}%（95% CI "
                            f"{m['holdout_ci'][0]*100:.2f}–{m['holdout_ci'][1]*100:.2f}）。"
                        )
                    with gr.Column(scale=6):
                        gr.Markdown(model_card_md())

            with gr.Tab("监控（漂移）"):
                gr.Markdown(
                    "预测日志埋点：每次识别写入 `demo_logs/predictions.jsonl`（时间、MD5、Top-5、置信度、延迟、是否缓存）。"
                    "下面的“近 50 条占比 − 整体占比”用于观察输入分布漂移。"
                )
                stats_md = gr.Markdown()
                stats_df = gr.Dataframe(interactive=False, wrap=True)
                refresh = gr.Button("刷新统计")
                refresh.click(stats_ui, outputs=[stats_md, stats_df])
                demo.load(stats_ui, outputs=[stats_md, stats_df])

    demo.queue()
    return demo


APP = {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo = build_app()
    APP["demo"] = demo
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=args.share,
        theme=gr.themes.Soft(),
        allowed_paths=[str(ROOT / "data"), str(ROOT / "outputs_v4"), str(HARD_DIR), str(LOG_DIR)],
    )


if __name__ == "__main__":
    main()