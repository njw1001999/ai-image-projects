from __future__ import annotations

from pathlib import Path

import numpy as np

YUNET_PATH = Path(__file__).resolve().parents[2] / "models" / "face_detection_yunet_2023mar.onnx"


def _u8(L: np.ndarray) -> np.ndarray:
    return np.clip(L * 2.55, 0, 255).astype(np.uint8)


def detect_faces(L: np.ndarray, min_size: int = 24, max_faces: int = 8) -> list[tuple[float, float, float, float]]:
    """在 L* 图上检测人脸，返回该图坐标系下的框。

    优先 YuNet（DNN，需要 models/ 下的 onnx）；没有就退回 Haar；
    两者都不可用时返回空列表——流水线继续跑，只是不做人脸增强。
    """
    import cv2

    gray = _u8(L)
    h, w = gray.shape
    # YuNet 在超大输入上检测率会掉，先缩到 1024 以内再按比例还原
    ds = min(1.0, 1024.0 / max(h, w))
    if ds < 1.0:
        small = cv2.resize(gray, (int(round(w * ds)), int(round(h * ds))), interpolation=cv2.INTER_AREA)
    else:
        small = gray
    sh, sw = small.shape

    if hasattr(cv2, "FaceDetectorYN") and YUNET_PATH.exists():
        det = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (sw, sh), 0.6, 0.3, max_faces)
        det.setInputSize((sw, sh))
        _, faces = det.detect(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR))
        if faces is None:
            return []
        out = [(float(f[0]) / ds, float(f[1]) / ds, float(f[0] + f[2]) / ds, float(f[1] + f[3]) / ds)
               for f in faces if min(f[2], f[3]) / ds >= min_size]
        out.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return out[:max_faces]

    if hasattr(cv2, "CascadeClassifier"):
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        boxes = cascade.detectMultiScale(small, 1.08, 5, minSize=(min_size, min_size))
        out = [(float(x) / ds, float(y) / ds, float(x + bw) / ds, float(y + bh) / ds) for x, y, bw, bh in boxes]
        out.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return out[:max_faces]

    return []


def identity_proxy(a: np.ndarray, b: np.ndarray) -> float:
    """无 ArcFace 权重时的身份相似度代理：LBP 直方图余弦相似度。

    只用于 stub 模式把权重链路跑通；真实模式接 insightface 的 ArcFace embedding。
    """
    import cv2

    def hist(img: np.ndarray) -> np.ndarray:
        gray = np.clip(img.mean(-1) * 255, 0, 255).astype(np.uint8)
        gray = cv2.resize(gray, (64, 64))
        lbp = np.zeros_like(gray)
        lbp[1:-1, 1:-1] = (gray[1:-1, 1:-1] > gray[:-2, 1:-1]).astype(np.uint8)
        h = cv2.calcHist([lbp], [0], None, [32], [0, 256]).ravel()
        return h / (np.linalg.norm(h) + 1e-6)

    return float(np.clip(np.dot(hist(a), hist(b)), 0.0, 1.0))


def identity_weight(sim: float, low: float, high: float) -> float:
    """连续权重，不做二值回退。"""
    if high <= low:
        return 1.0 if sim >= high else 0.0
    return float(np.clip((sim - low) / (high - low), 0.0, 1.0))