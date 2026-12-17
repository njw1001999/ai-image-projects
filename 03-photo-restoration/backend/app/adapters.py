"""四个模型的 adapter。

默认走 stub：不依赖 torch，用确定性算法跑通整条流水线、API、缓存与交互，
产出会标注 mode="stub"，不会被误当成真实模型结果。
真实权重模式：设 PHOTO_REAL=1，并按 README 安装对应包与权重。
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .lab import gray_srgb_to_l, lab_to_rgb, l_to_gray_srgb, rgb_to_l, rgb_to_lab

REAL = os.environ.get("PHOTO_REAL", "0") == "1"


def file_sha(path: Path, nbytes: int = 16) -> str:
    """权重文件哈希：换权重必须换缓存键，否则会静默命中旧产物。"""
    p = Path(path)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:nbytes]


@dataclass
class AdapterInfo:
    kind: str
    name: str
    version: str
    mode: str = "stub"
    note: str = ""
    weights_sha: str = ""


class BaseAdapter:
    kind = "base"

    def __init__(self, params: dict, weights_dir: Path):
        self.params = params or {}
        self.weights_dir = Path(weights_dir)
        self.info = AdapterInfo(self.kind, self.params.get("model", self.kind), "stub-v1")

    def fingerprint(self) -> str:
        """缓存键里的 adapter 指纹：模式 + 模型 + 实现版本 + 权重哈希。"""
        return f"{self.info.mode}|{self.info.name}|{self.info.version}|{self.info.weights_sha or 'none'}"

    def run(self, *args, **kwargs):
        raise NotImplementedError


def _u8(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def _f32(rgb_u8: np.ndarray) -> np.ndarray:
    return rgb_u8.astype(np.float32) / 255.0


class LamaAdapter(BaseAdapter):
    kind = "inpaint"

    def __init__(self, params, weights_dir):
        super().__init__(params, weights_dir)
        self.info.version = "lama-stub-v1"
        self._model = None
        self.last_fallback = False
        if REAL:
            try:
                from simple_lama_inpainting import SimpleLama  # type: ignore

                os.environ["LAMA_MODEL"] = str(self.weights_dir / "lama.pt")
                self._model = SimpleLama()
                self.info.version = "lama-real"
                self.info.mode = "real"
                self.info.weights_sha = file_sha(self.weights_dir / "lama.pt")
            except Exception as exc:  # noqa: BLE001
                self.info.note = f"real lama unavailable: {exc}"

    @staticmethod
    def _healthy(out: np.ndarray, m: np.ndarray) -> bool:
        """掩码内输出是否可信：排除 NaN/Inf、黑白饱和、平坦、越界。

        旧 torchscript 在部分运行时下掩码内会白/黑饱和或退化成一片平色，
        这种产物不能直接出图，必须回退到传统修复。
        """
        inside = m > 0
        if inside.sum() == 0:
            return True
        if not np.isfinite(out).all():
            return False
        v = out[inside]
        if v.mean() > 0.96 or v.mean() < 0.04:
            return False
        if v.std() < 0.008:
            return False
        oob = float(((v < 0.0) | (v > 1.0)).mean())
        return oob <= 0.02

    def run(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import cv2

        m = (mask > 127).astype(np.uint8)
        if m.sum() == 0:
            return rgb
        if self._model is not None:
            from PIL import Image

            out = self._model(Image.fromarray(_u8(rgb)), Image.fromarray(m * 255))
            arr = np.array(out)
            h0, w0 = rgb.shape[:2]
            # SimpleLama 对称补边到 8 的倍数且不裁回，必须截回原尺寸，
            # 否则底边/右边掩码与内容发生仿射偏移。
            out_f = _f32(arr[:h0, :w0, :3])
            if self._healthy(out_f, m):
                # LaMa 是整图卷积，掩码外像素也会有微小漂移。只取掩码（含羽化）内的结果，
                # 掩码外保持原图：否则换掩码 / 换 hint 后整幅图逐像素都在变，
                # 下游 SR 的 tile 缓存（按块输入字节哈希）会全量失效。
                k = max(3, int(self.params.get("dilate", 2)) * 4 + 1)
                soft = cv2.GaussianBlur(m.astype(np.float32), (k, k), 0)[..., None]
                return np.clip(rgb * (1 - soft) + out_f * soft, 0, 1)
            # 模型在当前运行时退化，回退 TELEA，避免饱和产物进下游。
            self.last_fallback = True

        radius = int(self.params.get("radius", 3))
        inp = cv2.inpaint(_u8(rgb)[..., ::-1], m * 255, radius, cv2.INPAINT_TELEA)[..., ::-1]
        k = max(3, int(self.params.get("dilate", 2)) * 4 + 1)
        soft = cv2.GaussianBlur(m.astype(np.float32), (k, k), 0)[..., None]
        return np.clip(rgb * (1 - soft) + _f32(inp) * soft, 0, 1)


class DDColorAdapter(BaseAdapter):
    kind = "colorize"

    def __init__(self, params, weights_dir):
        super().__init__(params, weights_dir)
        self.info.version = "ddcolor-stub-v3"
        self._pipe = None
        if REAL:
            try:
                from modelscope.pipelines import pipeline
                from modelscope.utils.constant import Tasks  # type: ignore

                self._pipe = pipeline(Tasks.image_colorization, model="damo/cv_ddcolor_image-colorization")
                self.info.version = "ddcolor-real"
                self.info.mode = "real"
                # modelscope 把权重缓存在用户目录，哈希缓存里的 pytorch_model.pt，
                # 否则换权重不会改变缓存键。
                mdir = Path.home() / ".cache" / "modelscope" / "models" / "damo--cv_ddcolor_image-colorization"
                pts = sorted(mdir.rglob("*.pt"), key=lambda p: p.stat().st_mtime) if mdir.exists() else []
                self.info.weights_sha = file_sha(pts[-1]) if pts else ""
            except Exception as exc:  # noqa: BLE001
                self.info.note = f"real ddcolor unavailable: {exc}"

    def run(self, L_low: np.ndarray) -> np.ndarray:
        """L_low: (h,w) 0..100 -> ab: (h,w,2)"""
        if self._pipe is not None:
            from PIL import Image

            gray = _u8(l_to_gray_srgb(L_low))
            out = self._pipe(Image.fromarray(gray))["output_img"]
            out = np.array(out)
            if out.shape[-1] == 3 and out.dtype == np.uint8:
                # modelscope 返回 BGR，转 RGB 再取 ab
                rgb = out[..., ::-1].astype(np.float32) / 255.0
            else:
                rgb = out.astype(np.float32) / (255.0 if out.max() > 1.5 else 1.0)
            return rgb_to_lab(rgb)[..., 1:].astype(np.float32)

        h, w = L_low.shape
        t = np.clip(L_low / 100.0, 0, 1)
        # 手绘上色风格的低频色相：暗部偏冷、亮部偏暖，避免块状色斑
        a = -4.0 + 18.0 * t
        b = -11.0 + 30.0 * t
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        a = a + 2.2 * np.sin(2 * np.pi * (0.7 * xx + 0.3 * yy))
        b = b + 2.8 * np.cos(2 * np.pi * (0.6 * yy - 0.2 * xx))
        return np.stack([a, b], -1).astype(np.float32)


class RealESRGANAdapter(BaseAdapter):
    kind = "sr"

    def __init__(self, params, weights_dir):
        super().__init__(params, weights_dir)
        self.info.version = "esrgan-stub-v1"
        self._up = None
        if REAL:
            try:
                from basicsr.archs.rrdbnet_arch import RRDBNet  # type: ignore
                from realesrgan import RealESRGANer  # type: ignore

                import torch  # type: ignore

                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
                self._up = RealESRGANer(
                    scale=4, model_path=str(self.weights_dir / "RealESRGAN_x4plus.pth"),
                    model=model, tile=int(self.params.get("tile", 512)),
                    half=torch.cuda.is_available())
                self.info.version = "realesrgan-real"
                self.info.mode = "real"
                self.info.weights_sha = file_sha(self.weights_dir / "RealESRGAN_x4plus.pth")
            except Exception as exc:  # noqa: BLE001
                self.info.note = f"real esrgan unavailable: {exc}"

    def _tile_tag(self, scale: int) -> str:
        pad = int(self._up.tile_pad) if self._up is not None else 10
        ts = int(self._up.tile_size) if self._up is not None else int(self.params.get("tile", 512))
        return f"{self.fingerprint()}|s{scale}|ts{ts}|tp{pad}"

    def _run_tiled_real(self, gray_rgb: np.ndarray, scale: int, cache) -> np.ndarray:
        """与 RealESRGANer.enhance(tile=...) 逐像素等价的分块推断 + 每 block 输出缓存。

        复刻 enhance 的流程：RGB float → 反射 prepad → 按 tile_size 切块（块间 ±tile_pad
        上下文）→ 模型 → 只取中心无 padding 区域的 4× 输出拼回去 → 裁掉 prepad →
        uint8 → outscale≠4 时整图 LANCZOS4 缩放。tile 输出缓存的是 uint8 中心块，
        与 enhance 在整图上的 uint8 量化结果一致（bit-exact），所以缓存命中不会改变结果。
        """
        import cv2
        import torch
        import torch.nn.functional as F

        up = self._up
        s = int(up.scale)
        ts = int(up.tile_size)
        tp = int(up.tile_pad)
        pre = int(up.pre_pad)
        h_in, w_in = gray_rgb.shape[:2]
        u8 = _u8(gray_rgb)
        t = torch.from_numpy(np.ascontiguousarray(u8.transpose(2, 0, 1)))[None].float().to(up.device) / 255.0
        if up.half:
            t = t.half()
        if pre:
            t = F.pad(t, (0, pre, 0, pre), "reflect")
            u8p = np.pad(u8, ((0, pre), (0, pre), (0, 0)), mode="reflect")
        else:
            u8p = u8
        H, W = t.shape[2], t.shape[3]
        out4 = np.zeros((H * s, W * s, 3), np.uint8)
        tag = self._tile_tag(scale)
        tiles_x, tiles_y = -(-W // ts), -(-H // ts)
        with torch.no_grad():
            for ty in range(tiles_y):
                for tx in range(tiles_x):
                    isx, iex = tx * ts, min(tx * ts + ts, W)
                    isy, iey = ty * ts, min(ty * ts + ts, H)
                    isxp, iexp = max(isx - tp, 0), min(iex + tp, W)
                    isyp, ieyp = max(isy - tp, 0), min(iey + tp, H)
                    key = cache.key(u8p[isyp:ieyp, isxp:iexp], tag)
                    tile = cache.get(key)
                    if tile is None:
                        out_t = up.model(t[:, :, isyp:ieyp, isxp:iexp])
                        y0t, x0t = (isy - isyp) * s, (isx - isxp) * s
                        oh, ow = (iey - isy) * s, (iex - isx) * s
                        tile = (out_t[0][:, y0t:y0t + oh, x0t:x0t + ow].float().clamp(0, 1) * 255.0
                                ).round().byte().cpu().numpy().transpose(1, 2, 0)
                        cache.put(key, tile, {"tag": tag, "shape": list(tile.shape)})
                    out4[isy * s:iey * s, isx * s:iex * s] = tile
        out4 = out4[:h_in * s, :w_in * s]
        if int(scale) != s:
            out4 = cv2.resize(out4, (int(round(w_in * scale)), int(round(h_in * scale))),
                              interpolation=cv2.INTER_LANCZOS4)
        return out4.astype(np.float32) / 255.0

    def _run_tiled_stub(self, gray_rgb: np.ndarray, scale: int, cache) -> np.ndarray:
        """stub 模式下的同构分块路径：只为在无权重环境验证 tile 缓存逻辑与命中统计。"""
        import cv2

        ts = int(self.params.get("tile", 512))
        tp = 10
        h, w = gray_rgb.shape[:2]
        u8 = _u8(gray_rgb)
        u8p = np.pad(u8, ((0, tp), (0, tp), (0, 0)), mode="reflect")
        out = np.zeros((h * scale, w * scale, 3), np.uint8)
        tag = f"{self.fingerprint()}|stub|s{scale}|ts{ts}|tp{tp}"
        for ty in range(-(-h // ts)):
            for tx in range(-(-w // ts)):
                isx, iex = tx * ts, min(tx * ts + ts, w)
                isy, iey = ty * ts, min(ty * ts + ts, h)
                isxp, iexp = max(isx - tp, 0), min(iex + tp, w)
                isyp, ieyp = max(isy - tp, 0), min(iey + tp, h)
                key = cache.key(u8p[isyp:ieyp, isxp:iexp], tag)
                tile = cache.get(key)
                if tile is None:
                    crop = u8p[isyp:ieyp, isxp:iexp]
                    up = cv2.resize(crop, (crop.shape[1] * scale, crop.shape[0] * scale),
                                    interpolation=cv2.INTER_LANCZOS4)
                    blur = cv2.GaussianBlur(up, (0, 0), 1.2)
                    sharp = cv2.addWeighted(up, 1.55, blur, -0.55, 0)
                    oy, ox = (isy - isyp) * scale, (isx - isxp) * scale
                    tile = sharp[oy:oy + (iey - isy) * scale, ox:ox + (iex - isx) * scale].copy()
                    cache.put(key, tile, {"tag": tag, "shape": list(tile.shape)})
                out[isy * scale:iey * scale, isx * scale:iex * scale] = tile
        return _f32(out)

    def run(self, gray_rgb: np.ndarray, scale: int, cache=None) -> np.ndarray:
        import cv2

        if self._up is not None:
            if cache is not None and int(self._up.tile_size) > 0:
                return self._run_tiled_real(gray_rgb, scale, cache)
            out, _ = self._up.enhance(_u8(gray_rgb)[..., ::-1], outscale=scale)
            return _f32(out[..., ::-1])
        if cache is not None:
            return self._run_tiled_stub(gray_rgb, scale, cache)
        h, w = gray_rgb.shape[:2]
        up = cv2.resize(_u8(gray_rgb), (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
        blur = cv2.GaussianBlur(up, (0, 0), 1.2)
        sharp = cv2.addWeighted(up, 1.55, blur, -0.55, 0)
        return _f32(sharp)


class GFPGANAdapter(BaseAdapter):
    kind = "face"

    def __init__(self, params, weights_dir):
        super().__init__(params, weights_dir)
        self.info.version = "gfpgan-stub-v1"
        self._restorer = None
        if REAL:
            try:
                from gfpgan import GFPGANer  # type: ignore

                self._restorer = GFPGANer(
                    model_path=str(self.weights_dir / "GFPGANv1.4.pth"),
                    upscale=1, arch="clean", channel_multiplier=2)
                self.info.version = "gfpgan-real"
                self.info.mode = "real"
                self.info.weights_sha = file_sha(self.weights_dir / "GFPGANv1.4.pth")
            except Exception as exc:  # noqa: BLE001
                self.info.note = f"real gfpgan unavailable: {exc}"

    def run(self, face_rgb: np.ndarray) -> np.ndarray:
        import cv2

        if self._restorer is not None:
            # enhanced 返回 (cropped_faces, restored_faces, restored_img)；
            # has_aligned 时 restored_faces[0] 被统一缩到 512×512，需缩回原裁剪尺寸，
            # 否则 stage_face 里 L 残差的空间尺寸对不上。
            _, restored_faces, _ = self._restorer.enhance(
                _u8(face_rgb)[..., ::-1], has_aligned=True, only_center_face=True, paste_back=False)
            if restored_faces:
                enh = restored_faces[0]
                enh = cv2.resize(enh, (face_rgb.shape[1], face_rgb.shape[0]))
                return _f32(enh[..., ::-1])
        up = _u8(face_rgb)
        blur = cv2.GaussianBlur(up, (0, 0), 1.0)
        sharp = cv2.addWeighted(up, 1.7, blur, -0.7, 0)
        lab = cv2.cvtColor(sharp, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] = np.clip((lab[..., 0] - 128) * 1.06 + 128, 0, 255)
        return _f32(cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB))


def build_adapters(params: dict, weights_dir: Path) -> dict[str, BaseAdapter]:
    return {
        "inpaint": LamaAdapter(params.get("inpaint", {}), weights_dir),
        "colorize": DDColorAdapter(params.get("colorize", {}), weights_dir),
        "sr": RealESRGANAdapter(params.get("sr", {}), weights_dir),
        "face": GFPGANAdapter(params.get("face", {}), weights_dir),
    }