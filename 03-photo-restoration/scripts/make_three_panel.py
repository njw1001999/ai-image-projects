"""拼三联/多联对比图（PIL 渲染中文标签，避免 OpenCV 拉丁字体不支持 CJK）。

用法：python scripts/make_three_panel.py out.png "path1|标签1" "path2|标签2" "path3|标签3"
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf",
                   "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]
FONT_CANDIDATES_SUB = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
                       "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]


def _font(paths: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    out = Path(sys.argv[1])
    items = []
    for spec in sys.argv[2:]:
        path, _, label = spec.partition("|")
        items.append((Path(path), label or path))
    assert items, "no panels"

    H = 820
    gap = 14
    head = 92          # 标题条高度：主标签 + 副说明
    imgs = []
    for p, label in items:
        im = Image.open(p).convert("RGB")
        w = int(round(im.width * H / im.height))
        imgs.append((im.resize((w, H), Image.LANCZOS), label))
    W = sum(im.width for im, _ in imgs) + gap * (len(imgs) - 1)
    canvas = Image.new("RGB", (W + 2 * 0, H + head + 14), (246, 246, 244))
    draw = ImageDraw.Draw(canvas)
    f_main = _font(FONT_CANDIDATES, 34)
    f_sub = _font(FONT_CANDIDATES_SUB, 22)
    x = 0
    for (im, label), (_, _) in zip(imgs, items):
        main, _, sub = label.partition("::")
        draw.text((x + 16, 10), main, font=f_main, fill=(24, 24, 27))
        if sub:
            draw.text((x + 16, 54), sub, font=f_sub, fill=(90, 90, 98))
        canvas.paste(im, (x, head))
        x += im.width + gap
    canvas.save(out)
    print("saved", out, canvas.size, "panels:", len(imgs))


if __name__ == "__main__":
    main()