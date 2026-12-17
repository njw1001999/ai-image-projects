from pathlib import Path
import cv2, numpy as np

src = Path("eval/results/crack/pos_probe")
files = sorted(src.glob("*_overlay.png"))
tiles = []
for p in files:
    im = cv2.imread(str(p))
    h, w = im.shape[:2]
    tw = 190
    th = int(tw * h / w)
    im = cv2.resize(im, (tw, th))
    cv2.putText(im, p.stem.replace("_overlay", ""), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(im)

cols = 4
cell_h = max(t.shape[0] for t in tiles)
rows = (len(tiles) + cols - 1) // cols
sheet = np.zeros((rows * cell_h, cols * 190, 3), np.uint8)
for i, t in enumerate(tiles):
    r, c = divmod(i, cols)
    sheet[r * cell_h:r * cell_h + t.shape[0], c * 190:c * 190 + t.shape[1]] = t
cv2.imwrite(str(src / "_sheet_small.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 72])
print(sheet.shape, (src / "_sheet_small.jpg").stat().st_size)