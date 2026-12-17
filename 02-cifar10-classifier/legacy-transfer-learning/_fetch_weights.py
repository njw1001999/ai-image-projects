import os
import time
import urllib.request

CACHE = os.path.expanduser("~/.cache/torch/hub/checkpoints")
os.makedirs(CACHE, exist_ok=True)
URLS = [
    ("https://download.pytorch.org/models/resnet50-11ad3fa6.pth", "resnet50-11ad3fa6.pth"),
    ("https://download.pytorch.org/models/convnext_tiny-983f1562.pth", "convnext_tiny-983f1562.pth"),
]
for url, name in URLS:
    dst = os.path.join(CACHE, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 90_000_000:
        print(name, "exists", os.path.getsize(dst) // 1_000_000, "MB")
        continue
    t = time.time()
    urllib.request.urlretrieve(url, dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    print(name, round(os.path.getsize(dst) / 1e6, 1), "MB in", round(time.time() - t, 1), "s")
