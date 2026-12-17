import re
import urllib.request

URLS = [
    "https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/torch/",
    "https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/torchvision/",
]
for u in URLS:
    print("==", u)
    try:
        r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30)
        html = r.read().decode("utf-8", "ignore")
        links = re.findall(r'href="([^"]+)"', html)
        for l in links:
            if "cp313" in l and "win_amd64" in l:
                print(l)
    except Exception as e:
        print("ERR", repr(e))
