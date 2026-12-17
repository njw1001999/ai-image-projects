"""阶段语义版本 = 实现文件的代码哈希。

手工 bump `v` 已经两次骗过缓存：改了 `face_color_fix` 的逻辑但 key 里的版本没动，
整段新代码被缓存跳过；给 face 产物新增一个数组同理，post 直接走了缺省分支。
"语义变了要记得改数字"这件事靠人记不可靠，所以把"这个阶段的实现长什么样"
直接算进 key：代码一改，key 自动变，这一类 bug 归零。

映射是**按阶段最小闭包**，不是全仓哈希——否则改一行 post 会让 sr 也失效，
缓存命中率会无谓下降。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent

# 每个阶段的实现闭包：stages.py 里是主逻辑，其余是它调用的共享模块
_STAGE_FILES: dict[str, tuple[str, ...]] = {
    "preprocess": ("stages.py", "geometry.py", "lab.py", "cracks.py"),
    "inpaint": ("stages.py", "geometry.py", "adapters.py", "lab.py"),
    "sr": ("stages.py", "adapters.py", "lab.py"),
    "colorize": ("stages.py", "hints.py", "adapters.py", "lab.py"),
    "composite": ("stages.py", "colorfix.py", "lab.py", "geometry.py"),
    "face": ("stages.py", "colorfix.py", "adapters.py", "detect.py", "geometry.py", "lab.py"),
    "post": ("stages.py", "colorfix.py", "lab.py"),
}

_cache: dict[str, tuple[tuple[tuple[int, int], ...], str]] = {}


def _sig(path: Path) -> tuple[int, int]:
    st = path.stat()
    return (st.st_mtime_ns, st.st_size)


def code_hash(stage: str) -> str:
    """返回该阶段实现闭包的 8 位哈希；文件缺失也算进哈希（不会静默当成没变）。"""
    files = _STAGE_FILES.get(stage, ("stages.py",))
    paths = [_APP_DIR / name for name in sorted(files)]
    try:
        sig = tuple(_sig(p) for p in paths)
    except OSError:
        sig = ()
    hit = _cache.get(stage)
    if hit and sig and hit[0] == sig:
        return hit[1]

    h = hashlib.sha256()
    for name, p in zip(sorted(files), paths):
        h.update(name.encode("utf-8"))
        try:
            h.update(p.read_bytes())
        except OSError:
            h.update(b"<missing>")
    digest = h.hexdigest()[:8]
    if sig:
        _cache[stage] = (sig, digest)
    return digest


def all_hashes() -> dict[str, str]:
    return {s: code_hash(s) for s in _STAGE_FILES}