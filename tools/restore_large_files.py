#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把仓库中因 GitHub 100 MiB 单文件限制而拆分的大文件合并还原。

用法（在仓库任意目录执行均可）：
    python tools/restore_large_files.py          # 合并全部缺失的大文件
    python tools/restore_large_files.py --check  # 只检查状态，不写文件
    python tools/restore_large_files.py --clean  # 合并成功后删除 .part-* 分片

脚本只依赖 Python 标准库，Windows / macOS / Linux 通用；合并后按清单校验大小与 SHA-256。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "large_files_manifest.json"
BUF = 4 * 1024 * 1024


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(BUF)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="合并还原被拆分的仓库大文件")
    parser.add_argument("--check", action="store_true", help="只检查，不写文件")
    parser.add_argument("--clean", action="store_true", help="合并成功后删除分片文件")
    args = parser.parse_args()

    if not MANIFEST.exists():
        print(f"找不到清单文件：{MANIFEST}")
        return 1
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest.get("files", [])
    print(f"仓库根目录：{ROOT}")
    print(f"待处理大文件：{len(entries)} 个\n")

    ok = True
    for entry in entries:
        target = ROOT / entry["path"]
        parts = [target.parent / name for name in entry["parts"]]

        if target.exists() and target.stat().st_size == entry["size"]:
            if sha256_of(target) == entry["sha256"]:
                print(f"[已存在] {entry['path']}")
                continue

        missing = [p.name for p in parts if not p.exists()]
        if missing:
            print(f"[缺分片] {entry['path']}：缺少 {', '.join(missing)}")
            ok = False
            continue

        if args.check:
            print(f"[待合并] {entry['path']}（{entry['size'] / 1048576:.1f} MiB，{len(parts)} 个分片）")
            continue

        print(f"[合并中] {entry['path']}（{entry['size'] / 1048576:.1f} MiB，{len(parts)} 个分片）...")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".restoring")
        try:
            with open(tmp, "wb") as out:
                for part in parts:
                    with open(part, "rb") as f:
                        while True:
                            block = f.read(BUF)
                            if not block:
                                break
                            out.write(block)
            if tmp.stat().st_size != entry["size"] or sha256_of(tmp) != entry["sha256"]:
                print(f"[校验失败] {entry['path']}：大小或 SHA-256 不匹配，请重新克隆仓库")
                tmp.unlink(missing_ok=True)
                ok = False
                continue
            tmp.replace(target)
        except Exception as exc:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            print(f"[失败] {entry['path']}：{exc}")
            ok = False
            continue

        print(f"[完成] {entry['path']}  (sha256={entry['sha256'][:16]}…)")
        if args.clean:
            for part in parts:
                part.unlink(missing_ok=True)

    print()
    if ok and not args.check:
        print("全部大文件已还原。现在可以按各项目 README 直接运行。")
    elif ok and args.check:
        print("检查完成。")
    else:
        print("有文件未能还原，请查看上面的提示。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())