"""真实 HTTP 冒烟：起 uvicorn -> 上传 -> 轮询 -> 点选 -> 量 hint 往返时间。

python scripts/smoke_http.py data/demo/old.png
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
PORT = int(os.environ.get("PHOTO_PORT", "8013"))
BASE = f"http://127.0.0.1:{PORT}"


def wait_health(client: httpx.Client, timeout: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if client.get(f"{BASE}/api/health").status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.4)
    raise TimeoutError("api did not start")


def wait_task(client: httpx.Client, task_id: str, version: int = 0, timeout: float = 180.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        task = client.get(f"{BASE}/api/tasks/{task_id}").json()
        if task["state"] in ("done", "failed") and task["version"] >= version:
            return task
        time.sleep(0.5)
    raise TimeoutError("task timeout")


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/demo/old.png")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "backend"))
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(ROOT), env=env)
    try:
        with httpx.Client(timeout=120) as client:
            wait_health(client)
            t0 = time.time()
            with src.open("rb") as fh:
                r = client.post(f"{BASE}/api/tasks", files={"file": (src.name, fh, "image/png")})
            r.raise_for_status()
            task_id = r.json()["task_id"]
            task = wait_task(client, task_id)
            full = time.time() - t0
            print(f"full pipeline: {full:.2f}s state={task['state']} stages={len(task['done_stages'])}")
            print("timings_ms:", task["timings_ms"])

            img = client.get(f"{BASE}/api/tasks/{task_id}/result.png")
            print("result:", img.status_code, len(img.content) // 1024, "KB")

            t1 = time.time()
            h = client.post(f"{BASE}/api/tasks/{task_id}/hints",
                            json={"points": [{"x": 700, "y": 560, "color": "#c8875a"}]})
            h.raise_for_status()
            task2 = wait_task(client, task_id, version=task["version"] + 1)
            print(f"hint roundtrip: {time.time() - t1:.2f}s enqueued={h.json()['enqueued']}")
            print("result after hint:", client.get(f"{BASE}/api/tasks/{task_id}/result.png").status_code)
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()