"""小工具：测不同模型在 batch=256/128 下的迭代速度与显存占用。"""
import time

import torch

from model import build_model, count_parameters


def bench(depth, widen, batch, iters=8):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(10, depth, widen).cuda().train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    x = torch.randn(batch, 3, 32, 32, device="cuda")
    y = torch.randint(0, 10, (batch,), device="cuda")
    crit = torch.nn.CrossEntropyLoss()
    try:
        for i in range(iters):
            if i == 2:
                torch.cuda.synchronize()
                t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / (iters - 2)
        mem = torch.cuda.max_memory_allocated() / 1024**3
        print(
            f"WRN-{depth}-{widen} bs={batch}: {dt * 1000:.0f} ms/iter, "
            f"epoch(39 iters)≈{dt * 39:.1f}s, 峰值显存 {mem:.2f} GB, "
            f"参数量 {count_parameters(model) / 1e6:.1f}M"
        )
    except torch.cuda.OutOfMemoryError:
        print(f"WRN-{depth}-{widen} bs={batch}: OOM")
    finally:
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    bench(16, 4, 256)
    bench(16, 8, 256)
    for bs in (256, 192, 128):
        bench(28, 10, bs)