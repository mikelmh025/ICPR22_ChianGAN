"""Measure single-image forward passes, excluding file I/O, transfers and RGB conversion."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median
import time

import torch

from chaingan.images import device_for
from inference import load_model


@torch.inference_mode()
def measure(model, x, warmup, repeats):
    device = x.device
    macs = 0

    def count(layer, inputs, output):
        nonlocal macs
        macs += output.numel() * layer.weight[0].numel()

    hooks = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    model(x)
    for hook in hooks:
        hook.remove()
    for _ in range(warmup):
        model(x)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(x)
        sync()
        times.append((time.perf_counter() - start) * 1000)
    peak = (torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else "")
    return dict(parameters=sum(p.numel() for p in model.parameters()), conv_gmac=macs / 1e9,
                median_ms=median(times), p95_ms=sorted(times)[math.ceil(repeats * .95) - 1],
                fps=1000 / median(times), peak_mib=peak)


def main(args):
    if args.repeats < 1 or args.warmup < 0:
        raise ValueError("Use positive repeats and non-negative warmup")
    device = torch.device(device_for(args.device))
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as f:
        writer = None
        for checkpoint in args.checkpoints:
            net = load_model(checkpoint, device)
            for width, height in ((256, 256), (600, 400), (1280, 720)):
                torch.manual_seed(42)
                x = torch.rand(1, 3, height, width, device=device) * 2 - 1
                row = dict(model=checkpoint.stem, hardware=hardware, torch=str(torch.__version__),
                           width=width, height=height, warmup=args.warmup, repeats=args.repeats,
                           **measure(net, x, args.warmup, args.repeats))
                del x
                if writer is None:
                    writer = csv.DictWriter(f, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                print(f"{checkpoint.stem} {width}x{height} {row['median_ms']:.2f} ms")
            del net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--csv", type=Path, default=Path("runs/speed.csv"))
    main(parser.parse_args())
