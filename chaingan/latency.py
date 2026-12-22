"""Wall-clock time for individual decoded RGB images through the zoo adapters."""
import argparse
import csv
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch

from chaingan.images import device_for, read
from chaingan.zoo import MODELS, build, dataset


def run(args):
    device = device_for(args.device)
    hardware = torch.cuda.get_device_name(device) if device.startswith("cuda") else device
    inputs, _ = dataset(args, "lol")
    images = [read(p) for p in inputs.values()]
    if any(im.size != (600, 400) for im in images):
        raise ValueError("Expected the native 600 × 400 LOL-v1 eval15 images")
    if len(set(args.models)) != len(args.models):
        raise ValueError("Choose distinct models")
    models = {name: build(name, device, args.cache) for name in args.models}
    elapsed = {name: [] for name in models}
    cpu = {"gamma4", "clahe", "input"}
    # Interleave models on the same image and rotate the first one to limit clock bias.
    for step, im in enumerate(images * 8):
        offset = step % len(models)
        for name in args.models[offset:] + args.models[:offset]:
            start = time.perf_counter()
            result = models[name](im)
            if device.startswith("cuda") and name not in cpu:
                torch.cuda.synchronize(device)
            duration = (time.perf_counter() - start) * 1000
            if result.size != im.size:
                raise ValueError(f"Unexpected output size from {name}")
            if step >= 2 * len(images):
                elapsed[name].append(duration)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "device", "hardware", "torch", "width", "height", "warmup",
                         "calls", "median_ms", "p95_ms"])
        for name, times in elapsed.items():
            writer.writerow([name, "cpu" if name in cpu else device, "cpu" if name in cpu else hardware,
                             str(torch.__version__), 600, 400, 2 * len(images), len(times), median(times),
                             np.percentile(times, 95)])
            print(f"{name:20} {median(times):.2f} ms", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS,
                   default=["single-refined", "refined", "refined-denoise", "sci-medium", "zero-dce", "cidnet"])
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--cache", type=Path, default=Path("runs/assets"))
    p.add_argument("--device", default="auto")
    p.add_argument("--csv", type=Path, default=Path("runs/latency.csv"))
    run(p.parse_args())
