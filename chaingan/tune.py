"""Run and rank a small, fixed ChainGAN fine-tuning sweep."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import torch

from chaingan.fetch import PAIRED, get_image
from chaingan.images import device_for, read, tensor
from inference import enhance, load_model
from benchmark import metrics
from chaingan import refine

SOURCES = ("real", "synthetic")
GRID = [(lr, anchor, 160) for anchor in ("0.5", "0", "1.5") for lr in ("0.0001", "0.00002")]
GRID += [("0.0002", "0.5", 160), ("0.0001", "0.25", 160), ("0.0001", "0.5", 256)]


def run_name(lr, anchor, size):
    return f"r{lr}-a{anchor}-s{size}"


def pairs(part, source):
    manifest = Path(__file__).parent / "manifests" / "tuning.csv"
    with manifest.open() as stream:
        for row in csv.DictReader(stream):
            if (row["split"], row["source"]) == (part, source):
                low = Path(f"lol-v2-{source}/Train/Low") / row["input"]
                ref = low.parent.parent / "Normal" / low.name.replace("low0", "normal0")
                yield low, ref


def fetch(root):
    paths = [path for part in ("validation", "holdout") for source in SOURCES
             for pair in pairs(part, source) for path in pair]
    with ThreadPoolExecutor(5) as pool:
        jobs = [pool.submit(get_image, root, PAIRED, path) for path in paths]
        for job in jobs:
            job.result()
    print(f"Verified {len(paths)} images under {root}")


def train_grid(root, device, checkpoint="weights/sight.pt", grid=GRID):
    for lr, anchor, size in grid:
        out = root / run_name(lr, anchor, size)
        print(out, flush=True)
        refine.train(refine.parse(["--lr", lr, "--anchor", anchor, "--size", str(size),
                                   "--out", str(out), "--checkpoint", str(checkpoint),
                                   "--device", device]))


def load_pairs(root, part, device):
    batches = {}
    for source in SOURCES:
        examples = list(pairs(part, source))
        if not examples:
            raise ValueError(f"No {part} pairs for {source}")
        x, y = [], []
        for lo, ref in examples:
            x.append(tensor(read(root / lo)))
            y.append(tensor(read(root / ref)))
        batches[source] = (torch.stack(x).to(device), torch.stack(y).to(device))
    return batches


@torch.inference_mode()
def evaluate(path, batches, device):
    model = load_model(path, device)
    scores = {}
    for source, (inputs, targets) in batches.items():
        pred = torch.cat([model(batch) for batch in inputs.split(2)])
        rgb = ((pred + 1) * 127.5).round().clamp(0, 255)
        ref = ((targets + 1) * 127.5).round()
        mse = (rgb - ref).square().mean((1, 2, 3))
        scores[source] = float((10 * (255 ** 2 / mse).log10()).mean())
    return scores


def rank(rows):
    baseline = rows[0]["real"]
    for row in rows:
        row["average"] = mean(row[key] for key in SOURCES)
        row["eligible"] = row["real"] >= baseline - 0.25
    return sorted(rows, key=lambda r: (r["eligible"], r["average"]), reverse=True)


def select(root, out, device, baseline="weights/sight.pt", label="sight"):
    batches = load_pairs(root, "validation", device)
    rows = []

    def record(path, label):
        scores = evaluate(path, batches, device)
        rows.append(dict(model=label, **scores))
        print(label, scores, flush=True)

    record(baseline, label)
    for lr, anchor, size in GRID:
        for epoch in range(1, 6):
            for variant in ("ema", "raw"):
                name = f"{run_name(lr, anchor, size)}/{variant}-{epoch:02d}.pt"
                record(out / name, name)
    ranked = rank(rows)
    with (out / "selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(ranked[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(ranked)
    print("Selected", ranked[0])
    return ranked[0]["model"]


def verify(root, out, device, checkpoint, *, extra=None):
    paths = {"sight": "weights/sight.pt", "refined": checkpoint, **(extra or {})}
    models = {name: load_model(path, device) for name, path in paths.items()}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "holdout.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["source", "image", "model", "mse", "ssim", "psnr"])
        for source in SOURCES:
            stats = {name: [] for name in models}
            for low, gt in pairs("holdout", source):
                dark, target = read(root / low), read(root / gt)
                for label, model in models.items():
                    values = metrics(enhance(model, dark, device), target)
                    stats[label].append(values)
                    writer.writerow([source, low.stem, label, *values])
            for label, scores in stats.items():
                mse, ssim, psnr = map(mean, zip(*scores))
                print(f"{source} {label} n={len(scores)} PSNR {psnr:.3f} SSIM {ssim:.4f} MSE {mse:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fetch", "train", "select", "verify"])
    p.add_argument("--root", type=Path, default=Path("data/tuning"))
    p.add_argument("--out", type=Path, default=Path("runs/tuning"))
    p.add_argument("--device", default="auto")
    p.add_argument("--checkpoint", default="weights/refined.pt", help="Candidate for verify")
    args = p.parse_args()
    if args.action == "fetch":
        fetch(args.root)
    elif args.action == "train":
        train_grid(args.out, args.device)
    elif args.action == "verify":
        verify(args.root, args.out, device_for(args.device), args.checkpoint)
    else:
        select(args.root, args.out, device_for(args.device))
