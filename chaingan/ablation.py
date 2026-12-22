"""Single-stage control with the same checkpoint selection budget as ChainGAN."""
import argparse
import csv
from pathlib import Path
from shutil import copyfile

import torch

from chaingan.images import device_for, files, read, tensor
import train
from chaingan import tune

RATES = (4, 2)
EPOCHS = (5, 10, 15, 20)


def fit_base(out, device):
    for rate in RATES:
        train.train(train.parse_args([
            "--sight", "--single", "--dark", "LOLdataset/our485/low",
            "--bright", "LOLdataset/our485/high", "--lr", f"0.000{rate}",
            "--until", "20", "--save-every", "5", "--out", str(out / f"lr{rate}"),
            "--device", device]))


def select_base(out, device):
    low, high = [files(Path("LOLdataset/eval15") / side) for side in ("low", "high")]
    if len(low) != 15 or low.keys() != high.keys():
        raise ValueError("Expected all 15 matching LOL-v1 eval15 pairs")

    def stack(index):
        return torch.stack([tensor(read(index[key])) for key in sorted(low)]).to(device)

    batches = {"psnr": (stack(low), stack(high))}
    rows = []
    for rate in RATES:
        for epoch in EPOCHS:
            filename = f"lr{rate}/enhance-{epoch:03d}.pt"
            scores = tune.evaluate(out / filename, batches, device)
            rows.append(dict(model=filename, **scores))
    with (out / "base.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    best = max(rows, key=lambda r: r["psnr"])
    print("Selected single-stage base", best, flush=True)
    copyfile(out / best["model"], out / "single-base.pt")


def compare(root, out, device):
    base = out / "single-base.pt"
    winner = tune.select(root, out, device, baseline=base, label="single-base")
    refined = out / "single-refined.pt"
    copyfile(base if winner == "single-base" else out / winner, refined)
    tune.verify(root, out, device, "weights/refined.pt",
                extra={"single-base": base, "single-refined": refined})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["base", "pick", "refine", "compare"])
    p.add_argument("--out", type=Path, default=Path("runs/single"))
    p.add_argument("--root", type=Path, default=Path("data/tuning"))
    p.add_argument("--device", default="auto")
    p.add_argument("--shard", type=int, choices=[0, 1], help="Optional half of the refinement grid")
    args = p.parse_args()
    device = device_for(args.device)
    if args.shard is not None and args.action != "refine":
        p.error("--shard applies only to refine")
    if args.action == "base":
        fit_base(args.out, device)
    elif args.action == "pick":
        select_base(args.out, device)
    elif args.action == "refine":
        grid = tune.GRID if args.shard is None else tune.GRID[args.shard::2]
        tune.train_grid(args.out, device, args.out / "single-base.pt", grid)
    else:
        compare(args.root, args.out, device)
