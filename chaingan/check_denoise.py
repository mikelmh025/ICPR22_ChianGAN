"""Compare fixed cleanup settings on validation only, using native RGB8."""
import argparse
import csv
from pathlib import Path

import torch

from chaingan.denoise import denoise
from chaingan.images import device_for
from inference import load_model
from chaingan.tune import load_pairs


@torch.inference_mode()
def run(args):
    import lpips
    device = device_for(args.device)
    net = load_model(args.checkpoint, device)
    metric = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to(device)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["source", "strength", "chroma", "n", "psnr", "lpips"])
        for source, (x, target) in load_pairs(args.root, "validation", device).items():
            base = torch.cat([net(b) for b in x.split(1)])
            for strength, chroma in [(0, 1)] + [(s, c) for s in (2, 3, 4, 5, 6) for c in (1, 2)]:
                values = []
                for pred, ref in zip(base.split(4), target.split(4)):
                    clean = denoise(pred, strength, chroma)
                    rgb = ((clean + 1) * 127.5).round().clamp(0, 255)
                    mse = (rgb - ((ref + 1) * 127.5).round()).square().mean((1, 2, 3))
                    psnr = 10 * (255 ** 2 / mse).log10()
                    distance = metric(rgb / 127.5 - 1, ref).flatten()
                    values.append(torch.stack([psnr, distance], 1))
                scores = torch.cat(values).mean(0).tolist()
                writer.writerow([source, strength, chroma, len(x), *scores])
                print(source, strength, chroma, *scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/tuning"))
    p.add_argument("--checkpoint", default="weights/refined.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--csv", type=Path, default=Path("runs/denoise.csv"))
    run(p.parse_args())
