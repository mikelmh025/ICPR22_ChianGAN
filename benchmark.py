"""Score paired images and report input-brightness tertiles (Tables II and V)."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from chaingan.images import device_for, files, read
from inference import enhance, load_model


def metrics(result, reference):
    a, b = np.asarray(result), np.asarray(reference)
    if a.shape != b.shape:
        raise ValueError(f"Unmatched sizes {a.shape} and {b.shape}")
    mse = float(np.mean((a.astype(np.float64) - b) ** 2))
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
    ssim = structural_similarity(a, b, channel_axis=-1, data_range=255,
                                 gaussian_weights=True, sigma=1.5,
                                 use_sample_covariance=False)
    return mse, float(ssim), psnr


def match(inputs, other, name):
    if inputs.keys() != other.keys():
        missing = sorted(inputs.keys() - other.keys())
        extra = sorted(other.keys() - inputs.keys())
        raise ValueError(f"{name} mismatch. Missing {len(missing)} {missing[:3]}, "
                         f"extra {len(extra)} {extra[:3]}")


def paper_subset(index, name):
    """Select the 267 stems recovered from the April 2020 score sheet."""
    expected = [f"low{i:05d}" for i in (*range(43, 47), *range(53, 316))]
    missing = [key for key in expected if key not in index]
    if missing:
        raise ValueError(f"{name} lacks {len(missing)} paper IDs, including {missing[:3]}")
    return {key: index[key] for key in expected}


def evaluate(args):
    def index(folder, name):
        paths = files(folder)
        return paper_subset(paths, name) if args.paper_ids else paths

    dark, refs = index(args.dark, "Input"), index(args.reference, "Reference")
    match(dark, refs, "Reference")
    predictions = {}
    for spec in args.predictions:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path or name in {*predictions, "input", "gamma4", "ChainGAN", "single"}:
            raise ValueError("Use a distinct --predictions NAME=FOLDER")
        predictions[name] = index(path, name)
        match(dark, predictions[name], name)

    device = device_for(args.device)
    model = load_model(args.checkpoint, device) if args.checkpoint else None
    order = sorted(dark, key=lambda k: (np.asarray(read(dark[k])).mean(), k))
    groups = {k: group for group, keys in zip(("low", "middle", "high"), np.array_split(order, 3))
              for k in keys}
    rows = []
    for key in order:
        rgb = read(dark[key])
        ref = read(refs[key], args.size)
        gamma = np.rint(255 * (np.asarray(rgb) / 255.0) ** 0.25).astype(np.uint8)
        methods = {"input": rgb, "gamma4": Image.fromarray(gamma)}
        if model is not None:
            label = "single" if len(model) == 1 else "ChainGAN"
            methods[label] = enhance(model, read(dark[key], args.input_size), device)
        for name, paths in predictions.items():
            methods[name] = read(paths[key])
        for name, result in methods.items():
            if args.size:
                result = result.resize(ref.size, Image.Resampling.BICUBIC)
            mse, ssim, psnr = metrics(result, ref)
            rows.append(dict(image=key, group=groups[key], method=name,
                             mse=mse, ssim=ssim, psnr=psnr))

    output = Path(args.csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(dark)} pairs | {args.size or 'native'} | per-image results in {output}")
    print(f"{'method':18} {'group':7} {'n':>4} {'MSE':>10} {'SSIM':>8} {'PSNR':>8}")
    for name in dict.fromkeys(row["method"] for row in rows):
        for group in ("all", "low", "middle", "high"):
            part = [r for r in rows if r["method"] == name and group in ("all", r["group"])]
            if part:
                mse, ssim, psnr = (np.mean([r[k] for r in part]) for k in ("mse", "ssim", "psnr"))
                print(f"{name:18} {group:7} {len(part):4} {mse:10.2f} {ssim:8.4f} {psnr:8.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dark", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--paper-ids", action="store_true",
                   help="Require and select the 267 historical lowNNNNN stems in every folder")
    p.add_argument("--predictions", action="append", default=[], metavar="NAME=FOLDER")
    p.add_argument("--device", default="auto")
    p.add_argument("--size", type=int, default=256, help="Scoring size, 0 for native resolution")
    p.add_argument("--input-size", type=int, help="Optional square input size for ChainGAN")
    p.add_argument("--csv", default="runs/benchmark.csv")
    evaluate(p.parse_args())
