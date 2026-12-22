"""Run low-light models or compare saved outputs on paired and unpaired RGB data."""
import argparse
import csv
import json
from urllib.parse import quote
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from PIL import Image
from skimage.exposure import equalize_adapthist
import torch

from benchmark import match, metrics
from fetch import SPLITS, entries
from images import device_for, files, read
from inference import enhance, load_model
from peers import brisque, peer

WEIGHTS = Path(__file__).resolve().parent / "weights"
MODELS = {
    "refined": "ChainGAN, fine-tuned for restoration (default)",
    "chain": "ChainGAN, unpaired April preset",
    "chain10": "ChainGAN, original LOL-v1 128px run",
    "input": "Unmodified input",
    "gamma4": "RGB power 1/4",
    "clahe": "CLAHE on HSV value (clip limit 0.01)",
    "zero-dce": "Zero-DCE Epoch99 (non-commercial use only)",
    **{f"sci-{n}": f"SCI CVPR {n}" for n in ("easy", "medium", "difficult")},
}


def to_image(x):
    return Image.fromarray(np.rint(x.clip(0, 1) * 255).astype(np.uint8))


def generator(path, device):
    model = load_model(path, device)
    print(f"  {path.name} sha256={sha256(path.read_bytes()).hexdigest()}")
    return lambda image: enhance(model, image, device)


def build(name, device, cache):
    if name == "refined":
        return generator(WEIGHTS / "refined.pt", device)
    if name == "chain":
        return generator(WEIGHTS / "sight.pt", device)
    if name == "chain10":
        return generator(WEIGHTS / "lol-skip-10.pt", device)
    if name == "input":
        return lambda im: im
    if name == "gamma4":
        return lambda im: to_image((np.asarray(im) / 255.0) ** 0.25)
    if name == "clahe":
        return lambda im: to_image(equalize_adapthist(np.asarray(im), clip_limit=0.01))
    return peer(name, device, cache)


def named(specs, used):
    paths = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if (not sep or not path or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                or name in {"reference", "source"} or name in used or name in paths):
            raise ValueError(f"Expected a unique NAME=PATH, got {spec}")
        paths[name] = Path(path)
    return paths


def real_keys(mapping):
    # Never zip sorted directory listings. Keep low00690 as the output key.
    result = {}
    for key, value in mapping.items():
        key = re.sub(r"^normal(?=[0-9]+$)", "low", key)
        if key in result:
            raise ValueError(f"Duplicate normalized ID {key}")
        result[key] = value
    return result


def dataset(args, split):
    if split == "custom":
        return files(args.input), files(args.reference) if args.reference else None
    low, gt = SPLITS[split]
    dark = files(args.root / low)
    expected = {p.stem: p for _, p in entries(split) if p.parent == Path(low)}
    match(expected, dark, split)
    refs = files(args.root / gt) if gt else None
    return dark, real_keys(refs) if split == "real" else refs


def summarize(rows, edge):
    policy = f"long edge ≤ {edge} px" if edge else "native resolution"
    lines = ["# Low-light benchmark", "", f"RGB8 · {policy} · arithmetic means per image", ""]
    if any("psnr" in r for r in rows):
        lines += ["PSNR (dB), SSIM and MSE use the paired reference.", ""]
    if any("brisque" in r for r in rows):
        lines += ["Lower BRISQUE is preferable on its own scale. It cannot measure fidelity to the scene.",
                  "Mean RGB (0–255) describes exposure.", ""]
    for split in dict.fromkeys(row["split"] for row in rows):
        block = [r for r in rows if r["split"] == split]
        lines += [f"## {split}", ""]
        if split == "lol" and any(r["model"] in {"chain", "refined"} for r in block):
            lines += ["**Development split** · Used to select the base checkpoint for chain and refined.", ""]
        if split == "real":
            lines += ["**Overlap warning** · 91 of these 100 pairs share at least one image with "
                      "LOL-v1 our485 in the pinned mirrors. Check your training split with overlap.py.", ""]
        paired = "psnr" in block[0]
        keys = ("psnr", "ssim", "mse") if paired else ("brisque", "mean_rgb")
        header = "PSNR ↑ | SSIM ↑ | MSE ↓" if paired else "BRISQUE ↓ | Mean RGB"
        lines.extend([f"| Model | N | {header} |",
                      "| --- | ---: |" + " ---: |" * len(keys)])
        table = []
        for name in dict.fromkeys(r["model"] for r in block):
            group = [r for r in block if r["model"] == name]
            means = [np.mean([r[k] for r in group]) for k in keys]
            values = [f"{v:.4f}" if k == "ssim" else f"{v:.2f}" for k, v in zip(keys, means)]
            table.append((means[0], f"| {name} | {len(group)} | " + " | ".join(values) + " |"))
        lines += [line for _, line in sorted(table, key=lambda x: x[0], reverse=paired)] + [""]
    return "\n".join(lines)


def save_view(root, split, key, images, gallery):
    paths = {}
    for label, image in images.items():
        dest = root / split / label / (key + ".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        image.save(dest)
        paths[label] = quote(dest.relative_to(root).as_posix())
    w, h = images["input"].size
    gallery.append(dict(title=f"{split} / {key}", size=f"{w} × {h}", images=paths))


def write_gallery(root, gallery):
    template = Path(__file__).with_name("viewer") / "compare.html"
    payload = json.dumps(gallery).replace("<", r"\u003c")
    page = template.read_text(encoding="utf-8").replace("/*ITEMS*/[]", payload)
    (root / "index.html").write_text(page, encoding="utf-8")


def run(args):
    splits = args.splits or ["custom"]
    checkpoints = named(args.checkpoint, MODELS)
    predictions = named(args.predictions, set(MODELS) | set(checkpoints))
    names = args.models or ([] if checkpoints or predictions else ["refined"])
    if len(set(names)) != len(names) or len(set(splits)) != len(splits):
        raise ValueError("Specify each model and split only once")
    if predictions and len(splits) > 1:
        raise ValueError("Use one split at a time with --predictions")
    if args.only_save and (predictions or args.reference):
        raise ValueError("--only-save takes input images and models only")
    sources = [args.input, args.reference, *predictions.values()] if args.input else [args.root, *predictions.values()]
    for source in filter(None, sources):
        src, dst = source.resolve(), args.out.resolve()
        if dst == src or src in dst.parents or (args.save or args.only_save) and any(
                (dst / split) in (src, *src.parents) for split in splits):
            raise ValueError("Choose --out outside the input folders")
    if args.save or args.only_save:
        for split in splits:
            for label in ("input", "reference", *names, *checkpoints, *predictions):
                target = args.out / split / label
                if target.exists() and any(target.iterdir()):
                    raise FileExistsError(f"Choose a fresh --out to avoid mixing images in {target}")
    device = device_for(args.device)
    models = {name: build(name, device, args.cache) for name in names}
    models.update({name: generator(path, device) for name, path in checkpoints.items()})
    gallery = []
    score = None
    rows = []
    for split in splits:
        dark, refs = dataset(args, split)
        if refs:
            match(dark, refs, "reference")
        elif score is None and not args.only_save:
            score = brisque(args.cache)
        saved = {name: files(path) for name, path in predictions.items()}
        for name, index in saved.items():
            match(dark, index, name)
        print(f"{split} | {len(dark)} images | {device}", flush=True)
        for key, path in dark.items():
            rgb = read(path)
            native = rgb.size
            if args.max_edge:
                rgb.thumbnail((args.max_edge,) * 2, Image.Resampling.BICUBIC)
            if refs and not args.only_save:
                ref = read(refs[key])
                if ref.size != native:
                    raise ValueError(f"Reference size mismatch for {key}")
                if args.max_edge:
                    ref.thumbnail((args.max_edge,) * 2, Image.Resampling.BICUBIC)
            views = {"input": rgb}
            for name in [*models, *saved]:
                if name in saved:
                    out = read(saved[name][key])
                else:
                    out = models[name](rgb)
                if out.size != rgb.size:
                    raise ValueError(f"{name}/{key} has size {out.size}, expected {rgb.size}")
                if args.save or args.only_save:
                    views[name] = out
                if args.only_save:
                    continue
                row = dict(split=split, image=key, model=name, width=out.width, height=out.height)
                if refs:
                    row["mse"], row["ssim"], row["psnr"] = metrics(out, ref)
                else:
                    row.update(brisque=score(out), mean_rgb=float(np.asarray(out).mean()))
                rows.append(row)
            if args.save or args.only_save:
                if refs and not args.only_save:
                    views["reference"] = ref
                save_view(args.out, split, key, views, gallery)
    if gallery:
        write_gallery(args.out, gallery)
        print(f"Compare images in {args.out / 'index.html'}")
    if args.only_save:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = summarize(rows, args.max_edge)
    (args.out / "report.md").write_text(report, encoding="utf-8")
    print(report)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--list", action="store_true", help="Show available models")
    src.add_argument("--splits", choices=SPLITS, nargs="+")
    src.add_argument("--input", type=Path, help="Custom image or directory")
    p.add_argument("--reference", type=Path, help="Paired directory for custom inputs")
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--models", nargs="+", choices=MODELS)
    p.add_argument("--checkpoint", action="append", default=[], metavar="NAME=FILE")
    p.add_argument("--predictions", action="append", default=[], metavar="NAME=FOLDER")
    p.add_argument("--save", action="store_true", help="Also keep lossless output images")
    p.add_argument("--only-save", action="store_true", help="Run inference without metrics")
    p.add_argument("--max-edge", type=int, default=0, help="Cap long side before inference, preserving aspect")
    p.add_argument("--cache", type=Path, default=Path("runs/assets"))
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("runs/zoo"))
    args = p.parse_args(argv)
    if args.reference and not args.input:
        p.error("--reference requires --input")
    if args.max_edge < 0:
        p.error("--max-edge must be non-negative")
    return args


if __name__ == "__main__":
    opts = parse()
    if opts.list:
        for key, label in MODELS.items():
            print(f"{key:16} {label}")
    else:
        run(opts)
