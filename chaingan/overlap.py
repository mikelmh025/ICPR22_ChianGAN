"""Report decoded RGB duplicates across training and evaluation, ignoring filenames."""
import argparse
import csv
from statistics import mean
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from chaingan.fetch import SPLITS
from chaingan.images import files, read
from chaingan.zoo import dataset


def fingerprint(path):
    rgb = read(path)
    h = sha256(str(rgb.size).encode())
    h.update(rgb.tobytes())
    return h.digest()


def audit(train, test):
    return {name for name, digest in test.items() if digest in train}


def stratify(path, split, keys, overlap):
    """Recompute per-method means on disjoint groups of test IDs."""
    with path.open() as stream:
        data = [r for r in csv.DictReader(stream) if r["split"] == split]
    if not data:
        raise ValueError(f"No scores for {split}")
    for model in sorted({r["model"] for r in data}):
        rows = [r for r in data if r["model"] == model]
        if len(rows) != len(keys) or {r["image"] for r in rows} != keys:
            raise ValueError(f"{model} scores do not match {split}")
        for label, group in (("match", overlap), ("no-match", keys - overlap)):
            if not group:
                continue
            part = [r for r in rows if r["image"] in group]
            result = dict(split=split, model=model, training_match=label, n=len(part))
            for field in ("psnr", "ssim", "mse", "lpips"):
                if rows[0].get(field):
                    result[field] = mean(float(r[field]) for r in part)
            yield result


def main(args):
    groups = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        def index(paths):
            return dict(zip(paths, pool.map(fingerprint, paths.values())))

        low = set(index(files(args.train_low)).values())
        high = set(index(files(args.train_high)).values())
        print("Exact matches against training in the same domain, by decoded RGB size and pixels")
        print("split          pairs     low    high  either  neither")
        for split in args.splits:
            inputs, refs = dataset(args, split)
            if inputs.keys() != refs.keys():
                raise ValueError(f"Missing or extra references in {split}")
            dark = audit(low, index(inputs))
            bright = audit(high, index(refs))
            overlap = dark | bright
            if args.scores:
                groups.extend(stratify(args.scores, split, set(inputs), overlap))
            print(f"{split:14} {len(inputs):5} {len(dark):7} {len(bright):7} "
                  f"{len(overlap):7} {len(inputs) - len(overlap):8}")


    if groups:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(groups[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--train-low", default="LOLdataset/our485/low")
    parser.add_argument("--train-high", default="LOLdataset/our485/high")
    parser.add_argument("--splits", nargs="+", choices=[k for k, (_, gt) in SPLITS.items() if gt],
                        default=["lol", "real", "synthetic"])
    parser.add_argument("--scores", type=Path, help="Optional paired zoo CSV for stratified means")
    parser.add_argument("--csv", type=Path, default=Path("runs/strata.csv"))
    main(parser.parse_args())
