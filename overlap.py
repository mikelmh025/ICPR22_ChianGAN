"""Report decoded RGB duplicates across training and evaluation, ignoring filenames."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from fetch import SPLITS
from images import files, read
from zoo import dataset


def fingerprint(path):
    rgb = read(path)
    h = sha256(str(rgb.size).encode())
    h.update(rgb.tobytes())
    return h.digest()


def audit(train, test):
    return {name for name, digest in test.items() if digest in train}


def main(args):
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
            print(f"{split:14} {len(inputs):5} {len(dark):7} {len(bright):7} "
                  f"{len(overlap):7} {len(inputs) - len(overlap):8}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--train-low", default="LOLdataset/our485/low")
    parser.add_argument("--train-high", default="LOLdataset/our485/high")
    parser.add_argument("--splits", nargs="+", choices=[k for k, (_, gt) in SPLITS.items() if gt],
                        default=["lol", "real", "synthetic"])
    main(parser.parse_args())
