"""Download only the selected public test splits, preserving source filenames."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import urlopen

from PIL import Image

PAIRED = "https://huggingface.co/datasets/apeanut/data4LLIE/resolve/73482cc0cd72f391b265e25e7334fd4acfc69405/"
UNPAIRED = "https://raw.githubusercontent.com/smallsmallchiken/Low-Light/53032c3ea9039e05694821412598552b67dc985c/"
SPLITS = {
    "lol": ("LOLdataset/eval15/low", "LOLdataset/eval15/high"),
    "real": ("lol-v2-real/Test/Low", "lol-v2-real/Test/Normal"),
    "synthetic": ("lol-v2-synthetic/Test/Low", "lol-v2-synthetic/Test/Normal"),
    **{d.lower(): (d, None) for d in ("LIME", "DICM", "MEF", "NPE", "VV")},
}


def entries(split):
    low, gt = SPLITS[split]
    for name in (Path(__file__).parent / "manifests" / "splits.txt").read_text().splitlines():
        path = Path(name)
        if str(path.parent) == low:
            yield (PAIRED if gt else UNPAIRED), path
            if gt:
                target = path.name.replace("low", "normal", 1) if split == "real" else path.name
                yield PAIRED, Path(gt) / target


def get_image(root, base, path):
    dest = root / path
    if dest.exists():
        with Image.open(dest) as im:
            im.verify()
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            with urlopen(base + quote(path.as_posix()), timeout=45) as response:
                temp.write_bytes(response.read())
            with Image.open(temp) as im:
                im.verify()
            temp.replace(dest)
            return
        except OSError:
            temp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", choices=SPLITS, nargs="+")
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=5) as pool:
        for split in dict.fromkeys(args.splits):
            jobs = [pool.submit(get_image, args.root, *item) for item in entries(split)]
            for job in jobs:
                job.result()
            print(f"{split} | {len(jobs)} files in {args.root}", flush=True)
