"""Build a local, offline inference bundle. No Hub login or upload is performed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch

from inference import load_model

ROOT = Path(__file__).resolve().parent.parent


def export(checkpoint, destination):
    from safetensors.torch import save_file
    model = load_model(checkpoint, "cpu")
    config = dict(single=len(model) == 1, cumulative_skip=model[0].cumulative_skip)
    save_file(model.state_dict(), str(destination), metadata={"chaingan": json.dumps(config, sort_keys=True)})
    restored = load_model(destination, "cpu")
    torch.testing.assert_close(model.state_dict(), restored.state_dict(), rtol=0, atol=0)
    with torch.inference_mode():
        for h, w in ((33, 47), (128, 128)):
            x = torch.linspace(-1, 1, 3 * h * w).reshape(1, 3, h, w)
            torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)


def build(out):
    if out.exists():
        raise FileExistsError(f"Choose a new directory for the release bundle: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        (stage / "chaingan").mkdir()
        for name in ("chaingan/__init__.py", "chaingan/model.py", "chaingan/images.py",
                     "chaingan/denoise.py", "inference.py", "LICENSE", "ChainGAN-ICPR2022.pdf"):
            copyfile(ROOT / name, stage / name)
        copyfile(ROOT / "docs/MODEL_CARD.md", stage / "README.md")
        (stage / "requirements.txt").write_text("torch>=2.3\nPillow>=10\nnumpy>=1.24\nsafetensors>=0.4\n")
        for key, filename in [("refined", "model"), ("sight", "unpaired"),
                              ("single-base", "single-base"), ("single-refined", "single-refined")]:
            export(ROOT / f"weights/{key}.pt", stage / f"{filename}.safetensors")
        for name in ("refinement/holdout.csv", "ablation/holdout.csv", "ablation/speed.csv",
                     "paired/scores.csv", "paired/strata.csv", "unpaired/scores.csv",
                     "holdout/scores.csv", "latency.csv", "denoise/selection.csv"):
            dst = stage / "results" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            copyfile(ROOT / "results" / name, dst)
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        (stage / "SHA256SUMS").write_text("".join(
            f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(stage).as_posix()}\n" for p in files))
        stage.rename(out)
    print(f"Verified local model bundle at {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/huggingface"))
    torch.set_num_threads(2)
    build(parser.parse_args().out)
