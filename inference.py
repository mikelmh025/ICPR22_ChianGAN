"""Enhance one image or a folder, preserving relative paths as PNGs."""

import argparse
from pathlib import Path

import torch

from images import device_for, files, read, tensor, to_rgb
from model import Generator


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "forward" not in state:
        raise ValueError("Expected the inference checkpoint enhance.pt")
    stages = 1 if state["config"]["single"] else 2
    cumulative = state["config"].get("cumulative_skip", False)
    model = torch.nn.Sequential(*(Generator(cumulative) for _ in range(stages)))
    model.load_state_dict(state["forward"])
    return model.eval().to(device)


@torch.inference_mode()
def enhance(model, image, device):
    x = tensor(image).unsqueeze(0).to(device)
    return to_rgb(model(x)[0])


def run(checkpoint, source, output, device="auto", size=None):
    device = device_for(device)
    model = load_model(checkpoint, device)
    root = Path(source).resolve()
    destination = Path(output).resolve()
    if destination == root or root in destination.parents:
        raise ValueError("Choose an output folder outside the input tree")
    paths = files(root)
    for key, path in paths.items():
        out = destination / (key + ".png")
        if out.resolve() == path.resolve():
            raise ValueError(f"Refusing to overwrite input {path}")
        result = enhance(model, read(path, size), device)
        out.parent.mkdir(parents=True, exist_ok=True)
        result.save(out)
    print(f"Saved {len(paths)} PNGs in {destination}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=Path(__file__).with_name("weights") / "refined.pt")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--size", type=int, help="Resize to this square before enhancement")
    args = p.parse_args()
    run(args.checkpoint, args.input, args.output, args.device, args.size)
