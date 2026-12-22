"""Enhance one image or a folder, preserving relative paths as PNGs."""

import argparse
import json
from pathlib import Path

import torch

from chaingan.denoise import denoise
from chaingan.images import device_for, files, read, tensor, to_rgb
from chaingan.model import Generator


def load_model(checkpoint, device):
    if Path(checkpoint).suffix == ".safetensors":
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise RuntimeError("Install safetensors to use this checkpoint") from exc
        with safe_open(str(checkpoint), framework="pt", device="cpu") as archive:
            config = json.loads((archive.metadata() or {}).get("chaingan", "{}"))
            if not isinstance(config, dict) or any(type(config.get(k)) is not bool
                                                   for k in ("single", "cumulative_skip")):
                raise ValueError("Missing or invalid ChainGAN architecture metadata")
            state = dict(config=config, forward={k: archive.get_tensor(k) for k in archive.keys()})
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "forward" not in state:
        raise ValueError("Expected the inference checkpoint enhance.pt")
    stages = 1 if state["config"]["single"] else 2
    cumulative = state["config"].get("cumulative_skip", False)
    model = torch.nn.Sequential(*(Generator(cumulative) for _ in range(stages)))
    model.load_state_dict(state["forward"])
    return model.eval().to(device)


@torch.inference_mode()
def enhance(model, image, device, cleanup=False):
    x = tensor(image).unsqueeze(0).to(device)
    pred = model(x)
    return to_rgb((denoise(pred) if cleanup else pred)[0])


def run(checkpoint, source, output, device="auto", size=None, cleanup=False):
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
        result = enhance(model, read(path, size), device, cleanup)
        out.parent.mkdir(parents=True, exist_ok=True)
        result.save(out)
    print(f"Saved {len(paths)} PNGs in {destination}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    bundled = root / "weights/refined.pt"
    p.add_argument("--checkpoint", default=bundled if bundled.is_file() else root / "model.safetensors")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--size", type=int, help="Resize to this square before enhancement")
    p.add_argument("--denoise", action="store_true", help="Apply adaptive luma and chroma denoising")
    args = p.parse_args()
    run(args.checkpoint, args.input, args.output, args.device, args.size, args.denoise)
