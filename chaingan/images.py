"""Shared RGB image I/O. Model tensors are CHW in [-1, 1]."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


def files(root):
    root = Path(root)
    paths = [root] if root.is_file() else sorted(root.rglob("*"))
    index = {}
    for path in paths:
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
            continue
        relative = Path(path.name) if root.is_file() else path.relative_to(root)
        key = relative.with_suffix("").as_posix()
        if key in index:
            raise ValueError(f"Duplicate image stem {key} in {root}")
        index[key] = path
    if not index:
        raise ValueError(f"No images in {root}")
    return index


def read(path, size=None):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    if size:
        rgb = rgb.resize((size, size), Image.Resampling.BICUBIC)
    return rgb


def tensor(rgb):
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 127.5 - 1


def to_rgb(x):
    values = ((x.detach().cpu() + 1) * 127.5).round().clamp(0, 255).byte()
    return Image.fromarray(values.permute(1, 2, 0).numpy())


def device_for(name):
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return name
