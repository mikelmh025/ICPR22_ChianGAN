"""Optional restoration fine-tuning for a pretrained two-stage ChainGAN."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from images import device_for, files, read, tensor
from inference import load_model


class Patches(Dataset):
    """Only the clean images supply targets. Real low-light images are independent."""
    def __init__(self, dark, bright, size):
        self.dark = list(files(dark).values())
        self.bright = list(files(bright).values())
        self.size = size

    def crop(self, path):
        rgb = read(path)
        s = self.size
        if min(rgb.size) < s:
            raise ValueError(f"Crop size {s} exceeds image size {rgb.size} in {path}")
        x, y = (torch.randint(n - s + 1, ()).item() for n in rgb.size)
        patch = tensor(rgb.crop((x, y, x + s, y + s)))
        return patch.flip(-1) if torch.rand(()) < 0.5 else patch

    def __getitem__(self, index):
        j = torch.randint(len(self.dark), ()).item()
        return self.crop(self.bright[index]), self.crop(self.dark[j])

    def __len__(self):
        return len(self.bright)


def degrade(clean):
    """Approximate exposure, shot and read noise on normalized RGB."""
    def uniform(low, high):
        return torch.empty((len(clean), 1, 1, 1), device=clean.device).uniform_(low, high)

    rgb = clean.add(1).mul(0.5)
    dim = rgb.pow(uniform(1.4, 3.2)) * uniform(0.18, 0.9)
    sigma = (dim * uniform(0.0001, 0.003) + uniform(0.002, 0.022).square()).sqrt()
    noisy = (dim + torch.randn_like(dim) * sigma).clamp(0, 1)
    return (noisy * 255).round() / 127.5 - 1


def train(a):
    if min(a.lr, a.epochs, a.size, a.batch_size) <= 0 or a.anchor < 0 or not 0 <= a.ema < 1:
        raise ValueError("Check learning rate, epochs, patch size, batch size, anchor and EMA")
    device = device_for(a.device)
    torch.manual_seed(a.seed)
    data = Patches(a.dark, a.bright, a.size)
    loader = DataLoader(data, a.batch_size, shuffle=True, num_workers=a.workers,
                        persistent_workers=a.workers > 0)
    teacher = load_model(a.checkpoint, device).requires_grad_(False)
    if len(teacher) != 2:
        raise ValueError("Use a two-stage ChainGAN checkpoint")
    student = deepcopy(teacher).train().requires_grad_(True)
    ema = deepcopy(teacher)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr, betas=(0.9, 0.999))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(loader))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.pt")):
        raise FileExistsError(f"Choose a new output directory instead of {out}")
    config = dict(vars(a), single=False, cumulative_skip=teacher[0].cumulative_skip)
    for epoch in range(1, a.epochs + 1):
        totals = torch.zeros(2, device=device)
        for clean, dark in loader:
            clean = clean.to(device)
            opt.zero_grad(set_to_none=True)
            restoration = F.l1_loss(student(degrade(clean)), clean)
            anchor = clean.new_zeros(())
            if a.anchor:
                dark = dark.to(device)
                anchor = F.l1_loss(student(dark), teacher(dark))
            (restoration + a.anchor * anchor).backward()
            opt.step()
            schedule.step()
            with torch.no_grad():
                for mean, param in zip(ema.parameters(), student.parameters()):
                    mean.lerp_(param, 1 - a.ema)
                totals += torch.stack((restoration, anchor))
        if not torch.isfinite(totals).all():
            raise FloatingPointError("Non-finite fine-tuning loss")
        loss, drift = (totals / len(loader)).tolist()
        print(f"epoch {epoch} reconstruction {loss:.5f} anchor {drift:.5f}", flush=True)
        for tag, net in [("ema", ema), ("raw", student)]:
            payload = dict(config=config, epoch=epoch, forward=net.state_dict(), variant=tag)
            temp = out / f"{tag}.tmp"
            torch.save(payload, temp)
            temp.replace(out / f"{tag}-{epoch:02d}.pt")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="weights/sight.pt")
    p.add_argument("--dark", default="LOLdataset/our485/low")
    p.add_argument("--bright", default="LOLdataset/our485/high")
    p.add_argument("--out", default="runs/refine")
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--anchor", type=float, default=0.5)
    p.add_argument("--ema", type=float, default=0.98)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse())
