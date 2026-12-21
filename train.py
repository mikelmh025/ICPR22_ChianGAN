"""Train on independently shuffled dark and bright folders."""

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from images import device_for, files, read, tensor
from model import ChainGAN, discriminator, discriminator_loss


class Unpaired(Dataset):
    def __init__(self, dark, bright, size):
        self.dark = list(files(dark).values())
        self.bright = list(files(bright).values())
        self.size = size

    def __len__(self):
        return max(len(self.dark), len(self.bright))

    def shuffle(self):
        def order(n):
            return torch.cat([torch.randperm(n) for _ in range(math.ceil(len(self) / n))])
        self.di = order(len(self.dark))
        self.bi = order(len(self.bright))

    def __getitem__(self, i):
        return (tensor(read(self.dark[self.di[i]], self.size)),
                tensor(read(self.bright[self.bi[i]], self.size)))


def step(g, ds, opt_g, opt_d, d, b, args):
    ds.requires_grad_(False)
    opt_g.zero_grad(set_to_none=True)
    terms, fake_d, fake_b = g.losses(
        d, b, *ds, identity=not args.no_identity, use_brightness=not args.no_brightness,
        non_saturating=args.non_saturating)
    loss_g = sum(terms.values())
    loss_g.backward()
    opt_g.step()

    ds.requires_grad_(True)
    opt_d.zero_grad(set_to_none=True)
    loss_d = discriminator_loss(ds[0], d, fake_d) + discriminator_loss(ds[1], b, fake_b)
    loss_d.backward()
    opt_d.step()
    return torch.stack([loss_g.detach(), loss_d.detach()])


def train(args):
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.size < 32:
        raise ValueError("Use positive epochs, batch size and lr, and size >= 32")
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    data = Unpaired(args.dark, args.bright, args.size)
    loader = DataLoader(data, args.batch_size, num_workers=args.workers)
    g = ChainGAN(args.single, args.cumulative_skip).to(device)
    ds = torch.nn.ModuleList([discriminator(args.patch70, args.basic70) for _ in range(2)]).to(device)
    opts = [torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.5, 0.999))
            for net in (g, ds)]
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs) for opt in opts]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        for flag in ("cumulative_skip", "basic70"):
            if state["config"].get(flag, False) != getattr(args, flag):
                raise ValueError(f"Resume with the original {flag} setting")
        for k in ("single", "patch70", "epochs", "lr", "no_identity", "no_brightness",
                  "non_saturating", "batch_size", "size"):
            if state["config"][k] != getattr(args, k):
                raise ValueError(f"Resume with original {k}={state['config'][k]}")
        for obj, saved in zip([g, ds, *opts, *schedulers], state["states"]):
            obj.load_state_dict(saved)
        start = state["epoch"]
        torch.set_rng_state(state["rng"])
        del state
    elif (out / "latest.pt").exists():
        raise FileExistsError(f"Choose a new --out or --resume {out}/latest.pt")

    print(f"{device} | dark {len(data.dark)} | bright {len(data.bright)} | {len(loader)} steps/epoch")
    for epoch in range(start, args.epochs):
        data.shuffle()
        total = torch.zeros(2, device=device)
        for i, (d, b) in enumerate(loader, 1):
            total += step(g, ds, *opts, d.to(device), b.to(device), args)
            if i % 100 == 0 or i == len(loader):
                gen, disc = (total / i).tolist()
                if not math.isfinite(gen + disc):
                    raise FloatingPointError("Non-finite loss. Try a lower --lr.")
                print(f"epoch {epoch+1}/{args.epochs} step {i} lr {opts[0].param_groups[0]['lr']:.3g} "
                      f"G {gen:.5f} D {disc:.5f}", flush=True)
        for scheduler in schedulers:
            scheduler.step()
        meta = dict(epoch=epoch + 1, config=vars(args))
        full = dict(**meta, states=[o.state_dict() for o in [g, ds, *opts, *schedulers]],
                    rng=torch.get_rng_state())
        small = dict(**meta, forward=g.forward_chain.state_dict())
        for name, payload in [("latest", full), ("enhance", small)]:
            tmp = out / (name + ".tmp")
            torch.save(payload, tmp)
            tmp.replace(out / (name + ".pt"))
        if args.save_every and (epoch + 1) % args.save_every == 0:
            torch.save(small, out / f"enhance-{epoch+1:03d}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dark", required=True)
    p.add_argument("--bright", required=True)
    p.add_argument("--out", default="runs/chain")
    p.add_argument("--resume")
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.04)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=0, help="Keep inference snapshots every N epochs")
    p.add_argument("--cumulative-skip", action="store_true",
                   help="Use the residual connections from the March 2020 PyTorch prototype")
    patches = p.add_mutually_exclusive_group()
    patches.add_argument("--patch70", action="store_true", help="Table I with a 70x70 receptive field")
    patches.add_argument("--basic70", action="store_true", help="Prototype's basic 70x70 PatchGAN")
    p.add_argument("--non-saturating", action="store_true")
    p.add_argument("--single", action="store_true", help="Remove the middle stage")
    p.add_argument("--no-identity", action="store_true")
    p.add_argument("--no-brightness", action="store_true")
    train(p.parse_args())
