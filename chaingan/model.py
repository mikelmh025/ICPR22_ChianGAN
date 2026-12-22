"""ChainGAN generators, discriminators and objectives (ICPR 2022)."""

import torch
from torch import nn
from torch.nn import functional as F


def cir(channels):
    return nn.Sequential(nn.Conv2d(channels, 64, 3, padding=1),
                         nn.InstanceNorm2d(64), nn.ReLU())


class Generator(nn.Module):
    def __init__(self, cumulative_skip=False):
        super().__init__()
        self.cumulative_skip = cumulative_skip
        self.block1 = cir(3)
        self.block2 = cir(64)
        self.block3 = cir(64)
        self.block4 = cir(64)
        self.block5 = cir(64)
        self.out = nn.Sequential(nn.Conv2d(64, 3, 3, padding=1), nn.Tanh())

    def forward(self, x):
        x1 = self.block1(x)
        x3 = self.block3(self.block2(x1))
        residual = x3 + x1
        x5 = self.block5(self.block4(residual))
        # The March 2020 generator reuses the sum at both skip connections.
        return self.out(x5 + (residual if self.cumulative_skip else x3))


def discriminator(patch70=False, basic70=False):
    # Table I uses stride 2 at block3. Stride 1 yields the 70x70 patch in the text.
    layers = [nn.Conv2d(3, 64, 4, 2, 1)]
    if basic70:
        # The prototype's basic PatchGAN activates even its first convolution.
        layers.append(nn.LeakyReLU(0.2))
    for c, stride in zip((128, 256, 512), (2, 2, 1 if patch70 or basic70 else 2)):
        layers.extend([nn.Conv2d(c // 2, c, 4, stride, 1),
                       nn.InstanceNorm2d(c), nn.LeakyReLU(0.2)])
    return nn.Sequential(*layers, nn.Conv2d(512, 1, 4, 1, 1))


def brightness(m, b, r=0.2, t=0.4):
    """Eqs. 6–7. Average log ratios over the batch before applying the hinge."""
    log_m = torch.log((m + 1) / 2 + 1e-6)
    log_b = torch.log((b + 1) / 2 + 1e-6)
    return ((log_m - log_b).mean(0).sub(r).abs() - t).relu().mean()


def adversarial(logits, non_saturating=False, lsgan=False):
    if lsgan:
        return (logits - 1).square().mean()
    if non_saturating:
        return F.softplus(-logits).mean()
    return -F.softplus(logits).mean()  # log(1 - sigmoid(logits))


def discriminator_loss(net, real, fake, lsgan=False):
    if lsgan:
        return 0.5 * ((net(real) - 1).square().mean() + net(fake.detach()).square().mean())
    return F.softplus(-net(real)).mean() + F.softplus(net(fake.detach())).mean()


class ChainGAN(nn.Module):
    def __init__(self, single=False, cumulative_skip=False):
        super().__init__()
        self.single = single
        self.forward_chain = nn.Sequential(Generator(cumulative_skip))
        self.reverse_chain = nn.Sequential(Generator(cumulative_skip))
        if not single:
            self.forward_chain.append(Generator(cumulative_skip))
            self.reverse_chain.append(Generator(cumulative_skip))

    def forward(self, d):
        return self.forward_chain(d)

    def losses(self, d, b, dd, db, *, identity=True, use_brightness=True,
               non_saturating=False, lsgan=False):
        """Return weighted generator terms and endpoint fakes for the D step."""
        l1 = F.l1_loss
        losses = {}
        if self.single:
            fake_b, fake_d = self(d), self.reverse_chain(b)
        else:
            dm, mb = self.forward_chain
            bm, md = self.reverse_chain
            m_d, m_b = dm(d), bm(b)
            fake_b, fake_d = mb(m_d), md(m_b)
            # Medium inputs for cycles starting at m. No third dataset needed.
            m = 2 * ((b + 1) / 2).square() - 1
            losses["link_cycle"] = 0.05 * (
                l1(md(m_d), d) + l1(mb(m_b), b)
                + l1(dm(md(m)), m) + l1(bm(mb(m)), m)
            )
            if identity:
                losses["link_id"] = 0.1 * (l1(dm(m), m) + l1(bm(m), m))
            if use_brightness:
                losses["brightness"] = 0.1 * (brightness(m_d, fake_b) + brightness(m_b, b))

        losses["adv"] = 0.05 * (adversarial(dd(fake_d), non_saturating, lsgan)
                                + adversarial(db(fake_b), non_saturating, lsgan))
        losses["chain_cycle"] = 0.1 * (l1(self.reverse_chain(fake_b), d) + l1(self(fake_d), b))
        if identity:
            losses["chain_id"] = 0.1 * (l1(self.reverse_chain(d), d) + l1(self(b), b))
        return losses, fake_d, fake_b
