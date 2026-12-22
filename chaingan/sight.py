"""Training components for the April 2020 CycleGAN-based experiment."""

import random

import torch
from torch import nn

from chaingan.images import read, tensor


def initialize(layer):
    if isinstance(layer, nn.Conv2d):
        nn.init.normal_(layer.weight, 0, 0.02)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


def crop(path, size):
    # 286 -> 256 in the archived options. Keep the same margin for small tests.
    image = read(path, size + 30)
    x, y = torch.randint(31, (2,)).tolist()
    patch = tensor(image.crop((x, y, x + size, y + size)))
    return patch.flip(-1) if torch.rand(()) < 0.5 else patch


class ReplayPool:
    """Draw a past fake half the time once this domain's pool is full."""

    def __init__(self, capacity=50):
        self.capacity = capacity
        self.images = []

    def query(self, batch):
        selected = []
        for image in batch.detach():
            if len(self.images) < self.capacity:
                self.images.append(image.clone())
            elif self.capacity and random.random() > 0.5:
                slot = random.randrange(self.capacity)
                self.images[slot], image = image.clone(), self.images[slot]
            selected.append(image)
        return torch.stack(selected)
