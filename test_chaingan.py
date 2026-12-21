"""CPU checks on generated samples. Run with python -m unittest."""

import csv
import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from benchmark import evaluate, match, metrics
from images import files
from inference import load_model, run
from model import ChainGAN, Generator, brightness, discriminator
from train import train


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_architecture(self):
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            self.assertEqual(discriminator()(x).shape[-2:], (15, 15))
            self.assertEqual(discriminator(True)(x).shape[-2:], (30, 30))
        self.assertEqual(len(ChainGAN().forward_chain), 2)
        self.assertEqual(len(ChainGAN(True).forward_chain), 1)

    def test_skip_paths(self):
        x = torch.randn(1, 3, 33, 45)
        for cumulative in (True, False):
            gen = Generator(cumulative)
            x1 = gen.block1(x)
            x3 = gen.block3(gen.block2(x1))
            skip = x1 + x3
            x5 = gen.block5(gen.block4(skip))
            expected = gen.out(x5 + (skip if cumulative else x3))
            torch.testing.assert_close(gen(x), expected)
        basic = discriminator(basic70=True)
        self.assertIsInstance(basic[1], torch.nn.LeakyReLU)
        self.assertEqual(basic(torch.randn(1, 3, 64, 64)).shape[-2:], (6, 6))

    def test_checkpoint_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            x = torch.randn(1, 3, 32, 32)
            for mode in (False, True):
                model = ChainGAN(cumulative_skip=mode)
                config = {"single": False}
                if mode:
                    config["cumulative_skip"] = True
                torch.save(dict(config=config, forward=model.forward_chain.state_dict()), path)
                torch.testing.assert_close(load_model(path, "cpu")(x), model(x))

    def test_brightness(self):
        b = torch.zeros(2, 3, 2, 2)
        self.assertEqual(brightness(b, b).item(), 0)
        self.assertAlmostEqual(brightness(b - 0.5, b).item(), math.log(2) - 0.2, places=5)
        self.assertTrue(torch.isfinite(brightness(b - 1, b)))

    def test_losses(self):
        d, b = torch.rand(2, 3, 32, 32) - 1, torch.rand(2, 3, 32, 32)
        identity = torch.nn.Identity()
        for single in [True, False]:
            model = ChainGAN(single)
            terms, _, _ = model.losses(d, b, identity, identity)
            self.assertEqual(len(terms), 3 if single else 6)
            sum(terms.values()).backward()
            for param in model.parameters():
                self.assertTrue(torch.isfinite(param.grad).all())
            terms, _, _ = model.losses(d, b, identity, identity, identity=False, use_brightness=False)
            self.assertEqual(set(terms), {"adv", "chain_cycle"} | (set() if single else {"link_cycle"}))

    def test_metrics(self):
        a = np.zeros((32, 32, 3), dtype=np.uint8)
        self.assertEqual(metrics(a, a), (0, 1, math.inf))
        mse, _, psnr = metrics(a, a + 255)
        self.assertEqual((mse, psnr), (65025, 0))
        with self.assertRaises(ValueError):
            match({"a": 1}, {"b": 1}, "test")

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            low, high, out = [root / k for k in ("low", "high", "run")]
            rng = np.random.default_rng(42)
            for directory, offset in [(low, 0), (high, 128)]:
                directory.mkdir()
                for i in range(3):
                    rgb = rng.integers(0, 128, (41, 39, 3), dtype=np.uint8) + offset
                    Image.fromarray(rgb).save(directory / f"{i}.png")
            args = Namespace(dark=str(low), bright=str(high), out=str(out), resume=None,
                             device="cpu", epochs=1, lr=0.0002, size=32, workers=0,
                             batch_size=2, seed=42, save_every=1, patch70=False, basic70=True,
                             non_saturating=True, single=False, cumulative_skip=True,
                             no_identity=False, no_brightness=False)
            train(args)
            self.assertTrue((out / "latest.pt").exists())
            self.assertTrue((out / "enhance-001.pt").exists())
            checkpoint = out / "enhance.pt"
            run(checkpoint, low, root / "pred", "cpu")
            with Image.open(files(root / "pred")["0"]) as image:
                self.assertEqual(image.size, (39, 41))
            evaluate(Namespace(dark=low, reference=high, predictions=[f"saved={root}/pred"],
                               device="cpu", checkpoint=checkpoint, input_size=None,
                               csv=root / "results.csv", size=32))
            with open(root / "results.csv") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 12)
            self.assertEqual([r["mse"] for r in rows if r["method"] == "ChainGAN"],
                             [r["mse"] for r in rows if r["method"] == "saved"])
