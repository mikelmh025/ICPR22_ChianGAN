from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import numpy as np
import torch

from inference import load_model
from chaingan.model import Generator
from chaingan import refine
from chaingan.tune import GRID, pairs, rank


class RefinementTests(unittest.TestCase):
    def test_candidates(self):
        self.assertEqual(len(set(GRID)), 9)
        scores = [dict(model="base", real=15., synthetic=14.),
                  dict(model="worse", real=14.74, synthetic=20.),
                  dict(model="better", real=14.75, synthetic=15.)]
        self.assertEqual([x["model"] for x in rank(scores)], ["better", "base", "worse"])

    def test_split(self):
        for source in ("real", "synthetic"):
            val = list(pairs("validation", source))
            holdout = list(pairs("holdout", source))
            self.assertEqual(len(val), 32)
            self.assertTrue(holdout)
            all_paths = [p for pair in val + holdout for p in pair]
            self.assertEqual(len(all_paths), len(set(all_paths)))
            for low, normal in val + holdout:
                self.assertEqual(low.name.removeprefix("low"), normal.name.removeprefix("normal"))
                self.assertIn("Train", low.parts)

    def test_degradation(self):
        torch.manual_seed(9)
        x = torch.ones(8, 3, 48, 48)
        y = refine.degrade(x)
        self.assertTrue(torch.all((y >= -1) & (y <= 1)))
        self.assertLess(y.mean().item(), 0.9)
        self.assertGreater(y.mean((1, 2, 3)).std().item(), 0.05)

    def test_update_and_export(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            init = root / "base.pt"
            net = torch.nn.Sequential(Generator(True), Generator(True))
            torch.save(dict(config=dict(single=False, cumulative_skip=True),
                            forward=net.state_dict()), init)
            rng = np.random.default_rng(15)
            for domain in ("low", "high"):
                (root / domain).mkdir()
                rgb = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
                Image.fromarray(rgb).save(root / domain / f"{domain}.png")
            out = root / "export"
            args = refine.parse(["--checkpoint", str(init), "--out", str(out), "--device", "cpu",
                                 "--dark", str(root / "low"), "--bright", str(root / "high"),
                                 "--workers", "0", "--size", "32", "--epochs", "1", "--ema", "0.5"])
            refine.train(args)
            ema = load_model(out / "ema-01.pt", "cpu")
            raw = load_model(out / "raw-01.pt", "cpu")
            for before, average, after in zip(net, ema, raw):
                self.assertTrue(after.cumulative_skip)
                self.assertFalse(torch.equal(before.block1[0].weight, after.block1[0].weight))
                for x, y, z in zip(before.parameters(), average.parameters(), after.parameters()):
                    torch.testing.assert_close(y, (x + z) / 2)
            with self.assertRaises(FileExistsError):
                refine.train(args)
