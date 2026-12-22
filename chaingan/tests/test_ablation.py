"""Offline checks for the stage control, profiling and local release export."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from chaingan import refine
from inference import load_model
from chaingan.model import Generator
from chaingan.package_hf import export
from chaingan.speed import measure


class AblationTests(unittest.TestCase):
    def test_single_refinement_roundtrip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial = root / "initial.pt"
            base = torch.nn.Sequential(Generator(True))
            torch.save(dict(config=dict(single=True, cumulative_skip=True),
                            forward=base.state_dict()), initial)
            for domain in ("low", "high"):
                folder = root / domain
                folder.mkdir()
                rgb = np.random.default_rng(19).integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
                Image.fromarray(rgb).save(folder / "test.png")
            args = refine.parse(["--dark", str(root / "low"), "--bright", str(root / "high"),
                                 "--checkpoint", str(initial), "--epochs", "1", "--size", "32",
                                 "--out", str(root / "output"), "--workers", "0", "--device", "cpu"])
            refine.train(args)
            for variant in ("raw", "ema"):
                model = load_model(root / "output" / f"{variant}-01.pt", "cpu")
                self.assertEqual(len(model), 1)
                self.assertTrue(model[0].cumulative_skip)
                self.assertFalse(torch.equal(model[0].block1[0].weight, base[0].block1[0].weight))

    def test_profile_counts(self):
        net = torch.nn.Sequential(Generator(True))
        x = torch.randn(1, 3, 32, 33)
        row = measure(net, x, warmup=1, repeats=2)
        self.assertEqual(row["parameters"], 151235)
        self.assertAlmostEqual(row["conv_gmac"], (151235 - 323) * 32 * 33 / 1e9)
        self.assertGreater(row["median_ms"], 0)

    @unittest.skipUnless(find_spec("safetensors"), "optional safetensors dependency")
    def test_release_roundtrip(self):
        from safetensors.torch import save_file
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "export.safetensors"
            for single in (True, False):
                model = torch.nn.Sequential(*(Generator(True) for _ in range(1 if single else 2)))
                torch.save(dict(config=dict(single=single, cumulative_skip=True),
                                forward=model.state_dict()), root / "input.pt")
                export(root / "input.pt", dest)
                self.assertEqual(len(load_model(dest, "cpu")), len(model))
            save_file(model.state_dict(), str(dest))
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_model(dest, "cpu")
