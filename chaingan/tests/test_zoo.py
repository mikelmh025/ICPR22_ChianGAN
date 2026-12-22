import csv
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from chaingan.fetch import entries
from chaingan.denoise import denoise
from chaingan.overlap import fingerprint, stratify
from chaingan.peers import asset, peer
from chaingan.zoo import parse, real_keys, run


class ModelZooTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rgb = Image.fromarray(np.arange(32 * 48 * 3, dtype=np.uint8).reshape(32, 48, 3))
        for part in ("dark", "gt", "pred"):
            folder = self.root / part / "nested"
            folder.mkdir(parents=True)
            self.rgb.save(folder / "a #1.png")

    def invoke(self, *extra):
        run(parse(["--input", str(self.root / "dark"), "--out", str(self.root / "report"), *extra]))

    def test_paired_and_external(self):
        self.invoke("--reference", str(self.root / "gt"), "--models", "gamma4", "clahe",
                    "--predictions", f"other={self.root / 'pred'}", "--save")
        with (self.root / "report/scores.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["model"] for r in rows], ["gamma4", "clahe", "other"])
        self.assertEqual(rows[-1]["mse"], "0.0")
        self.assertIn("a%20%231.png", (self.root / "report/index.html").read_text())
        self.assertNotIn("/*ITEMS*/[]", (self.root / "report/index.html").read_text())

    def test_lpips_report_and_gallery(self):
        with patch("chaingan.zoo.lpips_alex", return_value=lambda im, ref: 0.12345) as scorer:
            with self.assertRaisesRegex(ValueError, "paired"):
                self.invoke("--models", "input", "--lpips")
            self.invoke("--reference", str(self.root / "gt"), "--models", "gamma4",
                        "--save", "--lpips")
            scorer.assert_called_once()
        out = self.root / "report"
        self.assertIn("0.12345", (out / "scores.csv").read_text())
        self.assertIn("LPIPS ↓", (out / "report.md").read_text())
        self.assertIn('"lpips": "0.1235"', (out / "index.html").read_text())

    def test_stratify(self):
        scores = self.root / "scores.csv"
        scores.write_text("split,image,model,psnr,lpips\nreal,a,m,18,.3\nreal,b,m,22,.1\n")
        a, b = stratify(scores, "real", {"a", "b"}, {"a"})
        self.assertEqual((a["training_match"], a["psnr"]), ("match", 18))
        self.assertEqual((b["training_match"], b["lpips"]), ("no-match", 0.1))
        with self.assertRaisesRegex(ValueError, "do not match"):
            list(stratify(scores, "real", {"a", "b", "c"}, set()))

    @unittest.skipUnless(find_spec("safetensors"), "optional safetensors dependency")
    def test_cidnet_padding(self):
        from chaingan.cidnet import CIDNet
        from safetensors.torch import save_file
        path = self.root / "random.safetensors"
        save_file(CIDNet().state_dict(), str(path))
        with patch("chaingan.peers.asset", return_value=path):
            predict = peer("cidnet", "cpu", self.root)
        odd = self.rgb.crop((0, 0, 45, 31))
        self.assertEqual(predict(odd).size, odd.size)
        with self.assertRaisesRegex(ValueError, "8 pixels"):
            predict(odd.crop((0, 0, 4, 4)))

    def test_adaptive_denoising(self):
        flat = torch.full((1, 3, 31, 47), 0.25)
        noise = torch.rand(flat.shape, generator=torch.Generator().manual_seed(4)) - 0.5
        batch = torch.cat([flat, noise])
        clean = denoise(batch)
        self.assertTrue(torch.equal(batch, denoise(batch, strength=0)))
        self.assertTrue(torch.equal(clean[:1], flat))
        self.assertLess(clean[1].std(), noise.std())
        self.assertTrue(torch.isfinite(clean).all())
        torch.testing.assert_close(clean[1:], denoise(noise))

    def test_unpaired_and_save_only(self):
        with patch("chaingan.zoo.brisque", return_value=lambda im: 12.5) as scorer:
            self.invoke("--models", "input", "--max-edge", "24", "--only-save")
            scorer.assert_not_called()
            with Image.open(self.root / "report/custom/input/nested/a #1.png") as im:
                self.assertEqual(im.size, (24, 16))
            self.invoke("--models", "input")
            scorer.assert_called_once()
        text = (self.root / "report/scores.csv").read_text()
        self.assertIn("12.5", text)
        self.assertNotIn("psnr", text)

    def test_named_splits(self):
        sizes = dict(lol=30, real=200, synthetic=200, dicm=44, lime=10, mef=79, npe=75, vv=24)
        for split, count in sizes.items():
            paths = [path for _, path in entries(split)]
            self.assertEqual(len(paths), count)
            self.assertEqual(len(set(paths)), count)
        self.assertEqual(real_keys({"normal00690": 9}), {"low00690": 9})
        with self.assertRaises(ValueError):
            real_keys({"normal00690": 1, "low00690": 2})

    def test_reject_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self.invoke("--predictions", "chain=bad")
        with self.assertRaisesRegex(ValueError, "outside"):
            self.invoke("--out", str(self.root / "dark"), "--models", "input")
        self.rgb.resize((12, 12)).save(self.root / "gt/nested/a #1.png")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            self.invoke("--models", "input", "--reference", str(self.root / "gt"))

    def test_pixel_duplicate_and_cache_integrity(self):
        self.rgb.save(self.root / "different.bmp")
        self.assertEqual(fingerprint(self.root / "different.bmp"),
                         fingerprint(self.root / "dark/nested/a #1.png"))
        (self.root / "Epoch99.pth").write_bytes(b"bad cache")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            asset("Epoch99.pth", self.root)
