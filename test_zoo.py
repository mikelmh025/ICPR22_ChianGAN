import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fetch import entries
from overlap import fingerprint
from peers import asset
from zoo import parse, real_keys, run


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

    def test_unpaired_and_save_only(self):
        with patch("zoo.brisque", return_value=lambda im: 12.5) as scorer:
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
