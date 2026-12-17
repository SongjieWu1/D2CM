import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from d2cm.infer import load_grid


ROOT = Path(__file__).resolve().parents[1]


class DemoFiles(unittest.TestCase):
    def test_coffee_replay(self):
        folder = ROOT / "examples/tar"
        (row,) = json.loads((folder / "ids.json").read_text())
        self.assertEqual(row["prompt"], (folder / "prompt.txt").read_text().strip())
        self.assertEqual(row["model"], "csuhan/Tar-7B-v0.1")
        self.assertEqual((row["resolution"], row["steps"], row["seed"]), (512, 50, 42))
        ids = load_grid(row, folder, "llamagen", "cpu")
        self.assertEqual(tuple(ids.shape), (1, 32, 32))
        self.assertTrue(0 <= ids.min() and ids.max() < 16384)
        noise = np.load(folder / row["noise"], allow_pickle=False)
        self.assertEqual(noise.shape, (1, 4, 64, 64))
        self.assertTrue(np.isfinite(noise).all())

    def test_demo_images(self):
        images = json.loads((ROOT / "examples/images.json").read_text())
        for name in images:
            self.assertTrue((ROOT / "selected_image" / name).is_file())
        for name, size in [("coffee", 512), ("midnight-express", 1024)]:
            with Image.open(ROOT / f"selected_image/{name}.png") as image:
                self.assertEqual(image.size, (size, size))
            labels = ["d2cm"] if name == "coffee" else ["vq", "d2cm"]
            for label in labels:
                with Image.open(ROOT / f"assets/{name}-{label}.png") as image:
                    self.assertEqual(image.size, (size, size))
