"""Check the D2CM-LlamaGen data path and restart position without a model download."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from dataset.images import Images, PROFILES
from d2cm.train import ResumeSampler, arguments
from utils.checkpoints import FILENAME, MAIN, checkpoint


class TrainingInputs(unittest.TestCase):
    def test_checkpoint_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            default = root / "d2cm-llamagen.ckpt"
            self.assertEqual(checkpoint(root, "llamagen"), default)
            original = root / MAIN["llamagen"] / FILENAME
            original.parent.mkdir()
            for path in (original, root / "d2cm-1207.ckpt", default):
                path.touch()
                self.assertEqual(checkpoint(root, "llamagen"), path)

    def test_fixed_batch(self):
        self.assertEqual(PROFILES, {"llamagen-512": ("llamagen", 512, 4)})
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            Image.new("RGB", (16, 24), "red").save(folder / "input.png")
            manifest = folder / "train.json"
            manifest.write_text(json.dumps(["input.png"]))
            data = Images(manifest, tmp, "llamagen-512")
            item = data[0]
            self.assertEqual(item.shape, (512, 512, 3))
            np.testing.assert_allclose(item[0, 0], [1, -1, -1], atol=1e-5)
            for _ in range(3):
                rgb = data.collate([item, item])
                self.assertEqual(tuple(rgb.shape), (2, 3, 512, 512))
                self.assertEqual(rgb.dtype, torch.float32)
                torch.testing.assert_close(
                    rgb[0], torch.from_numpy(item).permute(2, 0, 1)
                )

    def test_default_profile(self):
        for flag in ("--checkpoint", "--legacy"):
            argv = ["train", "--data", "sample.png", flag, "model.ckpt", "--out", "out"]
            with self.subTest(flag=flag), patch("sys.argv", argv):
                args = arguments()
                self.assertEqual(args.legacy, "model.ckpt")
                self.assertEqual(args.profile, "llamagen-512")
                self.assertEqual(args.batch, 4)

    def test_skip_samples(self):
        sampler = ResumeSampler(list(range(20)), 2, 1, seed=42)
        sampler.set_epoch(2)
        before = list(sampler)
        sampler.offset = 4
        self.assertEqual(list(sampler), before[4:])
