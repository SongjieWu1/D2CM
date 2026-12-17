"""Test the TAR handoff without any model downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image
import torch

from inference.tar.tokens import tar_codes
from inference.tar.t2i_inference_d2cm import checked_grid, compare


class TarAdapterTest(unittest.TestCase):
    def test_generated_codes_only(self):
        model = Mock(device="cpu")
        model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
        tok = Mock(return_value=SimpleNamespace(input_ids=torch.tensor([[1, 2]])))
        tok.apply_chat_template.return_value = "prompt"
        tok.batch_decode.return_value = ["<I5><I6>"]
        self.assertEqual(tar_codes(model, tok, "test", length=2).tolist(), [[5, 6]])
        self.assertEqual(tok.batch_decode.call_args.args[0].tolist(), [[3, 4]])
        tok.batch_decode.return_value = ["<I5>"]
        with self.assertRaises(ValueError):
            tar_codes(model, tok, "test", length=2)

    def test_final_ids(self):
        for size in (512, 1024):
            side = size // 16
            ids = torch.arange(side**2, dtype=torch.int32)[None]
            grid = checked_grid(ids, size)
            self.assertEqual(grid.shape, (side, side))
            self.assertEqual(grid[1, 0].item(), side)
            for bad in (ids[:, :729], ids.float(), ids - 1, ids + 16384):
                with self.assertRaises(ValueError):
                    checked_grid(bad, size)

    def test_comparison(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            for name in ("vq", "d2cm"):
                (out / "refined" / name).mkdir(parents=True)
            Image.new("RGB", (4, 4), "red").save(out / "tar.png")
            Image.new("RGB", (4, 4), "blue").save(out / "refined/d2cm/0.png")
            Image.new("RGB", (4, 4), "green").save(out / "refined/vq/0.png")
            with self.assertRaises(ValueError):
                compare(out)
            self.assertFalse((out / "comparison.png").exists())
            Image.new("RGB", (4, 4), "red").save(out / "refined/vq/0.png")
            with Image.open(out / "tar.png") as image:
                left = np.array(image)
            compare(out)
            with Image.open(out / "comparison.png") as image:
                self.assertTrue(np.array_equal(np.array(image)[:, :4], left))
                self.assertEqual(image.getpixel((4, 0)), (0, 0, 255))
