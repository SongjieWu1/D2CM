"""Run real VQ networks and small diffusion networks offline on CPU."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel

from d2cm import train, infer
from inference.tar.tokens import save_grid
from dataset.images import PROFILES
from d2cm.model import D2CM, scheduler, objective
from tokenizer.llamagen import VisualTokenizer, read_state


def tiny(kind):
    torch.manual_seed(916)
    unet = UNet2DConditionModel(
        sample_size=8,
        block_out_channels=(32, 32, 64, 64),
        cross_attention_dim=32,
        layers_per_block=1,
        attention_head_dim=4,
    )
    net = D2CM(kind, unet)
    vae = (
        AutoencoderKL(
            block_out_channels=(32, 32, 64, 64),
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
        )
        .eval()
        .requires_grad_(False)
    )
    return net, vae, VisualTokenizer(kind), torch.randn(1, 7, 32)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_objective(self):
        rgb = torch.zeros(2, 3, 64, 64)
        z = torch.zeros(2, 4, 8, 8)
        context = torch.zeros(1, 7, 32)
        vae = SimpleNamespace(
            encode=lambda x: SimpleNamespace(
                latent_dist=SimpleNamespace(sample=lambda: z)
            )
        )
        vq = SimpleNamespace(encode=lambda x: x, decode=lambda x: (None, x, x))
        pred = torch.full_like(z, 0.5, requires_grad=True)
        with (
            patch("torch.randn_like", return_value=torch.ones_like(z)),
            patch("torch.randn", return_value=torch.full((2, 4, 1, 1), 2.0)),
        ):
            loss = objective(lambda *args: pred, vae, vq, context, scheduler(), rgb)
        target = torch.full_like(z, 1.2)
        torch.testing.assert_close(loss, (pred - target).square().mean())
        loss.backward()
        torch.testing.assert_close(pred.grad, 2 * (pred.detach() - target) / z.numel())

    def test_schedule(self):
        s = scheduler()
        s.set_timesteps(50)
        self.assertEqual(s.timesteps.tolist(), list(range(981, 0, -20)))

    def test_llamagen(self):
        self.roundtrip("llamagen")

    def roundtrip(self, kind):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            image = base / "x.png"
            Image.fromarray(
                np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)
            ).save(image)
            net, vae, vq, context = tiny(kind)
            self.assertFalse(net.unet.conv_in.weight.requires_grad)
            self.assertTrue(net.unet.conv_out.weight.requires_grad)
            self.assertTrue(net.control.conv_in.weight.requires_grad)
            self.assertFalse(vq.quantize.embedding.weight.requires_grad)
            self.assertEqual(net.fusion.fusion_conv[0].weight.count_nonzero(), 0)
            with self.assertRaises(ValueError):
                vq.decode(torch.full((1, 4, 4), -1))

            def factory(args, device):
                if args.weights:
                    net.restore(read_state(args.weights))
                return net, vae, vq, context

            args = SimpleNamespace(
                profile="test",
                seed=42,
                data=str(image),
                root=d,
                workers=0,
                batch=1,
                steps=2,
                save_every=2,
                lr=1e-5,
                resume=None,
                out=str(base / "training"),
                legacy=None,
                weights=None,
                kind=kind,
                sd="tiny",
                vq="random",
            )
            initial = net.unet.conv_out.weight.detach().clone()
            with (
                patch.dict(PROFILES, test=(kind, 64, 1)),
                patch.object(train, "build", factory),
                patch.object(torch.cuda, "is_available", return_value=False),
            ):
                train.train(args)
                self.assertFalse(torch.equal(net.unet.conv_out.weight, initial))
                self.assertGreater(
                    net.fusion.fusion_conv[0].weight.count_nonzero().item(), 0
                )
                args.resume = str(base / "training/step-0000002")
                args.out = str(base / "resumed")
                args.steps = 3
                train.train(args)
            args.weights = str(base / "resumed/step-0000003/learned.safetensors")
            args.mode = "reconstruct"
            args.source = str(image)
            args.size = 64
            args.out = str(base / "recon")
            args.device = "cpu"
            args.steps = 2
            args.compare = True
            with patch.object(infer, "build", factory):
                infer.run(args)
                ids = vq.encode(infer.batch([infer.read_rgb(image, 64)], 64))
                save_grid(base / "tokens.npy", ids[0])
                args.mode = "tokens"
                args.source = str(base / "tokens.npy")
                args.out = str(base / "tokens")
                infer.run(args)
                for name in ["vq", "d2cm"]:
                    self.assertEqual(
                        (base / "recon" / name / "0.png").read_bytes(),
                        (base / "tokens" / name / "0.png").read_bytes(),
                    )
                for mode, order in [
                    ("recon", ("gt", "vq", "d2cm")),
                    ("tokens", ("vq", "d2cm")),
                ]:
                    folder = base / mode
                    with Image.open(folder / "comparison/0.png") as im:
                        self.assertEqual(im.size, (64 * len(order), 64))
                        for i, name in enumerate(order):
                            with Image.open(folder / name / "0.png") as panel:
                                np.testing.assert_array_equal(
                                    np.asarray(im)[:, i * 64 : (i + 1) * 64],
                                    np.asarray(panel),
                                )


if __name__ == "__main__":
    unittest.main()
