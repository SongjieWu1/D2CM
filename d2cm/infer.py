"""Direct image reconstruction or AR token decoding with paired outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from utils.checkpoints import BACKENDS, checkpoint
from dataset.images import batch, read_rgb, records, resolve
from .model import build, sample
from tokenizer.llamagen import SPECS


def load_grid(row, root, kind, device):
    if isinstance(row, dict) and "backend" in row:
        expected = BACKENDS[row["backend"]]
        if expected != kind:
            raise ValueError(f"Expected {expected} for {row['backend']}")
    ids = np.load(resolve(row, root, "tokens"), allow_pickle=False)
    if (
        ids.dtype.kind not in "iu"
        or ids.ndim != 2
        or any(s < 4 or s % 4 for s in ids.shape)
    ):
        raise ValueError(
            "Expected integer .npy [H/16,W/16], each side a positive multiple of four"
        )
    return torch.as_tensor(ids.astype(np.int64), device=device).unsqueeze(0)


def save_pixels(path, x, gt=False):
    rgb = (x[0].permute(1, 2, 0) * 127.5 + 127.5).clamp(0, 255)
    rgb = (rgb.round() if gt else rgb).byte().cpu().numpy()
    if path.suffix.lower() in (".jpg", ".jpeg"):
        import cv2

        if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(path)
    else:
        Image.fromarray(rgb).save(path)


@torch.no_grad()
def run(args):
    rows = records(args.source)
    device = torch.device(args.device)
    net, vae, vq, context = build(args, device)
    net.eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.json").write_text(
        json.dumps(dict(vars(args), count=len(rows)), indent=2)
    )
    with (out / "pairs.jsonl").open("x", encoding="utf-8") as stream:
        for i, row in enumerate(rows):
            outputs = {}
            initial = None
            suffix = ".png"
            if args.mode == "reconstruct":
                if resolve(row, args.root).suffix.lower() in (".jpg", ".jpeg"):
                    suffix = ".jpg"
                image = read_rgb(resolve(row, args.root), args.size)
                rgb = batch([image], args.size).to(device)
                ids = vq.encode(rgb)
                outputs["gt"] = rgb
                torch.manual_seed(args.seed + i)
                outputs["vae"] = vae.decode(vae.encode(rgb).latent_dist.sample()).sample
            else:
                ids = load_grid(row, args.root, args.kind, device)
                if isinstance(row, dict) and row.get("noise"):
                    array = np.load(
                        resolve(row, args.root, "noise"), allow_pickle=False
                    )
                    initial = torch.tensor(array, device=device, dtype=torch.float32)
            pixels, q, feat = vq.decode(ids)
            outputs["vq"] = pixels
            outputs["d2cm"] = sample(
                net, vae, context, q, feat, args.steps, args.seed, initial
            )
            item = {"index": i, "source": row}
            for label, tensor in outputs.items():
                path = out / label / f"{i}{suffix}"
                path.parent.mkdir(exist_ok=True)
                save_pixels(path, tensor, gt=label == "gt")
                item[label] = str(path.relative_to(out))
            if getattr(args, "compare", False):
                labels = ["gt", "vq", "d2cm"] if "gt" in outputs else ["vq", "d2cm"]
                panels = []
                for label in labels:
                    with Image.open(out / item[label]) as image:
                        panels.append(np.array(image.convert("RGB")))
                item["comparison"] = f"comparison/{i}.png"
                path = out / item["comparison"]
                path.parent.mkdir(exist_ok=True)
                Image.fromarray(np.hstack(panels)).save(path)
            print(json.dumps(item, ensure_ascii=False), file=stream, flush=True)
            print(f"{i + 1}/{len(rows)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["reconstruct", "tokens"])
    branch = p.add_mutually_exclusive_group(required=True)
    branch.add_argument("--kind", choices=SPECS)
    branch.add_argument("--backend", choices=BACKENDS)
    p.add_argument("--models", default="models")
    p.add_argument("--sd")
    p.add_argument("--vq")
    for key in ("source", "out"):
        p.add_argument("--" + key, required=True)
    p.add_argument(
        "--checkpoint", "--legacy", dest="legacy", metavar="PATH",
        help="Full D2CM checkpoint (.ckpt)",
    )
    p.add_argument("--weights", help="Trained parameters (learned.safetensors)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--compare", action="store_true",
        help="Save side-by-side PNGs (input if available, VQ, D2CM)",
    )
    p.add_argument("--root", help="Base directory for paths in a JSON array")
    args = p.parse_args()
    if args.backend:
        args.kind = BACKENDS[args.backend]
    if not args.legacy and not args.weights:
        args.legacy = str(checkpoint(args.models, args.kind))
    for path in (args.legacy, args.weights):
        if path and not Path(path).is_file():
            p.error(f"Missing checkpoint {path}")
    if args.size < 64 or args.size % 64:
        p.error("Image size must be a positive multiple of 64")
    if not args.root:
        args.root = str(Path(args.source).resolve().parent)
    run(args)
