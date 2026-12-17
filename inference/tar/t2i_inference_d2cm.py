"""Sample TAR once and compare its native decoder with D2CM on the same IDs."""

import argparse
import gc
import json
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))


def checked_grid(ids, size):
    side = size // 16
    if ids.shape != (1, side * side) or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Expected {side * side} final AR-DTok integer IDs")
    if ids.min() < 0 or ids.max() >= 16384:
        raise ValueError("ID outside the LlamaGen codebook")
    return ids.reshape(side, side)


@torch.inference_mode()
def generate(args, out):
    from inference.tar.tokens import save_grid, tar_codes
    from easydict import EasyDict
    from transformers import AutoConfig, AutoTokenizer, Qwen2ForCausalLM
    from tok.mm_autoencoder import MMAutoEncoder

    weights, size = args.weights, args.resolution
    model_path = args.model or weights / "Tar-1.5B"
    ar = weights / "TA-Tok" / f"ar_dtok_lp_{size}px.pth"
    encoder = weights / "TA-Tok" / "ta_tok.pth"
    vq = weights / "vq_ds16_t2i.pt"
    for path in (ar, encoder, vq, model_path / "config.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    # Upstream TA-Tok looks up its teacher config by Hub ID even with local weights.
    config = AutoConfig.from_pretrained(weights / "siglip", local_files_only=True)
    with (
        torch.serialization.safe_globals([EasyDict]),
        patch.object(AutoConfig, "from_pretrained", return_value=config),
    ):
        visual = (
            MMAutoEncoder(
                ar_path=str(ar),
                encoder_path=str(encoder),
                decoder_path=str(vq),
                encoder_args={"input_type": "rec"},
            )
            .eval()
            .float()
        )
    visual.ar_model.cls_token_num = 729
    visual.encoder.pool_scale = 1
    if visual.ar_model.max_seq_length != (size // 16) ** 2:
        raise ValueError(f"Wrong AR-DTok resolution for {size}px")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        Qwen2ForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            device_map={"": 0},
            local_files_only=True,
        )
        .eval()
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print("Generating TA-Tok codes", flush=True)
    codes = tar_codes(model, tokenizer, args.prompt)
    np.save(out / "ta_codes.npy", codes[0].cpu().numpy())
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    # Keep only the current TAR stage on GPU. Sample the final grid exactly once.
    features = visual.encoder.cuda().decode_from_bottleneck(codes)
    del visual.encoder
    print(f"Sampling {size}px AR-DTok IDs", flush=True)
    visual.ar_model.cuda()
    ids = visual.ar_sample(features, {"cfg_scale": 4.0})
    save_grid(out / "ids.npy", checked_grid(ids, size))
    del visual.ar_model, features
    visual.decoder.cuda()
    rgb = visual.decode_from_vqvae_indices(ids)[0].numpy()
    if rgb.shape != (size, size, 3):
        raise ValueError(f"Unexpected TAR image shape {rgb.shape}")
    Image.fromarray(rgb).save(out / "tar.png")
    noise = torch.randn(1, 4, size // 8, size // 8, device="cuda")
    np.save(out / "noise.npy", noise.cpu().numpy())
    row = dict(backend="tar", prompt=args.prompt, tokens="ids.npy", noise="noise.npy")
    (out / "ids.json").write_text(json.dumps([row], indent=2))
    meta = dict(
        backend="tar",
        prompt=args.prompt,
        seed=args.seed,
        resolution=size,
        model=str(model_path),
        ar=str(ar),
        encoder=str(encoder),
        vq=str(vq),
        scale=0,
        seq_len=729,
        temperature=1.0,
        top_p=0.95,
        top_k=1200,
        cfg=4.0,
        dtype="float32",
        attention="eager",
        torch=torch.__version__,
    )
    (out / "generation.json").write_text(json.dumps(meta, indent=2))


def compare(out):
    def read(path):
        with Image.open(path) as image:
            return np.array(image.convert("RGB"))

    native = read(out / "tar.png")
    replay = read(out / "refined/vq/0.png")
    refined = read(out / "refined/d2cm/0.png")
    if not native.shape == replay.shape == refined.shape:
        raise ValueError("Decoder resolutions differ")
    delta = np.abs(native.astype(np.int16) - replay)
    stats = dict(mean_pixel_delta=float(delta.mean()), max_pixel_delta=int(delta.max()))
    (out / "check.json").write_text(json.dumps(stats, indent=2))
    if delta.mean() > 0.05 or delta.max() > 2:
        raise ValueError(f"TAR and D2CM VQ baselines disagree. Check weights. {stats}")
    Image.fromarray(np.hstack([native, refined])).save(out / "comparison.png")
    print(out / "comparison.png", stats)


def main():
    from utils.checkpoints import checkpoint

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", type=Path, required=True, help="New run directory")
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    p.add_argument(
        "--model", type=Path, help="Local model directory (default weights/Tar-1.5B)"
    )
    p.add_argument("--resolution", type=int, choices=(512, 1024), default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument(
        "--checkpoint", "--legacy", dest="legacy", metavar="PATH", type=Path,
        default=checkpoint(ROOT / "models", "llamagen"),
        help="Full D2CM-LlamaGen checkpoint (.ckpt)",
    )
    p.add_argument(
        "--d2cm-python", default=sys.executable, help="Python in the D2CM environment"
    )
    p.add_argument(
        "--export-only", action="store_true", help="Stop after TAR generation"
    )
    args = p.parse_args()
    if not 2 <= args.steps <= 500 or 1000 % args.steps:
        p.error("DDIM steps must divide 1000 and be between 2 and 500")
    if not args.export_only and not args.legacy.is_file():
        p.error(f"Missing D2CM checkpoint {args.legacy}")
    if not torch.cuda.is_available():
        p.error("TAR generation requires CUDA")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    generate(args, out)
    if args.export_only:
        print(out / "ids.json")
        return
    gc.collect()
    torch.cuda.empty_cache()
    subprocess.run(
        [
            args.d2cm_python,
            "-m",
            "d2cm.infer",
            "tokens",
            "--backend",
            "tar",
            "--checkpoint",
            str(args.legacy.resolve()),
            "--source",
            str(out / "ids.json"),
            "--steps",
            str(args.steps),
            "--seed",
            str(args.seed),
            "--size",
            str(args.resolution),
            "--out",
            str(out / "refined"),
        ],
        cwd=ROOT,
        check=True,
    )
    compare(out)


if __name__ == "__main__":
    main()
