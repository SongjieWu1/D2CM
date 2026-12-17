"""Locate D2CM checkpoints and export trained parameters."""

import argparse
from pathlib import Path

FILENAME = "epoch=000-step-step=089999.ckpt"
MAIN = {
    "llamagen": "cldm2_controlnet_muti_resolution_5m_1207_l1_lpips=01",
}
BACKENDS = {"tar": "llamagen"}


def checkpoint(models, kind):
    root = Path(models)
    original = root / MAIN[kind] / FILENAME
    default = root / f"d2cm-{kind}.ckpt"
    for path in (default, root / "d2cm-1207.ckpt", original):
        if path.is_file():
            return path
    return default


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", default="models")
    p.add_argument("--kind", choices=MAIN)
    p.add_argument(
        "--export", help="Write only learned parameters into this new directory"
    )
    args = p.parse_args()
    missing = []
    for kind in [args.kind] if args.kind else MAIN:
        path = checkpoint(args.models, kind)
        if not path.is_file():
            missing.append(str(path))
            continue
        from d2cm.model import from_full_checkpoint
        from safetensors.torch import save_file

        net, vae, vq, context = from_full_checkpoint(path, kind, "cpu")
        learned = net.trainable_state()
        print(
            f"{kind}: {path} | VQ {tuple(vq.quantize.embedding.weight.shape)} | "
            f"learned {sum(x.numel() for x in learned.values()):,}"
        )
        if args.export:
            dest = Path(args.export) / kind
            dest.mkdir(parents=True, exist_ok=False)
            save_file(
                learned,
                str(dest / "learned.safetensors"),
                metadata={"source": str(path.relative_to(args.models)), "kind": kind},
            )
        del net, vae, vq, context, learned
    if missing:
        raise SystemExit("Missing checkpoint(s)\n" + "\n".join(missing))


if __name__ == "__main__":
    main()
