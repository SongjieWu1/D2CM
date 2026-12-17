"""torchrun --standalone --nproc-per-node=8 -m d2cm.train ..."""

import argparse
from itertools import islice
import json
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from safetensors.torch import save_file

from dataset.images import Images, PROFILES
from .model import build, objective, scheduler


class ResumeSampler(DistributedSampler):
    """Skip indices before workers read the images of previous updates."""

    offset = 0

    def __iter__(self):
        return islice(super().__iter__(), self.offset, None)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", default="llamagen-512", choices=PROFILES)
    p.add_argument("--sd")
    p.add_argument("--vq")
    for name in ("data", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--root", default=".")
    init = p.add_mutually_exclusive_group()
    p.add_argument(
        "--checkpoint", "--legacy", dest="legacy", metavar="PATH",
        help="Full D2CM checkpoint (.ckpt), model weights only",
    )
    init.add_argument("--weights", help="Warm start from released learned tensors")
    init.add_argument(
        "--resume", help="New-format training directory with optimizer.pt"
    )
    p.add_argument(
        "--batch", type=int, help="Per rank, defaults to the selected script"
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--steps", type=int, default=800000)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if (args.sd and not args.vq) or (not args.legacy and not args.sd):
        p.error(
            "Use --sd and --vq, or --checkpoint with a full D2CM checkpoint"
        )
    args.kind, _, default_batch = PROFILES[args.profile]
    if args.batch is None:
        args.batch = default_batch
    if min(args.batch, args.steps, args.save_every, args.lr) <= 0 or args.workers < 0:
        p.error("Invalid batch, steps, save frequency, LR or workers")
    return args


def train(args):
    world = int(os.getenv("WORLD_SIZE", 1))
    rank = int(os.getenv("RANK", 0))
    local = int(os.getenv("LOCAL_RANK", 0))
    device = (
        torch.device("cuda", local)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    torch.manual_seed(args.seed)
    random.seed(args.seed + rank)
    data = Images(args.data, args.root, args.profile)
    sampler = ResumeSampler(data, world, rank, seed=args.seed, shuffle=True)
    loader = DataLoader(
        data,
        batch_size=args.batch,
        sampler=sampler,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        collate_fn=data.collate,
    )
    out = Path(args.out)
    cfg = dict(
        vars(args),
        world_size=world,
        global_batch=args.batch * world,
        samples=len(data),
        resolution=data.size,
    )
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        (out / "run.json").write_text(json.dumps(cfg, indent=2))
        print(cfg, flush=True)
    if world > 1:
        dist.barrier()
    if args.resume:
        args.weights = Path(args.resume) / "learned.safetensors"
    model, vae, vq, context = build(args, device)
    if rank == 0:
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"device={device} trainable={count:,} loss=epsilon_mse offset=0.1",
            flush=True,
        )
    model.train()
    model.unet.enable_gradient_checkpointing()
    model.control.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        foreach=False,
    )
    step = 0
    if args.resume:
        saved = torch.load(
            Path(args.resume) / "optimizer.pt", map_location="cpu", weights_only=True
        )
        for k in (
            "profile",
            "world_size",
            "batch",
            "samples",
            "lr",
            "seed",
            "data",
            "root",
            "sd",
            "vq",
            "legacy",
        ):
            if cfg[k] != saved["config"][k]:
                raise ValueError(f"Cannot resume with different {k}")
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        del saved
    if step >= args.steps:
        raise ValueError("--steps must exceed the resumed step")
    net = (
        DistributedDataParallel(
            model,
            gradient_as_bucket_view=True,
            device_ids=[local] if device.type == "cuda" else None,
        )
        if world > 1
        else model
    )
    torch.manual_seed(args.seed + rank + step)
    schedule = scheduler()
    while step < args.steps:
        epoch, skip = divmod(step, len(loader))
        sampler.set_epoch(epoch)
        sampler.offset = skip * args.batch
        for rgb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net, vae, vq, context, schedule, rgb.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {step}")
            loss.backward()
            optimizer.step()
            step += 1
            if rank == 0 and (step in (1, args.steps) or step % 10 == 0):
                print(
                    f"epoch={epoch} step={step} size={rgb.shape[-1]} rank0_mse={loss.item():.6f}",
                    flush=True,
                )
            if step % args.save_every == 0 or step == args.steps:
                optimizer.zero_grad(set_to_none=True)
                if rank == 0:
                    folder = out / f"step-{step:07d}"
                    folder.mkdir()
                    save_file(
                        model.trainable_state(), str(folder / "learned.safetensors")
                    )
                    torch.save(
                        dict(step=step, config=cfg, optimizer=optimizer.state_dict()),
                        folder / "optimizer.pt",
                    )
                    print(f"Saved {folder}", flush=True)
                if world > 1:
                    dist.barrier()
            if step == args.steps:
                break


if __name__ == "__main__":
    try:
        train(arguments())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
