# Training D2CM

Follow [setup](README.md#setup) and run commands from the repository root. The [training entry point](d2cm/train.py) uses a fixed 512 × 512 resolution for LlamaGen.

We train on images with empty text conditioning. Each input provides both the clean VAE target and the two VQ features. No captions, OCR labels or precomputed token grids are required.

## Images

For the single- and two-GPU checks, the launcher reads [two example images](examples/images.json) from `selected_image/`. For a real run use a directory of PNG, JPEG or WebP images, or a JSON array of paths relative to `IMAGE_ROOT`.

```json
["posters/001.png", "signs/002.jpg"]
```

For a JSON file passed directly to `python -m d2cm.train`, use `--root` to set the image directory. With a folder as `--data`, the loader walks its subdirectories.

## Check one update

This command loads the pretrained D2CM-LlamaGen weights and creates a fresh AdamW optimizer. It uses one GPU and one image. Reserve about 10 GiB of disk space for the checkpoint.

```bash
bash scripts/tokenizer/train_tokenizer.sh --checkpoint "$CKPT"
```

Look for `step=1 size=512` and `Saved runs/check/step-0000001` in the log. The folder contains `learned.safetensors` and `optimizer.pt`. To try the updated weights on the railway poster, run

```bash
python -m d2cm.infer reconstruct --kind llamagen \
  --checkpoint "$CKPT" --weights runs/check/step-0000001/learned.safetensors \
  --source selected_image/midnight-express.png --size 512 --steps 50 --out runs/after-update
```

For a two-GPU check, each rank reads one of the two example images per step. `BATCH_SIZE` is **per GPU**.

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 BATCH_SIZE=1 \
NUM_WORKERS=0 STEPS=2 OUTPUT_DIR=runs/check-ddp \
bash scripts/tokenizer/train_tokenizer.sh --checkpoint "$CKPT"
```

## Start from SD 1.5

Prepare a local SD 1.5 Diffusers directory and the standalone LlamaGen tokenizer. The [TAR download](README.md#generate-from-text) also provides this tokenizer.

```bash
huggingface-cli download peizesun/llamagen_t2i vq_ds16_t2i.pt --local-dir weights
```

```text
weights/
├── sd15/
│   ├── text_encoder/
│   ├── tokenizer/
│   ├── unet/
│   └── vae/
└── vq_ds16_t2i.pt
```

Point `DATA_PATH` at your training list and `IMAGE_ROOT` at its image directory. This example uses 8 GPUs with a global batch of 32 and stops after 90,000 updates.

```bash
DATA_PATH=data/train.json IMAGE_ROOT=data/images OUTPUT_DIR=runs/train \
NPROC_PER_NODE=8 BATCH_SIZE=4 NUM_WORKERS=16 STEPS=90000 \
bash scripts/tokenizer/train_tokenizer.sh \
  --sd weights/sd15 --vq weights/vq_ds16_t2i.pt
```

The [training launcher](scripts/tokenizer/train_tokenizer.sh) defaults to a one-step test. It forwards additional flags to [d2cm.train](d2cm/train.py). The Python module defaults to 800,000 steps, with a checkpoint every 10,000 steps and at the final update. The D2CM-LlamaGen checkpoint records 90,000 updates. The current recipe fixes training at **512 × 512**. The original experiment used mixed resolutions.

| Setting | Value |
| --- | --- |
| Trainable | Feature fusion, ControlNet, U-Net up blocks and output layers |
| Frozen | LlamaGen VQ, VAE, CLIP, U-Net input and middle blocks |
| Objective | Noise prediction MSE with a per-channel Gaussian noise offset of 0.1 |
| Optimizer | AdamW, learning rate 1e-5, betas (0.9, 0.999), weight decay 0.01 |
| Precision | FP32 |

The [training loss](d2cm/model.py) uses MSE only. There is no L1 or LPIPS term.

## Resume training

Keep the same base weights, data paths, world size, batch size and seed. Use a fresh output directory. Here `STEPS=90000` includes the first 10,000 updates.

```bash
DATA_PATH=data/train.json IMAGE_ROOT=data/images OUTPUT_DIR=runs/continued \
NPROC_PER_NODE=8 BATCH_SIZE=4 NUM_WORKERS=16 STEPS=90000 \
bash scripts/tokenizer/train_tokenizer.sh \
  --sd weights/sd15 --vq weights/vq_ds16_t2i.pt \
  --resume runs/train/step-0010000
```

`--resume` restores the learned layers, optimizer and sample position. For a new run with a fresh optimizer, replace it with `--weights runs/train/step-0010000/learned.safetensors`. Always pair learned weights with the same frozen base used for training.
