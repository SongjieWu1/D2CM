<h1 align="center">Discrete-to-Continuous Latent Mapping for Autoregressive Text Rendering</h1>

<p align="center">
  Songjie Wu<sup>†</sup>, Jingru Tan<sup>†</sup>, Dongxing Mao, Alex Jinpeng Wang<br>
  Central South University · <sup>†</sup>Equal contribution
</p>

<p align="center">
  <strong>D2CM improves text rendering from discrete visual tokens without retraining the autoregressive model or its tokenizer.</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.24132">Paper (arXiv:2612.24132)</a> ·
  <a href="https://arxiv.org/pdf/2612.24132">PDF</a> ·
  <a href="https://github.com/SongjieWu1/D2CM">Code</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#bibtex">BibTeX</a>
</p>

## Overview

[![D2CM architecture. The original VQ decoder and the D2CM mapping branch share the same visual tokens.](assets/overview.png)](assets/overview.png)

**Figure 2.** The standard VQ decoder reconstructs the image directly from the quantized tokens (left). D2CM combines the codebook embeddings with intermediate features from that decoder (right). A ControlNet encoder uses these features to guide denoising in the continuous latent space of the SD 1.5 VAE. The VAE decoder then produces the final image.

## News

- **2026-12-17** · We released the [training code](TRAINING.md), [TAR integration](inference/tar/README.md) and [reconstruction demo](#reconstruct-midnight-express).
- **2026-12-15** · We submitted the [D2CM paper](https://arxiv.org/abs/2612.24132) to arXiv.

[Setup](#setup) · [Run the demos](#run-the-demos) · [Generate from text](#generate-from-text) · [Training](TRAINING.md) · [中文指南](RUNNING.zh-CN.md)

## Examples

### Text to image · Coffee shop · 512 × 512

> In a coffee shop, a menu board with 'Specials', a cup labeled 'Coffee'.

<table>
  <tr>
    <th align="center" width="50%">TAR-7B · native VQ</th>
    <th align="center" width="50%">TAR-7B + D2CM</th>
  </tr>
  <tr>
    <td width="50%"><a href="selected_image/coffee.png"><img src="selected_image/coffee.png" width="100%" alt="Coffee shop with the native TAR decoder"></a></td>
    <td width="50%"><a href="assets/coffee-d2cm.png"><img src="assets/coffee-d2cm.png" width="100%" alt="Coffee shop with D2CM"></a></td>
  </tr>
</table>

[Run this demo](#replay-the-coffee-shop) with the saved TAR-7B tokens.

### Midnight Express · reconstruction · 1024 × 1024

<table>
  <tr>
    <th align="center" width="33.33%">Input</th>
    <th align="center" width="33.33%">LlamaGen VQ</th>
    <th align="center" width="33.33%">D2CM</th>
  </tr>
  <tr>
    <td width="33.33%"><a href="selected_image/midnight-express.png"><img src="selected_image/midnight-express.png" width="100%" alt="Midnight Express timetable"></a></td>
    <td width="33.33%"><a href="assets/midnight-express-vq.png"><img src="assets/midnight-express-vq.png" width="100%" alt="LlamaGen VQ reconstruction"></a></td>
    <td width="33.33%"><a href="assets/midnight-express-d2cm.png"><img src="assets/midnight-express-d2cm.png" width="100%" alt="D2CM reconstruction"></a></td>
  </tr>
</table>

[Run this demo](#reconstruct-midnight-express) from the input image. The [timetable text](examples/midnight-express.txt) is provided for reference only.

## Setup

Run the commands from the repository root on Linux with a CUDA GPU. We used Python 3.10 and PyTorch 2.7.1 with CUDA 12.8.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### Model weights

Both demos use **D2CM-LlamaGen**, our D2CM model for the LlamaGen VQ tokenizer. The full checkpoint includes the tokenizer, feature fusion layers, ControlNet, U-Net, VAE and CLIP text encoder. The weights are not yet available for public download.

The default path is `models/d2cm-llamagen.ckpt`. If your file is elsewhere, set `CKPT` to its existing path.

```bash
export CKPT="models/d2cm-llamagen.ckpt"
```

<details>
<summary>Verify the checkpoint (SHA-256)</summary>

```bash
sha256="f4b1078ebae4be55eab6e664f567e957e5218a7a610bbe6466c8c53490c379dc"
echo "$sha256  $CKPT" | sha256sum -c -
```

</details>

## Run the demos

Both examples use 50 DDIM steps and seed 42. You only need the D2CM environment and checkpoint. Choose a fresh `--out` directory for each run.

### Replay the coffee shop

The [manifest](examples/tar/ids.json) points to the 32 × 32 grid of LlamaGen indices sampled by AR-DTok and the initial diffusion noise. The VQ decoder and D2CM use the same grid.

```bash
python -m d2cm.infer tokens --backend tar --checkpoint "$CKPT" \
  --source examples/tar/ids.json --size 512 --steps 50 --seed 42 \
  --compare --out runs/coffee
```

**Output** `runs/coffee/comparison/0.png` shows native VQ on the left and D2CM on the right.

### Reconstruct Midnight Express

Encode the timetable once with the LlamaGen tokenizer and decode its 64 × 64 grid with both decoders.

```bash
python -m d2cm.infer reconstruct --kind llamagen --checkpoint "$CKPT" \
  --source selected_image/midnight-express.png --size 1024 --steps 50 --seed 42 \
  --compare --out runs/railway
```

**Output** `runs/railway/comparison/0.png` shows the input, LlamaGen VQ and D2CM from left to right.

To reconstruct your own image, change `--source` and `--out`. The loader resizes the full image to a square.

## Generate from text

Install TAR in a second environment. Keep the first one active for D2CM. They use different Transformers versions.

```bash
python -m venv .venv-tar
.venv-tar/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.venv-tar/bin/python -m pip install -r requirements-tar.txt
```

Download [TAR-7B](https://huggingface.co/csuhan/Tar-7B-v0.1), [TA-Tok](https://huggingface.co/csuhan/TA-Tok), the [SigLIP configuration](https://huggingface.co/google/siglip2-so400m-patch14-384/blob/main/config.json) and [LlamaGen VQ](https://huggingface.co/peizesun/llamagen_t2i). The 7B model runs in FP32 and needs roughly 30 GiB for its parameters alone.

```bash
huggingface-cli download csuhan/Tar-7B-v0.1 \
  --revision d7bb509748fa09abea55841df6384aa25bea6dbc \
  --include "*.json" "*.safetensors" "merges.txt" --local-dir weights/Tar-7B-v0.1
huggingface-cli download csuhan/TA-Tok ta_tok.pth ar_dtok_lp_512px.pth --local-dir weights/TA-Tok
huggingface-cli download google/siglip2-so400m-patch14-384 config.json --local-dir weights/siglip
huggingface-cli download peizesun/llamagen_t2i vq_ds16_t2i.pt --local-dir weights
```

The [launcher](inference/tar/run_d2cm.sh) uses the [coffee shop prompt](examples/tar/prompt.txt), seed 42, 512 × 512 and 50 DDIM steps.

```bash
bash inference/tar/run_d2cm.sh
```

The launcher writes the comparison to `runs/coffee-new/comparison.png`. The [TAR guide](inference/tar/README.md) covers custom prompts, 1024 × 1024 generation, TAR-1.5B and token export.

## Training and tests

The [training guide](TRAINING.md) covers data preparation, single-GPU and distributed runs, and resuming a checkpoint. Training uses a fixed 512 × 512 resolution and a noise prediction MSE loss.

Run the offline tests without model weights.

```bash
python -m unittest discover -s tests -v
```

| Task | Entry point |
| --- | --- |
| TAR sampling and comparison | [t2i_inference_d2cm.py](inference/tar/t2i_inference_d2cm.py) |
| Token replay and image reconstruction | [d2cm/infer.py](d2cm/infer.py) |
| Feature fusion and diffusion | [d2cm/model.py](d2cm/model.py) |
| LlamaGen VQ | [tokenizer/llamagen.py](tokenizer/llamagen.py) |
| Training | [d2cm/train.py](d2cm/train.py) · [launcher](scripts/tokenizer/train_tokenizer.sh) |

## BibTeX

```bibtex
@misc{wu_d2cm,
  title  = {Discrete-to-Continuous Latent Mapping for Autoregressive Text Rendering},
  author = {Wu, Songjie and Tan, Jingru and Mao, Dongxing and Wang, Alex Jinpeng},
  year   = {2026},
  eprint = {2612.24132},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.24132}
}
```

## Acknowledgements

We use [Diffusers](https://github.com/huggingface/diffusers), [ControlNet](https://github.com/lllyasviel/ControlNet), [LlamaGen](https://github.com/FoundationVision/LlamaGen) and [TAR](https://github.com/csuhan/Tar).

## License

The D2CM code is released under the [MIT License](LICENSE). Third-party components retain their original licenses. See [third-party notices](THIRD_PARTY.md) for details.
