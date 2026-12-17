# TAR + D2CM

Run the commands from the D2CM root. The [coffee shop replay](../../README.md#replay-the-coffee-shop) uses the saved visual IDs and requires only the D2CM environment. To sample from a prompt, follow the [two-environment setup and weight downloads](../../README.md#generate-from-text).

## Sample from text

With `CKPT` set to the full [D2CM-LlamaGen checkpoint](../../README.md#model-weights), [run_d2cm.sh](run_d2cm.sh) uses TAR-7B, the [coffee shop prompt](../../examples/tar/prompt.txt), 512 pixels, seed 42 and 50 DDIM steps. The equivalent Python command is below.

```bash
.venv-tar/bin/python inference/tar/t2i_inference_d2cm.py \
  --d2cm-python .venv/bin/python --checkpoint "$CKPT" \
  --model weights/Tar-7B-v0.1 --prompt "$(cat examples/tar/prompt.txt)" \
  --resolution 512 --steps 50 --seed 42 --out runs/coffee-python
```

To change the prompt, pass `PROMPT` to the launcher. The 1024 run needs its own AR-DTok file.

```bash
huggingface-cli download csuhan/TA-Tok ar_dtok_lp_1024px.pth --local-dir weights/TA-Tok
PROMPT="A coffee shop menu with 'Specials' in chalk." \
  bash inference/tar/run_d2cm.sh --resolution 1024 --out runs/menu-1024
```

For the smaller model, download [TAR-1.5B](https://huggingface.co/csuhan/Tar-1.5B) and override the model directory.

```bash
huggingface-cli download csuhan/Tar-1.5B \
  --include "*.json" "*.safetensors" "merges.txt" --local-dir weights/Tar-1.5B
bash inference/tar/run_d2cm.sh --model weights/Tar-1.5B --out runs/coffee-1.5b
```

The launcher uses `.venv-tar/bin/python` and `.venv/bin/python` by default. Set `TAR_PYTHON` and `D2CM_PYTHON` to override them.

## What to keep

| File | Contents |
| --- | --- |
| `comparison.png` | TAR on the left and D2CM on the right |
| `tar.png` | Native TAR image |
| `ta_codes.npy` | 729 intermediate TA-Tok codes |
| `ids.json`, `ids.npy`, `noise.npy` | Replay manifest, final 32 × 32 or 64 × 64 grid, and initial noise |
| `refined/vq/0.png` | Output of the embedded LlamaGen decoder |
| `refined/d2cm/0.png` | D2CM output |
| `generation.json`, `check.json` | Sampling parameters and VQ decoder agreement |

Add `--export-only` to skip D2CM and save just the TAR outputs and replay inputs. To reuse a generated 512 grid, run the following command with the corresponding manifest.

```bash
python -m d2cm.infer tokens --backend tar --checkpoint "$CKPT" \
  --source runs/coffee-python/ids.json --size 512 --steps 50 --seed 42 \
  --out runs/coffee-python-replay --compare
```

The generation script checks the native and embedded VQ images before creating the comparison. It stops if the mean absolute difference exceeds 0.05 or the largest channel difference exceeds 2 on the 0–255 scale. This checks decoder compatibility. Text accuracy requires separate evaluation.

## Source

The [tok/](tok/) directory, [native example](t2i_inference.py) and [original dependencies](requirements.txt) come unchanged from [csuhan/Tar at b77eea6](https://github.com/csuhan/Tar/tree/b77eea639c2f38ba94f10475bf60b10584f5709b). See the [upstream citation](https://github.com/csuhan/Tar/tree/b77eea639c2f38ba94f10475bf60b10584f5709b#citation) and [third-party notices](../../THIRD_PARTY.md).

The [D2CM entry point](t2i_inference_d2cm.py) and [token helpers](tokens.py) use FP32 and eager attention, validate the generated codes and save the final AR-DTok grid before decoding. The [LlamaGen tokenizer](../../tokenizer/llamagen.py) provides the codebook embeddings and decoder features for D2CM. Training, image understanding and alternate TAR pipelines are available in the [upstream repository](https://github.com/csuhan/Tar).
