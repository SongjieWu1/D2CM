#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

args=(--prompt "${PROMPT:-$(cat examples/tar/prompt.txt)}")
if [[ -n "${CKPT:-}" ]]; then
    args+=(--checkpoint "$CKPT")
fi
exec "${TAR_PYTHON:-.venv-tar/bin/python}" inference/tar/t2i_inference_d2cm.py \
    --d2cm-python "${D2CM_PYTHON:-.venv/bin/python}" "${args[@]}" \
    --model weights/Tar-7B-v0.1 --resolution 512 --steps 50 --seed 42 \
    --out runs/coffee-new "$@"
