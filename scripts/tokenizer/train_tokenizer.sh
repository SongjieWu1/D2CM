#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

# A one-step check by default. Pass the initialization arguments explicitly.
launcher=(python)
if [[ "${NPROC_PER_NODE:-1}" -gt 1 ]]; then
    launcher+=(-m torch.distributed.run --standalone --nproc-per-node="$NPROC_PER_NODE")
fi
if [[ -z "${DATA_PATH:-}" || "$DATA_PATH" == examples/images.json ]]; then
    IMAGE_ROOT=${IMAGE_ROOT:-selected_image}
fi
exec "${launcher[@]}" -m d2cm.train \
    --data "${DATA_PATH:-examples/images.json}" --root "${IMAGE_ROOT:-.}" \
    --batch "${BATCH_SIZE:-1}" --workers "${NUM_WORKERS:-0}" \
    --steps "${STEPS:-1}" --out "${OUTPUT_DIR:-runs/check}" "$@"
