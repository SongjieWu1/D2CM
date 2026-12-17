#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

args=(--source "${DATA_PATH:-examples/images.json}" --out "${OUTPUT_DIR:-runs/reconstruction}")
if [[ -n "${IMAGE_ROOT:-}" ]]; then
    args+=(--root "$IMAGE_ROOT")
elif [[ -z "${DATA_PATH:-}" || "$DATA_PATH" == examples/images.json ]]; then
    args+=(--root selected_image)
fi
if [[ -n "${CKPT:-}" ]]; then
    args+=(--checkpoint "$CKPT")
fi
exec python -m d2cm.infer reconstruct --kind llamagen "${args[@]}" \
    --size "${SIZE:-1024}" --steps "${STEPS:-50}" --seed "${SEED:-42}" "$@"
