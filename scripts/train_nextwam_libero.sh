#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}"
output_dir="${OUTPUT_DIR:-./runs/nextwam_libero_984/${RUN_ID}}"
for arg in "$@"; do
  case "$arg" in
    output_dir=*|resume=*) echo "Set OUTPUT_DIR for a fresh training run." >&2; exit 2 ;;
  esac
done
mkdir -p "$(dirname "$output_dir")"
mkdir "$output_dir" || { echo "Choose a fresh OUTPUT_DIR or RUN_ID." >&2; exit 1; }

bash scripts/train_zero1.sh "${NPROC_PER_NODE:-8}" task=nextwam_libero_984 \
  "output_dir=$output_dir" tensorboard.enabled=false "$@" 2>&1 | tee "$output_dir/train.log"
