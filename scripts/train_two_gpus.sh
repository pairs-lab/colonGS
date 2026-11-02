#!/usr/bin/env bash
set -euo pipefail
SC16_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ne 1 ]]; then
    echo 'Usage: bash scripts/train_two_gpus.sh /path/to/new/run' >&2
    exit 2
fi
SC16_RUN="$(realpath -m "$1")"
SC16_DATA="${COLONGRAPH_DATASETS:-/home/robot/colongraph_experiments/datasets}"
if [[ -e "$SC16_RUN" ]]; then
    echo "Output already exists: $SC16_RUN" >&2
    exit 1
fi
source "$SC16_ROOT/activate.sh"
python -c 'import torch; assert torch.cuda.device_count() >= 2, "Two visible CUDA devices required"'
test -f "$SC16_DATA/DynamicColon/data_transverse/transforms.json"
test -f "$SC16_DATA/coloncrafter/c1_sigmoid2_t4_v4/pose.txt"
mkdir -p "$SC16_RUN"
cd "$SC16_ROOT"
CUDA_VISIBLE_DEVICES=0 python -B -u train.py \
    -s "$SC16_DATA/DynamicColon/data_transverse" -m "$SC16_RUN/transverse" \
    > "$SC16_RUN/transverse.log" 2>&1 &
SC16_PID0=$!
CUDA_VISIBLE_DEVICES=1 python -B -u train.py \
    -s "$SC16_DATA/coloncrafter/c1_sigmoid2_t4_v4" -m "$SC16_RUN/sigmoid2" \
    > "$SC16_RUN/sigmoid2.log" 2>&1 &
SC16_PID1=$!
trap 'kill "$SC16_PID0" "$SC16_PID1" 2>/dev/null || true' INT TERM
SC16_RESULT=0
wait "$SC16_PID0" || SC16_RESULT=1
wait "$SC16_PID1" || SC16_RESULT=1
exit "$SC16_RESULT"
