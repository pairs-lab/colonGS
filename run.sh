#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 2 ]]; then
    echo 'Usage: CUDA_VISIBLE_DEVICES=0 bash run.sh /absolute/dataset /absolute/new_output [--geometry]'
    echo 'Fresh seed0: coarse100 + fine30000, cold reload, full TEST metrics, TRAIN/TEST render.'
    if [[ "${1:-}" == '--help' || "${1:-}" == '-h' ]]; then exit 0; fi
    exit 2
fi
DATASET_PATH="$(realpath "$1")"
RUN_PATH="$(realpath -m "$2")"
shift 2
if [[ -e "$RUN_PATH" ]]; then echo 'Output already exists; use a fresh output directory.' >&2; exit 2; fi
source "$PACKAGE_ROOT/activate.sh"
cd "$PACKAGE_ROOT"
python -B scripts/verify_source.py
python -B -u train.py -s "$DATASET_PATH" -m "$RUN_PATH" --seed 0
python -B scripts/preflight_sc16.py --cold-only --run-dir "$RUN_PATH" --dataset "$DATASET_PATH" --iteration 30000 --output "$RUN_PATH/cold_verification.json"
python -B -u metrics.py -s "$DATASET_PATH" -m "$RUN_PATH" "$@"
python -B -u render.py -s "$DATASET_PATH" -m "$RUN_PATH" --skip_video
