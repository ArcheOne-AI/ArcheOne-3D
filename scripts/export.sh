#!/usr/bin/env bash
# Tokenize the seven training tasks for scripts/train.sh.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/model_setting.sh"
source "$(dirname -- "${BASH_SOURCE[0]}")/training_tasks.sh"
export ROOT_IMAGE_DIR=${ROOT_IMAGE_DIR:-$ARCHEONE_DATA_ROOT}
export IMAGE_MAX_TOKEN_NUM=16384 VIDEO_MAX_TOKEN_NUM=128 FPS_MAX_FRAMES=12
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
[[ -d "$QWEN_BASE_MODEL" ]] || { echo "missing base model: $QWEN_BASE_MODEL" >&2; exit 2; }
[[ -d "$ARCHEONE_DATA_ROOT" ]] || { echo "missing data root: $ARCHEONE_DATA_ROOT" >&2; exit 2; }
for task in "${TRAINING_TASKS[@]}"; do
    input="$ARCHEONE_ANNOTATION_ROOT/train/$task.jsonl"
    [[ -s "$input" ]] || { echo "missing $input" >&2; exit 2; }
done
mkdir -p "$ARCHEONE_CACHE_DIR"
for task in "${TRAINING_TASKS[@]}"; do
    out="$ARCHEONE_CACHE_DIR/$task"
    if [[ -f "$out/train/dataset_info.json" ]]; then
        echo "[export] skip $task (already cached)"
        continue
    fi
    swift export --model "$QWEN_BASE_MODEL" \
        --dataset "$ARCHEONE_ANNOTATION_ROOT/train/$task.jsonl" \
        --dataset_num_proc "${EXPORT_NUM_PROC:-96}" --split_dataset_ratio 0.0 \
        --to_cached_dataset true --exist_ok false --output_dir "$out"
    [[ -f "$out/train/dataset_info.json" ]] || { echo "incomplete cache: $out" >&2; exit 1; }
done
