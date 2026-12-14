#!/usr/bin/env bash
# ArcheOne-3D training entry point.
#
# Qwen3.5-4B full fine-tune (ms-swift + DeepSpeed zero2, bf16, flash_attn).
# The model encodes RGB with the pretrained Qwen vision tower, overwrites the
# <depth> slots after visual merging with frozen LingBot-Depth features, and
# fills the box/point placeholder slots with SAM2 PromptEncoder embeddings.
# Camera intrinsics are plain text in the user prompt; there is no ray/XYZ
# projection. The LingBot encoder stays frozen (--freeze_vit true); the depth
# slot aligner and the prompt projections are trained.
#
# Resource parameters:
#   NPROC_PER_NODE                   GPUs per node          (default 8)
#   OUTPUT_DIR                       training output dir
#   GRADIENT_ACCUMULATION_STEPS      gradient accumulation  (default 4)
#   PER_DEVICE_BATCH_SIZE            per-GPU batch          (default 1)
#   RESUME_FROM_CHECKPOINT           resume from a checkpoint directory
#   WORLD_SIZE / RANK / MASTER_ADDR / MASTER_PORT   multi-node launch

set -euo pipefail

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/model_setting.sh"
# Training image/depth paths in the caches are relative to this root.
export ROOT_IMAGE_DIR=${ROOT_IMAGE_DIR:-$ARCHEONE_DATA_ROOT}

# ---- Input limits ------------------------------------------------------------
# Cached datasets record lengths computed for this 16384-token cap; changing it
# without re-running the cache length pass would drop samples.
export IMAGE_MAX_TOKEN_NUM=16384
export VIDEO_MAX_TOKEN_NUM=128
export FPS_MAX_FRAMES=12
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

# ---- Launch topology ---------------------------------------------------------
export WORLD_SIZE=${WORLD_SIZE:-1}
export RANK=${RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29500}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}

# ---- Run configuration -------------------------------------------------------
OUTPUT_DIR=${OUTPUT_DIR:-$ARCHEONE_ROOT/output/train}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-4}

source "$(dirname -- "${BASH_SOURCE[0]}")/training_tasks.sh"
CACHED_DATASETS=()
for task in "${TRAINING_TASKS[@]}"; do
    cache="$ARCHEONE_CACHE_DIR/$task/train"
    [[ -f "$cache/dataset_info.json" ]] || { echo "missing $cache; run scripts/export.sh first" >&2; exit 2; }
    CACHED_DATASETS+=("$cache")
done

for path in "$QWEN_BASE_MODEL" "$LINGBOT_DEPTH_PRETRAINED_MODEL" "$SAM2_CHECKPOINT"; do
    [[ -e "$path" ]] || { echo "missing model: $path" >&2; exit 2; }
done
[[ -d "$ARCHEONE_CACHE_DIR" ]] || { echo "missing cache root: $ARCHEONE_CACHE_DIR" >&2; exit 2; }
[[ -d "$ARCHEONE_DATA_ROOT" ]] || { echo "missing data root: $ARCHEONE_DATA_ROOT" >&2; exit 2; }

RESUME_ARGS=()
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    echo "Resuming from checkpoint: $RESUME_FROM_CHECKPOINT"
    RESUME_ARGS=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi

NPROC_PER_NODE=$NPROC_PER_NODE \
NNODES=$WORLD_SIZE \
NODE_RANK=$RANK \
MASTER_ADDR=$MASTER_ADDR \
MASTER_PORT=$MASTER_PORT \
swift sft \
    --model "$QWEN_BASE_MODEL" \
    --tuner_type full \
    --cached_dataset "${CACHED_DATASETS[@]}" \
    --load_from_cache_file true \
    --add_non_thinking_prefix true \
    --loss_scale ignore_empty_think \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size "$PER_DEVICE_BATCH_SIZE" \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-5 \
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
    --group_by_length true \
    --output_dir "$OUTPUT_DIR" \
    "${RESUME_ARGS[@]}" \
    --eval_steps 512 \
    --save_steps 6630 \
    --save_total_limit 10000 \
    --logging_steps 100 \
    --max_length 8192 \
    --warmup_ratio 0.05 \
    --dataset_num_proc 16 \
    --dataloader_num_workers 8 \
    --deepspeed zero2 \
    --model_author swift \
    --model_name ArcheOne-3D \
    --freeze_aligner false \
    --trainable_parameters model.visual.lingbot_depth_slot_aligner model.visual.bbox_prompt_proj model.visual.point_prompt_proj \
    --freeze_llm false \
    --freeze_vit true \
    --packing false \
    --use_liger_kernel false \
    --attn_impl flash_attn
