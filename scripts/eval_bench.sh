#!/usr/bin/env bash
# Evaluate the in-domain instruction tasks of ArcheOne-3D-Bench.
set -uo pipefail
case "${1:-}" in
    with_depth|wo_depth) MODE=$1; shift ;;
    *) printf 'Usage: %s {with_depth|wo_depth}\n' "$0" >&2; exit 2 ;;
esac

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/model_setting.sh" || exit 2
cd "$ARCHEONE_EVAL_ROOT" || exit 2

# Same input limits as training, so the tokenizer layout matches.
export IMAGE_MAX_TOKEN_NUM=${IMAGE_MAX_TOKEN_NUM:-16384}
export VIDEO_MAX_TOKEN_NUM=128
export FPS_MAX_FRAMES=12
export ARCHEONE_MAX_LENGTH=${ARCHEONE_MAX_LENGTH:-8192}

# ---- Checkpoint --------------------------------------------------------------
[[ -d "$ARCHEONE_CHECKPOINT" ]] || { echo "no such checkpoint: $ARCHEONE_CHECKPOINT" >&2; exit 2; }
ARCHEONE_OUTPUT_TAG=${ARCHEONE_OUTPUT_TAG:-$(basename -- "$ARCHEONE_CHECKPOINT")}

# ---- Launch topology ---------------------------------------------------------
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
WORLD_SIZE=${WORLD_SIZE:-1}
RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
BASE_PORT=${ARCHEONE_MASTER_PORT:-$MASTER_PORT}
POLL_SECONDS=${ARCHEONE_POLL_SECONDS:-10}
KILL_GRACE_SECONDS=${ARCHEONE_KILL_GRACE_SECONDS:-60}
BARRIER_TIMEOUT_SECONDS=${ARCHEONE_BARRIER_TIMEOUT_SECONDS:-600}
SAMPLE_FRACTION=${ARCHEONE_SAMPLE_FRACTION:-}
SAMPLE_ARGS=(${SAMPLE_FRACTION:+--sample-fraction "$SAMPLE_FRACTION"})
ARCHEONE_MAX_NEW_TOKENS=${ARCHEONE_MAX_NEW_TOKENS:-512}
ARCHEONE_SPATIAL_MAX_NEW_TOKENS=${ARCHEONE_SPATIAL_MAX_NEW_TOKENS:-2048}
ARCHEONE_BATCH_SIZE=${ARCHEONE_BATCH_SIZE:-4}
ARCHEONE_METRIC_THREADS=${ARCHEONE_METRIC_THREADS:-8}
export NPROC_PER_NODE WORLD_SIZE RANK MASTER_ADDR ARCHEONE_MAX_LENGTH

# ---- Run directory -----------------------------------------------------------
RUN_ID="${ARCHEONE_RUN_ID:+${ARCHEONE_RUN_ID}_}$(date +%Y%m%d-%H%M%S)"
if (( WORLD_SIZE > 1 )); then
    # Task ports start at BASE_PORT, so the one below it is free for the sync.
    if ! RUN_ID=$(python -I scripts/sync_run_id.py \
        --host "$MASTER_ADDR" --port $((BASE_PORT - 1)) \
        --world-size "$WORLD_SIZE" --rank "$RANK" --run-id "$RUN_ID" \
        --timeout "${ARCHEONE_RUN_SYNC_TIMEOUT_SECONDS:-600}"); then
        echo "could not agree on a run directory with the other $((WORLD_SIZE - 1)) node(s)" >&2
        exit 2
    fi
fi

OUTPUT_ROOT="${OUTPUT_DIR:-$ARCHEONE_ROOT/output/eval}${ARCHEONE_OUTPUT_TAG:+/$ARCHEONE_OUTPUT_TAG}${SAMPLE_FRACTION:+/sample_$SAMPLE_FRACTION}/$RUN_ID"
CONTROL_DIR="$OUTPUT_ROOT/control"
LOG_DIR="$OUTPUT_ROOT/logs"
STATUS_FILE="$OUTPUT_ROOT/status.rank$RANK.tsv"
FAILURE_FILE="$OUTPUT_ROOT/failures.rank$RANK.log"
mkdir -p "$CONTROL_DIR" "$LOG_DIR" || exit 1
echo "[eval] checkpoint: $ARCHEONE_CHECKPOINT"
echo "[eval] run directory: $OUTPUT_ROOT"

# ---- Task matrix -------------------------------------------------------------
# task name -> config for the config-driven tasks; the JSONL tasks share one config.
config_for() {  # <task> <depth>
    case "$1/$2" in
        label/with_depth)               echo configs/in_the_wild/text_with_depth.py ;;
        label/wo_depth)                 echo configs/in_the_wild/text.py ;;
        box/with_depth|point/with_depth) echo configs/in_the_wild/box_prompt_with_depth.py ;;
        box/wo_depth|point/wo_depth)    echo configs/in_the_wild/box_prompt.py ;;
        *)                              echo configs/in_the_wild/jsonl.py ;;
    esac
}

CONFIG_TASKS=(label box point)
JSONL_TASKS=(knowledge_reasoning category_aware_description category_free_description spatial_reasoning)

# "<task> <depth>" in run order.
TASKS=()
for task in "${CONFIG_TASKS[@]}" "${JSONL_TASKS[@]}"; do
    TASKS+=("$task $MODE")
done

# ARCHEONE_TASKS="box knowledge_reasoning" restricts the run to those tasks.
if [[ -n "${ARCHEONE_TASKS:-}" ]]; then
    SELECTED_TASKS=()
    for wanted in $ARCHEONE_TASKS; do
        found=""
        for spec in "${TASKS[@]}"; do
            if [[ "${spec%% *}" == "$wanted" ]]; then
                SELECTED_TASKS+=("$spec")
                found=1
            fi
        done
        if [[ -z "$found" ]]; then
            echo "unknown task: $wanted (choose from ${CONFIG_TASKS[*]} ${JSONL_TASKS[*]})" >&2
            exit 2
        fi
    done
    TASKS=("${SELECTED_TASKS[@]}")
fi

output_name() {  # <task> <depth>: directory name, also the key the summary reads
    local tag
    tag=$(basename "$(config_for "$1" "$2")" .py)
    if [[ " ${JSONL_TASKS[*]} " == *" $1 "* ]]; then
        echo "bench_${1}_$2"
    else
        echo "${1}_in_the_wild_${tag}_$2"
    fi
}

max_new_tokens_for() {  # <task>
    if [[ "$1" == spatial_reasoning ]]; then
        echo "$ARCHEONE_SPATIAL_MAX_NEW_TOKENS"
    else
        echo "$ARCHEONE_MAX_NEW_TOKENS"
    fi
}

# Check the prepared requests before starting inference.
for spec in "${TASKS[@]}"; do
    read -r task depth <<< "$spec"
    [[ " ${JSONL_TASKS[*]} " == *" $task "* ]] || continue
    prepared="$ARCHEONE_PREPARED_ROOT/$task"
    [[ -s "$prepared/ground_truth.json" ]] || { echo "missing $prepared/ground_truth.json" >&2; exit 2; }
    [[ -s "$prepared/$task.$depth.jsonl" ]] || { echo "missing $prepared/$task.$depth.jsonl" >&2; exit 2; }
done

# Records what this run planned, so the result tables need no other input.
# Rank 0 only: every node shares this directory, and concurrent appends interleave.
if (( RANK == 0 )); then
    printf 'dir\tdepth\tkind\tlabel\n' > "$OUTPUT_ROOT/plan.tsv"
    for spec in "${TASKS[@]}"; do
        read -r task depth <<< "$spec"
        printf '%s\t%s\tinthewild\t%s\n' "$(output_name "$task" "$depth")" "$depth" "$task" \
            >> "$OUTPUT_ROOT/plan.tsv"
    done
fi

# ---- Process bookkeeping -----------------------------------------------------
# Processes are found by a token in their environment: torchrun starts its workers
# in new sessions, so neither a process group nor a parent reaches them.
token_pids() {  # <token> [prefix]
    local environ flags=(-qazF)
    [[ "${2:-}" == prefix ]] || flags+=(-x)
    for environ in /proc/[0-9]*/environ; do
        if grep "${flags[@]}" -- "ARCHEONE_TASK_TOKEN=$1" "$environ" 2>/dev/null; then
            environ=${environ#/proc/}
            echo "${environ%/environ}"
        fi
    done
}

stop_token() {  # <token> [prefix]: TERM, then KILL after the grace period
    local pids deadline=$((SECONDS + KILL_GRACE_SECONDS))
    pids=$(token_pids "$@")
    [[ -n "$pids" ]] || return 0
    kill -TERM $pids 2>/dev/null
    while pids=$(token_pids "$@"); [[ -n "$pids" ]] && (( SECONDS < deadline )); do
        sleep 2
    done
    [[ -z "$pids" ]] || kill -KILL $pids 2>/dev/null
}

on_signal() {
    echo "[eval] interrupted, stopping this node's tasks" >&2
    stop_token "$RUN_ID/rank$RANK/" prefix
    exit 130
}
trap on_signal INT TERM

record_status() {  # <task> <depth> <stage> <status> <exit code> <seconds> <log>
    [[ -s "$STATUS_FILE" ]] || printf 'time\trun_id\ttask\tdepth\tstage\tstatus\texit\tseconds\tlog\n' >> "$STATUS_FILE"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$RUN_ID" "$@" >> "$STATUS_FILE"
}

failure_report() {  # <task> <stage> <exit code> <log>
    printf '[%s] run=%s rank=%s task=%s stage=%s exit=%s log=%s\n' \
        "$(date '+%F %T')" "$RUN_ID" "$RANK" "$1" "$2" "$3" "$4"
    tail -n 40 "$4" 2>/dev/null
    echo
}

# ---- Metrics -----------------------------------------------------------------
start_metrics() {  # <task id> <depth> <output dir>
    local log="$LOG_DIR/$1.metrics.log"
    (
        start=$SECONDS
        ARCHEONE_TASK_TOKEN="$RUN_ID/rank$RANK/metrics/$1" \
        OMP_NUM_THREADS="$ARCHEONE_METRIC_THREADS" MKL_NUM_THREADS="$ARCHEONE_METRIC_THREADS" \
        OPENBLAS_NUM_THREADS="$ARCHEONE_METRIC_THREADS" NUMEXPR_NUM_THREADS="$ARCHEONE_METRIC_THREADS" \
        CUDA_VISIBLE_DEVICES="" \
            python scripts/compute_eval_metrics.py --run-dir "$3" > "$log" 2>&1
        rc=$?
        if (( rc == 0 )); then
            record_status "$1" "$2" metrics OK "$rc" $((SECONDS - start)) "$log"
        else
            record_status "$1" "$2" metrics FAILED "$rc" $((SECONDS - start)) "$log"
            failure_report "$1" metrics "$rc" "$log" >> "$FAILURE_FILE"
        fi
        exit "$rc"
    ) &
    METRIC_PIDS+=($!)
}

# ---- One task ----------------------------------------------------------------
run_task() {  # <index> <task> <depth>
    local index=$1 task=$2 depth=$3 task_id output_dir task_control log token port start aborted=0 rc status
    printf -v task_id '%02d_%s_%s' "$index" "$task" "$depth"
    output_dir="$OUTPUT_ROOT/$(output_name "$task" "$depth")"
    task_control="$CONTROL_DIR/$task_id"
    log="$LOG_DIR/$task_id.rank$RANK.log"
    token="$RUN_ID/rank$RANK/$task_id"
    # Nodes that fall out of step must not join another task's rendezvous.
    port=$((BASE_PORT + index))
    start=$SECONDS
    mkdir -p "$output_dir" "$task_control"
    (( RANK == 0 )) && rm -f "$output_dir/FAILED"

    local -a torchrun_args=(torchrun)
    if (( WORLD_SIZE > 1 )); then
        torchrun_args+=(--nproc_per_node "$NPROC_PER_NODE" --nnodes "$WORLD_SIZE"
                        --node_rank "$RANK" --rdzv_endpoint "$MASTER_ADDR:$port")
    else
        torchrun_args+=(--standalone --nproc_per_node "$NPROC_PER_NODE")
    fi

    local -a task_env=(
        "ARCHEONE_TASK_TOKEN=$token"
        "MASTER_PORT=$port"
    )
    local -a run_args
    if [[ " ${JSONL_TASKS[*]} " == *" $task "* ]]; then
        local prepared="$ARCHEONE_PREPARED_ROOT/$task" prediction_mode=first
        [[ "$task" == spatial_reasoning ]] && prediction_mode=all
        run_args=(-m integrations.archeone_eval.run_jsonl
                  --requests-jsonl "$prepared/$task.$depth.jsonl"
                  --ground-truth "$prepared/ground_truth.json"
                  --prompt-style description --prediction-mode "$prediction_mode")
    else
        run_args=(-m integrations.archeone_eval.run
                  --config "$(config_for "$task" "$depth")"
                  --task "$task")
    fi
    run_args+=(--checkpoint "$ARCHEONE_CHECKPOINT"
               --inference-py "$QWEN_INFERENCE_PY"
               --depth-mode "$depth"
               --output-dir "$output_dir"
               --batch-size "$ARCHEONE_BATCH_SIZE"
               --max-new-tokens "$(max_new_tokens_for "$task")"
               "${SAMPLE_ARGS[@]}")

    echo "[eval] $task_id start (rank $RANK/$WORLD_SIZE, GPUs per node: $NPROC_PER_NODE, log: $log)"
    env "${task_env[@]}" "${torchrun_args[@]}" "${run_args[@]}" > "$log" 2>&1 &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if compgen -G "$task_control/failed.rank*" > /dev/null; then
            echo "[eval] $task_id failed on another node, stopping it here"
            aborted=1
            stop_token "$token"
            break
        fi
        sleep "$POLL_SECONDS"
    done
    wait "$pid"
    rc=$?
    stop_token "$token"  # workers can outlive a failed torchrun and hold their GPUs

    if (( rc != 0 && ! aborted )); then
        failure_report "$task_id" inference "$rc" "$log" > "$task_control/.report.rank$RANK"
        cat "$task_control/.report.rank$RANK" >> "$FAILURE_FILE"
        mv "$task_control/.report.rank$RANK" "$task_control/failed.rank$RANK"
    fi

    # Failure markers are written before exit markers, so once every node has
    # exited, this listing shows the task's final outcome.
    touch "$task_control/exited.rank$RANK"
    local deadline=$((SECONDS + BARRIER_TIMEOUT_SECONDS)) barrier=OK
    until (( $(compgen -G "$task_control/exited.rank*" | wc -l) >= WORLD_SIZE )); do
        if (( SECONDS >= deadline )); then
            barrier=TIMEOUT
            break
        fi
        sleep 2
    done

    if [[ -e "$task_control/failed.rank$RANK" ]]; then
        status=FAILED
    elif compgen -G "$task_control/failed.rank*" > /dev/null; then
        status=ABORTED
        {
            printf '[%s] run=%s rank=%s task=%s stopped because it failed on:' \
                "$(date '+%F %T')" "$RUN_ID" "$RANK" "$task_id"
            compgen -G "$task_control/failed.rank*" | xargs -n1 basename | tr '\n' ' '
            printf '\n\n'
        } >> "$FAILURE_FILE"
    elif [[ "$barrier" == TIMEOUT ]]; then
        status=BARRIER_TIMEOUT
        printf '[%s] run=%s rank=%s task=%s only %s of %s nodes exited within %ss\n\n' \
            "$(date '+%F %T')" "$RUN_ID" "$RANK" "$task_id" \
            "$(compgen -G "$task_control/exited.rank*" | wc -l)" "$WORLD_SIZE" \
            "$BARRIER_TIMEOUT_SECONDS" >> "$FAILURE_FILE"
    else
        status=OK
    fi
    record_status "$task_id" "$depth" inference "$status" "$rc" $((SECONDS - start)) "$log"
    echo "[eval] $task_id $status (exit $rc, $((SECONDS - start))s)"

    if [[ "$status" == OK ]]; then
        (( RANK == 0 )) && start_metrics "$task_id" "$depth" "$output_dir"
        return 0
    fi
    FAILED_TASKS=$((FAILED_TASKS + 1))
    if (( RANK == 0 )); then
        { echo "$status run=$RUN_ID task=$task_id"; compgen -G "$task_control/failed.rank*" | xargs -r cat; } \
            > "$output_dir/FAILED"
    fi
}

# ---- Main loop ---------------------------------------------------------------
FAILED_TASKS=0
FAILED_METRICS=0
METRIC_PIDS=()

index=0
for spec in "${TASKS[@]}"; do
    read -r task depth <<< "$spec"
    run_task "$index" "$task" "$depth"
    index=$((index + 1))
done

if (( ${#METRIC_PIDS[@]} > 0 )); then
    echo "[eval] all tasks ran, waiting for ${#METRIC_PIDS[@]} metric job(s)"
fi
for pid in "${METRIC_PIDS[@]}"; do
    wait "$pid" || FAILED_METRICS=$((FAILED_METRICS + 1))
done

if (( RANK == 0 )); then
    python -I scripts/summarize_eval.py --run-dir "$OUTPUT_ROOT" \
        || echo "[eval] could not write the result tables" >&2
fi

echo "[eval] summary for run $RUN_ID, rank $RANK ($STATUS_FILE)"
if [[ -s "$STATUS_FILE" ]]; then
    { head -n 1 "$STATUS_FILE"; grep -F "$(printf '\t%s\t' "$RUN_ID")" "$STATUS_FILE"; } | cut -f3-8
fi
if (( FAILED_TASKS + FAILED_METRICS > 0 )); then
    echo "[eval] $FAILED_TASKS task(s) and $FAILED_METRICS metric job(s) failed; see $FAILURE_FILE" >&2
    exit 1
fi
