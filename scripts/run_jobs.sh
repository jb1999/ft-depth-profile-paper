#!/bin/bash
# Generic job runner: reads a job list file and runs each fine-tuning job sequentially.
# Each line in the job file: MODEL OBJECTIVE CONDITION
#
# Usage:
#   FT_DATA_DIR=./data FT_RESULTS_DIR=./results \
#       bash scripts/run_jobs.sh jobs/all_runs.txt

set -uo pipefail

JOBFILE="${1:?Usage: $0 <jobfile>}"
DATA_DIR="${FT_DATA_DIR:-./data}"

echo "=== Running jobs from: $JOBFILE ==="
echo "Data: $DATA_DIR/corpus"
echo "Results: ${FT_RESULTS_DIR:-./results}"
echo ""

TOTAL=$(grep -c '^[a-z]' "$JOBFILE" || true)
CURRENT=0
FAILED=0
SKIPPED=0

while IFS=' ' read -r model objective condition seed; do
    # Skip comments and blank lines
    [[ -z "$model" || "$model" == \#* ]] && continue

    CURRENT=$((CURRENT + 1))
    # Build label + output path (seed-aware: default seed 42 writes to base dir)
    if [[ -n "$seed" && "$seed" != "42" ]]; then
        LABEL="$model / $objective / $condition / seed=$seed"
        RESULT_FILE="${FT_RESULTS_DIR:-./results}/exp1b/$model/$objective/$condition/seed_$seed/locality_gradient.json"
        SEED_ARG=(--seed "$seed")
    else
        LABEL="$model / $objective / $condition"
        RESULT_FILE="${FT_RESULTS_DIR:-./results}/exp1b/$model/$objective/$condition/locality_gradient.json"
        SEED_ARG=()
    fi

    echo ""
    echo "=== Job $CURRENT/$TOTAL: $LABEL ==="

    # Skip if result already exists (restartability)
    if [[ -f "$RESULT_FILE" ]]; then
        echo "  SKIP: result already exists"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    EPOCHS_ARG=()
    if [[ -n "${FT_EPOCHS:-}" ]]; then
        EPOCHS_ARG=(--epochs "$FT_EPOCHS")
    fi

    BATCH_ARG=()
    if [[ -n "${FT_BATCH_SIZE:-}" ]]; then
        BATCH_ARG=(--batch_size "$FT_BATCH_SIZE")
    fi

    if ! MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        uv run python -m experiments.exp1b.run_finetuning \
            --model "$model" \
            --objective "$objective" \
            --condition "$condition" \
            --device cuda \
            --data_dir "$DATA_DIR/corpus" \
            "${SEED_ARG[@]}" \
            "${EPOCHS_ARG[@]}" \
            "${BATCH_ARG[@]}"; then
        echo "  FAILED: $LABEL — continuing to next job."
        FAILED=$((FAILED + 1))
    fi

done < "$JOBFILE"

COMPLETED=$((CURRENT - SKIPPED - FAILED))
echo ""
echo "=== Done: $COMPLETED completed, $SKIPPED skipped, $FAILED failed (of $TOTAL total) ==="

if [[ $FAILED -gt 0 ]]; then
    echo "Re-run to retry failed jobs."
    exit 1
fi
