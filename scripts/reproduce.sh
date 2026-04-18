#!/bin/bash
# Full reproduction pipeline for the paper results.
#
# This script runs all experiments end-to-end:
#   1. Verify corpus (included in repo at data/corpus/)
#   2. Compute objective distances for all 9 models (preregistration)
#   3. Run all 240 fine-tuning jobs (Exp 1B): main + equal_step + variance + scale
#   4. Reproduce paper numbers (needs steps 2 + 3)
#   5. Prepare Exp 1D concept datasets (independent)
#   6. Fit LEACE erasers (needs step 5)
#   7. Run Exp 1D task battery (needs step 6)
#   8. Run bridge analysis (needs steps 3 + 7)
#
# Dependency graph:
#   1 ──► 2 ──┐
#   1 ──► 3 ──┼──► 4
#   5 ──► 6 ──► 7 ──┐
#                3 ──┼──► 8
#
# Resumable: every step checks for existing outputs and skips completed work.
# Safe to re-run after a crash — it picks up where it left off.
#
# Prerequisites:
#   - uv installed (https://docs.astral.sh/uv/)
#   - NVIDIA GPU with >= 24GB VRAM
#   - ~50GB disk space
#
# Usage:
#   bash scripts/reproduce.sh
#
# Or step-by-step (see README for details):
#   bash scripts/reproduce.sh corpus
#   bash scripts/reproduce.sh distances
#   bash scripts/reproduce.sh finetune
#   bash scripts/reproduce.sh analyze
#   bash scripts/reproduce.sh exp1d

set -uo pipefail

export FT_DATA_DIR="${FT_DATA_DIR:-./data}"
export FT_RESULTS_DIR="${FT_RESULTS_DIR:-./results}"
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1

STEP="${1:-all}"
FAILURES=0

echo "============================================================"
echo "Fine-Tuning Depth Profile — Reproduction Pipeline"
echo "============================================================"
echo "Data dir:    $FT_DATA_DIR"
echo "Results dir: $FT_RESULTS_DIR"
echo "Step:        $STEP"
echo ""

# ── Dependency check helpers ─────────────────────────────────────────────────

check_corpus() {
    [[ -d "$FT_DATA_DIR/corpus" ]]
}

ALL_MODELS=(bert-base roberta-base bert-large gpt2-medium opt-125m pythia-160m codegen-350m mamba-130m rwkv-169m)

check_distances() {
    # At least one model's distances must exist
    local count=0
    for model in "${ALL_MODELS[@]}"; do
        [[ -f "$FT_RESULTS_DIR/exp1b/objective_distance/${model}_objective_distances.json" ]] && count=$((count + 1))
    done
    [[ $count -gt 0 ]]
}

check_finetuning() {
    # At least one fine-tuning result must exist
    local count
    count=$(find "$FT_RESULTS_DIR/exp1b" -name "locality_gradient.json" 2>/dev/null | wc -l)
    [[ $count -gt 0 ]]
}

check_1d_data() {
    [[ -f "$FT_RESULTS_DIR/exp1d/full/data/negation/concept_finding.json" ]] \
        && [[ -f "$FT_RESULTS_DIR/exp1d/full/data/sentiment/concept_finding.json" ]] \
        && [[ -f "$FT_RESULTS_DIR/exp1d/full/data/entailment/concept_finding.json" ]]
}

check_leace() {
    [[ -f "$FT_RESULTS_DIR/exp1d/full/erasers/probe_accuracy.json" ]]
}

check_task_battery() {
    [[ -f "$FT_RESULTS_DIR/exp1d/full/task_battery/task_battery_results.json" ]]
}

# ── Step 1: Verify corpus ────────────────────────────────────────────────────
if [[ "$STEP" == "all" || "$STEP" == "corpus" ]]; then
    echo "=== Step 1: Verifying corpus ==="
    if check_corpus; then
        echo "  Corpus found at $FT_DATA_DIR/corpus"
    else
        echo "  ERROR: Corpus not found at $FT_DATA_DIR/corpus"
        echo "  The corpus is included in the repository at data/corpus/."
        echo "  If you need to regenerate it from scratch:"
        echo "    uv run python -m src.data.corpus --output_dir $FT_DATA_DIR/corpus --device cuda"
        exit 1
    fi
    echo ""
fi

# ── Step 2: Objective distances (preregistration) ────────────────────────────
if [[ "$STEP" == "all" || "$STEP" == "distances" ]]; then
    echo "=== Step 2: Computing objective distances ==="
    if ! check_corpus; then
        echo "  BLOCKED: corpus not found. Run step 1 first."
        FAILURES=$((FAILURES + 1))
    else
        for model in "${ALL_MODELS[@]}"; do
            DIST_FILE="$FT_RESULTS_DIR/exp1b/objective_distance/${model}_objective_distances.json"
            if [[ -f "$DIST_FILE" ]]; then
                echo "  $model: already computed, skipping."
                continue
            fi
            echo "  Computing distances for $model..."
            if ! uv run python -m experiments.exp1b.compute_objective_distance \
                --model "$model" \
                --device cuda \
                --data_dir "$FT_DATA_DIR/corpus"; then
                echo "  WARNING: $model distance computation failed, will retry on next run."
                FAILURES=$((FAILURES + 1))
            fi
        done
    fi
    echo ""
fi

# ── Step 3: Fine-tuning (240 runs: main + equal_step + variance + scale) ─────
if [[ "$STEP" == "all" || "$STEP" == "finetune" ]]; then
    echo "=== Step 3: Running all 240 fine-tuning jobs ==="
    if ! check_corpus; then
        echo "  BLOCKED: corpus not found. Run step 1 first."
        FAILURES=$((FAILURES + 1))
    else
        # Encoder main runs (70): BERT-base, RoBERTa, BERT-large x objectives x 5 conditions, 3 epochs
        echo "--- Main runs — encoders (70, 3 epochs) ---"
        if ! FT_EPOCHS=3 bash scripts/run_jobs.sh jobs/main_runs_encoder.txt; then
            echo "  WARNING: Some encoder main-run jobs failed. Re-run to retry."
            FAILURES=$((FAILURES + 1))
        fi
        # Decoder / SSM / RNN main runs (120): GPT-2, OPT, Pythia, CodeGen, Mamba, RWKV, 1 epoch
        echo "--- Main runs — decoders/SSM/RNN (120, 1 epoch) ---"
        if ! FT_EPOCHS=1 bash scripts/run_jobs.sh jobs/main_runs_decoder.txt; then
            echo "  WARNING: Some decoder main-run jobs failed. Re-run to retry."
            FAILURES=$((FAILURES + 1))
        fi
        # Equal-step (20): per-layer trust-ratio control, 1 epoch
        echo "--- Equal-step runs (20, 1 epoch) ---"
        if ! FT_EPOCHS=1 bash scripts/run_jobs.sh jobs/equal_step_runs.txt; then
            echo "  WARNING: Some equal-step jobs failed."
            FAILURES=$((FAILURES + 1))
        fi
        # Variance (16): seed 1 + seed 2 replicates for BERT-base and Pythia, 1 epoch
        echo "--- Variance runs (16, 1 epoch) ---"
        if ! FT_EPOCHS=1 bash scripts/run_jobs.sh jobs/variance_runs.txt; then
            echo "  WARNING: Some variance jobs failed."
            FAILURES=$((FAILURES + 1))
        fi
        # Scale verification (14): OPT/Pythia 1.3B–6.9B, CausalLM + SimCSE, bf16 + grad ckpt
        echo "--- Scale verification runs (14, 1 epoch, bf16) ---"
        if ! FT_EPOCHS=1 bash scripts/run_jobs.sh jobs/scale_verification_runs.txt; then
            echo "  WARNING: Some scale verification jobs failed."
            FAILURES=$((FAILURES + 1))
        fi
    fi
    echo ""
fi

# ── Step 4: Reproduce paper numbers + per-model figures ──────────────────────
if [[ "$STEP" == "all" || "$STEP" == "analyze" ]]; then
    echo "=== Step 4: Reproducing paper numbers ==="
    if ! check_distances; then
        echo "  BLOCKED: no objective distances found. Run step 2 first."
        FAILURES=$((FAILURES + 1))
    elif ! check_finetuning; then
        echo "  BLOCKED: no fine-tuning results found. Run step 3 first."
        FAILURES=$((FAILURES + 1))
    else
        # Reproduce every numerical claim from the paper and tolerance-check.
        if ! uv run python -m experiments.exp1b.analyze --all; then
            echo "  WARNING: Some paper claims failed reproduction (see output above)."
            FAILURES=$((FAILURES + 1))
        fi
        # Optional: per-model scatter figures
        for model in "${ALL_MODELS[@]}"; do
            uv run python -m experiments.exp1b.analyze --figure "$model" 2>/dev/null || true
        done
    fi
    echo ""
fi

# ── Step 5-8: Experiment 1D ──────────────────────────────────────────────────
if [[ "$STEP" == "all" || "$STEP" == "exp1d" ]]; then

    # Step 5: Prepare datasets (independent — downloads from HuggingFace)
    echo "=== Step 5: Preparing Exp 1D datasets ==="
    if check_1d_data; then
        echo "  All 3 concept datasets already prepared, skipping."
    else
        if ! uv run python -m experiments.exp1d.prepare_data; then
            echo "  WARNING: Data preparation failed."
            FAILURES=$((FAILURES + 1))
        fi
    fi

    # Step 6: Fit LEACE erasers (needs step 5)
    echo ""
    echo "=== Step 6: Fitting LEACE erasers ==="
    if check_leace; then
        echo "  LEACE erasers already fitted, skipping."
    elif ! check_1d_data; then
        echo "  BLOCKED: concept datasets not found. Step 5 must complete first."
        FAILURES=$((FAILURES + 1))
    else
        if ! uv run python -m experiments.exp1d.fit_leace --device cuda; then
            echo "  WARNING: LEACE fitting failed."
            FAILURES=$((FAILURES + 1))
        fi
    fi

    # Step 7: Task battery (needs step 6)
    echo ""
    echo "=== Step 7: Running task battery ==="
    if check_task_battery; then
        echo "  Task battery already complete, skipping."
    elif ! check_leace; then
        echo "  BLOCKED: LEACE erasers not found. Step 6 must complete first."
        FAILURES=$((FAILURES + 1))
    else
        if ! uv run python -m experiments.exp1d.task_battery --device cuda; then
            echo "  WARNING: Task battery failed."
            FAILURES=$((FAILURES + 1))
        fi
    fi

    # Step 8: Bridge analysis (needs steps 3 + 7)
    echo ""
    echo "=== Step 8: Bridge analysis (1B <-> 1D) ==="
    if [[ -f "$FT_RESULTS_DIR/exp1d/full/bridge_analysis.json" ]]; then
        echo "  Bridge analysis already complete, skipping."
    elif ! check_finetuning; then
        echo "  BLOCKED: no Exp 1B fine-tuning results. Step 3 must complete first."
        FAILURES=$((FAILURES + 1))
    elif ! check_task_battery; then
        echo "  BLOCKED: task battery not complete. Step 7 must complete first."
        FAILURES=$((FAILURES + 1))
    else
        if ! uv run python -m experiments.exp1d.bridge_analysis; then
            echo "  WARNING: Bridge analysis failed."
            FAILURES=$((FAILURES + 1))
        fi
    fi
fi

echo ""
echo "============================================================"
if [[ $FAILURES -gt 0 ]]; then
    echo "Reproduction finished with $FAILURES warning(s)."
    echo "Re-run the script to retry failed/blocked steps."
else
    echo "Reproduction complete!"
fi
echo "Results saved to: $FT_RESULTS_DIR"
echo "============================================================"

exit $FAILURES
