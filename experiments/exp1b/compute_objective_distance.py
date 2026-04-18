"""Experiment 1B, Step 1: Compute and preregister objective distance metrics.

This must run BEFORE any fine-tuning. Results are locked and saved.

Computes representation-level gradient metrics for each objective vs. MLM:
  - Cosine dissimilarity at 768, 128, 32 dims (primary)
  - Diagonal Fisher cosine at representation level (secondary)
  - Procrustes distance on gradient matrices (supplementary)
  - Pearson correlation / mean-centered cosine (supplementary)

Also runs split-half reliability: computes metrics on first half and second
half of batches independently, reporting stability of estimates.

Usage:
    uv run python -m experiments.exp1b.compute_objective_distance \
        --model bert-base --device cuda --data_dir ./data/corpus
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from src.data.objectives import create_shared_minibatches
from src.metrics.objective_distance import (
    collect_single_gradients,
    compute_metrics_from_grads,
)
from src.models.loader import load_model
from src.objectives.losses import CAUSAL_OBJECTIVES, OBJECTIVES, CausalLMLoss, MLMLoss
from src.utils.config import RESULTS_ROOT
from src.utils.seeding import seed_everything

METRIC_NAMES = [
    "cosine_768", "cosine_128", "cosine_32",
    "pearson_correlation", "fisher_rep_cosine",
    "gradient_procrustes",
]


def main():
    parser = argparse.ArgumentParser()
    all_models = ["bert-base", "roberta-base", "bert-large", "mamba-130m", "rwkv-169m",
                   "gpt2-medium", "pythia-160m", "opt-125m", "codegen-350m",
                   "opt-1.3b", "pythia-1.4b", "opt-2.7b", "pythia-2.8b",
                   "opt-6.7b", "pythia-6.9b"]
    parser.add_argument("--model", default="bert-base", choices=all_models)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n_batches", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=str, required=True, help="Path to prepared corpus")
    args = parser.parse_args()

    seed_everything(args.seed)

    print(f"Loading model: {args.model}")
    bundle = load_model(args.model, device=args.device, for_training=True)

    print("Loading shared minibatches for objective distance computation...")
    shared_batches = create_shared_minibatches(
        tokenizer=bundle.tokenizer,
        corpus_path=args.data_dir,
        n_batches=args.n_batches,
        batch_size=args.batch_size,
        max_length=128,
        split="validation",
    )

    class BatchIterator:
        def __init__(self, batches):
            self.batches = batches
        def __iter__(self):
            return iter(self.batches)
        def __len__(self):
            return len(self.batches)

    dataloader = BatchIterator(shared_batches)

    n_samples = args.n_batches * args.batch_size
    print("=" * 60)
    print("OBJECTIVE DISTANCE COMPUTATION (representation-level)")
    print(f"Model: {args.model}")
    print(f"Date: {datetime.now().isoformat()}")
    print(f"N batches: {args.n_batches} ({n_samples} samples)")
    print("=" * 60)

    # Determine model type and objectives
    is_causal = bundle.architecture in ("ssm", "rnn", "transformer_decoder")

    if is_causal:
        baseline_loss = CausalLMLoss()
        objective_names = ["o3_causal_span", "o4_simcse", "o5_barlow_twins"]
        obj_registry = CAUSAL_OBJECTIVES
    else:
        baseline_loss = MLMLoss()
        if args.model in ("bert-base", "bert-large"):
            objective_names = ["o2_nsp", "o3_span_denoise", "o4_simcse", "o5_barlow_twins"]
        else:
            objective_names = ["o3_span_denoise", "o4_simcse", "o5_barlow_twins"]
        obj_registry = OBJECTIVES

    # Baseline vs itself = 0 for all metrics
    zero_metrics = {m: 0.0 for m in METRIC_NAMES}
    baseline_key = "o1_causal_lm" if is_causal else "o1_mlm"

    results = {
        "model": args.model,
        "timestamp": datetime.now().isoformat(),
        "seed": args.seed,
        "n_batches": args.n_batches,
        "n_samples": n_samples,
        "metrics": {baseline_key: zero_metrics},
        "split_half": {baseline_key: {"half_1": zero_metrics, "half_2": zero_metrics}},
    }

    # Collect baseline gradients ONCE (reused for all objectives)
    print(f"\nCollecting baseline ({baseline_key}) gradients...")
    G_baseline = collect_single_gradients(
        bundle.model, baseline_loss, dataloader, args.n_batches, bundle.device,
    )
    print(f"  Baseline gradients: {G_baseline.shape}")

    for obj_name in objective_names:
        print(f"\nCollecting gradients for {obj_name}...")
        obj_factory = obj_registry[obj_name]
        obj_loss = obj_factory() if callable(obj_factory) else obj_factory

        G_obj = collect_single_gradients(
            bundle.model, obj_loss, dataloader, args.n_batches, bundle.device,
        )

        # Full metrics
        metrics = compute_metrics_from_grads(G_baseline, G_obj)
        results["metrics"][obj_name] = metrics

        # Split-half reliability
        mid = G_baseline.shape[0] // 2
        metrics_h1 = compute_metrics_from_grads(G_baseline[:mid], G_obj[:mid])
        metrics_h2 = compute_metrics_from_grads(G_baseline[mid:], G_obj[mid:])
        results["split_half"][obj_name] = {"half_1": metrics_h1, "half_2": metrics_h2}

        print(f"  Full ({G_baseline.shape[0]} samples):")
        for k, v in sorted(metrics.items()):
            v1 = metrics_h1[k]
            v2 = metrics_h2[k]
            print(f"    {k}: {v:.6f}  (split: {v1:.6f} | {v2:.6f})")

    # Compute rank orderings for each metric
    results["rank_ordering"] = {}
    for metric_name in METRIC_NAMES:
        ranked = [baseline_key] + sorted(
            objective_names,
            key=lambda k: results["metrics"][k][metric_name],
        )
        results["rank_ordering"][metric_name] = ranked

    # Check split-half rank stability
    results["split_half_rank_ordering"] = {}
    for half_key in ["half_1", "half_2"]:
        results["split_half_rank_ordering"][half_key] = {}
        for metric_name in METRIC_NAMES:
            ranked = [baseline_key] + sorted(
                objective_names,
                key=lambda k: results["split_half"][k][half_key][metric_name],
            )
            results["split_half_rank_ordering"][half_key][metric_name] = ranked

    # Save results
    out_dir = RESULTS_ROOT / "exp1b" / "objective_distance"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.model}_objective_distances.json"

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print(f"\n{'=' * 60}")
    print("RANK ORDERINGS BY METRIC:")
    print(f"{'=' * 60}")

    primary_order = results["rank_ordering"]["cosine_768"]
    consistent_full = []
    consistent_split = []

    for metric_name in METRIC_NAMES:
        ranked_full = results["rank_ordering"][metric_name]
        ranked_h1 = results["split_half_rank_ordering"]["half_1"][metric_name]
        ranked_h2 = results["split_half_rank_ordering"]["half_2"][metric_name]

        split_stable = ranked_h1 == ranked_h2
        full_match = ranked_full == primary_order
        if full_match:
            consistent_full.append(metric_name)
        if split_stable and ranked_h1 == ranked_full:
            consistent_split.append(metric_name)

        stability = "STABLE" if split_stable else "UNSTABLE"
        print(f"\n  {metric_name} (split-half: {stability}):")
        for i, obj in enumerate(ranked_full):
            dist = results["metrics"][obj][metric_name]
            print(f"    {i+1}. {obj}: {dist:.6f}")

    print(f"\nPrimary ordering (cosine_768): {' < '.join(primary_order)}")
    print(f"Metrics agreeing with primary: {', '.join(consistent_full)}")
    print(f"Metrics stable across split-half AND matching full: {', '.join(consistent_split)}")
    print(f"\nResults saved to: {out_path}")
    print("LOCK these rank orderings before running any fine-tuning.")


if __name__ == "__main__":
    main()
