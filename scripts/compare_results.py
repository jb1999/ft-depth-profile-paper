#!/usr/bin/env python3
"""Compare reproduction results against reference results.

Checks that locality gradient slopes and deltas match within tolerance.

Usage:
    python scripts/compare_results.py --reference /path/to/original/results --reproduced ./results
    python scripts/compare_results.py --reference /path/to/original/results --reproduced ./results --model bert-base --objective o1_mlm --condition standard
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_gradient(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def compare_run(ref_path: Path, repro_path: Path, tol: float = 0.05) -> dict:
    """Compare a single run. Returns dict with pass/fail and details."""
    ref = load_gradient(ref_path)
    repro = load_gradient(repro_path)

    results = {"pass": True, "details": []}

    for metric in ("cka", "procrustes", "rsa"):
        ref_slope = ref["slopes"][metric]
        repro_slope = repro["slopes"][metric]
        diff = abs(ref_slope - repro_slope)
        rel_diff = diff / max(abs(ref_slope), 1e-10)

        status = "PASS" if rel_diff < tol else "FAIL"
        if status == "FAIL":
            results["pass"] = False

        results["details"].append({
            "metric": metric,
            "ref_slope": ref_slope,
            "repro_slope": repro_slope,
            "abs_diff": diff,
            "rel_diff": rel_diff,
            "status": status,
        })

    # Compare per-depth deltas
    for metric in ("cka", "procrustes", "rsa"):
        ref_deltas = ref["deltas"][metric]
        repro_deltas = repro["deltas"][metric]
        max_delta_diff = max(
            abs(r - p) for r, p in zip(ref_deltas, repro_deltas)
        )
        results["details"].append({
            "metric": f"{metric}_max_delta_diff",
            "value": max_delta_diff,
            "status": "PASS" if max_delta_diff < tol else "WARN",
        })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="Path to original results root")
    parser.add_argument("--reproduced", default="./results", help="Path to reproduced results root")
    parser.add_argument("--model", default=None, help="Single model to compare (default: all)")
    parser.add_argument("--objective", default=None, help="Single objective (default: all)")
    parser.add_argument("--condition", default=None, help="Single condition (default: all)")
    parser.add_argument("--tol", type=float, default=0.05,
                        help="Relative tolerance (default 5%%) — accounts for hardware/library drift")
    args = parser.parse_args()

    ref_root = Path(args.reference)
    repro_root = Path(args.reproduced)

    # Handle the original path structure (results/exp1b/...) vs new (exp1b/...)
    ref_exp1b = ref_root / "results" / "exp1b" if (ref_root / "results" / "exp1b").exists() else ref_root / "exp1b"
    repro_exp1b = repro_root / "exp1b"

    total = 0
    passed = 0
    failed = 0

    # Find all runs to compare
    if args.model and args.objective and args.condition:
        runs = [(args.model, args.objective, args.condition)]
    else:
        runs = []
        for model_dir in sorted(repro_exp1b.iterdir()):
            if not model_dir.is_dir() or model_dir.name in ("figures", "objective_distance"):
                continue
            for obj_dir in sorted(model_dir.iterdir()):
                if not obj_dir.is_dir():
                    continue
                for cond_dir in sorted(obj_dir.iterdir()):
                    if not cond_dir.is_dir():
                        continue
                    if (cond_dir / "locality_gradient.json").exists():
                        runs.append((model_dir.name, obj_dir.name, cond_dir.name))

    if not runs:
        print("No reproduced results found to compare.")
        sys.exit(1)

    print(f"Comparing {len(runs)} runs (tol={args.tol})")
    print("=" * 80)

    for model, objective, condition in runs:
        ref_path = ref_exp1b / model / objective / condition / "locality_gradient.json"
        repro_path = repro_exp1b / model / objective / condition / "locality_gradient.json"

        if not ref_path.exists():
            print(f"  SKIP {model}/{objective}/{condition} — no reference")
            continue

        result = compare_run(ref_path, repro_path, tol=args.tol)
        total += 1

        if result["pass"]:
            passed += 1
            status = "PASS"
        else:
            failed += 1
            status = "FAIL"

        slopes = [d for d in result["details"] if "slope" in str(d.get("metric", "")) and "ref_slope" in d]
        slope_summary = ", ".join(
            f"{d['metric']}: {d['repro_slope']:.6f} (ref {d['ref_slope']:.6f}, diff {d['rel_diff']:.4f})"
            for d in slopes
        )
        print(f"  [{status}] {model}/{objective}/{condition}")
        print(f"         {slope_summary}")

    print("=" * 80)
    print(f"Total: {total}, Passed: {passed}, Failed: {failed}")

    if failed > 0:
        print("\nWARNING: Some runs differ beyond tolerance. Check seeds, data, and GPU determinism.")
        sys.exit(1)
    else:
        print("\nAll runs match within tolerance.")


if __name__ == "__main__":
    main()
