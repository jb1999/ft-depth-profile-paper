#!/usr/bin/env python3
"""Verify every value in the paper's Appendix "Full Depth Profiles" table file
matches the reference JSON results in results/exp1b/.

Usage:
    uv run python scripts/verify_full_profiles.py --tex <path-to-full_profiles.tex>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

MODEL_MAP = {
    "BERT-base": "bert-base",
    "RoBERTa-base": "roberta-base",
    "BERT-large": "bert-large",
    "Pythia-160m": "pythia-160m",
    "OPT-125m": "opt-125m",
    "GPT-2 medium": "gpt2-medium",
    "Mamba-130m": "mamba-130m",
    "RWKV-4-169m": "rwkv-169m",
    "CodeGen-350M": "codegen-350m",
}
OBJ_MAP = {
    "MLM": "o1_mlm",
    "NSP": "o2_nsp",
    "SpanDenoise": "o3_span_denoise",
    "SimCSE": "o4_simcse",
    "BarlowTwins": "o5_barlow_twins",
    "CausalLM": "o1_causal_lm",
    "CausalSpan": "o3_causal_span",
}
COND_MAP = {
    "Std": "standard",
    "Unif": "uniform_lr",
    "LoRA": "lora",
    "FrzLN": "frozen_ln",
    "FrzInt": "frozen_interior",
    "EqStep": "equal_step",
}
EXPECTED_ROWS = {
    "bert-base": 5 * 5 + 4,
    "roberta-base": 4 * 5,
    "bert-large": 5 * 5,
    "pythia-160m": 4 * 5 + 4,
    "opt-125m": 4 * 5 + 4,
    "gpt2-medium": 4 * 5 + 4,
    "mamba-130m": 4 * 5,
    "rwkv-169m": 4 * 5,
    "codegen-350m": 4 * 5 + 4,
}


def parse_tables(text: str):
    tables = re.split(r"\\begin\{table\}", text)[1:]
    for t in tables:
        m = re.search(r"Full depth profiles: ([^.}]+?)[.}]", t)
        if not m:
            continue
        model_disp = m.group(1)
        if model_disp not in MODEL_MAP:
            yield ("UNKNOWN_MODEL", model_disp, None, None, None)
            continue
        model = MODEL_MAP[model_disp]
        current_obj = None
        for line in t.splitlines():
            m_obj = re.search(r"\\multirow\{\d+\}\{\*\}\{(\w+)\}\s*&\s*(\w+)\s*&", line)
            if m_obj:
                obj_disp = m_obj.group(1)
                cond_disp = m_obj.group(2)
            else:
                m_cont = re.match(r"\s*&\s*(\w+)\s*&", line)
                if m_cont and current_obj is not None and m_cont.group(1) in COND_MAP:
                    obj_disp = current_obj
                    cond_disp = m_cont.group(1)
                else:
                    continue
            vals = re.findall(r"&\s*([0-9.]+)\s*(?=&|\\\\)", line)
            if len(vals) < 14:
                continue
            nums = [float(v) for v in vals[-14:]]
            if obj_disp in OBJ_MAP and cond_disp in COND_MAP:
                yield (model, OBJ_MAP[obj_disp], COND_MAP[cond_disp], obj_disp, nums)
                current_obj = obj_disp
            else:
                yield ("UNKNOWN", f"{obj_disp}/{cond_disp}", None, None, None)


def load_json(results_root: Path, model: str, obj: str, cond: str):
    p = results_root / model / obj / cond / "locality_gradient.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True, help="Path to full_profiles.tex")
    ap.add_argument(
        "--results",
        default=str(Path(__file__).resolve().parent.parent / "results" / "exp1b"),
        help="Path to results/exp1b directory",
    )
    args = ap.parse_args()

    tex = Path(args.tex).read_text()
    results_root = Path(args.results)

    total = 0
    passed = 0
    mismatches = []
    missing_files = []
    parse_errors = []
    rows_by_model = {m: 0 for m in EXPECTED_ROWS}

    for model, obj, cond, obj_disp, nums in parse_tables(tex):
        if model == "UNKNOWN_MODEL":
            parse_errors.append(f"Unknown model in caption: {obj}")
            continue
        if model == "UNKNOWN":
            parse_errors.append(f"Unknown obj/cond: {obj}")
            continue
        rows_by_model[model] += 1
        data = load_json(results_root, model, obj, cond)
        if data is None:
            missing_files.append(f"{model}/{obj}/{cond}")
            continue
        proc = data["deltas"]["procrustes"]
        cka = data["deltas"]["cka"]
        values_json = list(proc) + list(cka)
        depth_labels = ["0.10", "0.25", "0.40", "0.60", "0.75", "0.90", "1.00"]
        for i, (paper_v, json_v) in enumerate(zip(nums, values_json)):
            # Paper rounds to 3 decimals for values <1 ("0.066"), and to 2 decimals
            # with 3 sig figs for values >=1 ("1.08"). Tolerance reflects that.
            tol = 0.0015
            if paper_v >= 1.0 or json_v >= 1.0:
                tol = 0.008
            total += 1
            if abs(paper_v - json_v) <= tol:
                passed += 1
            else:
                which = "P" if i < 7 else "CKA"
                d_idx = i if i < 7 else i - 7
                mismatches.append(
                    f"{model:14s} {obj:18s} {cond:16s} {which}@{depth_labels[d_idx]}: "
                    f"paper={paper_v:.3f}  json={json_v:.4f}  diff={abs(paper_v - json_v):.4f}"
                )

    print("=== Full Depth Profile verification ===")
    print(f"Values checked: {total}")
    print(f"Passed:         {passed}")
    print(f"Mismatches:     {len(mismatches)}")
    print(f"Missing files:  {len(missing_files)}")
    print(f"Parse errors:   {len(parse_errors)}")
    print()
    print("Rows per model (table vs expected):")
    for m, exp in EXPECTED_ROWS.items():
        got = rows_by_model[m]
        flag = "" if got == exp else f"  *** TABLE MISSING {exp - got} ROWS ***"
        print(f"  {m:14s}: {got:3d} (expected {exp}){flag}")
    if mismatches:
        print("\n=== MISMATCHES ===")
        for line in mismatches[:80]:
            print("  " + line)
        if len(mismatches) > 80:
            print(f"  ... and {len(mismatches) - 80} more")
    if missing_files:
        print("\n=== MISSING JSON FILES ===")
        for line in missing_files:
            print("  " + line)
    if parse_errors:
        print("\n=== PARSE ERRORS ===")
        for line in parse_errors:
            print("  " + line)
    sys.exit(0 if not (mismatches or missing_files or parse_errors) else 1)


if __name__ == "__main__":
    main()
