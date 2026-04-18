#!/usr/bin/env python3
"""Regenerate the paper's Appendix "Full Depth Profiles" LaTeX tables
from the reference JSON in results/exp1b/.

Each model gets one table with rows (objective, condition) and 14 columns
(7 Procrustes deltas + 7 CKA deltas at relative depths 0.10..1.00).

Usage:
    uv run python scripts/generate_full_profiles.py --output /path/to/full_profiles.tex
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MODELS = [
    # (results_dir, display_name, objectives_display_order, objectives_dir_names)
    ("bert-base",     "BERT-base",     ["MLM","NSP","SpanDenoise","SimCSE","BarlowTwins"],
                                       ["o1_mlm","o2_nsp","o3_span_denoise","o4_simcse","o5_barlow_twins"]),
    ("roberta-base",  "RoBERTa-base",  ["MLM","SpanDenoise","SimCSE","BarlowTwins"],
                                       ["o1_mlm","o3_span_denoise","o4_simcse","o5_barlow_twins"]),
    ("bert-large",    "BERT-large",    ["MLM","NSP","SpanDenoise","SimCSE","BarlowTwins"],
                                       ["o1_mlm","o2_nsp","o3_span_denoise","o4_simcse","o5_barlow_twins"]),
    ("pythia-160m",   "Pythia-160m",   ["CausalLM","CausalSpan","SimCSE","BarlowTwins"],
                                       ["o1_causal_lm","o3_causal_span","o4_simcse","o5_barlow_twins"]),
    ("opt-125m",      "OPT-125m",      ["CausalLM","CausalSpan","SimCSE","BarlowTwins"],
                                       ["o1_causal_lm","o3_causal_span","o4_simcse","o5_barlow_twins"]),
    ("gpt2-medium",   "GPT-2 medium",  ["CausalLM","CausalSpan","SimCSE","BarlowTwins"],
                                       ["o1_causal_lm","o3_causal_span","o4_simcse","o5_barlow_twins"]),
    ("mamba-130m",    "Mamba-130m",    ["CausalLM","CausalSpan","SimCSE","BarlowTwins"],
                                       ["o1_causal_lm","o3_causal_span","o4_simcse","o5_barlow_twins"]),
    ("rwkv-169m",     "RWKV-4-169m",   ["CausalLM","CausalSpan","SimCSE","BarlowTwins"],
                                       ["o1_causal_lm","o3_causal_span","o4_simcse","o5_barlow_twins"]),
    ("codegen-350m",  "CodeGen-350M",  ["CausalLM","CausalSpan","SimCSE","BarlowTwins"],
                                       ["o1_causal_lm","o3_causal_span","o4_simcse","o5_barlow_twins"]),
]
CONDITIONS = [
    ("Std",    "standard"),
    ("Unif",   "uniform_lr"),
    ("LoRA",   "lora"),
    ("FrzLN",  "frozen_ln"),
    ("FrzInt", "frozen_interior"),
    ("EqStep", "equal_step"),
]


def fmt(v: float) -> str:
    """Format to 3 sig figs, leading zero dropped for values < 1.

    - 0 <= v < 1:  ".XXX" (3 decimals)
    - v >= 1:      "X.XX" (2 decimals)
    - negative:    "-.XXX" or "-X.XX"
    """
    if v < 0:
        return "-" + fmt(-v)
    if v < 1.0:
        return f"{v:.3f}"[1:]  # drop leading '0'
    return f"{v:.2f}"


def load_json(results_root: Path, model: str, obj: str, cond: str):
    p = results_root / model / obj / cond / "locality_gradient.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def build_table(results_root: Path, model_dir: str, model_disp: str,
                obj_disps: list[str], obj_dirs: list[str]) -> str:
    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{Full depth profiles: {model_disp}.}}")
    lines.append(rf"\label{{tab:fullprof:{model_dir}}}")
    lines.append(r"\tiny")
    lines.append(r"\begin{tabular}{llcccccccccccccc}")
    lines.append(r"\toprule")
    lines.append(r" & & \multicolumn{7}{c}{$\Delta_P$} & \multicolumn{7}{c}{$\Delta_{\text{CKA}}$} \\")
    lines.append(r"\cmidrule(lr){3-9} \cmidrule(lr){10-16}")
    lines.append(r"Obj. & Cond. & 0.10 & 0.25 & 0.40 & 0.60 & 0.75 & 0.90 & 1.00 & 0.10 & 0.25 & 0.40 & 0.60 & 0.75 & 0.90 & 1.00 \\")
    lines.append(r"\midrule")

    n_objs = len(obj_disps)
    for oi, (obj_disp, obj_dir) in enumerate(zip(obj_disps, obj_dirs)):
        rows = []
        for cond_disp, cond_dir in CONDITIONS:
            data = load_json(results_root, model_dir, obj_dir, cond_dir)
            if data is None:
                continue  # condition not applicable for this cell
            proc = data["deltas"]["procrustes"]
            cka = data["deltas"]["cka"]
            values = " & ".join(fmt(v) for v in (list(proc) + list(cka)))
            rows.append((cond_disp, values))

        if not rows:
            raise RuntimeError(f"No data for {model_dir}/{obj_dir}")
        n_rows = len(rows)
        for ri, (cond_disp, values) in enumerate(rows):
            if ri == 0:
                prefix = rf"\multirow{{{n_rows}}}{{*}}{{{obj_disp}}} & {cond_disp}"
            else:
                prefix = rf" & {cond_disp}"
            lines.append(rf"{prefix} & {values} \\")
        if oi < n_objs - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, help="Output path for full_profiles.tex")
    ap.add_argument(
        "--results",
        default=str(Path(__file__).resolve().parent.parent / "results" / "exp1b"),
    )
    args = ap.parse_args()

    results_root = Path(args.results)
    all_tables = []
    for model_dir, model_disp, obj_disps, obj_dirs in MODELS:
        all_tables.append(build_table(results_root, model_dir, model_disp, obj_disps, obj_dirs))

    Path(args.output).write_text("\n\n".join(all_tables) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
