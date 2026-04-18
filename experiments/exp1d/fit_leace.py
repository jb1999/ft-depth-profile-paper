"""Exp 1D Full Pipeline: LEACE fitting for 3 concepts x 12 layers.

Fits LEACE erasers for negation, sentiment, and entailment concepts at all
12 transformer layers of bert-base. Saves erasers with probe accuracy
before/after as sanity checks.

Output: results/exp1d/full/erasers/{concept}_layer{0..11}.pt
        results/exp1d/full/erasers/probe_accuracy.json

Usage:
    MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    uv run python -m experiments.exp1d.fit_leace --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging

import torch
from concept_erasure import LeaceFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from tqdm import tqdm

from src.models.loader import load_model
from src.utils.config import RESULTS_ROOT

logger = logging.getLogger(__name__)

FULL_DIR = RESULTS_ROOT / "exp1d" / "full"
DATA_DIR = FULL_DIR / "data"
ERASER_DIR = FULL_DIR / "erasers"

CONCEPTS = ["negation", "sentiment", "entailment", "readability"]
ALL_LAYERS = list(range(12))


# ---------------------------------------------------------------------------
# Hidden state extraction (reused from pilot)
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_hidden_states(
    bundle, sentences: list[str], layers: list[int], batch_size: int = 64,
) -> dict[int, torch.Tensor]:
    """Extract CLS hidden states at specified layers.

    Returns dict: layer_idx -> [n_sentences, hidden_dim].
    """
    model = bundle.model
    tokenizer = bundle.tokenizer
    device = bundle.device

    base = model
    for attr in ("bert", "roberta", "transformer", "esm"):
        if hasattr(model, attr):
            base = getattr(model, attr)
            break

    all_states = {L: [] for L in layers}

    for start in tqdm(range(0, len(sentences), batch_size), desc="Extracting"):
        batch_sents = sentences[start: start + batch_size]
        inputs = tokenizer(
            batch_sents, return_tensors="pt", padding=True,
            truncation=True, max_length=128,
        ).to(device)

        out = base(**inputs, output_hidden_states=True)
        for L in layers:
            cls = out.hidden_states[L + 1][:, 0, :].cpu()
            all_states[L].append(cls)

    return {L: torch.cat(all_states[L], dim=0) for L in layers}


# ---------------------------------------------------------------------------
# Probe accuracy
# ---------------------------------------------------------------------------


def _probe_accuracy(X: torch.Tensor, y: torch.Tensor) -> float:
    """Quick logistic regression probe accuracy (80/20 split)."""
    X_np = X.numpy()
    y_np = y.numpy()
    n = len(y_np)
    split = int(0.8 * n)
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(X_np[:split], y_np[:split])
    preds = clf.predict(X_np[split:])
    return float(accuracy_score(y_np[split:], preds))


# ---------------------------------------------------------------------------
# LEACE fitting
# ---------------------------------------------------------------------------


def fit_all(
    device: str = "cuda",
    layers: list[int] | None = None,
    concepts: list[str] | None = None,
):
    """Fit LEACE erasers for selected concepts at selected layers."""
    ERASER_DIR.mkdir(parents=True, exist_ok=True)

    target_layers = layers if layers is not None else ALL_LAYERS
    target_concepts = concepts if concepts is not None else CONCEPTS

    bundle = load_model("bert-base", device=device, for_training=False)

    probe_results = {}

    for concept in target_concepts:
        data_path = DATA_DIR / concept / "concept_finding.json"
        if not data_path.exists():
            logger.error(f"Missing data for {concept}: {data_path}")
            continue

        with open(data_path) as f:
            data = json.load(f)

        sentences = data["sentences"]
        labels = torch.tensor(data["labels"])
        logger.info(f"Fitting LEACE for {concept} on {len(sentences)} sentences...")

        # Extract hidden states at target layers
        states = extract_hidden_states(bundle, sentences, target_layers)

        concept_probes = {}
        flags = []

        for L in target_layers:
            X = states[L]
            fitter = LeaceFitter.fit(X, labels)
            eraser = fitter.eraser
            rank = eraser.proj_left.shape[1]

            # Probe accuracy before/after erasure
            acc_before = _probe_accuracy(X, labels)
            X_erased = eraser(X)
            acc_after = _probe_accuracy(X_erased, labels)

            logger.info(
                f"  {concept} layer {L:2d}: rank={rank}, "
                f"probe before={acc_before:.3f}, after={acc_after:.3f}"
            )

            # Sanity check flags
            if acc_before < 0.80:
                flags.append(f"WARNING: {concept} L{L} probe_before={acc_before:.3f} < 0.80")
            if acc_after > 0.55:
                flags.append(f"WARNING: {concept} L{L} probe_after={acc_after:.3f} > 0.55")

            # Save eraser checkpoint
            torch.save({
                "proj_left": eraser.proj_left,
                "proj_right": eraser.proj_right,
                "bias": eraser.bias,
                "rank": rank,
                "probe_before": acc_before,
                "probe_after": acc_after,
                "concept": concept,
                "layer": L,
            }, ERASER_DIR / f"{concept}_layer{L}.pt")

            concept_probes[f"layer_{L}"] = {
                "rank": rank,
                "probe_before": acc_before,
                "probe_after": acc_after,
            }

        probe_results[concept] = concept_probes

        if flags:
            logger.warning("Sanity check flags for %s:", concept)
            for f in flags:
                logger.warning("  %s", f)

    # Save probe results summary
    summary_path = ERASER_DIR / "probe_accuracy.json"
    with open(summary_path, "w") as f:
        json.dump(probe_results, f, indent=2)
    logger.info(f"Saved probe accuracy summary to {summary_path}")

    del bundle
    torch.cuda.empty_cache()
    logger.info("LEACE fitting complete for all concepts.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_layers(spec: str) -> list[int] | None:
    """Parse '--layers' spec: 'all' or a comma-separated list (e.g. '5' or '0,5,11')."""
    if spec == "all":
        return None
    return [int(x) for x in spec.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description="Exp 1D: LEACE fitting")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--layers", default="all",
        help="Layers to fit: 'all' (default) or comma-separated list (e.g. '5' or '0,5,11')",
    )
    parser.add_argument(
        "--concepts", default="all",
        help="Concepts to fit: 'all' (default) or comma-separated list (e.g. 'readability')",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    layers = _parse_layers(args.layers)
    concepts = None if args.concepts == "all" else [c.strip() for c in args.concepts.split(",")]
    fit_all(device=args.device, layers=layers, concepts=concepts)


if __name__ == "__main__":
    main()
