"""Exp 1D Full Pipeline: Multi-concept data preparation.

Downloads, processes, and splits datasets for 4 concepts:
  - Negation (jinaai/negation-dataset, MultiNLI)
  - Sentiment (SST-2, rotten_tomatoes)
  - Entailment (SNLI, MultiNLI)
  - Readability (WikiAuto simple/complex aligned pairs, ASSET)

Output: results/exp1d/full/data/{negation,sentiment,entailment,readability}/
  - concept_finding.json   (12K sentences + binary labels for LEACE fitting)
  - eval.json              (>=5K sentences + labels for evaluation)
  - minimal_pairs.json     (paired sentences for delta_C computation)
  - control_pairs.json     (non-concept-varying pairs)
  - transfer.json          (cross-domain sentences + labels)

Usage:
    MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    uv run python -m experiments.exp1d.prepare_data
    # Or prepare only a subset:
    uv run python -m experiments.exp1d.prepare_data --concept readability
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset

from src.utils.config import RESULTS_ROOT

logger = logging.getLogger(__name__)

FULL_DIR = RESULTS_ROOT / "exp1d" / "full"
DATA_DIR = FULL_DIR / "data"

CONCEPTS = ["negation", "sentiment", "entailment", "readability"]

# ---------------------------------------------------------------------------
# Regex patterns for concept detection
# ---------------------------------------------------------------------------

NEGATION_CUES = re.compile(
    r"\b(not|no|n't|never|neither|nor|nobody|nothing|nowhere|without|"
    r"lacks?|fail(?:s|ed)?|unable|unlikely|absence)\b",
    re.IGNORECASE,
)

# MultiNLI genre splits: concept-finding vs transfer (no leakage)
CF_GENRES = {"telephone", "government", "travel"}
TRANSFER_GENRES = {"fiction", "slate"}

# ---------------------------------------------------------------------------
# Sentiment swap dictionary for minimal pair construction
# ---------------------------------------------------------------------------

_SENTIMENT_SWAPS = {
    "great": "terrible", "good": "bad", "excellent": "awful",
    "wonderful": "horrible", "amazing": "dreadful", "fantastic": "dismal",
    "beautiful": "ugly", "brilliant": "foolish", "outstanding": "mediocre",
    "perfect": "flawed", "enjoyable": "miserable", "delightful": "unpleasant",
    "impressive": "pathetic", "superb": "inferior", "magnificent": "hideous",
    "charming": "repulsive", "entertaining": "boring", "engaging": "tedious",
    "compelling": "dull", "touching": "cold", "riveting": "tiresome",
    "stunning": "ghastly", "hilarious": "humorless",
    "witty": "witless", "clever": "stupid", "smart": "dumb",
    "fun": "painful", "exciting": "dreary", "fascinating": "uninteresting",
    "love": "hate", "loved": "hated", "loves": "hates",
    "enjoy": "despise", "enjoyed": "despised",
    "best": "worst", "better": "worse",
    "happy": "sad", "pleased": "disappointed", "satisfied": "frustrated",
    "warm": "cold", "fresh": "stale", "rich": "poor",
    "powerful": "feeble", "remarkable": "unremarkable",
    "strong": "weak", "fine": "awful",
}
_REVERSE_SWAPS = {v: k for k, v in _SENTIMENT_SWAPS.items()}
_ALL_SWAPS = {**_SENTIMENT_SWAPS, **_REVERSE_SWAPS}
_SENTIMENT_SWAP_RE = re.compile(
    r"\b(" + "|".join(
        re.escape(w) for w in sorted(_ALL_SWAPS.keys(), key=len, reverse=True)
    ) + r")\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Negation
# ---------------------------------------------------------------------------


def prepare_negation(mnli_cf: list[dict], mnli_transfer: list[dict]):
    """Prepare negation concept datasets from jinaai + MultiNLI."""
    out_dir = DATA_DIR / "negation"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading jinaai/negation-dataset...")
    ds = load_dataset("jinaai/negation-dataset")
    train = ds["train"]
    test = ds["test"]

    # --- Concept-finding: train[0:6000] -> 12K sentences ---
    cf_sentences, cf_labels = [], []
    n_cf = min(6000, len(train))
    for i in range(n_cf):
        cf_sentences.append(train[i]["entailment"])
        cf_labels.append(0)
        cf_sentences.append(train[i]["negative"])
        cf_labels.append(1)

    _save_json(out_dir / "concept_finding.json", {
        "sentences": cf_sentences, "labels": cf_labels,
    })
    logger.info(f"  Concept-finding: {len(cf_sentences)} sentences")

    # --- Eval: train[6000:] + test -> pairs (no overlap with CF) ---
    cf_set = set(cf_sentences)
    eval_pairs = []
    for i in range(n_cf, len(train)):
        ent, neg = train[i]["entailment"], train[i]["negative"]
        if ent not in cf_set and neg not in cf_set:
            eval_pairs.append({"affirmative": ent, "negated": neg})
    for i in range(len(test)):
        ent, neg = test[i]["entailment"], test[i]["negative"]
        if ent not in cf_set and neg not in cf_set:
            eval_pairs.append({"affirmative": ent, "negated": neg})

    eval_sentences, eval_labels = [], []
    for p in eval_pairs:
        eval_sentences.append(p["affirmative"])
        eval_labels.append(0)
        eval_sentences.append(p["negated"])
        eval_labels.append(1)

    _save_json(out_dir / "eval.json", {
        "sentences": eval_sentences, "labels": eval_labels,
    })

    # --- Minimal pairs (natural pairs from jinaai) ---
    _save_json(out_dir / "minimal_pairs.json", eval_pairs)
    logger.info(f"  Eval: {len(eval_sentences)} sentences, {len(eval_pairs)} minimal pairs")

    # --- Control pairs (consecutive affirmatives, no negation change) ---
    affs = [p["affirmative"] for p in eval_pairs]
    control_pairs = []
    for i in range(0, len(affs) - 1, 2):
        control_pairs.append({"sent_a": affs[i], "sent_b": affs[i + 1]})
    _save_json(out_dir / "control_pairs.json", control_pairs[:2000])
    logger.info(f"  Control pairs: {min(len(control_pairs), 2000)}")

    # --- Transfer: MultiNLI negation-filtered, different genre ---
    transfer_sents, transfer_labels = [], []
    for ex in mnli_transfer:
        for sent in [ex["premise"], ex["hypothesis"]]:
            if len(sent.strip()) < 20:
                continue
            has_neg = bool(NEGATION_CUES.search(sent))
            transfer_sents.append(sent)
            transfer_labels.append(int(has_neg))

    sents, labs = _balanced_sample(transfer_sents, transfer_labels, 2500)
    _save_json(out_dir / "transfer.json", {"sentences": sents, "labels": labs})
    logger.info(f"  Transfer: {len(sents)} sentences")


# ---------------------------------------------------------------------------
# Sentiment
# ---------------------------------------------------------------------------


def prepare_sentiment():
    """Prepare sentiment concept datasets from SST-2 + rotten_tomatoes."""
    out_dir = DATA_DIR / "sentiment"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading SST-2...")
    sst = load_dataset("glue", "sst2")
    train = sst["train"]

    # SST-2: label 0 = negative, 1 = positive
    all_sents = [ex["sentence"] for ex in train]
    all_labels = [ex["label"] for ex in train]

    # Shuffle deterministically
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(all_sents))
    all_sents = [all_sents[i] for i in idx]
    all_labels = [int(all_labels[i]) for i in idx]

    # --- Concept-finding: balanced 12K ---
    cf_sents, cf_labels = _balanced_sample(all_sents, all_labels, 6000)
    cf_set = set(cf_sents)
    _save_json(out_dir / "concept_finding.json", {
        "sentences": cf_sents, "labels": cf_labels,
    })
    logger.info(f"  Concept-finding: {len(cf_sents)} sentences")

    # --- Eval: non-overlapping balanced 10K ---
    rem_sents = [s for s in all_sents if s not in cf_set]
    rem_labels = [l for s, l in zip(all_sents, all_labels) if s not in cf_set]
    eval_sents, eval_labels = _balanced_sample(rem_sents, rem_labels, 5000)
    _save_json(out_dir / "eval.json", {
        "sentences": eval_sents, "labels": eval_labels,
    })
    logger.info(f"  Eval: {len(eval_sents)} sentences")

    # --- Minimal pairs: swap sentiment words ---
    minimal_pairs = _construct_sentiment_pairs(eval_sents, eval_labels, max_pairs=5000)
    _save_json(out_dir / "minimal_pairs.json", minimal_pairs)
    logger.info(f"  Minimal pairs: {len(minimal_pairs)}")

    # --- Control pairs: consecutive same-label sentences ---
    pos_sents = [s for s, l in zip(eval_sents, eval_labels) if l == 1]
    control_pairs = []
    for i in range(0, min(len(pos_sents) - 1, 4000), 2):
        control_pairs.append({"sent_a": pos_sents[i], "sent_b": pos_sents[i + 1]})
    _save_json(out_dir / "control_pairs.json", control_pairs[:2000])
    logger.info(f"  Control pairs: {min(len(control_pairs), 2000)}")

    # --- Transfer: rotten_tomatoes (different source) ---
    logger.info("Loading rotten_tomatoes for transfer...")
    try:
        rt = load_dataset("rotten_tomatoes")
        rt_sents = [ex["text"] for ex in rt["test"]] + [ex["text"] for ex in rt["validation"]]
        rt_labels = [ex["label"] for ex in rt["test"]] + [ex["label"] for ex in rt["validation"]]
        sents, labs = _balanced_sample(rt_sents, rt_labels, 2500)
    except Exception as e:
        logger.warning(f"Could not load rotten_tomatoes: {e}, using SST-2 validation")
        val = sst["validation"]
        sents = [ex["sentence"] for ex in val]
        labs = [ex["label"] for ex in val]
    _save_json(out_dir / "transfer.json", {"sentences": sents, "labels": labs})
    logger.info(f"  Transfer: {len(sents)} sentences")


def _construct_sentiment_pairs(
    sentences: list[str], labels: list[int], max_pairs: int = 5000,
) -> list[dict]:
    """Construct minimal pairs by swapping sentiment-bearing words.

    "The movie was great" -> "The movie was terrible"
    "A boring and dull film" -> "A exciting and dull film"

    Unlike numerical/causal regex-based concepts, sentiment word swaps
    genuinely change the semantic property because concept-finding labels
    come from human SST-2 annotations (not regex).
    """
    pairs = []

    for sent, lab in zip(sentences, labels):
        if len(pairs) >= max_pairs:
            break
        m = _SENTIMENT_SWAP_RE.search(sent)
        if not m:
            continue
        word = m.group()
        word_lower = word.lower()
        if word_lower not in _ALL_SWAPS:
            continue
        replacement = _ALL_SWAPS[word_lower]
        # Preserve capitalization
        if word[0].isupper():
            replacement = replacement[0].upper() + replacement[1:]
        flipped = sent[: m.start()] + replacement + sent[m.end() :]
        flipped = re.sub(r"\s+", " ", flipped).strip()
        if len(flipped) > 15 and flipped != sent:
            if lab == 1:  # positive -> flipped is negative
                pairs.append({"positive": sent, "negative": flipped})
            else:  # negative -> flipped is positive
                pairs.append({"positive": flipped, "negative": sent})

    return pairs


# ---------------------------------------------------------------------------
# Entailment
# ---------------------------------------------------------------------------


def prepare_entailment(mnli_transfer: list[dict]):
    """Prepare entailment concept datasets from SNLI + MultiNLI.

    Entailment is a sentence-pair concept: [CLS] representations of
    "premise. hypothesis" encode the relationship. We store concatenated
    strings so the existing pipeline processes them unchanged.

    Concept-finding labels: 0 = entailment, 1 = contradiction.
    Minimal pairs: same premise, entailment vs contradiction hypothesis.
    """
    out_dir = DATA_DIR / "entailment"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading SNLI...")
    snli = load_dataset("stanfordnlp/snli")
    train = snli["train"]
    snli["validation"]

    # Filter to entailment (0) and contradiction (2), skip neutral (1) and -1
    def _concat(premise: str, hypothesis: str) -> str:
        return f"{premise} {hypothesis}"

    # --- Build pool from train ---
    all_sents, all_labels = [], []
    premise_to_hyps: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: {"ent": [], "con": []}
    )
    seen: set[str] = set()

    for ex in train:
        if ex["label"] not in (0, 2):
            continue
        concat = _concat(ex["premise"], ex["hypothesis"])
        if concat in seen:
            continue
        seen.add(concat)
        binary_label = 0 if ex["label"] == 0 else 1  # 0=entailment, 1=contradiction
        all_sents.append(concat)
        all_labels.append(binary_label)
        if ex["label"] == 0:
            premise_to_hyps[ex["premise"]]["ent"].append(ex["hypothesis"])
        else:
            premise_to_hyps[ex["premise"]]["con"].append(ex["hypothesis"])

    logger.info(
        f"  SNLI train pool: {len(all_sents)} pairs "
        f"({sum(1 for l in all_labels if l == 0)} entailment, "
        f"{sum(1 for l in all_labels if l == 1)} contradiction)"
    )

    # Shuffle
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(all_sents))
    all_sents = [all_sents[i] for i in idx]
    all_labels = [int(all_labels[i]) for i in idx]

    # --- Concept-finding: balanced 12K ---
    cf_sents, cf_labels = _balanced_sample(all_sents, all_labels, 6000)
    cf_set = set(cf_sents)
    _save_json(out_dir / "concept_finding.json", {
        "sentences": cf_sents, "labels": cf_labels,
    })
    logger.info(f"  Concept-finding: {len(cf_sents)} sentences")

    # --- Eval: non-overlapping balanced 10K ---
    rem_sents = [s for s in all_sents if s not in cf_set]
    rem_labels = [l for s, l in zip(all_sents, all_labels) if s not in cf_set]
    eval_sents, eval_labels = _balanced_sample(rem_sents, rem_labels, 5000)
    _save_json(out_dir / "eval.json", {
        "sentences": eval_sents, "labels": eval_labels,
    })
    logger.info(f"  Eval: {len(eval_sents)} sentences")

    # --- Minimal pairs: same premise, entailment vs contradiction ---
    # Try Kaushik counterfactual SNLI first (truly minimal edits)
    minimal_pairs = _load_kaushik_snli()
    if not minimal_pairs:
        # Fall back to SNLI same-premise pairs (not truly minimal but correct)
        logger.info("  Kaushik SNLI not available, building pairs from same-premise SNLI")
        minimal_pairs = _construct_entailment_pairs(premise_to_hyps, max_pairs=5000)
    _save_json(out_dir / "minimal_pairs.json", minimal_pairs)
    logger.info(f"  Minimal pairs: {len(minimal_pairs)}")

    # --- Control pairs: consecutive same-label sentences ---
    ent_sents = [s for s, l in zip(eval_sents, eval_labels) if l == 0]
    control_pairs = []
    for i in range(0, min(len(ent_sents) - 1, 4000), 2):
        control_pairs.append({"sent_a": ent_sents[i], "sent_b": ent_sents[i + 1]})
    _save_json(out_dir / "control_pairs.json", control_pairs[:2000])
    logger.info(f"  Control pairs: {min(len(control_pairs), 2000)}")

    # --- Transfer: MultiNLI entailment/contradiction pairs (different domain) ---
    transfer_sents, transfer_labels = [], []
    for ex in mnli_transfer:
        if ex["label"] not in (0, 2):
            continue
        concat = _concat(ex["premise"], ex["hypothesis"])
        binary_label = 0 if ex["label"] == 0 else 1
        transfer_sents.append(concat)
        transfer_labels.append(binary_label)

    sents, labs = _balanced_sample(transfer_sents, transfer_labels, 2500)
    _save_json(out_dir / "transfer.json", {"sentences": sents, "labels": labs})
    logger.info(f"  Transfer: {len(sents)} sentences")


def _load_kaushik_snli() -> list[dict] | None:
    """Try to load Kaushik et al. counterfactual SNLI pairs."""
    dataset_names = [
        "tasksource/counterfactually-augmented-snli",
        "sagnikrayc/snli-cf-kaushik",
    ]
    for name in dataset_names:
        try:
            logger.info(f"  Trying {name}...")
            ds = load_dataset(name, split="train")
            pairs = []
            # Adapt to whatever columns the dataset has
            sample = ds[0]
            cols = set(sample.keys())

            if "sentence1" in cols and "sentence2" in cols and "gold_label" in cols:
                # Standard NLI format — group by premise
                by_premise: dict[str, dict[str, list[str]]] = defaultdict(
                    lambda: {"ent": [], "con": []}
                )
                for ex in ds:
                    label = ex.get("gold_label", ex.get("label", ""))
                    if label in ("entailment", 0):
                        by_premise[ex["sentence1"]]["ent"].append(ex["sentence2"])
                    elif label in ("contradiction", 2):
                        by_premise[ex["sentence1"]]["con"].append(ex["sentence2"])
                pairs = _construct_entailment_pairs(by_premise, max_pairs=5000)

            if pairs:
                logger.info(f"  Loaded {len(pairs)} pairs from {name}")
                return pairs
        except Exception as e:
            logger.info(f"  Could not load {name}: {e}")
    return None


def _construct_entailment_pairs(
    premise_to_hyps: dict[str, dict[str, list[str]]], max_pairs: int = 5000,
) -> list[dict]:
    """Construct minimal pairs from same-premise entailment/contradiction hypotheses."""
    pairs = []
    for premise, hyps in premise_to_hyps.items():
        if not hyps["ent"] or not hyps["con"]:
            continue
        for ent_h in hyps["ent"][:2]:  # limit per premise to diversify
            for con_h in hyps["con"][:2]:
                ent_full = f"{premise} {ent_h}"
                con_full = f"{premise} {con_h}"
                pairs.append({
                    "entailment_pair": ent_full,
                    "contradiction_pair": con_full,
                })
                if len(pairs) >= max_pairs:
                    return pairs
    return pairs


# ---------------------------------------------------------------------------
# Readability (complex Wikipedia vs Simple English Wikipedia)
# ---------------------------------------------------------------------------


def prepare_readability():
    """Prepare readability concept datasets from aligned complex/simple pairs.

    Labels: 0 = complex (regular Wikipedia), 1 = simple (Simple English Wikipedia).
    Minimal pairs come directly from the WikiAuto / ASSET alignment.
    """
    out_dir = DATA_DIR / "readability"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = _load_wiki_auto_pairs()
    if not pairs:
        pairs = _load_asset_pairs()
    if not pairs:
        raise RuntimeError(
            "Could not load any readability source dataset. "
            "Tried: GEM/wiki_auto_asset_turk, wiki_auto, facebook/asset."
        )

    # Deterministic shuffle
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(pairs))
    pairs = [pairs[i] for i in idx]

    # --- Concept-finding: first 6000 pairs → 12K sentences ---
    n_cf = min(6000, len(pairs))
    cf_sentences, cf_labels = [], []
    for i in range(n_cf):
        cf_sentences.append(pairs[i]["complex"])
        cf_labels.append(0)
        cf_sentences.append(pairs[i]["simple"])
        cf_labels.append(1)
    _save_json(out_dir / "concept_finding.json", {
        "sentences": cf_sentences, "labels": cf_labels,
    })
    logger.info(f"  Concept-finding: {len(cf_sentences)} sentences")

    # --- Eval: remaining pairs (non-overlapping) ---
    cf_set = set(cf_sentences)
    eval_pairs = [
        p for p in pairs[n_cf:]
        if p["complex"] not in cf_set and p["simple"] not in cf_set
    ][:5000]

    eval_sentences, eval_labels = [], []
    for p in eval_pairs:
        eval_sentences.append(p["complex"])
        eval_labels.append(0)
        eval_sentences.append(p["simple"])
        eval_labels.append(1)
    _save_json(out_dir / "eval.json", {
        "sentences": eval_sentences, "labels": eval_labels,
    })
    logger.info(f"  Eval: {len(eval_sentences)} sentences")

    # --- Minimal pairs: directly from the alignment ---
    _save_json(out_dir / "minimal_pairs.json", eval_pairs)
    logger.info(f"  Minimal pairs: {len(eval_pairs)}")

    # --- Control pairs: consecutive complex sentences (same label) ---
    complex_sents = [p["complex"] for p in eval_pairs]
    control_pairs = []
    for i in range(0, len(complex_sents) - 1, 2):
        control_pairs.append({"sent_a": complex_sents[i], "sent_b": complex_sents[i + 1]})
    _save_json(out_dir / "control_pairs.json", control_pairs[:2000])
    logger.info(f"  Control pairs: {min(len(control_pairs), 2000)}")

    # --- Transfer: ASSET or Newsela if available; fall back to second-half WikiAuto ---
    transfer_data = _load_asset_transfer()
    if not transfer_data:
        # Fallback: use later pairs as "transfer" (weaker signal but never empty)
        tail = pairs[n_cf + len(eval_pairs):]
        tf_sents, tf_labels = [], []
        for p in tail[:1250]:
            tf_sents.append(p["complex"])
            tf_labels.append(0)
            tf_sents.append(p["simple"])
            tf_labels.append(1)
        transfer_data = {"sentences": tf_sents, "labels": tf_labels}
    _save_json(out_dir / "transfer.json", transfer_data)
    logger.info(f"  Transfer: {len(transfer_data['sentences'])} sentences")


def _load_wiki_auto_pairs() -> list[dict]:
    """Try multiple WikiAuto dataset sources, returning aligned complex/simple pairs."""
    attempts = [
        ("GEM/wiki_auto_asset_turk", "wiki_auto_part_1_part_2", "train"),
        ("GEM/wiki_auto_asset_turk", None, "train"),
        ("wiki_auto", "auto", "train"),
        ("wiki_auto", "manual", "train"),
    ]
    for name, config, split in attempts:
        try:
            logger.info(f"  Trying {name} / {config}...")
            ds = (
                load_dataset(name, config, split=split)
                if config is not None
                else load_dataset(name, split=split)
            )
            pairs = _extract_pairs_from_dataset(ds, max_pairs=15000)
            if pairs:
                logger.info(f"  Loaded {len(pairs)} pairs from {name}")
                return pairs
        except Exception as e:
            logger.info(f"  Could not load {name} ({config}): {type(e).__name__}: {str(e)[:120]}")
    return []


def _extract_pairs_from_dataset(ds, max_pairs: int = 15000) -> list[dict]:
    """Extract complex/simple pairs from a WikiAuto-style dataset, handling column variation."""
    if len(ds) == 0:
        return []
    sample = ds[0]
    cols = set(sample.keys())

    # Try known column schemas, in order of preference
    if "normal_sentence" in cols and "simple_sentence" in cols:
        complex_key, simple_key = "normal_sentence", "simple_sentence"
    elif "normal" in cols and "simple" in cols:
        complex_key, simple_key = "normal", "simple"
    elif "source" in cols and "target" in cols:
        complex_key, simple_key = "source", "target"
    elif "original" in cols and "simplifications" in cols:
        # ASSET-style: one original, list of simplifications
        pairs = []
        for ex in ds:
            simps = ex["simplifications"]
            if isinstance(simps, list) and simps:
                for simp in simps[:2]:
                    if len(ex["original"].strip()) > 30 and len(simp.strip()) > 20:
                        pairs.append({"complex": ex["original"].strip(),
                                      "simple": simp.strip()})
                if len(pairs) >= max_pairs:
                    break
        return pairs
    else:
        return []

    pairs = []
    for ex in ds:
        c = ex[complex_key]
        s = ex[simple_key]
        if not isinstance(c, str) or not isinstance(s, str):
            continue
        c, s = c.strip(), s.strip()
        if len(c) < 30 or len(s) < 20 or c == s:
            continue
        pairs.append({"complex": c, "simple": s})
        if len(pairs) >= max_pairs:
            break
    return pairs


def _load_asset_pairs() -> list[dict]:
    """Fall back to the ASSET dataset (smaller but curated)."""
    try:
        ds = load_dataset("facebook/asset", "simplification", split="validation")
        return _extract_pairs_from_dataset(ds, max_pairs=15000)
    except Exception as e:
        logger.warning(f"Could not load ASSET validation: {e}")
        return []


def _load_asset_transfer() -> dict:
    """Load ASSET test set for cross-domain transfer eval."""
    try:
        ds = load_dataset("facebook/asset", "simplification", split="test")
        sentences, labels = [], []
        for ex in ds:
            orig = ex.get("original", "").strip()
            simps = ex.get("simplifications", []) or []
            if len(orig) < 30 or not simps:
                continue
            sentences.append(orig)
            labels.append(0)
            if isinstance(simps[0], str) and len(simps[0].strip()) > 20:
                sentences.append(simps[0].strip())
                labels.append(1)
        return {"sentences": sentences[:2500], "labels": labels[:2500]}
    except Exception as e:
        logger.warning(f"Could not load ASSET transfer: {e}")
        return {}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _balanced_sample(
    sentences: list[str], labels: list[int], max_per_class: int,
) -> tuple[list[str], list[int]]:
    """Sample balanced dataset with at most max_per_class per binary class."""
    pos = [(s, l) for s, l in zip(sentences, labels) if l == 1]
    neg = [(s, l) for s, l in zip(sentences, labels) if l == 0]
    n = min(len(pos), len(neg), max_per_class)
    if n == 0:
        logger.warning("Empty balanced sample (pos=%d, neg=%d)", len(pos), len(neg))
        return [], []
    combined = pos[:n] + neg[:n]
    rng = np.random.RandomState(42)
    indices = rng.permutation(len(combined))
    result = [combined[i] for i in indices]
    return [r[0] for r in result], [r[1] for r in result]


def _save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _load_json(path: Path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Spot-check
# ---------------------------------------------------------------------------


def spot_check():
    """Print 10 random examples per concept per dataset for manual review."""
    rng = np.random.RandomState(123)
    for concept in CONCEPTS:
        concept_dir = DATA_DIR / concept
        if not concept_dir.exists():
            continue
        print(f"\n{'=' * 60}")
        print(f"CONCEPT: {concept}")
        print(f"{'=' * 60}")

        for fname in ["concept_finding.json", "eval.json", "transfer.json"]:
            fpath = concept_dir / fname
            if not fpath.exists():
                continue
            data = _load_json(fpath)
            sents = data["sentences"]
            labs = data["labels"]
            n = len(sents)
            print(f"\n--- {fname} ({n} sentences, {sum(labs)} positive) ---")
            sample_idx = rng.choice(n, min(10, n), replace=False)
            for idx in sorted(sample_idx):
                print(f"  [{labs[idx]}] {sents[idx][:120]}")

        mp_path = concept_dir / "minimal_pairs.json"
        if mp_path.exists():
            pairs = _load_json(mp_path)
            print(f"\n--- minimal_pairs.json ({len(pairs)} pairs) ---")
            sample_idx = rng.choice(len(pairs), min(5, len(pairs)), replace=False)
            for idx in sorted(sample_idx):
                p = pairs[idx]
                keys = list(p.keys())
                print(f"  A: {p[keys[0]][:100]}")
                print(f"  B: {p[keys[1]][:100]}")
                print()


# ---------------------------------------------------------------------------
# Leakage check
# ---------------------------------------------------------------------------


def check_leakage():
    """Verify no sentence overlap between concept-finding and eval/transfer."""
    for concept in CONCEPTS:
        concept_dir = DATA_DIR / concept
        if not concept_dir.exists():
            continue

        cf = set(_load_json(concept_dir / "concept_finding.json")["sentences"])

        for fname in ["eval.json", "transfer.json"]:
            fpath = concept_dir / fname
            if not fpath.exists():
                continue
            other = set(_load_json(fpath)["sentences"])
            overlap = cf & other
            status = "PASS" if len(overlap) == 0 else f"FAIL ({len(overlap)} leaked)"
            print(f"  [{status}] {concept}: concept_finding vs {fname}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Exp 1D: Multi-concept data preparation")
    parser.add_argument(
        "--step", default="all",
        choices=["all", "prepare", "check", "spot"],
        help="Which step to run",
    )
    parser.add_argument(
        "--concept", default="all",
        choices=["all", *CONCEPTS],
        help="Which concept to prepare (default: all). Use to add a new concept "
             "without redoing the existing ones.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.step in ("all", "prepare"):
        targets = CONCEPTS if args.concept == "all" else [args.concept]

        # MultiNLI is needed only for negation/entailment; skip if neither is targeted
        mnli_cf = mnli_transfer = None
        if "negation" in targets or "entailment" in targets:
            logger.info("Loading MultiNLI...")
            mnli = load_dataset("multi_nli", split="train")
            mnli_cf = [ex for ex in mnli if ex["genre"] in CF_GENRES]
            mnli_transfer = [ex for ex in mnli if ex["genre"] in TRANSFER_GENRES]
            logger.info(
                f"MultiNLI: {len(mnli_cf)} CF-genre, {len(mnli_transfer)} transfer-genre"
            )

        if "negation" in targets:
            prepare_negation(mnli_cf, mnli_transfer)
        if "sentiment" in targets:
            prepare_sentiment()
        if "entailment" in targets:
            prepare_entailment(mnli_transfer)
        if "readability" in targets:
            prepare_readability()

        logger.info(f"Datasets prepared: {targets}")

    if args.step in ("all", "check"):
        print("\n--- Leakage Check ---")
        check_leakage()

    if args.step in ("all", "spot"):
        spot_check()


if __name__ == "__main__":
    main()
