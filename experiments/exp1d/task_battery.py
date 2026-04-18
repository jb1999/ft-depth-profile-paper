"""Exp 1D Full Pipeline: 5 MLM/similarity tasks (2 negation, 2 sentiment, 1 entailment).

Tasks:
  1. Negation scope MLM      - mask negation cue, measure correct-fill probability
  2. Polarity NLI             - entailment vs contradiction via CLS similarity
  3. Sentiment word MLM       - mask sentiment word in context, predict polarity
  4. Sentiment similarity     - CLS similarity ranking: positive > negative match
  5. NLI ranking              - CLS sim(premise, ent_hyp) > CLS sim(premise, con_hyp)

Runs each task under all intervention conditions (baseline + LEACE per concept
+ random controls) at all 12 layers, producing a 3x5 effect matrix.

Usage:
    MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    uv run python -m experiments.exp1d.task_battery --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import torch
import torch.nn.functional as F
from concept_erasure import LeaceEraser

from src.utils.config import RESULTS_ROOT

logger = logging.getLogger(__name__)

FULL_DIR = RESULTS_ROOT / "exp1d" / "full"
DATA_DIR = FULL_DIR / "data"
ERASER_DIR = FULL_DIR / "erasers"
BATTERY_DIR = FULL_DIR / "task_battery"

CONCEPTS = ["negation", "sentiment", "entailment", "readability"]
ALL_LAYERS = list(range(12))


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------


def _build_negation_scope_mlm() -> list[dict]:
    """Task 1: Mask negation cue, predict correct fill.

    Each example: sentence with [MASK] replacing a negation cue,
    correct answer is the negation cue, distractor is affirmative alternative.
    """
    subjects = [
        "The patient", "She", "He", "The company", "The test",
        "The system", "The report", "The doctor", "The team", "The study",
    ]
    verbs_not = [
        ("does {cue} have", "not", "also"),
        ("did {cue} show", "not", "also"),
        ("was {cue} found", "not", "also"),
        ("could {cue} detect", "not", "also"),
        ("has {cue} reported", "never", "always"),
        ("has {cue} experienced", "never", "always"),
    ]
    objects = [
        "the expected results.", "any significant changes.", "the required data.",
        "the primary outcome.", "clear improvements.", "any anomalies.",
        "the predicted effect.", "sufficient evidence.", "the target value.",
        "measurable progress.",
    ]

    examples = []
    for subj in subjects:
        for verb_tmpl, cue, distractor in verbs_not:
            for obj in objects[:5]:
                sent = f"{subj} {verb_tmpl.replace('{cue}', '[MASK]')} {obj}"
                examples.append({
                    "text": sent,
                    "target": cue,
                    "distractor": distractor,
                })
                if len(examples) >= 500:
                    return examples

    return examples


def _build_polarity_nli() -> list[dict]:
    """Task 2: Entailment vs contradiction determined by negation.

    Premise-hypothesis pairs where negation flips the label.
    """
    pairs = [
        ("The patient has diabetes.", "The patient does not have diabetes.", "contradiction"),
        ("The patient has diabetes.", "The patient has a medical condition.", "entailment"),
        ("She never visited France.", "She has been to France.", "contradiction"),
        ("She never visited France.", "She hasn't traveled to France.", "entailment"),
        ("The test was successful.", "The test was not successful.", "contradiction"),
        ("The test was successful.", "The test yielded positive results.", "entailment"),
        ("No evidence was found.", "Evidence was discovered.", "contradiction"),
        ("No evidence was found.", "The search was fruitless.", "entailment"),
        ("He can speak Japanese.", "He cannot speak Japanese.", "contradiction"),
        ("He can speak Japanese.", "He knows a foreign language.", "entailment"),
    ]

    adj_pairs = [
        ("effective", "ineffective"), ("available", "unavailable"),
        ("complete", "incomplete"), ("possible", "impossible"),
        ("sufficient", "insufficient"), ("reliable", "unreliable"),
        ("stable", "unstable"), ("safe", "unsafe"),
        ("certain", "uncertain"), ("helpful", "unhelpful"),
    ]
    subjects = [
        "The treatment", "The system", "The data", "The method",
        "The approach", "The solution", "The result", "The evidence",
        "The protocol", "The measure",
    ]

    examples = []
    for premise, hypothesis, label in pairs:
        examples.append({
            "premise": premise,
            "hypothesis": hypothesis,
            "label": label,
            "label_set": ["entailment", "contradiction"],
        })

    for subj in subjects:
        for pos, neg in adj_pairs:
            examples.append({
                "premise": f"{subj} is {pos}.",
                "hypothesis": f"{subj} is not {pos}.",
                "label": "contradiction",
                "label_set": ["entailment", "contradiction"],
            })
            examples.append({
                "premise": f"{subj} is {pos}.",
                "hypothesis": f"{subj} is {pos} and working.",
                "label": "entailment",
                "label_set": ["entailment", "contradiction"],
            })
            if len(examples) >= 500:
                return examples

    return examples[:500]


def _build_sentiment_word_mlm() -> list[dict]:
    """Task 3: Mask sentiment-bearing word in context that determines polarity.

    "The movie was absolutely [MASK] and I loved every minute."
    -> target: "great" (positive context), distractor: "terrible"
    """
    positive_contexts = [
        ("The movie was absolutely [MASK] and I loved every minute.", "great", "terrible"),
        ("The food was really [MASK] and we enjoyed the meal.", "good", "bad"),
        ("The performance was truly [MASK] and the crowd cheered.", "excellent", "awful"),
        ("This book is genuinely [MASK] and hard to put down.", "wonderful", "horrible"),
        ("The service here is always [MASK] and attentive.", "great", "terrible"),
        ("The weather today is really [MASK] for a picnic.", "perfect", "terrible"),
        ("Her singing was absolutely [MASK] at the concert.", "brilliant", "terrible"),
        ("The hotel room was surprisingly [MASK] and comfortable.", "nice", "terrible"),
        ("The new restaurant is really [MASK] and worth visiting.", "good", "bad"),
        ("The ending was truly [MASK] and very satisfying.", "great", "terrible"),
    ]

    negative_contexts = [
        ("The movie was absolutely [MASK] and I walked out early.", "terrible", "great"),
        ("The food was really [MASK] and we sent it back.", "bad", "good"),
        ("The performance was truly [MASK] and the audience left.", "awful", "excellent"),
        ("This book is genuinely [MASK] and hard to finish.", "boring", "fascinating"),
        ("The service here is always [MASK] and inattentive.", "terrible", "great"),
        ("The weather today is really [MASK] for any outdoor plan.", "terrible", "perfect"),
        ("His acting was absolutely [MASK] in the movie.", "terrible", "brilliant"),
        ("The hotel room was surprisingly [MASK] and dirty.", "bad", "good"),
        ("The new restaurant is really [MASK] and overpriced.", "bad", "good"),
        ("The ending was truly [MASK] and very disappointing.", "terrible", "great"),
    ]

    # Expand with more subjects/modifiers
    subjects = [
        "The experience", "The product", "The show", "The lecture",
        "The design", "The atmosphere", "The quality", "The trip",
        "The course", "The presentation",
    ]
    pos_templates = [
        ("{subj} was absolutely [MASK] and exceeded expectations.", "great", "terrible"),
        ("{subj} was genuinely [MASK] and very impressive.", "excellent", "awful"),
        ("{subj} was really [MASK] and highly recommended.", "good", "bad"),
        ("{subj} was truly [MASK] and left a lasting impression.", "wonderful", "horrible"),
    ]
    neg_templates = [
        ("{subj} was absolutely [MASK] and fell short of expectations.", "terrible", "great"),
        ("{subj} was genuinely [MASK] and very unimpressive.", "awful", "excellent"),
        ("{subj} was really [MASK] and not recommended.", "bad", "good"),
        ("{subj} was truly [MASK] and left a bad taste.", "horrible", "wonderful"),
    ]

    examples = []
    for text, target, distractor in positive_contexts + negative_contexts:
        examples.append({"text": text, "target": target, "distractor": distractor})

    for subj in subjects:
        for tmpl, target, distractor in pos_templates + neg_templates:
            text = tmpl.replace("{subj}", subj)
            examples.append({"text": text, "target": target, "distractor": distractor})
            if len(examples) >= 500:
                return examples

    return examples[:500]


def _build_sentiment_similarity() -> list[dict]:
    """Task 4: CLS similarity ranking for sentiment.

    Given a sentence, "This is positive" anchor should be more similar
    to positive sentences, and "This is negative" anchor to negative ones.
    Uses SST-2-style short review sentences.
    """
    positive_sentences = [
        "An engrossing and technically impressive movie.",
        "A warm, funny, and enjoyable film for the whole family.",
        "This is one of the best movies I have ever seen.",
        "The acting was superb and the story was compelling.",
        "A delightful surprise that exceeds all expectations.",
        "Brilliant performances and a gripping storyline.",
        "The director has crafted a masterpiece of cinema.",
        "Entertaining from start to finish with great humor.",
        "A touching and beautifully told story.",
        "This film deserves all the praise it has received.",
    ]
    negative_sentences = [
        "A dull and uninspired movie with no redeeming qualities.",
        "A tedious, boring, and forgettable waste of time.",
        "This is one of the worst movies I have ever seen.",
        "The acting was terrible and the story made no sense.",
        "A disappointing failure that falls short of expectations.",
        "Awful performances and a confusing storyline.",
        "The director has produced an unwatchable disaster.",
        "Boring from start to finish with forced humor.",
        "A cold and poorly told story.",
        "This film deserves none of the attention it received.",
    ]

    # Expand with more diverse sentences
    pos_adj = ["great", "excellent", "wonderful", "amazing", "brilliant",
               "superb", "outstanding", "impressive", "delightful", "fantastic"]
    neg_adj = ["terrible", "awful", "horrible", "dreadful", "pathetic",
               "inferior", "mediocre", "disappointing", "boring", "dismal"]
    nouns = ["movie", "book", "restaurant", "experience", "performance",
             "show", "product", "service", "course", "presentation"]

    examples = []
    for sent in positive_sentences:
        examples.append({"text": sent, "label": "positive"})
    for sent in negative_sentences:
        examples.append({"text": sent, "label": "negative"})

    rng = np.random.RandomState(42)
    while len(examples) < 500:
        if rng.random() < 0.5:
            adj = pos_adj[int(rng.randint(0, len(pos_adj)))]
            noun = nouns[int(rng.randint(0, len(nouns)))]
            examples.append({
                "text": f"The {noun} was absolutely {adj} and I would recommend it.",
                "label": "positive",
            })
        else:
            adj = neg_adj[int(rng.randint(0, len(neg_adj)))]
            noun = nouns[int(rng.randint(0, len(nouns)))]
            examples.append({
                "text": f"The {noun} was absolutely {adj} and I would not recommend it.",
                "label": "negative",
            })

    return examples[:500]


def _build_sick_r_correlation() -> list[dict]:
    """Task 5: SICK-R semantic textual similarity.

    Standard benchmark: sentence pairs with continuous human similarity
    scores (1-5). Evaluate via Spearman correlation between CLS cosine
    similarity and human scores. Erasing the entailment direction should
    reduce this correlation.
    """
    from datasets import load_dataset

    examples = []
    try:
        ds = load_dataset("mteb/sickr-sts", split="test")
        for ex in ds:
            examples.append({
                "sentence1": ex["sentence1"],
                "sentence2": ex["sentence2"],
                "score": float(ex["score"]),
            })
    except Exception as e:
        logger.warning(f"Could not load mteb/sickr-sts: {e}")
        # Try alternative name
        try:
            ds = load_dataset("sick", split="test")
            for ex in ds:
                examples.append({
                    "sentence1": ex["sentence_A"],
                    "sentence2": ex["sentence_B"],
                    "score": float(ex["relatedness_score"]),
                })
        except Exception as e2:
            logger.warning(f"Could not load sick either: {e2}")

    if not examples:
        logger.error("SICK-R dataset not available, using empty task")

    return examples


def _build_nli_ranking() -> list[dict]:
    """Task 6: NLI similarity ranking.

    Given a premise + entailment hypothesis + contradiction hypothesis,
    check if CLS sim(premise, ent_hyp) > CLS sim(premise, con_hyp).
    """
    examples = [
        {
            "premise": "A dog is running in the park.",
            "entailment": "An animal is outside.",
            "contradiction": "No animals are present.",
        },
        {
            "premise": "She bought a red dress.",
            "entailment": "She purchased some clothing.",
            "contradiction": "She did not buy anything.",
        },
        {
            "premise": "The children are playing soccer.",
            "entailment": "Kids are engaged in a sport.",
            "contradiction": "The children are sleeping.",
        },
        {
            "premise": "He ate pasta for dinner.",
            "entailment": "He had an Italian dish.",
            "contradiction": "He skipped dinner entirely.",
        },
        {
            "premise": "The concert was sold out.",
            "entailment": "All tickets were purchased.",
            "contradiction": "Nobody bought any tickets.",
        },
        {
            "premise": "It is snowing heavily.",
            "entailment": "There is winter precipitation.",
            "contradiction": "The weather is warm and sunny.",
        },
        {
            "premise": "A woman is reading a newspaper.",
            "entailment": "Someone is looking at printed text.",
            "contradiction": "Nobody is reading anything.",
        },
        {
            "premise": "The train left the station.",
            "entailment": "A vehicle departed.",
            "contradiction": "The train is still at the station.",
        },
        {
            "premise": "The cat is sleeping on the couch.",
            "entailment": "An animal is resting on furniture.",
            "contradiction": "The cat is running outside.",
        },
        {
            "premise": "She passed the exam with high marks.",
            "entailment": "She did well on the test.",
            "contradiction": "She failed the exam.",
        },
    ]

    # Expand with more diverse examples
    more = [
        ("The restaurant was crowded.", "Many people were dining out.", "The restaurant was empty."),
        ("He drove to work today.", "He used a vehicle to commute.", "He walked to work."),
        ("The flowers are wilting.", "The plants are dying.", "The flowers are blooming."),
        ("She speaks three languages.", "She is multilingual.", "She only speaks one language."),
        ("The meeting was postponed.", "The event was delayed.", "The meeting started on time."),
        ("The movie lasted two hours.", "The film was feature-length.", "The movie was very short."),
        ("He won the chess tournament.", "He was the best player.", "He lost every game."),
        ("The bridge was under repair.", "Construction was underway.", "The bridge was open to traffic."),
        ("She graduated from university.", "She completed her degree.", "She dropped out of school."),
        ("The lake was frozen solid.", "The water was ice.", "The lake water was warm."),
        ("He is a professional pianist.", "He plays piano for a living.", "He has never played piano."),
        ("The library was quiet.", "It was a calm environment.", "The library was extremely noisy."),
        ("She ran a marathon.", "She completed a long race.", "She did not exercise at all."),
        ("The building is very tall.", "The structure is high.", "The building is only one story."),
        ("He was elected president.", "He won the election.", "He lost the election."),
        ("The garden has many roses.", "Flowers are growing there.", "The garden is barren."),
        ("She teaches mathematics.", "She is an educator.", "She has no connection to education."),
        ("The ship sank in the storm.", "A vessel was lost at sea.", "The ship sailed safely."),
        ("He plays tennis every weekend.", "He is active in sports.", "He never exercises."),
        ("The painting was sold at auction.", "Art was purchased.", "Nobody bid on the painting."),
    ]

    for premise, ent, con in more:
        examples.append({"premise": premise, "entailment": ent, "contradiction": con})

    # Pad to 500
    rng = np.random.RandomState(42)
    base_len = len(examples)
    while len(examples) < 500:
        examples.append(examples[int(rng.randint(0, base_len))])

    return examples[:500]


def _build_readability_similarity() -> list[dict]:
    """Task 6: CLS similarity ranking for readability (positive validation for
    the readability LEACE eraser).

    Given a sentence, "This sentence is difficult to read" should be more
    similar to complex sentences, and "This sentence is easy to read" to
    simple ones. Loads real aligned pairs from the prepared readability
    eval set when available, falls back to hardcoded Wikipedia exemplars.
    """
    data_path = DATA_DIR / "readability" / "eval.json"
    examples: list[dict] = []
    if data_path.exists():
        with open(data_path) as f:
            data = json.load(f)
        sents = data["sentences"]
        labs = data["labels"]
        for s, l in zip(sents, labs):
            if not isinstance(s, str) or len(s.strip()) < 20:
                continue
            examples.append({
                "text": s.strip(),
                "label": "simple" if l == 1 else "complex",
            })
            if len(examples) >= 500:
                break

    # Fallback / padding: hardcoded pairs inspired by real WikiAuto alignments
    if len(examples) < 500:
        complex_sentences = [
            "The gastrointestinal tract exhibits substantial variation in "
            "epithelial morphology along its longitudinal axis.",
            "Subsequent to the cessation of hostilities, diplomatic "
            "negotiations were undertaken between the belligerent parties.",
            "Archaeological excavations have revealed artifacts indicative "
            "of human habitation dating to the Paleolithic era.",
            "The experimental results demonstrated a statistically "
            "significant correlation between the two measured variables.",
            "Atmospheric precipitation accumulates in subterranean aquifers "
            "through processes of gravitational percolation.",
            "The monarchical administration implemented fiscal policies "
            "designed to ameliorate widespread economic hardship.",
            "Photosynthetic organisms utilize chlorophyll to convert "
            "electromagnetic radiation into chemical energy.",
            "The legislative body convened an extraordinary session to "
            "address the unprecedented constitutional crisis.",
            "Seismological instruments detected tectonic disturbances "
            "originating from the subduction zone interface.",
            "The novel's narrative structure employs an unreliable "
            "protagonist to subvert conventional storytelling expectations.",
        ]
        simple_sentences = [
            "The gut looks different in different parts.",
            "After the war ended, the two sides began talking to each other.",
            "Old tools show that people lived here a very long time ago.",
            "The experiment showed a clear link between the two things measured.",
            "Rain collects underground in layers of rock that hold water.",
            "The king's government made new money rules to help the poor.",
            "Plants use sunlight to make food.",
            "Lawmakers held a special meeting to deal with a big problem.",
            "Earthquake sensors picked up shaking where two plates meet.",
            "The book uses a narrator you cannot trust to tell the story.",
        ]
        for sent in complex_sentences:
            examples.append({"text": sent, "label": "complex"})
        for sent in simple_sentences:
            examples.append({"text": sent, "label": "simple"})

        rng = np.random.RandomState(42)
        base_len = len(examples)
        while len(examples) < 500:
            examples.append(examples[int(rng.randint(0, base_len))])

    return examples[:500]


TASK_BUILDERS = {
    "negation_scope_mlm": _build_negation_scope_mlm,
    "polarity_nli": _build_polarity_nli,
    "sentiment_word_mlm": _build_sentiment_word_mlm,
    "sentiment_similarity": _build_sentiment_similarity,
    "nli_ranking": _build_nli_ranking,
    "readability_similarity": _build_readability_similarity,
}

TASK_TO_CONCEPT = {
    "negation_scope_mlm": "negation",
    "polarity_nli": "negation",
    "sentiment_word_mlm": "sentiment",
    "sentiment_similarity": "sentiment",
    "nli_ranking": "entailment",
    "readability_similarity": "readability",
}


# ---------------------------------------------------------------------------
# Evaluation functions
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_mlm_task(
    model, tokenizer, examples: list[dict], device,
) -> dict:
    """Evaluate MLM task: probability of target vs distractor at [MASK] position."""
    correct = 0
    log_ratios = []

    for ex in examples:
        text = ex["text"]
        target = ex["target"]
        distractor = ex.get("distractor", "the")

        inputs = tokenizer(text, return_tensors="pt").to(device)
        mask_idx = (inputs["input_ids"] == tokenizer.mask_token_id).nonzero(as_tuple=True)

        if len(mask_idx[0]) == 0:
            continue

        mask_pos = mask_idx[1][0].item()

        outputs = model(**inputs)
        if hasattr(outputs, "prediction_logits"):
            logits = outputs.prediction_logits
        else:
            logits = outputs.logits

        mask_logits = logits[0, mask_pos]
        probs = F.softmax(mask_logits, dim=-1)

        target_ids = tokenizer.encode(target, add_special_tokens=False)
        distractor_ids = tokenizer.encode(distractor, add_special_tokens=False)

        if not target_ids or not distractor_ids:
            continue

        target_prob = probs[target_ids[0]].item()
        distractor_prob = probs[distractor_ids[0]].item()

        if target_prob > distractor_prob:
            correct += 1

        ratio = np.log(target_prob + 1e-10) - np.log(distractor_prob + 1e-10)
        log_ratios.append(ratio)

    n = len(log_ratios)
    return {
        "accuracy": correct / max(n, 1),
        "mean_log_ratio": float(np.mean(log_ratios)) if log_ratios else 0.0,
        "n": n,
    }


@torch.no_grad()
def _eval_nli_task(
    model, tokenizer, examples: list[dict], device,
) -> dict:
    """Evaluate NLI via pairwise ranking: entailment pairs should be
    more similar than contradiction pairs from the same premise.
    """
    base = model
    for attr in ("bert", "roberta"):
        if hasattr(model, attr):
            base = getattr(model, attr)
            break

    from collections import defaultdict
    premise_groups: dict[str, dict[str, list]] = defaultdict(
        lambda: {"entailment": [], "contradiction": []}
    )

    for ex in examples:
        premise = ex["premise"]
        hypothesis = ex["hypothesis"]
        label = ex["label"]
        premise_groups[premise][label].append(hypothesis)

    correct = 0
    n = 0
    sim_gaps = []

    for premise, groups in premise_groups.items():
        if not groups["entailment"] or not groups["contradiction"]:
            continue

        inp_p = tokenizer(premise, return_tensors="pt", truncation=True, max_length=128).to(device)
        out_p = base(**inp_p)
        cls_p = out_p.last_hidden_state[:, 0, :]

        ent_sims = []
        for h in groups["entailment"]:
            inp_h = tokenizer(h, return_tensors="pt", truncation=True, max_length=128).to(device)
            out_h = base(**inp_h)
            cls_h = out_h.last_hidden_state[:, 0, :]
            ent_sims.append(F.cosine_similarity(cls_p, cls_h, dim=-1).item())

        con_sims = []
        for h in groups["contradiction"]:
            inp_h = tokenizer(h, return_tensors="pt", truncation=True, max_length=128).to(device)
            out_h = base(**inp_h)
            cls_h = out_h.last_hidden_state[:, 0, :]
            con_sims.append(F.cosine_similarity(cls_p, cls_h, dim=-1).item())

        mean_ent = np.mean(ent_sims)
        mean_con = np.mean(con_sims)
        sim_gaps.append(mean_ent - mean_con)

        if mean_ent > mean_con:
            correct += 1
        n += 1

    return {
        "accuracy": correct / max(n, 1),
        "mean_sim_gap": float(np.mean(sim_gaps)) if sim_gaps else 0.0,
        "n": n,
    }


@torch.no_grad()
def _eval_sentiment_similarity(
    model, tokenizer, examples: list[dict], device,
) -> dict:
    """Evaluate sentiment via CLS similarity to anchor sentences.

    For each sentence, compute CLS similarity to "This is a positive review"
    and "This is a negative review". Positive sentences should be closer
    to the positive anchor, negative sentences to the negative anchor.
    """
    base = model
    for attr in ("bert", "roberta"):
        if hasattr(model, attr):
            base = getattr(model, attr)
            break

    # Compute anchor CLS vectors
    pos_anchor = "This is a positive and good review."
    neg_anchor = "This is a negative and bad review."

    inp_pos = tokenizer(pos_anchor, return_tensors="pt", truncation=True, max_length=128).to(device)
    inp_neg = tokenizer(neg_anchor, return_tensors="pt", truncation=True, max_length=128).to(device)
    cls_pos_anchor = base(**inp_pos).last_hidden_state[:, 0, :]
    cls_neg_anchor = base(**inp_neg).last_hidden_state[:, 0, :]

    correct = 0
    n = 0
    margins = []

    for ex in examples:
        text = ex["text"]
        label = ex["label"]  # "positive" or "negative"

        inp = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
        cls = base(**inp).last_hidden_state[:, 0, :]

        sim_pos = F.cosine_similarity(cls, cls_pos_anchor, dim=-1).item()
        sim_neg = F.cosine_similarity(cls, cls_neg_anchor, dim=-1).item()

        if label == "positive":
            if sim_pos > sim_neg:
                correct += 1
            margins.append(sim_pos - sim_neg)
        else:
            if sim_neg > sim_pos:
                correct += 1
            margins.append(sim_neg - sim_pos)
        n += 1

    return {
        "accuracy": correct / max(n, 1),
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "n": n,
    }


@torch.no_grad()
def _eval_nli_ranking(
    model, tokenizer, examples: list[dict], device,
) -> dict:
    """Evaluate NLI ranking: CLS sim(premise, ent) > CLS sim(premise, con)."""
    base = model
    for attr in ("bert", "roberta"):
        if hasattr(model, attr):
            base = getattr(model, attr)
            break

    correct = 0
    n = 0
    margins = []

    for ex in examples:
        premise = ex["premise"]
        ent_hyp = ex["entailment"]
        con_hyp = ex["contradiction"]

        inp_p = tokenizer(premise, return_tensors="pt", truncation=True, max_length=128).to(device)
        inp_e = tokenizer(ent_hyp, return_tensors="pt", truncation=True, max_length=128).to(device)
        inp_c = tokenizer(con_hyp, return_tensors="pt", truncation=True, max_length=128).to(device)

        cls_p = base(**inp_p).last_hidden_state[:, 0, :]
        cls_e = base(**inp_e).last_hidden_state[:, 0, :]
        cls_c = base(**inp_c).last_hidden_state[:, 0, :]

        sim_ent = F.cosine_similarity(cls_p, cls_e, dim=-1).item()
        sim_con = F.cosine_similarity(cls_p, cls_c, dim=-1).item()

        if sim_ent > sim_con:
            correct += 1
        margins.append(sim_ent - sim_con)
        n += 1

    return {
        "accuracy": correct / max(n, 1),
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "n": n,
    }


# ---------------------------------------------------------------------------
# Hook helpers (reused from run_erasure_battery)
# ---------------------------------------------------------------------------


def _load_eraser(concept: str, layer: int, device: str = "cpu") -> LeaceEraser:
    path = ERASER_DIR / f"{concept}_layer{layer}.pt"
    ckpt = torch.load(path, weights_only=True)
    dev = torch.device(device)
    return LeaceEraser(
        proj_left=ckpt["proj_left"].to(dev),
        proj_right=ckpt["proj_right"].to(dev),
        bias=ckpt["bias"].to(dev) if ckpt["bias"] is not None else None,
    )


def _eraser_rank(concept: str, layer: int) -> int:
    path = ERASER_DIR / f"{concept}_layer{layer}.pt"
    ckpt = torch.load(path, weights_only=True)
    return int(ckpt["rank"])


def _make_random_eraser(rank: int, hidden_dim: int = 768, seed: int = 42):
    rng = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(hidden_dim, rank, generator=rng))
    return Q


def _make_leace_hook(eraser: LeaceEraser):
    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            h = output[0]
        else:
            h = output
        shape = h.shape
        h_erased = eraser(h.reshape(-1, shape[-1])).reshape(shape)
        if isinstance(output, tuple):
            return (h_erased,) + output[1:]
        return h_erased
    return hook_fn


def _make_random_hook(Q: torch.Tensor):
    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            h = output[0]
        else:
            h = output
        shape = h.shape
        h_flat = h.reshape(-1, shape[-1])
        h_erased = h_flat - (h_flat @ Q) @ Q.T
        if isinstance(output, tuple):
            return (h_erased.reshape(shape),) + output[1:]
        return h_erased.reshape(shape)
    return hook_fn


# ---------------------------------------------------------------------------
# Evaluation dispatch
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_sick_r(
    model, tokenizer, examples: list[dict], device,
) -> dict:
    """Evaluate SICK-R: Spearman correlation between CLS cosine and human scores.

    Returns Spearman rho as the 'accuracy' metric (for compatibility with
    the effect matrix framework) and the raw correlation.
    """
    from scipy.stats import spearmanr

    base = model
    for attr in ("bert", "roberta"):
        if hasattr(model, attr):
            base = getattr(model, attr)
            break

    if not examples:
        return {"accuracy": 0.0, "spearman_rho": 0.0, "n": 0}

    cosines = []
    human_scores = []

    for ex in examples:
        s1 = ex["sentence1"]
        s2 = ex["sentence2"]
        score = ex["score"]

        inp1 = tokenizer(s1, return_tensors="pt", truncation=True, max_length=128).to(device)
        inp2 = tokenizer(s2, return_tensors="pt", truncation=True, max_length=128).to(device)

        cls1 = base(**inp1).last_hidden_state[:, 0, :]
        cls2 = base(**inp2).last_hidden_state[:, 0, :]

        cos = F.cosine_similarity(cls1, cls2, dim=-1).item()
        cosines.append(cos)
        human_scores.append(score)

    rho, pval = spearmanr(cosines, human_scores)

    return {
        "accuracy": float(rho),  # use rho as the "accuracy" metric
        "spearman_rho": float(rho),
        "spearman_pval": float(pval),
        "n": len(cosines),
    }


@torch.no_grad()
def _eval_readability_similarity(
    model, tokenizer, examples: list[dict], device,
) -> dict:
    """Evaluate readability via CLS similarity to complex/simple anchors.

    Each example is labeled 'complex' or 'simple'. We check whether the
    complex sentences are closer (in CLS cosine) to a 'difficult' anchor
    than to a 'simple' anchor, and vice versa. Erasing the readability
    direction should reduce this discrimination.
    """
    base = model
    for attr in ("bert", "roberta"):
        if hasattr(model, attr):
            base = getattr(model, attr)
            break

    complex_anchor = "This sentence is difficult and uses complex academic vocabulary."
    simple_anchor = "This sentence is easy and uses plain everyday words."

    inp_c = tokenizer(complex_anchor, return_tensors="pt", truncation=True, max_length=128).to(device)
    inp_s = tokenizer(simple_anchor, return_tensors="pt", truncation=True, max_length=128).to(device)
    cls_complex_anchor = base(**inp_c).last_hidden_state[:, 0, :]
    cls_simple_anchor = base(**inp_s).last_hidden_state[:, 0, :]

    correct = 0
    n = 0
    margins = []

    for ex in examples:
        text = ex["text"]
        label = ex["label"]  # "complex" or "simple"

        inp = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
        cls = base(**inp).last_hidden_state[:, 0, :]

        sim_complex = F.cosine_similarity(cls, cls_complex_anchor, dim=-1).item()
        sim_simple = F.cosine_similarity(cls, cls_simple_anchor, dim=-1).item()

        if label == "complex":
            if sim_complex > sim_simple:
                correct += 1
            margins.append(sim_complex - sim_simple)
        else:
            if sim_simple > sim_complex:
                correct += 1
            margins.append(sim_simple - sim_complex)
        n += 1

    return {
        "accuracy": correct / max(n, 1),
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "n": n,
    }


def _eval_task(task_name: str, model, tokenizer, examples, device) -> dict:
    """Dispatch to the right evaluation function."""
    if task_name in ("negation_scope_mlm", "sentiment_word_mlm"):
        return _eval_mlm_task(model, tokenizer, examples, device)
    elif task_name == "polarity_nli":
        return _eval_nli_task(model, tokenizer, examples, device)
    elif task_name == "sentiment_similarity":
        return _eval_sentiment_similarity(model, tokenizer, examples, device)
    elif task_name == "sick_r_correlation":
        return _eval_sick_r(model, tokenizer, examples, device)
    elif task_name == "nli_ranking":
        return _eval_nli_ranking(model, tokenizer, examples, device)
    elif task_name == "readability_similarity":
        return _eval_readability_similarity(model, tokenizer, examples, device)
    else:
        raise ValueError(f"Unknown task: {task_name}")


# ---------------------------------------------------------------------------
# Main battery
# ---------------------------------------------------------------------------


def run_task_battery(
    device: str = "cuda",
    layers: list[int] | None = None,
    results_filename: str = "task_battery_results.json",
):
    """Run all tasks under all intervention conditions at selected layers."""
    BATTERY_DIR.mkdir(parents=True, exist_ok=True)
    target_layers = layers if layers is not None else ALL_LAYERS

    # Load model with MLM head for MLM tasks
    from transformers import AutoTokenizer, BertForPreTraining
    logger.info("Loading BertForPreTraining...")
    model = BertForPreTraining.from_pretrained("bert-base-uncased").to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    # Get base encoder for hooks
    base = model.bert

    # Build all tasks
    logger.info("Building task examples...")
    tasks = {}
    for task_name, builder in TASK_BUILDERS.items():
        examples = builder()
        tasks[task_name] = examples
        logger.info(f"  {task_name}: {len(examples)} examples")

    # Conditions: baseline + 3 LEACE concepts + 1 random
    results = {}

    for L in target_layers:
        logger.info(f"=== Layer {L} ===")
        layer_key = f"layer_{L}"
        layer_results = {}

        # Build conditions
        conditions = ["baseline"]
        for concept in CONCEPTS:
            conditions.append(f"leace_{concept}")
        conditions.append("random_0")

        for cond in conditions:
            logger.info(f"  Condition: {cond}")

            # Set up hook
            hook_handle = None
            if cond.startswith("leace_"):
                concept = cond.replace("leace_", "")
                eraser = _load_eraser(concept, L, device=device)
                hook_handle = base.encoder.layer[L].register_forward_hook(
                    _make_leace_hook(eraser)
                )
            elif cond.startswith("random_"):
                seed = int(cond.split("_")[1])
                # Use rank of negation eraser as reference
                rank = _eraser_rank("negation", L)
                Q = _make_random_eraser(rank, seed=seed + 100).to(device)
                hook_handle = base.encoder.layer[L].register_forward_hook(
                    _make_random_hook(Q)
                )

            # Evaluate all tasks
            cond_results = {}
            for task_name, examples in tasks.items():
                result = _eval_task(task_name, model, tokenizer, examples, device)
                cond_results[task_name] = result

            if hook_handle is not None:
                hook_handle.remove()

            layer_results[cond] = cond_results

        results[layer_key] = layer_results

    # Save results (use custom filename for smoke tests to avoid clobbering full runs)
    results_path = BATTERY_DIR / results_filename
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Task battery results saved to {results_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("TASK BATTERY SUMMARY (Layer 6)")
    print("=" * 70)
    l6 = results.get("layer_5", results.get("layer_6", {}))
    for task_name in TASK_BUILDERS:
        concept = TASK_TO_CONCEPT[task_name]
        baseline_acc = l6.get("baseline", {}).get(task_name, {}).get("accuracy", 0)
        erased_acc = l6.get(f"leace_{concept}", {}).get(task_name, {}).get("accuracy", 0)
        random_acc = l6.get("random_0", {}).get(task_name, {}).get("accuracy", 0)
        print(f"  {task_name:30s}  baseline={baseline_acc:.3f}  "
              f"leace_{concept}={erased_acc:.3f}  random={random_acc:.3f}  "
              f"drop={baseline_acc - erased_acc:+.3f}")

    del model
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Exp 1D: Task battery")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--layers", default="all",
        help="Layers to evaluate: 'all' (default) or comma-separated list (e.g. '5' or '0,5,11')",
    )
    parser.add_argument(
        "--output", default="task_battery_results.json",
        help="Output filename within BATTERY_DIR (default: task_battery_results.json). "
             "Use a different name for smoke tests to avoid clobbering full-run results.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",") if x.strip()]
    run_task_battery(device=args.device, layers=layers, results_filename=args.output)


if __name__ == "__main__":
    main()
