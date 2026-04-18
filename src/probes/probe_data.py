"""Probe set construction for representational similarity experiments.

Provides fixed text stimuli organized into six categories (mathematical and
non-symbolic relational probes) and helper functions to tokenize them for any
HuggingFace tokenizer.  The full set (~290 items) fits comfortably in a single
forward pass on a 24 GB GPU.
"""

from __future__ import annotations

from typing import Any

import torch

# ═══════════════════════════════════════════════════════════════════════════════
# 1. Integer probes (100 items) — each integer 1–100 in a neutral sentence
# ═══════════════════════════════════════════════════════════════════════════════

_INTEGER_FRAMES = [
    "The number is {}.",
    "The value equals {}.",
    "There are {} items in total.",
    "The count shows {}.",
    "The result is {}.",
    "The answer is {}.",
    "The measurement reads {}.",
    "The total comes to {}.",
    "The quantity is {}.",
    "The figure is {}.",
]


def _build_integer_probes() -> list[str]:
    probes: list[str] = []
    for i in range(1, 101):
        frame = _INTEGER_FRAMES[(i - 1) % len(_INTEGER_FRAMES)]
        probes.append(frame.format(i))
    return probes


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Algebraic triple probes (50 items) — arithmetic in words, not digits
# ═══════════════════════════════════════════════════════════════════════════════

_NUM_WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four",
    5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
    10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty", 21: "twenty-one", 22: "twenty-two",
    23: "twenty-three", 24: "twenty-four", 25: "twenty-five",
    26: "twenty-six", 27: "twenty-seven", 28: "twenty-eight",
    29: "twenty-nine", 30: "thirty", 32: "thirty-two", 35: "thirty-five",
    36: "thirty-six", 40: "forty", 42: "forty-two", 45: "forty-five",
    48: "forty-eight", 49: "forty-nine", 50: "fifty", 54: "fifty-four",
    56: "fifty-six", 60: "sixty", 63: "sixty-three", 64: "sixty-four",
    72: "seventy-two", 81: "eighty-one",
}


def _w(n: int) -> str:
    """Return the English word for a small integer."""
    return _NUM_WORDS[n]


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def _build_algebraic_triple_probes() -> list[str]:
    # (a, op, b, result, template)
    triples: list[tuple[int, str, int, int, str]] = [
        # ── addition (20 items) ──────────────────────────────────────────
        (1, "+", 1, 2, "{a} plus {b} equals {c}."),
        (2, "+", 3, 5, "{a} plus {b} equals {c}."),
        (3, "+", 4, 7, "{a} plus {b} equals {c}."),
        (4, "+", 5, 9, "{a} plus {b} equals {c}."),
        (5, "+", 6, 11, "{a} plus {b} equals {c}."),
        (6, "+", 7, 13, "{a} plus {b} equals {c}."),
        (7, "+", 8, 15, "{a} plus {b} equals {c}."),
        (8, "+", 9, 17, "{a} plus {b} equals {c}."),
        (1, "+", 9, 10, "The sum of {a} and {b} is {c}."),
        (3, "+", 7, 10, "The sum of {a} and {b} is {c}."),
        (5, "+", 5, 10, "Adding {a} and {b} gives {c}."),
        (4, "+", 8, 12, "Adding {a} and {b} gives {c}."),
        (6, "+", 6, 12, "{a} and {b} together make {c}."),
        (2, "+", 8, 10, "{a} and {b} together make {c}."),
        (9, "+", 9, 18, "If you add {a} to {b} you get {c}."),
        (7, "+", 5, 12, "If you add {a} to {b} you get {c}."),
        (1, "+", 4, 5, "{a} combined with {b} yields {c}."),
        (3, "+", 6, 9, "{a} combined with {b} yields {c}."),
        (8, "+", 4, 12, "The total of {a} and {b} is {c}."),
        (9, "+", 3, 12, "The total of {a} and {b} is {c}."),
        # ── subtraction (15 items) ───────────────────────────────────────
        (5, "-", 3, 2, "{a} minus {b} equals {c}."),
        (9, "-", 4, 5, "{a} minus {b} equals {c}."),
        (7, "-", 2, 5, "{a} minus {b} equals {c}."),
        (10, "-", 6, 4, "{a} minus {b} equals {c}."),
        (12, "-", 5, 7, "{a} minus {b} equals {c}."),
        (8, "-", 3, 5, "Subtracting {b} from {a} leaves {c}."),
        (15, "-", 9, 6, "Subtracting {b} from {a} leaves {c}."),
        (11, "-", 7, 4, "Take {b} from {a} and {c} remains."),
        (13, "-", 8, 5, "Take {b} from {a} and {c} remains."),
        (6, "-", 1, 5, "The difference between {a} and {b} is {c}."),
        (14, "-", 6, 8, "The difference between {a} and {b} is {c}."),
        (10, "-", 3, 7, "{a} reduced by {b} gives {c}."),
        (20, "-", 11, 9, "{a} reduced by {b} gives {c}."),
        (9, "-", 9, 0, "When {b} is taken from {a} nothing remains."),
        (7, "-", 7, 0, "When {b} is taken from {a} nothing remains."),
        # ── multiplication (15 items) ────────────────────────────────────
        (2, "*", 3, 6, "{a} times {b} equals {c}."),
        (3, "*", 4, 12, "{a} times {b} equals {c}."),
        (4, "*", 5, 20, "{a} times {b} equals {c}."),
        (5, "*", 6, 30, "{a} times {b} equals {c}."),
        (6, "*", 7, 42, "{a} times {b} equals {c}."),
        (7, "*", 8, 56, "{a} times {b} equals {c}."),
        (8, "*", 9, 72, "{a} times {b} equals {c}."),
        (9, "*", 9, 81, "{a} multiplied by {b} gives {c}."),
        (3, "*", 3, 9, "{a} multiplied by {b} gives {c}."),
        (2, "*", 7, 14, "The product of {a} and {b} is {c}."),
        (4, "*", 4, 16, "The product of {a} and {b} is {c}."),
        (5, "*", 5, 25, "{a} groups of {b} make {c}."),
        (6, "*", 8, 48, "{a} groups of {b} make {c}."),
        (3, "*", 9, 27, "Multiplying {a} by {b} yields {c}."),
        (7, "*", 7, 49, "Multiplying {a} by {b} yields {c}."),
    ]
    probes: list[str] = []
    for a, op, b, c, tpl in triples:
        text = tpl.format(a=_w(a), b=_w(b), c=_w(c))
        probes.append(_cap(text))
    return probes


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Invariance group probes (30 items)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_invariance_group_probes() -> list[str]:
    return [
        # ── primes (6) ───────────────────────────────────────────────────
        "Two, three, five, and seven are all prime.",
        "Eleven, thirteen, seventeen, and nineteen are prime numbers.",
        "Two and three are the smallest primes.",
        "Twenty-three, twenty-nine, and thirty-one are all prime.",
        "A prime number is divisible only by one and itself.",
        "Five, seven, eleven, and thirteen share the property of being prime.",
        # ── perfect squares (5) ──────────────────────────────────────────
        "One, four, nine, and sixteen are perfect squares.",
        "Twenty-five, thirty-six, and forty-nine are each a perfect square.",
        "Sixty-four and eighty-one are squares of eight and nine.",
        "The numbers four, nine, sixteen, and twenty-five grow as squares.",
        "Nine is a perfect square because three times three equals nine.",
        # ── multiples (7) ────────────────────────────────────────────────
        "Six, twelve, and eighteen are all multiples of six.",
        "Ten, twenty, and thirty are multiples of ten.",
        "Four, eight, twelve, and sixteen are multiples of four.",
        "Nine, eighteen, and twenty-seven share the factor nine.",
        "Fifteen, thirty, and forty-five are each divisible by fifteen.",
        "Five, ten, fifteen, and twenty are all divisible by five.",
        "Seven, fourteen, and twenty-one are multiples of seven.",
        # ── even/odd groupings (6) ───────────────────────────────────────
        "Two, four, six, and eight are all even numbers.",
        "One, three, five, and seven are all odd numbers.",
        "Fourteen, sixteen, and eighteen are even.",
        "Eleven, thirteen, and fifteen are odd.",
        "Every even number can be divided by two without a remainder.",
        "An odd number always leaves a remainder of one when divided by two.",
        # ── composite and other properties (6) ───────────────────────────
        "Six is both the smallest perfect number and the smallest composite.",
        "Four, six, eight, and nine are the first composite numbers.",
        "Twelve, twenty-four, and thirty-six are highly composite numbers.",
        "One, one, two, three, five, and eight follow the Fibonacci pattern.",
        "Three, six, ten, and fifteen are triangular numbers.",
        "The numbers one through ten sum to fifty-five.",
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Spatial relation probes (40 items)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_spatial_relation_probes() -> list[str]:
    return [
        # ── above / below (10) ───────────────────────────────────────────
        "A is above B and B is above C, so A is above C.",
        "The triangle is above the square.",
        "The circle is below the rectangle.",
        "X is directly above Y.",
        "Y is below X, meaning X is higher than Y.",
        "If the star is above the diamond and the diamond is above the heart, the star is above the heart.",
        "The top shelf holds A, the middle shelf holds B, and the bottom shelf holds C.",
        "B is between A and C vertically, with A on top.",
        "Nothing is above the highest point.",
        "The lowest element has everything else above it.",
        # ── left / right (10) ────────────────────────────────────────────
        "The circle is to the left of the square.",
        "A is to the right of B, so B is to the left of A.",
        "Reading left to right, the order is X, Y, Z.",
        "The triangle sits to the left of the pentagon.",
        "If D is to the right of E and E is to the right of F, then D is to the right of F.",
        "The first item on the left is the starting point.",
        "Moving rightward from A, the next element is B.",
        "C is the rightmost element in the row.",
        "B sits between A on the left and C on the right.",
        "The leftmost position is occupied by the smallest shape.",
        # ── inside / outside (10) ────────────────────────────────────────
        "The dot is inside the circle.",
        "A is contained within B, and B is contained within C.",
        "The small square is inside the large square.",
        "Nothing outside the boundary can reach the interior directly.",
        "X is enclosed by Y, meaning X is inside Y.",
        "The outer ring surrounds the inner ring.",
        "If A is inside B and B is inside C, then A is inside C.",
        "The point lies outside the triangle.",
        "Everything inside the box is shaded; everything outside is not.",
        "The region inside the circle differs from the region outside it.",
        # ── transitivity and mixed relations (10) ────────────────────────
        "A is near B and B is near C, but A may not be near C.",
        "If P is adjacent to Q and Q is adjacent to R, they form a chain.",
        "The path goes from left to right and then upward.",
        "X is between Y and Z along the horizontal axis.",
        "The object moves from inside the box to outside the box.",
        "A is north of B, and B is east of C.",
        "The starting point is below and to the left of the endpoint.",
        "After rotating, what was on the left is now on top.",
        "Mirroring swaps left and right but keeps top and bottom the same.",
        "If you flip the arrangement upside down, above becomes below.",
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Logical relation probes (40 items)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_logical_relation_probes() -> list[str]:
    return [
        # ── modus ponens (8) ─────────────────────────────────────────────
        "If X is true then Y is true. X is true.",
        "If it rains then the ground is wet. It rains.",
        "If A then B. A is the case, therefore B is the case.",
        "Given that P implies Q, and P holds, Q must hold.",
        "If the switch is on then the light is on. The switch is on.",
        "If all cats are animals, and Felix is a cat, then Felix is an animal.",
        "When the temperature drops below zero, water freezes. The temperature dropped below zero.",
        "If the door is locked then the room is secure. The door is locked.",
        # ── modus tollens (8) ────────────────────────────────────────────
        "If X is true then Y is true. Y is not true, so X is not true.",
        "If it rains then the ground is wet. The ground is not wet, so it did not rain.",
        "If A then B. B is false, therefore A is false.",
        "Given that P implies Q, and Q does not hold, P cannot hold.",
        "If the switch is on then the light is on. The light is off, so the switch is off.",
        "If all birds can fly, and this animal cannot fly, then it is not a bird.",
        "If studying leads to passing, and the student did not pass, then the student did not study.",
        "If heating causes expansion, and no expansion occurred, then no heating occurred.",
        # ── disjunction (8) ──────────────────────────────────────────────
        "Either A or B is the case, and A is not the case, so B is the case.",
        "Either it is day or it is night. It is not day.",
        "At least one of P or Q is true. P is false, therefore Q is true.",
        "The object is either red or blue. It is not red.",
        "Either the train or the bus will arrive. The train will not arrive.",
        "One of X, Y, or Z must hold. X and Y do not hold.",
        "The answer is either yes or no. It is not yes.",
        "Either the path goes left or right. It does not go left.",
        # ── conjunction (8) ──────────────────────────────────────────────
        "Both A and B are true.",
        "P is true and Q is true, so P and Q is true.",
        "The object is both round and heavy.",
        "If A and B are both required, and only A is present, the condition is not met.",
        "All three conditions X, Y, and Z must hold simultaneously.",
        "It is warm and sunny, so both conditions for a picnic are met.",
        "A is true. B is true. Therefore A and B are both true.",
        "If both the key and the code are needed, having just the key is not enough.",
        # ── contraposition and biconditional (8) ─────────────────────────
        "If A then B is equivalent to if not B then not A.",
        "A if and only if B means A implies B and B implies A.",
        "P is necessary and sufficient for Q.",
        "Not P or Q is another way to state if P then Q.",
        "The contrapositive of if rain then wet is if not wet then not rain.",
        "A is true exactly when B is true.",
        "If and only if the code is correct does the door open.",
        "The biconditional holds: the light is on precisely when the switch is on.",
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Physical invariant probes (30 items)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_physical_invariant_probes() -> list[str]:
    return [
        # ── conservation (10) ────────────────────────────────────────────
        "The total remains unchanged when parts are rearranged.",
        "Splitting one pile into two does not change the total amount.",
        "Pouring water from a tall glass into a wide glass does not change the volume.",
        "Cutting a rope into pieces preserves the total length.",
        "Moving weight from one side to the other does not change the total weight.",
        "Energy is neither created nor destroyed, only transformed.",
        "The total number of objects stays the same when they are regrouped.",
        "Compressing a gas into a smaller container does not change the amount of gas.",
        "Rearranging the furniture does not change the total floor area occupied.",
        "The sum of all parts equals the whole, regardless of how you divide it.",
        # ── proportionality (10) ─────────────────────────────────────────
        "When the width doubles, the height halves, keeping the area constant.",
        "If speed doubles and time halves, the distance stays the same.",
        "Doubling the force while halving the distance keeps the work constant.",
        "A heavier object on a shorter arm balances a lighter object on a longer arm.",
        "Increasing concentration by half requires reducing volume by a third to keep the amount constant.",
        "Twice the workers finish in half the time for the same job.",
        "If the radius doubles, the circumference also doubles.",
        "Tripling the price while reducing the quantity to a third keeps the total cost the same.",
        "A wider pipe with slower flow can carry the same volume as a narrower pipe with faster flow.",
        "Halving the wavelength doubles the frequency, keeping the speed constant.",
        # ── symmetry (10) ────────────────────────────────────────────────
        "The pattern looks the same after a rotation of one hundred eighty degrees.",
        "A mirror reflection preserves shape and size but reverses left and right.",
        "The object is symmetric: its left half is a mirror image of its right half.",
        "Rotating the figure by ninety degrees four times returns it to its original position.",
        "Translating an object does not change its shape or size.",
        "Swapping two equal masses on a balance leaves the balance unchanged.",
        "The equation reads the same whether you exchange A and B.",
        "The laws of physics are the same regardless of where you perform the experiment.",
        "Uniform scaling preserves all angles but changes all lengths by the same factor.",
        "Time-reversal symmetry means the process looks the same played forward or backward.",
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════════

_CATEGORY_BUILDERS: dict[str, Any] = {
    "integer": _build_integer_probes,
    "algebraic_triple": _build_algebraic_triple_probes,
    "invariance_group": _build_invariance_group_probes,
    "spatial_relation": _build_spatial_relation_probes,
    "logical_relation": _build_logical_relation_probes,
    "physical_invariant": _build_physical_invariant_probes,
}


def get_probe_set() -> dict[str, list[str]]:
    """Return all probe stimuli organized by category.

    Keys: ``"integer"``, ``"algebraic_triple"``, ``"invariance_group"``,
    ``"spatial_relation"``, ``"logical_relation"``, ``"physical_invariant"``.
    """
    return {name: builder() for name, builder in _CATEGORY_BUILDERS.items()}


def get_probe_inputs(
    tokenizer: Any,
    device: str | torch.device,
    max_length: int = 64,
) -> dict[str, Any]:
    """Tokenize all probes and return inputs grouped by category.

    Returns a dict with:
        - ``"input_ids"``: Tensor [total_probes, max_length]
        - ``"attention_mask"``: Tensor [total_probes, max_length]
        - ``"category_indices"``: dict mapping category name to ``(start, end)``
          index ranges into the batch dimension.
    """
    probe_set = get_probe_set()

    all_texts: list[str] = []
    category_indices: dict[str, tuple[int, int]] = {}
    offset = 0
    for name, texts in probe_set.items():
        category_indices[name] = (offset, offset + len(texts))
        all_texts.extend(texts)
        offset += len(texts)

    encoded = tokenizer(
        all_texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    device = torch.device(device)
    return {
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": encoded["attention_mask"].to(device),
        "category_indices": category_indices,
    }


def get_flat_probe_inputs(
    tokenizer: Any,
    device: str | torch.device,
    max_length: int = 64,
) -> dict[str, torch.Tensor]:
    """All probes concatenated as a single batch, ready for ``extract_representations()``.

    Returns a dict containing only ``"input_ids"`` and ``"attention_mask"``
    tensors (no category metadata).
    """
    result = get_probe_inputs(tokenizer, device, max_length)
    return {
        "input_ids": result["input_ids"],
        "attention_mask": result["attention_mask"],
    }


def get_wikipedia_probe_inputs(
    tokenizer: Any,
    device: str | torch.device,
    corpus_path: str,
    n_samples: int = 290,
    max_length: int = 64,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Natural-text probe set: random Wikipedia validation sentences.

    Used to verify that depth profiles are not an artifact of the
    mathematical/relational probe set.
    """
    import random

    import datasets

    corpus = datasets.load_from_disk(corpus_path)
    split = corpus["validation"] if "validation" in corpus else corpus["train"]

    rng = random.Random(seed)
    indices = rng.sample(range(len(split)), min(n_samples, len(split)))
    texts = [split[i]["text"] for i in indices]

    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
    }
