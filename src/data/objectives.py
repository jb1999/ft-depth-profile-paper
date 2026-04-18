"""Objective-specific DataLoaders for Experiment 1B.

All five objectives draw from the same underlying corpus prepared by
``src.data.corpus``. Each DataLoader wraps the shared sentences with a
different label view matching the loss function signatures in
``src.objectives.losses``.

Objectives
----------
O1 (MLM):           input_ids, attention_mask, mlm_labels
O2 (NSP):           input_ids, attention_mask, nsp_labels
O3 (Span Denoise):  input_ids, attention_mask, span_labels
O4 (SimCSE):        input_ids, attention_mask
O5 (Barlow Twins):  input_ids, attention_mask
"""

from __future__ import annotations

import random
from typing import Any

import datasets
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    DataCollatorForLanguageModeling,
    PreTrainedTokenizerBase,
)

SEED = 42
VALID_OBJECTIVES = {
    "o1_mlm", "o2_nsp", "o3_span_denoise", "o4_simcse", "o5_barlow_twins",
    "o1_causal_lm", "o3_causal_span",
}


# ---------------------------------------------------------------------------
# Base tokenization helpers
# ---------------------------------------------------------------------------


def _tokenize_single(
    text: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> dict[str, list[int]]:
    """Tokenize a single sentence and return input_ids + attention_mask."""
    return tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
    )


# ---------------------------------------------------------------------------
# O1: MLM Dataset + Collator
# ---------------------------------------------------------------------------


class MLMDataset(Dataset):
    """Wraps corpus sentences for masked language modeling."""

    def __init__(
        self,
        corpus: datasets.Dataset,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
    ) -> None:
        self.corpus = corpus
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.corpus)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        text = self.corpus[idx]["text"]
        return _tokenize_single(text, self.tokenizer, self.max_length)


class MLMCollator:
    """Wraps HuggingFace DataCollatorForLanguageModeling to rename 'labels' -> 'mlm_labels'."""

    def __init__(
        self, tokenizer: PreTrainedTokenizerBase, mlm_probability: float = 0.15
    ) -> None:
        self.inner = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=mlm_probability,
        )

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = self.inner(features)
        batch["mlm_labels"] = batch.pop("labels")
        return batch


# ---------------------------------------------------------------------------
# O2: NSP Dataset + Collator
# ---------------------------------------------------------------------------


class NSPDataset(Dataset):
    """Next-Sentence Prediction dataset.

    Generates sentence pairs on the fly: 50% consecutive (positive, label=0),
    50% random (negative, label=1).
    """

    def __init__(
        self,
        corpus: datasets.Dataset,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
        seed: int = SEED,
    ) -> None:
        self.corpus = corpus
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.rng = random.Random(seed)
        self.n = len(corpus)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sent_a = self.corpus[idx]["text"]

        if self.rng.random() < 0.5 and idx + 1 < self.n:
            # Positive pair: consecutive sentence
            sent_b = self.corpus[idx + 1]["text"]
            label = 0
        else:
            # Negative pair: random sentence
            rand_idx = self.rng.randint(0, self.n - 1)
            sent_b = self.corpus[rand_idx]["text"]
            label = 1

        encoding = self.tokenizer(
            sent_a,
            sent_b,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_attention_mask=True,
        )
        encoding["nsp_labels"] = label
        return encoding


class NSPCollator:
    """Pad NSP batches and produce tensors."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        nsp_labels = [f.pop("nsp_labels") for f in features]
        batch = self.tokenizer.pad(features, return_tensors="pt")
        batch["nsp_labels"] = torch.tensor(nsp_labels, dtype=torch.long)
        return batch


# ---------------------------------------------------------------------------
# O3: Span Denoising Dataset + Collator
# ---------------------------------------------------------------------------


def _apply_span_masking(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizerBase,
    mask_ratio: float = 0.15,
    mean_span_length: float = 3.0,
    rng: random.Random | None = None,
) -> tuple[list[int], list[int]]:
    """Apply contiguous span masking to a token sequence.

    Returns (masked_input_ids, labels) where labels has original token ids
    at masked positions and -100 elsewhere.
    """
    if rng is None:
        rng = random.Random()

    mask_token_id = tokenizer.mask_token_id
    # Causal LM tokenizers (GPTNeoX) lack a mask token; use unk or eos as sentinel
    if mask_token_id is None:
        mask_token_id = tokenizer.unk_token_id or tokenizer.eos_token_id
    seq_len = len(input_ids)

    # Don't mask special tokens (first and last positions: [CLS], [SEP])
    maskable = list(range(1, seq_len - 1))
    n_to_mask = max(1, int(len(maskable) * mask_ratio))

    masked_positions = set()
    attempts = 0
    while len(masked_positions) < n_to_mask and attempts < 100:
        # Sample span length from geometric distribution
        span_len = min(
            max(1, int(rng.expovariate(1.0 / mean_span_length))),
            n_to_mask - len(masked_positions),
        )
        # Sample span start
        start = rng.choice(maskable)
        for j in range(span_len):
            pos = start + j
            if 1 <= pos < seq_len - 1:
                masked_positions.add(pos)
        attempts += 1

    masked_ids = list(input_ids)
    labels = [-100] * seq_len
    for pos in masked_positions:
        labels[pos] = input_ids[pos]
        masked_ids[pos] = mask_token_id

    return masked_ids, labels


class SpanDenoisingDataset(Dataset):
    """Span denoising: mask contiguous spans, predict original tokens."""

    def __init__(
        self,
        corpus: datasets.Dataset,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
        seed: int = SEED,
    ) -> None:
        self.corpus = corpus
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.corpus)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        text = self.corpus[idx]["text"]
        enc = _tokenize_single(text, self.tokenizer, self.max_length)
        masked_ids, labels = _apply_span_masking(
            enc["input_ids"], self.tokenizer, rng=self.rng
        )
        return {
            "input_ids": masked_ids,
            "attention_mask": enc["attention_mask"],
            "span_labels": labels,
        }


class SpanDenoisingCollator:
    """Pad span denoising batches."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        span_labels = [f.pop("span_labels") for f in features]
        batch = self.tokenizer.pad(features, return_tensors="pt")

        max_len = batch["input_ids"].size(1)
        padded_labels = []
        for labels in span_labels:
            pad_length = max_len - len(labels)
            padded_labels.append(labels + [-100] * pad_length)
        batch["span_labels"] = torch.tensor(padded_labels, dtype=torch.long)
        return batch


# ---------------------------------------------------------------------------
# O4: SimCSE Dataset + Collator
# ---------------------------------------------------------------------------


class SimCSEDataset(Dataset):
    """SimCSE — only needs tokenized sentences; dropout augmentation is
    handled by the loss function (two forward passes with different masks)."""

    def __init__(
        self,
        corpus: datasets.Dataset,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
    ) -> None:
        self.corpus = corpus
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.corpus)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        text = self.corpus[idx]["text"]
        return _tokenize_single(text, self.tokenizer, self.max_length)


class SimpleCollator:
    """Simple padding collator for SimCSE and Barlow Twins."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return self.tokenizer.pad(features, return_tensors="pt")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_DATASET_CLASSES: dict[str, type[Dataset]] = {
    "o1_mlm": MLMDataset,
    "o2_nsp": NSPDataset,
    "o3_span_denoise": SpanDenoisingDataset,
    "o4_simcse": SimCSEDataset,
    "o5_barlow_twins": SimCSEDataset,  # Same dataset, different loss
    "o1_causal_lm": SimCSEDataset,  # Plain tokens, loss does the shifting
    "o3_causal_span": SpanDenoisingDataset,  # Span masking, causal loss
}

_COLLATOR_CLASSES: dict[str, type] = {
    "o1_mlm": MLMCollator,
    "o2_nsp": NSPCollator,
    "o3_span_denoise": SpanDenoisingCollator,
    "o4_simcse": SimpleCollator,
    "o5_barlow_twins": SimpleCollator,
    "o1_causal_lm": SimpleCollator,
    "o3_causal_span": SpanDenoisingCollator,
}


def create_dataloader(
    objective: str,
    tokenizer: PreTrainedTokenizerBase,
    corpus_path: str,
    batch_size: int = 32,
    max_length: int = 128,
    split: str = "train",
    num_workers: int = 4,
    shuffle: bool | None = None,
) -> DataLoader:
    """Create a DataLoader for a specific objective using the shared corpus."""
    if objective not in VALID_OBJECTIVES:
        raise ValueError(
            f"Unknown objective '{objective}'. Must be one of {VALID_OBJECTIVES}"
        )

    corpus = datasets.load_from_disk(corpus_path)
    if split not in corpus:
        raise ValueError(f"Split '{split}' not found. Available: {list(corpus.keys())}")
    corpus_split = corpus[split]

    dataset_cls = _DATASET_CLASSES[objective]
    dataset = dataset_cls(corpus=corpus_split, tokenizer=tokenizer, max_length=max_length)

    collator_cls = _COLLATOR_CLASSES[objective]
    collator = collator_cls(tokenizer=tokenizer)

    if shuffle is None:
        shuffle = split == "train"

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )


def create_shared_minibatches(
    tokenizer: PreTrainedTokenizerBase,
    corpus_path: str,
    n_batches: int = 100,
    batch_size: int = 32,
    max_length: int = 128,
    split: str = "validation",
) -> list[dict[str, torch.Tensor]]:
    """Create a fixed, deterministic set of minibatches for objective distance computation.

    Each batch contains ALL fields needed by every objective so that any
    loss function can compute gradients on the same underlying text:
      - input_ids, attention_mask (clean tokens — for NSP, SimCSE, BarlowTwins)
      - mlm_input_ids, mlm_labels (15% random masking — for MLM)
      - span_input_ids, span_labels (contiguous span masking — for SpanDenoise)
      - nsp_labels (random 0/1 — for NSP)

    Deterministic across calls. Default uses validation split; for large
    sample sizes, pass split="train" (safe since the pretrained model is
    frozen and no training occurs during distance computation).
    """
    corpus = datasets.load_from_disk(corpus_path)
    data_split = corpus[split]

    total_needed = n_batches * batch_size
    if total_needed > len(data_split):
        raise ValueError(
            f"Requested {total_needed} samples but {split} split has only "
            f"{len(data_split)}. Reduce n_batches or batch_size."
        )

    rng = random.Random(SEED)
    indices = list(range(len(data_split)))
    rng.shuffle(indices)
    selected_indices = indices[:total_needed]

    has_mlm = tokenizer.mask_token_id is not None
    if has_mlm:
        mlm_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer, mlm=True, mlm_probability=0.15
        )

    batches: list[dict[str, torch.Tensor]] = []
    for b in range(n_batches):
        start = b * batch_size
        end = start + batch_size
        batch_indices = selected_indices[start:end]

        # Tokenize each sample
        clean_features = []
        mlm_features = []
        span_input_ids_batch = []
        span_labels_batch = []

        for idx in batch_indices:
            row = data_split[idx]
            enc = _tokenize_single(row["text"], tokenizer, max_length)
            clean_features.append(
                {"input_ids": list(enc["input_ids"]),
                 "attention_mask": list(enc["attention_mask"])}
            )
            if has_mlm:
                # Separate copy for MLM collator (which mutates in-place)
                mlm_features.append(
                    {"input_ids": list(enc["input_ids"]),
                     "attention_mask": list(enc["attention_mask"])}
                )

            # Span masking for this sample
            masked_ids, span_labels = _apply_span_masking(
                enc["input_ids"], tokenizer, rng=rng
            )
            span_input_ids_batch.append(masked_ids)
            span_labels_batch.append(span_labels)

        # Clean input_ids (uncorrupted)
        clean_batch = tokenizer.pad(clean_features, return_tensors="pt")
        seq_len = clean_batch["input_ids"].shape[1]
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        batch = {
            # Clean tokens (for CausalLM, SimCSE, BarlowTwins, NSP)
            "input_ids": clean_batch["input_ids"],
            "attention_mask": clean_batch["attention_mask"],
            # Span-corrupted (for SpanDenoise / CausalSpanDenoise)
            "span_input_ids": _pad_to_length(span_input_ids_batch, seq_len, pad_id),
            "span_labels": _pad_to_length(span_labels_batch, seq_len, -100),
            # NSP labels (random 0/1, unused by causal models)
            "nsp_labels": torch.randint(0, 2, (len(batch_indices),)),
        }

        # MLM fields only for encoder models (causal LMs lack a mask token)
        if has_mlm:
            mlm_batch = mlm_collator(mlm_features)
            batch["mlm_input_ids"] = mlm_batch["input_ids"]
            batch["mlm_labels"] = mlm_batch["labels"]

        batches.append(batch)

    return batches


def _pad_to_length(
    sequences: list[list[int]], max_len: int, pad_value: int
) -> torch.Tensor:
    """Pad a list of integer sequences to max_len and stack into a tensor."""
    padded = []
    for seq in sequences:
        seq = seq[:max_len]
        seq = seq + [pad_value] * (max_len - len(seq))
        padded.append(seq)
    return torch.tensor(padded, dtype=torch.long)
