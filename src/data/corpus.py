"""Prepare the shared corpus for Experiment 1B.

Downloads Wikipedia, splits into sentences, generates silver NER and sentiment
labels using pretrained models, and saves a HuggingFace Dataset to disk.

Usage:
    uv run python -m src.data.corpus \
        --output_dir ./data/corpus \
        --max_sentences 500000 \
        --device cuda
"""

from __future__ import annotations

import argparse
import logging
import random
from typing import Any

import datasets
import nltk
import torch
from datasets import Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForTokenClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

logger = logging.getLogger(__name__)

SEED = 42
NER_MODEL_NAME = "dslim/bert-base-NER"
SENTIMENT_MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

# Label map for dslim/bert-base-NER (BIO scheme)
NER_LABEL2ID: dict[str, int] = {
    "O": 0,
    "B-MISC": 1,
    "I-MISC": 2,
    "B-PER": 3,
    "I-PER": 4,
    "B-ORG": 5,
    "I-ORG": 6,
    "B-LOC": 7,
    "I-LOC": 8,
}

SENTIMENT_LABEL2ID: dict[str, int] = {
    "NEGATIVE": 0,
    "POSITIVE": 1,
}


def download_wikipedia(num_articles: int | None = None) -> datasets.Dataset:
    """Download the English Wikipedia dataset from HuggingFace."""
    logger.info("Downloading Wikipedia dataset ...")
    # Use the new-style plain-data Wikipedia dataset (no legacy scripts)
    wiki = datasets.load_dataset(
        "wikimedia/wikipedia", "20231101.en", split="train", trust_remote_code=False
    )
    if num_articles is not None:
        wiki = wiki.select(range(min(num_articles, len(wiki))))
    return wiki


def split_into_sentences(articles: datasets.Dataset, max_sentences: int) -> list[str]:
    """Split Wikipedia articles into individual sentences using NLTK."""
    nltk.download("punkt_tab", quiet=True)
    tokenizer = nltk.data.load("tokenizers/punkt_tab/english.pickle")

    sentences: list[str] = []
    rng = random.Random(SEED)

    # Shuffle article indices so we sample broadly across Wikipedia
    indices = list(range(len(articles)))
    rng.shuffle(indices)

    logger.info("Splitting articles into sentences (target: %d) ...", max_sentences)
    for idx in tqdm(indices, desc="Splitting articles"):
        text = articles[idx]["text"]
        article_sents = tokenizer.tokenize(text)
        for sent in article_sents:
            sent = sent.strip()
            # Filter too-short or too-long sentences
            if 20 <= len(sent) <= 1000:
                sentences.append(sent)
                if len(sentences) >= max_sentences:
                    break
        if len(sentences) >= max_sentences:
            break

    logger.info("Collected %d sentences.", len(sentences))
    return sentences


def generate_ner_labels(
    sentences: list[str],
    device: str = "cuda",
    batch_size: int = 128,
) -> list[list[dict[str, Any]]]:
    """Run batched NER inference and return raw pipeline outputs per sentence."""
    logger.info("Loading NER model: %s", NER_MODEL_NAME)
    ner_tokenizer = AutoTokenizer.from_pretrained(NER_MODEL_NAME)
    ner_model = AutoModelForTokenClassification.from_pretrained(NER_MODEL_NAME)
    ner_pipeline = pipeline(
        "ner",
        model=ner_model,
        tokenizer=ner_tokenizer,
        device=device,
        aggregation_strategy="none",
    )

    logger.info("Running NER inference on %d sentences ...", len(sentences))
    all_ner_outputs: list[list[dict[str, Any]]] = []
    for i in tqdm(range(0, len(sentences), batch_size), desc="NER inference"):
        batch = sentences[i : i + batch_size]
        results = ner_pipeline(batch, batch_size=len(batch))
        # pipeline returns list[list[dict]] when given a list input
        all_ner_outputs.extend(results)

    return all_ner_outputs


def ner_pipeline_output_to_word_labels(
    ner_output: list[dict[str, Any]],
) -> list[tuple[str, int]]:
    """Convert NER pipeline output to (word, label_id) pairs.

    The NER pipeline with aggregation_strategy="none" returns one entry per
    wordpiece token. We merge subword tokens back into words and keep the label
    of the first subword piece for each word.
    """
    words: list[tuple[str, int]] = []
    for token_info in ner_output:
        word = token_info["word"]
        label_str = token_info["entity"]
        label_id = NER_LABEL2ID.get(label_str, 0)

        if word.startswith("##"):
            # Continuation subword — merge into previous word
            if words:
                prev_word, prev_label = words[-1]
                words[-1] = (prev_word + word[2:], prev_label)
        else:
            words.append((word, label_id))

    return words


def generate_sentiment_labels(
    sentences: list[str],
    device: str = "cuda",
    batch_size: int = 256,
) -> list[int]:
    """Run batched sentiment inference and return 0/1 labels."""
    logger.info("Loading sentiment model: %s", SENTIMENT_MODEL_NAME)
    sent_tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL_NAME)
    sent_model = AutoModelForSequenceClassification.from_pretrained(
        SENTIMENT_MODEL_NAME
    )
    sent_pipeline = pipeline(
        "sentiment-analysis",
        model=sent_model,
        tokenizer=sent_tokenizer,
        device=device,
        truncation=True,
        max_length=512,
    )

    logger.info("Running sentiment inference on %d sentences ...", len(sentences))
    labels: list[int] = []
    for i in tqdm(range(0, len(sentences), batch_size), desc="Sentiment inference"):
        batch = sentences[i : i + batch_size]
        results = sent_pipeline(batch, batch_size=len(batch))
        for r in results:
            labels.append(SENTIMENT_LABEL2ID[r["label"]])

    return labels


def build_corpus(
    output_dir: str,
    max_sentences: int = 500_000,
    device: str = "cuda",
    num_articles: int | None = None,
) -> Dataset:
    """Full pipeline: download, split, label, save."""
    # Step 1: Download Wikipedia
    wiki = download_wikipedia(num_articles=num_articles)

    # Step 2: Split into sentences
    sentences = split_into_sentences(wiki, max_sentences=max_sentences)

    # Step 3: Generate NER silver labels
    ner_outputs = generate_ner_labels(sentences, device=device)
    ner_tags_per_sentence: list[list[int]] = []
    for ner_out in ner_outputs:
        word_labels = ner_pipeline_output_to_word_labels(ner_out)
        ner_tags_per_sentence.append([label for _, label in word_labels])

    # Step 4: Generate sentiment silver labels
    sentiment_labels = generate_sentiment_labels(sentences, device=device)

    # Step 5: Build HuggingFace Dataset
    logger.info("Building dataset ...")
    ds = Dataset.from_dict(
        {
            "text": sentences,
            "ner_tags": ner_tags_per_sentence,
            "sentiment": sentiment_labels,
        }
    )

    # Add a sequential index for NSP pair sampling
    ds = ds.add_column("idx", list(range(len(ds))))

    # Train/validation split (fixed 100K validation, rest for training)
    val_size = min(100_000, len(ds) // 5)  # cap at 20% for small corpora
    ds_split = ds.train_test_split(test_size=val_size, seed=SEED)
    ds_split["validation"] = ds_split.pop("test")

    # Step 6: Save to disk
    logger.info("Saving dataset to %s", output_dir)
    ds_split.save_to_disk(output_dir)
    logger.info(
        "Done. Train: %d, Validation: %d",
        len(ds_split["train"]),
        len(ds_split["validation"]),
    )

    return ds_split


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the shared corpus for Experiment 1B."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the processed dataset.",
    )
    parser.add_argument(
        "--max_sentences",
        type=int,
        default=600_000,
        help="Maximum number of sentences to collect.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for model inference (cuda or cpu).",
    )
    parser.add_argument(
        "--num_articles",
        type=int,
        default=None,
        help="Limit the number of Wikipedia articles to process (for debugging).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    build_corpus(
        output_dir=args.output_dir,
        max_sentences=args.max_sentences,
        device=args.device,
        num_articles=args.num_articles,
    )


if __name__ == "__main__":
    main()
