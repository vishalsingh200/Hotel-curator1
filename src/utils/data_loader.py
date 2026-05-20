"""
Data loading and preprocessing utilities for hotel review corpus.
"""

import pandas as pd
import numpy as np
import re
import os
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


def load_tripadvisor_reviews(data_path: str) -> pd.DataFrame:
    """
    Load TripAdvisor hotel reviews dataset.
    Expected columns: Review, Rating (1-5 stars)
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. "
            "Download from: https://www.kaggle.com/datasets/andrewmvd/trip-advisor-hotel-reviews"
        )

    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} reviews from {data_path}")

    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]
    col_map = {}
    for col in df.columns:
        if "review" in col:
            col_map[col] = "review"
        elif "rating" in col:
            col_map[col] = "rating"
    df = df.rename(columns=col_map)

    # Validate
    if "review" not in df.columns:
        raise ValueError(f"No review column found. Columns: {list(df.columns)}")

    df = df.dropna(subset=["review"])
    df["review"] = df["review"].astype(str)

    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    # Assign synthetic hotel IDs (dataset has no hotel_id column)
    # In production, you'd cluster by hotel name or use a real ID field
    np.random.seed(42)
    n_hotels = max(100, len(df) // 20)  # ~20 reviews per hotel on average
    df["hotel_id"] = np.random.randint(1, n_hotels + 1, size=len(df))
    df["review_id"] = range(len(df))

    logger.info(f"Assigned {n_hotels} synthetic hotel IDs")
    return df


def split_into_sentences(text: str) -> List[str]:
    """Simple sentence splitter that handles common review patterns."""
    # Handle common abbreviations
    text = re.sub(r"\b(Mr|Mrs|Dr|St|Ave|Blvd|etc)\.", r"\1<DOT>", text)
    # Split on sentence boundaries
    sentences = re.split(r"(?<=[.!?])\s+", text)
    # Restore dots
    sentences = [s.replace("<DOT>", ".").strip() for s in sentences]
    # Filter very short fragments
    return [s for s in sentences if len(s.split()) >= 3]


def create_sentence_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Explode reviews into sentence-level corpus."""
    records = []
    for _, row in df.iterrows():
        sentences = split_into_sentences(row["review"])
        for sent_idx, sent in enumerate(sentences):
            rec = {
                "review_id": row["review_id"],
                "hotel_id": row["hotel_id"],
                "sentence_idx": sent_idx,
                "sentence": sent,
            }
            if "rating" in row:
                rec["review_rating"] = row["rating"]
            records.append(rec)

    sent_df = pd.DataFrame(records)
    sent_df["sentence_id"] = range(len(sent_df))
    logger.info(f"Created sentence corpus: {len(sent_df):,} sentences from {len(df):,} reviews")
    return sent_df


def basic_text_stats(df: pd.DataFrame, text_col: str = "review") -> Dict:
    """Compute basic corpus statistics for EDA."""
    texts = df[text_col].dropna()
    word_counts = texts.apply(lambda x: len(x.split()))
    char_counts = texts.apply(len)

    stats = {
        "n_reviews": len(texts),
        "avg_words": round(word_counts.mean(), 1),
        "median_words": round(word_counts.median(), 1),
        "p10_words": round(word_counts.quantile(0.10), 1),
        "p90_words": round(word_counts.quantile(0.90), 1),
        "avg_chars": round(char_counts.mean(), 1),
        "min_words": int(word_counts.min()),
        "max_words": int(word_counts.max()),
    }

    if "rating" in df.columns:
        stats["rating_distribution"] = df["rating"].value_counts().sort_index().to_dict()
        stats["avg_rating"] = round(df["rating"].mean(), 2)

    if "hotel_id" in df.columns:
        hotel_counts = df.groupby("hotel_id").size()
        stats["n_hotels"] = len(hotel_counts)
        stats["avg_reviews_per_hotel"] = round(hotel_counts.mean(), 1)
        stats["median_reviews_per_hotel"] = round(hotel_counts.median(), 1)

    return stats


def load_or_create_sample(
    data_path: str,
    sample_path: str,
    n_reviews: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Load full dataset or fall back to a reproducible sample."""
    if Path(sample_path).exists():
        logger.info(f"Loading cached sample from {sample_path}")
        return pd.read_csv(sample_path)

    df = load_tripadvisor_reviews(data_path)
    sample = df.sample(min(n_reviews, len(df)), random_state=seed).reset_index(drop=True)
    sample.to_csv(sample_path, index=False)
    logger.info(f"Saved {len(sample):,}-review sample to {sample_path}")
    return sample
