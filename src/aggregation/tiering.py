"""
Aggregation of sentence-level predictions into hotel-level tier ratings.

Tiering scheme: Elite / Superior / Premium / Fail
  Elite    → top ~20% of hotels (score ≥ attr threshold, ≥ min_evidence)
  Superior → score between superior and elite threshold
  Premium  → score between premium and superior threshold
  Fail     → score below premium threshold OR predominantly negative
  Unknown  → insufficient evidence (< min_evidence relevant sentences)

Scoring logic:
  For each hotel × attribute:
    1. Collect sentences predicted as non-irrelevant
    2. Compute sentiment_score = mean of {negative:0, neutral:0.5, positive:1}
       weighted by model confidence
    3. Apply minimum evidence threshold
    4. Map score to tier

Design choices documented in WRITEUP.md:
  - Confidence-weighted mean (not raw majority vote) reduces the impact of
    borderline sentences on the aggregate.
  - Low-evidence hotels get "Unknown" tier — we never fabricate signal.
  - Evidence sentences are the top-K highest-confidence sentences that
    drove the tier assignment.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.extraction.attributes import (
    ATTRIBUTES, ATTRIBUTE_MAP, ATTRIBUTE_LABELS,
    CLASS_IRRELEVANT, CLASS_NEGATIVE, CLASS_NEUTRAL, CLASS_POSITIVE,
    CLASS_SCORE,
)

logger = logging.getLogger(__name__)

# ─── Tier constants ────────────────────────────────────────────────────────────

TIER_ELITE = "Elite"
TIER_SUPERIOR = "Superior"
TIER_PREMIUM = "Premium"
TIER_FAIL = "Fail"
TIER_UNKNOWN = "Unknown"

TIER_ORDER = [TIER_FAIL, TIER_PREMIUM, TIER_SUPERIOR, TIER_ELITE, TIER_UNKNOWN]
TIER_RANK = {t: i for i, t in enumerate(TIER_ORDER)}


# ─── Score → Tier mapping ─────────────────────────────────────────────────────

def score_to_tier(
    score: float,
    n_evidence: int,
    attr_label: str,
) -> str:
    """
    Map a [0, 1] sentiment score to a tier, given evidence count.

    Args:
        score: confidence-weighted sentiment score (0=all negative, 1=all positive)
        n_evidence: number of relevant sentences used
        attr_label: attribute slug (to look up thresholds)

    Returns:
        One of: Elite / Superior / Premium / Fail / Unknown
    """
    attr = ATTRIBUTE_MAP[attr_label]

    if n_evidence < attr.min_evidence:
        return TIER_UNKNOWN

    if score >= attr.elite_threshold:
        return TIER_ELITE
    elif score >= attr.superior_threshold:
        return TIER_SUPERIOR
    elif score >= attr.premium_threshold:
        return TIER_PREMIUM
    else:
        return TIER_FAIL


# ─── Per-hotel attribute aggregation ─────────────────────────────────────────

def aggregate_hotel_attribute(
    sentences: pd.DataFrame,
    attr_label: str,
    top_k_evidence: int = 5,
) -> Dict:
    """
    Aggregate sentence-level predictions for one hotel × attribute.

    Args:
        sentences: rows from predicted corpus for a single hotel
        attr_label: attribute slug
        top_k_evidence: number of top sentences to surface as evidence

    Returns dict with: score, tier, n_evidence, evidence_sentences, raw_counts
    """
    pred_col = f"pred_{attr_label}"
    conf_col = f"conf_{attr_label}"

    if pred_col not in sentences.columns:
        return {"tier": TIER_UNKNOWN, "score": None, "n_evidence": 0, "evidence": []}

    # Relevant sentences only
    relevant = sentences[sentences[pred_col] != CLASS_IRRELEVANT].copy()
    n_evidence = len(relevant)

    if n_evidence == 0:
        return {
            "tier": TIER_UNKNOWN,
            "score": None,
            "n_evidence": 0,
            "n_positive": 0,
            "n_negative": 0,
            "n_neutral": 0,
            "evidence": [],
        }

    # Confidence-weighted sentiment score
    relevant["_class_score"] = relevant[pred_col].map(CLASS_SCORE)
    relevant["_weight"] = relevant[conf_col].clip(0.5, 1.0)  # floor weight at 0.5

    weighted_score = (
        (relevant["_class_score"] * relevant["_weight"]).sum()
        / relevant["_weight"].sum()
    )

    tier = score_to_tier(weighted_score, n_evidence, attr_label)

    # Class counts
    counts = relevant[pred_col].value_counts()
    n_pos = int(counts.get(CLASS_POSITIVE, 0))
    n_neg = int(counts.get(CLASS_NEGATIVE, 0))
    n_neu = int(counts.get(CLASS_NEUTRAL, 0))

    # Evidence: top-K sentences sorted by confidence, prefer positive for
    # Elite/Superior and negative for Fail
    if tier in (TIER_ELITE, TIER_SUPERIOR):
        evidence_pool = relevant[relevant[pred_col] == CLASS_POSITIVE]
        if len(evidence_pool) < top_k_evidence:
            # Fall back to any relevant
            evidence_pool = relevant
    elif tier == TIER_FAIL:
        evidence_pool = relevant[relevant[pred_col] == CLASS_NEGATIVE]
        if len(evidence_pool) < top_k_evidence:
            evidence_pool = relevant
    else:
        evidence_pool = relevant

    top_evidence = (
        evidence_pool
        .nlargest(top_k_evidence, conf_col)["sentence"]
        .tolist()
    )

    return {
        "tier": tier,
        "score": round(float(weighted_score), 4),
        "n_evidence": n_evidence,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_neutral": n_neu,
        "evidence": top_evidence,
    }


# ─── Full hotel aggregation ───────────────────────────────────────────────────

def aggregate_all_hotels(
    predicted_df: pd.DataFrame,
    top_k_evidence: int = 5,
) -> pd.DataFrame:
    """
    Aggregate sentence predictions into hotel-level tier ratings for all attributes.

    Returns a DataFrame with one row per hotel and columns:
        hotel_id, n_reviews,
        {attr}_tier, {attr}_score, {attr}_n_evidence, {attr}_evidence (JSON list),
        overall_tier
    """
    rows = []

    hotel_groups = predicted_df.groupby("hotel_id")
    logger.info(f"Aggregating {len(hotel_groups)} hotels ...")

    for hotel_id, hotel_df in hotel_groups:
        row = {
            "hotel_id": hotel_id,
            "n_reviews": hotel_df["review_id"].nunique(),
            "n_sentences": len(hotel_df),
        }

        tier_scores = []

        for attr in ATTRIBUTES:
            result = aggregate_hotel_attribute(hotel_df, attr.label, top_k_evidence)
            row[f"{attr.label}_tier"] = result["tier"]
            row[f"{attr.label}_score"] = result["score"]
            row[f"{attr.label}_n_evidence"] = result["n_evidence"]
            row[f"{attr.label}_n_positive"] = result.get("n_positive", 0)
            row[f"{attr.label}_n_negative"] = result.get("n_negative", 0)
            row[f"{attr.label}_evidence"] = result["evidence"]

            if result["tier"] != TIER_UNKNOWN:
                tier_scores.append(TIER_RANK[result["tier"]])

        # Overall hotel tier: conservative (min of known attribute tiers)
        # Unknown attributes don't penalize the hotel.
        if tier_scores:
            min_rank = min(tier_scores)
            row["overall_tier"] = TIER_ORDER[min_rank]
        else:
            row["overall_tier"] = TIER_UNKNOWN

        rows.append(row)

    result_df = pd.DataFrame(rows)
    logger.info(f"Aggregation complete: {len(result_df)} hotels")
    _log_tier_distribution(result_df)
    return result_df


def _log_tier_distribution(hotel_df: pd.DataFrame) -> None:
    """Log overall tier distribution for sanity check."""
    dist = hotel_df["overall_tier"].value_counts().to_dict()
    logger.info(f"Overall tier distribution: {dist}")
    for attr in ATTRIBUTES:
        col = f"{attr.label}_tier"
        if col in hotel_df.columns:
            attr_dist = hotel_df[col].value_counts().to_dict()
            logger.info(f"  {attr.label}: {attr_dist}")


# ─── Evidence API helper ──────────────────────────────────────────────────────

def get_hotel_attributes(
    hotel_id: int,
    hotel_df: pd.DataFrame,
    predicted_df: pd.DataFrame,
    top_k_evidence: int = 5,
) -> Optional[Dict]:
    """
    Return full attribute breakdown for a single hotel.
    Used by the inference API.
    """
    hotel_row = hotel_df[hotel_df["hotel_id"] == hotel_id]
    if hotel_row.empty:
        return None

    hotel_sentences = predicted_df[predicted_df["hotel_id"] == hotel_id]

    attributes = {}
    for attr in ATTRIBUTES:
        result = aggregate_hotel_attribute(hotel_sentences, attr.label, top_k_evidence)
        attributes[attr.label] = {
            "name": attr.name,
            "type": attr.attr_type,
            "tier": result["tier"],
            "score": result["score"],
            "n_evidence": result["n_evidence"],
            "evidence": result["evidence"],
            "counts": {
                "positive": result.get("n_positive", 0),
                "negative": result.get("n_negative", 0),
                "neutral": result.get("n_neutral", 0),
            },
        }

    # Overall tier (conservative)
    known_tiers = [v["tier"] for v in attributes.values() if v["tier"] != TIER_UNKNOWN]
    overall = (
        TIER_ORDER[min(TIER_RANK[t] for t in known_tiers)]
        if known_tiers
        else TIER_UNKNOWN
    )

    return {
        "hotel_id": hotel_id,
        "n_reviews": len(predicted_df[predicted_df["hotel_id"] == hotel_id]["review_id"].unique()),
        "overall_tier": overall,
        "attributes": attributes,
    }
