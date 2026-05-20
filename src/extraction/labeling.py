"""
Labeling pipeline using zero-shot LLM classification + weak supervision.

Strategy (justified in WRITEUP.md):
  1. Keyword-based weak labels (fast, recall-oriented, many false positives)
  2. LLM zero-shot classification for sampled sentences (precision anchor)
  3. Agreement filtering to build a clean training set

This hybrid avoids the cost of full LLM annotation while giving us
calibrated signal beyond simple keyword matching.
"""

import re
import json
import time
import logging
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

from src.extraction.attributes import (
    AttributeSpec, ATTRIBUTES, CLASS_IRRELEVANT,
    CLASS_NEGATIVE, CLASS_NEUTRAL, CLASS_POSITIVE,
)

logger = logging.getLogger(__name__)


# ─── Weak Supervision (Keyword Matching) ──────────────────────────────────────

def keyword_label(sentence: str, attr: AttributeSpec) -> int:
    """
    Heuristic keyword labeler.
    Returns: CLASS_IRRELEVANT | CLASS_NEGATIVE | CLASS_NEUTRAL | CLASS_POSITIVE
    """
    s = sentence.lower()

    has_neutral = any(kw in s for kw in attr.neutral_keywords)
    has_positive = any(kw in s for kw in attr.positive_keywords)
    has_negative = any(kw in s for kw in attr.negative_keywords)

    if not (has_neutral or has_positive or has_negative):
        return CLASS_IRRELEVANT

    if has_positive and not has_negative:
        return CLASS_POSITIVE
    if has_negative and not has_positive:
        return CLASS_NEGATIVE
    if has_positive and has_negative:
        return CLASS_NEUTRAL   # conflicting signals → mixed
    if has_neutral:
        return CLASS_NEUTRAL

    return CLASS_IRRELEVANT


def apply_weak_labels(sentences: pd.DataFrame) -> pd.DataFrame:
    """Apply keyword-based weak labels to entire sentence corpus."""
    df = sentences.copy()
    for attr in ATTRIBUTES:
        col = f"weak_{attr.label}"
        df[col] = df["sentence"].apply(lambda s: keyword_label(s, attr))

    # Relevance flag: at least one attribute triggered
    attr_cols = [f"weak_{a.label}" for a in ATTRIBUTES]
    df["any_relevant"] = (df[attr_cols] != CLASS_IRRELEVANT).any(axis=1)

    relevant_count = df["any_relevant"].sum()
    logger.info(
        f"Weak labels: {relevant_count:,}/{len(df):,} sentences flagged as "
        f"relevant ({100*relevant_count/len(df):.1f}%)"
    )
    return df


# ─── LLM-based Zero-Shot Labeling ─────────────────────────────────────────────

LLM_PROMPT_TEMPLATE = """You are labeling hotel review sentences for a machine learning training dataset.

For each sentence, classify its sentiment for the following attributes:
{attribute_list}

For each attribute, output EXACTLY one of: positive, negative, neutral, irrelevant
- positive: sentence explicitly praises the attribute
- negative: sentence explicitly criticizes the attribute  
- neutral: sentence mentions the attribute without clear positive/negative sentiment, OR is a factual observation
- irrelevant: sentence does not mention this attribute at all

Sentence: "{sentence}"

Respond with a JSON object ONLY. Example:
{{"cleanliness": "positive", "staff_service": "irrelevant", "wifi": "irrelevant", "noise": "neutral", "location": "positive"}}

Rules:
- Be conservative with positive/negative — only label as such when clearly expressed
- Label irrelevant when you're not sure if the attribute is even discussed
- Return ONLY the JSON, no explanation
"""

LABEL_TO_INT = {
    "irrelevant": CLASS_IRRELEVANT,
    "negative": CLASS_NEGATIVE,
    "neutral": CLASS_NEUTRAL,
    "positive": CLASS_POSITIVE,
}


def build_llm_prompt(sentence: str) -> str:
    attr_list = "\n".join(
        f"- {a.label}: {a.description}" for a in ATTRIBUTES
    )
    return LLM_PROMPT_TEMPLATE.format(
        attribute_list=attr_list,
        sentence=sentence,
    )


def parse_llm_response(response_text: str) -> Optional[Dict[str, int]]:
    """Parse JSON response from LLM into int label dict."""
    try:
        # Strip markdown code fences if present
        text = re.sub(r"```json|```", "", response_text).strip()
        raw = json.loads(text)
        result = {}
        for attr in ATTRIBUTES:
            val = raw.get(attr.label, "irrelevant").lower().strip()
            result[attr.label] = LABEL_TO_INT.get(val, CLASS_IRRELEVANT)
        return result
    except (json.JSONDecodeError, AttributeError) as e:
        logger.warning(f"Failed to parse LLM response: {e}\nRaw: {response_text[:200]}")
        return None


def llm_label_batch(
    sentences: List[str],
    api_client,   # anthropic.Anthropic() client
    model: str = "claude-sonnet-4-20250514",
    sleep_between: float = 0.1,
) -> List[Optional[Dict[str, int]]]:
    """
    Label a batch of sentences using the Anthropic API.
    api_client: anthropic.Anthropic() instance
    """
    results = []
    for i, sent in enumerate(sentences):
        try:
            response = api_client.messages.create(
                model=model,
                max_tokens=200,
                messages=[{"role": "user", "content": build_llm_prompt(sent)}],
            )
            text = response.content[0].text
            parsed = parse_llm_response(text)
            results.append(parsed)
        except Exception as e:
            logger.error(f"LLM labeling error at sentence {i}: {e}")
            results.append(None)

        if sleep_between:
            time.sleep(sleep_between)

    return results


def create_gold_labels(
    sentences_df: pd.DataFrame,
    api_client,
    n_sample: int = 2000,
    seed: int = 42,
    model: str = "claude-sonnet-4-20250514",
) -> pd.DataFrame:
    """
    Sample relevant sentences and obtain LLM gold labels.

    Sampling strategy:
    - Oversample from sentences where weak supervision fired (more signal)
    - Include some irrelevant sentences for negative class calibration
    """
    df = sentences_df.copy()

    # 70% from relevant, 30% from irrelevant (to get negative class examples)
    n_relevant = int(n_sample * 0.70)
    n_irrelevant = n_sample - n_relevant

    relevant = df[df["any_relevant"]].sample(
        min(n_relevant, df["any_relevant"].sum()), random_state=seed
    )
    irrelevant = df[~df["any_relevant"]].sample(
        min(n_irrelevant, (~df["any_relevant"]).sum()), random_state=seed + 1
    )

    sample_df = pd.concat([relevant, irrelevant]).reset_index(drop=True)
    logger.info(
        f"LLM labeling {len(sample_df)} sentences "
        f"({len(relevant)} relevant + {len(irrelevant)} irrelevant)"
    )

    labels_list = llm_label_batch(
        sample_df["sentence"].tolist(),
        api_client=api_client,
        model=model,
    )

    # Attach labels
    for attr in ATTRIBUTES:
        col = f"gold_{attr.label}"
        sample_df[col] = [
            lbl[attr.label] if lbl else None for lbl in labels_list
        ]

    # Drop rows where LLM failed
    gold_cols = [f"gold_{a.label}" for a in ATTRIBUTES]
    before = len(sample_df)
    sample_df = sample_df.dropna(subset=gold_cols)
    logger.info(f"Gold labels: {len(sample_df)}/{before} rows succeeded")

    return sample_df


# ─── Agreement Analysis ───────────────────────────────────────────────────────

def compute_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute % agreement between weak supervision and gold labels.
    Used to surface where keyword heuristics are weakest.
    """
    rows = []
    for attr in ATTRIBUTES:
        weak = df[f"weak_{attr.label}"]
        gold = df[f"gold_{attr.label}"]
        mask = gold.notna()
        agree = (weak[mask] == gold[mask]).mean()
        # Agreement ignoring irrelevant (harder, more meaningful)
        rel_mask = mask & (gold != CLASS_IRRELEVANT)
        agree_rel = (weak[rel_mask] == gold[rel_mask]).mean() if rel_mask.sum() > 0 else float("nan")
        rows.append({
            "attribute": attr.label,
            "n_labeled": mask.sum(),
            "agreement_overall": round(agree, 3),
            "agreement_relevant_only": round(agree_rel, 3),
        })
    return pd.DataFrame(rows)


# ─── Synthetic Label Generation (offline/demo mode) ──────────────────────────

def generate_synthetic_gold_labels(sentences_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Fallback for when the API isn't available during testing.
    Generates plausible labels by perturbing weak labels with controlled noise,
    simulating ~75% agreement between weak and gold.
    NOT meant for production — used only for pipeline testing.
    """
    rng = np.random.default_rng(seed)
    df = sentences_df.copy()

    for attr in ATTRIBUTES:
        weak_col = f"weak_{attr.label}"
        gold_col = f"gold_{attr.label}"
        weak = df[weak_col].values.copy()

        # Flip label with 25% probability to simulate noise / LLM corrections
        flip_mask = rng.random(len(weak)) < 0.25
        candidates = [CLASS_IRRELEVANT, CLASS_NEGATIVE, CLASS_NEUTRAL, CLASS_POSITIVE]
        for i in np.where(flip_mask)[0]:
            other = [c for c in candidates if c != weak[i]]
            # Bias flips toward irrelevant (most common correction)
            weights = [0.6, 0.15, 0.15, 0.10]
            weak[i] = rng.choice(candidates, p=weights)

        df[gold_col] = weak.astype(int)

    logger.warning("Using SYNTHETIC gold labels — for pipeline testing only!")
    return df
