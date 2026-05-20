"""
Tests for the hotel curator pipeline.
Run with: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest

from src.extraction.attributes import (
    ATTRIBUTES, ATTRIBUTE_MAP, CLASS_IRRELEVANT, CLASS_NEGATIVE,
    CLASS_NEUTRAL, CLASS_POSITIVE,
)
from src.extraction.labeling import keyword_label, apply_weak_labels
from src.aggregation.tiering import (
    score_to_tier, aggregate_hotel_attribute,
    TIER_ELITE, TIER_SUPERIOR, TIER_PREMIUM, TIER_FAIL, TIER_UNKNOWN,
)
from src.utils.data_loader import split_into_sentences


# ─── Sentence splitter ────────────────────────────────────────────────────────

class TestSentenceSplitter:
    def test_basic_split(self):
        text = "The room was clean. Staff were friendly. WiFi was slow."
        sentences = split_into_sentences(text)
        assert len(sentences) == 3

    def test_single_sentence(self):
        text = "Really great hotel overall"
        sentences = split_into_sentences(text)
        assert len(sentences) == 1

    def test_short_fragments_filtered(self):
        text = "Good. OK. The hotel was clean and the staff were very professional."
        sentences = split_into_sentences(text)
        # "Good." and "OK." are < 3 words and should be filtered
        assert all(len(s.split()) >= 3 for s in sentences)

    def test_empty_string(self):
        sentences = split_into_sentences("")
        assert sentences == []


# ─── Keyword labeling ────────────────────────────────────────────────────────

class TestKeywordLabeler:
    def test_positive_cleanliness(self):
        sent = "The room was absolutely spotless and immaculate."
        label = keyword_label(sent, ATTRIBUTE_MAP["cleanliness"])
        assert label == CLASS_POSITIVE

    def test_negative_cleanliness(self):
        sent = "There was mold in the shower and the floor was filthy."
        label = keyword_label(sent, ATTRIBUTE_MAP["cleanliness"])
        assert label == CLASS_NEGATIVE

    def test_irrelevant_sentence(self):
        sent = "The hotel has a great view of the mountains."
        label = keyword_label(sent, ATTRIBUTE_MAP["wifi"])
        assert label == CLASS_IRRELEVANT

    def test_positive_staff(self):
        sent = "The staff were incredibly friendly and professional."
        label = keyword_label(sent, ATTRIBUTE_MAP["staff_service"])
        assert label == CLASS_POSITIVE

    def test_negative_wifi(self):
        sent = "The WiFi was extremely slow and kept dropping."
        label = keyword_label(sent, ATTRIBUTE_MAP["wifi"])
        assert label == CLASS_NEGATIVE

    def test_mixed_signals_neutral(self):
        sent = "The room was clean but the staff were rude."
        # "rude" is a staff keyword, but no staff positive keyword
        label = keyword_label(sent, ATTRIBUTE_MAP["staff_service"])
        assert label == CLASS_NEGATIVE

    def test_positive_location(self):
        sent = "Great location, just walking distance to the train station."
        label = keyword_label(sent, ATTRIBUTE_MAP["location"])
        assert label == CLASS_POSITIVE


class TestWeakLabels:
    def test_apply_weak_labels_columns(self):
        df = pd.DataFrame({
            "sentence_id": [0, 1, 2],
            "sentence": [
                "The room was spotless.",
                "WiFi was terrible.",
                "Had a nice breakfast.",
            ],
            "review_id": [0, 0, 0],
            "hotel_id": [1, 1, 1],
        })
        result = apply_weak_labels(df)
        for attr in ATTRIBUTES:
            assert f"weak_{attr.label}" in result.columns
        assert "any_relevant" in result.columns

    def test_relevant_flag(self):
        df = pd.DataFrame({
            "sentence_id": [0, 1],
            "sentence": [
                "The room was spotless.",
                "I had breakfast there.",
            ],
            "review_id": [0, 0],
            "hotel_id": [1, 1],
        })
        result = apply_weak_labels(df)
        assert result.loc[0, "any_relevant"] == True   # "spotless" → cleanliness


# ─── Tiering ─────────────────────────────────────────────────────────────────

class TestScoreToTier:
    def test_elite(self):
        assert score_to_tier(0.95, 10, "cleanliness") == TIER_ELITE

    def test_superior(self):
        assert score_to_tier(0.70, 10, "cleanliness") == TIER_SUPERIOR

    def test_premium(self):
        assert score_to_tier(0.50, 10, "cleanliness") == TIER_PREMIUM

    def test_fail(self):
        assert score_to_tier(0.20, 10, "cleanliness") == TIER_FAIL

    def test_unknown_insufficient_evidence(self):
        attr = ATTRIBUTE_MAP["cleanliness"]
        assert score_to_tier(0.95, attr.min_evidence - 1, "cleanliness") == TIER_UNKNOWN

    def test_exactly_at_min_evidence(self):
        attr = ATTRIBUTE_MAP["cleanliness"]
        tier = score_to_tier(0.95, attr.min_evidence, "cleanliness")
        assert tier != TIER_UNKNOWN


class TestAggregateHotelAttribute:
    def _make_sent_df(self, labels, confs=None):
        """Helper: build a minimal predicted sentences DataFrame."""
        if confs is None:
            confs = [0.9] * len(labels)
        return pd.DataFrame({
            "sentence": [f"sentence {i}" for i in range(len(labels))],
            "pred_cleanliness": labels,
            "conf_cleanliness": confs,
        })

    def test_all_positive(self):
        df = self._make_sent_df([CLASS_POSITIVE] * 5)
        result = aggregate_hotel_attribute(df, "cleanliness")
        assert result["tier"] == TIER_ELITE
        assert result["score"] > 0.8

    def test_all_negative(self):
        df = self._make_sent_df([CLASS_NEGATIVE] * 5)
        result = aggregate_hotel_attribute(df, "cleanliness")
        assert result["tier"] == TIER_FAIL
        assert result["score"] < 0.2

    def test_all_irrelevant(self):
        df = self._make_sent_df([CLASS_IRRELEVANT] * 5)
        result = aggregate_hotel_attribute(df, "cleanliness")
        assert result["tier"] == TIER_UNKNOWN
        assert result["n_evidence"] == 0

    def test_mixed_signals(self):
        df = self._make_sent_df(
            [CLASS_POSITIVE, CLASS_POSITIVE, CLASS_NEGATIVE, CLASS_NEUTRAL, CLASS_POSITIVE]
        )
        result = aggregate_hotel_attribute(df, "cleanliness")
        assert result["tier"] in (TIER_SUPERIOR, TIER_PREMIUM, TIER_ELITE)
        assert result["n_evidence"] == 5

    def test_evidence_returned(self):
        df = self._make_sent_df([CLASS_POSITIVE] * 5)
        result = aggregate_hotel_attribute(df, "cleanliness", top_k_evidence=3)
        assert len(result["evidence"]) == 3

    def test_low_evidence_unknown(self):
        attr = ATTRIBUTE_MAP["cleanliness"]
        df = self._make_sent_df([CLASS_POSITIVE] * (attr.min_evidence - 1))
        result = aggregate_hotel_attribute(df, "cleanliness")
        assert result["tier"] == TIER_UNKNOWN


# ─── Integration smoke test ───────────────────────────────────────────────────

class TestIntegration:
    def test_end_to_end_demo(self, tmp_path):
        """Smoke test: run the full pipeline on synthetic data."""
        from pipeline import _generate_demo_reviews
        from src.utils.data_loader import create_sentence_corpus
        from src.extraction.labeling import apply_weak_labels, generate_synthetic_gold_labels
        from src.extraction.model import train_all_classifiers, predict_corpus
        from src.aggregation.tiering import aggregate_all_hotels

        # Generate minimal synthetic data
        reviews = _generate_demo_reviews(n=100)
        assert len(reviews) == 100

        sent_df = create_sentence_corpus(reviews)
        assert len(sent_df) > 0
        assert "sentence" in sent_df.columns

        sent_df = apply_weak_labels(sent_df)
        labeled_df = generate_synthetic_gold_labels(sent_df)

        classifiers, eval_df = train_all_classifiers(
            labeled_df,
            model_dir=str(tmp_path / "models"),
            run_cv=False,
        )
        assert len(classifiers) > 0

        predicted_df = predict_corpus(sent_df, classifiers)
        hotel_df = aggregate_all_hotels(predicted_df)

        assert "overall_tier" in hotel_df.columns
        assert len(hotel_df) > 0
        # All tiers should be valid values
        valid_tiers = {"Elite", "Superior", "Premium", "Fail", "Unknown"}
        assert set(hotel_df["overall_tier"].unique()).issubset(valid_tiers)
