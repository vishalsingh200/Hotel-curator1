"""
End-to-end pipeline for Hotel Curator.

Usage:
  # Full pipeline (requires Kaggle dataset + Anthropic API key for LLM labels)
  python pipeline.py --data data/raw/tripadvisor_reviews.csv

  # Demo mode (generates synthetic labels, no API key needed)
  python pipeline.py --demo

  # Skip labeling, re-use existing labeled data
  python pipeline.py --data data/raw/tripadvisor_reviews.csv --skip-labeling

Steps:
  1. Load & preprocess reviews
  2. Sentence segmentation
  3. Weak supervision (keyword labels)
  4. LLM gold labeling (or synthetic in demo mode)
  5. Train classifiers
  6. Evaluate (cross-validation)
  7. Predict on full corpus
  8. Aggregate to hotel tiers
  9. Save all outputs
"""

import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


def parse_args():
    p = argparse.ArgumentParser(description="Hotel Curator pipeline")
    p.add_argument("--data", default="data/raw/tripadvisor_reviews.csv",
                   help="Path to TripAdvisor CSV")
    p.add_argument("--demo", action="store_true",
                   help="Run in demo mode with synthetic labels (no API key needed)")
    p.add_argument("--skip-labeling", action="store_true",
                   help="Skip LLM labeling, reuse data/labeled/gold_labels.csv")
    p.add_argument("--n-sample", type=int, default=5000,
                   help="Number of reviews to sample for the pipeline")
    p.add_argument("--n-label", type=int, default=2000,
                   help="Number of sentences to LLM-label")
    p.add_argument("--model-dir", default="models/artifacts",
                   help="Where to save/load model artifacts")
    p.add_argument("--output-dir", default="data/processed",
                   help="Where to save processed data")
    p.add_argument("--no-cv", action="store_true",
                   help="Skip cross-validation (faster)")
    return p.parse_args()


def run_pipeline(args):
    from src.utils.data_loader import (
        load_tripadvisor_reviews, create_sentence_corpus,
        basic_text_stats, load_or_create_sample,
    )
    from src.extraction.labeling import (
        apply_weak_labels, create_gold_labels,
        generate_synthetic_gold_labels, compute_agreement,
    )
    from src.extraction.model import train_all_classifiers, predict_corpus
    from src.aggregation.tiering import aggregate_all_hotels

    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path("data/labeled").mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load reviews ──────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1: Loading reviews")
    logger.info("=" * 60)

    sample_path = "data/processed/reviews_sample.csv"

    if args.demo:
        # Generate synthetic reviews for demo
        logger.info("DEMO MODE: Generating synthetic reviews")
        reviews_df = _generate_demo_reviews(n=min(args.n_sample, 500))
        reviews_df.to_csv(sample_path, index=False)
    else:
        reviews_df = load_or_create_sample(
            args.data, sample_path, n_reviews=args.n_sample
        )

    stats = basic_text_stats(reviews_df)
    logger.info(f"Corpus stats: {json.dumps(stats, indent=2)}")

    # Save EDA stats
    with open(f"{args.output_dir}/corpus_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # ── Step 2: Sentence segmentation ────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2: Sentence segmentation")
    logger.info("=" * 60)

    sent_df = create_sentence_corpus(reviews_df)
    sent_df.to_csv(f"{args.output_dir}/sentences.csv", index=False)
    logger.info(f"Sentences saved: {len(sent_df):,}")

    # ── Step 3: Weak supervision ──────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3: Weak supervision (keyword labels)")
    logger.info("=" * 60)

    sent_df = apply_weak_labels(sent_df)

    # ── Step 4: Gold labeling ─────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 4: Gold labeling")
    logger.info("=" * 60)

    gold_path = "data/labeled/gold_labels.csv"

    if args.skip_labeling and Path(gold_path).exists():
        logger.info(f"Loading existing gold labels from {gold_path}")
        labeled_df = pd.read_csv(gold_path)

    elif args.demo:
        logger.info("DEMO: Generating synthetic gold labels")
        from src.extraction.labeling import generate_synthetic_gold_labels
        labeled_df = generate_synthetic_gold_labels(sent_df)
        labeled_df.to_csv(gold_path, index=False)

    else:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            logger.warning(
                "ANTHROPIC_API_KEY not set — falling back to synthetic labels. "
                "Set the env var for real LLM labels."
            )
            from src.extraction.labeling import generate_synthetic_gold_labels
            labeled_df = generate_synthetic_gold_labels(sent_df)
        else:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            labeled_df = create_gold_labels(
                sent_df, client, n_sample=args.n_label
            )

        labeled_df.to_csv(gold_path, index=False)
        logger.info(f"Gold labels saved: {len(labeled_df):,} rows")

    # Compute agreement
    try:
        agreement_df = compute_agreement(labeled_df)
        agreement_df.to_csv(f"{args.output_dir}/label_agreement.csv", index=False)
        logger.info(f"Label agreement:\n{agreement_df.to_string(index=False)}")
    except Exception as e:
        logger.warning(f"Could not compute agreement: {e}")

    # ── Step 5 & 6: Train + evaluate ──────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 5-6: Training & evaluating classifiers")
    logger.info("=" * 60)

    classifiers, eval_df = train_all_classifiers(
        labeled_df,
        model_dir=args.model_dir,
        run_cv=not args.no_cv,
    )

    if not eval_df.empty:
        eval_df.to_csv(f"{args.output_dir}/eval_results.csv", index=False)
        logger.info(f"Evaluation results:\n{eval_df[['attribute','accuracy','cohen_kappa']].to_string(index=False)}")

    # ── Step 7: Predict full corpus ───────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 7: Predicting on full sentence corpus")
    logger.info("=" * 60)

    predicted_df = predict_corpus(sent_df, classifiers)
    predicted_df.to_csv(f"{args.output_dir}/predictions.csv", index=False)
    logger.info(f"Predictions saved: {len(predicted_df):,} sentences")

    # ── Step 8: Aggregate to hotel tiers ─────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 8: Aggregating to hotel tiers")
    logger.info("=" * 60)

    hotel_df = aggregate_all_hotels(predicted_df)

    # Serialize evidence lists to JSON strings for CSV storage
    from src.extraction.attributes import ATTRIBUTES as ATTR_LIST
    for attr in ATTR_LIST:
        col = f"{attr.label}_evidence"
        if col in hotel_df.columns:
            hotel_df[col] = hotel_df[col].apply(json.dumps)

    hotel_df.to_csv(f"{args.output_dir}/hotel_tiers.csv", index=False)
    logger.info(f"Hotel tiers saved: {len(hotel_df):,} hotels")

    # Summary report
    _print_summary(hotel_df)

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE ✓")
    logger.info(f"  Outputs in: {args.output_dir}/")
    logger.info(f"  Models in:  {args.model_dir}/")
    logger.info("=" * 60)

    return hotel_df


def _print_summary(hotel_df: pd.DataFrame) -> None:
    from src.extraction.attributes import ATTRIBUTES as ATTR_LIST

    logger.info("\n── TIER DISTRIBUTION SUMMARY ──")
    logger.info(f"Overall: {hotel_df['overall_tier'].value_counts().to_dict()}")
    for attr in ATTR_LIST:
        col = f"{attr.label}_tier"
        if col in hotel_df.columns:
            dist = hotel_df[col].value_counts().to_dict()
            logger.info(f"  {attr.label:20s}: {dist}")


def _generate_demo_reviews(n: int = 500) -> pd.DataFrame:
    """Generate synthetic review data for demo/CI purposes."""
    import random
    import numpy as np

    random.seed(42)
    np.random.seed(42)

    TEMPLATES = [
        "The room was {clean_adj} and {size_adj}. The staff were {staff_adj} and very {helpful_adj}.",
        "WiFi was {wifi_adj} throughout the stay. Location is {loc_adj} — {loc_detail}.",
        "Really {overall_adj} hotel. The bed was {bed_adj} and I slept {sleep_adv}.",
        "Noise from the street was {noise_adj}. The bathroom was {bath_adj}.",
        "Check-in was {checkin_adj}. Staff very {staff_adj}. Would {rec} recommend.",
        "Couldn't connect to the WiFi properly. {wifi_complaint}.",
        "Great location — {loc_detail}. Would definitely stay again.",
        "The cleaning staff were {clean_sentiment}. Room always {clean_adj}.",
        "Had issues with {issue}. Management was {mgmt_adj} about resolving it.",
        "Perfect for a business trip — {biz_feature}.",
    ]

    clean_adj = ["spotless", "very clean", "fairly clean", "a bit dusty", "dirty", "filthy"]
    size_adj = ["spacious", "cozy", "small but functional", "tiny", "large"]
    staff_adj = ["incredibly friendly", "helpful", "professional", "rude", "indifferent", "cold"]
    helpful_adj = ["accommodating", "responsive", "slow", "efficient"]
    wifi_adj = ["fast", "reliable", "decent", "spotty", "extremely slow", "non-existent"]
    loc_adj = ["excellent", "great", "convenient", "a bit out of the way", "terrible"]
    loc_detail = ["walking distance to the train station", "near lots of restaurants",
                  "far from everything", "steps from the beach", "15 min metro to center"]
    overall_adj = ["wonderful", "pleasant", "average", "disappointing", "terrible"]
    bed_adj = ["incredibly comfortable", "decent", "lumpy", "hard", "perfect"]
    sleep_adv = ["soundly", "well", "poorly", "terribly"]
    noise_adj = ["not noticeable", "manageable", "quite loud", "unbearable", "constant"]
    bath_adj = ["modern and spotless", "functional", "outdated but clean", "dirty", "moldy"]
    checkin_adj = ["smooth and quick", "efficient", "slow", "chaotic"]
    rec = ["definitely", "happily", "not", "never"]
    wifi_complaint = ["Couldn't work remotely at all", "Had to use mobile data",
                      "This was a major issue for me"]
    clean_sentiment = ["thorough", "diligent", "excellent", "inconsistent", "unreliable"]
    issue = ["noisy neighbors", "broken AC", "dirty towels", "slow room service"]
    mgmt_adj = ["excellent", "responsive", "dismissive", "helpful", "unhelpful"]
    biz_feature = ["fast WiFi", "great desk setup", "quiet room", "good location for meetings"]

    reviews = []
    n_hotels = max(10, n // 15)
    hotel_ids = list(range(1, n_hotels + 1))

    for i in range(n):
        template = random.choice(TEMPLATES)
        try:
            text = template.format(
                clean_adj=random.choice(clean_adj),
                size_adj=random.choice(size_adj),
                staff_adj=random.choice(staff_adj),
                helpful_adj=random.choice(helpful_adj),
                wifi_adj=random.choice(wifi_adj),
                loc_adj=random.choice(loc_adj),
                loc_detail=random.choice(loc_detail),
                overall_adj=random.choice(overall_adj),
                bed_adj=random.choice(bed_adj),
                sleep_adv=random.choice(sleep_adv),
                noise_adj=random.choice(noise_adj),
                bath_adj=random.choice(bath_adj),
                checkin_adj=random.choice(checkin_adj),
                rec=random.choice(rec),
                wifi_complaint=random.choice(wifi_complaint),
                clean_sentiment=random.choice(clean_sentiment),
                issue=random.choice(issue),
                mgmt_adj=random.choice(mgmt_adj),
                biz_feature=random.choice(biz_feature),
            )
        except KeyError:
            text = "The hotel was generally acceptable."

        reviews.append({
            "review": text,
            "rating": random.choice([1, 2, 3, 4, 4, 5, 5, 5]),
            "review_id": i,
            "hotel_id": random.choice(hotel_ids),
        })

    return pd.DataFrame(reviews)


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
