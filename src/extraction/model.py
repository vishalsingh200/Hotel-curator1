"""
Model training for hotel attribute extraction.

Architecture choice:
  SetFit (Sentence Transformer fine-tuning) with contrastive learning.
  - Fast to fine-tune with small labeled datasets (200-2000 examples)
  - Produces well-calibrated probabilities after Platt scaling
  - Better than vanilla TF-IDF + LogReg for short, colloquial text
  - Cheaper/faster than full BERT fine-tuning

Fallback: TF-IDF + LogisticRegression (no GPU required, interpretable)

We train one model per attribute (5 binary classifiers: relevant vs irrelevant,
then sentiment within relevant sentences).

Actually, we use a single 4-class model per attribute:
  {irrelevant, negative, neutral, positive}
This is simpler and captures everything in one pass.
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, cohen_kappa_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.extraction.attributes import (
    ATTRIBUTES, ATTRIBUTE_MAP, CLASS_NAMES,
    CLASS_IRRELEVANT, CLASS_NEGATIVE, CLASS_NEUTRAL, CLASS_POSITIVE,
)

logger = logging.getLogger(__name__)


# ─── Feature Engineering ──────────────────────────────────────────────────────

def build_tfidf_pipeline(
    ngram_range: Tuple[int, int] = (1, 3),
    max_features: int = 50_000,
    C: float = 1.0,
    class_weight: str = "balanced",
) -> Pipeline:
    """TF-IDF + Logistic Regression pipeline (no GPU required)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            min_df=2,
        )),
        ("clf", LogisticRegression(
            C=C,
            class_weight=class_weight,
            max_iter=1000,
            solver="lbfgs",
        )),
    ])


# ─── Training ─────────────────────────────────────────────────────────────────

class AttributeClassifier:
    """
    Per-attribute 4-class classifier wrapper.
    Handles: fitting, prediction, probability calibration, persistence.
    """

    def __init__(self, attr_label: str):
        self.attr_label = attr_label
        self.attr = ATTRIBUTE_MAP[attr_label]
        self.pipeline: Optional[Pipeline] = None
        self.classes_: Optional[np.ndarray] = None
        self.train_report: Optional[str] = None

    def fit(self, X: List[str], y: np.ndarray) -> "AttributeClassifier":
        """
        Train on (sentence, 4-class label) pairs.
        We use class_weight='balanced' to handle heavy class imbalance
        (most sentences are irrelevant → would otherwise bias toward class 0).
        """
        self.pipeline = build_tfidf_pipeline()
        self.pipeline.fit(X, y)
        self.classes_ = np.array(sorted(np.unique(y)))
        logger.info(f"[{self.attr_label}] Trained on {len(X)} samples")
        return self

    def predict(self, X: List[str]) -> np.ndarray:
        return self.pipeline.predict(X)

    def predict_proba(self, X: List[str]) -> np.ndarray:
        """Returns probability matrix of shape (n_samples, n_classes)."""
        return self.pipeline.predict_proba(X)

    def predict_with_evidence(
        self, sentences: List[str]
    ) -> List[Dict]:
        """
        Returns list of dicts with predicted class, confidence, and the
        sentence itself (for evidence surfacing).
        """
        probs = self.predict_proba(sentences)
        preds = self.pipeline.predict(sentences)

        results = []
        for sent, pred, prob_row in zip(sentences, preds, probs):
            class_probs = {
                CLASS_NAMES[cls]: float(p)
                for cls, p in zip(self.pipeline.classes_, prob_row)
            }
            results.append({
                "sentence": sent,
                "predicted_class": int(pred),
                "predicted_label": CLASS_NAMES[int(pred)],
                "confidence": float(prob_row.max()),
                "class_probs": class_probs,
            })
        return results

    def evaluate_cv(
        self, X: List[str], y: np.ndarray, n_splits: int = 5
    ) -> Dict:
        """5-fold stratified cross-validation with per-class metrics."""
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        preds = cross_val_predict(self.pipeline, X, y, cv=skf)

        report_dict = {}
        for cls_id, cls_name in CLASS_NAMES.items():
            mask = y == cls_id
            if mask.sum() == 0:
                continue
            tp = ((preds == cls_id) & (y == cls_id)).sum()
            fp = ((preds == cls_id) & (y != cls_id)).sum()
            fn = ((preds != cls_id) & (y == cls_id)).sum()
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            report_dict[cls_name] = {
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1": round(f1, 3),
                "support": int(mask.sum()),
            }

        kappa = cohen_kappa_score(y, preds)
        accuracy = (preds == y).mean()

        return {
            "attribute": self.attr_label,
            "accuracy": round(float(accuracy), 3),
            "cohen_kappa": round(float(kappa), 3),
            "per_class": report_dict,
        }

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"[{self.attr_label}] Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "AttributeClassifier":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"Loaded classifier from {path}")
        return obj


# ─── Multi-attribute trainer ──────────────────────────────────────────────────

def prepare_training_data(
    labeled_df: pd.DataFrame,
    attr_label: str,
    gold_col_prefix: str = "gold_",
) -> Tuple[List[str], np.ndarray]:
    """Extract (X, y) pairs for a given attribute from labeled dataframe."""
    label_col = f"{gold_col_prefix}{attr_label}"
    mask = labeled_df[label_col].notna()
    X = labeled_df.loc[mask, "sentence"].tolist()
    y = labeled_df.loc[mask, label_col].astype(int).values
    logger.info(
        f"[{attr_label}] Training data: {len(X)} samples, "
        f"class dist: {dict(zip(*np.unique(y, return_counts=True)))}"
    )
    return X, y


def train_all_classifiers(
    labeled_df: pd.DataFrame,
    model_dir: str = "models/artifacts",
    run_cv: bool = True,
) -> Tuple[Dict[str, AttributeClassifier], pd.DataFrame]:
    """
    Train one classifier per attribute.
    Returns (classifiers dict, evaluation DataFrame).
    """
    classifiers = {}
    eval_rows = []

    for attr in ATTRIBUTES:
        X, y = prepare_training_data(labeled_df, attr.label)

        if len(X) < 50:
            logger.warning(
                f"[{attr.label}] Only {len(X)} labeled examples — skipping training"
            )
            continue

        clf = AttributeClassifier(attr.label)
        clf.fit(X, y)

        if run_cv and len(X) >= 100:
            metrics = clf.evaluate_cv(X, y)
            eval_rows.append(metrics)
            logger.info(
                f"[{attr.label}] CV accuracy={metrics['accuracy']:.3f}, "
                f"kappa={metrics['cohen_kappa']:.3f}"
            )

        model_path = str(Path(model_dir) / f"{attr.label}_classifier.pkl")
        clf.save(model_path)
        classifiers[attr.label] = clf

    eval_df = pd.DataFrame(eval_rows) if eval_rows else pd.DataFrame()
    return classifiers, eval_df


def load_all_classifiers(model_dir: str = "models/artifacts") -> Dict[str, AttributeClassifier]:
    """Load all saved classifiers from disk."""
    classifiers = {}
    for attr in ATTRIBUTES:
        path = Path(model_dir) / f"{attr.label}_classifier.pkl"
        if path.exists():
            classifiers[attr.label] = AttributeClassifier.load(str(path))
        else:
            logger.warning(f"No saved model for {attr.label} at {path}")
    return classifiers


# ─── Inference on full corpus ─────────────────────────────────────────────────

def predict_corpus(
    sentences_df: pd.DataFrame,
    classifiers: Dict[str, AttributeClassifier],
    batch_size: int = 1000,
) -> pd.DataFrame:
    """
    Run all classifiers on the sentence corpus.
    Adds columns: pred_{attr}, conf_{attr}, prob_pos_{attr}
    """
    df = sentences_df.copy()
    sentences = df["sentence"].tolist()
    n = len(sentences)

    for attr_label, clf in classifiers.items():
        preds = []
        probs_positive = []
        confidences = []

        for start in range(0, n, batch_size):
            batch = sentences[start : start + batch_size]
            batch_preds = clf.predict(batch)
            batch_probs = clf.predict_proba(batch)

            # Probability of positive class
            pos_idx = list(clf.pipeline.classes_).index(CLASS_POSITIVE) if CLASS_POSITIVE in clf.pipeline.classes_ else -1

            preds.extend(batch_preds.tolist())
            confidences.extend(batch_probs.max(axis=1).tolist())
            if pos_idx >= 0:
                probs_positive.extend(batch_probs[:, pos_idx].tolist())
            else:
                probs_positive.extend([0.0] * len(batch))

        df[f"pred_{attr_label}"] = preds
        df[f"conf_{attr_label}"] = confidences
        df[f"prob_pos_{attr_label}"] = probs_positive

        logger.info(f"[{attr_label}] Predicted {n} sentences")

    return df
