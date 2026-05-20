"""
FastAPI inference server for Hotel Curator.

Endpoints:
  GET  /hotels/{id}/attributes        → full attribute breakdown + evidence
  GET  /hotels/{id}/tier              → just the overall tier
  GET  /hotels                        → list all hotel tiers (paginated)
  POST /predict                       → predict attributes for raw review text

Run with:
  uvicorn src.api.server:app --reload --port 8000
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.aggregation.tiering import (
    get_hotel_attributes, aggregate_hotel_attribute,
    TIER_UNKNOWN,
)
from src.extraction.attributes import ATTRIBUTES, CLASS_NAMES
from src.extraction.model import load_all_classifiers
from src.utils.data_loader import split_into_sentences

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Hotel Curator API",
    description="Extract structured quality signals from hotel reviews",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Global State ─────────────────────────────────────────────────────────────

_state = {
    "classifiers": None,
    "hotel_df": None,        # aggregated hotel tiers DataFrame
    "predicted_df": None,    # sentence-level predictions DataFrame
}


def load_state(
    model_dir: str = "models/artifacts",
    hotel_df_path: str = "data/processed/hotel_tiers.csv",
    predicted_df_path: str = "data/processed/predictions.csv",
) -> None:
    """Load models and data into global state at startup."""
    _state["classifiers"] = load_all_classifiers(model_dir)

    if Path(hotel_df_path).exists():
        _state["hotel_df"] = pd.read_csv(hotel_df_path)
        logger.info(f"Loaded {len(_state['hotel_df'])} hotel tier records")

    if Path(predicted_df_path).exists():
        _state["predicted_df"] = pd.read_csv(predicted_df_path)
        # Parse evidence columns (stored as JSON strings)
        for attr in ATTRIBUTES:
            col = f"{attr.label}_evidence"
            if col in _state["predicted_df"].columns:
                pass  # predictions don't have evidence column
        logger.info(f"Loaded {len(_state['predicted_df'])} sentence predictions")


@app.on_event("startup")
async def startup_event():
    try:
        load_state()
    except Exception as e:
        logger.warning(f"Startup load failed (run pipeline first): {e}")


# ─── Response Models ──────────────────────────────────────────────────────────

class AttributeResult(BaseModel):
    name: str
    type: str
    tier: str
    score: Optional[float]
    n_evidence: int
    evidence: List[str]
    counts: Dict[str, int]


class HotelAttributesResponse(BaseModel):
    hotel_id: int
    n_reviews: int
    overall_tier: str
    attributes: Dict[str, AttributeResult]


class HotelTierResponse(BaseModel):
    hotel_id: int
    overall_tier: str
    n_reviews: int


class HotelListResponse(BaseModel):
    hotels: List[HotelTierResponse]
    total: int
    page: int
    page_size: int


class PredictRequest(BaseModel):
    review_text: str
    hotel_id: Optional[int] = None


class SentencePrediction(BaseModel):
    sentence: str
    predicted_label: str
    confidence: float
    class_probs: Dict[str, float]


class PredictResponse(BaseModel):
    hotel_id: Optional[int]
    sentences: Dict[str, List[SentencePrediction]]   # attr → predictions
    summary: Dict[str, str]                           # attr → tier estimate


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "models_loaded": _state["classifiers"] is not None,
        "n_classifiers": len(_state["classifiers"] or {}),
        "n_hotels": len(_state["hotel_df"]) if _state["hotel_df"] is not None else 0,
    }


@app.get("/hotels", response_model=HotelListResponse)
async def list_hotels(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    tier: Optional[str] = Query(None, description="Filter by overall_tier"),
):
    """List all hotels with their overall tier."""
    if _state["hotel_df"] is None:
        raise HTTPException(status_code=503, detail="Hotel data not loaded. Run pipeline first.")

    df = _state["hotel_df"]

    if tier:
        df = df[df["overall_tier"].str.lower() == tier.lower()]

    total = len(df)
    start = (page - 1) * page_size
    page_df = df.iloc[start : start + page_size]

    hotels = [
        HotelTierResponse(
            hotel_id=int(row["hotel_id"]),
            overall_tier=row["overall_tier"],
            n_reviews=int(row.get("n_reviews", 0)),
        )
        for _, row in page_df.iterrows()
    ]

    return HotelListResponse(hotels=hotels, total=total, page=page, page_size=page_size)


@app.get("/hotels/{hotel_id}/tier", response_model=HotelTierResponse)
async def get_hotel_tier(hotel_id: int):
    """Get overall tier for a hotel."""
    if _state["hotel_df"] is None:
        raise HTTPException(status_code=503, detail="Hotel data not loaded.")

    row = _state["hotel_df"][_state["hotel_df"]["hotel_id"] == hotel_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Hotel {hotel_id} not found.")

    r = row.iloc[0]
    return HotelTierResponse(
        hotel_id=hotel_id,
        overall_tier=r["overall_tier"],
        n_reviews=int(r.get("n_reviews", 0)),
    )


@app.get("/hotels/{hotel_id}/attributes", response_model=HotelAttributesResponse)
async def get_hotel_attributes_endpoint(hotel_id: int, top_k: int = Query(5, ge=1, le=20)):
    """
    Full attribute breakdown with evidence sentences for a hotel.
    """
    if _state["hotel_df"] is None or _state["predicted_df"] is None:
        raise HTTPException(status_code=503, detail="Data not loaded. Run pipeline first.")

    result = get_hotel_attributes(
        hotel_id=hotel_id,
        hotel_df=_state["hotel_df"],
        predicted_df=_state["predicted_df"],
        top_k_evidence=top_k,
    )

    if result is None:
        raise HTTPException(status_code=404, detail=f"Hotel {hotel_id} not found.")

    attributes = {
        k: AttributeResult(**v) for k, v in result["attributes"].items()
    }

    return HotelAttributesResponse(
        hotel_id=result["hotel_id"],
        n_reviews=result["n_reviews"],
        overall_tier=result["overall_tier"],
        attributes=attributes,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict_review(request: PredictRequest):
    """
    Predict attributes from raw review text.
    Useful for real-time classification of new reviews.
    """
    if not _state["classifiers"]:
        raise HTTPException(status_code=503, detail="Models not loaded. Run pipeline first.")

    sentences = split_into_sentences(request.review_text)
    if not sentences:
        raise HTTPException(status_code=400, detail="No valid sentences found in review text.")

    predictions_by_attr: Dict[str, List[SentencePrediction]] = {}
    summary: Dict[str, str] = {}

    for attr in ATTRIBUTES:
        clf = _state["classifiers"].get(attr.label)
        if clf is None:
            continue

        results = clf.predict_with_evidence(sentences)
        sent_preds = []
        scores = []

        for r in results:
            sent_preds.append(SentencePrediction(
                sentence=r["sentence"],
                predicted_label=r["predicted_label"],
                confidence=r["confidence"],
                class_probs=r["class_probs"],
            ))
            if r["predicted_class"] != 0:  # not irrelevant
                # 0=neg, 0.5=neutral, 1=pos
                score_map = {"negative": 0.0, "neutral": 0.5, "positive": 1.0}
                scores.append(score_map.get(r["predicted_label"], 0.5))

        predictions_by_attr[attr.label] = sent_preds

        if scores:
            avg_score = sum(scores) / len(scores)
            from src.aggregation.tiering import score_to_tier
            tier = score_to_tier(avg_score, len(scores), attr.label)
            summary[attr.label] = tier
        else:
            summary[attr.label] = TIER_UNKNOWN

    return PredictResponse(
        hotel_id=request.hotel_id,
        sentences=predictions_by_attr,
        summary=summary,
    )
