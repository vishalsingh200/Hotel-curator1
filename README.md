# 🏨 Hotel Curator

> Extract structured quality signals from hotel reviews and map them to tier ratings (Elite / Superior / Premium / Fail) for corporate travel booking.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Project Structure](#project-structure)
3. [Step-by-Step Setup](#step-by-step-setup)
4. [Running the Pipeline](#running-the-pipeline)
5. [Inference API](#inference-api)
6. [Attributes & Tiering Schema](#attributes--tiering-schema)
7. [Testing](#testing)
8. [Design Decisions](#design-decisions)
9. [Reproducing Results](#reproducing-results)

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/your-username/hotel-curator.git
cd hotel-curator
pip install -r requirements.txt

# 2. Run demo (no dataset or API key needed)
python pipeline.py --demo

# 3. Start the inference API
uvicorn src.api.server:app --reload --port 8000

# 4. Query a hotel
curl http://localhost:8000/hotels/1/attributes
```

---

## Project Structure

```
hotel-curator/
├── pipeline.py                    # Main end-to-end pipeline script
├── requirements.txt
├── WRITEUP.md                     # Design decisions, evaluation, trade-offs
│
├── src/
│   ├── utils/
│   │   └── data_loader.py         # CSV loading, sentence segmentation, EDA stats
│   ├── extraction/
│   │   ├── attributes.py          # Attribute schema, keyword lists, tier thresholds
│   │   ├── labeling.py            # Weak supervision + LLM gold labeling pipeline
│   │   └── model.py               # TF-IDF + LogReg classifier, training, evaluation
│   ├── aggregation/
│   │   └── tiering.py             # Sentence→hotel aggregation, tier assignment, evidence
│   └── api/
│       └── server.py              # FastAPI inference server
│
├── notebooks/
│   └── 01_eda.ipynb               # Exploratory data analysis notebook
│
├── tests/
│   └── test_pipeline.py           # Pytest test suite
│
├── data/
│   ├── raw/                       # Place tripadvisor_reviews.csv here
│   ├── processed/                 # Pipeline outputs (auto-created)
│   └── labeled/                   # Gold label files (auto-created)
│
└── models/
    └── artifacts/                 # Trained model pkl files (auto-created)
```

---

## Step-by-Step Setup

### Step 1 — Python environment

```bash
# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate           # Windows

# Install all dependencies
pip install -r requirements.txt
```

**Python version**: 3.10+ required.

---

### Step 2 — Get the dataset (optional for demo mode)

Download the TripAdvisor Hotel Reviews dataset from Kaggle:

> https://www.kaggle.com/datasets/andrewmvd/trip-advisor-hotel-reviews

Place the CSV in:
```
data/raw/tripadvisor_reviews.csv
```

The file should have at minimum a `Review` column and optionally a `Rating` column.

> **Skip this step** if you just want to test the pipeline with synthetic data using `--demo` flag.

---

### Step 3 — Configure the Anthropic API key (optional)

The LLM-based gold labeling step uses the Anthropic API. Set your key as an environment variable:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

Or create a `.env` file:
```
ANTHROPIC_API_KEY=sk-ant-...
```

> **If no API key is set**, the pipeline automatically falls back to synthetic gold labels. Results will be illustrative but NOT production-quality. See [Labeling Strategy](#labeling-strategy) for details.

---

## Running the Pipeline

### Option A — Demo mode (no dataset, no API key)

Runs end-to-end with 500 synthetic reviews and auto-generated labels. Use this to verify the pipeline works on your machine.

```bash
python pipeline.py --demo
```

Expected output:
```
STEP 1: Loading reviews
  DEMO MODE: Generating synthetic reviews
STEP 2: Sentence segmentation
  Created sentence corpus: 1,247 sentences from 500 reviews
STEP 3: Weak supervision (keyword labels)
  Weak labels: 312/1,247 sentences flagged as relevant (25.0%)
STEP 4: Gold labeling
  DEMO: Generating synthetic gold labels
STEP 5-6: Training & evaluating classifiers
  [cleanliness] CV accuracy=0.718, kappa=0.524
  [staff_service] CV accuracy=0.703, kappa=0.499
  ...
STEP 7: Predicting on full sentence corpus
STEP 8: Aggregating to hotel tiers
PIPELINE COMPLETE ✓
  Outputs in: data/processed/
  Models in:  models/artifacts/
```

---

### Option B — Full pipeline with real data

```bash
# With real data + LLM labeling
python pipeline.py --data data/raw/tripadvisor_reviews.csv

# With real data, skip LLM re-labeling (reuse existing gold labels)
python pipeline.py --data data/raw/tripadvisor_reviews.csv --skip-labeling

# Customize sample and label sizes
python pipeline.py \
  --data data/raw/tripadvisor_reviews.csv \
  --n-sample 10000 \
  --n-label 3000

# Skip cross-validation for faster run
python pipeline.py --data data/raw/tripadvisor_reviews.csv --no-cv
```

#### All pipeline flags

| Flag | Default | Description |
|---|---|---|
| `--data` | `data/raw/tripadvisor_reviews.csv` | Path to TripAdvisor CSV |
| `--demo` | `False` | Run with synthetic data |
| `--skip-labeling` | `False` | Reuse existing `data/labeled/gold_labels.csv` |
| `--n-sample` | `5000` | Number of reviews to sample |
| `--n-label` | `2000` | Number of sentences to LLM-label |
| `--model-dir` | `models/artifacts` | Model artifact directory |
| `--output-dir` | `data/processed` | Output directory |
| `--no-cv` | `False` | Skip cross-validation |

---

### Pipeline outputs

After a successful run, these files are created:

| File | Description |
|---|---|
| `data/processed/reviews_sample.csv` | Sampled reviews used |
| `data/processed/sentences.csv` | Sentence-level corpus |
| `data/processed/corpus_stats.json` | EDA statistics |
| `data/labeled/gold_labels.csv` | LLM/synthetic gold labels |
| `data/processed/label_agreement.csv` | Weak vs gold label agreement per attribute |
| `data/processed/eval_results.csv` | Cross-validation accuracy + κ per classifier |
| `data/processed/predictions.csv` | Sentence-level predictions for all attributes |
| `data/processed/hotel_tiers.csv` | Hotel-level tier ratings + evidence |
| `models/artifacts/*.pkl` | Trained classifier files |

---

## Inference API

### Start the server

```bash
uvicorn src.api.server:app --reload --port 8000
```

Interactive docs: http://localhost:8000/docs

---

### Endpoints

#### `GET /health`
Check if models and data are loaded.

```bash
curl http://localhost:8000/health
```
```json
{
  "status": "ok",
  "models_loaded": true,
  "n_classifiers": 5,
  "n_hotels": 250
}
```

---

#### `GET /hotels/{id}/attributes`
Full attribute breakdown with evidence for a hotel.

```bash
curl http://localhost:8000/hotels/42/attributes
```
```json
{
  "hotel_id": 42,
  "n_reviews": 18,
  "overall_tier": "Superior",
  "attributes": {
    "cleanliness": {
      "name": "Cleanliness",
      "tier": "Elite",
      "score": 0.87,
      "n_evidence": 12,
      "evidence": [
        "The room was absolutely spotless and immaculate.",
        "Housekeeping was thorough — fresh towels every day without asking."
      ],
      "counts": {"positive": 10, "negative": 0, "neutral": 2}
    },
    "wifi": {
      "name": "Wi-Fi Quality",
      "tier": "Fail",
      "score": 0.18,
      "n_evidence": 7,
      "evidence": [
        "WiFi kept dropping every 20 minutes.",
        "Couldn't connect in my room at all — had to use the lobby."
      ],
      "counts": {"positive": 0, "negative": 6, "neutral": 1}
    }
  }
}
```

---

#### `GET /hotels/{id}/tier`
Quick tier lookup.

```bash
curl http://localhost:8000/hotels/42/tier
```
```json
{"hotel_id": 42, "overall_tier": "Superior", "n_reviews": 18}
```

---

#### `GET /hotels`
List all hotels (paginated). Optional `tier` filter.

```bash
# All Elite hotels
curl "http://localhost:8000/hotels?tier=Elite&page=1&page_size=20"
```

---

#### `POST /predict`
Classify a raw review text in real time.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "The room was very clean and the staff were incredibly helpful. WiFi was a bit slow though."}'
```
```json
{
  "hotel_id": null,
  "sentences": {
    "cleanliness": [{"sentence": "The room was very clean...", "predicted_label": "positive", "confidence": 0.89}],
    "wifi": [{"sentence": "WiFi was a bit slow though.", "predicted_label": "negative", "confidence": 0.77}]
  },
  "summary": {
    "cleanliness": "Elite",
    "staff_service": "Elite",
    "wifi": "Fail",
    "noise": "Unknown",
    "location": "Unknown"
  }
}
```

---

## Attributes & Tiering Schema

### Chosen attributes

| Attribute | Type | Min Evidence Sentences |
|---|---|---|
| Cleanliness | Sentiment | 3 |
| Staff Service | Sentiment | 3 |
| Wi-Fi Quality | Sentiment | 2 |
| Noise Level | Sentiment | 2 |
| Location Accessibility | Hybrid (factual + sentiment) | 3 |

### Tier thresholds (confidence-weighted sentiment score 0–1)

| Tier | Score | Meaning |
|---|---|---|
| **Elite** | ≥ 0.80 | Nearly all evidence positive; top ~20% |
| **Superior** | 0.60–0.80 | Clear majority positive; some neutrals OK |
| **Premium** | 0.40–0.60 | Mixed signals; acceptable baseline |
| **Fail** | < 0.40 | Net-negative; would not recommend for business travel |
| **Unknown** | < min_evidence | Insufficient data to rate |

### Label classes (per sentence)

| Class | ID | Meaning |
|---|---|---|
| irrelevant | 0 | Sentence does not mention the attribute |
| negative | 1 | Attribute mentioned negatively |
| neutral | 2 | Mentioned, but no clear positive/negative sentiment |
| positive | 3 | Attribute mentioned positively |

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=term-missing

# Run a single test class
pytest tests/test_pipeline.py::TestTiering -v
```

The test suite covers:
- Sentence splitting edge cases
- Keyword labeling correctness (positive/negative/irrelevant cases)
- Weak label application
- Tier threshold logic
- Hotel aggregation (all positive, all negative, all irrelevant, mixed, low evidence)
- Integration smoke test (full end-to-end on synthetic data in ~5 seconds)

---

## Design Decisions

### Why TF-IDF + Logistic Regression (not BERT/SetFit)?

With ~2,000 labeled sentences, TF-IDF + LR is within 5-10% F1 of fine-tuned transformers, trains in seconds, requires no GPU, and produces interpretable feature weights. The upgrade path to SetFit is documented in `src/extraction/model.py` — it's a drop-in replacement with the same interface.

### Why sentence-level labels?

Reviews discuss multiple attributes. Document-level labels collapse all of them. Sentence-level enables: (1) per-attribute scoring, (2) evidence surfacing, (3) better handling of contradictory signals within a single review.

### Why confidence-weighted aggregation?

Raw majority vote treats a 51%-confident prediction equally to a 95%-confident one. Confidence weighting reduces noise from borderline predictions. Confidence is clipped at 0.5 floor to prevent low-confidence predictions from dominating via their weight value.

### Why Unknown tier instead of defaulting to median?

Absence of evidence ≠ evidence of absence. A hotel with 1 review may be excellent; we just don't have signal. Defaulting to "Premium" (median) would be misleading. Corporate travel tools should surface uncertainty, not hide it.

---

## Reproducing Results

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run demo pipeline (self-contained, no external data needed)
python pipeline.py --demo

# 3. Run tests
pytest tests/ -v

# 4. Open EDA notebook
jupyter notebook notebooks/01_eda.ipynb

# 5. Start API
uvicorn src.api.server:app --port 8000
```

All random seeds are fixed (`seed=42`) for reproducibility. Demo mode generates deterministic synthetic data.

For the full Kaggle dataset:
1. Download from https://www.kaggle.com/datasets/andrewmvd/trip-advisor-hotel-reviews
2. Place at `data/raw/tripadvisor_reviews.csv`
3. Set `ANTHROPIC_API_KEY` environment variable
4. Run `python pipeline.py --data data/raw/tripadvisor_reviews.csv`

---

## Dependencies

See `requirements.txt`. Core dependencies:
- `scikit-learn` — model training
- `pandas`, `numpy` — data processing
- `fastapi`, `uvicorn` — inference API
- `anthropic` — LLM labeling (optional)
- `matplotlib`, `seaborn` — EDA visualizations
- `pytest` — testing
