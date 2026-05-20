# 🏨 Hotel Curator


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
feature weights. The upgrade path to SetFit is documented in `src/extraction/model.py` — it's a drop-in replacement with the same interface.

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
