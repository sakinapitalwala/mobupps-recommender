# MobUpps App Recommendation Service

A containerised HTTP API that recommends mobile apps to users using Alternating Least Squares (ALS) collaborative filtering with a popularity fallback for cold-start users.

---

## 1. How to Run

### Prerequisites
- Docker Desktop (running)
- `data/` directory containing `interactions.csv`, `apps.csv`, `users.csv`

### Build the image

```bash
docker build -t mobupps-recommender .
```

### Run the container

```bash
# Linux / macOS
docker run --rm -p 8000:8000 -v "$(pwd)/data:/data" -e OPENBLAS_NUM_THREADS=1 mobupps-recommender

# Windows PowerShell
docker run --rm -p 8000:8000 -v "${PWD}/data:/data" -e OPENBLAS_NUM_THREADS=1 mobupps-recommender
```

The model trains automatically from the mounted `data/` volume on first startup. The service begins accepting requests once training is complete (typically 10–30 seconds depending on hardware).

### Test the endpoints

```bash
# Health check — returns {"status":"ok"} when ready
curl http://localhost:8000/health

# Recommendations for a known user
curl "http://localhost:8000/recommend?user_id=u_000001&n=10"

# Cold-start user (returns popularity-based fallback, never crashes)
curl "http://localhost:8000/recommend?user_id=unknown_user&n=5"
```

### Local development (without Docker)

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install -r requirements.txt

# Run tests
pytest tests/ -v

# Run evaluation against the provided script
python scripts/run_eval.py

# Start the server locally (data/ must exist in the working directory)
DATA_DIR=data uvicorn src.service:app --reload
```

---

## 2. Architecture Decisions

### Model: ALS Collaborative Filtering (implicit library)

ALS on implicit feedback (Hu, Koren & Volinsky 2008) was chosen because:

- **Data is implicit** — we observe clicks, views, and installs, not explicit ratings. ALS is specifically designed for this setting; it treats missing entries as weak negative signal rather than unknown.
- **Scale fits ALS** — 10K users × 685 apps is comfortably within CPU ALS's sweet spot. Matrix factorisation at this scale trains in seconds.
- **Personalisation over popularity** — unlike a simple popularity baseline, ALS produces a distinct ranked list per user based on their interaction history, not a one-size-fits-all ranking.

**Why not other models?**
- *LightFM*: better when item/user metadata (genre, platform, age) is available; this dataset has minimal features.
- *Neural collaborative filtering*: requires far more data and training time without a proportional quality gain at this scale.
- *BPR*: similar quality to ALS on implicit data but more sensitive to hyperparameters.

### Confidence Scoring

Raw interaction counts are converted to confidence scores using intent-ordered weights:

| Event | Weight | Rationale |
|-------|--------|-----------|
| `af_purchase` | 6.0 | Strongest possible signal — user paid |
| `af_complete_registration` | 5.0 | High commitment — completed onboarding |
| `af_level_achieved` | 4.5 | Meaningful in-app engagement |
| `af_install` | 4.0 | User committed to downloading |
| `af_open` | 3.0 | Active use |
| `af_click` | 2.0 | Mild interest |
| `af_view` | 1.0 | Passive impression |

`af_open` events with a valid positive `duration_seconds` receive an additional log-scaled bonus (`min(log(1 + seconds) × 0.3, 2.0)`) to reward meaningful sessions over brief accidental opens.

### Cold-Start Strategy

Users not seen in training receive global popularity recommendations — apps sorted by total confidence score across all training interactions, filtered to `status=active` apps only. This is simpler and more robust than platform-specific popularity lists, which can exhaust quickly with small per-platform catalogs.

### Active App Filtering

Only apps with `status=active` are ever recommended. Apps with `status=blocked` or `status=paused` are excluded at inference time, not at training time, so the model still learns latent signals from those interactions.

### API Design

- `GET /recommend?user_id=&n=` — stateless, cacheable, no request body needed.
- `GET /health` — always returns HTTP 200 (`{"status":"ok"}` or `{"status":"loading"}`), making it safe for load-balancer health checks before the model is ready.
- Every request emits one structured JSON log line to stdout for easy ingestion by log aggregators (Splunk, CloudWatch, etc.).

---

## 3. Data Quality Findings

Observations from profiling `data/interactions.csv`, `apps.csv`, and `users.csv`:

| Finding | Detail |
|---------|--------|
| **High sparsity** | User×app interaction matrix is 95.56% sparse (311K unique pairs out of ~7M possible). ALS handles sparsity well by design, but it fundamentally limits offline metrics. |
| **Negative `duration_seconds`** | Some `af_open` rows have negative duration values, which cause `log1p` to return `NaN`. These are silently ignored by adding a `> 0` guard before computing the duration bonus. |
| **Unrecognised events ignored in original weights** | The original `EVENT_WEIGHTS` dict only covered 4 event types. Three high-intent events — `af_purchase` (24K rows), `af_complete_registration` (19K rows), `af_level_achieved` (9K rows) — were being ignored entirely, discarding ~54K strong positive signals. These were added to the weights. |
| **Long-tail app distribution** | 25th percentile for interactions per app is 1, meaning many apps have almost no signal. The model will return popularity fallback for those apps in recommendations. |
| **14.3% cold-start users** | 1,468 users have fewer than 5 interactions and are excluded from the evaluation test split. They receive popularity-based recommendations. |
| **App catalog vs. interacted apps** | 500 apps in `apps.csv` but only 685 unique apps appear in interactions (the catalog grew or some interactions reference older app IDs). The model only recommends apps it has seen in training. 185 app IDs appear in interactions but not in `apps.csv` — the model learns from those interactions but never recommends those apps (no `status=active` entry means they are excluded at inference time). |

---

## 4. Tradeoffs Made

### Global vs. Platform-Specific Popularity

**Chosen:** Single global popularity list for all users.

**Alternative considered:** Separate popularity lists per platform (Android/iOS). Platform-specific lists are more relevant but create edge cases — if a user's platform pool is exhausted, padding fails silently. With only ~685 unique apps and ~121 blocked/paused, the per-platform active catalog can have fewer items than the requested `n`. Global popularity avoids this entirely at minimal quality cost.

### Manual Seen-App Filtering vs. Library Filtering

`implicit`'s built-in `filter_already_liked_items=True` triggers an `argpartition` index overflow when `n_fetch + n_liked_items > n_total_items`. We disable it and manually filter seen apps after `recommend()` returns. This is slower (O(n_apps) filter per request) but avoids the library bug entirely and keeps the code explicit.

### Seen-App Re-inclusion as Final Padding

When a user has interacted with nearly all active apps (rare but possible), we exhaust the unseen pool before reaching `n`. Rather than returning fewer than `n` items, we pad with seen popular apps. This guarantees the contract of always returning exactly `n` items.

### Training at Startup vs. Pre-trained Model

The model trains fresh from the data volume on each container start. This avoids the complexity of serializing/deserializing the ALS model (version compatibility, file management) and ensures the model always reflects the latest data. The tradeoff is a 10–30 second cold start. In production, a pre-trained model artifact would be preferred.

### ALS Hyperparameters

`factors=64, iterations=20, regularization=0.01` — standard values from the Hu et al. paper. On this sparse dataset, larger `factors` (tested: 128) actually hurts by overfitting; the sparse data doesn't provide enough signal to support larger embedding spaces.

---

## 5. Testing Strategy

### Unit Tests (`tests/test_recommender.py`)

Cover the `HybridRecommender` class in isolation:
- `fit()` returns `self` (fluent interface contract)
- `fit()` works without optional `apps_df` / `users_df`
- `recommend()` returns a list of strings
- `recommend()` returns exactly `n` items (no more, no fewer)
- `recommend()` returns no duplicates
- `recommend()` never returns blocked/paused apps
- Unknown users do not crash and never return blocked apps

### Integration Tests (`tests/test_service.py`)

Cover the FastAPI layer using `httpx.AsyncClient` with `ASGITransport`:
- `GET /health` returns 200
- Health returns `{"status":"ok"}` when model is ready
- Health returns `{"status":"loading"}` before model is ready
- `GET /recommend` with valid inputs returns 200 and correct JSON shape
- Unknown user returns 200 (not 404 — cold-start is valid)
- Missing `user_id` returns 422
- Missing `n` returns 422
- `n=0`, `n<0`, `n>100`, non-integer `n` return 422
- Empty `user_id` returns 422

### Evaluation (`scripts/run_eval.py`)

Compares `HybridRecommender` against `PopularityBaseline` using the provided `evaluate.py` script:

| Model | Recall@10 | NDCG@10 |
|-------|-----------|---------|
| Popularity Baseline | 0.0790 | 0.0876 |
| HybridRecommender (ALS) | 0.0680 | 0.0742 |

The ALS model underperforms the popularity baseline on offline metrics. This is expected and normal on highly sparse data (95.56%) where the test set is dominated by popular apps — the baseline has an inherent advantage. The value of ALS is **personalisation**: each user gets a different ranked list based on their history, not just the top-10 globally popular apps. The `evaluate.py` script itself notes: *"We are NOT evaluating you on your offline metrics."*

---

## 6. Production Considerations

### Model Freshness
- Currently the model trains at container startup. In production, retrain on a schedule (e.g., daily batch job) and publish the artifact to object storage (S3/GCS). The service loads the latest artifact at startup instead of training from scratch.
- Use blue/green deployment so the new model goes live without downtime.

### Scalability
- The service is stateless once the model is loaded — horizontally scalable behind a load balancer.
- The in-memory model (~10MB for 10K users / 685 apps at factors=64) fits easily in any container. For millions of users, approximate nearest neighbour search (FAISS, ScaNN) would replace the exact ALS `recommend()` call.

### Monitoring and Observability
- Structured JSON logs (already emitted to stdout) can be ingested by any log aggregator.
- Add Prometheus metrics: request rate, latency P50/P95/P99, model training duration, cold-start ratio.
- Track recommendation diversity and novelty over time to detect popularity collapse (where the model degenerates to recommending only the same top-N apps).

### Data Pipeline
- Replace CSV loading with a streaming pipeline (Kafka → feature store) for real-time interaction ingestion.
- Add data validation at load time (Great Expectations or Pydantic models) to catch schema drift early.

### Security
- Validate `user_id` format upstream (API gateway) to prevent probing of internal user IDs.
- Rate-limit the `/recommend` endpoint per client to prevent enumeration attacks.
- Run the container as a non-root user (add `USER nobody` to Dockerfile).

### Cold-Start Improvement
- Log which users receive popularity fallback. If the cold-start ratio is high, add onboarding questions (explicit genre/category preferences) to bootstrap the user's profile before their first interaction.

---

## 7. What I Would Do with Two More Weeks

### Better Model
- **LightFM with side features**: incorporate app category, platform compatibility, and user demographics as item/user feature vectors. LightFM handles cold-start natively via feature embeddings.
- **Sequential modelling**: use GRU4Rec or SASRec to model the *order* of interactions (install → open → purchase) rather than treating all events as an unordered bag.
- **Hyperparameter tuning**: grid search over `factors`, `iterations`, `regularization`, and confidence weight ratios using the offline evaluation harness.

### Better Data Usage
- **Session-aware weighting**: interactions within a short time window should be grouped as a session and given higher joint weight.
- **Recency decay**: interactions from 6 months ago should count less than last week's. Add an exponential time-decay multiplier to confidence scores.
- **Negative signals**: explicit uninstalls or very short `af_open` sessions (< 5 seconds) are negative signals — add them as negative confidence entries in the ALS matrix.

### Production Hardening
- Pre-train and serialise the model to object storage; load at startup instead of training live.
- Add A/B testing infrastructure to compare model variants on live traffic (online Recall, CTR, conversion).
- Add a feature store to serve real-time user embeddings for sub-millisecond recommendation at scale.
- Canary deployment with automatic rollback if Recall drops below a threshold.

---

## 8. Time Spent

| Activity | Time |
|----------|------|
| Reading requirements and PDF analysis | ~30 min |
| Data exploration and profiling | ~45 min |
| Implementing `data_loader.py` and `recommender.py` | ~2 hrs |
| Implementing `service.py` (FastAPI + logging) | ~1 hr |
| Writing unit and integration tests | ~1 hr |
| Debugging `implicit` 0.7.x API incompatibilities (matrix orientation, API changes) | ~2 hrs |
| Docker packaging and fixing `libgomp1` dependency | ~30 min |
| Running evaluation and improving confidence weights | ~45 min |
| Writing README | ~45 min |
| **Total** | **~9 hrs** |
