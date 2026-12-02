# Portfolio & Resume Accuracy Audit — LLM Cost Autopilot Gateway

**Audit Date:** December 1, 2026  
**Repository:** `C:\Users\HASHINI\OneDrive\Desktop\LLM Cost Autopilot Gateway`  
**Audit Scope:** Cross-checking source code, tests, ML artifacts (`models/metadata.json`), evaluation outputs (`reports/phase_7_evaluation_results.json`), Phase 7–10 documentation, and `FINAL_VERIFICATION_REPORT.md` against target portfolio/resume claims.  

> **Note on Resume Input:** No separate resume file (`.pdf`, `.docx`, or `.txt`) exists in this workspace (`requirements.txt` is the only `.txt` root file). This audit directly verifies every technology, architecture claim, deployment claim, and metric explicitly flagged for review, along with common AI/ML portfolio exaggeration risks.

---

## 1. Specific Technology & Feature Verification Matrix

| Claimed Technology / Feature | Audit Verdict | What Actually Exists in the Repository | Exact Code / Evidence |
|---|---|---|---|
| **XGBoost** | **UNSUPPORTED (Do Not Claim)** | **Not installed or used.** The codebase uses scikit-learn's `GradientBoostingClassifier` alongside `LogisticRegression` and `RandomForestClassifier`. | Zero matches for `xgboost` in `requirements.txt`, `app/`, and `scripts/`. See `scripts/train_classifiers.py`. |
| **Isolation Forest** | **UNSUPPORTED (Do Not Claim)** | **Not installed or used.** Zero anomaly-detection estimators exist anywhere in the project. | Zero matches for `IsolationForest` / `isolation_forest` across repository files. |
| **MLflow** | **UNSUPPORTED (Do Not Claim)** | **Not installed or used.** Experiment metadata, CV metrics, and offline benchmark comparisons are stored in JSON artifacts and SQLite tables instead. | Zero matches for `mlflow`. Replaced by `models/metadata.json`, `reports/phase_7_evaluation_results.json`, and SQLite (`evaluation_runs`, `evaluation_strategy_metrics`). |
| **AWS EC2 Deployment** | **UNSUPPORTED (Do Not Claim)** | **Not deployed to AWS EC2.** No EC2 scripts, IAM policies, Terraform, or cloud deployment manifests exist. Local Docker manifests exist and are unit-test validated only (Docker CLI unavailable on build host). | Zero matches for `aws` or `ec2`. Deployment prep is `Dockerfile`, `.dockerignore`, and `docker-compose.yml` (static-verified). |
| **Anomaly Detection** | **UNSUPPORTED (Do Not Claim)** | **Not implemented.** Instead, spend safety and fault isolation rely on deterministic budget threshold alerts (`NORMAL` / `WARNING` / `CRITICAL` / `EXCEEDED`), sliding-window `RateLimiter`, and `ProviderHealthTracker` circuit breakers. | Zero matches for `anomaly`. See `app/analytics/service.py` (`get_budget_status`), `app/core/rate_limiter.py`, `app/routing/health_tracker.py`. |
| **Response-Quality Evaluation** | **PARTIAL / UNMEASURED LIVE (Qualify Strictly)** | **No automated LLM-as-a-judge or human response-quality scoring was executed.** In offline mode, `EvaluationEngine` explicitly records `status = "not_measured_offline_mock"` and reports only synthetic tier accuracy + `strong_model_match_rate` (fraction routed to `gpt-4o`). | `app/evaluation/evaluator.py` lines 321–329, 368–378; `reports/phase_7_evaluation_results.json`. |

---

## 2. Verified Implemented Technologies & Capabilities (Safe to Claim)

All items below are directly verified in source code and passing tests (`283 passed, 2 deselected`, Ruff `0` errors, MyPy `46` files strict pass):

- **Backend API & Architecture:** FastAPI `0.115.5`, Uvicorn `0.32.1`, Pydantic v2 / `pydantic-settings`, **`40` registered endpoints** across routing, pipeline, Safe Demo Mode, analytics, evaluation, monitoring, dashboard UI, and direct provider passthrough (`app/main.py`, `app/api/*.py`).
- **Multi-Provider Abstraction & Safe Mock Mode:** `GeminiProvider` (`google-genai`), `OpenAIProvider` (`openai`), and offline `DemoProvider` (`DEMO_MODE=true` / `POST /demo/generate`) sharing `BaseProvider` and `ProviderRouter` tier mappings (`SIMPLE -> gemini-3.5-flash`, `MEDIUM -> gpt-4o-mini`, `COMPLEX -> gpt-4o`).
- **ML Feature Pipeline & Classifiers (`scikit-learn >= 1.9.0`, `joblib`):**
  - `313`-feature `FeatureUnion`: `TfidfVectorizer(ngram_range=(1, 2), max_features=300)` (`300` n-grams) + `PromptSignalExtractor` + `StandardScaler` (`13` structural/stylistic prompt signals).
  - Trained classifiers: **`LogisticRegression`**, **`RandomForestClassifier`**, and **`GradientBoostingClassifier`** (scikit-learn).
  - **Leakage-Free Cross-Validation:** Phase 7 nested `FeatureUnion` inside per-fold `StratifiedKFold(n_splits=4)` `Pipeline` objects so validation fold text never leaks into TF-IDF vocabulary or scaler statistics (`scripts/train_classifiers.py`).
- **Resilience, Security & Caching:** Bounded retries with exponential backoff strictly on retryable errors (`PROVIDER_MAX_RETRIES`), `asyncio.wait_for` timeouts, `ProviderHealthTracker` circuit breaker (`auth_error`, `quota_exhausted`), SHA-256 `ResponseCache` (TTL + LRU memory backend + mocked `redis.asyncio` fallback), sliding-window `RateLimiter`, secret log/exception redaction (`SecretRedactionFilter`), `X-Correlation-ID`, HTTP `413` size guard, and optional constant-time `PIPELINE_ADMIN_API_KEY` protection.
- **Privacy-Safe Persistence & UI:** WAL-mode SQLite (`usage_records`, `evaluation_runs`, `evaluation_strategy_metrics`) storing zero raw prompts/completions, Decimal-precision `CostEstimator`, single-page interactive `/dashboard` (Chart.js 4.4.1), and Swagger/OpenAPI examples (`/docs`).

---

## 3. Verified ML, Cost Savings & Latency Metrics

Do **not** report outdated Phase 6 pre-fix leaky CV numbers (`100%` CV accuracy) or present synthetic offline estimates as live OpenAI billing savings. Always specify the exact dataset scope (`57`-prompt training CV vs. `36`-prompt disjoint offline benchmark):

### A. Leakage-Free 4-Fold Stratified Cross-Validation (`models/metadata.json`, `57` Curated Prompts)

| Classifier | CV Mean Acc | OOF Acc | Macro F1 | Avg Sample Latency | Artifact Size |
|---|---:|---:|---:|---:|---:|
| `GradientBoostingClassifier` | `98.21%` | `98.25%` | `0.9848` | `0.531 ms` | `187,353 B` |
| `RandomForestClassifier` | `94.76%` | `94.74%` | `0.9273` | `1.051 ms` | `223,345 B` |
| `LogisticRegression` | `91.55%` | `91.23%` | `0.9186` | `0.585 ms` | `8,431 B` |

### B. Independent 6-Strategy Offline Evaluation (`reports/phase_7_evaluation_results.json`, `36` Disjoint Prompts, `offline_mock`, `human_verified=false`)

| Strategy | Tier Accuracy | Macro F1 | Avg Latency (ms) | P95 Latency (ms) | Est. Rate-Card Cost (USD) | Est. Savings vs. `always_strong` |
|---|---:|---:|---:|---:|---:|---:|
| **`logistic_regression`** | **`77.78%`** | **`0.7605`** | `2.2509` | `4.1635` | `$0.089452` | **`62.28%`** |
| `random_forest` | `72.22%` | `0.7171` | `16.1228` | `18.7718` | `$0.063633` | `73.17%` |
| `gradient_boosting` | `72.22%` | `0.7067` | `3.8639` | `6.1979` | `$0.102312` | `56.86%` |
| `heuristic` | `52.78%` | `0.4533` | `0.0844` | `0.0953` | `$0.002030` | `99.14%` |
| `always_cheap` | `33.33%` | `0.1667` | `0.0002` | `0.0005` | `$0.000959` | `99.60%` |
| `always_strong` (`gpt-4o`) | `33.33%` | `0.1667` | `0.0002` | `0.0005` | `$0.237154` | `0.00%` |

*(Note: Latency fluctuates slightly between runs due to CPU timing; e.g., `logistic_regression` offline evaluation measured `2.2509 ms` in the latest saved JSON and `2.840 ms` in the Phase 7 baseline table, while single-call ML endpoint tests run in `~5–38 ms`. Accuracy, Macro F1, estimated cost, and estimated savings percentages are deterministic.)*

---

## 4. Unsupported, Exaggerated, or Placeholder Claims Found & Corrections

| Potential / Common Overstatement | Why It Is Unsupported / Misleading | Accurate Replacement |
|---|---|---|
| *"Built with XGBoost, Isolation Forest, and MLflow"* | None of those 3 libraries exist anywhere in `requirements.txt` or code. | *"Built with scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`), `joblib` artifact serialization, and SQLite/JSON experiment tracking."* |
| *"Includes ML anomaly detection"* | No anomaly detection algorithm exists in the codebase. | *"Implemented deterministic budget threshold alerts (`75%`/`90%`), per-client sliding-window rate limiting, and provider circuit-breaker health tracking."* |
| *"Deployed on AWS EC2 with Redis caching in production"* | No AWS/EC2 configs exist; Docker CLI was unavailable to build locally; Redis was tested using async mocks only. | *"Packaged with non-root `Dockerfile` and `docker-compose.yml` (statically validated via automated tests) and implemented optional `redis.asyncio` caching with mock-verified fallback to an in-memory TTL/LRU store."* |
| *"Achieved 98–100% routing accuracy and 62% real-world OpenAI cost savings with preserved answer quality"* | `100%` CV was caused by pre-Phase 7 feature leakage; `98.21%` is 4-fold CV on `57` prompts; `62.28%` is an **offline rate-card estimate** on `36` synthetic prompts (`human_verified=false`); OpenAI live calls are blocked by zero credits and answer quality was not evaluated. | *"Fixed CV feature leakage by moving TF-IDF + signal scaling inside `StratifiedKFold` pipelines; achieved `77.78%` tier accuracy (`0.7605` Macro F1) and `62.28%` estimated rate-card cost reduction vs. an always-`gpt-4o` baseline on an independent `36`-prompt offline benchmark."* |
| *"Production multi-tenant auth"* | Only administrative routes enforce optional `PIPELINE_ADMIN_API_KEY`; generation/dashboard routes assume an upstream reverse proxy. | *"Secured admin routes via constant-time `PIPELINE_ADMIN_API_KEY` verification, request body size caps (`413`), env-driven CORS, and regex log/exception secret redaction."* |

---

## 5. Recommended Resume Wording (Honest & Technical — AI/ML Internship Ready)

### Option A — Standard Resume Project Section (3–4 Impactful Bullets)

**LLM Cost Autopilot Gateway** | *Python, FastAPI, scikit-learn, Pydantic, SQLite, Redis, Docker, Pytest*
- Architected a `40`-endpoint FastAPI AI Gateway that routes prompts dynamically across Gemini (`gemini-3.5-flash`) and OpenAI (`gpt-4o-mini`, `gpt-4o`) using a `313`-feature scikit-learn pipeline (`TfidfVectorizer` 1–2 n-grams + `13` scaled structural prompt signals), with deterministic rule-based fallback.
- Eliminated cross-validation data leakage by encapsulating feature extraction inside `StratifiedKFold` pipelines across `LogisticRegression`, `RandomForestClassifier`, and `GradientBoostingClassifier`; benchmarked all strategies on an independent `36`-prompt offline suite where `LogisticRegression` achieved **`77.78%` tier accuracy (`0.7605` Macro F1)**, `2.25 ms` average routing latency, and **`62.28%` estimated rate-card savings** vs. an always-`gpt-4o` baseline.
- Engineered fault-tolerance and observability including bounded exponential retries, `asyncio` timeouts, provider circuit breakers (`quota_exhausted`/`auth_error`), SHA-256 LRU caching with optional `redis.asyncio` fallback, sliding-window rate limiting, correlation IDs, secret redaction, WAL SQLite analytics (zero raw prompt storage), and an interactive Chart.js dashboard with a zero-key Safe Demo Mode.
- Verified reliability with **`283` offline Pytest tests** (`2` live integration tests separated), strict **MyPy** (`46` source files), **Ruff** linting, and statically validated **Docker / Docker Compose** packaging.

### Option B — Short Summary / LinkedIn Headline Description

> Multi-provider FastAPI LLM routing gateway using leakage-free scikit-learn classifiers (`313` TF-IDF + structural prompt features) to optimize cost vs. model capability across Gemini and OpenAI, achieving `77.78%` unseen tier accuracy and `62.28%` estimated offline cost savings with circuit-breaker fallback, SHA-256 LRU/Redis caching, WAL SQLite telemetry, and `283` automated tests.
