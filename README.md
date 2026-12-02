# LLM Cost Autopilot Gateway

> An intelligent, production-oriented FastAPI AI Gateway that classifies prompt complexity (leakage-free ML classifiers or deterministic rule-based heuristics), routes requests dynamically across Google Gemini and OpenAI to optimize cost and latency, enforces bounded retries/timeouts/circuit breakers, caches responses in memory or optional Redis, persists privacy-safe SQLite telemetry, and ships with an interactive dashboard, 6-strategy evaluation framework, and zero-key Safe Demo Mode.

---

## Project Overview

Modern LLM applications often route every request—from `"What is the capital of France?"` to `"Design a distributed CQRS architecture with Kafka"`—to an expensive frontier model like `gpt-4o`. **LLM Cost Autopilot Gateway** acts as a single API layer in front of multiple LLM providers (`gemini` and `openai`) that predicts workload complexity in sub-millisecond to few-millisecond time before calling an upstream provider, selects an economical yet capable model tier, tracks costs and savings deterministically, and automatically handles provider failures.

### Problem Statement

1. **Static single-model routing wastes budget:** Sending trivial lookups and short classifications to flagship models incurs `10x–33x` higher token pricing (`$2.50/$10.00` per 1M tokens for `gpt-4o` vs. `$0.075/$0.30` for `gemini-3.5-flash`).
2. **Brittle single-provider integrations:** Direct SDK calls lack unified retry backoff, timeout guards, circuit breakers, or cross-provider fallback when rate limits, outages, or quota exhaustion occur.
3. **Lack of cost & routing observability:** Without centralized token/cost accounting, cache-hit tracking, and empirical strategy comparison, teams cannot quantify latency vs. cost savings.

### Why Intelligent LLM Routing Matters

Routing simple and routine prompts (`SIMPLE`) to ultra-fast low-cost models (`gemini-3.5-flash`), balanced tasks (`MEDIUM`) to mid-tier models (`gpt-4o-mini`), and reasoning/code-heavy workloads (`COMPLEX`) to frontier models (`gpt-4o`) reduces total API spend while reserving high-capacity reasoning for prompts that genuinely require it. Because routing decisions happen locally in Python before network I/O (`~2.84 ms` average with `LogisticRegression`), the classification overhead is negligible relative to upstream LLM generation latency.

---

## System Architecture

```mermaid
flowchart TD
    Client["Client / Web Dashboard (/dashboard) / Swagger (/docs)"] --> MW["HTTP Middleware: X-Correlation-ID + Body Size Cap (413) + CORS + Security Headers"]
    MW --> Demo["POST /demo/generate (Zero-Key Safe Mock Mode)"]
    MW --> Pipe["POST /pipeline/generate (Sliding-Window Rate Limiter + SHA-256 Memory/Redis Cache)"]
    MW --> Route["POST /routing/generate & POST /routing/ml/generate"]
    Pipe --> GW["GatewayOrchestrator.execute()"]
    Route --> GW
    Demo --> GW
    GW --> Override{"model_override?"}
    Override -- Yes --> PR["ProviderRouter & CostEstimator (Decimal USD Rate Card)"]
    Override -- No --> Mode{"ML_ROUTING_ENABLED?"}
    Mode -- True --> ML["MLRouter.predict() (313 Features: TF-IDF + PromptSignalExtractor)"]
    Mode -- False --> Heur["PromptAnalyzer.analyze() (Rule-Based Scoring)"]
    ML -- Success --> PR
    ML -- "Fallback (missing/corrupt/invalid)" --> Heur
    Heur --> PR
    PR --> Exec{"Execution Mode"}
    Exec -- "DEMO_MODE=true or /demo" --> DP["DemoProvider (Simulated Output, actual_cost=None)"]
    Exec -- "Live" --> CB["ProviderHealthTracker Circuit Check + Bounded Retry / Exp. Backoff"]
    CB -- "Primary Failure / Circuit Open" --> FB["Single-Attempt Fallback Provider"]
    DP --> Store["SQLite WAL (usage_records) + MetricsRegistry (/monitoring/*)"]
    CB --> Store
    FB --> Store
```

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **API & Validation** | FastAPI `0.115.5`, Uvicorn `0.32.1`, Pydantic v2, `pydantic-settings` |
| **Machine Learning** | `scikit-learn >= 1.9.0`, `joblib >= 1.6.0`, NumPy, SciPy |
| **LLM Providers** | `google-genai >= 3.6`, `openai >= 1.50.0`, offline `DemoProvider` |
| **Storage & Caching** | SQLite (WAL mode), TTL + LRU in-memory `ResponseCache`, optional `redis >= 5.2.0` (`redis.asyncio`) |
| **Security & Reliability** | `SecretRedactionFilter`, `hmac.compare_digest` admin key check, sliding-window `RateLimiter`, `ProviderHealthTracker` circuit breaker |
| **Dashboard UI** | Single-page Vanilla JS + Chart.js `4.4.1` served at `GET /dashboard` |
| **Testing & Packaging** | Pytest `8.3.4`, `pytest-asyncio`, `httpx`, Ruff `0.8.4`, MyPy `1.14.0` (`strict = true`), Docker & Docker Compose |

---

## Key Features (Phases 1–10)

- **Intelligent ML & Rule-Based Routing:** Three trained classifiers (`logistic_regression`, `random_forest`, `gradient_boosting`) sharing a 313-feature preprocessing pipeline, plus deterministic `PromptAnalyzer` scoring and seamless fallback on disabled, missing, or invalid ML configuration.
- **Provider Abstraction & Fault Tolerance:** Unified `BaseProvider` interface for `GeminiProvider` and `OpenAIProvider`, `asyncio.wait_for` timeouts, empty/invalid payload checks, bounded exponential-backoff retries (`PROVIDER_MAX_RETRIES`, `0–5`) strictly on retryable errors, `ProviderHealthTracker` cooldown circuit breakers, and single-attempt cross-provider fallback.
- **Pipeline Caching & Rate Limiting:** SHA-256 digest cache keys (raw prompts never stored in cache keys), in-memory TTL + LRU cache, optional async Redis backend (`REDIS_ENABLED=true`) with automatic memory fallback, zero-cost cache-hit accounting, and per-client sliding-window rate limiting with trusted-proxy `X-Forwarded-For` checks.
- **Deterministic Decimal Cost Estimation & Analytics:** Published per-1M-token rate cards in `CostEstimator`, strict separation of `estimated_*` vs. provider-reported `actual_*` billing costs, daily/monthly budget thresholds (`NORMAL`, `WARNING`, `CRITICAL`, `EXCEEDED`), and privacy-preserving SQLite persistence (zero raw prompt/completion text stored).
- **Security Hardening & Runtime Observability:** Automatic log and exception credential redaction (`AIza...`, `sk-...`, `Bearer ...`), `X-Correlation-ID` tracing, HTTP `413` body-size caps, env-driven CORS, optional `PIPELINE_ADMIN_API_KEY` protection on administrative routes, and `/monitoring/{metrics,health,readiness}`.
- **Interactive Dashboard & Safe Demo Mode:** Built-in web UI (`/dashboard`), OpenAPI/Swagger request & response examples (`/docs`), and zero-credential `POST /demo/generate` simulation.

---

## ML Pipeline Explanation

1. **Feature Extraction (`app/routing/ml_features.py` & `scripts/train_classifiers.py`):**
   - **Text N-grams (`TfidfVectorizer`):** Unigrams and bigrams (`ngram_range=(1, 2)`, `max_features=300`, `lowercase=True`) -> `300` features.
   - **Structural & Stylistic Signals (`PromptSignalExtractor` + `StandardScaler`):** `13` numeric signals: `char_count`, `word_count`, `avg_word_len`, `line_count`, `question_count`, `reasoning_hits`, `simple_hits`, `code_hits`, `has_code_block`, `has_json`, `has_list`, `symbol_count`, `symbol_density`.
   - Combined via scikit-learn `FeatureUnion` (`313` total features) and serialized in `models/feature_pipeline.joblib`.
2. **Leakage-Free Cross-Validation (`scripts/train_classifiers.py`):**
   - Each `StratifiedKFold(n_splits=4, shuffle=True, random_state=42)` iteration fits a fresh `Pipeline([("features", build_feature_union()), ("clf", clone(estimator))])` solely on that fold's training split so TF-IDF vocabulary, IDF weights, and `StandardScaler` statistics never leak from validation folds.
3. **Model Precedence & Heuristic Fallback (`app/routing/ml_router.py`):**
   - Precedence order: per-request `classifier_model` > runtime switch (`POST /routing/ml/models/active`) > `Settings.ml_default_classifier` > `models/metadata.json` (`default_classifier`) > `"gradient_boosting"`.
   - **Tier Mapping:** `SIMPLE -> gemini/gemini-3.5-flash`, `MEDIUM -> openai/gpt-4o-mini`, `COMPLEX -> openai/gpt-4o`.

---

## Evaluation Methodology & Actual Measured Results

> **Important Distinction:** Cross-validation metrics measure performance on the `57`-sample curated training corpus, while strategy comparisons come from an **independent `36`-sample synthetic offline benchmark** (`offline_mock`, deterministic `CostEstimator` rate cards, `human_verified=False`). Live OpenAI provider benchmarking and human response-quality judging were **not** executed due to OpenAI billing credit limits.

### 1. Leakage-Free 4-Fold Cross-Validation (`models/metadata.json`, `57` Training Prompts: `25 SIMPLE`, `20 MEDIUM`, `12 COMPLEX`)

| Classifier | CV Mean Acc | OOF Acc | Macro Precision | Macro Recall | Macro F1 | Avg Sample Latency | Artifact Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gradient_boosting` | `0.9821` | `0.9825` | `0.9841` | `0.9867` | `0.9848` | `0.531 ms` | `187,353 B` |
| `random_forest` | `0.9476` | `0.9474` | `0.9565` | `0.9167` | `0.9273` | `1.051 ms` | `223,345 B` |
| `logistic_regression` | `0.9155` | `0.9123` | `0.9257` | `0.9122` | `0.9186` | `0.585 ms` | `8,431 B` |

### 2. Independent 6-Strategy Offline Evaluation (`36` Disjoint Prompts: `12 SIMPLE`, `12 MEDIUM`, `12 COMPLEX`, `seed=20261201`)

| Strategy | Tier Accuracy | Macro F1 | Avg Latency (ms) | P95 Latency (ms) | Est. Total Cost (USD) | Savings vs. `always_strong` | Strong-Model Match Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`logistic_regression`** | **`77.78%`** (`0.7778`) | **`0.7605`** | `2.840` | `4.731` | `$0.089452` | **`62.28%`** | `0.3611` (`13/36` `gpt-4o`) |
| `random_forest` | `72.22%` (`0.7222`) | `0.7171` | `23.117` | `29.969` | `$0.063633` | `73.17%` | `0.2500` (`9/36` `gpt-4o`) |
| `gradient_boosting` | `72.22%` (`0.7222`) | `0.7067` | `5.476` | `8.823` | `$0.102312` | `56.86%` | `0.4167` (`15/36` `gpt-4o`) |
| `heuristic` | `52.78%` (`0.5278`) | `0.4533` | `0.105` | `0.130` | `$0.002030` | `99.14%` | `0.0000` (`36/36` `gemini-3.5-flash`) |
| `always_cheap` | `33.33%` (`0.3333`) | `0.1667` | `0.0003` | `0.0006` | `$0.000959` | `99.60%` | `0.0000` (`36/36` `gemini-3.5-flash`) |
| `always_strong` | `33.33%` (`0.3333`) | `0.1667` | `0.0003` | `0.0005` | `$0.237154` | `0.00%` | `1.0000` (`36/36` `gpt-4o`) |

**Key Empirical Finding:** Despite `gradient_boosting` scoring highest in 4-fold CV on the small training corpus (`98.21%`), **`logistic_regression` generalized best on the unseen 36-sample benchmark (`77.78%` accuracy, `0.7605` Macro F1, `62.28%` estimated savings vs. `always_strong`)**. All three models confused `7/12` unseen `SIMPLE` prompts (especially short classification tasks) as `MEDIUM`, and under default `OPENAI_MODEL=gpt-4o-mini`, heuristic `ProviderRouter` routed all `36/36` prompts to cheaper `gemini-3.5-flash`.

---

## Interactive Dashboard

Captured from the live gateway running locally in **Safe Demo Mode** (`DEMO_MODE=true`, zero API keys required) at `http://localhost:8000/dashboard`:

![LLM Cost Autopilot Gateway Dashboard](docs/screenshots/dashboard_overview.png)

*(See [`DEMO_GUIDE.md`](DEMO_GUIDE.md) for a step-by-step recruiter and interviewer walkthrough.)*

---

## Installation & Environment Setup

```powershell
# 1. Navigate to the repository directory
cd "LLM Cost Autopilot Gateway"

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate       # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment template (never commit real .env files)
copy .env.example .env
```

Key environment variables (defined in [`.env.example`](.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `DEMO_MODE` | `false` | Global mock provider mode (runs without API keys) |
| `GEMINI_API_KEY` / `OPENAI_API_KEY` | *(empty)* | Live upstream API credentials (`SecretStr`) |
| `DATABASE_PATH` | `gateway.db` | SQLite database file path (WAL mode) |
| `ML_ROUTING_ENABLED` | `true` | Enable ML prediction vs. rule-based routing in gateway |
| `ML_DEFAULT_CLASSIFIER` | *(unset)* | Optional classifier override (`logistic_regression`, `gradient_boosting`, `random_forest`) |
| `PROVIDER_MAX_RETRIES` | `2` | Bounded retries (`0–5`) on transient primary provider errors |
| `REDIS_ENABLED` / `REDIS_URL` | `false` / `redis://localhost:6379/0` | Optional async Redis response cache |
| `PIPELINE_ADMIN_API_KEY` | *(unset)* | Optional `X-Admin-Key` / Bearer secret for admin routes |
| `MAX_REQUEST_BODY_BYTES` | `262144` | Request body size limit (HTTP `413` guard) |
| `CORS_ALLOWED_ORIGINS` | `["http://localhost:3000",...]` | Explicit CORS allowlist |

---

## Running the Gateway

### Safe Demo Mode (No API Keys Required)

```powershell
$env:DEMO_MODE="true"; .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Normal Local Execution

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
# Alternative CLI wrapper with port-conflict diagnostics:
.\.venv\Scripts\python.exe main.py --port 8000
```

Once running:
- **Interactive Dashboard:** `http://localhost:8000/dashboard`
- **Swagger UI (with OpenAPI examples):** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

### Docker & Docker Compose

> **Verification Note:** `Dockerfile`, `.dockerignore`, and `docker-compose.yml` are statically validated in automated tests; live `docker build` / `docker compose up` was not run locally because the Docker CLI is unavailable on this Windows build host.

```bash
# Standalone container (in-memory cache + persistent gateway_data:/app/data volume)
docker compose up --build

# Safe Demo Mode inside Docker (zero API keys needed)
DEMO_MODE=true docker compose up --build

# Gateway + optional Redis 7 Alpine container
REDIS_ENABLED=true REDIS_URL=redis://redis:6379/0 docker compose --profile with-redis up --build
```

---

## API Overview (`40` Registered FastAPI Routes)

| Group | Endpoints | Purpose |
|---|---|---|
| **Core & UI** | `GET /`, `GET /health`, `GET /dashboard` | Root metadata, service liveness, interactive web UI |
| **Safe Demo** | `GET /demo/status`, `POST /demo/generate` | Zero-key routing & cost simulation with explicit mock labels |
| **Routing** | `POST /routing/analyze`, `POST /routing/generate` | Heuristic complexity inspection & main intelligent gateway execution |
| **ML Routing** | `GET /routing/ml/health`, `GET /routing/ml/models`, `POST /routing/ml/predict`, `POST /routing/ml/generate`, `POST /routing/ml/models/active` *(admin-protected when key set)* | ML classifier telemetry, standalone prediction, ML execution, active model switching |
| **Pipeline** | `POST /pipeline/generate`, `GET /pipeline/status`, `GET /pipeline/cache/stats`, `DELETE /pipeline/cache` *(admin-protected when key set)*, `GET /pipeline/rate-limiter/stats` | Rate-limited + cached generation and cache/limiter telemetry |
| **Analytics** | `GET /analytics/summary`, `GET /analytics/providers`, `GET /analytics/models`, `GET /analytics/complexity`, `GET /analytics/savings`, `GET /analytics/budget`, `GET /analytics/history` | Privacy-safe cost, model, complexity, savings, budget & history queries |
| **Evaluation** | `GET /evaluation/health`, `POST /evaluation/run` *(admin-protected when key set)*, `GET /evaluation/summary`, `GET /evaluation/comparison`, `GET /evaluation/results` | Trigger and inspect 6-strategy Phase 7 evaluations |
| **Monitoring** | `GET /monitoring/metrics`, `GET /monitoring/health`, `GET /monitoring/readiness` | Runtime observability snapshot & Kubernetes/Docker probes |
| **Direct Providers** | `POST /providers/gemini/generate`, `GET /providers/gemini/health`, `POST /providers/openai/generate`, `GET /providers/openai/health` | Direct provider passthrough & readiness diagnostics |

---

## Testing & Quality Verification

```powershell
# Run full automated test suite (excluding 2 live external API integration tests)
.\.venv\Scripts\python.exe -m pytest tests/ -m "not integration" -v --tb=short

# Static linting & formatting checks
.\.venv\Scripts\python.exe -m ruff check app/ tests/ scripts/

# Strict static typing across all 46 application modules
.\.venv\Scripts\python.exe -m mypy app/

# Retrain ML classifiers (leakage-free 4-fold CV) or re-run 6-strategy offline evaluation
.\.venv\Scripts\python.exe scripts/train_classifiers.py
.\.venv\Scripts\python.exe scripts/run_evaluation.py --mode offline
```

Latest verified suite status:
- **Pytest:** `283 passed, 2 deselected` in `25.03s` (live `test_real_gemini_generate` and `test_real_openai_generate` deselected).
- **Ruff:** `All checks passed!`.
- **MyPy (`strict = true`):** `Success: no issues found in 46 source files`.
- **SQLite (`gateway.db`):** `PRAGMA integrity_check` -> `[('ok',)]`.

---

## Project Structure

```text
├── app/
│   ├── analytics/          # Savings, budget health, provider/model aggregations
│   ├── api/                # 11 FastAPI routers, Pydantic schemas, /dashboard HTML
│   ├── core/               # Config, LRU/Redis cache, rate limiter, security, observability
│   ├── evaluation/         # 36-prompt disjoint dataset, 6-strategy evaluator, SQLite repo
│   ├── providers/          # BaseProvider, GeminiProvider, OpenAIProvider, DemoProvider
│   ├── routing/            # PromptAnalyzer, MLRouter, ProviderRouter, GatewayOrchestrator, CostEstimator
│   └── storage/            # SQLite WAL UsageRepository & migrations
├── docs/screenshots/       # Verified dashboard UI capture
├── models/                 # Trained .joblib feature pipeline, 3 classifiers, metadata.json
├── reports/                # Machine-readable Phase 7 evaluation JSON export
├── scripts/                # Leakage-free training & offline/live evaluation CLIs
├── tests/                  # 14 test modules (283 offline + 2 live integration tests)
├── Dockerfile
├── docker-compose.yml
├── DEMO_GUIDE.md
├── PROJECT_PRESENTATION.md
├── INTERVIEW_PREPARATION.md
├── FINAL_PROJECT_REPORT.md
└── requirements.txt
```

---

## Known Limitations

- **Scoped Built-In Authentication:** `PIPELINE_ADMIN_API_KEY` protects administrative routes (`DELETE /pipeline/cache`, `POST /routing/ml/models/active`, `POST /evaluation/run`) when configured; generation, dashboard, analytics, and monitoring endpoints expect an upstream reverse proxy or API gateway for user authentication in public deployments.
- **External Provider Billing & Quality Judging:** Live OpenAI execution requires funded billing credits; empirical response quality compared against `gpt-4o` (`quality_vs_always_strong`) remains unmeasured in `offline_mock` mode.
- **Synthetic Training & Evaluation Labels:** The `57` training prompts and `36` independent evaluation prompts carry synthetic/curated labels (`human_verified=False`) rather than human-annotated production traffic.
- **Process-Local In-Memory State:** Even with `REDIS_ENABLED=true` for shared response caching, `RateLimiter`, `MetricsRegistry`, `ProviderHealthTracker`, and runtime active-model switches remain process-local in memory.
- **Mocked Redis & Static Docker Validation:** Redis caching was verified against mocked async Redis clients (no live Redis daemon on host), and Docker manifests were verified statically without a live Docker daemon.
