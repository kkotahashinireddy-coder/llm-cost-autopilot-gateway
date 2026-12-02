# Project Presentation — LLM Cost Autopilot Gateway

## 1. The Problem Being Solved

Production teams adopting Large Language Models commonly default to a single flagship model (such as `gpt-4o`) for every user request. While simple to wire up, this creates three systemic bottlenecks:

1. **Unnecessary Inference Spend:** Trivial lookups (`"What is the capital of France?"`) and short classifications are billed at frontier token rates (`$2.50` / 1M input tokens and `$10.00` / 1M output tokens for `gpt-4o`) instead of lightweight tiers like `gemini-3.5-flash` (`$0.075` / `$0.30` per 1M tokens) or `gpt-4o-mini` (`$0.15` / `$0.60`).
2. **Single-Provider Fragility:** Calling an upstream SDK directly exposes applications to unhandled timeouts, transient HTTP errors, and billing/quota outages with no automated cross-provider failover.
3. **Opaque Cost & Routing Trade-offs:** Without persistent privacy-safe telemetry or repeatable offline strategy comparisons, engineering teams cannot prove whether a routing heuristic or ML classifier actually saves money without degrading routing accuracy.

---

## 2. Proposed Solution

**LLM Cost Autopilot Gateway** is a FastAPI-based multi-provider AI gateway that intercepts incoming prompts, predicts task complexity before upstream dispatch, routes each request to an optimal cost-capability tier (`gemini-3.5-flash`, `gpt-4o-mini`, or `gpt-4o`), and provides enterprise-grade resilience, caching, observability, and portfolio demonstration tooling:

- **Dual Routing Intelligence:** Combines fast scikit-learn classifiers (`logistic_regression`, `random_forest`, `gradient_boosting`) trained on `313` prompt features with a deterministic rule-based analyzer (`PromptAnalyzer`) as a zero-failure fallback.
- **Resilient Execution Pipeline:** Sliding-window rate limiting, SHA-256 memory/Redis caching, `asyncio.wait_for` timeouts, exponential-backoff retries strictly on retryable errors, `ProviderHealthTracker` circuit breaking, and single-attempt fallback to an alternative provider.
- **Zero-Key Interactive Demonstration:** Includes an integrated dashboard (`GET /dashboard`) and `POST /demo/generate` (`DemoProvider`) so reviewers can exercise ML routing, cost estimation, and 6-strategy evaluation offline without API credits.

---

## 3. System Architecture

```mermaid
flowchart LR
    C["Client / /dashboard / /docs"] --> MW["Middleware Layer\nCorrelation ID | 413 Size Cap | CORS | Security Headers"]
    MW --> API["FastAPI Routers (40 Routes)\n/routing | /pipeline | /demo | /analytics | /evaluation | /monitoring"]
    API --> Pipe["RateLimiter + ResponseCache\n(Memory LRU or Optional Redis)"]
    API --> GW["GatewayOrchestrator"]
    GW --> ML["MLRouter (313 Features)\nor Heuristic PromptAnalyzer"]
    ML --> PR["ProviderRouter + CostEstimator\n(Decimal Rate Cards)"]
    PR --> Prov["GeminiProvider | OpenAIProvider | DemoProvider\n(Retries + Circuit Breaker + Fallback)"]
    Prov --> DB["SQLite WAL (usage_records, evaluation_*)\n+ In-Memory MetricsRegistry"]
```

### Core Architectural Layers
1. **HTTP & Security Boundary (`app/main.py`, `app/core/security.py`):** Assigns `X-Correlation-ID`, enforces `MAX_REQUEST_BODY_BYTES` (`262,144` bytes -> `413`), sets security headers (`X-Content-Type-Options`, `X-Frame-Options`), applies explicit CORS origins, and redacts credentials across logs and exception payloads.
2. **Routing Intelligence (`app/routing/`):** `MLRouter` + `PromptAnalyzer` + `ProviderRouter` map `SIMPLE`/`MEDIUM`/`COMPLEX` predictions into primary and alternative provider/model pairs.
3. **Resilience & Caching (`app/core/cache.py`, `app/core/rate_limiter.py`, `app/routing/health_tracker.py`):** Per-client rate buckets, normalized SHA-256 response cache with optional `redis.asyncio` fallback, and per-provider circuit cooldowns (`60s` default).
4. **Storage & Analytics (`app/storage/database.py`, `app/analytics/service.py`, `app/evaluation/`):** WAL-mode SQLite storing privacy-safe telemetry (zero prompt or completion text saved) plus independent evaluation tables.

---

## 4. Machine Learning Methodology

- **Feature Engineering (`app/routing/ml_features.py`, `scripts/train_classifiers.py`):**
  - `TfidfVectorizer(ngram_range=(1, 2), max_features=300, lowercase=True)` extracts `300` lexical n-gram features.
  - `PromptSignalExtractor` computes `13` domain-specific numerical features (`char_count`, `word_count`, `avg_word_len`, `line_count`, `question_count`, `reasoning_hits`, `simple_hits`, `code_hits`, `has_code_block`, `has_json`, `has_list`, `symbol_count`, `symbol_density`), normalized with `StandardScaler`.
- **Leakage Prevention (Phase 7):** Initially in Phase 6, fitting `FeatureUnion` before cross-validation caused validation n-gram/IDF leakage (`gradient_boosting` showed an inflated `1.0000` CV score). Phase 7 moved `build_feature_union()` inside each `StratifiedKFold(n_splits=4)` `Pipeline`, dropping `gradient_boosting` CV accuracy to `0.9821` and eliminating data leakage.
- **Candidate Models:** `LogisticRegression(C=1.5, max_iter=1000, solver="lbfgs")`, `RandomForestClassifier(n_estimators=100, max_depth=10)`, and `GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4)`.

---

## 5. Key Technical Challenges & Engineering Decisions

| Challenge | Engineering Decision | Rationale |
|---|---|---|
| **Cross-validation data leakage** | Encapsulated `FeatureUnion` + classifier in a per-fold `Pipeline` during `StratifiedKFold` | Ensures TF-IDF vocabulary, IDF weights, and `StandardScaler` means/variances never see held-out fold data. |
| **Overfitting on small (`57`-sample) dataset** | Added a strictly disjoint `36`-sample Phase 7 evaluation set across `6` task categories | Revealed that `LogisticRegression` (`77.78%` unseen accuracy) outperformed `GradientBoosting` (`72.22%`) despite lower CV score. |
| **Zero-duplication provider fallback** | Retries run *only* on primary retryable errors (`PROVIDER_MAX_RETRIES`); fallback gets `max_retries=0` | Prevents multiplying latency and billing cost during cross-provider failover. |
| **Accurate cache & failure accounting** | Cache hits set `actual_*_cost = $0.00` and credit `avoided_estimated_cost_usd`; failed calls record `$0.00` | Avoids inflating spend dashboards with phantom provider charges. |
| **Recruiter usability without API credits** | Built `DemoProvider` (`DEMO_MODE=true` / `POST /demo/generate`) keeping `actual_total_cost=None` | Lets interviewers test real ML/heuristic routing cleanly without leaking keys or inventing billing totals. |
| **Privacy-preserving persistence** | Excluded raw prompts/completions from SQLite tables and Redis cache keys (SHA-256 digests) | Prevents PII/sensitive prompt leakage in analytics DBs and logs. |

---

## 6. Evaluation Results

### Offline Cross-Validation (`57` Training Prompts, Leakage-Free 4-Fold Stratified CV)
- `gradient_boosting`: `98.21%` CV mean accuracy (`0.9848` Macro F1, `0.531 ms` fold sample latency)
- `random_forest`: `94.76%` CV mean accuracy (`0.9273` Macro F1, `1.051 ms` fold sample latency)
- `logistic_regression`: `91.55%` CV mean accuracy (`0.9186` Macro F1, `0.585 ms` fold sample latency)

### Independent Offline Strategy Benchmark (`36` Disjoint Prompts, `offline_mock` Rate Cards)
- **`logistic_regression`:** **`77.78%`** accuracy, **`0.7605`** Macro F1, **`2.840 ms`** avg latency, **`$0.089452`** est. total cost (**`62.28%` estimated savings vs. `always_strong`** `$0.237154`), `13/36` routed to `gpt-4o`.
- **`random_forest`:** `72.22%` accuracy, `0.7171` Macro F1, `23.117 ms` avg latency, `$0.063633` est. cost (`73.17%` savings), `9/36` `gpt-4o`.
- **`gradient_boosting`:** `72.22%` accuracy, `0.7067` Macro F1, `5.476 ms` avg latency, `$0.102312` est. cost (`56.86%` savings), `15/36` `gpt-4o`.
- **`heuristic`:** `52.78%` accuracy, `0.4533` Macro F1, `0.105 ms` avg latency (`$0.002030`, `99.14%` savings — conservative because default `OPENAI_MODEL=gpt-4o-mini` directed all `36/36` prompts to `gemini-3.5-flash`).
- **Baselines (`always_cheap` / `always_strong`):** Both `33.33%` tier match (`0.1667` Macro F1); `$0.000959` vs. `$0.237154`.

---

## 7. Known Limitations

1. **Unverified Live OpenAI Benchmarks & Quality Scoring:** Exhausted OpenAI billing credits prevented live end-to-end 36-prompt execution; completion quality vs. `gpt-4o` is unmeasured (`status="not_measured_offline_mock"`).
2. **Synthetic Tier Labels:** Neither the `57` training prompts nor the `36` independent evaluation prompts have undergone external human annotation (`human_verified=False`).
3. **Training Coverage Gap (`SIMPLE -> MEDIUM`):** Short unseen classification prompts were missing from the `57`-prompt training set, causing all 3 models to route `7/12` `SIMPLE` evaluation prompts to `MEDIUM` (`gpt-4o-mini`).
4. **Scoped Endpoint Auth & Local State:** `PIPELINE_ADMIN_API_KEY` protects administrative routes when configured; public deployments require reverse-proxy auth, and `RateLimiter` / `MetricsRegistry` / `ProviderHealthTracker` remain process-local.
5. **Host Environment Constraints:** Docker manifests passed unit tests statically (Docker CLI absent on Windows host), and Redis fallback was validated via async mocks rather than a live Redis server.

---

## 8. Future Improvements

1. **Human-Verified Production Dataset & Active Learning:** Curate `500+` real prompts (specifically covering classification, extraction, multi-turn chat, and ambiguous coding) with human quality rubrics and LLM-as-a-judge evaluation against `gpt-4o`.
2. **Promote `logistic_regression` & Calibrate Confidence Thresholds:** Set `logistic_regression` as the default classifier based on superior unseen generalization, and route low-confidence predictions (`confidence < threshold`) conservatively to higher-capability tiers.
3. **Distributed Control-Plane State:** Move `RateLimiter`, `ProviderHealthTracker`, and runtime active-model selection to shared Redis state for horizontal multi-replica deployments, paired with live `docker compose --profile with-redis` CI verification.
4. **End-to-End API Authentication & Tenant Quotas:** Add per-tenant API keys/JWT validation and per-tenant SQLite/PostgreSQL budget enforcement.
