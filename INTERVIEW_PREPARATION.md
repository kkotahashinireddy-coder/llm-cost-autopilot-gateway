# Technical Interview Preparation — LLM Cost Autopilot Gateway

This guide contains **24 technical interview questions and implementation-accurate answers** grounded directly in the LLM Cost Autopilot Gateway codebase.

---

### 1. LLM Gateways & Architecture

**Q1. What problem does an LLM Gateway solve compared to calling provider SDKs directly from application code?**
- **Answer:** Calling `google-genai` or `openai` directly couples business logic to one vendor's client, pricing tier, and failure modes. Our gateway centralizes a `BaseProvider` abstraction (`GeminiProvider`, `OpenAIProvider`, `DemoProvider`), pre-dispatch complexity routing (`MLRouter` / `PromptAnalyzer`), deterministic cost estimation (`CostEstimator`), response caching, rate limiting, retries, circuit breaking, fallback, and privacy-safe SQLite telemetry behind one unified REST API.

**Q2. How does a request flow end-to-end through `/pipeline/generate` versus `/routing/generate`?**
- **Answer:** Every HTTP request first passes through FastAPI middleware in `app/main.py` (`X-Correlation-ID` binding, `MAX_REQUEST_BODY_BYTES` `413` size cap, CORS, and security headers).
  - `POST /routing/generate` invokes `GatewayOrchestrator.execute()`, performing routing prediction (`MLRouter` if `ML_ROUTING_ENABLED=true`, else `PromptAnalyzer`), provider/model validation, retry/circuit-breaker execution (or `DemoProvider` if `DEMO_MODE=true`), `MetricsRegistry` recording, and SQLite persistence.
  - `POST /pipeline/generate` wraps that same `GatewayOrchestrator.execute()` path with an upfront sliding-window `RateLimiter` (`429` with `Retry-After`) and a normalized SHA-256 `ResponseCache` lookup (`0` tokens and `$0.00` actual cost on cache hits).

---

### 2. FastAPI & Backend Design

**Q3. How is validation, dependency separation, and OpenAPI ergonomics handled in FastAPI?**
- **Answer:** Request and response contracts live in Pydantic v2 schemas (`app/api/schemas.py`, `pipeline_schemas.py`, `ml_routing_schemas.py`, `evaluation_schemas.py`) with strict bounds (`min_length`, `max_length`, `gt=0`, `Literal` enums). `Settings` uses `pydantic_settings.BaseSettings` cached via `@lru_cache` (`get_settings()`). Endpoint handlers stay thin—translating HTTP inputs into service/orchestrator calls and mapping typed domain exceptions (`InvalidModelOverrideError` -> `422`, `AllProvidersFailedError` -> `502`)—while rich `openapi_examples` and `responses={200: ...}` populate `/docs`.

**Q4. Why does `GatewayOrchestrator` validate `model_override` before calling any provider?**
- **Answer:** `ProviderRouter.validate_provider_model()` verifies that a manual override is non-empty, belongs to a supported family (`gemini-*` or `gpt-*`/`o1*`/`o3*`/`o4*`), and matches the target provider. Running this in both `ProviderRouter.route()` and defensively in `GatewayOrchestrator.execute()` prevents nonsensical cross-vendor calls (like sending `gpt-4o` to `GeminiProvider`) and returns an immediate `422` without wasting provider quota or triggering false fallbacks.

---

### 3. ML Classification & TF-IDF

**Q5. Why frame prompt routing as a 3-class classification task (`SIMPLE`, `MEDIUM`, `COMPLEX`) rather than predicting token count directly?**
- **Answer:** Token length alone poorly reflects reasoning difficulty. A short prompt like `"Prove sqrt(2) is irrational and prove irrationals are uncountable"` requires frontier reasoning (`COMPLEX` -> `gpt-4o`), whereas a longer repetitive summarization or formatting request may fit `MEDIUM` (`gpt-4o-mini`), and a simple fact/translation belongs on `SIMPLE` (`gemini-3.5-flash`). Three discrete complexity tiers map cleanly to three cost-capability model tiers (`ROUTING_MAP`).

**Q6. What features enter the ML classifiers and why combine TF-IDF with `PromptSignalExtractor`?**
- **Answer:** `build_feature_union()` combines two branches totaling **313 features**:
  1. `TfidfVectorizer(ngram_range=(1, 2), max_features=300, lowercase=True)` — captures domain vocabulary and two-word intent phrases (e.g., `"capital of"`, `"step-by-step"`, `"distributed"`).
  2. `PromptSignalExtractor` + `StandardScaler()` — `13` continuous/binary structural signals (`char_count`, `word_count`, `avg_word_len`, `line_count`, `question_count`, `reasoning_hits`, `simple_hits`, `code_hits`, `has_code_block`, `has_json`, `has_list`, `symbol_count`, `symbol_density`).
  Pairing sparse n-grams with structural heuristics helps generalize even when exact phrasing isn't in a tiny training vocabulary.

**Q7. Why must the 13 `PromptSignalExtractor` features go through `StandardScaler`, while TF-IDF outputs do not?**
- **Answer:** Raw `char_count` (`10–1500+`) and `symbol_count` operate on completely different numeric scales than binary indicators (`has_code_block` in `{0, 1}`) or TF-IDF L2-normalized values (`[0, 1]`). Without `StandardScaler`, `LogisticRegression`'s L2 regularization penalty would disproportionately shrink coefficients of small-scale signals and destabilize gradient convergence (`lbfgs`).

---

### 4. Feature Leakage & Stratified Cross-Validation

**Q8. What was the Phase 6 feature leakage bug, and how did Phase 7 fix it?**
- **Answer:** In Phase 6, `train_classifiers.py` called `FeatureUnion.fit_transform(prompts)` on **all 57 prompts** before running 4-fold cross-validation. That allowed validation-fold prompts to influence TF-IDF vocabulary selection, IDF document-frequency weights, and `StandardScaler` means/variances during CV evaluation—inflating `GradientBoosting` CV accuracy to `1.0000`.
  In Phase 7, `evaluate_cv_leakage_free()` constructs a fresh `Pipeline([("features", build_feature_union()), ("clf", clone(estimator))])` *inside* each CV fold loop, fitting solely on `X_tr_text`. Removing leakage dropped `gradient_boosting` CV accuracy from `1.0000` to `0.9821`.

**Q9. Why use `StratifiedKFold(n_splits=4, shuffle=True, random_state=42)` instead of standard K-Fold or a single train/test split?**
- **Answer:** The training set has only **57 samples** and is slightly imbalanced (`25 SIMPLE`, `20 MEDIUM`, `12 COMPLEX`). Standard K-Fold or one split risks folds with too few `COMPLEX` examples (only 3 per fold at `n_splits=4`), introducing noisy macro precision/recall metrics. `StratifiedKFold` preserves exact class proportions in every fold and produces out-of-fold (`oof`) predictions across all 57 samples deterministically.

---

### 5. Logistic Regression, Random Forest, Gradient Boosting & Model Selection

**Q10. Compare how `LogisticRegression`, `RandomForestClassifier`, and `GradientBoostingClassifier` behave on this 313-feature dataset.**
- **Answer:**
  - `LogisticRegression(C=1.5, max_iter=1000, solver="lbfgs")`: Linear hyperplane over high-dimensional sparse TF-IDF + scaled features (`8.4 KB` artifact). Low variance—less prone to memorizing small-sample quirks.
  - `RandomForestClassifier(n_estimators=100, max_depth=10)`: Bagged decision trees averaging random feature subsets (`223 KB` artifact), slower per-sample inference (`23.12 ms` avg in offline eval).
  - `GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4)`: Sequential additive trees (`187 KB` artifact) capable of fitting subtle interactions on the 57 training samples (`98.21%` CV) at `0.531 ms` fold latency.

**Q11. Why did `LogisticRegression` beat `GradientBoosting` on the unseen 36-prompt benchmark despite losing in CV?**
- **Answer:** With `313` features and only `57` training samples (`p >> n`), high-capacity tree ensembles (`GradientBoosting` with `max_depth=4`) easily overfit training-corpus phrasing. On the strictly disjoint `36`-prompt benchmark (`app/evaluation/dataset.py`), `LogisticRegression`'s L2-regularized linear boundary generalized better: **`77.78%` accuracy / `0.7605` Macro F1** vs. `72.22%` / `0.7067` for `GradientBoosting` and `72.22%` / `0.7171` for `RandomForest`.

**Q12. How is runtime model selection precedence implemented without redeploying the service?**
- **Answer:** `MLRouter` follows a deterministic 5-level hierarchy:
  1. Per-request `classifier_model` (`POST /routing/ml/predict`, `/routing/ml/generate`, or `/demo/generate`).
  2. Runtime override via `POST /routing/ml/models/active` (process-local, optionally protected by `PIPELINE_ADMIN_API_KEY`).
  3. Explicit `Settings.ml_default_classifier` environment setting.
  4. `default_classifier` in `models/metadata.json` (`gradient_boosting`).
  5. Hardcoded safe default `"gradient_boosting"`.
  If an explicit config names an invalid classifier, `MLRouter` records `config_error` and falls back safely to heuristic routing rather than crashing startup.

---

### 6. Fallback Mechanisms & Reliability

**Q13. How does the gateway avoid infinite retry loops or duplicate expensive calls during provider failures?**
- **Answer:** In `GatewayOrchestrator._call_provider_with_retry()`:
  - **Primary provider:** Only errors with `is_retryable=True` (timeouts, transient server errors, rate limits) retry up to `provider_max_retries` (`0–5`) with bounded exponential backoff (`base * 2^attempt`, capped by `provider_retry_max_delay_seconds`). Non-retryable errors (`auth`, `insufficient_quota`, `not_configured`) fail fast immediately without retrying.
  - **Fallback provider:** When primary fails (or its circuit is already open in `ProviderHealthTracker`), the gateway routes to `alternative_provider` with **`max_retries=0`** (single clean attempt) so fallback never multiplies latency or cost.

**Q14. What is the difference between `fallback_used` and `heuristic_fallback_used`?**
- **Answer:**
  - `heuristic_fallback_used=True`: Routing-tier degradation when `ML_ROUTING_ENABLED=true` is configured, yet `MLRouter` cannot predict (missing `.joblib` artifact, corrupt pickle, unknown `classifier_model`), so routing falls back to rule-based `PromptAnalyzer`. (When `ML_ROUTING_ENABLED=false` intentionally, `heuristic_fallback_used` stays `False`.)
  - `fallback_used=True`: Provider-execution failover when the primary LLM provider (`selected_provider`) is circuit-broken or fails and execution succeeds on `alternative_provider` (`final_provider`).

**Q15. How does `ProviderHealthTracker` work?**
- **Answer:** It is a thread-safe in-memory per-provider circuit breaker (`cooldown_seconds=60.0`). Fatal failures (`AUTHENTICATION_ERROR` -> `auth_error`, `INSUFFICIENT_QUOTA` -> `quota_exhausted`) trip the circuit so subsequent calls skip the primary provider immediately via `is_available()` without burning timeout latency. Once `cooldown_seconds` elapses, state transitions to `"degraded"` to allow a single half-open trial probe; success resets it to `"ready"`.

---

### 7. Redis Caching & SQLite Persistence

**Q16. How does `ResponseCache` ensure prompt privacy and seamless degradation when Redis is unavailable?**
- **Answer:** Cache keys are deterministic 32-character SHA-256 hex digests over normalized prompt + model override + token limit + routing strategy + classifier settings—no raw prompt text ever appears in Redis keys or logs. Error/None payloads are never cached. If `redis_enabled=False`, `redis` isn't installed, or `aioredis` raises an exception/timeout, `ResponseCache` catches and redacts the error, marks `redis_available=False`, switches runtime status to `"memory_fallback"`, and serves from the thread-safe in-memory TTL + LRU dictionary (`collections.OrderedDict`-style eviction via `last_accessed`).

**Q17. How is SQLite configured for concurrency, schema evolution, and privacy?**
- **Answer:** `UsageRepository` enables `PRAGMA journal_mode=WAL;` and `PRAGMA synchronous=NORMAL;` with a `15.0s` connection timeout so concurrent dashboard/analytics reads don't block inserts. Schema creation uses idempotent `CREATE TABLE IF NOT EXISTS` plus `PRAGMA table_info(usage_records)` checks running safe `ALTER TABLE ... ADD COLUMN` migrations for legacy DBs while leaving legacy `routing_strategy='heuristic'` honest (`selected_classifier=NULL`). Privacy-wise, `usage_records` contains **no prompt or completion text columns**—only token counts, costs, latencies, tiers, provider/model names, and status flags (enforced by `test_schema_contains_no_prompt_or_completion_columns`).

---

### 8. API Cost Estimation & Monitoring

**Q18. How does `CostEstimator` prevent floating-point drift and distinguish estimated vs. actual billing?**
- **Answer:** `CostEstimator` (`app/routing/cost_estimator.py`) stores `ModelPricing` per 1M tokens using `decimal.Decimal` and rounds with `ROUND_HALF_UP` (converted to float USD only at the DTO boundary). Token heuristics (`max(ceil(chars/4), ceil(words*1.30))` input, tier-based output defaults) produce `estimated_*_cost` pre-dispatch. Once a live provider returns authoritative `prompt_tokens`, `candidate_tokens`, and `reasoning_tokens` (explicitly billed at output token rates), the gateway calculates `actual_*_cost` separately (`cost_basis="provider_tokens"`), whereas `DemoProvider` and pipeline cache hits leave `actual_*_cost` as `None` or `$0.00` respectively.

**Q19. What metrics does `/monitoring/*` expose beyond `/analytics/*`?**
- **Answer:** `/analytics/*` queries historical persisted SQLite usage (`usage_records`), whereas `app/api/monitoring.py` + `MetricsRegistry` (`app/core/observability.py`) expose real-time process operational telemetry:
  - `/monitoring/health` & `/monitoring/readiness`: SQLite `SELECT 1` probe, `MLRouter` readiness, cache backend (`memory`/`redis`/`memory_fallback`), and provider circuit states (`ProviderHealthTracker`).
  - `/monitoring/metrics`: Live counters for `routing_latency_ms` vs. `provider_latency_ms`, cache `hits`/`misses`/`avoided_estimated_cost_usd`, `retry_count`, `timeout_count`, provider fallbacks, ML vs. heuristic routing split, and active rate-limiter status.

---

### 9. Docker & Security

**Q20. What security and production best practices are baked into `Dockerfile` and `docker-compose.yml`?**
- **Answer:** `Dockerfile` uses `python:3.12-slim`, compiles/installs dependencies cleanly, strips cached build metadata via `.dockerignore` (excluding `.venv`, `.env`, local `*.db`, logs, reports), creates an unprivileged user (`appuser`, UID `10001`), stores SQLite cleanly under `/app/data` backed by a named Compose volume (`gateway_data`), exposes `/monitoring/readiness` in `HEALTHCHECK`, and bakes zero API keys into image layers. `docker-compose.yml` isolates optional Redis behind `--profile with-redis`.

**Q21. How are secrets protected across configuration, logging, and error handling?**
- **Answer:** Provider credentials and admin keys (`gemini_api_key`, `openai_api_key`, `pipeline_admin_api_key`) are typed as Pydantic `SecretStr` so `repr()` masks values cleanly. `SecretRedactionFilter` (`app/core/logging_config.py`) and `redact_secrets()` (`app/core/security.py`) scrub `AIza...`, `sk-...`, `Bearer ...` tokens, embedded URL passwords (`redis://user:pass@host`), and configured secrets from log messages, `args`, and exception strings before persisting `fallback_reason` or returning `500` responses.

**Q22. How does admin authentication work, and what remains an upstream proxy responsibility?**
- **Answer:** Administrative endpoints (`DELETE /pipeline/cache`, `POST /routing/ml/models/active`, `POST /evaluation/run`) call `verify_admin_api_key()`, which reads `X-Admin-Key` or `Authorization: Bearer ...` and compares against `Settings.pipeline_admin_api_key` using constant-time `hmac.compare_digest` (returning `401` on mismatch when configured). If `PIPELINE_ADMIN_API_KEY` is unset, and across generation, dashboard, and monitoring endpoints, the app intentionally relies on an upstream API gateway/reverse proxy for end-user JWT/OAuth auth. Similarly, `RateLimiter` only trusts `X-Forwarded-For` if the direct peer IP matches `TRUSTED_PROXIES`.

---

### 10. Evaluation Methodology

**Q23. How did you ensure the 6-strategy benchmark wasn't contaminated by training data?**
- **Answer:** `app/evaluation/dataset.py` defines an independent `36`-prompt evaluation suite (`12 SIMPLE`, `12 MEDIUM`, `12 COMPLEX`, `seed=20261201`) balanced evenly (`6` each) across 6 categories: `simple_factual`, `classification`, `summarization`, `reasoning`, `coding`, and `complex_analytical`. Automated unit tests (`test_phase7_integration_and_evaluation.py`) normalize whitespace/punctuation and assert **zero overlap** against all `57` prompts in `scripts/train_classifiers.py`.

**Q24. What are the honest limitations of the current evaluation results (`62.28%` estimated savings)?**
- **Answer:**
  1. It ran in **`offline_mock` mode** using `CostEstimator` rate cards rather than live OpenAI/Gemini billing calls (live OpenAI benchmarking was blocked by exhausted billing quota).
  2. Consequently, true downstream completion quality (`quality_vs_always_strong`) could not be measured (`status="not_measured_offline_mock"`)—savings assume the `36` synthetic tier assignments (`human_verified=False`) represent sufficient model quality for each tier.
  3. All 3 ML models misclassified `7/12` `SIMPLE` prompts (particularly unseen short classification prompts) as `MEDIUM`, showing the next highest-leverage ML improvement is expanding the training set with classification examples and human-verified production labels.
