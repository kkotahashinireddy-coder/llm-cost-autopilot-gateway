# Phase 7 Report: ML Routing Integration, Validation & Evaluation

**Project:** LLM Cost Autopilot Gateway  
**Date:** December 1, 2026  
**Evaluation Run ID:** `eval-20261201T143425Z-b1b22304`  
**Machine-Readable JSON Output:** `reports/phase_7_evaluation_results.json`  

---

## 1. Problems Fixed from the Phase 6 Review

Each core issue identified in `phase_6_review_summary.md` was addressed:

1. **CV Feature Leakage Fixed (`scripts/train_classifiers.py`):** Replaced pre-CV full-dataset `FeatureUnion.fit_transform(prompts)` with per-fold `sklearn.pipeline.Pipeline([("features", build_feature_union()), ("clf", clone(estimator))])` inside `StratifiedKFold(n_splits=4, shuffle=True, random_state=42)`. Retrained and saved all artifacts in `models/`.
2. **ML Configuration Precedence & Enable/Disable Fixed (`app/core/config.py`, `app/routing/ml_router.py`):**
   - `Settings.ml_routing_enabled` now controls whether `MLRouter` and `GatewayOrchestrator` execute ML inference or fall back cleanly to heuristic routing.
   - `Settings.ml_default_classifier` (default `None`) now takes strict precedence over `models/metadata.json`'s `default_classifier`; `metadata.json` is used only when config is absent.
   - Invalid configured classifiers log a warning, expose `config_error` in `/routing/ml/models` and `/routing/ml/health`, and fall back safely to heuristic `PromptAnalyzer`.
3. **Unified Main Gateway Integration (`app/routing/router.py`, `app/routing/gateway.py`, `app/api/ml_routing.py`, `app/api/routing.py`, `app/api/pipeline.py`):**
   - `POST /routing/generate`, `POST /pipeline/generate`, and `POST /routing/ml/generate` all route through a single `GatewayOrchestrator.execute()` path.
   - When `ml_routing_enabled=True` (and no manual `model_override` is passed), `MLRouter.predict()` drives actual provider and model selection directly via `ProviderRouter.route_from_ml_prediction()` without running a second heuristic `PromptAnalyzer` decision.
   - When `ml_routing_enabled=False`, heuristic `PromptAnalyzer` + `ProviderRouter` behavior is preserved.
4. **Usage Logging & Backward-Compatible Migration (`app/storage/database.py`, `app/api/schemas.py`):**
   - `UsageRecord` and SQLite `usage_records` now store `routing_strategy`, `selected_classifier`, and `heuristic_fallback_used`, alongside ML `complexity_level`, `complexity_score`, and `selected_model`.
   - Idempotent `ALTER TABLE` migrations add these columns to legacy databases while preserving existing records (`routing_strategy='heuristic'`, `selected_classifier=NULL`, `heuristic_fallback_used=0` — no fabricated historical ML labels).
5. **Independent Evaluation Framework & `/evaluation/*` API (`app/evaluation/*`, `app/api/evaluation*.py`):**
   - Created a 36-prompt evaluation dataset strictly disjoint from the 57 training prompts, compared 6 routing strategies, persisted runs to SQLite (`evaluation_runs`, `evaluation_strategy_metrics`), and exported `reports/phase_7_evaluation_results.json`.

---

## 2. Architecture Changes

```mermaid
flowchart TD
    EP["Endpoints: /routing/generate, /pipeline/generate, /routing/ml/generate"] --> GW["GatewayOrchestrator.execute()"]
    GW --> MO{"model_override?"}
    MO -- Yes --> H1["ProviderRouter.route(model_override)"]
    MO -- No --> EN{"ml_routing_enabled or strategy=='ml'?"}
    EN -- No --> H2["PromptAnalyzer + ProviderRouter.route() [strategy='heuristic']"]
    EN -- Yes --> ML["MLRouter.predict()"]
    ML -- "Success" --> MR["ProviderRouter.route_from_ml_prediction() [strategy='ml']"]
    ML -- "Fallback (missing/corrupt/invalid)" --> HF["ProviderRouter heuristic fallback [heuristic_fallback_used=True]"]
    H1 --> EX["Provider Execution + Circuit Breaker Fallback + UsageRecord SQLite Persist"]
    H2 --> EX
    MR --> EX
    HF --> EX
```

### Files Created & Modified
- **Created:** `app/evaluation/__init__.py`, `app/evaluation/dataset.py`, `app/evaluation/repository.py`, `app/evaluation/evaluator.py`, `app/api/evaluation_schemas.py`, `app/api/evaluation.py`, `scripts/run_evaluation.py`, `tests/test_phase7_integration_and_evaluation.py`, `reports/phase_7_evaluation_results.json`, `phase_7_evaluation_report.md`.
- **Modified:** `scripts/train_classifiers.py`, `models/*`, `app/core/config.py`, `app/routing/ml_router.py`, `app/routing/router.py`, `app/routing/gateway.py`, `app/storage/database.py`, `app/api/schemas.py`, `app/api/routing.py`, `app/api/pipeline.py`, `app/api/ml_routing_schemas.py`, `app/api/ml_routing.py`, `app/main.py`, `tests/test_ml_routing.py` (Python 3.14 `asyncio.run` compatibility), `tests/test_analytics.py` (scoped `ML_ROUTING_ENABLED=false` on the Phase 4 heuristic regression test `test_end_to_end_multi_provider_fallback_and_failure_analytics` so all original assertions run against heuristic routing).

---

## 3. ML Integration Details

- **Precedence Chain:** Per-request `classifier_model` > runtime switch (`POST /routing/ml/models/active`) > explicit `Settings.ml_default_classifier` > `models/metadata.json` (`default_classifier`) > `"gradient_boosting"`.
- **Routing Strategy Values Recorded:** `"ml"`, `"heuristic"`, or `"model_override"`.
- **Fallback Distinction:** Provider runtime fallback (`fallback_used`) is tracked separately from routing heuristic fallback (`heuristic_fallback_used`), ensuring analytics and `/analytics/history` distinguish intentional `ML_ROUTING_ENABLED=false` (`heuristic_fallback_used=False`) from degraded ML fallback (`heuristic_fallback_used=True`).
- **Registered Routes:** `34` total FastAPI routes (`29` from Phases 1–6 + `5` new endpoints: `GET /evaluation/health`, `POST /evaluation/run`, `GET /evaluation/summary`, `GET /evaluation/comparison`, `GET /evaluation/results`).

---

## 4. Feature Leakage Prevention Methodology

1. In `scripts/train_classifiers.py`, `build_feature_union()` constructs a fresh, unfitted `FeatureUnion([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=300, lowercase=True)), ("signals", Pipeline([("extractor", PromptSignalExtractor()), ("scaler", StandardScaler())]))])`.
2. Inside `evaluate_cv_leakage_free()`, each of the 4 `StratifiedKFold` iterations instantiates a new `Pipeline([("features", build_feature_union()), ("clf", clone(estimator))])` and calls `.fit(X_tr_text, y_tr)` strictly on the training split.
3. Validation prompts (`X_te_text`) never influence TF-IDF vocabulary, IDF weights, or `StandardScaler` mean/variance for that fold. Verified by `TestLeakageFreeCV.test_cv_pipeline_isolates_validation_vocabulary`.

### Leakage-Free Cross-Validation Results (57-Sample Training Set — Distinct from Independent Evaluation)

| Classifier | CV Mean Acc | OOF Acc | Macro Precision | Macro Recall | Macro F1 | Fold Pipeline Latency / Sample | OOF Confusion Matrix (`SIMPLE`, `MEDIUM`, `COMPLEX`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `gradient_boosting` | `0.9821` | `0.9825` | `0.9841` | `0.9867` | `0.9848` | `0.531 ms` | `[[24, 1, 0], [0, 20, 0], [0, 0, 12]]` |
| `random_forest` | `0.9476` | `0.9474` | `0.9565` | `0.9167` | `0.9273` | `1.051 ms` | `[[25, 0, 0], [0, 20, 0], [0, 3, 9]]` |
| `logistic_regression` | `0.9155` | `0.9123` | `0.9257` | `0.9122` | `0.9186` | `0.585 ms` | `[[23, 2, 0], [2, 18, 0], [0, 1, 11]]` |

*(Note: Removing CV leakage dropped `gradient_boosting` from its previous leaky `1.0000` CV score to `0.9821`.)*

---

## 5. Evaluation Dataset Details

- **Origin & Independence:** Defined in `app/evaluation/dataset.py` (`name="phase_7_independent_evaluation_dataset"`, `seed=20261201`). Programmatically verified to have **zero normalized-text overlap** with the 57 training prompts (`overlap_with_training_verified_zero: true`).
- **Size & Composition (`36` prompts):**
  - `simple_factual`: `6` (`SIMPLE`)
  - `classification`: `6` (`SIMPLE`)
  - `summarization`: `6` (`MEDIUM`)
  - `reasoning`: `6` (`3 MEDIUM`, `3 COMPLEX`)
  - `coding`: `6` (`3 MEDIUM`, `3 COMPLEX`)
  - `complex_analytical`: `6` (`COMPLEX`)
  - Total tier balance: **`12 SIMPLE`, `12 MEDIUM`, `12 COMPLEX`**.
- **Label Provenance Caveat:** All labels carry `label_source="synthetic_phase7"` and `human_verified=False`. They are synthetic evaluation tier labels, **not** human-verified ground truth.

---

## 6. Actual Test, Lint, Type, and Database Results

Executed after all final code edits:

- **Pytest (`.\.venv\Scripts\python.exe -m pytest tests/ -m "not integration" -v --tb=short`):**
  - **`264 passed, 2 deselected` in `26.77s`** (`19,053` third-party `DeprecationWarning`s on Python `3.14.5`).
  - Breakdown: `247` existing Phase 1–6 tests + `17` new Phase 7 tests (`tests/test_phase7_integration_and_evaluation.py`).
  - Deselected: `2` live `@pytest.mark.integration` tests (`test_real_gemini_generate`, `test_real_openai_generate`).
- **Ruff (`.\.venv\Scripts\python.exe -m ruff check app/ tests/ scripts/`):** `All checks passed!` (exit code `0`).
- **MyPy (`.\.venv\Scripts\python.exe -m mypy app/`):** `Success: no issues found in 41 source files` (exit code `0`).
- **SQLite (`gateway.db`):** `PRAGMA integrity_check` -> `[('ok',)]`; tables verified: `usage_records`, `evaluation_runs`, `evaluation_strategy_metrics`.

---

## 7. Benchmark Results and Methodology

**Execution Mode:** `offline_mock` (36 independent prompts, 0 live external API calls, deterministic `CostEstimator` rate-card estimation, `actual_total_cost_usd=null`, `quality_vs_always_strong.status="not_measured_offline_mock"`).

### Independent 36-Sample Strategy Comparison (`eval-20261201T143425Z-b1b22304`)

| Strategy | Accuracy | Macro Prec | Macro Rec | Macro F1 | Avg / Med / P95 Latency (ms) | Fallback Freq | Error Rate | Est. Total Cost (USD) | Savings vs Strong | Strong-Model Match Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | **0.7778** | 0.8447 | **0.7778** | **0.7605** | `2.840` / `2.521` / `4.731` | `0.0` | `0.0` | `$0.089452` | `62.28%` | `0.3611` (`13/36` `gpt-4o`) |
| `random_forest` | 0.7222 | **0.8485** | 0.7222 | 0.7171 | `23.117` / `22.064` / `29.969` | `0.0` | `0.0` | `$0.063633` | `73.17%` | `0.2500` (`9/36` `gpt-4o`) |
| `gradient_boosting` | 0.7222 | 0.7875 | 0.7222 | 0.7067 | `5.476` / `4.681` / `8.823` | `0.0` | `0.0` | `$0.102312` | `56.86%` | `0.4167` (`15/36` `gpt-4o`) |
| `heuristic` | 0.5278 | 0.6722 | 0.5278 | 0.4533 | `0.105` / `0.099` / `0.130` | `0.0` | `0.0` | `$0.002030` | `99.14%` | `0.0000` (`36/36` `gemini-3.5-flash`) |
| `always_cheap` | 0.3333 | 0.1111 | 0.3333 | 0.1667 | `0.0003` / `0.0002` / `0.0006` | `0.0` | `0.0` | `$0.000959` | `99.60%` | `0.0000` (`36/36` `gemini-3.5-flash`) |
| `always_strong` | 0.3333 | 0.1111 | 0.3333 | 0.1667 | `0.0003` / `0.0002` / `0.0005` | `0.0` | `0.0` | `$0.237154` | `0.00%` | `1.0000` (`36/36` `gpt-4o`) |

### Confusion Matrices (`rows=true`, `cols=pred` ordered `SIMPLE`, `MEDIUM`, `COMPLEX`) & Model Distributions
- `logistic_regression`: CM `[[5, 7, 0], [0, 11, 1], [0, 0, 12]]` | `gemini-3.5-flash`: 5, `gpt-4o-mini`: 18, `gpt-4o`: 13
- `random_forest`: CM `[[5, 7, 0], [0, 12, 0], [0, 3, 9]]` | `gemini-3.5-flash`: 5, `gpt-4o-mini`: 22, `gpt-4o`: 9
- `gradient_boosting`: CM `[[5, 7, 0], [0, 9, 3], [0, 0, 12]]` | `gemini-3.5-flash`: 5, `gpt-4o-mini`: 16, `gpt-4o`: 15
- `heuristic`: CM `[[11, 1, 0], [5, 7, 0], [4, 7, 1]]` | `gemini-3.5-flash`: 36 (`openai_model` defaults to `gpt-4o-mini`, so `ProviderRouter` picked cheaper `gemini-3.5-flash` for all tiers)

**Key Empirical Finding:** Although `gradient_boosting` achieved `0.9821` in 4-fold CV on the 57 training prompts, **`logistic_regression` outperformed both tree ensembles on the independent 36-sample evaluation set** (`0.7778` accuracy, `0.7605` Macro F1, `2.840 ms` avg latency), confirming mild overfitting of `gradient_boosting` on the small 57-sample training set.

---

## 8. Known Limitations

1. **No Live Provider Execution / Response-Quality Judge Run Yet:** Because live OpenAI credits are exhausted (`insufficient_quota`) and live API calls were intentionally avoided, live provider error rates, actual provider token costs, and empirical response-quality scores vs `gpt-4o` remain unmeasured (`status="not_measured_offline_mock"`).
2. **Training Set Size & SIMPLE->MEDIUM Misclassification:** All 3 ML models misclassified `7/12` unseen `SIMPLE` evaluation prompts (especially 6 classification prompts) as `MEDIUM`, because the 57-sample training set lacked classification/tagging examples.
3. **Synthetic Evaluation Labels:** The 36 evaluation labels are `synthetic_phase7` (`human_verified=False`).
4. **Heuristic Router Under Default Config:** With `Settings.openai_model="gpt-4o-mini"`, `ProviderRouter`'s `COMPLEX` branch routes to `gemini-3.5-flash` instead of `gpt-4o`, causing `heuristic` to send `36/36` prompts to Gemini during offline evaluation.
5. **Runtime Switch Scope & Auth:** `POST /routing/ml/models/active` remains process-local and unauthenticated (unlike `DELETE /pipeline/cache`).

---

## 9. Exact Commands to Run Evaluations & Checks

```powershell
# 1. Retrain classifiers with leakage-free CV pipeline
.\.venv\Scripts\python.exe scripts/train_classifiers.py

# 2. Run offline evaluation via CLI (stores in gateway.db & exports JSON)
.\.venv\Scripts\python.exe scripts/run_evaluation.py --mode offline

# 3. Run live evaluation (ONLY when valid Gemini + funded OpenAI keys are configured)
.\.venv\Scripts\python.exe scripts/run_evaluation.py --mode live

# 4. Run evaluation via FastAPI HTTP endpoints (with uvicorn running)
# POST http://localhost:8000/evaluation/run   {"mode": "offline"}
# GET  http://localhost:8000/evaluation/comparison
# GET  http://localhost:8000/evaluation/results

# 5. Full test, lint, and type-check suite
.\.venv\Scripts\python.exe -m pytest tests/ -m "not integration" -v --tb=short
.\.venv\Scripts\python.exe -m ruff check app/ tests/ scripts/
.\.venv\Scripts\python.exe -m mypy app/
```

---

## 10. Completion Breakdown & Recommendations for Phase 8

### Implementation Status Matrix
- **Fully Implemented & Verified:**
  - Part A: Leakage-free CV pipeline + retrained `.joblib` & `metadata.json` artifacts.
  - Part B: `ml_routing_enabled`, config precedence (`Settings` > `metadata.json`), invalid-config/corrupt-model heuristic fallback.
  - Part C: Unified `GatewayOrchestrator` ML/heuristic routing across `/routing/generate`, `/pipeline/generate`, and `/routing/ml/generate` without double heuristic routing.
  - Part D: SQLite `usage_records` schema migration + `routing_strategy`, `selected_classifier`, `heuristic_fallback_used` logging.
  - Part E/F/G (Offline): 36-sample disjoint evaluation dataset, 6-strategy `EvaluationEngine`, SQLite storage (`evaluation_runs`, `evaluation_strategy_metrics`), JSON export, `/evaluation/*` API endpoints, 264 passing pytest tests, Ruff, MyPy.
- **Partially Implemented / External-Blocked:**
  - Live provider comparison (`mode="live"` code & error-handling tests are implemented, but actual live Gemini/OpenAI benchmark execution and live response-quality scoring against `gpt-4o` were not executed due to missing OpenAI billing quota and no-live-API constraint).
  - Response quality comparison (offline mode reports `strong_model_match_rate` and explicitly sets `status="not_measured_offline_mock"` rather than scoring live completion quality).
- **Still Incomplete:**
  - Human verification of synthetic evaluation labels; training dataset expansion for `classification` and borderline prompts.

### Recommendations for Phase 8
1. **Live Provider & Judge Evaluation:** Fund OpenAI credits and run `scripts/run_evaluation.py --mode live` plus an automated LLM-as-a-judge / rubric evaluator comparing routed outputs against `always_strong` (`gpt-4o`) to measure true cost-quality Pareto frontiers.
2. **Dataset Expansion & Classifier Promotion:** Expand the training corpus with real/curated classification, summarization, and multi-turn prompts; consider switching the default recommended classifier to `logistic_regression` (or re-evaluating after dataset expansion) given its superior out-of-sample generalization (`77.78%` vs `72.22%`) and lower latency (`2.84 ms`).
3. **Operational Hardening & Dashboard UI:** Expose `/evaluation/*` comparison charts and ML routing strategy telemetry (`routing_strategy`, `selected_classifier`) on `/dashboard`, add admin key protection to `POST /routing/ml/models/active`, and align `ResponseCache.make_key` with active routing strategy/classifier configuration.
