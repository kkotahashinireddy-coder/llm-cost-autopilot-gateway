# Phase 6 Technical Review Summary: Intelligent ML Routing

**Project:** LLM Cost Autopilot Gateway  
**Review Date:** December 1, 2026  
**Original Report Reviewed:** `phase_6_intelligent_routing_report.md` (located in the conversation artifact directory `C:\Users\HASHINI\.gemini\antigravity\brain\2d6dfd5c-f34a-4d73-aae9-d634a1c881c2\phase_6_intelligent_routing_report.md` — **not** in the project root directory)  
**Original Report Status:** Preserved unmodified  

---

## 1. Executive Review Assessment

Phase 6 introduces three serialized scikit-learn text classifiers (`gradient_boosting`, `random_forest`, and `logistic_regression`), a shared feature extraction pipeline, an `MLRouter` inference wrapper with rule-based fallback, and six FastAPI endpoints under `/routing/ml/*`.

Direct verification against the repository source code, serialized `.joblib` artifacts, `models/metadata.json`, automated test suite, Ruff, and MyPy confirms that the `/routing/ml/*` API surface, local ML inference, and mocked endpoint tests work as implemented. However, the review also identified **important technical caveats, incomplete integrations, and one methodological flaw in training evaluation** that an external reviewer should consider before building Phase 7:

1. **Isolated Integration:** ML routing only runs on `/routing/ml/*` endpoints. Existing gateway routes (`POST /routing/generate` and `POST /pipeline/generate`) and `GatewayOrchestrator` still use the Phase 3 rule-based `PromptAnalyzer` and `ProviderRouter` exclusively.
2. **Database/Analytics Mismatch:** When `POST /routing/ml/generate` executes via `GatewayOrchestrator.execute(..., model_override=...)`, SQLite (`usage_records`) records the **heuristic** `PromptAnalyzer` complexity level and score rather than the **ML classifier's** prediction and confidence.
3. **Unused / Overridden Config Flags:** `Settings.ml_routing_enabled` is defined in `app/core/config.py` but never referenced anywhere in code, and `Settings.ml_default_classifier` is silently overwritten by `models/metadata.json` when `MLRouter.load_sync()` loads.
4. **Cross-Validation Feature Leakage & Small Corpus:** In `scripts/train_classifiers.py`, `FeatureUnion` (`TfidfVectorizer` + `StandardScaler`) is fit on all 57 samples *before* 4-fold `StratifiedKFold` splitting, inflating CV accuracy (`1.0000` for `gradient_boosting`) on a small synthetic dataset (`25 SIMPLE`, `20 MEDIUM`, `12 COMPLEX`).
5. **Unlabeled Runtime Benchmark:** `GET /routing/ml/benchmark` measures execution latency and prediction distribution across 6 hardcoded prompts without ground-truth labels; it does not evaluate classification accuracy or routing quality.

---

## 2. Phase 6 Architecture and Implementation

### Components Added or Modified

| File | Role | Verified State |
|---|---|---|
| `app/routing/ml_features.py` | `PromptSignalExtractor` (13 numerical prompt features) | Verified (83 lines, `# type: ignore[misc]` on class) |
| `app/routing/ml_router.py` | `MLRouter`, `MLPredictionResult`, `ROUTING_MAP`, `MLRouterError`, singleton helpers | Verified (303 lines) |
| `app/api/ml_routing_schemas.py` | Pydantic v2 schemas for `/routing/ml/*` | Verified (141 lines) |
| `app/api/ml_routing.py` | FastAPI `APIRouter(prefix="/routing/ml")` with 6 endpoints | Verified (327 lines) |
| `scripts/train_classifiers.py` | Dataset definition, preprocessing, 4-fold CV, `.joblib` + `metadata.json` export | Verified (273 lines) |
| `models/*` | 4 `.joblib` artifacts + `metadata.json` | Verified on disk |
| `app/main.py` | Registers `ml_routing_router` alongside Phases 1–5 routers | Verified (94 lines, 29 total routes) |
| `app/core/config.py` | Adds `ml_routing_enabled`, `ml_model_dir`, `ml_default_classifier` | Verified (lines 193–204) |
| `tests/test_ml_routing.py` | 21 unit and endpoint tests (provider calls mocked) | Verified (339 lines) |
| `requirements.txt` | Adds `scikit-learn>=1.9.0` and `joblib>=1.6.0` | Verified (26 lines) |
| `pyproject.toml` | Sets `[tool.mypy] python_version = "3.12"` | Verified (24 lines) |

### Runtime Request Flow
- **Lazy Initialization:** `MLRouter` is managed as a module-level singleton (`get_ml_router()`), not preloaded in `app/main.py` `lifespan()`. On the first call to `predict()`, `list_models()`, `set_active_model()`, `benchmark()`, or `ml_health()`, `ensure_loaded()` acquires an `asyncio.Lock` and runs `load_sync()` inside `asyncio.to_thread`.
- **Thread-Offloaded Inference:** `MLRouter.predict()` executes `_predict_sync()` via `asyncio.to_thread` to avoid blocking the FastAPI event loop during `FeatureUnion.transform()` and scikit-learn `predict()` / `predict_proba()`.
- **Generation Handoff:** `POST /routing/ml/generate` obtains `pred = await ml_router.predict(...)`, then instantiates `GatewayOrchestrator()` and calls `orchestrator.execute(body.prompt, model_override=pred.selected_model, max_output_tokens=body.max_output_tokens, enable_fallback=body.enable_fallback)`.

---

## 3. ML Feature Extraction and Preprocessing

Verified in `app/routing/ml_features.py`, `scripts/train_classifiers.py`, and `models/feature_pipeline.joblib`:

- **Pipeline Structure (`FeatureUnion`):**
  1. **`tfidf` (`TfidfVectorizer`):** `ngram_range=(1, 2)`, `max_features=300`, `lowercase=True`. Verified vocabulary size in serialized `models/feature_pipeline.joblib`: `300`.
  2. **`signals` (`Pipeline`):** `PromptSignalExtractor` followed by `StandardScaler`. `PromptSignalExtractor.transform()` outputs 13 `float32` features per prompt:
     1. `char_count`
     2. `word_count`
     3. `avg_word_len`
     4. `line_count` (`"\n"` count + 1)
     5. `question_count` (`"?"` count)
     6. `reasoning_hits` (count of matches across 25 regex patterns in `REASONING_KEYWORDS`)
     7. `simple_hits` (count of matches across 17 regex patterns in `SIMPLE_KEYWORDS`)
     8. `code_hits` (count of matches across 8 regex patterns in `CODE_PATTERNS`)
     9. `has_code_block` (`1.0` if ```` ``` ```` present else `0.0`)
     10. `has_json` (`1.0` if `{`, `}`, and `:` are all present else `0.0`)
     11. `has_list` (`1.0` if multiline list marker `[-*•\d+.] ` matches else `0.0`)
     12. `symbol_count` (count of characters in `{}[]()<>=|&%$#@~`\\`)
     13. `symbol_density` (`symbol_count / char_count` if `char_count > 0` else `0.0`)
- **Total Output Dimensionality:** Verified `pipe.transform(["test prompt"]).shape == (1, 313)` (`300` TF-IDF + `13` scaled numerical signals).

---

## 4. The Three Classifiers and Their Training Process

Verified in `scripts/train_classifiers.py`, `models/metadata.json`, and `joblib.load()` inspection:

| Classifier Key | Algorithm & Verified Parameters | CV Accuracy | Macro F1 | CV Batch Latency / Sample | Training Time | Verified Disk Size |
|---|---|---:|---:|---:|---:|---:|
| `gradient_boosting` (**default**) | `GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42)` | `1.0` | `1.0` | `0.094 ms` | `466.07 ms` | `187,353` bytes |
| `random_forest` | `RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=2, random_state=42)` | `0.9488` | `0.9202` | `0.773 ms` | `285.13 ms` | `223,345` bytes |
| `logistic_regression` | `LogisticRegression(C=1.5, max_iter=1000, solver="lbfgs", random_state=42)` | `0.9155` | `0.9186` | `0.046 ms` | `15.2 ms` | `8,431` bytes |

### Training Process & Verification Notes
- **Cross-Validation Procedure:** `StratifiedKFold(n_splits=4, shuffle=True, random_state=42)` evaluates cloned estimators on `(X_tr, y_tr)` / `(X_te, y_te)`, then fits each model on all 57 samples and exports `.joblib` files + `models/metadata.json`.
- **Methodological Flaw (Feature Leakage in CV):** `X_features = feature_union.fit_transform(prompts)` runs on the entire 57-sample dataset *before* the CV loop (`scripts/train_classifiers.py` lines 155 and 190–195). Because `TfidfVectorizer` IDF weights/vocabulary and `StandardScaler` mean/variance were computed using test-fold prompts, the reported CV metrics (`1.0`, `0.9488`, `0.9155`) are optimistically biased.
- **Note on Historical Phase Numbering:** The original report and training script header reference "three Phase 5 classifiers", whereas Phase 5 in this repository implemented the request pipeline (`app/api/pipeline.py`, `ResponseCache`, `RateLimiter`), and `scripts/train_classifiers.py` was added alongside Phase 6 artifacts (`models/metadata.json` timestamp `2026-11-28T19:13:07Z`). No separate Phase 4 judged-response dataset exists in the repository.

---

## 5. Dataset Size, Composition, and Limitations

Verified directly from `PROMPT_DATASET` in `scripts/train_classifiers.py` (`len(PROMPT_DATASET) == 57`):

- **Class Distribution:**
  - `SIMPLE`: `25` samples (`43.9%`) — greetings, short trivia, single-sentence definitions, simple translations, arithmetic.
  - `MEDIUM`: `20` samples (`35.1%`) — bullet summaries, single functions/scripts, concept explanations, A-vs-B comparisons.
  - `COMPLEX`: `12` samples (`21.1%`) — distributed systems architectures, formal mathematical proofs, smart-contract security audit with Solidity code block, lock-free algorithms, backpropagation derivations.
- **Key Limitations:**
  1. **Very Small Sample Size:** 57 total prompts (and only 12 `COMPLEX` prompts, i.e., 9 training / 3 validation examples per fold in 4-fold CV) against a 313-feature vector creates severe high-dimensionality / overfitting risk (`gradient_boosting` reaches `1.0000` CV accuracy yet misclassifies unseen complex prompts).
  2. **Synthetic & Keyword-Coupled Prompts:** Many `SIMPLE` and `COMPLEX` prompts closely mirror the regexes in `PromptSignalExtractor` (e.g., `"What is..."`, `"Analyze..."`, `"Design..."`, `"Prove..."`).
  3. **Domain & Modality Gaps:** Prompts are single-turn English text only, with only one sample containing a fenced code block (Solidity). Multi-turn transcripts, noisy user inputs, non-English prompts, and long pasted logs/documents are unrepresented.
  4. **No Link to Gateway Production Logs or Judge Labels:** Labels are manually hardcoded in `scripts/train_classifiers.py` with no ground-truth quality/cost validation against actual LLM responses.

---

## 6. ML Routing Decisions and Heuristic Fallback

### Tier-to-Model Mapping
`MLRouter` uses a hardcoded dictionary `ROUTING_MAP` (`app/routing/ml_router.py` lines 36–40):
- `SIMPLE` -> `provider="gemini"`, `model="gemini-3.5-flash"`
- `MEDIUM` -> `provider="openai"`, `model="gpt-4o-mini"`
- `COMPLEX` -> `provider="openai"`, `model="gpt-4o"`

Unlike `ProviderRouter` (which compares `CostEstimator` costs and reads `settings.gemini_model` / `settings.openai_model`), `MLRouter` ignores configured model settings and always picks from `ROUTING_MAP`.

### Heuristic Fallback Behavior
`MLRouter._predict_sync()` falls back to `_fallback_prediction()` (calling `PromptAnalyzer.analyze(prompt)`) when:
1. `self._feature_pipeline is None` or `selected_model_name not in self._models` (e.g., missing artifacts directory, failed `joblib.load`, or unknown `classifier_model` passed to `/predict` or `/generate`).
2. Any exception is raised during `transform()` or `predict()` / `predict_proba()`.

When fallback triggers, `MLRouter` sets `model_name="heuristic_fallback"`, `algorithm="PromptAnalyzerRuleBased"`, `confidence=0.5`, `probabilities={tier: 0.5}`, `fallback_used=True`, and `fallback_reason=<reason>`.

### Important Behavioral Quirks Found in Code
- **`metadata.json` Overwrites `Settings.ml_default_classifier`:** `MLRouter.__init__` sets `self._active_model_name = self._settings.ml_default_classifier`, but `MLRouter.load_sync()` unconditionally overwrites it if `"default_classifier"` is present in `models/metadata.json` (`gradient_boosting`).
- **Class Index Assumption:** `MLRouter._predict_sync()` indexes `self._classes[pred_idx]` assuming `clf.classes_` equals `[0, 1, 2]` aligned with `["SIMPLE", "MEDIUM", "COMPLEX"]` rather than consulting `clf.classes_` dynamically.
- **SQLite Usage Records Disagree with ML Predictions:** Because `POST /routing/ml/generate` calls `GatewayOrchestrator.execute(prompt, model_override=pred.selected_model)` without passing the ML classification, `GatewayOrchestrator` runs `PromptAnalyzer.analyze(prompt)` internally and writes the **heuristic** `complexity_level` and `complexity_score` to `usage_records` in `gateway.db`, even though the HTTP response returns the **ML** `predicted_tier` and `confidence` in `complexity` and `ml_prediction`.

---

## 7. API Endpoints and Their Behavior

All 6 endpoints in `app/api/ml_routing.py` are mounted under `/routing/ml` (29 total FastAPI routes across the app):

| Endpoint | Verified Behavior | Notes / Gaps |
|---|---|---|
| `POST /routing/ml/predict` | Validates `prompt` (1–64,000 chars) and optional `classifier_model`; returns `MLPredictResponse`. | If an invalid `classifier_model` is passed, it does not return HTTP 400 — it triggers `heuristic_fallback` with HTTP 200 and `fallback_used=True`. |
| `POST /routing/ml/generate` | Predicts tier/model with `MLRouter`, calls `GatewayOrchestrator.execute(..., model_override=pred.selected_model)`, returns `MLRoutingGenerateResponse`. | Maps `InvalidModelOverrideError` -> 422, `AllProvidersFailedError` -> 502, `GatewayError` -> 502, unexpected `Exception` -> 502. Does **not** use Phase 5 `ResponseCache` or `RateLimiter`. |
| `GET /routing/ml/models` | Ensures artifacts are loaded and returns catalog of the 3 fixed model names (`gradient_boosting`, `random_forest`, `logistic_regression`) merged with `metadata.json`. | Hardcodes the 3 model names in `get_models_info()`. |
| `POST /routing/ml/models/active` | Calls `ml_router.set_active_model(body.model_name)`; returns 200 on success or 400 (`invalid_classifier`) on unknown/unloaded model. | Unauthenticated (`DELETE /pipeline/cache` supports optional `PIPELINE_ADMIN_API_KEY`, but `/models/active` has no auth) and mutates only in-memory singleton state (resets on restart / per worker). |
| `GET /routing/ml/benchmark` | Evaluates 6 hardcoded prompts sequentially across all loaded models via `ml_router.benchmark()`. | Measures latency and tier counts only; no ground-truth labels or accuracy calculation. |
| `GET /routing/ml/health` | Returns `"healthy"` if `pipeline_loaded` and `>= 1` model loaded, else `"degraded"`. | Note: returns `"healthy"` even if only 1 of 3 classifiers loaded (`len(loaded_models) > 0`). |

---

## 8. Test, Ruff, and MyPy Results

Verified by direct execution in `.venv`:

- **Pytest (`.\.venv\Scripts\python.exe -m pytest tests/ -m "not integration" -v --tb=short`):**
  - **247 passed, 2 deselected** in `48.31s` (`16,864` third-party `DeprecationWarning`s from `pytest_asyncio`, `fastapi`, and `starlette` on Python `3.14.5`).
  - Phase 6 (`tests/test_ml_routing.py`): **21 passed** (4 `TestPromptSignalExtractor`, 8 `TestMLRouterEngine`, 9 `TestMLRoutingEndpoints`).
  - Phases 1–5 regression: **226 passed** (`test_analytics`: 28, `test_config`: 9, `test_endpoints`: 16, `test_gemini_provider`: 17, `test_openai_provider`: 17, `test_pipeline`: 38, `test_prompt_analyzer`: 16, `test_provider_errors`: 24, `test_resilience`: 30, `test_routing_engine`: 31).
  - Deselected live integration tests (`-m integration`): `test_real_gemini_generate` and `test_real_openai_generate`.
- **Ruff (`.\.venv\Scripts\python.exe -m ruff check app/ tests/ scripts/`):** `All checks passed!` (exit code `0`).
- **MyPy (`.\.venv\Scripts\python.exe -m mypy app/`):** `Success: no issues found in 35 source files` (exit code `0`; strict mode with `ignore_missing_imports = true` and `python_version = "3.12"` in `pyproject.toml`, plus `# type: ignore[misc]` in `app/routing/ml_features.py`).
- **SQLite (`gateway.db`):** `PRAGMA integrity_check` returned `[('ok',)]`; `usage_records` contains `2` rows.

### Test Coverage Gaps
- `POST /routing/ml/generate` tests in `tests/test_ml_routing.py` mock `GatewayOrchestrator` (`@patch("app.api.ml_routing.GatewayOrchestrator")`), so end-to-end persistence to `usage_records` and real `ProviderRouter` fallback from `/routing/ml/generate` are not exercised.
- `InvalidModelOverrideError` (422) and `GatewayError` (502) exception handlers in `app/api/ml_routing.py`, corrupt `.joblib` file handling, and `MEDIUM` tier endpoint routing assertions are not covered by tests.

---

## 9. Benchmark Results and What They Actually Measure

There are two separate sets of latency/metric numbers reported in `phase_6_intelligent_routing_report.md`, and they measure very different things:

1. **Offline Cross-Validation Benchmark (`scripts/train_classifiers.py` / `models/metadata.json`):**
   - Measures 4-fold `StratifiedKFold` accuracy, macro F1, and per-sample `clf_fold.predict(X_te)` time **on precomputed feature matrices** (excluding TF-IDF vectorization and `PromptSignalExtractor` execution, with test-fold leakage into `FeatureUnion`).
   - Reported values: `logistic_regression` `0.046 ms`, `gradient_boosting` `0.094 ms`, `random_forest` `0.773 ms`.
2. **Online `GET /routing/ml/benchmark` Endpoint (`MLRouter.benchmark`):**
   - Evaluates 6 hardcoded, unlabeled prompts sequentially inside `asyncio.to_thread` (measuring **thread-dispatch overhead + full `FeatureUnion.transform()` + `clf.predict()` + `clf.predict_proba()`** per single prompt).
   - Verified endpoint output:
     - `logistic_regression`: avg `5.274 ms`, p95 `6.752 ms`, tier distribution `{SIMPLE: 2, MEDIUM: 4, COMPLEX: 0}`
     - `gradient_boosting`: avg `6.908 ms`, p95 `14.988 ms`, tier distribution `{SIMPLE: 2, MEDIUM: 4, COMPLEX: 0}`
     - `random_forest`: avg `26.633 ms`, p95 `35.278 ms`, tier distribution `{SIMPLE: 2, MEDIUM: 3, COMPLEX: 1}`
   - **Real-world accuracy caveat:** On the 6 benchmark prompts (which include `"Design a distributed consensus protocol using Raft with log compaction."` and `"Prove that the halting problem is undecidable in Turing machines."`), both `gradient_boosting` and `logistic_regression` predicted `MEDIUM` for both complex prompts (`COMPLEX: 0`), while `random_forest` predicted `COMPLEX` for the Raft prompt and `MEDIUM` for the halting-problem prompt.

---

## 10. Verified Facts vs. Claims That Could Not Be Independently Verified

| Category | Item | Verification Finding |
|---|---|---|
| **Verified Accurate** | 247 passed / 2 deselected pytest results, 21 Phase 6 tests, 226 Phase 1–5 tests | **Verified** by direct run. |
| **Verified Accurate** | Ruff (`All checks passed!`) and MyPy (`35 source files`, 0 issues) | **Verified** by direct run. |
| **Verified Accurate** | 29 total FastAPI routes (6 new under `/routing/ml/`) and SQLite `PRAGMA integrity_check` `[('ok',)]` | **Verified** by direct run. |
| **Verified Accurate** | `313` feature dimensions (`300` TF-IDF + `13` numerical signals), 57-sample dataset (`25`/`20`/`12`), CV scores in `metadata.json`, live `/benchmark` latencies & distributions | **Verified** by direct inspection and execution. |
| **Verified with Corrections** | File location of original report | Report says nothing about location, and user prompt expected project root; **actually located in the conversation artifact directory**, not project root. |
| **Verified with Corrections** | Artifact byte sizes for `feature_pipeline.joblib` and `metadata.json` | Report listed `13,542` and `1,842` bytes; **actual sizes on disk are `13,558` and `1,841` bytes**. |
| **Verified with Corrections** | Phase 5 classifier origin | Report wording implies classifiers came from Phase 5; in the codebase, Phase 5 implemented caching/rate-limiting (`app/api/pipeline.py`), while `scripts/train_classifiers.py` and `models/` were built in Phase 6. |
| **Not Independently Verified** | Live end-to-end LLM execution through `POST /routing/ml/generate` against real Gemini/OpenAI APIs | **Unverified** — external API calls are prohibited/mocked in tests, and OpenAI credits are exhausted (`insufficient_quota`). |
| **Not Independently Verified** | True out-of-sample routing accuracy, cost savings vs quality trade-off, and fallback behavior under real provider outages | **Unverified** — no held-out evaluation benchmark dataset or response-quality judge exists yet in the repository. |

---

## 11. Known Issues, Missing Information, and Incomplete Integrations

1. **Incomplete Gateway Integration:** `POST /routing/generate` and `POST /pipeline/generate` do not route through `MLRouter`. ML routing is isolated on `/routing/ml/*`, and `/routing/ml/*` lacks Phase 5 response caching and rate limiting.
2. **Unused Configuration & Precedence Bug:** `Settings.ml_routing_enabled` is never read; `Settings.ml_default_classifier` is overwritten by `models/metadata.json` inside `MLRouter.load_sync()`.
3. **Analytics Tracking Divergence:** `GatewayOrchestrator.execute()` always persists `PromptAnalyzer`'s heuristic `complexity_level` / `complexity_score` to SQLite `usage_records`, ignoring ML predictions during `/routing/ml/generate`.
4. **Hardcoded `ROUTING_MAP`:** `MLRouter` hardcodes `gemini-3.5-flash`, `gpt-4o-mini`, and `gpt-4o` instead of reading configured provider models from `Settings` or validating cost via `CostEstimator`.
5. **Cross-Validation Data Leakage & Overfitting:** Fitting `FeatureUnion` before `StratifiedKFold` leaks validation distribution statistics into training folds; with only 57 samples (12 `COMPLEX`), `gradient_boosting` overfits and misclassifies unseen complex prompts as `MEDIUM`.
6. **Multi-Worker & Auth Gaps:** `POST /routing/ml/models/active` is unauthenticated and mutates only in-process state (diverging across Uvicorn workers and resetting on restart).
7. **Documentation & Package Export Gaps:** `README.md` (still describes Phase 1 only), `.env.example` (missing Phase 5 & Phase 6 env vars), and `app/routing/__init__.py` (does not export `MLRouter` / `PromptSignalExtractor`) have not been updated.

---

## 12. Recommendations for Phase 7

Based strictly on what currently exists (and does **not** exist) in Phase 6, Phase 7 should focus on **Evaluation, Calibration & Unified Gateway Integration** rather than assuming an evaluation framework is already in place:

1. **Build an Offline Evaluation & Ground-Truth Benchmark Suite (New Capability Needed):**
   - Fix CV feature leakage in `scripts/train_classifiers.py` by placing `feature_union` inside a unified `sklearn.pipeline.Pipeline` cloned per CV fold.
   - Create a separate, stratified held-out test set (never seen during training or TF-IDF fitting) with ground-truth complexity/tier labels, and measure confusion matrices, per-class precision/recall/F1 (especially for the `COMPLEX` minority class), and calibration errors (`predict_proba` reliability).
   - Upgrade `GET /routing/ml/benchmark` (or add a dedicated evaluation CLI/endpoint) to report accuracy/F1 and cost-vs-quality trade-offs alongside latency, rather than latency and unlabeled counts alone.
2. **Expand & Ground the Training Dataset:**
   - Grow `PROMPT_DATASET` substantially beyond 57 samples (balancing `COMPLEX` prompts, code blocks, multi-step prompts, and adversarial/borderline cases) and optionally incorporate anonymized, response-quality-verified examples from gateway evaluation runs rather than purely synthetic templates.
3. **Unify `MLRouter` with `GatewayOrchestrator` and `Pipeline`:**
   - Allow `GatewayOrchestrator` and `POST /pipeline/generate` to optionally use `MLRouter` when `Settings.ml_routing_enabled` is `True` (fixing the unused setting), and pass ML tier + confidence into `UsageRecord` so `/analytics/complexity` and `/analytics/savings` accurately reflect ML-routed traffic.
   - Resolve config precedence so `Settings.ml_default_classifier` (when explicitly configured) takes priority over `metadata.json`, and derive provider/model targets cleanly alongside `Settings` and `CostEstimator`.
4. **Harden Operational Controls & Documentation:**
   - Protect `POST /routing/ml/models/active` with the same `pipeline_admin_api_key` pattern used by `DELETE /pipeline/cache`, add startup preloading/config visibility in `/diagnostics`, add tests for `GatewayOrchestrator` integration and error branches, and bring `README.md` and `.env.example` up to date.
