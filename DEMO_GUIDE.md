# Live Demonstration Guide — LLM Cost Autopilot Gateway

This guide lets an interviewer, reviewer, or developer start the gateway and explore every feature **without paid OpenAI/Gemini API credits**.

---

## 1. Quick Start in Safe Demonstration Mode (No API Keys Required)

```powershell
# 1. Navigate to the workspace and activate the virtual environment
cd "LLM Cost Autopilot Gateway"
.\.venv\Scripts\Activate.ps1

# 2. Start the FastAPI server locally
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

*(Optional: To make `/routing/generate` and `/pipeline/generate` also use simulated mock completions globally without API keys, set `DEMO_MODE=true` before starting Uvicorn.)*

---

## 2. Interactive Web Dashboard Walkthrough

Open **`http://localhost:8000/dashboard`** in a browser:

1. **Overview & Budget Health:** Inspect total/successful/failed requests, estimated total cost, cache-avoided cost, average latency, cache hit rate, ML vs. heuristic split, and daily/monthly budget gauges.
2. **Interactive Routing Playground:**
   - Select **Safe Demo Mode (`/demo/generate`)** to test routing end-to-end with zero API credits.
   - Click **Sample: Simple**, **Sample: Medium**, or **Sample: Complex**, or enter your own prompt.
   - Switch **Strategy** (`Auto`, `ML Classifier`, `Heuristic Rule-Based`) and **Classifier** (`Logistic Regression`, `Gradient Boosting`, `Random Forest`).
   - Click **Run Request** and inspect: Routing Strategy, Predicted Complexity & Confidence, Selected Provider & Model, Heuristic Fallback flag, Estimated Cost, and the `[DEMO MODE - MOCK RESPONSE]` output.
3. **Cost Analytics:** Refresh to see updated **Cost by Provider**, **Cost by Model**, **Routing Strategy Distribution**, **Complexity Breakdown**, and the privacy-safe **Recent Gateway Activity** table (prompts/completions are never persisted).
4. **Evaluation (6 Strategies):** View the latest Phase 7 evaluation matrix comparing `always_cheap`, `always_strong`, `heuristic`, `gradient_boosting`, `random_forest`, and `logistic_regression` on the independent 36-prompt benchmark (explicitly flagged as synthetic offline labels, `human_verified: false`), or click **Run Offline Evaluation** to run a fresh comparison.
5. **Monitoring:** Inspect live SQLite health, ML router readiness, cache backend (`memory`, `redis`, or `memory_fallback`), provider circuit-breaker status, and retry/timeout/fallback counters.

---

## 3. Swagger API Exploration (`http://localhost:8000/docs`)

Swagger UI includes pre-populated request examples on:
- **`POST /demo/generate`** — Safe ML & heuristic routing examples using mock completions.
- **`POST /routing/ml/predict`** — Inspect ML tier classification and probabilities without generation.
- **`POST /routing/ml/generate`** — ML-driven completion with automatic fallback (requires live keys or `DEMO_MODE=true`).
- **`POST /routing/generate`** — Main gateway routing with automatic or manual `model_override`.
- **`POST /evaluation/run`** & **`GET /evaluation/comparison`** — Trigger or inspect 6-strategy offline benchmarks.
- **`GET /monitoring/metrics`**, **`GET /monitoring/health`**, **`GET /monitoring/readiness`** — Runtime telemetry and dependency probes.
