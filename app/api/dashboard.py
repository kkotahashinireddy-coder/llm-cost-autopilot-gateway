"""
Interactive Analytics, Routing Playground, Evaluation & Monitoring Dashboard — Phase 9.

Serves a self-contained single-page web UI backed strictly by live gateway APIs:
- Overview KPIs & Budget health (`/analytics/*`, `/monitoring/metrics`)
- Interactive Prompt Routing Playground (`/routing/ml/predict`, `/demo/generate`, `/routing/generate`)
- Cost by Provider, Cost by Model, Routing & Complexity Analytics (`/analytics/providers`, `/analytics/models`, `/analytics/complexity`, `/analytics/savings`, `/analytics/history`)
- Phase 7 Offline Evaluation 6-Strategy Comparison (`/evaluation/comparison`, `/evaluation/run`)
- Runtime Monitoring & Health Probes (`/monitoring/health`, `/monitoring/readiness`, `/monitoring/metrics`, `/demo/status`)
"""
from __future__ import annotations

import logging

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["dashboard"])

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LLM Cost Autopilot Gateway — Dashboard</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #0f172a;
      --card-bg: #1e293b;
      --surface: #0b1220;
      --border: #334155;
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --primary: #38bdf8;
      --primary-hover: #0284c7;
      --success: #10b981;
      --warning: #f59e0b;
      --danger: #ef4444;
      --purple: #a855f7;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 1.5rem;
      max-width: 1400px;
      margin: 0 auto;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 1rem;
      padding-bottom: 1.25rem;
      border-bottom: 1px solid var(--border);
      margin-bottom: 1.25rem;
    }
    .title-group h1 { font-size: 1.5rem; font-weight: 700; color: #fff; }
    .title-group p { font-size: 0.875rem; color: var(--text-muted); }
    .controls { display: flex; gap: 0.65rem; align-items: center; flex-wrap: wrap; }
    a.nav-link {
      color: var(--primary);
      text-decoration: none;
      font-size: 0.8125rem;
      padding: 0.45rem 0.75rem;
      border: 1px solid var(--border);
      border-radius: 0.375rem;
      background: var(--card-bg);
    }
    a.nav-link:hover { border-color: var(--primary); }
    select, button, textarea, input {
      background: var(--card-bg);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 0.5rem 0.875rem;
      border-radius: 0.375rem;
      font-size: 0.875rem;
      font-family: inherit;
    }
    button { font-weight: 500; cursor: pointer; transition: all 0.15s; }
    button:hover { border-color: var(--primary); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    button.primary {
      background: var(--primary);
      color: #0f172a;
      border: none;
      font-weight: 600;
    }
    button.primary:hover:not(:disabled) { background: var(--primary-hover); color: #fff; }
    button.secondary {
      background: #0f172a;
      border: 1px solid var(--border);
      font-size: 0.78rem;
      padding: 0.35rem 0.65rem;
    }
    .tabs {
      display: flex;
      gap: 0.5rem;
      flex-wrap: wrap;
      margin-bottom: 1.25rem;
    }
    .tab-btn {
      background: var(--card-bg);
      border: 1px solid var(--border);
      padding: 0.5rem 1rem;
      border-radius: 0.375rem;
      color: var(--text-muted);
      font-weight: 600;
      font-size: 0.85rem;
    }
    .tab-btn.active {
      background: rgba(56, 189, 248, 0.15);
      border-color: var(--primary);
      color: #fff;
    }
    .grid-3 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 1rem;
      margin-bottom: 1.25rem;
    }
    .grid-4 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 1rem;
      margin-bottom: 1.25rem;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 1.25rem;
      margin-bottom: 1.25rem;
    }
    .card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
      padding: 1.25rem;
      margin-bottom: 1.25rem;
    }
    .grid-2 > .card, .grid-3 > .card, .grid-4 > .card { margin-bottom: 0; }
    .card-title {
      font-size: 0.78rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      margin-bottom: 0.5rem;
    }
    .card-val { font-size: 1.6rem; font-weight: 700; color: #fff; }
    .card-sub { font-size: 0.75rem; color: var(--text-muted); margin-top: 0.25rem; }
    .chart-container { height: 240px; position: relative; }
    .budget-bar-bg {
      background: #334155;
      height: 10px;
      border-radius: 5px;
      overflow: hidden;
      margin: 0.5rem 0;
    }
    .budget-bar-fill {
      height: 100%;
      background: var(--success);
      width: 0%;
      transition: width 0.4s ease;
    }
    .budget-bar-fill.warning { background: var(--warning); }
    .budget-bar-fill.critical { background: var(--danger); }
    .badge {
      display: inline-block;
      padding: 0.2rem 0.55rem;
      font-size: 0.72rem;
      font-weight: 600;
      border-radius: 9999px;
    }
    .badge-normal, .badge-healthy, .badge-ready { background: #064e3b; color: #6ee7b7; }
    .badge-warning, .badge-degraded, .badge-demo { background: #78350f; color: #fde68a; }
    .badge-critical, .badge-exceeded, .badge-error { background: #7f1d1d; color: #fca5a5; }
    .badge-fallback, .badge-ml { background: #581c87; color: #e9d5ff; }
    .badge-info { background: #0c4a6e; color: #bae6fd; }
    table { width: 100%; border-collapse: collapse; font-size: 0.8125rem; }
    th { text-align: left; padding: 0.7rem; border-bottom: 1px solid var(--border); color: var(--text-muted); }
    td { padding: 0.7rem; border-bottom: 1px solid #1e293b; color: var(--text); }
    tr:hover td { background: rgba(255, 255, 255, 0.02); }
    .table-container { overflow-x: auto; max-height: 380px; }
    .empty-state { text-align: center; padding: 1.5rem; color: var(--text-muted); font-size: 0.875rem; }
    .banner {
      padding: 0.75rem 1rem;
      border-radius: 0.375rem;
      font-size: 0.8125rem;
      margin-bottom: 1rem;
      border: 1px solid var(--border);
    }
    .banner-warn { background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.45); color: #fde68a; }
    .banner-error { background: rgba(239, 68, 68, 0.12); border-color: rgba(239, 68, 68, 0.45); color: #fca5a5; }
    .banner-info { background: rgba(56, 189, 248, 0.10); border-color: rgba(56, 189, 248, 0.35); color: #bae6fd; }
    .prompt-box {
      width: 100%;
      min-height: 92px;
      background: var(--surface);
      resize: vertical;
      margin: 0.65rem 0;
    }
    .result-pre {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.375rem;
      padding: 0.85rem;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 0.85rem;
      color: #e2e8f0;
      margin-top: 0.75rem;
    }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="header">
    <div class="title-group">
      <h1>LLM Cost Autopilot Gateway</h1>
      <p>Intelligent ML Routing, Cost Optimization, Offline Evaluation & Runtime Monitoring</p>
    </div>
    <div class="controls">
      <span id="demoModeBadge" class="badge badge-info">CHECKING MODE...</span>
      <select id="timeRangeSelect" onchange="loadAllData()">
        <option value="all">All Time</option>
        <option value="today">Today</option>
        <option value="7d">Last 7 Days</option>
        <option value="30d">Last 30 Days</option>
      </select>
      <button class="primary" onclick="loadAllData()">Refresh</button>
      <a class="nav-link" href="/docs" target="_blank">Swagger Docs</a>
      <a class="nav-link" href="/monitoring/metrics" target="_blank">Raw Metrics</a>
    </div>
  </div>

  <div id="globalErrorBanner" class="banner banner-error hidden"></div>

  <div class="tabs">
    <button class="tab-btn active" onclick="scrollToSection('sec-overview', this)">Overview</button>
    <button class="tab-btn" onclick="scrollToSection('sec-routing', this)">Intelligent Routing</button>
    <button class="tab-btn" onclick="scrollToSection('sec-analytics', this)">Cost Analytics</button>
    <button class="tab-btn" onclick="scrollToSection('sec-evaluation', this)">Evaluation (6 Strategies)</button>
    <button class="tab-btn" onclick="scrollToSection('sec-monitoring', this)">Monitoring</button>
  </div>

  <!-- ================================================================== -->
  <!-- 1. OVERVIEW SECTION                                                -->
  <!-- ================================================================== -->
  <section id="sec-overview">
    <div class="grid-3">
      <div class="card">
        <div class="card-title">Total Requests</div>
        <div class="card-val" id="metricRequests">0</div>
        <div class="card-sub" id="metricSuccessRate">Success: 0 | Failed: 0</div>
      </div>
      <div class="card">
        <div class="card-title">Estimated Total Cost</div>
        <div class="card-val" id="metricCost">$0.000000</div>
        <div class="card-sub" id="metricAvgCost">Avg/req: $0.000000</div>
      </div>
      <div class="card">
        <div class="card-title">Estimated Cost Avoided & Savings</div>
        <div class="card-val" id="metricSavings" style="color: var(--success);">$0.000000</div>
        <div class="card-sub" id="metricSavingsPct">Cache avoided: $0.000000 | vs baseline (0.0%)</div>
      </div>
      <div class="card">
        <div class="card-title">Average Latency & Tokens</div>
        <div class="card-val" id="metricLatency">0 ms</div>
        <div class="card-sub" id="metricTokens">0 tokens total</div>
      </div>
      <div class="card">
        <div class="card-title">Cache Hit Rate</div>
        <div class="card-val" id="metricCacheHitRate">0.0%</div>
        <div class="card-sub" id="metricCacheDetail">0 hits / 0 misses (memory)</div>
      </div>
      <div class="card">
        <div class="card-title">ML vs Heuristic Routing</div>
        <div class="card-val" id="metricRoutingRatio">0 / 0</div>
        <div class="card-sub" id="metricFallbackSummary">0 provider fallbacks | 0 heuristic fallbacks</div>
      </div>
    </div>

    <div class="card">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
        <h3 style="font-size: 1rem; font-weight: 600;">Spending Budget Health</h3>
        <span id="budgetStatusBadge" class="badge badge-normal">NORMAL</span>
      </div>
      <p id="budgetExplanation" style="font-size: 0.875rem; color: var(--text-muted); margin-bottom: 1rem;"></p>
      <div class="grid-2" style="margin-bottom: 0;">
        <div>
          <div style="display: flex; justify-content: space-between; font-size: 0.8125rem;">
            <span>Daily Budget ($<span id="dailyBudgetLimit">0.00</span>)</span>
            <span id="dailyBudgetSpent">$0.000000 (0%)</span>
          </div>
          <div class="budget-bar-bg"><div id="dailyProgressBar" class="budget-bar-fill"></div></div>
        </div>
        <div>
          <div style="display: flex; justify-content: space-between; font-size: 0.8125rem;">
            <span>Monthly Budget ($<span id="monthlyBudgetLimit">0.00</span>)</span>
            <span id="monthlyBudgetSpent">$0.000000 (0%)</span>
          </div>
          <div class="budget-bar-bg"><div id="monthlyProgressBar" class="budget-bar-fill"></div></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ================================================================== -->
  <!-- 2. INTELLIGENT ROUTING PLAYGROUND                                  -->
  <!-- ================================================================== -->
  <section id="sec-routing" class="card">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem; margin-bottom: 0.75rem;">
      <div>
        <h3 style="font-size: 1.05rem; font-weight: 600;">Interactive Routing Playground</h3>
        <p style="font-size: 0.8rem; color: var(--text-muted);">Test ML vs. heuristic routing decisions, safe simulated demo execution, or live provider routing.</p>
      </div>
      <div style="display: flex; gap: 0.4rem; flex-wrap: wrap;">
        <button class="secondary" onclick="fillSamplePrompt('simple')">Sample: Simple</button>
        <button class="secondary" onclick="fillSamplePrompt('medium')">Sample: Medium</button>
        <button class="secondary" onclick="fillSamplePrompt('complex')">Sample: Complex</button>
      </div>
    </div>

    <textarea id="playgroundPrompt" class="prompt-box" placeholder="Enter a prompt to classify and route...">Design a distributed, highly available event-driven architecture using Apache Kafka and CQRS with formal consensus guarantees.</textarea>

    <div class="controls">
      <label style="font-size: 0.8rem; color: var(--text-muted);">Execution Mode:
        <select id="playgroundMode">
          <option value="demo">Safe Demo Mode (/demo/generate — No API Keys Needed)</option>
          <option value="predict">Predict Tier Only (/routing/ml/predict — Zero Generation)</option>
          <option value="live">Live Gateway (/routing/generate — Uses Configured Keys)</option>
        </select>
      </label>
      <label style="font-size: 0.8rem; color: var(--text-muted);">Strategy:
        <select id="playgroundStrategy">
          <option value="auto">Auto (Config Default)</option>
          <option value="ml">ML Classifier</option>
          <option value="heuristic">Heuristic Rule-Based</option>
        </select>
      </label>
      <label style="font-size: 0.8rem; color: var(--text-muted);">Classifier:
        <select id="playgroundClassifier">
          <option value="">Active Default</option>
          <option value="logistic_regression">Logistic Regression</option>
          <option value="gradient_boosting">Gradient Boosting</option>
          <option value="random_forest">Random Forest</option>
        </select>
      </label>
      <button id="runPlaygroundBtn" class="primary" onclick="runPlayground()">Run Request</button>
    </div>

    <div id="playgroundError" class="banner banner-error hidden" style="margin-top: 0.75rem;"></div>
    <div id="playgroundResult" class="hidden" style="margin-top: 1rem;">
      <div class="grid-4">
        <div class="card">
          <div class="card-title">Routing Strategy</div>
          <div class="card-val" style="font-size: 1.15rem;" id="pgStrategy">-</div>
          <div class="card-sub" id="pgClassifier">Classifier: -</div>
        </div>
        <div class="card">
          <div class="card-title">Predicted Complexity</div>
          <div class="card-val" style="font-size: 1.15rem;" id="pgComplexity">-</div>
          <div class="card-sub" id="pgConfidence">Score/Confidence: -</div>
        </div>
        <div class="card">
          <div class="card-title">Selected Provider & Model</div>
          <div class="card-val" style="font-size: 1.15rem;" id="pgModel">-</div>
          <div class="card-sub" id="pgFallback">Heuristic fallback: -</div>
        </div>
        <div class="card">
          <div class="card-title">Estimated Cost & Latency</div>
          <div class="card-val" style="font-size: 1.15rem;" id="pgCost">-</div>
          <div class="card-sub" id="pgModeBadge">Mode: -</div>
        </div>
      </div>
      <div class="result-pre" id="pgOutputText"></div>
    </div>
  </section>

  <!-- ================================================================== -->
  <!-- 3. COST ANALYTICS SECTION                                          -->
  <!-- ================================================================== -->
  <section id="sec-analytics">
    <div class="grid-2">
      <div class="card">
        <div class="card-title">Cost by Provider</div>
        <div class="chart-container"><canvas id="providerChart"></canvas></div>
      </div>
      <div class="card">
        <div class="card-title">Cost by Model</div>
        <div class="chart-container"><canvas id="modelCostChart"></canvas></div>
      </div>
      <div class="card">
        <div class="card-title">Routing Strategy Distribution</div>
        <div class="chart-container"><canvas id="routingDistChart"></canvas></div>
      </div>
      <div class="card">
        <div class="card-title">Workload Complexity Breakdown</div>
        <div class="chart-container"><canvas id="complexityChart"></canvas></div>
      </div>
    </div>

    <div class="card">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
        <h3 style="font-size: 1rem; font-weight: 600;">Recent Gateway Activity</h3>
        <span style="font-size: 0.75rem; color: var(--text-muted);">(Privacy Protected: Prompts and completions are never stored)</span>
      </div>
      <div class="table-container">
        <table>
          <thead>
            <tr>
              <th>Time</th>
              <th>Strategy</th>
              <th>Classifier</th>
              <th>Provider / Model</th>
              <th>Complexity</th>
              <th>Tokens</th>
              <th>Est. Cost</th>
              <th>Latency</th>
              <th>Fallback</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody id="historyTableBody">
            <tr><td colspan="10" class="empty-state">No requests recorded yet. Try the Routing Playground in Safe Demo Mode.</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ================================================================== -->
  <!-- 4. EVALUATION SECTION                                              -->
  <!-- ================================================================== -->
  <section id="sec-evaluation" class="card">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem; margin-bottom: 0.75rem;">
      <div>
        <h3 style="font-size: 1.05rem; font-weight: 600;">Phase 7 Strategy Evaluation (6 Routing Strategies)</h3>
        <p style="font-size: 0.8rem; color: var(--text-muted);" id="evalRunMeta">Loading latest stored evaluation run...</p>
      </div>
      <button id="runEvalBtn" class="primary" onclick="triggerOfflineEvaluation()">Run Offline Evaluation</button>
    </div>

    <div class="banner banner-warn">
      <strong>Synthetic Offline Evaluation Notice:</strong> Results evaluate the 36-prompt independent Phase 7 dataset with synthetic tier labels (<code>human_verified: false</code>) and deterministic rate-card cost estimation (not live provider billing or human-judged completion quality).
    </div>

    <div id="evalError" class="banner banner-error hidden"></div>
    <div class="table-container">
      <table>
        <thead>
          <tr>
            <th>Strategy</th>
            <th>Accuracy</th>
            <th>Macro F1</th>
            <th>Avg Latency (ms)</th>
            <th>P95 Latency (ms)</th>
            <th>Est. Cost (USD)</th>
            <th>Savings vs Always-Strong</th>
            <th>Fallback Freq</th>
          </tr>
        </thead>
        <tbody id="evalTableBody">
          <tr><td colspan="8" class="empty-state">Loading evaluation results...</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- ================================================================== -->
  <!-- 5. MONITORING SECTION                                              -->
  <!-- ================================================================== -->
  <section id="sec-monitoring" class="card">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1rem;">
      <h3 style="font-size: 1.05rem; font-weight: 600;">Runtime Monitoring & Dependency Health</h3>
      <div style="display: flex; gap: 0.5rem;">
        <span id="monHealthBadge" class="badge badge-info">HEALTH: ...</span>
        <span id="monReadyBadge" class="badge badge-info">READINESS: ...</span>
      </div>
    </div>

    <div class="grid-4">
      <div class="card">
        <div class="card-title">Database & ML Router</div>
        <div class="card-sub" id="monDbStatus">SQLite: checking...</div>
        <div class="card-sub" id="monMlStatus">ML Router: checking...</div>
      </div>
      <div class="card">
        <div class="card-title">Cache Backend Status</div>
        <div class="card-sub" id="monCacheStatus">Backend: checking...</div>
        <div class="card-sub" id="monCacheCounts">Hits: 0 | Misses: 0 | Evictions: 0</div>
      </div>
      <div class="card">
        <div class="card-title">Provider Health (Gemini / OpenAI)</div>
        <div class="card-sub" id="monGeminiStatus">Gemini: checking...</div>
        <div class="card-sub" id="monOpenAIStatus">OpenAI: checking...</div>
      </div>
      <div class="card">
        <div class="card-title">Reliability Counters</div>
        <div class="card-sub" id="monReliabilityStatus">Retries: 0 | Timeouts: 0</div>
        <div class="card-sub" id="monLatencyBreakdown">Routing avg: 0 ms | Provider avg: 0 ms</div>
      </div>
    </div>
  </section>

  <script>
    let providerChartInst = null;
    let modelCostChartInst = null;
    let routingDistChartInst = null;
    let complexityChartInst = null;

    function escapeHtml(str) {
      if (str === null || str === undefined) return '';
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    function scrollToSection(id, btn) {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      const el = document.getElementById(id);
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    function fillSamplePrompt(tier) {
      const box = document.getElementById('playgroundPrompt');
      if (tier === 'simple') {
        box.value = 'What is the capital city of Japan?';
      } else if (tier === 'medium') {
        box.value = 'Compare Docker containers and Virtual Machines in terms of resource isolation and startup overhead.';
      } else {
        box.value = 'Analyze the trade-offs between Paxos, Raft, and Byzantine Fault Tolerant consensus algorithms under network partitions and split-brain scenarios.';
      }
    }

    async function fetchJsonSafe(url, options) {
      const res = await fetch(url, options);
      const data = await res.json().catch(() => ({}));
      return { ok: res.ok, status: res.status, data };
    }

    async function loadAllData() {
      const timeRange = document.getElementById('timeRangeSelect').value;
      const errBanner = document.getElementById('globalErrorBanner');
      errBanner.classList.add('hidden');

      try {
        const [
          summaryRes, providersRes, modelsRes, complexityRes, savingsRes,
          budgetRes, historyRes, metricsRes, healthRes, readyRes, demoRes, evalRes
        ] = await Promise.all([
          fetchJsonSafe(`/analytics/summary?time_range=${timeRange}`),
          fetchJsonSafe(`/analytics/providers?time_range=${timeRange}`),
          fetchJsonSafe(`/analytics/models?time_range=${timeRange}`),
          fetchJsonSafe(`/analytics/complexity?time_range=${timeRange}`),
          fetchJsonSafe(`/analytics/savings?time_range=${timeRange}`),
          fetchJsonSafe('/analytics/budget'),
          fetchJsonSafe(`/analytics/history?time_range=${timeRange}&limit=25`),
          fetchJsonSafe('/monitoring/metrics'),
          fetchJsonSafe('/monitoring/health'),
          fetchJsonSafe('/monitoring/readiness'),
          fetchJsonSafe('/demo/status'),
          fetchJsonSafe('/evaluation/comparison'),
        ]);

        const summary = summaryRes.data;
        const providers = providersRes.data;
        const modelsData = modelsRes.data;
        const complexity = complexityRes.data;
        const savings = savingsRes.data;
        const budget = budgetRes.data;
        const history = historyRes.data;
        const monMetrics = metricsRes.data?.metrics || {};
        const cacheBackend = metricsRes.data?.cache_backend || {};

        // Mode indicator pill
        const demoBadge = document.getElementById('demoModeBadge');
        if (demoRes.ok) {
          const liveCreds = demoRes.data.live_credentials_configured || {};
          if (demoRes.data.demo_mode_global) {
            demoBadge.textContent = 'DEMO MODE (GLOBAL MOCK)';
            demoBadge.className = 'badge badge-demo';
          } else if (liveCreds.gemini || liveCreds.openai) {
            demoBadge.textContent = 'LIVE KEYS + SAFE DEMO AVAILABLE';
            demoBadge.className = 'badge badge-normal';
          } else {
            demoBadge.textContent = 'NO LIVE KEYS — USE SAFE DEMO MODE';
            demoBadge.className = 'badge badge-warning';
          }
        }

        // 1. Overview KPIs
        const totalReqs = summary.total_requests || 0;
        const succReqs = summary.successful_requests || 0;
        const failReqs = summary.failed_requests || 0;
        document.getElementById('metricRequests').textContent = totalReqs.toLocaleString();
        document.getElementById('metricSuccessRate').textContent =
          `Success: ${succReqs} | Failed: ${failReqs} (${summary.fallback_count || 0} fallbacks)`;
        document.getElementById('metricCost').textContent = `$${(summary.estimated_total_cost || 0).toFixed(6)}`;
        document.getElementById('metricAvgCost').textContent = `Avg/req: $${(summary.avg_cost_per_request || 0).toFixed(6)}`;

        const avoided = monMetrics.cache?.avoided_estimated_cost_usd || 0;
        document.getElementById('metricSavings').textContent = `$${(savings.savings_amount || 0).toFixed(6)}`;
        document.getElementById('metricSavingsPct').textContent =
          `Cache avoided: $${avoided.toFixed(6)} | ${savings.savings_percentage || 0}% vs ${savings.baseline_model || 'gpt-4o'}`;
        document.getElementById('metricLatency').textContent = `${(summary.avg_latency_ms || 0).toFixed(0)} ms`;
        document.getElementById('metricTokens').textContent = `${(summary.total_tokens || 0).toLocaleString()} tokens total`;

        const hitRatePct = ((cacheBackend.hit_rate || 0) * 100).toFixed(1);
        document.getElementById('metricCacheHitRate').textContent = `${hitRatePct}%`;
        document.getElementById('metricCacheDetail').textContent =
          `${cacheBackend.hits || 0} hits / ${cacheBackend.misses || 0} misses (${cacheBackend.backend || 'memory'})`;

        const stratCounts = {};
        (modelsData.routing_strategies || []).forEach(s => { stratCounts[s.routing_strategy] = s.request_count; });
        const mlCount = stratCounts.ml ?? monMetrics.routing?.strategy_counts?.ml ?? 0;
        const heurCount = stratCounts.heuristic ?? monMetrics.routing?.strategy_counts?.heuristic ?? 0;
        document.getElementById('metricRoutingRatio').textContent = `${mlCount} ML / ${heurCount} Heur`;
        document.getElementById('metricFallbackSummary').textContent =
          `${monMetrics.reliability?.provider_fallback_count || 0} provider fallbacks | ${monMetrics.routing?.heuristic_fallback_count || 0} ML fallbacks`;

        // 2. Budget Health
        const statusBadge = document.getElementById('budgetStatusBadge');
        statusBadge.textContent = budget.status;
        statusBadge.className = `badge badge-${budget.status.toLowerCase()}`;
        document.getElementById('budgetExplanation').textContent = budget.explanation;
        const warnPct = budget.thresholds?.warning_percent ?? 75;
        const critPct = budget.thresholds?.critical_percent ?? 90;

        document.getElementById('dailyBudgetLimit').textContent = budget.daily.budget_usd.toFixed(2);
        document.getElementById('dailyBudgetSpent').textContent = `$${budget.daily.spent_usd.toFixed(4)} (${budget.daily.percentage_used}%)`;
        const dailyBar = document.getElementById('dailyProgressBar');
        dailyBar.style.width = `${Math.min(100, budget.daily.percentage_used)}%`;
        dailyBar.className = `budget-bar-fill ${budget.daily.percentage_used >= critPct ? 'critical' : budget.daily.percentage_used >= warnPct ? 'warning' : ''}`;

        document.getElementById('monthlyBudgetLimit').textContent = budget.monthly.budget_usd.toFixed(2);
        document.getElementById('monthlyBudgetSpent').textContent = `$${budget.monthly.spent_usd.toFixed(4)} (${budget.monthly.percentage_used}%)`;
        const monthlyBar = document.getElementById('monthlyProgressBar');
        monthlyBar.style.width = `${Math.min(100, budget.monthly.percentage_used)}%`;
        monthlyBar.className = `budget-bar-fill ${budget.monthly.percentage_used >= critPct ? 'critical' : budget.monthly.percentage_used >= warnPct ? 'warning' : ''}`;

        // 3. Charts & History
        renderProviderChart(providers.providers || []);
        renderModelCostChart(modelsData.models || []);
        renderRoutingDistChart(modelsData.routing_strategies || []);
        renderComplexityChart(complexity);
        renderHistoryTable(history.records || []);

        // 4. Evaluation Table
        renderEvaluationSection(evalRes);

        // 5. Monitoring Panel
        renderMonitoringSection(healthRes, readyRes, metricsRes);
      } catch (err) {
        errBanner.textContent = `Failed to load dashboard telemetry: ${err.message || err}`;
        errBanner.classList.remove('hidden');
      }
    }

    async function runPlayground() {
      const prompt = document.getElementById('playgroundPrompt').value.trim();
      const mode = document.getElementById('playgroundMode').value;
      const strategy = document.getElementById('playgroundStrategy').value;
      const classifier = document.getElementById('playgroundClassifier').value || null;
      const errBox = document.getElementById('playgroundError');
      const resBox = document.getElementById('playgroundResult');
      const btn = document.getElementById('runPlaygroundBtn');

      errBox.classList.add('hidden');
      if (!prompt) {
        errBox.textContent = 'Please enter a prompt before running.';
        errBox.classList.remove('hidden');
        return;
      }

      btn.disabled = true;
      btn.textContent = 'Running...';
      try {
        let url = '/demo/generate';
        let body = { prompt, routing_strategy: strategy, classifier_model: classifier };
        if (mode === 'predict') {
          url = '/routing/ml/predict';
          body = { prompt, classifier_model: classifier };
        } else if (mode === 'live') {
          url = '/routing/generate';
          body = { prompt, enable_fallback: true };
        }

        const { ok, status, data } = await fetchJsonSafe(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        if (!ok) {
          const msg = data?.detail?.message || JSON.stringify(data?.detail || data) || `HTTP ${status}`;
          errBox.textContent = `Request failed (${status}): ${msg}`;
          errBox.classList.remove('hidden');
          return;
        }

        resBox.classList.remove('hidden');
        if (mode === 'predict') {
          document.getElementById('pgStrategy').textContent = data.fallback_used ? 'heuristic (fallback)' : 'ml';
          document.getElementById('pgClassifier').textContent = `Classifier: ${data.classifier_name} (${data.algorithm})`;
          document.getElementById('pgComplexity').textContent = data.predicted_tier;
          document.getElementById('pgConfidence').textContent = `Confidence: ${(data.confidence * 100).toFixed(1)}%`;
          document.getElementById('pgModel').textContent = `${data.selected_provider} / ${data.selected_model}`;
          document.getElementById('pgFallback').textContent = `Heuristic fallback: ${data.fallback_used ? 'YES' : 'NO'}`;
          document.getElementById('pgCost').textContent = `${data.inference_latency_ms.toFixed(2)} ms`;
          document.getElementById('pgModeBadge').textContent = 'Mode: Predict Only (No Generation)';
          document.getElementById('pgOutputText').textContent =
            `Class probabilities: ${JSON.stringify(data.probabilities)}\nFeatures extracted: ${data.feature_count}`;
        } else {
          const rInfo = data.routing || {};
          const isDemo = Boolean(data.demo_mode || rInfo.is_demo_mock);
          document.getElementById('pgStrategy').textContent = rInfo.routing_strategy || '-';
          document.getElementById('pgClassifier').textContent = `Classifier: ${rInfo.selected_classifier || 'none (heuristic/override)'}`;
          document.getElementById('pgComplexity').textContent = data.complexity?.level || '-';
          document.getElementById('pgConfidence').textContent = `Score/Confidence: ${(data.complexity?.score ?? 0).toFixed(3)}`;
          document.getElementById('pgModel').textContent = `${data.provider} / ${data.model}`;
          document.getElementById('pgFallback').textContent =
            `Heuristic fallback: ${rInfo.heuristic_fallback_used ? 'YES' : 'NO'} | Provider fallback: ${rInfo.fallback_used ? 'YES' : 'NO'}`;
          document.getElementById('pgCost').textContent = `$${(data.cost?.estimated_total_cost || 0).toFixed(6)}`;
          document.getElementById('pgModeBadge').textContent =
            `${isDemo ? 'DEMO MOCK RESPONSE' : 'LIVE PROVIDER'} | ${data.latency_ms.toFixed(1)} ms`;
          document.getElementById('pgOutputText').textContent = data.text || '';
          await loadAllData();
        }
      } catch (err) {
        errBox.textContent = `Error: ${err.message || err}`;
        errBox.classList.remove('hidden');
      } finally {
        btn.disabled = false;
        btn.textContent = 'Run Request';
      }
    }

    async function triggerOfflineEvaluation() {
      const btn = document.getElementById('runEvalBtn');
      const errBox = document.getElementById('evalError');
      errBox.classList.add('hidden');
      btn.disabled = true;
      btn.textContent = 'Evaluating...';
      try {
        const res = await fetchJsonSafe('/evaluation/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: 'offline', persist: true, export_json: true }),
        });
        if (!res.ok) {
          errBox.textContent = res.data?.detail?.message || `Evaluation failed (HTTP ${res.status})`;
          errBox.classList.remove('hidden');
          return;
        }
        const cmpRes = await fetchJsonSafe('/evaluation/comparison');
        renderEvaluationSection(cmpRes);
      } finally {
        btn.disabled = false;
        btn.textContent = 'Run Offline Evaluation';
      }
    }

    function renderProviderChart(provData) {
      const ctx = document.getElementById('providerChart').getContext('2d');
      if (providerChartInst) providerChartInst.destroy();
      const labels = provData.map(p => p.provider);
      const costs = provData.map(p => p.total_cost);
      providerChartInst = new Chart(ctx, {
        type: 'doughnut',
        data: {
          labels: labels.length ? labels : ['No Activity'],
          datasets: [{ data: costs.length ? costs : [1], backgroundColor: ['#38bdf8', '#10b981', '#a855f7', '#f59e0b'], borderWidth: 0 }]
        },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { color: '#94a3b8' } } } }
      });
    }

    function renderModelCostChart(models) {
      const ctx = document.getElementById('modelCostChart').getContext('2d');
      if (modelCostChartInst) modelCostChartInst.destroy();
      const labels = models.map(m => m.model);
      const costs = models.map(m => m.total_cost);
      modelCostChartInst = new Chart(ctx, {
        type: 'bar',
        data: {
          labels: labels.length ? labels : ['No Models'],
          datasets: [{ label: 'Cost (USD)', data: costs.length ? costs : [0], backgroundColor: '#38bdf8', borderRadius: 4 }]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          scales: { x: { ticks: { color: '#94a3b8' }, grid: { display: false } }, y: { ticks: { color: '#94a3b8' }, grid: { color: '#334155' } } },
          plugins: { legend: { display: false } }
        }
      });
    }

    function renderRoutingDistChart(strategies) {
      const ctx = document.getElementById('routingDistChart').getContext('2d');
      if (routingDistChartInst) routingDistChartInst.destroy();
      const labels = strategies.map(s => s.routing_strategy);
      const counts = strategies.map(s => s.request_count);
      routingDistChartInst = new Chart(ctx, {
        type: 'doughnut',
        data: {
          labels: labels.length ? labels : ['No Routing Data'],
          datasets: [{ data: counts.length ? counts : [1], backgroundColor: ['#a855f7', '#10b981', '#38bdf8', '#f59e0b'], borderWidth: 0 }]
        },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { color: '#94a3b8' } } } }
      });
    }

    function renderComplexityChart(compData) {
      const ctx = document.getElementById('complexityChart').getContext('2d');
      if (complexityChartInst) complexityChartInst.destroy();
      complexityChartInst = new Chart(ctx, {
        type: 'bar',
        data: {
          labels: ['SIMPLE', 'MEDIUM', 'COMPLEX'],
          datasets: [{
            label: 'Requests',
            data: [compData.counts?.SIMPLE || 0, compData.counts?.MEDIUM || 0, compData.counts?.COMPLEX || 0],
            backgroundColor: ['#10b981', '#f59e0b', '#a855f7'],
            borderRadius: 4
          }]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          scales: { x: { ticks: { color: '#94a3b8' }, grid: { display: false } }, y: { ticks: { color: '#94a3b8' }, grid: { color: '#334155' } } },
          plugins: { legend: { display: false } }
        }
      });
    }

    function renderHistoryTable(records) {
      const tbody = document.getElementById('historyTableBody');
      if (!records || !records.length) {
        tbody.innerHTML = '<tr><td colspan="10" class="empty-state">No requests recorded yet. Try Safe Demo Mode in the Routing Playground.</td></tr>';
        return;
      }
      tbody.innerHTML = records.map(r => `
        <tr>
          <td>${escapeHtml(new Date(r.timestamp).toLocaleTimeString())}</td>
          <td><span class="badge badge-ml">${escapeHtml(r.routing_strategy || 'heuristic')}</span></td>
          <td style="color: var(--text-muted); font-size: 0.75rem;">${escapeHtml(r.selected_classifier || '-')}</td>
          <td><strong>${escapeHtml(r.final_provider)}</strong> / <span style="color: var(--text-muted); font-size: 0.75rem;">${escapeHtml(r.final_model)}</span></td>
          <td><span class="badge badge-normal">${escapeHtml(r.complexity_level)}</span></td>
          <td>${r.total_tokens}</td>
          <td>$${(r.actual_total_cost ?? r.estimated_total_cost).toFixed(6)}</td>
          <td>${r.latency_ms.toFixed(0)} ms</td>
          <td>${r.fallback_used || r.heuristic_fallback_used ? '<span class="badge badge-fallback">FALLBACK</span>' : '<span style="color: var(--text-muted); font-size: 0.75rem;">NONE</span>'}</td>
          <td><span style="color: ${r.status === 'success' ? 'var(--success)' : 'var(--danger)'}; font-weight: 600;">${escapeHtml(r.status.toUpperCase())}</span></td>
        </tr>
      `).join('');
    }

    function renderEvaluationSection(evalRes) {
      const metaEl = document.getElementById('evalRunMeta');
      const tbody = document.getElementById('evalTableBody');
      if (!evalRes.ok || !evalRes.data?.comparison) {
        metaEl.textContent = 'No evaluation run stored in current database yet. Click "Run Offline Evaluation".';
        tbody.innerHTML = '<tr><td colspan="8" class="empty-state">No evaluation run found. Click "Run Offline Evaluation" above.</td></tr>';
        return;
      }
      const d = evalRes.data;
      metaEl.textContent = `Run ID: ${d.run_id} | Mode: ${d.execution_mode} | Samples: ${d.sample_count} | Baseline: ${d.baseline_strategy}`;
      tbody.innerHTML = d.comparison.map(row => `
        <tr>
          <td><strong>${escapeHtml(row.strategy)}</strong></td>
          <td>${(row.accuracy * 100).toFixed(2)}%</td>
          <td>${row.f1_macro.toFixed(4)}</td>
          <td>${row.avg_latency_ms.toFixed(3)}</td>
          <td>${row.p95_latency_ms.toFixed(3)}</td>
          <td>$${row.estimated_total_cost_usd.toFixed(6)}</td>
          <td>${row.cost_savings_vs_always_strong_pct.toFixed(2)}%</td>
          <td>${(row.fallback_frequency * 100).toFixed(1)}%</td>
        </tr>
      `).join('');
    }

    function renderMonitoringSection(healthRes, readyRes, metricsRes) {
      const hBadge = document.getElementById('monHealthBadge');
      const rBadge = document.getElementById('monReadyBadge');
      const h = healthRes.data || {};
      const checks = h.checks || {};
      const monMetrics = metricsRes.data?.metrics || {};
      const cache = metricsRes.data?.cache_backend || {};

      const hStatus = h.status || 'unknown';
      hBadge.textContent = `HEALTH: ${hStatus.toUpperCase()}`;
      hBadge.className = `badge badge-${hStatus === 'healthy' ? 'healthy' : 'degraded'}`;

      const rStatus = readyRes.data?.status || 'unknown';
      rBadge.textContent = `READINESS: ${rStatus.toUpperCase()}`;
      rBadge.className = `badge badge-${rStatus === 'ready' ? 'ready' : 'error'}`;

      document.getElementById('monDbStatus').textContent =
        `SQLite: ${checks.database?.healthy ? 'healthy' : 'error'}`;
      document.getElementById('monMlStatus').textContent =
        `ML Router: ${checks.ml_routing?.enabled ? 'enabled' : 'disabled'} (${checks.ml_routing?.active_model || '-'})`;

      document.getElementById('monCacheStatus').textContent =
        `Backend: ${cache.backend || 'memory'} (Redis enabled: ${Boolean(cache.redis_enabled)})`;
      document.getElementById('monCacheCounts').textContent =
        `Hits: ${cache.hits || 0} | Misses: ${cache.misses || 0} | Evictions: ${cache.evictions || 0}`;

      const gem = checks.providers?.gemini || {};
      const oai = checks.providers?.openai || {};
      document.getElementById('monGeminiStatus').textContent =
        `Gemini: configured=${Boolean(gem.configured)} | circuit=${gem.status || 'ready'}`;
      document.getElementById('monOpenAIStatus').textContent =
        `OpenAI: configured=${Boolean(oai.configured)} | circuit=${oai.status || 'ready'}`;

      const rel = monMetrics.reliability || {};
      const lat = monMetrics.latency || {};
      document.getElementById('monReliabilityStatus').textContent =
        `Retries: ${rel.retry_count || 0} | Timeouts: ${rel.timeout_count || 0} | Fallbacks: ${rel.provider_fallback_count || 0}`;
      document.getElementById('monLatencyBreakdown').textContent =
        `Routing avg: ${lat.routing?.avg_ms || 0} ms | Provider avg: ${lat.provider_overall?.avg_ms || 0} ms`;
    }

    document.addEventListener('DOMContentLoaded', loadAllData);
  </script>
</body>
</html>
"""


@router.get("/dashboard", response_class=HTMLResponse, summary="Interactive Analytics Dashboard")
async def get_dashboard() -> HTMLResponse:
    """Serve the single-page interactive analytics, routing playground, evaluation, and monitoring dashboard."""
    return HTMLResponse(content=_DASHBOARD_HTML, status_code=200)
