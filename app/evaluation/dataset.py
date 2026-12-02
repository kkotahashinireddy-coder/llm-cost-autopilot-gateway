"""
Independent Evaluation Dataset — Phase 7.

Strictly separated from the 57 training prompts in ``scripts/train_classifiers.py``.
Contains 36 deterministic prompts across 6 workload categories (6 per category)
balanced evenly across SIMPLE (12), MEDIUM (12), and COMPLEX (12) tiers.

IMPORTANT:
- All labels in this dataset are synthetic tier annotations created for Phase 7
  evaluation (`label_source="synthetic_phase7"`, `human_verified=False`).
- They must NOT be presented as human-verified ground truth.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

EVALUATION_SEED = 20261201


@dataclass(frozen=True)
class EvaluationSample:
    """Single prompt sample in the independent Phase 7 evaluation benchmark."""

    sample_id: str
    prompt: str
    category: str
    expected_tier: str  # SIMPLE | MEDIUM | COMPLEX
    label_source: str = "synthetic_phase7"
    human_verified: bool = False
    notes: str = ""


_RAW_EVALUATION_SAMPLES: tuple[EvaluationSample, ...] = (
    # ------------------------------------------------------------------ #
    # 1. Simple Factual (6 -> SIMPLE)                                    #
    # ------------------------------------------------------------------ #
    EvaluationSample(
        sample_id="eval-fact-01",
        prompt="Which planet is closest to the Sun?",
        category="simple_factual",
        expected_tier="SIMPLE",
        notes="Single-fact astronomy lookup.",
    ),
    EvaluationSample(
        sample_id="eval-fact-02",
        prompt="What is the chemical formula for table salt?",
        category="simple_factual",
        expected_tier="SIMPLE",
        notes="Direct factual chemistry lookup.",
    ),
    EvaluationSample(
        sample_id="eval-fact-03",
        prompt="In which year was the first iPhone released?",
        category="simple_factual",
        expected_tier="SIMPLE",
        notes="Single historical date lookup.",
    ),
    EvaluationSample(
        sample_id="eval-fact-04",
        prompt="What is the capital city of Brazil?",
        category="simple_factual",
        expected_tier="SIMPLE",
        notes="Single geography lookup.",
    ),
    EvaluationSample(
        sample_id="eval-fact-05",
        prompt="How many bits are in a single byte?",
        category="simple_factual",
        expected_tier="SIMPLE",
        notes="Elementary computing fact.",
    ),
    EvaluationSample(
        sample_id="eval-fact-06",
        prompt="Name the freezing point of water on the Fahrenheit scale.",
        category="simple_factual",
        expected_tier="SIMPLE",
        notes="Single numeric fact.",
    ),
    # ------------------------------------------------------------------ #
    # 2. Classification (6 -> SIMPLE)                                    #
    # ------------------------------------------------------------------ #
    EvaluationSample(
        sample_id="eval-cls-01",
        prompt="Classify the sentiment of this review as positive, negative, or neutral: 'The battery life exceeded my expectations.'",
        category="classification",
        expected_tier="SIMPLE",
        notes="Short single-label sentiment classification.",
    ),
    EvaluationSample(
        sample_id="eval-cls-02",
        prompt="Tag the following support ticket as billing, technical, or account: 'I forgot my password and cannot sign in.'",
        category="classification",
        expected_tier="SIMPLE",
        notes="Short 3-class support ticket routing classification.",
    ),
    EvaluationSample(
        sample_id="eval-cls-03",
        prompt="Determine if this message is spam or not spam: 'Congratulations! Claim your free prize now by clicking here!'",
        category="classification",
        expected_tier="SIMPLE",
        notes="Binary spam detection.",
    ),
    EvaluationSample(
        sample_id="eval-cls-04",
        prompt="Identify the programming language of this snippet: `SELECT id, email FROM users WHERE active = 1;`",
        category="classification",
        expected_tier="SIMPLE",
        notes="Single-line language identification.",
    ),
    EvaluationSample(
        sample_id="eval-cls-05",
        prompt="Label this headline as sports, finance, or science: 'Central bank raises benchmark interest rate by 25 basis points.'",
        category="classification",
        expected_tier="SIMPLE",
        notes="Short topic classification.",
    ),
    EvaluationSample(
        sample_id="eval-cls-06",
        prompt="Categorize the customer intent as refund, cancellation, or inquiry: 'Does your annual plan include priority email support?'",
        category="classification",
        expected_tier="SIMPLE",
        notes="Intent classification on single sentence.",
    ),
    # ------------------------------------------------------------------ #
    # 3. Summarization (6 -> MEDIUM)                                     #
    # ------------------------------------------------------------------ #
    EvaluationSample(
        sample_id="eval-sum-01",
        prompt="Summarize the key causes and economic consequences of the 2008 global financial crisis in four concise bullet points.",
        category="summarization",
        expected_tier="MEDIUM",
        notes="Structured multi-point historical/economic synthesis.",
    ),
    EvaluationSample(
        sample_id="eval-sum-02",
        prompt="Provide a three-paragraph summary of how HTTP/2 improves page load latency compared to HTTP/1.1.",
        category="summarization",
        expected_tier="MEDIUM",
        notes="Technical summarization with comparison.",
    ),
    EvaluationSample(
        sample_id="eval-sum-03",
        prompt="Condense the following incident notes into an executive summary highlighting root cause, impact, and action items: Service A experienced elevated 502 errors from 14:05 to 14:22 UTC after a connection pool exhaustion caused by a misconfigured retry storm in Worker B.",
        category="summarization",
        expected_tier="MEDIUM",
        notes="Incident post-mortem summarization.",
    ),
    EvaluationSample(
        sample_id="eval-sum-04",
        prompt="Summarize the main architectural differences between REST, GraphQL, and gRPC for backend APIs.",
        category="summarization",
        expected_tier="MEDIUM",
        notes="Multi-protocol technical overview.",
    ),
    EvaluationSample(
        sample_id="eval-sum-05",
        prompt="Write a concise briefing summarizing the advantages and limitations of renewable solar and wind energy storage.",
        category="summarization",
        expected_tier="MEDIUM",
        notes="Balanced multi-factor topic summary.",
    ),
    EvaluationSample(
        sample_id="eval-sum-06",
        prompt="Summarize the lifecycle of a Kubernetes Pod from Pending to Succeeded or Failed, noting key probe stages.",
        category="summarization",
        expected_tier="MEDIUM",
        notes="Technical workflow summary.",
    ),
    # ------------------------------------------------------------------ #
    # 4. Reasoning (3 -> MEDIUM, 3 -> COMPLEX)                           #
    # ------------------------------------------------------------------ #
    EvaluationSample(
        sample_id="eval-rsn-01",
        prompt="A store sells notebooks for $4 each and pens for $1.50 each. If Maya spends exactly $25 and buys at least 3 notebooks and at least 2 pens, list all valid combinations.",
        category="reasoning",
        expected_tier="MEDIUM",
        notes="Constrained integer linear equation reasoning.",
    ),
    EvaluationSample(
        sample_id="eval-rsn-02",
        prompt="Explain why hash tables achieve O(1) expected lookup time and describe two scenarios where performance degrades to O(n).",
        category="reasoning",
        expected_tier="MEDIUM",
        notes="Algorithmic complexity reasoning.",
    ),
    EvaluationSample(
        sample_id="eval-rsn-03",
        prompt="Three servers report timestamps out of sync due to clock drift. Explain why relying on wall-clock timestamps alone causes lost updates in last-write-wins storage.",
        category="reasoning",
        expected_tier="MEDIUM",
        notes="Distributed systems causal reasoning.",
    ),
    EvaluationSample(
        sample_id="eval-rsn-04",
        prompt="Prove by mathematical induction that for every positive integer n, the sum of the first n odd integers equals n squared, and rigorously analyze why the base case and inductive step are both necessary.",
        category="reasoning",
        expected_tier="COMPLEX",
        notes="Formal mathematical induction proof.",
    ),
    EvaluationSample(
        sample_id="eval-rsn-05",
        prompt="Formally prove why two-phase commit (2PC) is a blocking protocol under coordinator failure, and analyze how three-phase commit (3PC) resolves blocking only under synchronous network assumptions.",
        category="reasoning",
        expected_tier="COMPLEX",
        notes="Formal distributed consensus safety/liveness proof.",
    ),
    EvaluationSample(
        sample_id="eval-rsn-06",
        prompt="Derive the Bayes-optimal decision boundary for a two-class Gaussian generative classifier with unequal covariance matrices, proving why the boundary is quadratic rather than linear.",
        category="reasoning",
        expected_tier="COMPLEX",
        notes="Statistical decision theory derivation.",
    ),
    # ------------------------------------------------------------------ #
    # 5. Coding (3 -> MEDIUM, 3 -> COMPLEX)                              #
    # ------------------------------------------------------------------ #
    EvaluationSample(
        sample_id="eval-code-01",
        prompt="Write a Python function that merges two sorted lists into a single sorted list without using built-in sort().",
        category="coding",
        expected_tier="MEDIUM",
        notes="Standard two-pointer coding task.",
    ),
    EvaluationSample(
        sample_id="eval-code-02",
        prompt="Write a SQL query using a window function to compute a 7-day rolling average of daily revenue per region.",
        category="coding",
        expected_tier="MEDIUM",
        notes="Analytical SQL window function query.",
    ),
    EvaluationSample(
        sample_id="eval-code-03",
        prompt="Implement an LRU cache class in Python with O(1) get and put operations using OrderedDict or a doubly linked list.",
        category="coding",
        expected_tier="MEDIUM",
        notes="Classic data structure implementation.",
    ),
    EvaluationSample(
        sample_id="eval-code-04",
        prompt="Implement a thread-safe token-bucket rate limiter in Python supporting burst capacity, monotonic clock refill, per-key eviction, and write unit tests verifying concurrency invariants.",
        category="coding",
        expected_tier="COMPLEX",
        notes="Concurrent rate-limiter implementation with tests.",
    ),
    EvaluationSample(
        sample_id="eval-code-05",
        prompt="Write an asynchronous DAG task scheduler in Python with asyncio that detects cycles via topological sort, limits concurrent workers via a semaphore, and propagates upstream cancellation on failure.",
        category="coding",
        expected_tier="COMPLEX",
        notes="Async concurrent DAG execution engine.",
    ),
    EvaluationSample(
        sample_id="eval-code-06",
        prompt="Inspect this C buffer parser for security vulnerabilities, identify integer wraparound and out-of-bounds read defects, and provide a hardened refactored version:\n```c\nint parse_packet(const uint8_t *buf, size_t len) {\n  uint16_t payload_len = *(uint16_t *)buf;\n  if (payload_len + 2 > len) return -1;\n  return buf[payload_len + 1];\n}\n```",
        category="coding",
        expected_tier="COMPLEX",
        notes="Low-level memory safety audit and refactor.",
    ),
    # ------------------------------------------------------------------ #
    # 6. Complex Analytical (6 -> COMPLEX)                               #
    # ------------------------------------------------------------------ #
    EvaluationSample(
        sample_id="eval-ana-01",
        prompt="Design a multi-region active-active payment ledger architecture using idempotency keys, outbox pattern, deterministic conflict resolution, and analyze failure modes during cross-region network partitions.",
        category="complex_analytical",
        expected_tier="COMPLEX",
        notes="High-stakes financial distributed architecture.",
    ),
    EvaluationSample(
        sample_id="eval-ana-02",
        prompt="Analyze the end-to-end memory bandwidth, KV-cache sizing, continuous batching, and speculative decoding trade-offs when serving a 70B parameter transformer model at 500 concurrent streams.",
        category="complex_analytical",
        expected_tier="COMPLEX",
        notes="Deep LLM inference systems analysis.",
    ),
    EvaluationSample(
        sample_id="eval-ana-03",
        prompt="Evaluate zero-trust service mesh mTLS rotation, SPIFFE identity attestation, and lateral-movement blast radius mitigation for a multi-tenant Kubernetes cluster running untrusted workloads.",
        category="complex_analytical",
        expected_tier="COMPLEX",
        notes="Multi-layer cloud security architecture evaluation.",
    ),
    EvaluationSample(
        sample_id="eval-ana-04",
        prompt="Design a real-time fraud feature store unifying Apache Flink streaming aggregations with low-latency Redis online serving and point-in-time consistent offline training joins without training-serving skew.",
        category="complex_analytical",
        expected_tier="COMPLEX",
        notes="Streaming ML systems architecture.",
    ),
    EvaluationSample(
        sample_id="eval-ana-05",
        prompt="Analyze LSM-tree write amplification vs B+Tree read amplification under skewed Zipfian update workloads, including compaction strategies (leveled vs tiered) and Bloom filter sizing math.",
        category="complex_analytical",
        expected_tier="COMPLEX",
        notes="Storage engine internals trade-off analysis.",
    ),
    EvaluationSample(
        sample_id="eval-ana-06",
        prompt="Synthesize a zero-downtime blue-green schema migration and dual-write verification protocol for splitting a 4 TB sharded PostgreSQL orders table by tenant region with strict referential integrity guarantees.",
        category="complex_analytical",
        expected_tier="COMPLEX",
        notes="Large-scale database sharding migration architecture.",
    ),
)


def _normalize_text(text: str) -> str:
    """Normalize whitespace and casing for overlap checks."""
    return re.sub(r"\s+", " ", text.strip().lower())


def verify_no_training_overlap(
    eval_samples: list[EvaluationSample] | tuple[EvaluationSample, ...],
) -> tuple[bool, list[str]]:
    """Verify zero normalized prompt overlap against training PROMPT_DATASET."""
    from scripts.train_classifiers import PROMPT_DATASET

    train_normalized = {_normalize_text(prompt) for prompt, _ in PROMPT_DATASET}
    overlaps = [
        s.sample_id for s in eval_samples if _normalize_text(s.prompt) in train_normalized
    ]
    return len(overlaps) == 0, overlaps


def get_evaluation_dataset(*, shuffle: bool = False, seed: int = EVALUATION_SEED) -> list[EvaluationSample]:
    """Return the independent Phase 7 evaluation dataset."""
    samples = list(_RAW_EVALUATION_SAMPLES)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(samples)
    return samples


def _build_dataset_metadata() -> dict[str, Any]:
    samples = _RAW_EVALUATION_SAMPLES
    by_category: dict[str, int] = {}
    by_tier: dict[str, int] = {"SIMPLE": 0, "MEDIUM": 0, "COMPLEX": 0}
    for s in samples:
        by_category[s.category] = by_category.get(s.category, 0) + 1
        by_tier[s.expected_tier] = by_tier.get(s.expected_tier, 0) + 1

    return {
        "name": "phase_7_independent_evaluation_dataset",
        "version": "1.0.0",
        "origin": "Constructed independently for Phase 7 evaluation; disjoint from 57 training samples.",
        "seed": EVALUATION_SEED,
        "total_samples": len(samples),
        "category_counts": by_category,
        "tier_counts": by_tier,
        "label_source": "synthetic_phase7",
        "human_verified": False,
        "disclaimer": (
            "Labels in this dataset are synthetic Phase 7 evaluation annotations "
            "and have not been independently human-verified."
        ),
    }


DATASET_METADATA: dict[str, Any] = _build_dataset_metadata()
