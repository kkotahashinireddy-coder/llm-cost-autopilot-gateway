"""
Phase 6/7 Classifier Training Script for LLM Cost Autopilot Gateway.

Trains, evaluates (with leakage-free cross-validation), and serialises three
ML prompt-routing classifiers:
1. Multinomial Logistic Regression (L2 regularised)
2. Random Forest Classifier
3. Gradient Boosting Classifier

Phase 7 Fix (Part A):
- Feature extraction (TfidfVectorizer + PromptSignalExtractor + StandardScaler)
  is placed INSIDE the scikit-learn Pipeline during StratifiedKFold cross-validation
  so that vocabulary, IDF weights, and scaling statistics are fit exclusively on
  each training fold and never leak validation fold information.
- Reports accuracy, macro precision, macro recall, macro F1-score, and 3x3
  confusion matrix from out-of-fold validation predictions.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from app.routing.ml_features import PromptSignalExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Output artifacts directory
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CLASSES: list[str] = ["SIMPLE", "MEDIUM", "COMPLEX"]

# --------------------------------------------------------------------------- #
# Labeled Training Dataset (57 curated prompts)                               #
# --------------------------------------------------------------------------- #

PROMPT_DATASET: list[tuple[str, str]] = [
    # --- SIMPLE (Trivial, single-fact, greetings, quick lookups) ---
    ("Hello, how are you today?", "SIMPLE"),
    ("Hi there! Good morning.", "SIMPLE"),
    ("What is the capital of France?", "SIMPLE"),
    ("What is the capital of Japan?", "SIMPLE"),
    ("Who wrote Hamlet?", "SIMPLE"),
    ("When did World War II end?", "SIMPLE"),
    ("Define photosynthesis in one sentence.", "SIMPLE"),
    ("Define mitochondria briefly.", "SIMPLE"),
    ("What does API stand for?", "SIMPLE"),
    ("Translate 'thank you very much' to French.", "SIMPLE"),
    ("Translate 'good evening' to German.", "SIMPLE"),
    ("How many continents are there on Earth?", "SIMPLE"),
    ("What is the boiling point of water in Celsius?", "SIMPLE"),
    ("Tell me a quick one-line programmer joke.", "SIMPLE"),
    ("Give me a synonym for the word 'ubiquitous'.", "SIMPLE"),
    ("What is 15 multiplied by 8?", "SIMPLE"),
    ("List 3 fruits that are red.", "SIMPLE"),
    ("What is the speed of light in vacuum?", "SIMPLE"),
    ("Who painted the Mona Lisa?", "SIMPLE"),
    ("What is the chemical symbol for gold?", "SIMPLE"),
    ("Spell the word 'accommodate'.", "SIMPLE"),
    ("What is the currency of the United Kingdom?", "SIMPLE"),
    ("Briefly state Newton's first law of motion.", "SIMPLE"),
    ("How many meters are in a kilometer?", "SIMPLE"),
    ("Name the tallest mountain in the world.", "SIMPLE"),

    # --- MEDIUM (Multi-step explanation, summarisation, basic code, comparisons) ---
    ("Summarize the main themes of George Orwell's 1984 in three bullet points.", "MEDIUM"),
    ("Explain the difference between synchronous and asynchronous programming in Python with a quick example.", "MEDIUM"),
    ("Write a Python function to check whether a string is a palindrome.", "MEDIUM"),
    ("Compare SQL databases with NoSQL databases, highlighting pros and cons of each.", "MEDIUM"),
    ("Calculate the monthly payment for a $200,000 mortgage at 4.5% interest over 30 years.", "MEDIUM"),
    ("Explain how HTTPS encrypts traffic between a client and a web server.", "MEDIUM"),
    ("Draft a polite professional email asking for an extension on a project deadline.", "MEDIUM"),
    ("Write a JavaScript function that debounces user input on a search input box.", "MEDIUM"),
    ("Compare Docker containers to Virtual Machines in terms of overhead and resource isolation.", "MEDIUM"),
    ("Explain the concept of overfitting in machine learning and three common methods to mitigate it.", "MEDIUM"),
    ("Write a SQL query to find employees whose salary is above the average salary of their department.", "MEDIUM"),
    ("Describe the steps involved in the human digestive system from ingestion to absorption.", "MEDIUM"),
    ("What are Python decorators and how do you write a timing decorator to measure execution time?", "MEDIUM"),
    ("Explain the difference between process and thread in modern operating systems.", "MEDIUM"),
    ("Write a bash script that finds all .log files in a folder older than 30 days and compresses them.", "MEDIUM"),
    ("Explain what CORS is and why browsers enforce the Same-Origin Policy.", "MEDIUM"),
    ("Compare TCP and UDP protocols, discussing when to use each.", "MEDIUM"),
    ("Explain the difference between Git merge and Git rebase, including recommended best practices.", "MEDIUM"),
    ("Write a regex pattern to validate standard international phone numbers and explain each token.", "MEDIUM"),
    ("Outline a 4-week training plan for someone preparing to run their first 10k race.", "MEDIUM"),

    # --- COMPLEX (Deep architecture, advanced algorithms, formal proofs, intricate code) ---
    ("Design a distributed, highly available event-driven architecture using Apache Kafka and CQRS. "
     "Detail partitioning strategies, consumer group rebalancing, idempotent message handling, "
     "and disaster recovery across multi-region cloud deployments.", "COMPLEX"),
    ("Write a complete, thread-safe asynchronous connection pool in Python using asyncio, "
     "including connection health checks, exponential backoff with jitter on reconnect, "
     "and leak detection with weak references.", "COMPLEX"),
    ("Provide a formal mathematical proof showing that the square root of 2 is irrational, "
     "and then prove that the set of all irrational numbers is uncountable using Cantor's diagonal argument.", "COMPLEX"),
    ("Perform a deep security vulnerability analysis of this smart contract snippet. "
     "Identify reentrancy attack vectors, front-running vulnerabilities, integer overflow risks, "
     "and propose a refactored implementation following Checks-Effects-Interactions pattern:\n"
     "```solidity\nfunction withdraw(uint amount) public {\n  require(balances[msg.sender] >= amount);\n"
     "  (bool success, ) = msg.sender.call{value: amount}('');\n  require(success);\n  balances[msg.sender] -= amount;\n}\n```", "COMPLEX"),
    ("Analyze the trade-offs between Paxos, Raft, and Byzantine Fault Tolerant consensus algorithms. "
     "Compare quorum intersection, leader election under network partitions, message complexity, "
     "and formally analyze their behavior during split-brain scenarios.", "COMPLEX"),
    ("Implement a lock-free concurrent SkipList in C++ or Python with hazard pointers for memory reclamation. "
     "Analyze its time complexity for search, insertion, and deletion under high contention.", "COMPLEX"),
    ("Design an enterprise-scale multi-tenant vector database retrieval pipeline. "
     "Address hybrid BM25 + dense embedding re-ranking, HNSW graph index partitioning, "
     "metadata pre-filtering, and latency optimization for sub-20ms P99 responses at 100k QPS.", "COMPLEX"),
    ("Synthesize an end-to-end strategy for migrating a monolithic legacy banking database "
     "to a distributed Spanner cluster with zero downtime. Formulate change-data-capture pipelines, "
     "dual-write reconciliation, rollback mechanisms, and schema synchronization invariants.", "COMPLEX"),
    ("Analyze the AST and write an optimizing bytecode compiler pass in Python that performs "
     "constant folding, dead code elimination, and loop-invariant code motion across nested abstract syntax trees.", "COMPLEX"),
    ("Derive the backpropagation gradient equations for a multi-head scaled dot-product self-attention layer "
     "with respect to Query, Key, and Value projection weight matrices, showing all tensor dimensions.", "COMPLEX"),
    ("Refactor this multithreaded asynchronous distributed rate limiter. Prove mathematically that "
     "sliding window log counter guarantees strict global fairness without clock skew race conditions.", "COMPLEX"),
    ("Design a micro-kernel operating system IPC subsystem using zero-copy shared memory rings and futex primitives. "
     "Analyze cache coherence invalidation overhead and NUMA node locality affinity.", "COMPLEX"),
]


def build_feature_union() -> FeatureUnion:
    """Create a fresh, unfitted feature preprocessing pipeline."""
    return FeatureUnion([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=300, lowercase=True)),
        ("signals", Pipeline([
            ("extractor", PromptSignalExtractor()),
            ("scaler", StandardScaler()),
        ])),
    ])


def build_classifier_specs() -> dict[str, Any]:
    """Return fresh, unfitted estimator specifications for the three classifiers."""
    return {
        "logistic_regression": LogisticRegression(
            C=1.5,
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=2,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            random_state=42,
        ),
    }


def evaluate_cv_leakage_free(
    prompts: list[str],
    y: np.ndarray,
    estimator: Any,
    n_splits: int = 4,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate a classifier using leakage-free StratifiedKFold cross-validation.

    Each fold constructs and fits its own sklearn Pipeline containing both the
    FeatureUnion (TF-IDF + PromptSignalExtractor + StandardScaler) and the
    classifier solely on the fold's training split.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_accuracies: list[float] = []
    fold_f1s: list[float] = []
    fold_latencies_ms: list[float] = []
    oof_true: list[int] = []
    oof_pred: list[int] = []

    for train_idx, test_idx in skf.split(prompts, y):
        X_tr_text = [prompts[int(i)] for i in train_idx]
        X_te_text = [prompts[int(i)] for i in test_idx]
        y_tr = y[train_idx]
        y_te = y[test_idx]

        fold_pipeline = Pipeline([
            ("features", build_feature_union()),
            ("clf", clone(estimator)),
        ])
        fold_pipeline.fit(X_tr_text, y_tr)

        t0 = time.perf_counter()
        preds = fold_pipeline.predict(X_te_text)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(test_idx)

        fold_accuracies.append(float(accuracy_score(y_te, preds)))
        fold_f1s.append(float(f1_score(y_te, preds, average="macro", zero_division=0)))
        fold_latencies_ms.append(float(elapsed_ms))
        oof_true.extend(int(v) for v in y_te)
        oof_pred.extend(int(v) for v in preds)

    oof_accuracy = float(accuracy_score(oof_true, oof_pred))
    oof_precision = float(precision_score(oof_true, oof_pred, average="macro", zero_division=0))
    oof_recall = float(recall_score(oof_true, oof_pred, average="macro", zero_division=0))
    oof_f1 = float(f1_score(oof_true, oof_pred, average="macro", zero_division=0))
    cm = confusion_matrix(oof_true, oof_pred, labels=[0, 1, 2]).tolist()

    return {
        "cv_accuracy": round(float(np.mean(fold_accuracies)), 4),
        "cv_oof_accuracy": round(oof_accuracy, 4),
        "cv_precision_macro": round(oof_precision, 4),
        "cv_recall_macro": round(oof_recall, 4),
        "macro_f1": round(float(np.mean(fold_f1s)), 4),
        "cv_oof_f1_macro": round(oof_f1, 4),
        "cv_confusion_matrix": cm,
        "avg_inference_latency_ms": round(float(np.mean(fold_latencies_ms)), 3),
        "n_splits": n_splits,
    }


def train_and_evaluate_models(output_dir: Path | None = None) -> dict[str, Any]:
    """Train, validate without leakage, and save the 3 classifiers and preprocessing pipeline."""
    target_dir = output_dir or MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    prompts = [item[0] for item in PROMPT_DATASET]
    labels = [item[1] for item in PROMPT_DATASET]

    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y = np.array([label_to_idx[lbl] for lbl in labels])

    classifiers = build_classifier_specs()
    benchmark_results: dict[str, Any] = {}

    # 1. Leakage-free 4-fold StratifiedKFold CV (Pipeline fit per fold)
    logger.info("Running leakage-free 4-fold StratifiedKFold CV on %d prompts...", len(prompts))
    for name, clf in classifiers.items():
        logger.info("Cross-validating classifier: %s...", name)
        cv_metrics = evaluate_cv_leakage_free(prompts, y, clf, n_splits=4, random_state=42)

        logger.info(
            "[%s] CV Mean Acc: %.4f (OOF Acc: %.4f) | Macro Prec: %.4f | Macro Rec: %.4f | "
            "Macro F1: %.4f | Fold Pipeline Latency/sample: %.3f ms",
            name,
            cv_metrics["cv_accuracy"],
            cv_metrics["cv_oof_accuracy"],
            cv_metrics["cv_precision_macro"],
            cv_metrics["cv_recall_macro"],
            cv_metrics["macro_f1"],
            cv_metrics["avg_inference_latency_ms"],
        )
        logger.info("[%s] CV Confusion Matrix (rows=true, cols=pred %s): %s", name, CLASSES, cv_metrics["cv_confusion_matrix"])
        benchmark_results[name] = cv_metrics

    # 2. Fit final production FeatureUnion & classifiers on full 57-sample training set
    feature_union = build_feature_union()
    logger.info("Fitting final production feature preprocessing pipeline on %d samples...", len(prompts))
    X_features = feature_union.fit_transform(prompts)
    logger.info("Extracted final feature matrix shape: %s", X_features.shape)

    pipeline_artifact = target_dir / "feature_pipeline.joblib"
    joblib.dump(feature_union, pipeline_artifact)
    logger.info("Saved feature preprocessing pipeline to %s", pipeline_artifact)

    final_classifiers = build_classifier_specs()
    for name, clf in final_classifiers.items():
        t_train_start = time.perf_counter()
        clf.fit(X_features, y)
        train_time_ms = (time.perf_counter() - t_train_start) * 1000.0

        artifact_path = target_dir / f"{name}.joblib"
        joblib.dump(clf, artifact_path)
        artifact_size_bytes = artifact_path.stat().st_size

        cv_m = benchmark_results[name]
        benchmark_results[name] = {
            "name": name,
            "algorithm": type(clf).__name__,
            "artifact_path": str(artifact_path),
            "artifact_size_bytes": artifact_size_bytes,
            "cv_accuracy": cv_m["cv_accuracy"],
            "cv_oof_accuracy": cv_m["cv_oof_accuracy"],
            "cv_precision_macro": cv_m["cv_precision_macro"],
            "cv_recall_macro": cv_m["cv_recall_macro"],
            "macro_f1": cv_m["macro_f1"],
            "cv_oof_f1_macro": cv_m["cv_oof_f1_macro"],
            "cv_confusion_matrix": cv_m["cv_confusion_matrix"],
            "avg_inference_latency_ms": cv_m["avg_inference_latency_ms"],
            "training_time_ms": round(train_time_ms, 2),
            "classes": CLASSES,
        }

    # 3. Determine recommended default classifier from leakage-free CV metrics
    best_overall = max(
        benchmark_results.keys(),
        key=lambda k: (
            benchmark_results[k]["cv_accuracy"],
            benchmark_results[k]["macro_f1"],
            -benchmark_results[k]["avg_inference_latency_ms"],
        ),
    )

    metadata: dict[str, Any] = {
        "version": "2.0.0",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "classes": CLASSES,
        "training_samples": len(prompts),
        "cv_methodology": "leakage_free_pipeline_stratified_4fold",
        "leakage_free_cv": True,
        "default_classifier": best_overall,
        "feature_pipeline_path": str(pipeline_artifact),
        "feature_count": int(X_features.shape[1]),
        "classifiers": benchmark_results,
        "routing_mapping": {
            "SIMPLE": {"provider": "gemini", "model": "gemini-3.5-flash"},
            "MEDIUM": {"provider": "openai", "model": "gpt-4o-mini"},
            "COMPLEX": {"provider": "openai", "model": "gpt-4o"},
        },
    }

    metadata_path = target_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved leakage-free CV metadata and artifacts to %s", metadata_path)
    return metadata


if __name__ == "__main__":
    train_and_evaluate_models()
