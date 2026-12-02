"""
Feature extraction pipeline for ML-based intelligent routing — Phase 6.

Defines the text signal extractor and preprocessing utilities used for training
and online inference.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

REASONING_KEYWORDS: list[str] = [
    r"\banalyze\b", r"\banalysis\b", r"\bprove\b", r"\bproof\b", r"\bverify\b",
    r"\bevaluate\b", r"\bcompare\b", r"\bcontrast\b", r"\bsynthesize\b",
    r"\barchitecture\b", r"\bdesign\b", r"\bstep-by-step\b", r"\balgorithm\b",
    r"\bconcurrency\b", r"\bdistributed\b", r"\boptimization\b", r"\btradeoff\b",
    r"\btrade-off\b", r"\binvariant\b", r"\brefactor\b", r"\bbenchmark\b",
    r"\bcomplexity\b", r"\bscalability\b", r"\bsecurity\b", r"\bvulnerability\b",
]

SIMPLE_KEYWORDS: list[str] = [
    r"\bwhat is\b", r"\bwho is\b", r"\bwhen was\b", r"\bwhere is\b",
    r"\bdefine\b", r"\bdefinition\b", r"\btranslate\b", r"\bsummary\b",
    r"\bbriefly\b", r"\bsimply\b", r"\bquick\b", r"\bjoke\b", r"\bhello\b",
    r"\bhi\b", r"\bspell\b", r"\bmeaning of\b", r"\blist the\b",
]

CODE_PATTERNS: list[str] = [
    r"```", r"def\s+\w+\(", r"class\s+\w+", r"import\s+\w+",
    r"from\s+\w+\s+import", r"function\s+\w+\(", r"=>", r"\{[\s\S]*\}",
]


class PromptSignalExtractor(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Extracts numerical complexity, structural, and stylistic signals from raw prompt text."""

    def fit(self, X: Any, y: Any = None) -> PromptSignalExtractor:  # noqa: ARG002
        return self

    def transform(self, X: list[str]) -> np.ndarray:
        features = []
        for text in X:
            t = text.strip()
            words = t.split()
            word_count = len(words)
            char_count = len(t)
            avg_word_len = char_count / word_count if word_count > 0 else 0.0
            line_count = t.count("\n") + 1
            question_count = t.count("?")

            # Reasoning signals
            reasoning_hits = sum(1 for p in REASONING_KEYWORDS if re.search(p, t, re.IGNORECASE))
            # Simple signals
            simple_hits = sum(1 for p in SIMPLE_KEYWORDS if re.search(p, t, re.IGNORECASE))
            # Code / Syntax signals
            code_hits = sum(1 for p in CODE_PATTERNS if re.search(p, t))
            has_code_block = 1.0 if "```" in t else 0.0
            has_json = 1.0 if ("{" in t and "}" in t and ":" in t) else 0.0
            has_list = 1.0 if re.search(r"^\s*[-*•\d+\.]\s+", t, re.MULTILINE) else 0.0

            # Technical symbol density
            symbol_count = sum(t.count(ch) for ch in "{}[]()<>=|&%$#@~`\\")
            symbol_density = symbol_count / char_count if char_count > 0 else 0.0

            features.append([
                float(char_count),
                float(word_count),
                float(avg_word_len),
                float(line_count),
                float(question_count),
                float(reasoning_hits),
                float(simple_hits),
                float(code_hits),
                has_code_block,
                has_json,
                has_list,
                float(symbol_count),
                float(symbol_density),
            ])
        return np.array(features, dtype=np.float32)
