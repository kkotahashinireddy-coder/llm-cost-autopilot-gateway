"""
Prompt Complexity Analyzer module.

Provides lightweight, deterministic, zero-AI analysis of prompts to classify
their expected workload complexity into SIMPLE, MEDIUM, or COMPLEX.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ComplexityLevel(str, Enum):
    """Enumeration of prompt complexity tiers."""

    SIMPLE = "SIMPLE"
    MEDIUM = "MEDIUM"
    COMPLEX = "COMPLEX"


@dataclass(frozen=True)
class AnalysisResult:
    """Structured result of prompt complexity analysis."""

    level: ComplexityLevel
    score: float  # Normalized score between 0.0 and 1.0
    reasons: list[str] = field(default_factory=list)
    word_count: int = 0
    char_count: int = 0
    signals: dict[str, Any] = field(default_factory=dict)


class PromptAnalyzer:
    """Deterministic, rule-based prompt complexity analyzer.

    Evaluates measurable signals:
    - Text length (character and word counts)
    - Instruction and question density
    - High-complexity keywords (coding, debugging, proofs, architecture, multi-step)
    - Structural patterns (code blocks, numbered/bulleted step lists)
    - Simplicity constraints (e.g., "in one sentence", "yes or no", "briefly")
    """

    # Indicators that raise complexity
    _COMPLEX_KEYWORDS: tuple[str, ...] = (
        "analyze",
        "analysis",
        "debug",
        "refactor",
        "implement",
        "algorithm",
        "architecture",
        "optimize",
        "optimization",
        "benchmark",
        "step-by-step",
        "step by step",
        "in-depth",
        "in depth",
        "comprehensive",
        "exhaustive",
        "mathematical proof",
        "derivation",
        "stack trace",
        "backtrace",
        "dockerfile",
        "kubernetes",
        "concurrency",
        "multithreading",
        "vulnerability",
        "security audit",
    )

    # Moderate indicators (moderate reasoning or synthesis)
    _MEDIUM_KEYWORDS: tuple[str, ...] = (
        "compare",
        "contrast",
        "difference between",
        "explain why",
        "explain how",
        "summarize",
        "summarise",
        "pros and cons",
        "advantages and disadvantages",
        "overview",
        "evaluate",
        "critique",
        "translate",
        "rewrite",
    )

    # Simplicity markers (explicitly asking for brief / direct answers)
    _SIMPLICITY_MODIFIERS: tuple[str, ...] = (
        "in one word",
        "in a single word",
        "in one sentence",
        "in a single sentence",
        "simple sentence",
        "yes or no",
        "true or false",
        "briefly",
        "short answer",
        "quick answer",
        "just the answer",
    )

    # Regex patterns
    _CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
    _INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
    _NUMBERED_LIST_RE = re.compile(r"^\s*\d+[\.\)]\s+", re.MULTILINE)
    _BULLET_LIST_RE = re.compile(r"^\s*[\-\*\+]\s+", re.MULTILINE)
    _QUESTION_RE = re.compile(r"\?")

    # Threshold scores
    MEDIUM_THRESHOLD: float = 0.35
    COMPLEX_THRESHOLD: float = 0.65

    @classmethod
    def analyze(cls, prompt: str) -> AnalysisResult:
        """Analyze a prompt text and return its structured complexity rating."""
        if not prompt or not prompt.strip():
            return AnalysisResult(
                level=ComplexityLevel.SIMPLE,
                score=0.0,
                reasons=["Empty or whitespace prompt."],
                word_count=0,
                char_count=0,
                signals={"empty": True},
            )

        cleaned = prompt.strip()
        lower = cleaned.lower()
        words = cleaned.split()
        word_count = len(words)
        char_count = len(cleaned)

        score_components: list[float] = []
        reasons: list[str] = []
        signals: dict[str, Any] = {}

        # ------------------------------------------------------------------ #
        # 1. Structural signals (code blocks, lists, multiple questions)      #
        # ------------------------------------------------------------------ #
        code_blocks = cls._CODE_BLOCK_RE.findall(cleaned)
        if code_blocks:
            score_components.append(0.40)
            reasons.append(f"Contains {len(code_blocks)} code block(s).")
            signals["code_blocks"] = len(code_blocks)

        inline_code = cls._INLINE_CODE_RE.findall(cleaned)
        if inline_code and not code_blocks:
            score_components.append(0.15)
            reasons.append(f"Contains {len(inline_code)} inline code snippet(s).")
            signals["inline_code"] = len(inline_code)

        numbered_steps = cls._NUMBERED_LIST_RE.findall(cleaned)
        if len(numbered_steps) >= 3:
            score_components.append(0.25)
            reasons.append(f"Contains multi-step numbered instructions ({len(numbered_steps)} steps).")
            signals["numbered_steps"] = len(numbered_steps)
        elif len(numbered_steps) >= 1:
            score_components.append(0.10)
            signals["numbered_steps"] = len(numbered_steps)

        bullets = cls._BULLET_LIST_RE.findall(cleaned)
        if len(bullets) >= 3:
            score_components.append(0.20)
            reasons.append(f"Contains itemized list ({len(bullets)} items).")
            signals["bullet_items"] = len(bullets)

        questions = cls._QUESTION_RE.findall(cleaned)
        if len(questions) >= 3:
            score_components.append(0.20)
            reasons.append(f"Contains multiple questions ({len(questions)} detected).")
            signals["question_count"] = len(questions)
        elif len(questions) >= 1:
            signals["question_count"] = len(questions)

        # ------------------------------------------------------------------ #
        # 2. Keyword density (complex vs medium)                             #
        # ------------------------------------------------------------------ #
        matched_complex = [kw for kw in cls._COMPLEX_KEYWORDS if kw in lower]
        if matched_complex:
            # Score scaling with number of distinct complex keywords
            kw_boost = min(0.60, 0.40 + 0.10 * (len(matched_complex) - 1))
            score_components.append(kw_boost)
            reasons.append(f"Detected complex task keywords: {', '.join(matched_complex)}.")
            signals["complex_keywords"] = matched_complex

        matched_medium = [kw for kw in cls._MEDIUM_KEYWORDS if kw in lower]
        if matched_medium and not matched_complex:
            kw_boost = min(0.48, 0.36 + 0.08 * (len(matched_medium) - 1))
            score_components.append(kw_boost)
            reasons.append(f"Detected analytical/explanation keywords: {', '.join(matched_medium)}.")
            signals["medium_keywords"] = matched_medium

        # ------------------------------------------------------------------ #
        # 3. Text length & density                                            #
        # ------------------------------------------------------------------ #
        if word_count > 200:
            score_components.append(0.40)
            reasons.append(f"Long prompt length ({word_count} words).")
            signals["length_tier"] = "very_long"
        elif word_count > 100:
            score_components.append(0.25)
            reasons.append(f"Substantial prompt length ({word_count} words).")
            signals["length_tier"] = "long"
        elif word_count > 40:
            score_components.append(0.15)
            signals["length_tier"] = "medium"
        elif word_count <= 15:
            signals["length_tier"] = "short"

        # ------------------------------------------------------------------ #
        # 4. Simplicity constraints (downward adjustment)                    #
        # ------------------------------------------------------------------ #
        matched_simple = [m for m in cls._SIMPLICITY_MODIFIERS if m in lower]
        simplicity_discount = 0.0
        if matched_simple:
            simplicity_discount = 0.25
            reasons.append(f"Explicit brief/simple constraint requested: {', '.join(matched_simple)}.")
            signals["simplicity_modifiers"] = matched_simple

        # ------------------------------------------------------------------ #
        # 5. Composite score calculation                                      #
        # ------------------------------------------------------------------ #
        if score_components:
            raw_score = sum(score_components) - simplicity_discount
            # Clamp between 0.05 and 1.0
            final_score = round(max(0.05, min(1.0, raw_score)), 3)
        else:
            # Baseline for very short/unadorned prompts (e.g. "What is 2+2?")
            if word_count <= 25 and not questions:
                final_score = 0.10
                reasons.append("Brief direct statement/input.")
            elif word_count <= 25 and len(questions) == 1:
                final_score = 0.15
                reasons.append("Single straightforward question.")
            else:
                final_score = 0.25
                reasons.append("Standard conversational length without complex indicators.")

        # Determine level based on thresholds
        if final_score >= cls.COMPLEX_THRESHOLD:
            level = ComplexityLevel.COMPLEX
        elif final_score >= cls.MEDIUM_THRESHOLD:
            level = ComplexityLevel.MEDIUM
        else:
            level = ComplexityLevel.SIMPLE

        return AnalysisResult(
            level=level,
            score=final_score,
            reasons=reasons,
            word_count=word_count,
            char_count=char_count,
            signals=signals,
        )
