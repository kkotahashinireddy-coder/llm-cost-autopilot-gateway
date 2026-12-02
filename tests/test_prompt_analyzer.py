"""
Tests for the Prompt Complexity Analyzer (Phase 3 — Step 1).

Covers:
  - Unit tests for PromptAnalyzer with diverse prompt archetypes
  - Simple, medium, and complex prompt classifications
  - Empty, whitespace, and edge-case inputs
  - HTTP endpoint tests for POST /routing/analyze
"""
from __future__ import annotations

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.main import app
from app.routing.analyzer import ComplexityLevel, PromptAnalyzer


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return a TestClient bound to the application."""
    return TestClient(app, raise_server_exceptions=True)


# --------------------------------------------------------------------------- #
# Unit Tests: PromptAnalyzer                                                 #
# --------------------------------------------------------------------------- #
class TestPromptAnalyzerUnit:
    """Unit tests for PromptAnalyzer logic."""

    def test_empty_string_is_simple(self) -> None:
        """An empty string should return SIMPLE with score 0.0."""
        result = PromptAnalyzer.analyze("")
        assert result.level == ComplexityLevel.SIMPLE
        assert result.score == 0.0
        assert result.word_count == 0
        assert result.char_count == 0
        assert any("Empty" in r for r in result.reasons)

    def test_whitespace_string_is_simple(self) -> None:
        """A string containing only whitespace should return SIMPLE with score 0.0."""
        result = PromptAnalyzer.analyze("   \n\t  ")
        assert result.level == ComplexityLevel.SIMPLE
        assert result.score == 0.0

    def test_short_factual_question_is_simple(self) -> None:
        """Short, direct questions without complexity signals should classify as SIMPLE."""
        result = PromptAnalyzer.analyze("What is the capital of France?")
        assert result.level == ComplexityLevel.SIMPLE
        assert result.score < PromptAnalyzer.MEDIUM_THRESHOLD
        assert result.word_count == 6

    def test_math_basic_is_simple(self) -> None:
        """Basic arithmetic is classified as SIMPLE."""
        result = PromptAnalyzer.analyze("What is 2 + 2?")
        assert result.level == ComplexityLevel.SIMPLE
        assert result.score < PromptAnalyzer.MEDIUM_THRESHOLD

    def test_single_word_greeting_is_simple(self) -> None:
        """A simple greeting is classified as SIMPLE."""
        result = PromptAnalyzer.analyze("Hello there!")
        assert result.level == ComplexityLevel.SIMPLE

    def test_explicit_simple_sentence_constraint_is_simple(self) -> None:
        """Even with slightly longer text, an explicit 'in one sentence' constraint keeps it SIMPLE."""
        prompt = "Explain quantum entanglement in one simple sentence."
        result = PromptAnalyzer.analyze(prompt)
        assert result.level == ComplexityLevel.SIMPLE
        assert any("simple constraint" in r.lower() for r in result.reasons)

    def test_yes_no_constraint_is_simple(self) -> None:
        """Requests with 'yes or no' modifier lower complexity."""
        prompt = "Is Python an interpreted language? Answer yes or no."
        result = PromptAnalyzer.analyze(prompt)
        assert result.level == ComplexityLevel.SIMPLE
        assert "simplicity_modifiers" in result.signals

    def test_medium_comparison_prompt(self) -> None:
        """Prompt asking to compare two concepts with explanation keywords should be MEDIUM."""
        prompt = (
            "Compare and contrast SQL versus NoSQL databases. "
            "Explain how data consistency differs between ACID and BASE models."
        )
        result = PromptAnalyzer.analyze(prompt)
        assert result.level == ComplexityLevel.MEDIUM
        assert PromptAnalyzer.MEDIUM_THRESHOLD <= result.score < PromptAnalyzer.COMPLEX_THRESHOLD

    def test_medium_summary_prompt(self) -> None:
        """Prompt asking for a structured summary of advantages and disadvantages."""
        prompt = (
            "Summarize the pros and cons of adopting remote work for software engineering teams, "
            "highlighting communication challenges."
        )
        result = PromptAnalyzer.analyze(prompt)
        assert result.level == ComplexityLevel.MEDIUM

    def test_complex_code_block_debugging(self) -> None:
        """Prompt containing markdown code blocks and debugging keywords should be COMPLEX."""
        prompt = (
            "Debug the following Python code and fix the memory leak:\n"
            "```python\n"
            "class Node:\n"
            "    def __init__(self, val):\n"
            "        self.val = val\n"
            "        self.next = None\n"
            "```\n"
            "Please provide an optimized refactored version."
        )
        result = PromptAnalyzer.analyze(prompt)
        assert result.level == ComplexityLevel.COMPLEX
        assert result.score >= PromptAnalyzer.COMPLEX_THRESHOLD
        assert result.signals.get("code_blocks", 0) >= 1
        assert any("code block" in r.lower() for r in result.reasons)

    def test_complex_multi_step_architecture_task(self) -> None:
        """Multi-step numbered instructions with architecture keywords should be COMPLEX."""
        prompt = (
            "Design an event-driven architecture for a payment processing gateway:\n"
            "1. Implement idempotent transaction handling with distributed locking.\n"
            "2. Optimize throughput under high concurrency.\n"
            "3. Provide a step-by-step mitigation plan for network partition failures.\n"
            "4. Include database schema and security audit checklist."
        )
        result = PromptAnalyzer.analyze(prompt)
        assert result.level == ComplexityLevel.COMPLEX
        assert result.score >= PromptAnalyzer.COMPLEX_THRESHOLD
        assert result.signals.get("numbered_steps", 0) >= 3

    def test_complex_long_prompt(self) -> None:
        """Very long prompt (>300 words) with multiple instructions is COMPLEX."""
        long_body = "Analyze the requirements for system scalability. " * 35
        result = PromptAnalyzer.analyze(long_body)
        assert result.level == ComplexityLevel.COMPLEX
        assert result.word_count > 200
        assert any("length" in r.lower() for r in result.reasons)

    def test_case_insensitivity(self) -> None:
        """Keywords must be detected regardless of uppercase / lowercase."""
        prompt = "DEBUG this ALGORITHM and OPTIMIZE for SPEED."
        result = PromptAnalyzer.analyze(prompt)
        assert any("debug" in r.lower() for r in result.reasons)
        assert result.score >= PromptAnalyzer.MEDIUM_THRESHOLD


# --------------------------------------------------------------------------- #
# Endpoint Tests: POST /routing/analyze                                      #
# --------------------------------------------------------------------------- #
class TestRoutingAnalyzeEndpoint:
    """HTTP integration tests for POST /routing/analyze."""

    def test_analyze_simple_endpoint(self, client: TestClient) -> None:
        """POST /routing/analyze returns 200 with SIMPLE classification."""
        response = client.post(
            "/routing/analyze",
            json={"prompt": "What is the boiling point of water?"},
        )
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["level"] == "SIMPLE"
        assert 0.0 <= data["score"] <= 1.0
        assert data["word_count"] > 0
        assert isinstance(data["reasons"], list)

    def test_analyze_complex_endpoint(self, client: TestClient) -> None:
        """POST /routing/analyze returns 200 with COMPLEX classification."""
        response = client.post(
            "/routing/analyze",
            json={
                "prompt": (
                    "Implement a distributed caching algorithm in Python with step-by-step "
                    "explanation and benchmarks:\n```python\ndef cache(): pass\n```"
                )
            },
        )
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["level"] == "COMPLEX"
        assert data["score"] >= PromptAnalyzer.COMPLEX_THRESHOLD

    def test_analyze_empty_prompt_endpoint(self, client: TestClient) -> None:
        """POST /routing/analyze with empty prompt returns 200 with SIMPLE (0.0)."""
        response = client.post(
            "/routing/analyze",
            json={"prompt": ""},
        )
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["level"] == "SIMPLE"
        assert data["score"] == 0.0
