"""
Integration tests for the root (GET /) and health (GET /health) endpoints.

These tests use FastAPI's TestClient (synchronous HTTPX wrapper) so no running
server is needed – the full application stack is exercised in-process.
"""
from __future__ import annotations

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return a TestClient bound to the application."""
    return TestClient(app, raise_server_exceptions=True)


# --------------------------------------------------------------------------- #
# GET /                                                                        #
# --------------------------------------------------------------------------- #
class TestRootEndpoint:
    """Tests for GET /."""

    def test_returns_200(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == status.HTTP_200_OK

    def test_response_is_json(self, client: TestClient) -> None:
        response = client.get("/")
        assert "application/json" in response.headers["content-type"]

    def test_response_contains_required_fields(self, client: TestClient) -> None:
        body = client.get("/").json()
        assert "name" in body
        assert "version" in body
        assert "description" in body
        assert "docs_url" in body
        assert "health_url" in body

    def test_name_is_non_empty_string(self, client: TestClient) -> None:
        body = client.get("/").json()
        assert isinstance(body["name"], str)
        assert body["name"].strip() != ""

    def test_version_is_semver_like(self, client: TestClient) -> None:
        body = client.get("/").json()
        parts = body["version"].split(".")
        assert len(parts) >= 2, "Version should follow a Major.Minor[.Patch] format"
        assert all(p.isdigit() for p in parts), "Version parts should be numeric"

    def test_docs_url_points_to_docs(self, client: TestClient) -> None:
        body = client.get("/").json()
        assert body["docs_url"].endswith("/docs")

    def test_health_url_points_to_health(self, client: TestClient) -> None:
        body = client.get("/").json()
        assert body["health_url"].endswith("/health")


# --------------------------------------------------------------------------- #
# GET /health                                                                  #
# --------------------------------------------------------------------------- #
class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_returns_200(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == status.HTTP_200_OK

    def test_response_is_json(self, client: TestClient) -> None:
        response = client.get("/health")
        assert "application/json" in response.headers["content-type"]

    def test_status_field_is_ok(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert body["status"] == "ok"

    def test_response_contains_required_fields(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert "status" in body
        assert "environment" in body
        assert "version" in body
        assert "timestamp" in body

    def test_environment_is_non_empty_string(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert isinstance(body["environment"], str)
        assert body["environment"].strip() != ""

    def test_timestamp_is_iso8601(self, client: TestClient) -> None:
        """Ensure timestamp can be parsed as a valid ISO-8601 datetime."""
        from datetime import datetime

        body = client.get("/health").json()
        # Pydantic serialises datetime with timezone offset; datetime.fromisoformat
        # handles this natively in Python 3.11+.
        parsed = datetime.fromisoformat(body["timestamp"])
        assert parsed is not None

    def test_version_matches_root(self, client: TestClient) -> None:
        """Health and root endpoints should report the same version."""
        root_version = client.get("/").json()["version"]
        health_version = client.get("/health").json()["version"]
        assert root_version == health_version


# --------------------------------------------------------------------------- #
# GET /diagnostics                                                             #
# --------------------------------------------------------------------------- #
class TestDiagnosticsEndpoint:
    """Tests for GET /diagnostics."""

    def test_returns_200(self, client: TestClient) -> None:
        response = client.get("/diagnostics")
        assert response.status_code == status.HTTP_200_OK

    def test_response_contains_configuration_and_providers(self, client: TestClient) -> None:
        body = client.get("/diagnostics").json()
        assert "configuration" in body
        assert "providers" in body
        assert "gemini" in body["providers"]
        assert "openai" in body["providers"]
        assert "gemini_configured" in body["configuration"]
        assert "openai_configured" in body["configuration"]

