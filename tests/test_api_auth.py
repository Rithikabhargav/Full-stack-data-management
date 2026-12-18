"""The /v1 endpoints require X-API-Key when DQ_API_TOKEN is set. Runs offline: no models are loaded."""
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app  # noqa: E402

BODY = {"pairs": [{"text_a": "a", "text_b": "b"}]}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DQ_API_TOKEN", "secret")
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    return TestClient(app)


def test_health_is_open(client):
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_rejects_missing_or_wrong_token(client, headers):
    assert client.post("/v1/duplicates/judge", json=BODY, headers=headers).status_code == 401


def test_right_token_passes_auth(client):
    # 503 = past authentication, stopped only because no LLM key is configured
    assert client.post("/v1/duplicates/judge", json=BODY, headers={"X-API-Key": "secret"}).status_code == 503
