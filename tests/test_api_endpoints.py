"""UC-08 REST API: health, audit upload, duplicate candidates and review, input validation and limits.

The heavy models are not loaded: the test client is created without running the startup hook and the
Sentence-BERT slot is filled with the offline FakeSentenceModel. The DL checks are therefore off here;
tests/test_end_to_end.py covers the full audit with the real models.
"""
import io

import pandas as pd

import pytest
from fastapi.testclient import TestClient

import api.main as api


TEXTS = ["Oil prices rise as supply fears grow in global markets",
         "Global oil prices rise as fears over supply grow in markets",
         "Local team wins the championship after overtime",
         "Researchers unveil a faster way to train language models"]


@pytest.fixture
def client(monkeypatch, fake_model):
    for name in ("DQ_API_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    api.STATE.clear()
    api.STATE["sentence_model"] = fake_model
    yield TestClient(api.app)
    api.STATE.clear()


def csv_upload(df, name="upload.csv"):
    buf = io.BytesIO(df.to_csv(index=False).encode())
    return {"file": (name, buf, "text/csv")}


def test_health_reports_status_and_llm_flag(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is False
    assert body["dl_checks_loaded"] is False


def test_openapi_docs_list_all_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/v1/audit", "/v1/duplicates/candidates", "/v1/duplicates/review",
            "/v1/duplicates/judge"} <= set(paths)


def test_audit_returns_score_grade_and_issues(client, dirty_df):
    r = client.post("/v1/audit", files=csv_upload(dirty_df, "tiny.csv"),
                    data={"text_cols": "Description", "label_col": "Class Index", "valid_labels": "1,2,3,4"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dataset"] == "tiny.csv" and body["rows"] == 14
    assert 0 <= body["overall"] <= 100 and body["grade"] in "ABCDF"
    ids = {i["id"] for i in body["issues"]}
    assert {"dup_rows", "invalid_labels", "label_conflict"} <= ids
    assert all(i["recommendation"] for i in body["issues"])


def test_audit_auto_detects_columns(client, dirty_df):
    big = pd.concat([dirty_df.dropna()] * 20, ignore_index=True)
    big["Description"] = big["Description"] + " " + big.index.astype(str)   # unique texts, <= 5% label values
    body = client.post("/v1/audit", files=csv_upload(big)).json()
    assert body["text_cols"] == ["Description"] and body["label_col"] == "Class Index"


def test_audit_rejects_unknown_column(client, dirty_df):
    r = client.post("/v1/audit", files=csv_upload(dirty_df), data={"text_cols": "Headline"})
    assert r.status_code == 400 and "Unknown text columns" in r.json()["detail"]


def test_audit_rejects_oversized_upload(client, dirty_df, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_MB", 0)
    assert client.post("/v1/audit", files=csv_upload(dirty_df)).status_code == 413


def test_audit_requires_a_file(client):
    assert client.post("/v1/audit").status_code == 422


def test_candidates_returns_the_paraphrase_pair(client):
    body = client.post("/v1/duplicates/candidates", json={"texts": TEXTS, "threshold": 0.6, "top_k": 3}).json()
    assert body["count"] == 1
    assert (body["pairs"][0]["row_a"], body["pairs"][0]["row_b"]) == (0, 1)


@pytest.mark.parametrize("payload", [{"texts": ["only one"]}, {"texts": TEXTS, "threshold": 1.5},
                                     {"texts": TEXTS, "top_k": 0}, {}])
def test_candidates_validates_input(client, payload):
    assert client.post("/v1/duplicates/candidates", json=payload).status_code == 422


def test_candidates_enforces_text_limit(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_TEXTS", 3)
    assert client.post("/v1/duplicates/candidates", json={"texts": TEXTS}).status_code == 413


def test_review_without_llm_routes_every_pair(client):
    labelled = [{"text_a": "Oil prices rise", "text_b": "Oil prices rise sharply", "label": 1},
                {"text_a": "Team wins final", "text_b": "Bank cuts rates", "label": 0}]
    r = client.post("/v1/duplicates/review", json={"texts": TEXTS, "threshold": 0.6, "use_llm": False,
                                                   "labelled_pairs": labelled})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["lr_trained"] is True and body["llm_usage"] is None
    assert len(body["pairs"]) == 1
    assert body["pairs"][0]["decided_by"] in {"rule", "logistic_regression", "human"}


def test_review_with_no_candidates(client):
    r = client.post("/v1/duplicates/review", json={"texts": TEXTS[2:], "threshold": 0.99, "use_llm": False})
    assert r.status_code == 200 and r.json()["pairs"] == []


def test_review_with_llm_but_no_key_fails_fast(client):
    r = client.post("/v1/duplicates/review", json={"texts": TEXTS, "use_llm": True})
    assert r.status_code == 503


def test_judge_limits_batch_size(client):
    pairs = [{"text_a": "a", "text_b": "b"}] * 501
    assert client.post("/v1/duplicates/judge", json={"pairs": pairs}).status_code == 422
