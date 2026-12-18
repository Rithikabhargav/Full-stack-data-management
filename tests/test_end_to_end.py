"""End-to-end tests with the real models and the bundled AG News data (marked slow).

  UC-11 Full audit reproduces the documented benchmark scores.
  UC-12 The API starts, loads its models and audits a file the way the deployed service does.
  UC-13 Sentence-BERT candidate generation finds the injected semantic duplicates.
  UC-14 The UI opens after the right password.

Run with:  python -m pytest -m slow
"""
import os

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "sample_data")
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def checker():
    from dq.dl_checks import DLChecker
    return DLChecker(os.path.join(ROOT, "artifacts"), device="cpu")


def audit(path, checker):
    from dq.profiler import combined_text, profile_dataset
    from dq.recommender import build_report
    df = pd.read_csv(path)
    cols, label = ["Title", "Description"], "Class Index"
    prof = profile_dataset(df, cols, label, valid_labels=[1, 2, 3, 4], vocab=checker.vocab)
    texts = combined_text(df, cols).reset_index(drop=True)
    noise = checker.label_noise(texts, df[label].reset_index(drop=True))
    anomalies = checker.anomalies(texts)
    return build_report(prof, noise, anomalies)


@pytest.mark.parametrize("name, score, grade, n_issues", [
    ("ag_news_dirty_sample.csv", 86.16, "B", 20),
    ("ag_news_test.csv", 92.97, "A", 10),
])
def test_full_audit_matches_benchmark(checker, name, score, grade, n_issues):
    report = audit(os.path.join(DATA, name), checker)
    assert round(report["overall"], 2) == pytest.approx(score, abs=0.05)
    assert report["grade"] == grade
    assert len(report["issues"]) == n_issues


def test_api_starts_and_audits_like_the_deployed_service(monkeypatch):
    from fastapi.testclient import TestClient

    import api.main as api
    monkeypatch.delenv("DQ_API_TOKEN", raising=False)
    with TestClient(api.app) as client:                       # runs the startup hook: loads all models
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["dl_checks_loaded"] is True
        with open(os.path.join(DATA, "ag_news_dirty_sample.csv"), "rb") as f:
            r = client.post("/v1/audit", files={"file": ("ag_news_dirty_sample.csv", f, "text/csv")},
                            data={"valid_labels": "1,2,3,4"})
    body = r.json()
    assert r.status_code == 200
    assert body["rows"] == 7866 and body["grade"] == "B"
    assert body["overall"] == pytest.approx(86.16, abs=0.05)


def test_semantic_candidates_recall_on_benchmark():
    from dq import semantic
    sample = pd.read_csv(os.path.join(DATA, "ag_news_semantic_dup_sample.csv"))
    pairs = pd.read_csv(os.path.join(DATA, "ag_news_semantic_dup_pairs.csv"))
    texts = (sample["Title"].fillna("") + " " + sample["Description"].fillna("")).str.strip()
    cand = semantic.generate_semantic_candidates(texts.tolist(), threshold=0.82, top_k=10)
    found = set(zip(cand.row_a, cand.row_b))
    dups = pairs[pairs.label == 1]
    recall = sum((min(a, b), max(a, b)) in found for a, b in zip(dups.row_a, dups.row_b)) / len(dups)
    assert recall >= 0.90, f"duplicate recall {recall:.3f}"


def test_ui_opens_after_the_right_password(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("DQ_UI_PASSWORD", "letmein")
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300).run()
    at.text_input[0].input("letmein").run()
    assert not at.exception
    assert len(at.sidebar.button) > 0                       # the data sidebar is now rendered
