"""DQ-Recommender REST API (FastAPI).

Exposes the same engine as the Streamlit app so other systems (an ingestion pipeline, a scheduled job,
another team's service) can call it without the UI.

  GET  /health                     liveness / readiness, which models are loaded, whether the LLM is configured
  POST /v1/audit                   CSV upload -> quality score, dimension scores, issues with recommendations
  POST /v1/duplicates/candidates   texts -> Sentence-BERT candidate pairs
  POST /v1/duplicates/review       texts (+ optional reviewed pairs) -> every candidate pair routed to
                                   rule / Logistic Regression / LLM / human, with the duplicate pattern
  POST /v1/duplicates/judge        pairs -> LLM decision, pattern, confidence and evidence per pair

Run locally:  uvicorn api.main:app --host 0.0.0.0 --port 8000
Docs:         http://localhost:8000/docs
"""
from __future__ import annotations

import hmac
import io
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Security, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dq import semantic  # noqa: E402
from dq.llm_judge import (DEFAULT_EFFORT, DEFAULT_MODEL, LLMDuplicateJudge, RoutingPolicy,  # noqa: E402
                          pattern_summary, route_pairs, routing_summary, select_examples)

ARTIFACTS = os.environ.get("DQ_ARTIFACTS", os.path.join(ROOT, "artifacts"))
MAX_TEXTS = int(os.environ.get("DQ_MAX_TEXTS", "20000"))
MAX_UPLOAD_MB = int(os.environ.get("DQ_MAX_UPLOAD_MB", "50"))
LLM_CACHE = os.environ.get("DQ_LLM_CACHE")  # e.g. /data/llm_judge_cache.jsonl on a mounted volume
STATE: dict = {}


def llm_configured() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or os.environ.get("ANTHROPIC_PROFILE"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load the heavy models once per worker process, before traffic arrives
    t0 = time.time()
    STATE["sentence_model"] = semantic.load_sentence_model()
    if os.environ.get("DQ_LOAD_DL_CHECKS", "1") == "1":
        from dq.dl_checks import DLChecker
        STATE["checker"] = DLChecker(ARTIFACTS, device="cpu")
    STATE["startup_seconds"] = round(time.time() - t0, 1)
    yield
    STATE.clear()


app = FastAPI(title="DQ-Recommender API", version="1.1.0", lifespan=lifespan,
              description="Data quality audit and semantic duplicate review for text datasets.")


# ---------------------------------------------------------------- access control
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_token(key: str | None = Security(api_key_header)):
    """When DQ_API_TOKEN is set (public deployments), every /v1 call must send it as X-API-Key."""
    token = os.environ.get("DQ_API_TOKEN")
    if token and not (key and hmac.compare_digest(key.encode(), token.encode())):
        raise HTTPException(401, "Missing or wrong X-API-Key header.")


PROTECTED = [Depends(require_token)]


# ---------------------------------------------------------------- schemas
class Pair(BaseModel):
    text_a: str
    text_b: str


class LabelledPair(Pair):
    label: Literal[0, 1] = Field(description="1 = duplicate, 0 = not duplicate")
    pattern: str | None = None


class CandidateRequest(BaseModel):
    texts: list[str] = Field(min_length=2)
    threshold: float = Field(0.82, ge=0.0, le=1.0)
    top_k: int = Field(10, ge=1, le=50)


class Policy(BaseModel):
    lr_reject_below: float = Field(0.10, ge=0.0, le=1.0)
    min_llm_confidence: Literal["high", "medium"] = "high"
    max_llm_pairs: int | None = Field(200, ge=0)


class ReviewRequest(CandidateRequest):
    labelled_pairs: list[LabelledPair] = Field(default_factory=list,
                                               description="Human-reviewed pairs: train the LR and guide the LLM")
    use_llm: bool = True
    policy: Policy = Policy()


class JudgeRequest(BaseModel):
    pairs: list[Pair] = Field(min_length=1, max_length=500)
    examples: list[LabelledPair] = Field(default_factory=list)


# ---------------------------------------------------------------- helpers
def _records(df: pd.DataFrame) -> list[dict]:
    return df.replace({np.nan: None}).to_dict(orient="records")


def _check_texts(texts):
    if len(texts) > MAX_TEXTS:
        raise HTTPException(413, f"At most {MAX_TEXTS} texts per request (DQ_MAX_TEXTS).")


def _judge(examples: list[LabelledPair]) -> LLMDuplicateJudge:
    if not llm_configured():
        raise HTTPException(503, "LLM not configured: set ANTHROPIC_API_KEY on the service.")
    ex = pd.DataFrame([e.model_dump() for e in examples]) if examples else None
    return LLMDuplicateJudge(examples=select_examples(ex) if ex is not None else None, cache_path=LLM_CACHE)


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok" if "sentence_model" in STATE else "starting",
            "sentence_model": semantic.DEFAULT_SENTENCE_MODEL, "dl_checks_loaded": "checker" in STATE,
            "llm_configured": llm_configured(), "llm_model": DEFAULT_MODEL, "llm_effort": DEFAULT_EFFORT,
            "startup_seconds": STATE.get("startup_seconds")}


@app.post("/v1/duplicates/candidates", dependencies=PROTECTED)
async def candidates(req: CandidateRequest):
    _check_texts(req.texts)
    cand = await run_in_threadpool(semantic.generate_semantic_candidates, req.texts, req.threshold, req.top_k,
                                   STATE["sentence_model"])
    return {"pairs": _records(cand), "count": len(cand)}


@app.post("/v1/duplicates/judge", dependencies=PROTECTED)
async def judge(req: JudgeRequest):
    j = _judge(req.examples)
    pairs = pd.DataFrame([p.model_dump() for p in req.pairs])
    try:
        out = await run_in_threadpool(j.judge, pairs)
    except Exception as exc:  # authentication and similar fatal errors
        raise HTTPException(502, f"LLM call failed: {type(exc).__name__}") from exc
    return {"decisions": _records(pd.concat([pairs, out], axis=1)), "usage": vars(j.usage)}


@app.post("/v1/duplicates/review", dependencies=PROTECTED)
async def review(req: ReviewRequest):
    _check_texts(req.texts)
    j = _judge(req.labelled_pairs) if req.use_llm else None  # fail fast (503) before any work if the LLM is not set up
    model = STATE["sentence_model"]
    cand = await run_in_threadpool(semantic.generate_semantic_candidates, req.texts, req.threshold, req.top_k, model)
    if cand.empty:
        return {"pairs": [], "summary": routing_summary(cand.assign(decided_by=[])), "patterns": []}
    lr_prob = None
    lab = pd.DataFrame([p.model_dump() for p in req.labelled_pairs])
    if len(lab) >= 2 and lab.label.nunique() == 2:
        clf = await run_in_threadpool(semantic.train_duplicate_classifier, lab.text_a, lab.text_b, lab.label,
                                      None, model)
        lr_prob = semantic.predict_duplicate_probability(clf, cand.text_a, cand.text_b, cand.cosine_similarity)
    policy = RoutingPolicy(**req.policy.model_dump())
    try:
        routed = await run_in_threadpool(route_pairs, cand, policy, lr_prob, j)
    except Exception as exc:
        raise HTTPException(502, f"LLM call failed: {type(exc).__name__}") from exc
    return {"pairs": _records(routed), "summary": routing_summary(routed),
            "patterns": _records(pattern_summary(routed)),
            "llm_usage": vars(j.usage) if j else None, "lr_trained": lr_prob is not None}


@app.post("/v1/audit", dependencies=PROTECTED)
async def audit(file: UploadFile = File(...), text_cols: str | None = Form(None), label_col: str | None = Form(None),
                valid_labels: str | None = Form(None), max_rows: int = Form(20000)):
    from dq.profiler import combined_text, detect_label_column, detect_text_columns, profile_dataset
    from dq.recommender import build_report

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB (DQ_MAX_UPLOAD_MB).")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, f"Could not parse CSV: {exc}") from exc
    tcols = [c.strip() for c in text_cols.split(",")] if text_cols else detect_text_columns(df)
    missing = [c for c in tcols if c not in df.columns]
    if missing:
        raise HTTPException(400, f"Unknown text columns: {missing}")
    lcol = label_col or detect_label_column(df, tcols)
    valid = [v.strip() for v in valid_labels.split(",")] if valid_labels else None

    def run():
        checker = STATE.get("checker")
        prof = profile_dataset(df, tcols, lcol, valid_labels=valid, vocab=checker.vocab if checker else None)
        noise = anomalies = None
        if checker is not None and tcols:
            idx = df.index.to_numpy()
            if len(df) > max_rows:
                idx = np.sort(np.random.default_rng(0).choice(idx, max_rows, replace=False))
            texts = combined_text(df.loc[idx], tcols).reset_index(drop=True)
            if lcol:
                noise = checker.label_noise(texts, df.loc[idx, lcol].reset_index(drop=True))
                if noise is not None:
                    noise["row"] = idx[noise["row"].to_numpy()]
            anomalies = checker.anomalies(texts)
            if anomalies is not None:
                anomalies["row"] = idx[anomalies["row"].to_numpy()]
        return build_report(prof, noise, anomalies, dataset_name=file.filename or "upload.csv")

    report = await run_in_threadpool(run)
    return {"dataset": report["dataset"], "rows": int(len(df)), "text_cols": tcols, "label_col": lcol,
            "overall": round(float(report["overall"]), 2), "grade": report["grade"],
            "scores": {k: round(float(v), 2) for k, v in report["scores"].items()},
            "issues": [{"id": i.id, "category": i.category, "title": i.title, "severity": i.severity,
                        "affected": int(i.affected), "pct": round(float(i.pct), 3), "recommendation": i.recommendation,
                        "code": i.code} for i in report["issues"]]}
