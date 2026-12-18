# API reference

Base URL locally: `http://localhost:8000`. Interactive docs: `/docs` (Swagger UI) and `/openapi.json`.

**Authentication:** when the service runs with `DQ_API_TOKEN` set (as in the Azure deployment), every `/v1` endpoint needs the header `X-API-Key: <token>`. A missing or wrong key returns `401`. `/health` is always open.

## GET /health

Liveness and readiness.

```json
{"status": "ok", "sentence_model": "sentence-transformers/all-MiniLM-L6-v2", "dl_checks_loaded": true,
 "llm_configured": true, "llm_model": "claude-opus-5-5", "llm_effort": "low", "startup_seconds": 10.1}
```

`status` is `starting` until the models are loaded.

## POST /v1/audit

Multipart form upload of a CSV file.

| Field | Required | Example | Meaning |
|---|---|---|---|
| `file` | yes | `@data.csv` | The CSV to audit (default limit 50 MB) |
| `text_cols` | no | `Title,Description` | Text columns; detected automatically if omitted |
| `label_col` | no | `Class Index` | Label column; detected automatically if omitted |
| `valid_labels` | no | `1,2,3,4` | Allowed label values |
| `max_rows` | no | `20000` | Rows sampled for the deep learning checks |

```bash
curl -H "X-API-Key: $TOKEN" -F file=@sample_data/ag_news_dirty_sample.csv -F valid_labels=1,2,3,4 \
     https://<api-host>/v1/audit
```

Response (shortened):

```json
{"dataset": "ag_news_dirty_sample.csv", "rows": 7866, "text_cols": ["Title", "Description"],
 "label_col": "Class Index", "overall": 86.16, "grade": "B",
 "scores": {"Completeness": 97.87, "Uniqueness": 96.73, "Validity": 69.8, "Label quality": 77.73, "Balance": 100.0},
 "issues": [{"id": "label_noise", "category": "Label quality",
             "title": "Likely mislabelled rows (BiGRU classifier, confident learning)", "severity": "high",
             "affected": 761, "pct": 9.675, "recommendation": "...", "code": "..."}]}
```

Errors: `400` unreadable CSV or unknown column, `413` file too large, `422` no file.

## POST /v1/duplicates/candidates

```json
{"texts": ["Oil prices rise ...", "Global oil prices rise ...", "..."], "threshold": 0.82, "top_k": 10}
```

Returns `{"pairs": [{"row_a": 0, "row_b": 1, "cosine_similarity": 0.91, "text_a": "...", "text_b": "..."}], "count": 1}`.
Limits: at least 2 texts, at most 20,000 (`413` above that); `threshold` 0 to 1; `top_k` 1 to 50.

## POST /v1/duplicates/review

Candidates plus routing in one call.

```json
{"texts": ["..."], "threshold": 0.82, "top_k": 10, "use_llm": true,
 "labelled_pairs": [{"text_a": "...", "text_b": "...", "label": 1, "pattern": "paraphrase"}],
 "policy": {"lr_reject_below": 0.10, "min_llm_confidence": "high", "max_llm_pairs": 200}}
```

- `labelled_pairs` (human-reviewed, both classes) train the Logistic Regression and become the LLM's examples.
- Each returned pair has `decision`, `decided_by` (`rule`, `logistic_regression`, `llm`, `human`), `pattern` and the `llm_*` fields.
- Also returns `summary` (counts per stage), `patterns` (counts per duplicate pattern), `llm_usage` and `lr_trained`.
- `503` if `use_llm` is true but no Claude key is configured (checked before any work is done).

## POST /v1/duplicates/judge

Ask the LLM about specific pairs (1 to 500 per call).

```json
{"pairs": [{"text_a": "Team A beat Team B 2-1", "text_b": "Team A beat Team B 4-0"}], "examples": []}
```

Each decision has `llm_status` (`ok`, `refused`, `error`, `missing`, `inconsistent`), `llm_is_duplicate`, `llm_pattern`, `llm_confidence` (`high`, `medium`, `low`) and `llm_evidence`. Returns `503` without a key and `502` if the LLM call fails.
