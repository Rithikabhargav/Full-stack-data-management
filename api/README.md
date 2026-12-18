# `api/`: REST service

FastAPI application exposing the `dq/` engine over HTTP for pipelines and other services.

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` for the interactive documentation.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness and readiness; which models are loaded; whether the LLM is configured |
| `POST /v1/audit` | CSV upload, returns score, grade, dimension scores and issues with recommendations |
| `POST /v1/duplicates/candidates` | Texts, returns Sentence-BERT candidate pairs |
| `POST /v1/duplicates/review` | Texts and optional reviewed pairs, returns every pair routed to rule, LR, LLM or human |
| `POST /v1/duplicates/judge` | Pairs, returns the LLM decision, pattern, confidence and evidence |

Implementation notes:

- Models load once per process in the `lifespan` hook; CPU-heavy work runs in a thread pool.
- `X-API-Key` is required on `/v1` routes when `DQ_API_TOKEN` is set.
- Limits: `DQ_MAX_UPLOAD_MB` (50), `DQ_MAX_TEXTS` (20,000), 500 pairs per judge call.
- Run one worker per container and scale with replicas: each worker holds its own copy of the models.

Full request and response formats: [../docs/api-reference.md](../docs/api-reference.md).
