# Deployment strategy: DQ-Recommender with LLM duplicate review

## 1. What gets deployed

Two containers built from one `Dockerfile`, sharing the same `dq/` package and model artifacts:

```
                     +------------------------------+
  analysts  ------>  |  ui   Streamlit app   :8501  |---+
                     +------------------------------+   |     +-----------------------+
                                                        +---> |  Anthropic API        |
  pipelines, ------> +------------------------------+   |     |  (LLM duplicate judge)|
  other services     |  api  FastAPI service  :8000 |---+     +-----------------------+
                     +------------------------------+
                        both: Sentence-BERT, BiGRU, autoencoder loaded in memory (CPU)
                        shared volume: LLM decision cache
```

| Container | Build | Serves |
|---|---|---|
| `api` | `docker build --target api -t dq-recommender-api .` | REST API for automation: `/v1/audit`, `/v1/duplicates/candidates`, `/v1/duplicates/review`, `/v1/duplicates/judge`, `/health`, OpenAPI docs at `/docs` |
| `ui` | `docker build --target ui -t dq-recommender-ui .` | The existing Streamlit app for people (audit, preprocessing agent, duplicate review) |

Locally: `cp .env.example .env`, add the API key if you want the LLM, then `docker compose up --build`.

## 2. Why FastAPI next to Streamlit

Streamlit is a UI: one session per browser tab, state lives in that session, no machine-callable interface. A data pipeline that wants a quality score before loading a file, or wants duplicates settled every night, needs an API. FastAPI gives:

- Request validation from type hints (Pydantic), so bad input returns a clear 422 instead of a stack trace.
- Generated OpenAPI docs at `/docs`, which double as the contract for other teams.
- Models loaded once per process at startup (`lifespan`), not per request.
- CPU-heavy work (embeddings, PyTorch inference) runs in a thread pool, so the event loop keeps answering `/health` during a long audit.

Both front ends call the same `dq` functions, so a fix lands in both.

## 3. Container image decisions

| Decision | Reason |
|---|---|
| `python:3.11-slim` base | Matches the README's supported versions; small base |
| CPU-only PyTorch wheel | The models run fine on CPU; avoids about 1.5 GB of CUDA libraries |
| Sentence-BERT weights downloaded at build, `HF_HUB_OFFLINE=1` at run | Containers start without internet and without a first-request download |
| Model artifacts (`artifacts/`, 41 MB) copied into the image | The image is the versioned unit: code and weights move together |
| Non-root user, `HEALTHCHECK`, upload size limit (`DQ_MAX_UPLOAD_MB`), text count limit (`DQ_MAX_TEXTS`) | Basic hardening |
| `.dockerignore` excludes `data/` (30 MB training CSVs), tests, reports, notebooks | Smaller build context and image |
| One Uvicorn worker per container | Each worker holds its own copy of the models; scale with replicas, not workers |

## 4. Sizing (measured locally)

On a 16-thread laptop, with the API in-process:

| Step | Time | Process memory |
|---|---|---|
| Startup (load Sentence-BERT, BiGRU, autoencoder) | 10 s | about 1.0 GB |
| `/v1/duplicates/review`, 3,460 texts, no LLM | 3.3 s | about 1.4 GB |
| `/v1/audit`, 7,866-row CSV | 6.5 s | about 1.8 GB |

Start with 2 vCPU and 3 GB memory per API replica and 4 GB for the UI (it also holds session data), then re-measure in the target environment: a 2 vCPU container will be several times slower than this laptop. Requests with LLM review add LLM latency on top (batches of 8 pairs per call; plan for seconds per batch).

## 5. LLM in production

- **Secrets**: `ANTHROPIC_API_KEY` comes from the platform's secret store as an environment variable. It is never in the image, the repo or `docker-compose.yml`. `.env` is in `.gitignore`.
- **Graceful degradation**: without a key, or if the API is down, `/health` reports `llm_configured: false`, `/v1/duplicates/judge` returns 503 and the app sends every undecided pair to the human queue. Nothing else breaks.
- **Cost control**: `max_llm_pairs` per request, rule and LR stages in front of the LLM, prompt caching for the shared system prompt and examples, and an on-disk decision cache (`DQ_LLM_CACHE` on a volume) so the same pair is never paid for twice. Log `usage` per request and set a monthly spend limit in the Anthropic Console.
- **Reliability**: the SDK retries transient errors (2 retries by default); a refusal or unparseable answer becomes a human-queue item rather than a guess.
- **Model changes**: the model is configuration (`DQ_LLM_MODEL`). Any change of model, effort or prompt must re-run `scripts/evaluate_semantic_dups.py --llm on` and match or beat the current per-pattern accuracy before release.
- **Data protection**: article text leaves the network. Confirm this is allowed for each dataset; for restricted data, run with the LLM off.

## 6. Where to host

| Option | Fit |
|---|---|
| Serverless containers (Azure Container Apps, Google Cloud Run, AWS App Runner / ECS Fargate) | **Recommended.** Push two images, set CPU/memory, secrets and min/max replicas. Scales to zero between demos and up under load. Streamlit needs WebSockets and sticky sessions when there is more than one UI replica, which these platforms support |
| Single VM with Docker Compose | Simplest for a class demo or a small team; no autoscaling, you patch the VM |
| Kubernetes | Only worth it if the organisation already runs a cluster |
| Streamlit Community Cloud | UI demo only; no API, limited memory for these models |

Suggested settings on a serverless container platform: API min 1 replica (avoids 10 s cold starts), max 3 to 5; UI min 1, max 2 with session affinity; HTTPS ingress; the API behind an API key or an identity gateway.

## 7. CI/CD

On every pull request (for example GitHub Actions):
1. `pytest tests` (offline, no API key needed) and a lint pass.
2. `python scripts/evaluate_semantic_dups.py` without the LLM as a regression check on candidate recall and LR accuracy.
3. Build both image targets.

On merge to main: push images tagged with the commit SHA to a container registry (GHCR, ACR, ECR, Artifact Registry), deploy to staging, smoke-test `/health` and one `/v1/audit` call, then promote the same image to production. Run the LLM benchmark nightly or before a model or prompt change, using the decision cache to keep repeat runs cheap.

## 8. Monitoring

- Liveness and readiness: `/health` (the Docker `HEALTHCHECK` already calls it).
- Request latency and error rate per endpoint, container memory (model plus request peaks are close to the limits above).
- Business metrics from `routing_summary`: share of pairs settled by rule, LR, LLM and human. A rising human share or a falling LLM high-confidence share signals drift in the incoming data.
- LLM tokens and cost per request, cache hit rate, refusals and errors.

## 9. What should change before real production use

1. **Persist reviews.** Human labels and routed decisions live in the Streamlit session and in downloads. Store them in a database (PostgreSQL) keyed by dataset and pair, so labels survive restarts, feed LR retraining and refresh the LLM's examples.
2. **Async jobs for large files.** Audits of large files are synchronous HTTP calls. Above a size threshold, accept the upload, return a job id, process it in a worker (queue plus worker container), and let the client poll for the result.
3. **Authentication** on both the API and the UI.
4. **Approximate nearest-neighbour search** if datasets grow well past tens of thousands of rows; brute-force cosine search is fine at the current size.

## 10. What was verified for this summary

- The API was exercised in-process with FastAPI's test client: `/health`, candidates, review (with LR trained from labelled pairs), judge (503 without a key), input validation (422, 400) and `/v1/audit`, which reproduced the documented 86.16 / grade B on the injected-flaw AG News set.
- The Streamlit duplicate tab was driven headlessly end-to-end (candidates, labels, LR, LLM review against a local mock API, copying LLM labels back).
- `docker compose config` validates. **The images were not built** here because the Docker daemon was not running; build both targets once before relying on the Dockerfile.
- The LLM's accuracy on the benchmark has not been measured yet (no API credentials on this machine).
