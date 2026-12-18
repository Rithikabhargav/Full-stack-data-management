# DQ Intelligence Platform

Data quality auditing for text datasets, with an LLM-assisted semantic duplicate review. Upload a CSV and get a quality score, a ranked list of problems with fixes, a preprocessing agent that applies the fixes safely, and a duplicate review that sends only the hard cases to a person.

Built and benchmarked on AG News (7,600 news articles in 4 classes). Deployed as two containers on Azure Container Apps through GitHub Actions.

| | |
|---|---|
| **Web app** | Streamlit UI: audit, issues, data profile, deep learning checks, preprocessing agent, semantic duplicates |
| **REST API** | FastAPI: `/v1/audit`, `/v1/duplicates/candidates`, `/v1/duplicates/review`, `/v1/duplicates/judge`, `/health` |
| **Models** | BiGRU label auditor (91.97% test accuracy), character autoencoder, Sentence-BERT `all-MiniLM-L6-v2`, Logistic Regression, Claude (Anthropic API) |
| **Deployment** | Docker (one Dockerfile, two images), Azure Container Registry, Container Apps, Key Vault, GitHub Actions with OIDC |
| **Tests** | 64 fast offline tests run in CI, plus 5 end-to-end tests with the real models |

## Key results

| What | Result |
|---|---|
| Quality score, original AG News test set | 92.97 / 100 (grade A, 10 issues) |
| Quality score, AG News with 266 injected flaws | 86.16 / 100 (grade B, 20 issues) |
| Duplicate candidates found by Sentence-BERT (cosine 0.82) | 93.8% of true duplicates |
| Duplicate decision accuracy on 434 held-out pairs | cosine 75.3%, Logistic Regression 74.4%, **LLM judge 98.6%** |
| Pairs left for a human reviewer | 74.9% without the LLM, **5.1% with the LLM cascade** (99.5% accurate on the rest) |

Details: [docs/validation.md](docs/validation.md), [reports/semantic_dup_benchmark.md](reports/semantic_dup_benchmark.md).

## Architecture

```
            Browser                           Pipelines / other services
               |                                         |
     +---------v-----------+                 +-----------v-----------+
     |  dq-ui  (Streamlit) |                 |  dq-api  (FastAPI)    |
     |  password protected |                 |  X-API-Key protected  |
     +---------+-----------+                 +-----------+-----------+
               |          shared Python package  dq/      |
               +-----------------------+------------------+
                                       |
     profiler -> recommender -> preprocessing agent       semantic (SBERT + LR) -> llm_judge (Claude)
     dl_checks: BiGRU label auditor, character autoencoder
```

Both front ends call the same `dq/` package, so a fix lands in both. More in [docs/architecture.md](docs/architecture.md).

## Repository layout

```
.
├── app.py                  Streamlit UI (entry point)
├── api/                    FastAPI service
├── dq/                     Core library: profiling, scoring, agent, DL checks, semantic duplicates, LLM judge
├── artifacts/              Trained model weights and configuration (BiGRU, autoencoder, vocabulary)
├── sample_data/            AG News test set, injected-flaw set, semantic-duplicate benchmark, ground truth
├── scripts/                Dataset builder, benchmark evaluation, LLM key check, launch scripts
├── tests/                  pytest suite (fast offline tests and slow end-to-end tests)
├── reports/                Benchmark outputs and test results
├── deploy/                 Azure one-time setup scripts
├── docs/                   Architecture, API reference, deployment, testing, user guide, notebook export
├── prototypes/             The original standalone semantic-duplicate Streamlit prototype
├── .github/workflows/      CI/CD: test, build, smoke-test, push, deploy
├── Dockerfile              Multi-stage build: targets `api` and `ui`
├── docker-compose.yml      Run API and UI together locally
├── requirements.txt        UI dependencies
├── requirements-api.txt    API dependencies
└── requirements-dev.txt    Test dependencies
```

Each folder has its own README.

## Quick start

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py              # http://localhost:8501
```

On Windows you can also double-click `scripts/run_app.bat`.

**Optional, LLM review:** set `ANTHROPIC_API_KEY` (or copy `.env.example` to `.env` for Docker). Without a key the app works as before and undecided duplicate pairs go to the human queue. Check a key with `python scripts/check_llm.py`.

### REST API

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --port 8000  # docs at http://localhost:8000/docs
curl -F file=@sample_data/ag_news_dirty_sample.csv -F valid_labels=1,2,3,4 http://localhost:8000/v1/audit
```

### Docker

```bash
cp .env.example .env              # optional: add ANTHROPIC_API_KEY
docker compose up --build         # UI on :8501, API on :8000
```

## Demo walkthrough

1. In the sidebar pick **AG News test set with injected issues (demo)** and click **Run data quality audit**.
2. Read the score and the issues on **Overview** and **Issues**; see the BiGRU and autoencoder findings on **Deep learning checks**.
3. Open **Preprocessing agent**, run it, and compare the before and after scores.
4. Pick **AG News semantic duplicate benchmark**, open **Semantic duplicates**, generate candidates, label a few pairs, train Logistic Regression, then click **Run LLM review**.
5. Export the report, the cleaned data and the reviewed pairs.

Full guide: [docs/user-guide.md](docs/user-guide.md).

## Testing

```bash
pip install -r requirements-api.txt -r requirements-dev.txt
python -m pytest                  # 64 fast offline tests, about 1 minute
python -m pytest -m slow          # 5 end-to-end tests with the real models, about 5 minutes
```

The use-case catalogue and the latest results are in [docs/testing.md](docs/testing.md).

## Deployment

Pushes to the default branch run `.github/workflows/ci-cd.yml`: tests, build both images, smoke-test the containers (the audit must return 7,866 rows and grade B), push to Azure Container Registry and update both Container Apps. Secrets (Claude key, API token, UI password) live only in Azure Key Vault; GitHub signs in to Azure with OIDC, so no password is stored in GitHub. Both apps scale to zero when idle.

One-time setup and day-to-day operations: [docs/deployment.md](docs/deployment.md).

## Configuration

| Variable | Used by | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | UI, API | Enables the LLM duplicate review (optional) |
| `DQ_LLM_MODEL`, `DQ_LLM_EFFORT` | UI, API | Claude model and effort (default `claude-opus-5-5`, `low`) |
| `DQ_LLM_CACHE` | UI, API | Path of the LLM decision cache (JSONL) |
| `DQ_API_TOKEN` | API | When set, every `/v1` call needs the header `X-API-Key` |
| `DQ_UI_PASSWORD` | UI | When set, the UI asks for this password first |
| `DQ_MAX_UPLOAD_MB`, `DQ_MAX_TEXTS` | API | Request size limits (default 50 MB, 20,000 texts) |
| `DQ_LOAD_DL_CHECKS` | API | `0` skips loading the BiGRU and autoencoder |

## Limitations

- Predictions are recommendations: a person approves deletions, merges and relabels.
- Reviewed duplicate labels live in the Streamlit session; download them to keep them.
- The semantic benchmark rewrites are rule-based, and the `related_topic` negatives were not checked by hand.
- Text sent to the LLM leaves your network. For restricted data, run without `ANTHROPIC_API_KEY`.
