# Testing

## How to run

```bash
pip install -r requirements-api.txt -r requirements-dev.txt
python -m pytest                      # 64 fast offline tests (about 1 minute)
python -m pytest -m slow              # 5 end-to-end tests with the real models (about 3 to 5 minutes)
python -m pytest -m "slow or not slow"   # everything
```

Fast tests need no network and no API key: they use a small hand-made dataset with planted problems and a deterministic bag-of-words stand-in for Sentence-BERT (`tests/conftest.py`). The LLM tests use a fake Messages client. Slow tests load the BiGRU, the autoencoder and Sentence-BERT and use the bundled AG News files.

**Latest run (2026-12-17): 69 passed, 0 failed.** Per-test list: [../reports/test_results.md](../reports/test_results.md).

## Use-case catalogue

| ID | Use case | Test file | Tests | Expected result | Status |
|---|---|---|---|---|---|
| UC-01 | Repair text: AG News broken entities (`#39;`, `quot;`), HTML tags, URLs, backslashes; tokenise; vocabulary save and load | `test_text_utils.py` | 7 | Clean text, stable round trip | Pass |
| UC-02 | Profile a table: detect text and label columns, missing, blank and placeholder values, duplicate rows, conflicting labels, invalid labels, truncated text, artifacts | `test_profiler_recommender.py` | 5 | Every planted problem found; no label guessed on a tiny table | Pass |
| UC-03 | Score and recommend: grade boundaries, dirty data scores lower than clean, every issue has a recommendation, Markdown and HTML export | `test_profiler_recommender.py` | 4 | Score in 0 to 100, dirty < clean | Pass |
| UC-04 | One-shot cleaning with a step log | `test_cleaning_agent.py` | 1 | Fewer rows, no artifacts or invalid labels, log matches | Pass |
| UC-05 | Preprocessing agent: score never drops, row-loss budget respected (0% budget removes nothing), allow-list respected, exports | `test_cleaning_agent.py` | 4 | As stated | Pass |
| UC-06 | Semantic candidates: normalisation, the paraphrase pair is found and nothing else, empty result when nothing is similar | `test_semantic.py` | 3 | Exactly one candidate pair (0, 1) | Pass |
| UC-07 | Pair features and Logistic Regression trained from reviewed pairs | `test_semantic.py` | 2 | Duplicates score above non-duplicates | Pass |
| UC-08 | LLM judge and routing: request shape (model, effort, JSON schema, beta header), decision cache, examples change the cache key, refusals and missing answers go to a person, low confidence and budget limits, no-LLM mode, example selection, bad key raises | `test_llm_judge.py` | 9 | As stated | Pass |
| UC-09 | REST API: health, OpenAPI paths, audit (explicit and auto-detected columns), 400 unknown column, 413 oversized upload and too many texts, 422 invalid input and missing file, candidates, review with LR and with no candidates, 503 when the LLM is requested without a key, 500-pair judge limit | `test_api_endpoints.py` | 17 | Correct status codes and bodies | Pass |
| UC-10 | API access control: `/health` open; missing or wrong `X-API-Key` gives 401; right key passes | `test_api_auth.py` | 4 | As stated | Pass |
| UC-11 | UI access control: password page hides the app; wrong password rejected | `test_streamlit_app.py` | 2 | Nothing but the password box renders | Pass |
| UC-12 | Benchmark datasets are consistent: sizes, label and split counts, patterns per label, pair texts match the rows, every pattern in both splits, injected-flaw indices valid | `test_datasets.py` | 6 | As stated | Pass |
| UC-13 | Full audit with the real models reproduces the benchmark | `test_end_to_end.py` | 2 | 86.16 / B / 20 issues and 92.97 / A / 10 issues | Pass |
| UC-14 | The API starts like the deployed container (loads all models) and audits the injected-flaw file | `test_end_to_end.py` | 1 | `dl_checks_loaded`, 7,866 rows, grade B | Pass |
| UC-15 | Sentence-BERT finds the injected duplicates in the benchmark | `test_end_to_end.py` | 1 | Recall at least 0.90 at cosine 0.82 (measured 0.938) | Pass |
| UC-16 | The UI opens after the right password | `test_end_to_end.py` | 1 | Data sidebar renders, no exception | Pass |
| UC-17 | Containers build and serve: both images start, health checks pass, audit returns 7,866 rows and grade B | `.github/workflows/ci-cd.yml` | CI | As stated | Runs in GitHub Actions on every push |

## Manual acceptance checks

| ID | Check | Result |
|---|---|---|
| M-01 | Open the UI, select the injected-flaw set, run the audit | Overview shows 86.2, grade B, 20 issues, 15 auto-fixable, 2.13% missing cells (screenshot in the report) |
| M-02 | Issues and Deep learning checks pages after the audit | Ranked issues with fixes; BiGRU and autoencoder findings render |
| M-03 | LLM benchmark with a real key (`scripts/evaluate_semantic_dups.py --llm on`, 2026-12-13) | LLM 98.6% accuracy; cascade 99.5% on 94.9% of pairs; 5.1% to a person; 0 errors |

## Not covered

- Load and concurrency testing of the deployed Container Apps.
- Live calls to the Anthropic API inside the automated suite (kept out on purpose: they cost money and need a key; covered by M-03 and `scripts/check_llm.py`).
- The full UI walkthrough (agent run, LLM review button) is not automated; it is covered by the manual checks.
