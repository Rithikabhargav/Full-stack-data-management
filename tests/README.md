# `tests/`

```bash
python -m pytest              # fast, offline (default; CI runs these)
python -m pytest -m slow      # end-to-end with the real models
```

| File | Use cases | Speed |
|---|---|---|
| `conftest.py` | Shared fixtures: a 14-row table with planted problems, a fake Sentence-BERT model | |
| `test_text_utils.py` | UC-01 text repair, tokens, vocabulary | fast |
| `test_profiler_recommender.py` | UC-02 profiling, UC-03 score and recommendations | fast |
| `test_cleaning_agent.py` | UC-04 cleaning, UC-05 preprocessing agent | fast |
| `test_semantic.py` | UC-06 candidates, UC-07 Logistic Regression | fast |
| `test_llm_judge.py` | UC-08 LLM judge and routing (fake client) | fast |
| `test_api_endpoints.py` | UC-09 REST API | fast |
| `test_api_auth.py` | UC-10 API key | fast |
| `test_streamlit_app.py` | UC-11 UI password | fast |
| `test_datasets.py` | UC-12 benchmark data consistency | fast |
| `test_end_to_end.py` | UC-13 to UC-16 with the real models | slow |

Use-case catalogue and results: [../docs/testing.md](../docs/testing.md).
