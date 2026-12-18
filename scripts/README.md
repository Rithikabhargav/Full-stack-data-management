# `scripts/`

Run from the repository root.

| Script | What it does |
|---|---|
| `run_app.bat`, `run_app.sh` | Install `requirements.txt` and start the Streamlit UI |
| `build_semantic_dup_dataset.py` | Rebuilds the semantic-duplicate benchmark in `sample_data/` (seed 42) |
| `evaluate_semantic_dups.py` | Runs the benchmark: candidate recall (stage A) and cosine, Logistic Regression, LLM and cascade on the 434 held-out pairs (stage B). Writes `reports/semantic_dup_benchmark.md`, `.json` and `semantic_dup_test_routing.csv` |
| `check_llm.py` | Sends two pairs to Claude to confirm the API key works (costs a few cents at most) |

```bash
python scripts/evaluate_semantic_dups.py              # without the LLM, free
python scripts/evaluate_semantic_dups.py --llm on     # with the LLM (needs ANTHROPIC_API_KEY)
```

Useful flags for the evaluation: `--model`, `--effort`, `--batch-size`, `--max-llm-pairs`, `--lr-reject-below`, `--cache`, `--skip-candidates`.
