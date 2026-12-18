# `reports/`

Generated outputs. Regenerate rather than edit by hand.

| File | Produced by |
|---|---|
| `semantic_dup_benchmark.md`, `.json` | `python scripts/evaluate_semantic_dups.py --llm on` (run 2026-12-13) |
| `semantic_dup_test_routing.csv` | Same run: every held-out pair with the stage that decided it and the LLM's answer |
| `test_results.md` | `python -m pytest` and `python -m pytest -m slow`; see [../docs/testing.md](../docs/testing.md) |

The LLM decision cache (`llm_judge_cache.jsonl`) is also written here by the evaluation script and is ignored by Git.
