# Unified Data Quality Intelligence Platform — AG News

One Streamlit application combining the DQ-Recommender and semantic duplicate detection workflows. Both workflows use the same dataset selected in the sidebar; no separate upload or manual hand-off is required.

## Included
- Statistical data profiling, issue severity, quality score and recommendations
- Pretrained BiGRU label-noise auditor and character autoencoder anomaly detector (PyTorch weights included)
- Human-supervised preprocessing agent with re-audit and downstream model impact measurement
- Sentence-BERT semantic duplicate candidate generation, human review and Logistic Regression
- Original AG News test set, injected-flaw AG News demo set, ground-truth flaw indices and clean reference data
- Model artifacts, source modules, sample data, notebook/exported report assets and launch scripts

## Run on Windows
1. Extract this ZIP.
2. Open a terminal in the extracted `Unified_DQ_Intelligence_AG_News` folder.
3. Recommended: create a virtual environment with `python -m venv .venv` and activate it using `.venv\Scripts\activate`.
4. Install dependencies: `python -m pip install -r requirements.txt`.
5. Launch: `python -m streamlit run app.py`.
   Alternatively, double-click `run_app.bat` (it installs dependencies and launches Streamlit).

## Run on macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Recommended end-to-end demo
1. In the sidebar, select **AG News test set with injected issues (demo)**.
2. Keep `Title` and `Description` selected as text columns and `Class Index` as the label column.
3. Click **Run data quality audit**. Explore Overview, Issues, Data profile and Deep learning checks.
4. Open **Preprocessing agent**. Review the proposed actions and run the agent. Inspect its before/after quality report and downstream model impact.
5. Open **Semantic duplicates**. The default record limit now includes the full injected demo dataset, including duplicate records appended near the end. Generate candidates, label pairs (`1` = same underlying news event, `0` = not duplicate), and train Logistic Regression.
6. Export the audit report, cleaned dataset, candidate pairs and classified pairs as needed.

## Semantic duplicate detection notes
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). Internet access is required on first use to download model weights; subsequent runs use the local cache.
- Candidate generation uses nearest-neighbour search with a cosine threshold. It is a candidate-generation stage, not exhaustive all-pairs comparison.
- Logistic Regression requires at least two reviewed pairs with both classes represented. This is only a minimum to enable training; review 20–50+ representative pairs for a more useful demonstration and use a separate held-out set for formal evaluation.
- Displayed training metrics are diagnostics, not held-out generalization performance.
- Predictions are recommendations. Human approval is required before deleting, merging or relabelling records.

## LLM review, semantic-duplicate benchmark and deployment
- **LLM review** (Semantic duplicates tab): Claude settles the candidate pairs that the normalisation rule and Logistic Regression cannot, names the duplicate pattern, and sends only low-confidence pairs to the human queue. Needs `ant auth login` or `ANTHROPIC_API_KEY`; without it, those pairs go to the human queue as before. Details: `SEMANTIC_DUPLICATES_LLM.md`.
- **Semantic-duplicate benchmark**: select **AG News semantic duplicate benchmark** in the sidebar. Build: `python scripts/build_semantic_dup_dataset.py`. Evaluate: `python scripts/evaluate_semantic_dups.py` (add `--llm on` to include the LLM). Results: `reports/semantic_dup_benchmark.md`.
- **REST API and Docker**: `uvicorn api.main:app --port 8000` (docs at `/docs`), or `docker compose up --build` for API plus UI. Strategy and sizing: `DEPLOYMENT_STRATEGY.md`.
- **Tests**: `python -m pytest tests` (offline, no API key needed).

## Runtime and troubleshooting
- CPU inference is supported; a GPU is not required. The full injected AG News set has 7,866 rows, so Sentence-BERT candidate generation may take several minutes on CPU. You can reduce the maximum-record slider if needed.
- Use Python 3.10 or 3.11 in a fresh virtual environment if dependency installation fails.
- PyTorch and Sentence-Transformers packages are large; allow time for installation.
- If the first semantic run cannot download the model, check internet access.
- If port 8501 is busy, run `python -m streamlit run app.py --server.port 8502`.
