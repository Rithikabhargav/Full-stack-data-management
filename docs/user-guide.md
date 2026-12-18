# User guide

## What is integrated

This application combines the original DQ-Recommender and the semantic duplicate detection workflow in one Streamlit application. Both use the **same dataset selected in the Data sidebar**. The AG News injected-flaw benchmark is the default demo source.

### Integrated modules

1. **Statistical profiler**: completeness, uniqueness, validity, sparsity, class balance, text artifacts, outliers and duplicates.
2. **BiGRU label auditor**: flags likely incorrect AG News topic labels.
3. **Character autoencoder**: detects garbled or off-domain text.
4. **Semantic duplicate detection**: Sentence-BERT embeddings, cosine nearest-neighbour candidate generation, interactive human review and Logistic Regression.
5. **Recommendation engine**: prioritises issues and recommends corrective actions.
6. **Preprocessing agent**: applies permitted actions step by step, re-audits and optionally measures downstream model impact.

## Run the unified demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first semantic duplicate run downloads `sentence-transformers/all-MiniLM-L6-v2` if it is not already cached. CPU execution is supported.

## Recommended demonstration sequence

1. In the sidebar, select **AG News test set with injected issues (demo)**.
2. Keep `Title` and `Description` as text columns and `Class Index` as the label column.
3. Run **Run data quality audit**. Present the quality score, issue list, BiGRU findings and anomaly findings.
4. Open **Semantic duplicates**. Use the combined title + description field, start with 3,000 records for a responsive live demo, and generate candidates.
5. Review candidate pairs and label examples as `1` (same underlying news story) or `0` (different stories). The labels are held in the current Streamlit session; no CSV re-upload is required.
6. Train Logistic Regression. It can technically train with two reviewed examples from both classes, but that is only a functional demonstration. For credible classification, collect at least 20–50 representative labels and evaluate on a separate held-out set.
7. Return to **Issues** and **Preprocessing agent**. Run the agent, review which changes were applied or rolled back, and compare the before/after quality score and downstream model impact.
8. Download the report, cleaned dataset, candidate pairs and classified pairs as needed.

## AG News benchmark included

- Original AG News test set: **7,600 rows**
- Injected-flaw demo dataset: **7,866 rows**
- Injected rows added: **266**
- Existing ground-truth file: `sample_data/ag_news_dirty_truth.json`
- Existing benchmark report: `sample_data/report_dirty_benchmark.md`

The benchmark report records a baseline quality score of **86.1/100** and documents injected issues including missing values, invalid labels, label flips, markup/encoding artifacts, gibberish, truncation, exact duplicates, near duplicates and conflicting duplicates. These are precomputed benchmark results from the original DQ-Recommender project, not a fresh run of the combined application.

## Important evaluation notes

- The semantic duplicate page uses the same selected dataset as the DQ audit; it does not ask the user to upload AG News a second time.
- Candidate generation is approximate: nearest-neighbour top-k and cosine threshold settings affect recall. Lowering the threshold increases candidates and review workload.
- Logistic Regression is trained from human-reviewed pairs. A tiny label set is not a reliable generalisation test. Report held-out precision, recall, F1 and a confusion matrix for formal evaluation.
- Training-set F1 is displayed only as a diagnostic and must not be presented as test performance.
- Predictions are recommendations. Keep human approval before deleting, merging or relabelling records.
- The existing preprocessing agent's exact/near duplicate cleanup and the semantic duplicate classifier are complementary. Review semantic candidates before deciding whether two news articles should be merged or retained as distinct coverage of the same event.

## Troubleshooting

- CPU inference is supported; a GPU is not required. Sentence-BERT candidate generation on the full 7,866-row set can take a few minutes on CPU; lower the maximum-record slider for a faster demo.
- Use Python 3.10 or 3.11 in a fresh virtual environment if dependency installation fails. PyTorch and Sentence-Transformers are large downloads.
- The first semantic run downloads `all-MiniLM-L6-v2`; it needs internet access once, then uses the local cache.
- If port 8501 is busy: `python -m streamlit run app.py --server.port 8502`.
- "No working Anthropic credentials": set `ANTHROPIC_API_KEY` and restart the app, or continue without the LLM; undecided pairs go to the human queue. `python scripts/check_llm.py` tests a key.
