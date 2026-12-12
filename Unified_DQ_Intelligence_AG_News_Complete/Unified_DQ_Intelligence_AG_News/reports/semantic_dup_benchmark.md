# Semantic duplicate benchmark (AG News)

Generated 2026-12-09 19:57 by `scripts/evaluate_semantic_dups.py`.

Dataset: `sample_data/ag_news_semantic_dup_sample.csv`, 3,460 rows. Gold pairs: 580 (320 duplicate, 260 not duplicate); 146 seed pairs stand in for human-reviewed labels, 434 test pairs are held out.

## Stage A: candidate generation (Sentence-BERT, top-10 neighbours)

Cosine threshold 0.82: 494 candidate pairs, duplicate recall 0.938, 122 hard negatives surfaced, 72 candidates between unlabelled base rows.

| pattern | pairs | surfaced | share_surfaced |
|---|---|---|---|
| different_entity | 70 | 56 | 0.800 |
| different_facts | 70 | 66 | 0.943 |
| formatting_only | 30 | 30 | 1.000 |
| headline_rewrite | 50 | 33 | 0.660 |
| paraphrase | 70 | 70 | 1.000 |
| partial_content | 50 | 48 | 0.960 |
| related_topic | 120 | 0 | 0.000 |
| restructured | 60 | 60 | 1.000 |
| wire_republish | 60 | 59 | 0.983 |

Cosine threshold 0.75: 667 candidate pairs, duplicate recall 0.978, 139 hard negatives surfaced, 215 candidates between unlabelled base rows.

| pattern | pairs | surfaced | share_surfaced |
|---|---|---|---|
| different_entity | 70 | 66 | 0.943 |
| different_facts | 70 | 70 | 1.000 |
| formatting_only | 30 | 30 | 1.000 |
| headline_rewrite | 50 | 44 | 0.880 |
| paraphrase | 70 | 70 | 1.000 |
| partial_content | 50 | 49 | 0.980 |
| related_topic | 120 | 3 | 0.025 |
| restructured | 60 | 60 | 1.000 |
| wire_republish | 60 | 60 | 1.000 |

## Stage B: classifying the held-out test pairs

| method | precision | recall | f1 | accuracy | needs_human |
|---|---|---|---|---|---|
| Cosine >= 0.82 (no review) | 0.711 | 0.933 | 0.807 | 0.753 | 0.000 |
| Logistic Regression (seed labels) | 0.751 | 0.804 | 0.777 | 0.744 | 0.000 |
| Cascade without LLM: rule + LR reject, rest to human | 1.000 | 0.917 | 0.957 | 0.982 | 0.749 |

Cascade metrics cover only the pairs it decided automatically; `needs_human` is the share left for a reviewer.

### Accuracy by pattern

| pattern | label | pairs | mean_cosine | cosine_acc | lr_acc | to_human |
|---|---|---|---|---|---|---|
| different_entity | not duplicate | 52 | 0.868 | 0.173 | 0.538 | 1.000 |
| different_facts | not duplicate | 52 | 0.943 | 0.077 | 0.231 | 1.000 |
| formatting_only | duplicate | 22 | 0.987 | 1.000 | 1.000 | 0.000 |
| headline_rewrite | duplicate | 38 | 0.844 | 0.658 | 0.342 | 0.947 |
| paraphrase | duplicate | 52 | 0.957 | 1.000 | 0.731 | 1.000 |
| partial_content | duplicate | 38 | 0.891 | 0.947 | 0.947 | 1.000 |
| related_topic | not duplicate | 90 | 0.615 | 1.000 | 1.000 | 0.056 |
| restructured | duplicate | 45 | 0.968 | 1.000 | 0.956 | 1.000 |
| wire_republish | duplicate | 45 | 0.945 | 0.978 | 0.911 | 1.000 |

The LLM judge was not run (no API credentials in this environment). Re-run with `--llm on` after `ant auth login` or setting `ANTHROPIC_API_KEY`.
