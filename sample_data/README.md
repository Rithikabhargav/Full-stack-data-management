# `sample_data/`: datasets and ground truth

All files use the AG News columns `Class Index` (1 World, 2 Sports, 3 Business, 4 Sci/Tech), `Title`, `Description`.

| File | Rows | Purpose |
|---|---|---|
| `ag_news_test.csv` | 7,600 | Original AG News test set (clean reference): audit score 92.97, grade A |
| `ag_news_reference.csv` | 5,000 | Clean reference data used to measure downstream model impact after cleaning |
| `ag_news_dirty_sample.csv` | 7,866 | Test set with 266 injected rows and in-place flaws: audit score 86.16, grade B |
| `ag_news_dirty_truth.json` | | Row indices of every injected flaw, by type |
| `report_dirty_benchmark.md` / `.html` | | Audit report for the injected-flaw set |
| `ag_news_semantic_dup_sample.csv` | 3,460 | Semantic-duplicate benchmark: 3,000 untouched articles plus 460 rewritten copies |
| `ag_news_semantic_dup_pairs.csv` | 580 pairs | Gold pairs: `pair_id, row_a, row_b, label, pattern, text_a, text_b, split` (146 seed, 434 test) |
| `ag_news_semantic_dup_truth.json` | | Build metadata and the source and rewritten row for every pattern |

## Injected flaws (`ag_news_dirty_truth.json`)

| Flaw | Rows | Flaw | Rows |
|---|---|---|---|
| label_flip | 380 | html | 152 |
| missing_title | 228 | truncated | 114 |
| placeholder_title | 38 | invalid_label | 38 |
| missing_description | 152 | exact_duplicate | 152 |
| blank_description | 76 | near_duplicate | 76 |
| gibberish | 152 | conflicting_duplicate | 38 |
| typos | 152 | off_domain | 76 |

## Semantic-duplicate patterns (`ag_news_semantic_dup_pairs.csv`)

| Duplicate (label 1) | Pairs | Not duplicate (label 0) | Pairs |
|---|---|---|---|
| formatting_only | 30 | different_entity (team, company, country swapped) | 70 |
| wire_republish | 60 | different_facts (numbers, scores, direction changed) | 70 |
| paraphrase | 70 | related_topic (real articles, same class, cosine 0.55 to 0.78) | 120 |
| restructured | 60 | | |
| headline_rewrite | 50 | | |
| partial_content | 50 | | |

Rebuild with `python scripts/build_semantic_dup_dataset.py` (seed 42, reproducible).
