# `dq/`: core library

Everything the UI (`app.py`) and the API (`api/main.py`) do is implemented here, so both behave the same.

| Module | Responsibility | Main entry points |
|---|---|---|
| `profiler.py` | Statistical profile of a table: column types, missing and disguised-missing values, duplicates, near duplicates (TF-IDF cosine at least 0.9), label validity and balance, text artifacts, outliers, correlations | `profile_dataset`, `detect_text_columns`, `detect_label_column` |
| `text_utils.py` | Text repair (broken AG News HTML entities, tags, URLs), tokenisation, vocabulary, character n-gram features | `clean_text`, `tokenize`, `Vocab`, `char_ngram_matrix` |
| `models.py` | PyTorch model definitions | `NewsClassifier` (BiGRU), `CharAutoencoder` |
| `dl_checks.py` | Loads `artifacts/` and runs the deep learning checks | `DLChecker.label_noise`, `DLChecker.anomalies` |
| `recommender.py` | Issues with severity and fixes, dimension scores, overall score and grade, Markdown and HTML reports | `build_report`, `quality_scores`, `grade`, `to_markdown`, `to_html` |
| `cleaning.py` | One-shot rule-based cleaning with a step log | `apply_cleaning` |
| `agent.py` | Preprocessing agent: applies one action per issue, re-audits, rolls back if the score drops, respects a row-loss budget; downstream model impact | `PreprocessingAgent.run`, `downstream_impact` |
| `semantic.py` | Sentence-BERT embeddings, nearest-neighbour candidate pairs, pair features, Logistic Regression | `generate_semantic_candidates`, `train_duplicate_classifier`, `predict_duplicate_probability` |
| `llm_judge.py` | Claude duplicate judge (structured JSON output, prompt caching, decision cache) and the routing cascade rule, LR, LLM, human | `LLMDuplicateJudge`, `RoutingPolicy`, `route_pairs`, `routing_summary` |

## Example

```python
import pandas as pd
from dq.dl_checks import DLChecker
from dq.profiler import combined_text, profile_dataset
from dq.recommender import build_report

df = pd.read_csv("sample_data/ag_news_dirty_sample.csv")
cols, label = ["Title", "Description"], "Class Index"
checker = DLChecker("artifacts", device="cpu")
profile = profile_dataset(df, cols, label, valid_labels=[1, 2, 3, 4], vocab=checker.vocab)
texts = combined_text(df, cols).reset_index(drop=True)
report = build_report(profile, checker.label_noise(texts, df[label]), checker.anomalies(texts))
print(report["overall"], report["grade"])        # 86.16 B
```

The LLM judge needs `ANTHROPIC_API_KEY`; everything else runs offline once the Sentence-BERT weights are cached.
