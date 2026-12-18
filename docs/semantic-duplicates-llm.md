# LLM review for semantic duplicates

## What changed

Before: Sentence-BERT finds candidate pairs, a person labels them (1 = duplicate, 0 = not), Logistic Regression learns from those labels, and every prediction still needs a person to approve it.

Now: each candidate pair is settled by the cheapest stage that can settle it safely, and only the leftovers reach a person.

| Stage | Settles | Why it is safe |
|---|---|---|
| Rule | Pairs identical after lower-casing and stripping punctuation | No judgement needed |
| Logistic Regression | Pairs it scores below 0.10 (configurable) as **not** duplicate | The LR is reliable at the clearly-different end |
| LLM (Claude) | Every other pair, up to a cost cap | Reads both texts, decides "same event or not", names the pattern and quotes the deciding detail |
| Human | LLM decisions below the chosen confidence, refusals, errors, pairs over the cap | Final say stays with a person |

The LR never auto-accepts duplicates by default. Its four features (cosine, token Jaccard, length ratio, exact match) cannot see that "Jets beat Colts 27-24" and "Jets beat Raiders 27-24" are different games, so on template-like news it is confidently wrong. The benchmark below shows this.

The human labels are reused twice: they train the LR, and up to 12 of them (balanced, spread across patterns) are sent to the LLM as examples of the labelling standard. LLM decisions can be copied back into the label table to retrain the LR, so the loop gets cheaper as it runs.

## Duplicate patterns the LLM names

Duplicates: `formatting_only`, `wire_republish` (different source tag, dateline, "UPDATE" prefix), `paraphrase`, `restructured` (sentences or attribution moved), `headline_rewrite`, `partial_content` (teaser or truncated copy).

Not duplicates: `different_entity` (same template, different team / company / country), `different_facts` (figures, score, direction or date changed), `follow_up` (later development), `related_topic`.

The app shows a "Duplicate patterns found" table, so a reviewer sees what kind of duplication the dataset has (for example mostly wire re-publishes) and not only how much.

## Files

| File | Purpose |
|---|---|
| `dq/semantic.py` | Candidate generation, pair features, LR training (moved out of `app.py` so the app, API and scripts share one copy) |
| `dq/llm_judge.py` | Claude judge, prompt, output schema, response cache, routing policy, pattern summary |
| `app.py` | Semantic duplicates tab: new "LLM review" section, human queue, pattern table, benchmark check |
| `scripts/build_semantic_dup_dataset.py` | Builds the semantic-duplicate benchmark |
| `scripts/evaluate_semantic_dups.py` | Runs the benchmark and writes `reports/semantic_dup_benchmark.md` |
| `tests/test_llm_judge.py` | 9 offline tests with a fake client (request shape, parsing, cache, refusals, routing) |

## LLM call details

- Official `anthropic` Python SDK, `client.beta.messages.create`, model `claude-opus-5-5` (override with `DQ_LLM_MODEL`), effort `low` (`DQ_LLM_EFFORT`), since this is short classification.
- Structured output (`output_config.format` JSON schema), so every reply parses into `pair_id, is_duplicate, pattern, confidence, evidence`. A pattern that contradicts the yes/no answer is treated as unsure and sent to a human.
- 8 pairs per request. The system prompt and examples are marked for prompt caching, so repeated batches pay a fraction for that prefix.
- Server-side refusal fallback is enabled (`fallbacks="default"`); a refusal that still comes back sends the batch to the human queue.
- Decisions are cached on disk by (prompt version, model, effort, examples, texts), so re-running the app or the benchmark does not pay twice.
- Credentials: `ant auth login` (browser sign-in), or set `ANTHROPIC_API_KEY`. Without credentials the app and API still work; everything the rule and LR cannot settle goes to the human queue.
- Article text is sent to the Anthropic API. Check that this is allowed for any non-public dataset.

Rough cost (an estimate from token counts, not a billed figure): about $0.003 to $0.004 per pair on Claude Opus 5.5 at low effort. Exact token usage for the benchmark run is in the Results section. A cheaper model can be set with `DQ_LLM_MODEL`; re-run the benchmark before trusting it.

## The semantic-duplicate benchmark dataset

Built like the injected-flaw AG News set: an untouched sample of 3,000 AG News test articles, followed by 460 appended rows, each derived from one base article with a known pattern.

| Pattern | Label | Pairs | How it is made |
|---|---|---|---|
| formatting_only | duplicate | 30 | case, spacing and punctuation changes |
| wire_republish | duplicate | 60 | source tag moved or changed, "UPDATE 1-" headline prefix, HTML entities decoded |
| paraphrase | duplicate | 70 | synonym rewrite (said to stated, company to firm, ...) |
| restructured | duplicate | 60 | sentence order rotated or attribution moved |
| headline_rewrite | duplicate | 50 | new headline built from the lead clause |
| partial_content | duplicate | 50 | headline plus the first 40 to 60% of the body and "..." |
| different_entity | not duplicate | 70 | the headline's country, city, company or team swapped for another of the same kind |
| different_facts | not duplicate | 70 | numbers changed, direction words flipped (rose/fell, won/lost), weekday changed |
| related_topic | not duplicate | 120 | two real base articles of the same class with cosine 0.55 to 0.78 |

Outputs in `sample_data/`:
- `ag_news_semantic_dup_sample.csv`: 3,460 rows, same columns as the other AG News files. It appears in the app's Data sidebar as **AG News semantic duplicate benchmark**.
- `ag_news_semantic_dup_truth.json`: pattern to list of `[source_row, injected_row]` (0-based CSV rows).
- `ag_news_semantic_dup_pairs.csv`: the 580 gold pairs with label, pattern and split. 146 `seed` pairs stand in for human-reviewed labels, 434 `test` pairs are held out.

Limits: the rewrites are rule-based, so some read awkwardly ("piling down the rushing yards"), and `related_topic` pairs are assumed to be different events rather than checked by hand. Rebuild with `python scripts/build_semantic_dup_dataset.py` (seed 42, reproducible).

## Results

From `reports/semantic_dup_benchmark.md` (run on 2026-12-13 with `--llm on`, Claude Opus 5.5 at low effort):

- Candidate generation at the app default (cosine 0.82, top 10) surfaces 93.8% of the true duplicate pairs (97.8% at 0.75), along with 122 of the 140 rewritten hard negatives. Candidate generation is not the bottleneck; telling look-alikes apart is.
- On the 434 held-out pairs, cosine alone gets 75.3% accuracy and the LR trained on the 146 seed labels gets 74.4%. On the hard negatives both mostly fail: `different_facts` 7.7% (cosine) and 23.1% (LR); `different_entity` 17.3% and 53.8%.
- The LLM judge alone gets **98.6% accuracy** (precision 0.976, recall 1.000). On `different_facts` and `different_entity` it is right 98.1% of the time.
- The full cascade (rule, then LR reject, then LLM, then human) settles **94.9% of pairs automatically** with 99.5% accuracy on those (0 false merges, 2 missed duplicates), and leaves **5.1%** (22 of 434) for a person. Without the LLM, 74.9% of pairs needed a person.
- Who decided: LLM 303 pairs, Logistic Regression 87, exact-text rule 22, human 22.
- LLM usage for the run: 55 requests, 94,472 input tokens, 32,974 output tokens and 213,462 prompt-cache read tokens; 325 pairs came from the local decision cache; 0 errors.

Re-run after any change of model, effort or prompt:

```bash
python scripts/evaluate_semantic_dups.py --llm on
```
