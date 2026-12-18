"""Evaluate semantic duplicate detection on the AG News semantic-duplicate benchmark.

Stage A  candidate generation: does Sentence-BERT nearest-neighbour search surface the gold duplicate
         pairs, and how many hard negatives does it surface with them?
Stage B  pair classification on the held-out test pairs:
           cosine threshold (0.82, the app default)
           Logistic Regression trained on the 'seed' pairs (stands in for the human-reviewed labels)
           LLM judge (Claude) with few-shot examples drawn from the seed pairs      [needs credentials]
           routed cascade: rule -> LR auto-reject -> LLM -> human                   [LLM part needs credentials]
         Reports precision / recall / F1 per method, accuracy per pattern, and the share of pairs that
         still need a human under each workflow.

LLM calls are cached in reports/llm_judge_cache.jsonl, so a re-run with the same settings costs nothing.

Usage:
  python scripts/evaluate_semantic_dups.py                 # no LLM (runs without credentials)
  python scripts/evaluate_semantic_dups.py --llm on        # needs ANTHROPIC_API_KEY or `ant auth login`
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from dq.llm_judge import (DEFAULT_EFFORT, DEFAULT_MODEL, DUPLICATE_PATTERNS, LLMDuplicateJudge,  # noqa: E402
                          RoutingPolicy, route_pairs, routing_summary, select_examples)
from dq.semantic import (generate_semantic_candidates, load_sentence_model, pair_cosine,  # noqa: E402
                         predict_duplicate_probability, train_duplicate_classifier)

DATA = os.path.join(ROOT, "sample_data", "ag_news_semantic_dup_sample.csv")
PAIRS = os.path.join(ROOT, "sample_data", "ag_news_semantic_dup_pairs.csv")
REPORTS = os.path.join(ROOT, "reports")


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision": p, "recall": r, "f1": f, "accuracy": float((tp + tn) / len(y)),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def candidate_stage(texts, gold, threshold, top_k, model):
    t0 = time.time()
    cand = generate_semantic_candidates(texts, threshold=threshold, top_k=top_k, model=model)
    keys = set(zip(cand.row_a, cand.row_b))
    g = gold.assign(found=[(min(a, b), max(a, b)) in keys for a, b in zip(gold.row_a, gold.row_b)])
    per = g.groupby("pattern").agg(pairs=("found", "size"), surfaced=("found", "sum")).reset_index()
    per["share_surfaced"] = per.surfaced / per.pairs
    gold_keys = {(min(a, b), max(a, b)) for a, b in zip(gold.row_a, gold.row_b)}
    return {"threshold": threshold, "top_k": top_k, "candidates": len(cand),
            "candidates_not_in_gold": int(sum(k not in gold_keys for k in keys)),
            "duplicate_recall": float(g[g.label == 1].found.mean()),
            "hard_negatives_surfaced": int(g[g.label == 0].found.sum()),
            "seconds": round(time.time() - t0, 1), "per_pattern": per}


def md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["on", "off"], default="on" if os.environ.get("ANTHROPIC_API_KEY") else "off")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=DEFAULT_EFFORT)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-llm-pairs", type=int, default=None, help="cap on pairs sent to the LLM (cost control)")
    ap.add_argument("--lr-reject-below", type=float, default=0.10)
    ap.add_argument("--cache", default=os.path.join(REPORTS, "llm_judge_cache.jsonl"))
    ap.add_argument("--skip-candidates", action="store_true", help="skip stage A (saves ~1 min on CPU)")
    args = ap.parse_args()
    os.makedirs(REPORTS, exist_ok=True)

    df = pd.read_csv(DATA)
    texts = (df["Title"].fillna("").astype(str) + " " + df["Description"].fillna("").astype(str)).str.strip().tolist()
    gold = pd.read_csv(PAIRS)
    seed, test = gold[gold.split == "seed"].copy(), gold[gold.split == "test"].copy()
    print(f"dataset {len(df):,} rows | gold pairs {len(gold)} (seed {len(seed)}, test {len(test)})")
    model = load_sentence_model()
    result = {"dataset_rows": len(df), "gold_pairs": len(gold), "seed_pairs": len(seed), "test_pairs": len(test)}

    # ---------------------------------------------------------------- stage A
    stage_a = []
    if not args.skip_candidates:
        for thr in (0.82, 0.75):
            s = candidate_stage(texts, gold, thr, 10, model)
            stage_a.append(s)
            print(f"candidates @ cos>={thr}: {s['candidates']:,} pairs, duplicate recall {s['duplicate_recall']:.3f}, "
                  f"hard negatives surfaced {s['hard_negatives_surfaced']} ({s['seconds']}s)")

    # ---------------------------------------------------------------- stage B
    for part in (seed, test):
        part["cosine_similarity"] = pair_cosine(part.text_a, part.text_b, model)
    y = test.label.to_numpy()
    methods = {}
    test["pred_cosine"] = (test.cosine_similarity >= 0.82).astype(int)
    methods["Cosine >= 0.82 (no review)"] = metrics(y, test.pred_cosine)

    clf = train_duplicate_classifier(seed.text_a, seed.text_b, seed.label, cosine=seed.cosine_similarity)
    test["lr_probability"] = predict_duplicate_probability(clf, test.text_a, test.text_b, test.cosine_similarity)
    test["pred_lr"] = (test.lr_probability >= 0.5).astype(int)
    methods["Logistic Regression (seed labels)"] = metrics(y, test.pred_lr)

    judge = None
    if args.llm == "on":
        examples = select_examples(seed[["text_a", "text_b", "label", "pattern"]], max_examples=12)
        judge = LLMDuplicateJudge(model=args.model, effort=args.effort, batch_size=args.batch_size,
                                  examples=examples, cache_path=args.cache)
        print(f"LLM judge: {args.model} (effort {args.effort}) on {len(test)} test pairs ...")
        verdicts = judge.judge(test, progress=lambda d, n: print(f"  {d}/{n}", end="\r"))
        test = test.join(verdicts)
        ok = test.llm_status == "ok"
        test["pred_llm"] = np.where(ok, test.llm_is_duplicate.fillna(False).astype(bool).astype(int), -1)
        if ok.any():
            methods["LLM judge, all pairs (decided only)"] = {
                **metrics(y[ok.to_numpy()], test.pred_llm[ok]), "undecided": int((~ok).sum())}
        result["llm_usage"] = vars(judge.usage)

    # routed cascade (LLM part only when the judge is on)
    policy = RoutingPolicy(lr_reject_below=args.lr_reject_below, max_llm_pairs=args.max_llm_pairs)
    base_cols = ["pair_id", "text_a", "text_b", "cosine_similarity"]
    routed = route_pairs(test[base_cols], policy=policy, lr_probability=test.lr_probability.to_numpy(), judge=judge)
    routed["label"], routed["pattern_true"] = test.label.to_numpy(), test.pattern.to_numpy()
    summ = routing_summary(routed)
    auto = routed[routed.decided_by != "human"]
    auto_pred = (auto.decision == "duplicate").astype(int)
    name = "Cascade: rule + LR reject + LLM" if judge else "Cascade without LLM: rule + LR reject, rest to human"
    methods[name] = {**(metrics(auto.label.to_numpy(), auto_pred) if len(auto) else {}),
                     "automated_pairs": len(auto), "human_review_rate": summ["human_review_rate"]}
    result["routing"] = summ

    # per-pattern accuracy
    rows = []
    for pat, g in test.groupby("pattern"):
        r = {"pattern": pat, "label": "duplicate" if pat in DUPLICATE_PATTERNS else "not duplicate", "pairs": len(g),
             "mean_cosine": float(g.cosine_similarity.mean()),
             "cosine_acc": float((g.pred_cosine == g.label).mean()), "lr_acc": float((g.pred_lr == g.label).mean())}
        if judge is not None:
            ok = g.llm_status == "ok"
            r["llm_acc"] = float((g.pred_llm[ok] == g.label[ok]).mean()) if ok.any() else float("nan")
        rr = routed[routed.pattern_true == pat]
        r["to_human"] = float((rr.decided_by == "human").mean())
        rows.append(r)
    per_pattern = pd.DataFrame(rows)

    # ---------------------------------------------------------------- report
    mt = pd.DataFrame([{"method": k, **{m: v.get(m) for m in ("precision", "recall", "f1", "accuracy")},
                        "needs_human": v.get("human_review_rate", 0.0)} for k, v in methods.items()])
    result["methods"] = methods
    result["per_pattern"] = per_pattern.to_dict(orient="records")
    result["stage_a"] = [{k: v for k, v in s.items() if k != "per_pattern"} for s in stage_a]

    lines = ["# Semantic duplicate benchmark (AG News)", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/evaluate_semantic_dups.py`.", "",
             f"Dataset: `sample_data/ag_news_semantic_dup_sample.csv`, {len(df):,} rows. Gold pairs: {len(gold)} "
             f"({int(gold.label.sum())} duplicate, {int((gold.label == 0).sum())} not duplicate); "
             f"{len(seed)} seed pairs stand in for human-reviewed labels, {len(test)} test pairs are held out.", ""]
    if stage_a:
        lines += ["## Stage A: candidate generation (Sentence-BERT, top-10 neighbours)", ""]
        for s in stage_a:
            lines += [f"Cosine threshold {s['threshold']}: {s['candidates']:,} candidate pairs, "
                      f"duplicate recall {s['duplicate_recall']:.3f}, {s['hard_negatives_surfaced']} hard negatives "
                      f"surfaced, {s['candidates_not_in_gold']:,} candidates between unlabelled base rows.", "",
                      md_table(s["per_pattern"]), ""]
    lines += ["## Stage B: classifying the held-out test pairs", "", md_table(mt), "",
              "Cascade metrics cover only the pairs it decided automatically; `needs_human` is the share left "
              "for a reviewer.", "", "### Accuracy by pattern", "", md_table(per_pattern), ""]
    if judge is None:
        lines += ["The LLM judge was not run (no API credentials in this environment). Re-run with `--llm on` "
                  "after `ant auth login` or setting `ANTHROPIC_API_KEY`.", ""]
    else:
        u = judge.usage
        lines += [f"LLM usage: {u.requests} requests, {u.input_tokens:,} input tokens, {u.output_tokens:,} output "
                  f"tokens, {u.cache_read_input_tokens:,} cache-read tokens, {u.cached_pairs} pairs served from "
                  f"the local cache. Errors: {len(u.errors)}.", ""]
    with open(os.path.join(REPORTS, "semantic_dup_benchmark.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(REPORTS, "semantic_dup_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    routed.to_csv(os.path.join(REPORTS, "semantic_dup_test_routing.csv"), index=False)
    print("\n" + md_table(mt) + "\n\n" + md_table(per_pattern))
    print("\nwrote reports/semantic_dup_benchmark.md, .json and semantic_dup_test_routing.csv")


if __name__ == "__main__":
    main()
