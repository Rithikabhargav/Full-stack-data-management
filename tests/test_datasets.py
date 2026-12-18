"""UC-09 Bundled benchmark datasets are complete and internally consistent."""
import json
import os

import pandas as pd
import pytest

SAMPLE_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample_data")

DUP_PATTERNS = {"formatting_only", "wire_republish", "paraphrase", "restructured", "headline_rewrite",
                "partial_content"}
NOT_DUP_PATTERNS = {"different_entity", "different_facts", "related_topic"}


@pytest.fixture(scope="module")
def pairs():
    return pd.read_csv(os.path.join(SAMPLE_DATA, "ag_news_semantic_dup_pairs.csv"))


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(os.path.join(SAMPLE_DATA, "ag_news_semantic_dup_sample.csv"))


def test_injected_flaw_dataset_shape():
    df = pd.read_csv(os.path.join(SAMPLE_DATA, "ag_news_dirty_sample.csv"))
    assert df.shape == (7866, 3)
    assert list(df.columns) == ["Class Index", "Title", "Description"]


def test_injected_flaw_truth_indices_are_valid():
    with open(os.path.join(SAMPLE_DATA, "ag_news_dirty_truth.json"), encoding="utf-8") as f:
        truth = json.load(f)
    assert {"label_flip", "exact_duplicate", "near_duplicate", "invalid_label", "gibberish"} <= set(truth)
    for flaw, rows in truth.items():
        assert all(0 <= int(r) < 7866 for r in rows), flaw


def test_semantic_benchmark_sizes(pairs, sample):
    assert sample.shape == (3460, 3)
    assert len(pairs) == 580
    assert pairs["label"].value_counts().to_dict() == {1: 320, 0: 260}
    assert pairs["split"].value_counts().to_dict() == {"test": 434, "seed": 146}
    assert pairs["pair_id"].is_unique


def test_semantic_labels_match_patterns(pairs):
    assert set(pairs.loc[pairs.label == 1, "pattern"]) == DUP_PATTERNS
    assert set(pairs.loc[pairs.label == 0, "pattern"]) == NOT_DUP_PATTERNS


def test_semantic_pair_texts_match_the_rows(pairs, sample):
    text = (sample["Title"].fillna("") + " " + sample["Description"].fillna("")).str.strip()
    assert pairs[["row_a", "row_b"]].stack().between(0, len(sample) - 1).all()
    for _, p in pairs.sample(50, random_state=0).iterrows():
        assert p.text_a.strip() == text[p.row_a] and p.text_b.strip() == text[p.row_b]


def test_every_pattern_has_seed_and_test_pairs(pairs):
    per = pairs.groupby(["pattern", "split"]).size().unstack(fill_value=0)
    assert (per["seed"] > 0).all() and (per["test"] > 0).all()
