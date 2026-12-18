"""UC-06 Semantic duplicate candidates (Sentence-BERT + cosine) and UC-07 the Logistic Regression pair classifier.

Uses the offline FakeSentenceModel from conftest.py, so no model download is needed.
"""
import numpy as np
import pandas as pd

from dq import semantic

TEXTS = [
    "Oil prices rise as supply fears grow in global markets",
    "Global oil prices rise as fears over supply grow in markets",   # paraphrase of 0
    "Local team wins the championship after overtime",
    "Researchers unveil a faster way to train language models",
    "Election results delayed as officials recount ballots",
]


def test_normalise_ignores_case_and_punctuation():
    assert semantic.normalise("  Hello, WORLD!! ") == semantic.normalise("hello world")


def test_pair_features():
    exact = semantic.duplicate_pair_features("A b c", " a b c ", 1.0)
    assert dict(zip(semantic.FEATURE_NAMES, exact)) == {"cosine_similarity": 1.0, "token_jaccard": 1.0,
                                                         "length_ratio": exact[2], "exact_match": 1.0}
    other = semantic.duplicate_pair_features("a b", "c d e f", 0.1)
    assert other[1] == 0.0 and other[3] == 0.0 and 0 < other[2] <= 1


def test_candidates_find_the_paraphrase_only(fake_model):
    cand = semantic.generate_semantic_candidates(TEXTS, threshold=0.6, top_k=3, model=fake_model)
    pairs = set(zip(cand["row_a"], cand["row_b"]))
    assert (0, 1) in pairs
    assert len(pairs) == 1
    assert (cand["cosine_similarity"] >= 0.6).all()


def test_candidates_empty_when_nothing_similar(fake_model):
    cand = semantic.generate_semantic_candidates(TEXTS[2:], threshold=0.95, top_k=2, model=fake_model)
    assert cand.empty


def test_classifier_learns_from_reviewed_pairs(fake_model):
    a = ["Oil prices rise sharply", "Team wins the final", "Stocks fall on rate fears", "New phone released today",
         "Rain expected this weekend", "Bank cuts interest rates"]
    b = ["Oil prices sharply rise", "Team wins final game", "Election held in spring", "Chef opens new restaurant",
         "Rain is expected this weekend", "Museum opens new wing"]
    labels = [1, 1, 0, 0, 1, 0]
    clf = semantic.train_duplicate_classifier(a, b, labels, model=fake_model)
    cos = semantic.pair_cosine(a, b, model=fake_model)
    prob = semantic.predict_duplicate_probability(clf, pd.Series(a), pd.Series(b), cos)
    assert prob.shape == (6,)
    assert np.all((prob >= 0) & (prob <= 1))
    assert prob[[0, 1, 4]].min() > prob[[2, 3, 5]].max()
