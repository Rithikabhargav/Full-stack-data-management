"""Shared fixtures for the test suite.

Fast tests run offline with no model downloads: they use a small hand-made dataset and a deterministic
bag-of-words stand-in for Sentence-BERT. Tests marked `slow` load the real models and the bundled AG News
files; run them with `python -m pytest -m slow` (about five minutes on a laptop CPU).
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SAMPLE_DATA = os.path.join(ROOT, "sample_data")
ARTIFACTS = os.path.join(ROOT, "artifacts")


class FakeSentenceModel:
    """Deterministic stand-in for SentenceTransformer.encode: hashed bag of words, L2-normalised.

    Texts that share most of their words get a high cosine similarity, unrelated texts a low one,
    which is all the candidate-generation and classifier code needs to be exercised offline.
    """

    dim = 256

    def encode(self, texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True,
               convert_to_numpy=True, **_):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", str(t).lower()):
                out[i, sum(map(ord, w)) * 2654435761 % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def fake_model():
    return FakeSentenceModel()


@pytest.fixture
def dirty_df():
    """A 14-row news-style table with known problems planted in it."""
    base = [
        ("Oil prices rise as supply fears grow in global markets this week", 3),
        ("Local team wins the championship after a dramatic overtime final game", 2),
        ("New smartphone chip promises longer battery life for most users", 4),
        ("Leaders meet to discuss trade and climate policy at the summit", 1),
        ("Stocks close higher after the central bank holds interest rates steady", 3),
        ("Star striker signs a record contract with the European football club", 2),
        ("Researchers unveil a faster method for training language models", 4),
        ("Election results delayed as officials recount ballots in two regions", 1),
    ]
    rows = list(base)
    rows.append(base[0])                                                   # exact duplicate row
    rows.append((base[1][0], 3))                                           # same text, conflicting label
    rows.append(("N/A", 4))                                                # disguised missing text
    rows.append(("Tech firm reports record quarterly profit &quot;again&quot; #39;s", 9))  # artifacts + invalid label
    rows.append(("Short", 1))                                              # truncated text
    rows.append((None, 2))                                                 # missing text
    return pd.DataFrame(rows, columns=["Description", "Class Index"])


@pytest.fixture
def clean_df(dirty_df):
    return dirty_df.iloc[:8].reset_index(drop=True)


def pytest_collection_modifyitems(config, items):
    """Skip slow tests automatically when the model artifacts are not present."""
    if os.path.exists(os.path.join(ARTIFACTS, "classifier.pt")):
        return
    skip = pytest.mark.skip(reason="model artifacts not found")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
