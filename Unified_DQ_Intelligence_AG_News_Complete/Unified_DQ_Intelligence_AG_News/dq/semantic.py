"""Semantic duplicate detection shared by the Streamlit app, the FastAPI service and the evaluation script.

Pipeline: Sentence-BERT embeddings -> cosine nearest-neighbour candidate pairs -> pair features ->
Logistic Regression trained on human-reviewed pairs. The LLM adjudicator in ``dq.llm_judge`` sits on
top of this and only sees the pairs the cheaper stages cannot settle.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_SENTENCE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FEATURE_NAMES = ["cosine_similarity", "token_jaccard", "length_ratio", "exact_match"]
_NORMALISE = re.compile(r"[^a-z0-9 ]+")


@lru_cache(maxsize=2)
def load_sentence_model(model_name: str = DEFAULT_SENTENCE_MODEL):
    from sentence_transformers import SentenceTransformer  # heavy import, keep it lazy
    return SentenceTransformer(model_name)


def normalise(text) -> str:
    """Lower-case, strip punctuation and collapse whitespace (used for exact-after-normalisation matches)."""
    return " ".join(_NORMALISE.sub(" ", str(text).lower()).split())


def encode(texts, model=None, batch_size: int = 64, show_progress_bar: bool = False) -> np.ndarray:
    model = model or load_sentence_model()
    return model.encode([str(t) for t in texts], convert_to_numpy=True, normalize_embeddings=True,
                        show_progress_bar=show_progress_bar, batch_size=batch_size)


def duplicate_pair_features(text_a, text_b, cosine_similarity) -> list[float]:
    a, b = str(text_a).lower().strip(), str(text_b).lower().strip()
    ta, tb = set(a.split()), set(b.split())
    union = ta | tb
    jaccard = len(ta & tb) / len(union) if union else 0.0
    length_ratio = min(len(a), len(b)) / max(len(a), len(b), 1)
    return [float(cosine_similarity), jaccard, length_ratio, float(a == b)]


def pair_cosine(text_a, text_b, model=None) -> np.ndarray:
    """Cosine similarity for aligned lists of texts (row i of A against row i of B)."""
    text_a, text_b = list(text_a), list(text_b)
    vec = encode(text_a + text_b, model)
    n = len(text_a)
    return np.sum(vec[:n] * vec[n:], axis=1)


def feature_matrix(text_a, text_b, cosine) -> np.ndarray:
    return np.asarray([duplicate_pair_features(a, b, s) for a, b, s in zip(text_a, text_b, cosine)], dtype=float)


def generate_semantic_candidates(texts, threshold: float = 0.82, top_k: int = 10, model=None,
                                 show_progress_bar: bool = False) -> pd.DataFrame:
    """Nearest-neighbour candidate pairs above a cosine threshold. ``row_a``/``row_b`` are positions in ``texts``."""
    cleaned = [str(x).strip() if pd.notna(x) else "" for x in texts]
    valid = [i for i, x in enumerate(cleaned) if x]
    if len(valid) < 2:
        raise ValueError("At least two non-empty text records are required.")
    vectors = encode([cleaned[i] for i in valid], model, show_progress_bar=show_progress_bar)
    k = min(int(top_k) + 1, len(valid))
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=-1).fit(vectors)
    distances, indices = nn.kneighbors(vectors)
    rows, seen = [], set()
    for i, (neighbours, dists) in enumerate(zip(indices, distances)):
        for j_local, dist in zip(neighbours[1:], dists[1:]):
            a, b = sorted((valid[i], valid[int(j_local)]))
            score = float(1.0 - dist)
            if a == b or score < threshold or (a, b) in seen:
                continue
            seen.add((a, b))
            rows.append({"row_a": a, "row_b": b, "cosine_similarity": score,
                         "text_a": cleaned[a], "text_b": cleaned[b]})
    out = pd.DataFrame(rows, columns=["row_a", "row_b", "cosine_similarity", "text_a", "text_b"])
    if len(out):
        out = out.sort_values("cosine_similarity", ascending=False).reset_index(drop=True)
    return out


def train_duplicate_classifier(text_a, text_b, labels, cosine=None, model=None) -> Pipeline:
    """Logistic Regression on the four pair features, trained from human-reviewed labels (1 = duplicate)."""
    y = np.asarray(labels, dtype=int)
    if len(y) < 2 or y.min() == y.max():
        raise ValueError("Need reviewed examples from both classes to train.")
    if cosine is None:
        cosine = pair_cosine(text_a, text_b, model)
    clf = Pipeline([("scale", StandardScaler()),
                    ("logistic", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))])
    clf.fit(feature_matrix(text_a, text_b, cosine), y)
    return clf


def predict_duplicate_probability(clf, text_a, text_b, cosine) -> np.ndarray:
    return clf.predict_proba(feature_matrix(text_a, text_b, cosine))[:, 1]
