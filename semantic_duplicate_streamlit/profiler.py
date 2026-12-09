import io
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sentence_transformers import SentenceTransformer

def load_dataset(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    if name.endswith(".parquet"):
        return pd.read_parquet(file)
    raise ValueError("Unsupported file format.")

def generate_candidates(texts, model_name, threshold=0.80, top_k=10):
    cleaned = [str(t).strip() if pd.notna(t) else "" for t in texts]
    valid_indices = [i for i, t in enumerate(cleaned) if t]
    if len(valid_indices) < 2:
        raise ValueError("At least two non-empty text records are required.")
    model = SentenceTransformer(model_name)
    vectors = model.encode(
        [cleaned[i] for i in valid_indices],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )
    k = min(int(top_k) + 1, len(valid_indices))
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
    nn.fit(vectors)
    distances, indices = nn.kneighbors(vectors)
    rows = []
    seen = set()
    for local_i, neighbours in enumerate(indices):
        original_i = valid_indices[local_i]
        for local_j, distance in zip(neighbours[1:], distances[local_i][1:]):
            original_j = valid_indices[int(local_j)]
            a, b = sorted((original_i, original_j))
            score = float(1.0 - distance)
            if a == b or score < threshold or (a, b) in seen:
                continue
            seen.add((a, b))
            rows.append({
                "row_a": a, "row_b": b, "cosine_similarity": score,
                "text_a": cleaned[a], "text_b": cleaned[b]
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values("cosine_similarity", ascending=False).reset_index(drop=True)
    return result, vectors

def pair_features(text_a, text_b, similarity=None):
    a, b = str(text_a).lower().strip(), str(text_b).lower().strip()
    if similarity is None:
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        vec = model.encode([a, b], normalize_embeddings=True)
        similarity = float(np.dot(vec[0], vec[1]))
    tokens_a, tokens_b = set(a.split()), set(b.split())
    union = tokens_a | tokens_b
    jaccard = len(tokens_a & tokens_b) / len(union) if union else 0.0
    length_ratio = min(len(a), len(b)) / max(len(a), len(b), 1)
    exact_match = float(a == b)
    return [float(similarity), jaccard, length_ratio, exact_match]

FEATURE_NAMES = ["cosine_similarity", "token_jaccard", "length_ratio", "exact_match"]

def train_duplicate_classifier(labels_df):
    required = {"text_a", "text_b", "duplicate"}
    missing = required - set(labels_df.columns)
    if missing:
        raise ValueError("Label file must contain columns: text_a, text_b, duplicate. Missing: " + ", ".join(sorted(missing)))
    data = labels_df.dropna(subset=["text_a", "text_b", "duplicate"]).copy()
    data["duplicate"] = pd.to_numeric(data["duplicate"], errors="coerce")
    data = data[data["duplicate"].isin([0, 1])]
    if data["duplicate"].nunique() != 2:
        raise ValueError("Logistic Regression requires both classes: duplicate=1 and duplicate=0.")
    if len(data) < 10:
        raise ValueError("Please provide at least 10 labelled pairs, including both classes. More examples are recommended.")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vecs = model.encode(
        data["text_a"].astype(str).tolist() + data["text_b"].astype(str).tolist(),
        convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    n = len(data)
    sims = np.sum(vecs[:n] * vecs[n:], axis=1)
    X = np.array([
        pair_features(a, b, s)
        for a, b, s in zip(data["text_a"], data["text_b"], sims)
    ], dtype=float)
    y = data["duplicate"].astype(int).to_numpy()
    clf = Pipeline([
        ("scale", StandardScaler()),
        ("logistic", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    ])
    clf.fit(X, y)
    train_pred = clf.predict(X)
    metrics = {
        "n_pairs": len(y),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "train_precision": float(precision_score(y, train_pred, zero_division=0)),
        "train_recall": float(recall_score(y, train_pred, zero_division=0)),
        "train_f1": float(f1_score(y, train_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, train_pred).tolist()
    }
    return clf, metrics, X

def predict_candidates(clf, candidates):
    if candidates.empty:
        return candidates.copy()
    X = np.array([
        pair_features(a, b, s)
        for a, b, s in zip(candidates["text_a"], candidates["text_b"], candidates["cosine_similarity"])
    ], dtype=float)
    out = candidates.copy()
    out["duplicate_probability"] = clf.predict_proba(X)[:, 1]
    out["prediction"] = np.where(clf.predict(X) == 1, "Duplicate", "Not duplicate")
    return out

def make_label_template(candidates):
    if candidates.empty:
        return pd.DataFrame(columns=["text_a", "text_b", "duplicate"])
    template = candidates[["text_a", "text_b"]].copy()
    template["duplicate"] = ""
    return template
