import streamlit as st
import pandas as pd
from pathlib import Path
from profiler import (
    load_dataset, generate_candidates, train_duplicate_classifier,
    predict_candidates, make_label_template
)

st.set_page_config(page_title="Semantic Duplicate Profiler", page_icon="🔎", layout="wide")
st.title("Semantic Duplicate Detection")
st.caption("Sentence-BERT → Cosine Similarity → Human Review → Logistic Regression")

with st.sidebar:
    st.header("Model configuration")
    model_name = st.text_input(
        "Sentence-Transformer model",
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    threshold = st.slider("Candidate cosine threshold", 0.50, 1.00, 0.80, 0.01)
    top_k = st.slider("Nearest neighbours per record", 2, 30, 10)
    max_rows = st.number_input(
        "Maximum rows to process", min_value=50, max_value=20000,
        value=3000, step=50
    )
    st.caption("Nearest-neighbour candidate generation avoids a full all-pairs matrix.")

uploaded = st.file_uploader("Upload records (CSV, Excel or Parquet)", type=["csv", "xlsx", "xls", "parquet"])
use_sample = st.checkbox("Use included sample complaints", value=uploaded is None)

if uploaded is not None:
    try:
        df = load_dataset(uploaded)
    except Exception as exc:
        st.error(f"Could not read dataset: {exc}")
        st.stop()
elif use_sample:
    df = pd.read_csv(Path(__file__).parent / "sample_complaints.csv")
else:
    st.info("Upload a dataset or select the sample dataset.")
    st.stop()

if len(df) > int(max_rows):
    st.warning(f"Processing the first {int(max_rows):,} of {len(df):,} rows.")
    df = df.head(int(max_rows)).copy()

st.subheader("1. Select the text field")
text_columns = [
    c for c in df.columns
    if df[c].dtype == "object" or pd.api.types.is_string_dtype(df[c])
]
if not text_columns:
    st.error("No text columns were found.")
    st.stop()

default_col = text_columns.index("complaint") if "complaint" in text_columns else 0
text_col = st.selectbox("Text column", text_columns, index=default_col)
st.write(f"**Rows:** {len(df):,} · **Columns:** {len(df.columns)}")
st.dataframe(df.head(8), use_container_width=True)

# Keep the generated candidates and labels in Streamlit session state.
current_signature = (getattr(uploaded, "name", "sample") if uploaded is not None else "sample", text_col)
if st.session_state.get("data_signature") != current_signature:
    for key in ["candidates", "label_table", "duplicate_model", "duplicate_metrics", "classified"]:
        st.session_state.pop(key, None)
    st.session_state["data_signature"] = current_signature

if st.button("Generate semantic candidates", type="primary"):
    texts = df[text_col].fillna("").astype(str).tolist()
    with st.spinner("Loading Sentence-BERT and generating candidate pairs. First run may download the model."):
        try:
            candidates, embeddings = generate_candidates(
                texts, model_name=model_name, threshold=threshold, top_k=top_k
            )
            st.session_state["candidates"] = candidates
            st.session_state["embedding_dimensions"] = embeddings.shape[1]
            st.session_state["label_table"] = make_label_template(candidates)
            st.session_state.pop("duplicate_model", None)
            st.session_state.pop("duplicate_metrics", None)
            st.session_state.pop("classified", None)
        except Exception as exc:
            st.error(f"Candidate generation failed: {exc}")
            st.stop()

if "candidates" not in st.session_state:
    st.info("Generate semantic candidates to continue.")
    st.stop()

candidates = st.session_state["candidates"]
st.subheader("2. Candidate pairs")
m1, m2, m3 = st.columns(3)
m1.metric("Candidate pairs", f"{len(candidates):,}")
m2.metric("Embedding dimensions", st.session_state.get("embedding_dimensions", "—"))
m3.metric("Cosine threshold", f"{threshold:.2f}")

if candidates.empty:
    st.warning("No candidate pairs met the threshold. Lower the threshold or increase nearest neighbours.")
    st.stop()

st.dataframe(
    candidates[["row_a", "row_b", "cosine_similarity", "text_a", "text_b"]],
    use_container_width=True
)
st.download_button(
    "Download candidate pairs (optional)",
    candidates.to_csv(index=False).encode("utf-8"),
    file_name="semantic_candidate_pairs.csv",
    mime="text/csv"
)

st.divider()
st.subheader("3. Human review — label the candidate pairs")
st.write(
    "Review each pair and select whether both records represent the same underlying incident. "
    "These labels are retained in this Streamlit session and passed directly to Logistic Regression. "
    "No separate CSV upload is required."
)

label_table = st.session_state["label_table"].copy()
label_table.insert(0, "pair_id", range(1, len(label_table) + 1))
edited = st.data_editor(
    label_table,
    use_container_width=True,
    hide_index=True,
    disabled=["pair_id", "text_a", "text_b"],
    column_config={
        "pair_id": st.column_config.NumberColumn("Pair", format="%d"),
        "text_a": st.column_config.TextColumn("Record A", width="large"),
        "text_b": st.column_config.TextColumn("Record B", width="large"),
        "duplicate": st.column_config.SelectboxColumn(
            "Your label",
            help="Choose Duplicate or Not duplicate for each pair.",
            options=["", "1", "0"],
            required=False
        )
    },
    key="review_editor"
)
# Save edits to session state without the display-only pair_id column.
st.session_state["label_table"] = edited[["text_a", "text_b", "duplicate"]].copy()

labels = st.session_state["label_table"].copy()
labels["duplicate"] = labels["duplicate"].astype(str).str.strip()
labelled = labels[labels["duplicate"].isin(["0", "1"])].copy()
positive = int((labelled["duplicate"] == "1").sum())
negative = int((labelled["duplicate"] == "0").sum())

a, b, c = st.columns(3)
a.metric("Reviewed pairs", len(labelled))
b.metric("Duplicates (1)", positive)
c.metric("Not duplicates (0)", negative)

st.download_button(
    "Download reviewed labels (optional backup)",
    labels.to_csv(index=False).encode("utf-8"),
    file_name="reviewed_duplicate_labels.csv",
    mime="text/csv"
)

st.subheader("4. Train Logistic Regression")
st.caption("Training requires at least 10 reviewed pairs and examples from both classes. More labelled pairs are strongly recommended.")

if st.button("Train Logistic Regression", type="primary", disabled=(len(labelled) < 10 or positive == 0 or negative == 0)):
    with st.spinner("Training the classifier using your reviewed labels..."):
        try:
            train_data = labelled.copy()
            train_data["duplicate"] = train_data["duplicate"].astype(int)
            model, metrics, _ = train_duplicate_classifier(train_data)
            st.session_state["duplicate_model"] = model
            st.session_state["duplicate_metrics"] = metrics
            st.session_state["classified"] = predict_candidates(model, candidates)
            st.success("Logistic Regression trained successfully.")
        except Exception as exc:
            st.error(f"Training failed: {exc}")

if len(labelled) < 10:
    st.info(f"Label {10 - len(labelled)} more pair(s) to reach the minimum of 10.")
elif positive == 0 or negative == 0:
    st.warning("Please label at least one pair in each class: 1 = Duplicate and 0 = Not duplicate.")

if "duplicate_model" in st.session_state:
    metrics = st.session_state["duplicate_metrics"]
    st.subheader("5. Classification results")
    x1, x2, x3 = st.columns(3)
    x1.metric("Training pairs", metrics["n_pairs"])
    x2.metric("Duplicate labels", metrics["positive"])
    x3.metric("Non-duplicate labels", metrics["negative"])
    st.caption("These are training-set diagnostics, not held-out test performance.")
    results = st.session_state["classified"]
    st.dataframe(
        results[["row_a", "row_b", "cosine_similarity", "duplicate_probability", "prediction", "text_a", "text_b"]],
        use_container_width=True
    )
    st.download_button(
        "Download classified candidate pairs",
        results.to_csv(index=False).encode("utf-8"),
        file_name="classified_duplicate_pairs.csv",
        mime="text/csv"
    )
    st.info("Treat predictions as review suggestions. Do not automatically delete, merge or relabel source records.")

st.divider()
st.caption(
    "Default model: all-MiniLM-L6-v2 · 384-dimensional embeddings. "
    "Candidate threshold is a starting point and must be calibrated on representative reviewed data."
)
