# Semantic Duplicate Detection — Streamlit

A standalone prototype implementing the Machine Learning Canvas text pipeline:

1. Sentence-BERT (`all-MiniLM-L6-v2`) creates 384-dimensional semantic sentence vectors.
2. Cosine similarity compares record vectors.
3. Nearest-neighbour candidate generation avoids constructing a full all-pairs matrix.
4. Logistic Regression learns `Duplicate` vs `Not duplicate` from human-labelled text pairs.
5. The app exports candidate and classified pairs for human review.

## Run on Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the pretrained Sentence-Transformer model. Internet access is required for the initial model download unless the model is already cached.

## Input data

Upload CSV, Excel or Parquet with a text column. Choose that column in the app.

## Train the duplicate classifier

After generating candidates, download the labelling template. Fill the `duplicate` column:
- `1` = the pair represents the same underlying record/incident
- `0` = the pair is not a duplicate

Alternatively, use the revised Streamlit interface to label pairs directly in the interactive review table. The labels are retained in the current Streamlit session and passed directly to Logistic Regression; no CSV re-upload is required. The optional label CSV export is only a backup. The app trains Logistic Regression using:
- semantic cosine similarity
- token Jaccard similarity
- text length ratio
- exact text match indicator

The classifier is trained on the uploaded labelled pairs. The displayed training metrics are not a reliable estimate of generalization. For a formal capstone evaluation, create a separate held-out test set, split by source record/entity to prevent leakage, and report precision, recall, F1 and confusion matrix.

## Important design notes

- The candidate threshold (default 0.80) is only a starting point. Calibrate it on reviewed examples.
- Candidate generation uses nearest neighbours, not every possible pair. It can miss duplicates if they are not among the selected neighbours or fall below the threshold.
- The default model is English-focused and truncates long inputs according to its model configuration.
- This is a decision-support tool. Do not automatically delete, merge or relabel records.
- The classifier is only meaningful after representative human labels are provided. The sample dataset is for trying the embedding/candidate-generation workflow; it is not a substitute for domain-specific training labels.

## Label CSV format

```csv
text_a,text_b,duplicate
"I was charged twice","My account was billed two times",1
"I cannot log in","My debit card was stolen",0
```


## Revised interactive workflow

1. Generate semantic candidate pairs.
2. Label each pair directly in the Streamlit data editor (`1` duplicate, `0` not duplicate).
3. Click **Train Logistic Regression**.
4. The app uses the reviewed labels already held in session state.
5. Download reviewed labels or classified pairs if you want an export.

Labels are session-based and are not persisted after the Streamlit session ends. Download the reviewed-label backup if you need to preserve them between sessions.
