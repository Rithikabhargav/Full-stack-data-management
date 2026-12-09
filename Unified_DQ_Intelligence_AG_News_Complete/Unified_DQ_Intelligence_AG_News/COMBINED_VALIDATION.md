# Combined application validation

## AG News data-quality audit executed locally

The existing trained BiGRU and character-autoencoder artifacts were loaded on CPU. The complete audit was run against both the original AG News test set and the injected-flaw demo set.

| Metric | Original AG News | Injected-flaw AG News |
|---|---:|---:|
| Rows | 7,600 | 7,866 |
| Overall quality score | 92.97 / 100 | 86.16 / 100 |
| Grade | A | B |
| Reported issues | 10 | 20 |
| BiGRU suspected-label flags | 261 | 761 |
| Autoencoder anomaly flags | 84 | 381 |

The injected-flaw dataset adds 266 rows. Its ground-truth file identifies label flips, missing and placeholder values, gibberish, typos, off-domain text, HTML/encoding artifacts, truncation, invalid labels, exact duplicates, near duplicates and conflicting duplicates. The observed score and detector-flag increases are consistent with the intentionally degraded demo data.

## Semantic duplicate module validation status

- The integrated application source passes Python bytecode compilation (`py_compile`).
- The duplicate workflow is wired to the same selected `df` used by the DQ audit; it does not require a second dataset upload.
- The environment used for this validation did not have Streamlit, Altair or `sentence-transformers` installed, so an end-to-end interactive UI/Sentence-BERT model-download run was not possible here. These packages are declared in `requirements.txt` for local execution.
- The included injected-flaw ground truth contains 152 exact-duplicate rows, 76 near-duplicate rows and 38 conflicting-duplicate rows. The semantic candidate workflow should be run against this demo set after installing requirements, with candidate threshold and top-k calibrated to the desired recall/review workload.

## Interpretation

The 92.97 vs 86.16 comparison is a fresh run of the DQ-Recommender audit using the bundled trained artifacts. It is not a semantic duplicate classifier score. The Logistic Regression duplicate classifier requires human-reviewed examples from both classes; a minimum of two labels enables a functional demonstration, while 20–50+ representative labels and a held-out test split are recommended for meaningful evaluation. Training-set metrics must not be presented as held-out test performance.
