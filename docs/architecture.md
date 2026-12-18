# Architecture

## Components

```
                    +-------------------------- dq/ (shared library) --------------------------+
CSV upload  ----->  | profiler.py      column typing, missing / disguised missing, duplicates,   |
                    |                  near duplicates (TF-IDF), label checks, artifacts, outliers |
                    | dl_checks.py     BiGRU label auditor (confident learning) and                |
                    |                  character autoencoder anomaly scores  <- artifacts/         |
                    | recommender.py   issues with severity, dimension scores, overall grade,      |
                    |                  fix recommendations, Markdown/HTML report                  |
                    | agent.py         preprocessing agent: act, re-audit, keep or roll back       |
                    | cleaning.py      one-shot rule-based cleaning                                |
                    | semantic.py      Sentence-BERT candidates, pair features, Logistic Regression|
                    | llm_judge.py     Claude duplicate judge, routing cascade, decision cache      |
                    +---------------------------------------------------------------------------+
                               ^                                     ^
                               |                                     |
                    app.py (Streamlit UI)                   api/main.py (FastAPI)
                    people: explore, review, export         systems: audit and review over HTTP
```

## Audit flow

1. **Profile** (`profiler.profile_dataset`): detects text and label columns, then measures completeness, uniqueness, validity, sparsity, label quality and balance.
2. **Deep learning checks** (`dl_checks.DLChecker`):
   - A BiGRU news classifier (vocabulary 30,000, embedding 200, hidden 128, 91.97% test accuracy) predicts each row's class. Rows where a confident prediction disagrees with the given label are flagged as likely mislabelled (confident learning).
   - A denoising autoencoder on hashed character 2 to 4-grams (4,096 features, 64-unit bottleneck) scores reconstruction error, calibrated by text length. High scores mean garbled or off-domain text.
3. **Recommend** (`recommender.build_report`): turns findings into issues with a severity, an affected-row count, a recommendation and a code snippet. Dimension scores are combined into an overall score (Completeness 0.3, Validity 0.3, Label quality 0.25, Uniqueness 0.2, Balance 0.1) and a grade A to F.
4. **Act** (`agent.PreprocessingAgent`): for each issue, applies one action (drop duplicates, repair text, relabel confident mislabels, and so on), re-audits, and keeps the change only if the score does not drop and total row loss stays within budget (default 20%). Every step is logged with the reason.

## Semantic duplicate flow

```
texts --> Sentence-BERT (384-d) --> nearest neighbours, cosine >= 0.82 --> candidate pairs
                                                                              |
      +-----------------------------------------------------------------------+
      v
  1. Rule: identical after normalisation ............................ duplicate
  2. Logistic Regression on 4 features, probability <= 0.10 ........ not duplicate
     (cosine, token Jaccard, length ratio, exact match; trained on human labels)
  3. Claude judge, 8 pairs per request, JSON schema output .......... duplicate / not duplicate
     with a named pattern, confidence and quoted evidence             (final if confidence is high)
  4. Human queue: low confidence, refusals, errors, over budget
```

Logistic Regression is never allowed to accept a pair as a duplicate on its own: its features cannot see a changed score or a different company, so it is confidently wrong on look-alike stories (23% accuracy on `different_facts`). It is only trusted to reject clearly different pairs.

**Duplicate patterns** the LLM names: `formatting_only`, `wire_republish`, `paraphrase`, `restructured`, `headline_rewrite`, `partial_content`. **Not-duplicate patterns**: `different_entity`, `different_facts`, `follow_up`, `related_topic`.

**Cost controls**: the rule and LR stages run first; a per-request pair budget; prompt caching of the shared instructions and examples; an on-disk cache keyed by prompt version, model, effort, examples and the two texts, so a pair is never paid for twice.

## Deployment view

```
GitHub (push to main)
   |  Actions: pytest -> docker build (api, ui) -> smoke test -> push -> containerapp update
   v
Azure Container Registry  --->  Container Apps environment (Canada Central)
                                  dq-api  FastAPI   1.5 vCPU, 3 GiB, 0 to 1 replicas, X-API-Key
                                  dq-ui   Streamlit 2.0 vCPU, 4 GiB, 0 to 1 replicas, password
                                        |  managed identity
                                        v
                                  Key Vault: anthropic-api-key, api-token, ui-password
                                        |
                                        v
                                  Anthropic API (Claude duplicate judge)
```

See [deployment.md](deployment.md).

## Design decisions

| Decision | Why |
|---|---|
| One library, two front ends | The UI and the API cannot drift apart |
| FastAPI rather than Flask | Request validation and OpenAPI docs built in; heavy work runs in a thread pool so `/health` stays responsive; models load once at startup |
| CPU-only PyTorch in the image | The models run fine on CPU; avoids about 1.5 GB of CUDA libraries |
| Sentence-BERT weights baked into the image | Containers start without internet access |
| One Uvicorn worker per container | Each worker holds its own copy of the models; scale with replicas |
| LLM is optional | Without a key, everything works and undecided pairs go to a person |
| Secrets only in Key Vault, OIDC for CI | No password in the repository, the image or GitHub |
