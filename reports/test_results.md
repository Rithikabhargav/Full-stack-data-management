# Test results

Run on 2026-12-17 on a Windows 11 laptop (16 threads), Python 3.14.5, pytest 9.2.0. CI runs the fast tests on Ubuntu with Python 3.11. Command: `python -m pytest -m "slow or not slow" -v`.

**69 passed, 0 failed, 0 skipped in 205 s** (64 fast offline tests and 5 end-to-end tests with the real models).

| File | Tests | Result |
|---|---|---|
| `tests/test_api_auth.py` | 4 | passed |
| `tests/test_api_endpoints.py` | 17 | passed |
| `tests/test_cleaning_agent.py` | 5 | passed |
| `tests/test_datasets.py` | 6 | passed |
| `tests/test_end_to_end.py` | 5 | passed |
| `tests/test_llm_judge.py` | 9 | passed |
| `tests/test_profiler_recommender.py` | 9 | passed |
| `tests/test_semantic.py` | 5 | passed |
| `tests/test_streamlit_app.py` | 2 | passed |
| `tests/test_text_utils.py` | 7 | passed |

## All tests

| Test | Result |
|---|---|
| `tests/test_api_auth.py::test_health_is_open` | passed |
| `tests/test_api_auth.py::test_rejects_missing_or_wrong_token[headers0]` | passed |
| `tests/test_api_auth.py::test_rejects_missing_or_wrong_token[headers1]` | passed |
| `tests/test_api_auth.py::test_right_token_passes_auth` | passed |
| `tests/test_api_endpoints.py::test_health_reports_status_and_llm_flag` | passed |
| `tests/test_api_endpoints.py::test_openapi_docs_list_all_endpoints` | passed |
| `tests/test_api_endpoints.py::test_audit_returns_score_grade_and_issues` | passed |
| `tests/test_api_endpoints.py::test_audit_auto_detects_columns` | passed |
| `tests/test_api_endpoints.py::test_audit_rejects_unknown_column` | passed |
| `tests/test_api_endpoints.py::test_audit_rejects_oversized_upload` | passed |
| `tests/test_api_endpoints.py::test_audit_requires_a_file` | passed |
| `tests/test_api_endpoints.py::test_candidates_returns_the_paraphrase_pair` | passed |
| `tests/test_api_endpoints.py::test_candidates_validates_input[payload0]` | passed |
| `tests/test_api_endpoints.py::test_candidates_validates_input[payload1]` | passed |
| `tests/test_api_endpoints.py::test_candidates_validates_input[payload2]` | passed |
| `tests/test_api_endpoints.py::test_candidates_validates_input[payload3]` | passed |
| `tests/test_api_endpoints.py::test_candidates_enforces_text_limit` | passed |
| `tests/test_api_endpoints.py::test_review_without_llm_routes_every_pair` | passed |
| `tests/test_api_endpoints.py::test_review_with_no_candidates` | passed |
| `tests/test_api_endpoints.py::test_review_with_llm_but_no_key_fails_fast` | passed |
| `tests/test_api_endpoints.py::test_judge_limits_batch_size` | passed |
| `tests/test_cleaning_agent.py::test_apply_cleaning_removes_bad_rows_and_logs_each_step` | passed |
| `tests/test_cleaning_agent.py::test_agent_improves_score_within_row_budget` | passed |
| `tests/test_cleaning_agent.py::test_agent_respects_row_loss_budget` | passed |
| `tests/test_cleaning_agent.py::test_agent_allow_list_limits_actions` | passed |
| `tests/test_cleaning_agent.py::test_agent_outputs_are_exportable` | passed |
| `tests/test_datasets.py::test_injected_flaw_dataset_shape` | passed |
| `tests/test_datasets.py::test_injected_flaw_truth_indices_are_valid` | passed |
| `tests/test_datasets.py::test_semantic_benchmark_sizes` | passed |
| `tests/test_datasets.py::test_semantic_labels_match_patterns` | passed |
| `tests/test_datasets.py::test_semantic_pair_texts_match_the_rows` | passed |
| `tests/test_datasets.py::test_every_pattern_has_seed_and_test_pairs` | passed |
| `tests/test_end_to_end.py::test_full_audit_matches_benchmark[ag_news_dirty_sample.csv-86.16-B-20]` | passed |
| `tests/test_end_to_end.py::test_full_audit_matches_benchmark[ag_news_test.csv-92.97-A-10]` | passed |
| `tests/test_end_to_end.py::test_api_starts_and_audits_like_the_deployed_service` | passed |
| `tests/test_end_to_end.py::test_semantic_candidates_recall_on_benchmark` | passed |
| `tests/test_end_to_end.py::test_ui_opens_after_the_right_password` | passed |
| `tests/test_llm_judge.py::test_request_shape_and_decisions` | passed |
| `tests/test_llm_judge.py::test_cache_avoids_repeat_calls` | passed |
| `tests/test_llm_judge.py::test_examples_change_cache_key` | passed |
| `tests/test_llm_judge.py::test_refusal_and_missing_go_to_human` | passed |
| `tests/test_llm_judge.py::test_routing_rule_lr_llm_human` | passed |
| `tests/test_llm_judge.py::test_low_confidence_and_budget_go_to_human` | passed |
| `tests/test_llm_judge.py::test_no_judge_means_human_queue` | passed |
| `tests/test_llm_judge.py::test_select_examples_balanced_and_pattern_spread` | passed |
| `tests/test_llm_judge.py::test_auth_error_is_raised` | passed |
| `tests/test_profiler_recommender.py::test_detects_text_and_label_columns` | passed |
| `tests/test_profiler_recommender.py::test_small_table_does_not_guess_a_label` | passed |
| `tests/test_profiler_recommender.py::test_missing_masks_find_nan_blank_and_placeholders` | passed |
| `tests/test_profiler_recommender.py::test_profile_finds_planted_problems` | passed |
| `tests/test_profiler_recommender.py::test_grade_boundaries` | passed |
| `tests/test_profiler_recommender.py::test_report_scores_dirty_data_lower_than_clean` | passed |
| `tests/test_profiler_recommender.py::test_report_exports_render[to_markdown]` | passed |
| `tests/test_profiler_recommender.py::test_report_exports_render[to_html]` | passed |
| `tests/test_profiler_recommender.py::test_issues_frame_is_sorted_by_severity` | passed |
| `tests/test_semantic.py::test_normalise_ignores_case_and_punctuation` | passed |
| `tests/test_semantic.py::test_pair_features` | passed |
| `tests/test_semantic.py::test_candidates_find_the_paraphrase_only` | passed |
| `tests/test_semantic.py::test_candidates_empty_when_nothing_similar` | passed |
| `tests/test_semantic.py::test_classifier_learns_from_reviewed_pairs` | passed |
| `tests/test_streamlit_app.py::test_password_gate_hides_the_app` | passed |
| `tests/test_streamlit_app.py::test_wrong_password_is_rejected` | passed |
| `tests/test_text_utils.py::test_clean_text_repairs_ag_news_entities` | passed |
| `tests/test_text_utils.py::test_clean_text_strips_tags_urls_and_backslashes` | passed |
| `tests/test_text_utils.py::test_clean_text_handles_non_strings` | passed |
| `tests/test_text_utils.py::test_tokenize_lowercases_and_keeps_contractions` | passed |
| `tests/test_text_utils.py::test_artifact_patterns_detect_known_problems` | passed |
| `tests/test_text_utils.py::test_vocab_build_encode_and_roundtrip` | passed |
| `tests/test_text_utils.py::test_char_ngram_matrix_shape_and_norm` | passed |

## Slowest

```
123.34s call     tests/test_end_to_end.py::test_api_starts_and_audits_like_the_deployed_service
22.79s call     tests/test_llm_judge.py::test_request_shape_and_decisions
16.23s call     tests/test_end_to_end.py::test_ui_opens_after_the_right_password
10.66s call     tests/test_end_to_end.py::test_full_audit_matches_benchmark[ag_news_test.csv-92.97-A-10]
9.48s call     tests/test_end_to_end.py::test_full_audit_matches_benchmark[ag_news_dirty_sample.csv-86.16-B-20]
6.16s call     tests/test_end_to_end.py::test_semantic_candidates_recall_on_benchmark
5.51s setup    tests/test_end_to_end.py::test_full_audit_matches_benchmark[ag_news_dirty_sample.csv-86.16-B-20]
2.99s call     tests/test_streamlit_app.py::test_password_gate_hides_the_app
```
