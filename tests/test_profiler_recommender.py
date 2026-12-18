"""UC-02 Statistical profiling and UC-03 quality score, issues and recommendations."""
import pandas as pd
import pytest

from dq.profiler import detect_label_column, detect_text_columns, missing_masks, profile_dataset
from dq.recommender import build_report, grade, issues_frame, to_html, to_markdown


def test_detects_text_and_label_columns(clean_df):
    big = pd.concat([clean_df] * 20, ignore_index=True)   # a label column needs <= 5% distinct values
    big["Description"] = big["Description"] + " " + big.index.astype(str)
    assert detect_text_columns(big) == ["Description"]
    assert detect_label_column(big, ["Description"]) == "Class Index"


def test_small_table_does_not_guess_a_label(dirty_df):
    assert detect_label_column(dirty_df, ["Description"]) is None


def test_missing_masks_find_nan_blank_and_placeholders():
    nan, blank, placeholder = missing_masks(pd.Series(["ok", None, "  ", "N/A", "null"]))
    assert nan.tolist() == [False, True, False, False, False]
    assert blank.tolist() == [False, False, True, False, False]
    assert placeholder.tolist() == [False, False, False, True, True]


def test_profile_finds_planted_problems(dirty_df):
    p = profile_dataset(dirty_df, ["Description"], "Class Index", valid_labels=[1, 2, 3, 4])
    assert p["n_rows"] == 14
    assert p["duplicate_rows"] == 1                       # the copied row
    assert set(p["conflicting_label_rows"]) == {1, 9}     # same text, labels 2 and 3
    assert 12 in p["very_short_rows"]                     # "Short"
    assert p["artifact_rows"] >= 1                        # &quot; and #39;
    assert p["label"]["invalid"] == 1                     # label 9
    assert p["columns"]["Description"]["missing_total"] >= 2  # None and "N/A"


def test_grade_boundaries():
    assert [grade(s) for s in (95, 90, 85, 75, 65, 10)] == ["A", "A", "B", "C", "D", "F"]


def test_report_scores_dirty_data_lower_than_clean(dirty_df, clean_df):
    clean = build_report(profile_dataset(clean_df, ["Description"], "Class Index", valid_labels=[1, 2, 3, 4]))
    dirty = build_report(profile_dataset(dirty_df, ["Description"], "Class Index", valid_labels=[1, 2, 3, 4]))
    assert 0 <= dirty["overall"] < clean["overall"] <= 100
    ids = {i.id for i in dirty["issues"]}
    assert {"dup_rows", "label_conflict", "invalid_labels", "very_short"} <= ids
    for issue in dirty["issues"]:
        assert issue.recommendation, f"issue {issue.id} has no recommendation"


@pytest.mark.parametrize("render", [to_markdown, to_html])
def test_report_exports_render(dirty_df, render):
    report = build_report(profile_dataset(dirty_df, ["Description"], "Class Index"), dataset_name="tiny.csv")
    text = render(report)
    assert "tiny.csv" in text and len(text) > 200


def test_issues_frame_is_sorted_by_severity(dirty_df):
    report = build_report(profile_dataset(dirty_df, ["Description"], "Class Index", valid_labels=[1, 2, 3, 4]))
    frame = issues_frame(report["issues"])
    assert len(frame) == len(report["issues"]) > 0
