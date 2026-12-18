"""UC-04 Rule-based cleaning and UC-05 the human-supervised preprocessing agent."""
from dq.agent import PreprocessingAgent, agent_markdown, agent_script, steps_frame
from dq.cleaning import apply_cleaning
from dq.profiler import profile_dataset

VALID = [1, 2, 3, 4]


def test_apply_cleaning_removes_bad_rows_and_logs_each_step(dirty_df):
    prof = profile_dataset(dirty_df, ["Description"], "Class Index", valid_labels=VALID)
    clean, log = apply_cleaning(dirty_df, prof, valid_labels=VALID)
    assert len(clean) < len(dirty_df)
    assert (clean["Description"].str.len() > 0).all()
    assert not clean["Description"].str.contains("quot;", regex=False).any()
    assert set(clean["Class Index"]) <= set(VALID)
    assert (log["removed"] >= 0).all()
    assert log["rows_after"].iloc[-1] == len(clean)


def test_agent_improves_score_within_row_budget(dirty_df):
    agent = PreprocessingAgent(["Description"], "Class Index", valid_labels=VALID, max_row_loss=0.5)
    clean, steps, first, last = agent.run(dirty_df)
    assert last.score >= first.score
    assert len(clean) >= len(dirty_df) * 0.5
    statuses = {s.status for s in steps}
    assert "applied" in statuses
    assert statuses <= {"applied", "skipped", "rolled_back", "advice"}


def test_agent_respects_row_loss_budget(dirty_df):
    agent = PreprocessingAgent(["Description"], "Class Index", valid_labels=VALID, max_row_loss=0.0)
    clean, _, _, _ = agent.run(dirty_df)
    assert len(clean) == len(dirty_df)                    # nothing destructive is allowed


def test_agent_allow_list_limits_actions(dirty_df):
    agent = PreprocessingAgent(["Description"], "Class Index", valid_labels=VALID, allowed={"drop_duplicates"})
    _, steps, _, _ = agent.run(dirty_df)
    acted = {s.action for s in steps if s.status in ("applied", "rolled_back")}
    assert acted <= {"drop_duplicates"}


def test_agent_outputs_are_exportable(dirty_df):
    agent = PreprocessingAgent(["Description"], "Class Index", valid_labels=VALID, max_row_loss=0.5)
    _, steps, first, last = agent.run(dirty_df)
    assert len(steps_frame(steps)) == len(steps)
    assert "import" in agent_script(steps, ["Description"], "Class Index")
    assert len(agent_markdown(steps, first, last)) > 100
