"""Checks that the Claude API key works: sends two pairs to the LLM judge and prints the decisions.

  python scripts/check_llm.py      (needs ANTHROPIC_API_KEY; costs a fraction of a cent to a few cents)
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dq.llm_judge import DEFAULT_MODEL, LLMDuplicateJudge  # noqa: E402

PAIRS = pd.DataFrame({
    "text_a": ["Oil prices rose 3% on Monday.", "Team A beat Team B 2-1 on Saturday."],
    "text_b": ["On Monday, the price of oil climbed 3%.", "Team A beat Team B 4-0 on Saturday."],
})


def main():
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_PROFILE")):
        sys.exit("FAILED: ANTHROPIC_API_KEY is not set in this terminal.")
    judge = LLMDuplicateJudge()
    try:
        out = judge.judge(PAIRS)
    except Exception as exc:
        sys.exit(f"FAILED: {type(exc).__name__}: {exc}")
    print(f"Model: {DEFAULT_MODEL}")
    print(out[["llm_status", "llm_is_duplicate", "llm_pattern", "llm_confidence"]].to_string(index=False))
    if not (out.llm_status == "ok").all():
        sys.exit("FAILED: " + ("; ".join(judge.usage.errors) or "see llm_status above"))
    print("OK: the key works.")


if __name__ == "__main__":
    main()
