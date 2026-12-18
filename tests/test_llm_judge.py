"""Tests for the LLM duplicate judge and routing policy. A fake client stands in for the Anthropic API,
so these run offline and cost nothing. They check the plumbing (request shape, parsing, caching,
refusals, routing), not the quality of the model's judgement; that is what the benchmark is for."""
import json
import os
import re
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dq.llm_judge import (DUPLICATE_PATTERNS, LLMDuplicateJudge, RoutingPolicy, pattern_summary,  # noqa: E402
                          route_pairs, routing_summary, select_examples)

PAIR_RE = re.compile(r'<pair id="(\d+)">\n<text_a>(.*?)</text_a>\n<text_b>(.*?)</text_b>', re.S)


class FakeMessages:
    """Answers like the model would: duplicate unless a digit differs. Confidence 'medium' when told to."""

    def __init__(self, stop_reason="end_turn", confidence="high", drop_last=False):
        self.calls, self.stop_reason, self.confidence, self.drop_last = [], stop_reason, confidence, drop_last

    def create(self, **kwargs):
        self.calls.append(kwargs)
        decisions = []
        for pid, a, b in PAIR_RE.findall(kwargs["messages"][0]["content"]):
            dup = re.findall(r"\d+", a) == re.findall(r"\d+", b)
            decisions.append({"pair_id": int(pid), "is_duplicate": dup,
                              "pattern": "paraphrase" if dup else "different_facts",
                              "confidence": self.confidence, "evidence": "fake"})
        if self.drop_last:
            decisions = decisions[:-1]
        usage = SimpleNamespace(input_tokens=100, output_tokens=50, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        content = [SimpleNamespace(type="text", text=json.dumps({"decisions": decisions}))]
        return SimpleNamespace(stop_reason=self.stop_reason, content=content, usage=usage)


def fake_client(**kw):
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(**kw)))


PAIRS = pd.DataFrame({
    "text_a": ["Stocks rose 3% on Monday", "Team A beat Team B 2-1", "IBM unveils new server", "Same text here!"],
    "text_b": ["Shares climbed 3% Monday", "Team A beat Team B 4-0", "IBM launches a new server", "same text here"],
    "cosine_similarity": [0.91, 0.95, 0.88, 0.99],
})


def test_request_shape_and_decisions():
    client = fake_client()
    judge = LLMDuplicateJudge(client=client, batch_size=2)
    out = judge.judge(PAIRS)
    assert len(client.beta.messages.calls) == 2  # 4 pairs in batches of 2
    call = client.beta.messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert call["output_config"]["effort"] == "low"
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert list(out.llm_is_duplicate) == [True, False, True, True]
    assert set(out.llm_status) == {"ok"}
    assert judge.usage.requests == 2


def test_cache_avoids_repeat_calls(tmp_path):
    cache = tmp_path / "cache.jsonl"
    first = fake_client()
    LLMDuplicateJudge(client=first, cache_path=str(cache)).judge(PAIRS)
    second = fake_client()
    judge = LLMDuplicateJudge(client=second, cache_path=str(cache))
    out = judge.judge(PAIRS)
    assert second.beta.messages.calls == []
    assert judge.usage.cached_pairs == len(PAIRS)
    assert list(out.llm_is_duplicate) == [True, False, True, True]


def test_examples_change_cache_key(tmp_path):
    cache = tmp_path / "cache.jsonl"
    LLMDuplicateJudge(client=fake_client(), cache_path=str(cache)).judge(PAIRS)
    ex = pd.DataFrame({"text_a": ["a"], "text_b": ["b"], "label": [1]})
    client = fake_client()
    LLMDuplicateJudge(client=client, cache_path=str(cache), examples=ex).judge(PAIRS)
    assert len(client.beta.messages.calls) == 1  # different few-shot set, so no cache hits
    assert "Pairs already labelled" in client.beta.messages.calls[0]["system"][1]["text"]


def test_refusal_and_missing_go_to_human():
    out = LLMDuplicateJudge(client=fake_client(stop_reason="refusal")).judge(PAIRS)
    assert set(out.llm_status) == {"refusal"}
    out = LLMDuplicateJudge(client=fake_client(drop_last=True), batch_size=4).judge(PAIRS)
    assert out.llm_status.iloc[-1] == "missing"
    routed = route_pairs(PAIRS.iloc[:3], judge=LLMDuplicateJudge(client=fake_client(stop_reason="refusal")))
    assert (routed.decided_by == "human").all()


def test_routing_rule_lr_llm_human():
    lr = [0.6, 0.05, 0.7, 0.99]
    routed = route_pairs(PAIRS, RoutingPolicy(lr_reject_below=0.10), lr_probability=lr,
                         judge=LLMDuplicateJudge(client=fake_client()))
    assert list(routed.decided_by) == ["llm", "logistic_regression", "llm", "rule"]
    assert list(routed.decision) == ["duplicate", "not_duplicate", "duplicate", "duplicate"]
    s = routing_summary(routed)
    assert s["needs_human"] == 0 and s["automated_rate"] == 1.0


def test_low_confidence_and_budget_go_to_human():
    routed = route_pairs(PAIRS, judge=LLMDuplicateJudge(client=fake_client(confidence="medium")))
    assert list(routed.decided_by) == ["human", "human", "human", "rule"]
    assert routed.llm_pattern.iloc[0] == "paraphrase"  # suggestion kept for the reviewer
    routed = route_pairs(PAIRS, RoutingPolicy(min_llm_confidence="medium"),
                         judge=LLMDuplicateJudge(client=fake_client(confidence="medium")))
    assert (routed.decided_by.iloc[:3] == "llm").all()
    routed = route_pairs(PAIRS, RoutingPolicy(max_llm_pairs=1), judge=LLMDuplicateJudge(client=fake_client()))
    assert (routed.decided_by == "llm").sum() == 1
    assert (routed.decided_by == "human").sum() == 2


def test_no_judge_means_human_queue():
    routed = route_pairs(PAIRS)
    assert list(routed.decided_by) == ["human", "human", "human", "rule"]
    table = pattern_summary(routed)
    assert table.loc[table.pattern == "formatting_only", "pairs"].item() == 1


def test_select_examples_balanced_and_pattern_spread():
    lab = pd.DataFrame({"text_a": list("abcdefgh"), "text_b": list("ABCDEFGH"),
                        "label": [1, 1, 1, 1, 0, 0, 0, 0],
                        "pattern": ["paraphrase", "paraphrase", "paraphrase", "wire_republish",
                                    "different_facts", "different_facts", "different_entity", "related_topic"]})
    ex = select_examples(lab, max_examples=4)
    assert sorted(ex.label.tolist()) == [0, 0, 1, 1]
    assert "wire_republish" in set(ex.pattern)  # rare pattern still represented
    assert set(DUPLICATE_PATTERNS) >= set(ex[ex.label == 1].pattern)


def test_auth_error_is_raised():
    import anthropic
    try:
        import httpx2 as httpx  # anthropic >= 2 ships on httpx2
    except ImportError:
        import httpx

    class Denied:
        def create(self, **kw):
            req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            raise anthropic.AuthenticationError("bad key", response=httpx.Response(401, request=req), body=None)

    judge = LLMDuplicateJudge(client=SimpleNamespace(beta=SimpleNamespace(messages=Denied())))
    with pytest.raises(anthropic.AuthenticationError):
        judge.judge(PAIRS)
