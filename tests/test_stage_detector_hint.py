import pytest
from tot.agent.stage_detector import StageDetectorSteps

plan = [
    {
        "uid": "c0_ret_0",
        "kind": "retrieve",
        "retrieve": {"keyword": "foo"},
        "produces": "ret:foo",
    },
    {
        "uid": "c0_s0",
        "kind": "hop",
        "hop": {"type_chain": ["TypeA", "TypeB"], "bind_from": "ret:foo"},
        "produces": "set_tb",
    },
    {
        "uid": "c0_union_0",
        "kind": "union",
        "union": {
            "sets": ["set_tb"],
        },
        "requires": ["set_tb"],
        "produces": "final",
    },
]


def make_detector():
    det = StageDetectorSteps(plan, log_fn=lambda *a, **k: None)
    det.reset_runtime()
    return det


def test_hint_progression():
    det = make_detector()
    hint = det.hint()
    assert "[Plan]" in hint
    assert "0. Retrieve foo | uid=c0_ret_0" in hint
    assert "Union(c0_s0)" in hint
    assert "You are on step 0: Next **retrieve**" in hint

    det.feed_types("c0_ret_0")
    hint = det.hint()
    assert "You are on step 1: Next **Hop**" in hint
    assert "path: c0_ret_0 --?→ set_tb" in hint

    det.feed_types("c0_s0")
    hint = det.hint()
    assert "You are on step 2: Next **Union**" in hint
    assert "sets: c0_s0" in hint

    det.feed_types("c0_union_0")
    hint = det.hint()
    assert "Completed plan." in hint
