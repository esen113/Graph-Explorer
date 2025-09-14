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
        "uid": "c0_post_0",
        "kind": "postprocess",
        "postprocess": {
            "operation": "UNION",
            "sets": ["set_tb"],
            "bind_to": "final",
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
    assert "0. Retrieve foo  →  ret:foo" in hint
    assert "2. [postprocess] union of (set_tb) ⇒ final" in hint
    assert "You are on step 0: Next **retrieve**" in hint

    det.feed_types("c0_ret_0")
    hint = det.hint()
    assert "You are on step 1: Next **hop**" in hint

    det.feed_types("c0_s0")
    hint = det.hint()
    assert "You are on step 2: Next **postprocess**" in hint
    assert "[Instruction] This is an **internal postprocess** step" in hint
    assert "Your **next Action must be `Finish`**" in hint

    det.feed_types("c0_post_0")
    hint = det.hint()
    assert "Completed plan." in hint
