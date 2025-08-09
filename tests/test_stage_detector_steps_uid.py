import pytest
from tot.agent.stage_detector import StageDetectorSteps


def test_feed_types_advance_by_uid():
    plan = [
        {"uid": "c0_ret_0", "kind": "retrieve"},
        {"uid": "c0_s0", "kind": "hop"},
        {"uid": "c0_ret_1", "kind": "retrieve"},
        {"uid": "c0_s1", "kind": "hop"},
        {"uid": "postprocess", "kind": "postprocess"},
    ]
    det = StageDetectorSteps(plan, log_fn=lambda *a, **k: None)
    det.reset_runtime()

    for idx, step in enumerate(plan):
        det.feed_types(step["uid"])
        assert det.idx == idx

    # repeated call should not advance
    det.feed_types("postprocess")
    assert det.idx == len(plan) - 1

    # feeding earlier uid should have no effect
    det.feed_types("c0_ret_0")
    assert det.idx == len(plan) - 1

    # support list input for backward compatibility
    det.reset_runtime()
    for idx, step in enumerate(plan):
        det.feed_types([step["uid"]])
        assert det.idx == idx
