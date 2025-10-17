import copy

from tot.agent.stage_detector import StageDetectorSteps, attest_meta


class StubAgent:
    def __init__(
        self,
        *,
        strict_write: bool = True,
        strict_hop: bool = True,
        strict_nf: bool = False,
    ):
        self.strict_write = strict_write
        self.strict_hop = strict_hop
        self.strict_nf = strict_nf

    def _safe_node_type(self, node_id):
        mapping = {"n1": "gene", "n2": "disease", "n3": "gene", "n9": "gene"}
        return mapping.get(node_id, "gene")


def make_state():
    return {"sets_meta": {}, "retrieved_anchors": {}}


def test_hop_attestation_enforced_with_strict_write():
    step = {
        "uid": "H1",
        "kind": "hop",
        "produces": "H1_out",
        "hop": {"rel": "relA", "reverse": False},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()

    assert det.reached_milestone(state) is False

    # Wrong owner should be rejected even if metadata present.
    bad_meta = {
        "by_step": "OTHER",
        "members": ["n2"],
        "actual": {
            "kind": "hop",
            "src_ids": ["n1"],
            "rel": "relA",
            "reverse": False,
            "members": ["n2"],
        },
    }
    state["sets_meta"]["H1_out"] = bad_meta
    assert det.reached_milestone(state) is False

    # Correct attested metadata passes.
    good_meta = copy.deepcopy(bad_meta)
    good_meta["by_step"] = "H1"
    attest_meta(step, good_meta, state["sets_meta"], det.agent)
    state["sets_meta"]["H1_out"] = good_meta
    assert det.reached_milestone(state) is True

    # Tampering with members without updating proof must fail.
    tampered = copy.deepcopy(good_meta)
    tampered["members"] = ["n3"]
    state["sets_meta"]["H1_out"] = tampered
    assert det.reached_milestone(state) is False


def test_count_requires_value_under_strict():
    step = {"uid": "C1", "kind": "count", "produces": "C1_out"}
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()

    meta = {"by_step": "C1", "value": 3, "actual": {"kind": "count", "value": 3}}
    attest_meta(step, meta, state["sets_meta"], det.agent)
    state["sets_meta"]["C1_out"] = meta
    assert det.reached_milestone(state) is True

    missing_value = {"by_step": "C1", "actual": {"kind": "count"}}
    attest_meta(step, missing_value, state["sets_meta"], det.agent)
    state["sets_meta"]["C1_out"] = missing_value
    assert det.reached_milestone(state) is False


def test_unknown_kind_requires_effect_when_strict():
    step = {"uid": "X1", "kind": "custom", "produces": "X_out"}
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()

    empty_meta = {"by_step": "X1", "actual": {"kind": "custom"}}
    attest_meta(step, empty_meta, state["sets_meta"], det.agent)
    state["sets_meta"]["X_out"] = empty_meta
    assert det.reached_milestone(state) is False

    non_empty = {
        "by_step": "X1",
        "members": ["n9"],
        "actual": {"kind": "custom", "members": ["n9"]},
    }
    attest_meta(step, non_empty, state["sets_meta"], det.agent)
    state["sets_meta"]["X_out"] = non_empty
    assert det.reached_milestone(state) is True


def test_union_requires_exact_members():
    base_plan = [
        {
            "uid": "U1",
            "kind": "union",
            "produces": "U_OUT",
            "requires": ["S1", "S2"],
            "union": {"sets": ["S1", "S2"]},
        }
    ]
    det = StageDetectorSteps(base_plan, log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()
    state["sets_meta"]["S1"] = {"members": ["a", "b"]}
    state["sets_meta"]["S2"] = {"members": ["b", "c"]}

    bad_meta = {
        "by_step": "U1",
        "members": ["a"],
        "actual": {"kind": "union", "members": ["a"], "sets": ["S1", "S2"]},
    }
    state["sets_meta"]["U_OUT"] = bad_meta
    assert det.reached_milestone(state) is False

    good_meta = {
        "by_step": "U1",
        "members": ["a", "b", "c"],
        "actual": {"kind": "union", "members": ["a", "b", "c"], "sets": ["S1", "S2"]},
    }
    attest_meta(base_plan[0], good_meta, state["sets_meta"], det.agent)
    state["sets_meta"]["U_OUT"] = good_meta
    assert det.reached_milestone(state) is True


def test_missing_proof_rejected_under_strict_write():
    step = {
        "uid": "H2",
        "kind": "hop",
        "produces": "H2_out",
        "hop": {"rel": "relA", "reverse": False},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent()
    det.reset_runtime()
    state = make_state()
    meta_without_proof = {
        "by_step": "H2",
        "members": ["n2"],
        "actual": {
            "kind": "hop",
            "src_ids": ["n1"],
            "rel": "relA",
            "reverse": False,
            "members": ["n2"],
        },
    }
    state["sets_meta"]["H2_out"] = meta_without_proof
    assert det.reached_milestone(state) is False


def test_retrieve_auto_attaches_meta_and_proof():
    step = {
        "uid": "R1",
        "kind": "retrieve",
        "produces": "R_out",
        "retrieve": {"anchor_id": "A123"},
    }
    det = StageDetectorSteps([step], log_fn=lambda *a, **k: None)
    det.agent = StubAgent(strict_nf=False)
    det.reset_runtime()
    state = make_state()
    state["retrieved_anchors"]["A123"] = True

    assert det.reached_milestone(state) is True
    meta = state["sets_meta"].get("R_out")
    assert meta is not None
    assert meta.get("by_step") == "R1"
    assert meta.get("proof"), "retrieve step should generate proof"
    actual = meta.get("actual") or {}
    assert actual.get("members") == ["A123"]
    assert actual.get("ids") == ["A123"]
