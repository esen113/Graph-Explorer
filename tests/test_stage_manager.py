import os
import pytest
os.environ["TOT_SKIP_DOWNLOAD"] = "1"
from tot.agent.search_node import SearchNode
from tot.agent.stage_manager import StageManager, MAX_BACKBONE_CHARS
from tot.agent.stage_detector import StageDetectorSteps
from tot.utils.utils_branch import apply_spec
from types import SimpleNamespace

class DummyLLM:
    def invoke(self, prompt, **kw):
        return [
            {"keyword": "cancer", "rel": "Compound-treats-Disease", "reverse": False, "k": 1},
            {"keyword": "tumour", "rel": "Compound-palliates-Disease", "reverse": True, "k": 2},
            {"keyword": "gene",   "rel": "Gene-interacts-Gene",       "reverse": False, "k": 1},
            {"keyword": "drug",   "rel": "Compound-causes-Side Effect", "reverse": False, "k": 1},
        ]

@pytest.fixture
def dummy_agent():
    ag = SimpleNamespace()
    ag.enable_branches = True
    ag.stage_budget = 2
    ag.llm = DummyLLM()
    ag._log = lambda *a, **k: None
    ag.stopped = False
    ag.examples = ""
    ag.question = ""
    ag.graph_def = ""
    return ag


def test_spawn_after_budget_zero(dummy_agent):
    sm = StageManager(dummy_agent)
    root = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    assert sm.tick() == 1
    # 刚好扣到 0 时会返回 EXHAUSTED 并立即 spawn
    assert sm.tick() == StageManager.EXHAUSTED
    sm.recover()
    # ventry + 4 new branches
    assert len(sm.stack[-1].active_branches) == 5


def test_spawn_only_once(dummy_agent):
    sm = StageManager(dummy_agent)
    root = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    # exhaust ventry -> first spawn
    sm.tick(); sm.tick()
    sm.recover()
    info = sm.stack[-1]
    assert info.spawned
    first_count = len(info.active_branches)
    # exhaust the next branch -> should not spawn again
    info.branch_idx = 1
    sm.tick(); sm.tick()
    sm.recover()
    assert len(info.active_branches) == first_count


def test_spawn_when_other_branch_exhausts_first(dummy_agent):
    sm = StageManager(dummy_agent)
    root = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    info = sm.stack[-1]
    # manually add another branch before spawning
    br = SearchNode(state={}, delta="", depth=1, parent=root, backbone_log="")
    info.active_branches.append(br)
    info.branch_budget[br] = 1
    info.branch_idx = 1
    sm.tick()  # exhaust new branch
    sm.recover()  # should spawn even though ventry still has budget
    assert info.spawned
    # root + manual br + 4 spawned branches
    assert len(info.active_branches) == 6


def test_stop_when_all_branches_done(dummy_agent):
    sm = StageManager(dummy_agent)
    root = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    sm.tick(); sm.tick()  # exhaust ventry
    sm.recover()          # spawn branches
    # exhaust all branches
    info = sm.stack[-1]
    for br in list(info.active_branches):
        info.branch_budget[br] = 0
    sm.recover()
    assert dummy_agent.stopped


def test_no_viable_branch(dummy_agent, monkeypatch):
    sm = StageManager(dummy_agent)
    root = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    sm.tick()  # use 1 budget
    # next exhaustion -> spawn returns only the original branch
    monkeypatch.setattr(sm, "_spawn_branches", lambda stage: [stage.ventry_node])
    sm.tick()  # exhaust ventry and trigger spawn (no new branches)
    sm.recover()  # should detect no viable branch and stop
    assert dummy_agent.stopped


def test_backbone_dedup():
    root = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="ROOT")
    n1 = SearchNode(state={}, delta="Δ1", depth=1, parent=root, backbone_log="ROOT")
    n2 = SearchNode(state={}, delta="Δ2", depth=2, parent=n1, backbone_log="ROOT")
    assert n2.scratchpad.count("ROOT") == 1


def test_apply_spec_bootstrap():
    st = {}
    spec = {
        "keyword": "cancer",
        "rel": "Compound-treats-Disease",
        "reverse": False,
        "k": 1,
    }
    apply_spec(st, spec)
    assert st["last_action"]["name"] == "RetrieveNode"
    assert "next_hop_hint" in st


class CaptureLLM(DummyLLM):
    def invoke(self, prompt, **kw):
        self.prompt = prompt
        return super().invoke(prompt, **kw)


class DummyDetector:
    def __init__(self, hint):
        self.value = hint
        self.enabled = True

    def hint(self):
        return self.value

    # No-op implementations to satisfy StageManager calls
    def reached_milestone(self, state):
        return False

    def next_milestone(self):
        return None

    def feed_types(self, *a, **k):
        pass


def test_branch_prompt_full_ctx_and_hint(dummy_agent):
    dummy_agent.llm = CaptureLLM()
    dummy_agent.detector = DummyDetector("You are on stage 0")
    sm = StageManager(dummy_agent)
    root = SearchNode(state={}, delta="X" * 5000, depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    stage = sm.stack[-1]

    dummy_agent.detector.value = "You are on stage 3"
    sm._spawn_branches(stage, n=1)
    prompt = dummy_agent.llm.prompt
    assert "You are on stage 3" in prompt
    ctx = prompt.split("===== Context (main chain) =====\n")[1].split("\n\nStage-hint:")[0]
    assert len(ctx) == MAX_BACKBONE_CHARS + len("main chain:\n")


def test_detector_auto_switch(dummy_agent):
    plan = [
        {"uid": "r1", "kind": "retrieve", "retrieve": {"anchor_id": "S1"}},
        {
            "uid": "h1",
            "kind": "hop",
            "hop": {"type_chain": ["Symptom", "Gene"]},
            "requires": ["S1"],
            "produces": "G1",
        },
    ]
    det = StageDetectorSteps(plan, log_fn=lambda *a, **k: None)
    dummy_agent.detector = det
    det.reset_runtime()
    sm = StageManager(dummy_agent)
    root_state = {"retrieved_anchors": {"S1": {}}, "retrieved": {"S1": {}}}
    root = SearchNode(state=root_state, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    sm._refresh_backbone(sm.stack[-1])
    assert len(sm.stack) == 2
    assert "Gene" in sm.stack[-1].milestone.get("nxt", "")


def test_detector_auto_switch_hop(dummy_agent):
    plan = [
        {"uid": "r1", "kind": "retrieve", "retrieve": {"anchor_id": "S1"}},
        {
            "uid": "h1",
            "kind": "hop",
            "hop": {"type_chain": ["Symptom", "Gene"]},
            "requires": ["S1"],
            "produces": "G1",
        },
    ]
    det = StageDetectorSteps(plan, log_fn=lambda *a, **k: None)
    dummy_agent.detector = det
    det.reset_runtime()
    sm = StageManager(dummy_agent)
    root_state = {
        "retrieved_anchors": {"S1": True},
        "retrieved": {"S1": True},
        "sets_meta": {},
    }
    root = SearchNode(state=root_state, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    sm._refresh_backbone(sm.stack[-1])
    assert len(sm.stack) == 2  # after retrieve -> hop stage
    root_state["sets_meta"]["G1"] = {"by_step": "h1"}
    sm._refresh_backbone(sm.stack[-1])
    assert len(sm.stack) == 3  # after hop -> final stage


def test_hop_no_results_no_advance(dummy_agent):
    plan = [
        {"uid": "r1", "kind": "retrieve", "retrieve": {"anchor_id": "S1"}},
        {
            "uid": "h1",
            "kind": "hop",
            "hop": {"type_chain": ["Symptom", "Gene"]},
            "requires": ["S1"],
            "produces": "G1",
        },
    ]
    det = StageDetectorSteps(plan, log_fn=lambda *a, **k: None)
    dummy_agent.detector = det
    det.reset_runtime()
    sm = StageManager(dummy_agent)
    root_state = {
        "retrieved_anchors": {"S1": True},
        "retrieved": {"S1": True},
        "sets_meta": {},
    }
    root = SearchNode(state=root_state, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    sm._refresh_backbone(sm.stack[-1])
    assert len(sm.stack) == 2  # retrieve done -> hop stage
    sm._refresh_backbone(sm.stack[-1])  # hop yields no results
    assert len(sm.stack) == 2  # no advance


def test_postprocess_auto_materialization(dummy_agent):
    plan = [
        {"uid": "r1", "kind": "retrieve", "retrieve": {"anchor_id": "S1"}},
        {
            "uid": "h1",
            "kind": "hop",
            "hop": {"type_chain": ["Symptom", "Gene"]},
            "requires": ["S1"],
            "produces": "G1",
        },
        {
            "uid": "p1",
            "kind": "postprocess",
            "postprocess": {"operation": "union", "sets": ["G1"]},
            "requires": ["G1"],
            "produces": "Z1",
        },
    ]
    det = StageDetectorSteps(plan, log_fn=lambda *a, **k: None)
    dummy_agent.detector = det
    det.reset_runtime()
    sm = StageManager(dummy_agent)
    root_state = {
        "retrieved_anchors": {"S1": True},
        "retrieved": {"S1": True},
        "sets_meta": {"G1": {"by_step": "h1"}},
    }
    root = SearchNode(state=root_state, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    sm._refresh_backbone(sm.stack[-1])  # retrieve -> hop stage
    sm._refresh_backbone(sm.stack[-1])  # hop -> postprocess stage
    assert len(sm.stack) == 3
    sm._refresh_backbone(sm.stack[-1])  # postprocess auto materialization
    assert root_state["sets_meta"].get("Z1", {}).get("by_step") == "p1"
    assert len(sm.stack) == 4  # final stage added


@pytest.mark.parametrize(
    "base,tail,expected",
    [
        ("abcde", "cdef", "abcdef"),
        ("abc", "xyz", "abcxyz"),
        ("", "foo", "foo"),
        ("foo", "", "foo"),
    ],
)
def test_cat_unique_simple(dummy_agent, base, tail, expected):
    sm = StageManager(dummy_agent)
    assert sm._cat_unique(base, tail) == expected


def test_cat_unique_limit(dummy_agent):
    sm = StageManager(dummy_agent)
    base = "a" * (MAX_BACKBONE_CHARS - 2)
    tail = "aab"
    res = sm._cat_unique(base, tail)
    assert len(res) <= MAX_BACKBONE_CHARS
    assert res.endswith("ab")
