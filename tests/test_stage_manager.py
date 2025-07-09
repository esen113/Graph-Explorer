import os
import pytest
os.environ["TOT_SKIP_DOWNLOAD"] = "1"
from tot.agent.search_node import SearchNode
from tot.agent.stage_manager import StageManager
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
    ag.stage_budget = 2
    ag.llm = DummyLLM()
    ag._log = lambda *a, **k: None
    ag.stopped = False
    return ag


def test_budget_recover(dummy_agent):
    sm = StageManager(dummy_agent)
    root = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    assert sm.tick() == 1
    sm.recover()
    assert len(sm.stack[-1].active_branches) == 4


def test_recover_budget_exhausted(dummy_agent):
    sm = StageManager(dummy_agent)
    root = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    sm.stack[-1].budget_left = -1
    sm.recover()
    assert dummy_agent.stopped
    assert len(sm.stack) == 0


def test_recover_no_viable_branch(dummy_agent, monkeypatch):
    sm = StageManager(dummy_agent)
    root = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    sm.stack[-1].budget_left = 1
    monkeypatch.setattr(sm, "_spawn_branches", lambda stage: [stage.ventry_node])
    sm.recover()
    assert dummy_agent.stopped
    assert len(sm.stack) == 0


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
