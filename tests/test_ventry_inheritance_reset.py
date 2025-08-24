import os
import sys
import types

os.environ["TOT_SKIP_DOWNLOAD"] = "1"
for name in ["networkx", "numpy", "pandas", "sentence_transformers"]:
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)
if "inflect" not in sys.modules:
    mod = types.ModuleType("inflect")
    mod.engine = lambda: types.SimpleNamespace(singular_noun=lambda x: None)
    sys.modules["inflect"] = mod

from tot.agent.stage_manager import StageManager
from tot.agent.search_node import SearchNode
try:
    from tot.agent.graph_agent import GraphAgent
except ModuleNotFoundError:  # pragma: no cover - for backward compatibility
    from tot.agent.GraphAgent import GraphAgent


class DummyAgent:
    def __init__(self, stage_budget=6):
        self.stage_budget = stage_budget
        self.enable_branches = True
        self.detector = None
        self.stopped = False
        self.examples = ""
        self.question = ""
        self.graph_def = ""

    def _log(self, *a, **k):
        pass


def make_node():
    return SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")


class GAStub(GraphAgent):
    def __init__(self, stage_budget=6):
        # bypass heavy GraphAgent.__init__
        self.stage_budget = stage_budget
        self.enable_branches = True
        self.debug_log = []
        self.stage_mgr = StageManager(self)
        self.examples = ""
        self.question = ""
        self.graph_def = ""

    def _log(self, *a, **k):
        pass


def test_ventry_inheritance_reset():
    agent = DummyAgent(stage_budget=6)
    sm = StageManager(agent)

    ventry = make_node()
    sm.start_stage(ventry, milestone={})
    stage = sm.stack[-1]

    stage.branch_budget[ventry] = 1

    child = make_node()
    g = GAStub(stage_budget=6)
    g._swap_branch(stage=stage, old=ventry, new=child)

    assert stage.branch_budget[child] == 1


class FakeAgent:
    _swap_branch = GraphAgent._swap_branch

    def __init__(self, stage_budget=6):
        self.stage_budget = stage_budget
        self.enable_branches = True
        self.stage_mgr = StageManager(self)
        self.debug_log = []
        self.detector = None
        self.stopped = False
        self.llm_resp = [{"keyword": "foo", "rel": "bar", "reverse": False}]

    def _log(self, *a, **k):
        pass

    def _call_llm(self, prompt, phase="branch"):
        return self.llm_resp

    def _exec_single(self, spec, state):
        return "OK", False, None, None, None, None


def test_ventry_child_full_budget():
    agent = FakeAgent(stage_budget=6)
    sm = agent.stage_mgr
    ventry = make_node()
    sm.start_stage(ventry, milestone=None)

    sm.stack[-1].branch_budget[ventry] = 0
    child, *_ = sm._spawn_branches(sm.stack[-1], n=1)
    agent._swap_branch(sm.stack[-1], ventry, child)

    assert sm.stack[-1].branch_budget[child] == StageManager.EXHAUSTED
    assert sm.stack[-1].branch_budget[ventry] == StageManager.EXHAUSTED


def test_spawn_branches_keep_full_budget():
    agent = FakeAgent(stage_budget=6)
    sm = agent.stage_mgr
    ventry = make_node()
    sm.start_stage(ventry, milestone=None)

    sm.stack[-1].branch_budget[ventry] = 0
    childs = sm._spawn_branches(sm.stack[-1], n=3)
    assert all(sm.stack[-1].branch_budget[c] == 6 for c in childs)
