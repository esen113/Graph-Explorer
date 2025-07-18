import os
import sys
import types
from types import SimpleNamespace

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
from tot.agent.GraphAgent import GraphAgent


class DummyAgent:
    def __init__(self, stage_budget=6):
        self.stage_budget = stage_budget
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
        self.debug_log = []
        self.stage_mgr = SimpleNamespace(_refresh_backbone=lambda st: None)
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

    assert stage.branch_budget[child] == 6
