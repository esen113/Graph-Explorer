import os
os.environ["TOT_SKIP_DOWNLOAD"] = "1"
from tot.agent.stage_manager import StageManager
from tot.agent.search_node import SearchNode

class DummyAgent:
    """minimal stub for StageManager"""
    def __init__(self, stage_budget=6):
        self.stage_budget = stage_budget
        self.enable_branches = True
        self.detector = None
        self.stopped = False
        self.llm_resp = []
        self.examples = ""
        self.question = ""
        self.graph_def = ""

    def _log(self, *args, **kwargs):
        pass

    def _call_llm(self, prompt, phase="branch"):
        return self.llm_resp

    def _exec_single(self, spec, state):
        return "OK", False, None, None, None, None

def make_dummy_node():
    return SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")

def test_spawn_branches_full_budget():
    agent = DummyAgent(stage_budget=6)
    sm = StageManager(agent)

    ventry = make_dummy_node()
    sm.start_stage(ventry, milestone={})
    stage = sm.stack[-1]

    agent.llm_resp = [
        {"name": "Hop", "args": {"src": ["X"], "rel": "R", "k": 1, "reverse": False}},
        {"keyword": "foo", "rel": "bar", "reverse": False},
    ]

    branches = sm._spawn_branches(stage, n=4)

    for b in branches:
        assert stage.branch_budget[b] == 6

def test_tick_triggers_spawn_full_budget():
    agent = DummyAgent(stage_budget=6)
    sm = StageManager(agent)

    ventry = make_dummy_node()
    sm.start_stage(ventry, milestone={})
    stage = sm.stack[-1]

    stage.branch_budget[ventry] = 1
    agent.llm_resp = [
        {"name": "Hop", "args": {"src": ["Y"], "rel": "S", "k": 1, "reverse": False}}
    ]

    sm.tick()

    new_nodes = [n for n in stage.active_branches if n is not ventry]
    assert new_nodes
    for n in new_nodes:
        assert stage.branch_budget[n] == 6
