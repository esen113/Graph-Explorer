import os
import sys
import types
import pytest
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

class StubAgent:
    stage_budget = 6
    enable_branches = True

    def _log(self, phase, msg):
        pass

    def _call_llm(self, prompt, phase="branch"):
        return [{"keyword": "foo", "rel": "bar", "reverse": False}]

    def _exec_single(self, spec, state):
        return "OK", False, None, None, None, None


def make_node(depth=0, delta=""):
    return SearchNode(state={}, delta=delta, depth=depth, parent=None, backbone_log="")


def test_reflection_child_inherit_remaining():
    agent = StubAgent()
    sm = StageManager(agent)

    root = make_node()
    sm.start_stage(root, milestone=None)

    st = sm.stack[-1]
    st.branch_budget[root] = 1
    st.branch_idx = 0

    child = make_node(depth=1)
    ga = GraphAgent.__new__(GraphAgent)
    ga.debug_log = []
    ga.stage_budget = agent.stage_budget
    ga.stage_mgr = sm
    ga.examples = ""
    ga.question = ""
    ga.graph_def = ""
    ga._log = lambda *a, **k: None
    GraphAgent._swap_branch(ga, st, root, child)

    assert st.branch_budget[child] <= 1
    assert st.branch_budget[root] == StageManager.EXHAUSTED


def test_spawn_branches_full_budget():
    agent = StubAgent()
    sm = StageManager(agent)

    ventry = make_node()
    sm.start_stage(ventry, milestone=None)
    st = sm.stack[-1]

    st.branch_budget[ventry] = 0
    st.spawned = False

    new_br = sm._spawn_branches(st, n=3)
    for n in new_br:
        assert st.branch_budget[n] == agent.stage_budget


def test_start_stage_budget():
    agent = StubAgent()
    sm = StageManager(agent)

    ventry = make_node()
    sm.start_stage(ventry, milestone={"idx": 0})
    st = sm.stack[-1]
    assert st.branch_budget[ventry] == agent.stage_budget


def test_recover_switches_branch():
    agent = StubAgent()
    sm = StageManager(agent)

    ventry = make_node()
    sm.start_stage(ventry, milestone=None)
    st = sm.stack[-1]

    child1, child2 = make_node(), make_node()
    st.active_branches += [child1, child2]
    st.branch_budget[child1] = 3
    st.branch_budget[child2] = 5

    st.branch_budget[ventry] = StageManager.EXHAUSTED
    st.branch_idx = 0

    nxt = sm.recover()
    assert nxt is child1
    assert st.branch_idx == 1
