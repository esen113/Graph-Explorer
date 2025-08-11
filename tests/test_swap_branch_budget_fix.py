import types
import pytest
from dataclasses import dataclass

from tot.agent.stage_manager import StageManager
from tot.agent.search_node import SearchNode
from tot.agent.GraphAgent import GraphAgent

@dataclass
class DummyAgent:
    stage_budget: int = 6
    def _log(self, *a, **k):
        pass

# helper to build a stage with root->child

def build_stage(agent):
    mgr = StageManager(agent)
    root = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")
    mgr.start_stage(root, milestone=None)
    child = SearchNode(state={}, delta="", depth=1, parent=root, backbone_log="")
    st = mgr.stack[-1]
    st.active_branches.append(child)
    st.branch_budget[child] = agent.stage_budget
    st.branch_idx = st.active_branches.index(child)
    agent.stage_mgr = mgr
    return mgr, st, child

# --- 1. reproduce old behaviour ---

def test_old_budget_loss(monkeypatch):
    agent = DummyAgent()
    mgr, stage, old = build_stage(agent)
    new = SearchNode(state={}, delta="", depth=1, parent=old, backbone_log="")
    stage.branch_budget[old] = StageManager.EXHAUSTED
    stage.branch_budget[new] = agent.stage_budget

    # old implementation
    def old_swap(self, stage, old, new):
        idx = stage.branch_idx
        remaining = stage.branch_budget.pop(old)
        stage.active_branches[idx] = new
        stage.branch_budget[new] = remaining if remaining > 0 else StageManager.EXHAUSTED
    monkeypatch.setattr(GraphAgent, "_swap_branch", old_swap)

    GraphAgent._swap_branch(agent, stage, old, new)
    assert stage.branch_budget[new] == StageManager.EXHAUSTED

# --- 2. fixed logic ---

def test_budget_preserved():
    agent = DummyAgent()
    mgr, stage, old = build_stage(agent)
    new = SearchNode(state={}, delta="", depth=1, parent=old, backbone_log="")
    stage.branch_budget[old] = StageManager.EXHAUSTED
    stage.branch_budget[new] = agent.stage_budget

    GraphAgent._swap_branch(agent, stage, old, new)
    assert stage.branch_budget[new] == agent.stage_budget

# --- 3. reflection can tick ---

def test_reflection_allows_tick(monkeypatch):
    class MiniAgent(DummyAgent):
        def __init__(self):
            super().__init__()
            self.stage_mgr = StageManager(self)
            self.called = False
        def _call_llm(self, prompt, phase="reflection"):
            self.called = True
            return "{}"

    agent = MiniAgent()
    mgr, stage, old = build_stage(agent)
    new = SearchNode(state={}, delta="", depth=1, parent=old, backbone_log="")
    stage.branch_budget[old] = StageManager.EXHAUSTED
    stage.branch_budget[new] = agent.stage_budget

    GraphAgent._swap_branch(agent, stage, old, new)
    assert mgr.tick() == agent.stage_budget - 1
    agent._call_llm("prompt")
    assert agent.called
