import os
import pytest
os.environ["TOT_SKIP_DOWNLOAD"] = "1"

try:
    from tot.agent.graph_agent import GraphAgent
except ModuleNotFoundError:  # pragma: no cover - for backward compatibility
    from tot.agent.GraphAgent import GraphAgent
from tot.agent.search_node import SearchNode
from tot.agent.stage_manager import StageInfo, StageManager


def test_swap_branch_exhausted_ventry():
    ga = GraphAgent.__new__(GraphAgent)
    ga.debug_log = []
    ga._log = lambda *a, **k: None
    ga.stage_budget = 6
    sm = StageManager(ga)
    ga.stage_mgr = sm

    ventry = SearchNode(state={}, delta="", depth=0, parent=None, backbone_log="")
    stage = StageInfo(k=0, milestone=None, static_backbone="", dynamic_log="", ventry_node=ventry, active_branches=[ventry])
    stage.branch_budget[ventry] = StageManager.EXHAUSTED
    stage.branch_idx = 0

    new = SearchNode(state={}, delta="", depth=1, parent=ventry, backbone_log="")
    GraphAgent._swap_branch(ga, stage, ventry, new)

    assert stage.branch_budget[new] == StageManager.EXHAUSTED
