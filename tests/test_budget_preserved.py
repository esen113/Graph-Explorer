import os
os.environ["TOT_SKIP_DOWNLOAD"] = "1"
from tot.agent.stage_manager import StageManager
from tot.agent.search_node import SearchNode


class DummyAgent:
    stage_budget = 6

    def _exec_single(self, act, st):
        return "OK", False, "", 0, False, []

    def _call_llm(self, prompt, phase="branch"):
        return [{"name": "Finish", "args": {}}]

    def _log(self, *_, **__):
        pass

    llm = None
    examples = ""
    question = ""
    graph_def = ""


def test_pre_decrement_budget():
    mgr = StageManager(DummyAgent())
    root = SearchNode({}, "", 0, None, backbone_log="")
    mgr.start_stage(root, None)
    stage = mgr.stack[-1]
    branches = mgr._spawn_branches(stage, n=1)
    br = branches[0]
    assert stage.branch_budget[br] == 6
    stage.active_branches.append(br)
    stage.branch_idx = stage.active_branches.index(br)
    mgr.tick()
    assert stage.branch_budget[br] == 5

