import os
os.environ["TOT_SKIP_DOWNLOAD"] = "1"
from tot.agent.stage_manager import StageManager
from tot.agent.search_node import SearchNode


class ErrAgent:
    stage_budget = 6
    enable_branches = True

    def __init__(self):
        self.fail_once = True

    def _exec_single(self, act, st):
        if self.fail_once:
            self.fail_once = False
            return "ERROR: not_found", False, "", 0, False, []
        return "OK", False, "", 0, False, []

    def _call_llm(self, prompt, phase="branch"):
        return [{"name": "RetrieveNode", "args": {"keyword": "disease"}}]

    def _log(self, *_, **__):
        pass

    llm = None
    examples = ""
    question = ""
    graph_def = ""


def test_reflection_flagged_on_error():
    mgr = StageManager(ErrAgent())
    root = SearchNode({}, "", 0, None, backbone_log="")
    mgr.start_stage(root, None)
    stage = mgr.stack[-1]
    branches = mgr._spawn_branches(stage, n=1)
    assert "ERROR:" in branches[0].delta

