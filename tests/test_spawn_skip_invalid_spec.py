import os
os.environ["TOT_SKIP_DOWNLOAD"] = "1"
from tot.agent.stage_manager import StageManager
from tot.agent.search_node import SearchNode

class DummyAgent:
    stage_budget = 2
    def _call_llm(self, prompt, phase="branch"):
        return [123, {"keyword": "cancer", "rel": "Compound-treats-Disease", "reverse": False}]
    def _log(self, *args, **kwargs):
        pass
    llm = None
    examples = ""
    question = ""
    graph_def = ""


def test_spawn_skips_nondict_spec():
    mgr = StageManager(DummyAgent())
    root = SearchNode({}, "", 0, None, backbone_log="")
    mgr.start_stage(root, milestone=None)
    stage = mgr.stack[-1]
    branches = mgr._spawn_branches(stage, n=2)
    assert len(branches) == 1
    br = branches[0]
    assert stage.branch_budget[br] == mgr.agent.stage_budget
