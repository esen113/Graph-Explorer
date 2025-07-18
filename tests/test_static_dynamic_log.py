import types
from tot.agent.stage_manager import StageManager, StageInfo, MAX_BACKBONE_CHARS
from tot.agent.search_node import SearchNode
from tot.utils.utils_branch import build_branch_gen_prompt

class DummyAgent:
    examples = ""
    question = ""
    graph_def = ""

def test_static_dynamic_log_flow():
    ag = DummyAgent()
    ag.stage_budget = 2
    ag._log = lambda *a, **k: None
    sm = StageManager(ag)

    root = SearchNode(state={}, delta="root", depth=0, parent=None, backbone_log="")
    sm.start_stage(root, milestone=None)
    stage1 = sm.stack[-1]
    assert stage1.static_backbone.endswith("root")
    assert stage1.dynamic_log == ""

    # create two branches and refresh backbone
    br1 = SearchNode(state={}, delta="b1\nObservation: Hop results", depth=1, parent=root, backbone_log="")
    stage1.active_branches = [br1]
    stage1.branch_budget[br1] = 1
    stage1.branch_idx = 0
    sm._refresh_backbone(stage1)
    first_dyn = stage1.dynamic_log
    assert first_dyn.endswith("Observation: Hop results")
    assert stage1.static_backbone.endswith("root")

    br2 = SearchNode(state={}, delta="b2", depth=1, parent=root, backbone_log="")
    stage1.active_branches.append(br2)
    stage1.branch_idx = 1
    sm._refresh_backbone(stage1)
    assert stage1.dynamic_log.endswith("b2")
    assert len(stage1.dynamic_log) >= len(first_dyn)

    prompt1 = build_branch_gen_prompt(ag, stage1, ctx_chars=MAX_BACKBONE_CHARS)
    assert "Hop results" not in prompt1

    # start next stage with br2
    sm.start_stage(br2, milestone=None)
    stage2 = sm.stack[-1]
    assert first_dyn not in stage2.static_backbone
    assert stage2.dynamic_log == ""

    prompt = build_branch_gen_prompt(ag, stage2, ctx_chars=MAX_BACKBONE_CHARS)
    assert "Hop results" not in prompt
