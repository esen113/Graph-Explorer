import os
import sys
import types
import importlib.util
from pathlib import Path
import copy

os.environ["TOT_SKIP_DOWNLOAD"] = "1"
for name in ["networkx", "numpy", "pandas", "sentence_transformers"]:
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)
if "inflect" not in sys.modules:
    mod = types.ModuleType("inflect")
    mod.engine = lambda: types.SimpleNamespace(singular_noun=lambda x: None)
    sys.modules["inflect"] = mod

spec = importlib.util.spec_from_file_location(
    "graph_funcs",
    Path(__file__).resolve().parent.parent / "tot" / "agent" / "graph_funcs.py",
)
graph_funcs_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(graph_funcs_module)

import tot.agent.GraphAgent as GA
from tot.agent.stage_manager import StageManager
from tot.agent.search_node import SearchNode
from tests.dummy_llm import FakeLLM
from types import SimpleNamespace

class DummyRetriever:
    def search_and_filter(self, keyword, k=3, min_score=0.50):
        if keyword == "midbrain":
            return [(0.9, {"id": "M1", "type": "Anatomy"})]
        return []

def make_agent():
    ag = GA.GraphAgent.__new__(GA.GraphAgent)
    graph = {
        "M1": {"neighbors": {}, "features": {"name": "mid", "node_type": "Anatomy"}}
    }
    ag.gfunc = graph_funcs_module.graph_funcs(graph)
    ag.retriever = DummyRetriever()
    ag.union_window = 3
    ag.root_state_tpl = {
        "retrieved": {},
        "last_relations": [],
        "last_features": [],
        "allow_multi_src": False,
        "retrieved_nodes": [],
        "retr_phase": "INIT",
        "retr_after_hop": False,
        "last_valid_obs": "",
    }
    ag.allowed_relations = set()
    ag.reverse_map = {}
    ag.type_constraints = {}
    ag.undirected_relations = set()
    ag.auto_reverse_enabled = True
    ag._nodetype_keywords = {
        "anatomy",
        "biological process",
        "cellular component",
        "compound",
        "disease",
        "gene",
        "molecular function",
        "pathway",
        "pharmacologic class",
        "side effect",
        "symptom",
    }
    ag.stage_budget = 6
    ag.detector = None
    ag.examples = ""
    ag.question = ""
    ag.graph_def = ""
    GA.GraphAgent._init_state(ag)
    return ag


def test_stage_switch_preserves_sets():
    ag = make_agent()
    root = SearchNode(copy.deepcopy(ag.root_state_tpl), "", 0, None, backbone_log="")
    ag.stage_mgr.start_stage(root, milestone=None)
    st = copy.deepcopy(ag.root_state_tpl)
    ag._exec_single({"name": "RetrieveNode", "args": {"keyword": "midbrain"}}, st)
    assert len(ag.executed_actions) == 1
    assert "midbrain" in ag.used_keywords_global
    new_root = SearchNode(st, "", 0, None, backbone_log="")
    ag.stage_mgr.start_stage(new_root, milestone=None)
    assert len(ag.executed_actions) == 1
    assert "midbrain" in ag.used_keywords_global

def test_recover_preserves_sets():
    ag = make_agent()
    root = SearchNode(copy.deepcopy(ag.root_state_tpl), "", 0, None, backbone_log="")
    ag.stage_mgr.start_stage(root, milestone=None)
    st = copy.deepcopy(ag.root_state_tpl)
    ag._exec_single({"name": "RetrieveNode", "args": {"keyword": "midbrain"}}, st)
    ag.stage_mgr.start_stage(SearchNode(st, "", 0, None, backbone_log=""), milestone=None)
    ag.stage_mgr.recover()
    assert len(ag.executed_actions) == 1
    assert "midbrain" in ag.used_keywords_global

def test_hard_reset_clears_sets():
    ag = make_agent()
    root = SearchNode(copy.deepcopy(ag.root_state_tpl), "", 0, None, backbone_log="")
    ag.stage_mgr.start_stage(root, milestone=None)
    st = copy.deepcopy(ag.root_state_tpl)
    ag._exec_single({"name": "RetrieveNode", "args": {"keyword": "midbrain"}}, st)
    assert ag.executed_actions and ag.used_keywords_global
    ag._hard_reset()
    assert not ag.executed_actions
    assert not ag.used_keywords_global

def test_duplicate_action_blocked():
    ag = make_agent()
    root = SearchNode(copy.deepcopy(ag.root_state_tpl), "", 0, None, backbone_log="")
    ag.stage_mgr.start_stage(root, milestone=None)
    st = copy.deepcopy(ag.root_state_tpl)
    ag._exec_single({"name": "RetrieveNode", "args": {"keyword": "midbrain"}}, st)
    # reset last_action to bypass repeated_retrieve rule
    st["last_action"] = {"name": "NodeFeature", "args": {}}
    obs, *_ = ag._exec_single({"name": "RetrieveNode", "args": {"keyword": "midbrain"}}, st)
    assert obs.startswith("ERROR: duplicate_action")
    assert len(ag.executed_actions) == 1


def test_dedup_after_validation_fail():
    ag = make_agent()
    st = copy.deepcopy(ag.root_state_tpl)
    act = {"name": "NodeFeature", "args": {"id": "999", "attr": "name"}}
    obs, *_ = ag._exec_single(act, st)
    assert obs.startswith("id_not_retrieved")
    assert len(ag.executed_actions) == 1
    obs2, *_ = ag._exec_single(act, st)
    assert obs2.startswith("ERROR: duplicate_action")


def test_duplicate_thought_triggers_reflection():
    ag = make_agent()
    ag.temperature = 0.0
    ag.stage_budget = 4
    ag.agent_prompt = SimpleNamespace(
        format_prompt=lambda **kw: SimpleNamespace(
            to_messages=lambda: [SimpleNamespace(content=kw.get("scratchpad", ""))]
        )
    )
    ag.llm = FakeLLM(['{"name": "Finish", "args": {"final answer": "mid"}}'])
    GA.GraphAgent._init_state(ag)

    root = SearchNode(copy.deepcopy(ag.root_state_tpl), "", 0, None, backbone_log="")
    ag.stage_mgr.start_stage(root, milestone=None)

    ag.executed_thoughts.add("think1")
    ag.stage_mgr.stack[-1].executed_thoughts.add("think1")

    child = ag._reflection_and_retry(
        root,
        {"name": "Thought", "args": {"text": "think1!"}},
        "ERROR: duplicate_thought",
        max_ref=1,
    )

    assert child is not None
    assert child.last_action["name"] == "Finish"
