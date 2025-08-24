import os
import sys
import types
import copy
import importlib.util
from pathlib import Path

import pytest

os.environ["TOT_SKIP_DOWNLOAD"] = "1"

# Provide dummy optional modules
if "inflect" not in sys.modules:
    mod = types.ModuleType("inflect")
    mod.engine = lambda: types.SimpleNamespace(singular_noun=lambda x: None)
    sys.modules["inflect"] = mod
for name in ["networkx", "numpy", "pandas"]:
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)

spec = importlib.util.spec_from_file_location(
    "graph_funcs", Path(__file__).resolve().parent.parent / "tot" / "agent" / "graph_funcs.py"
)
graph_funcs_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(graph_funcs_module)

from tot.agent.GraphAgent import GraphAgent
from tot.agent.stage_manager import MAX_BACKBONE_CHARS
from tests.dummy_llm import FakeLLM


def build_graph():
    graph = {
        "D1": {
            "neighbors": {"Disease-presents-Symptom": ["S1"]},
            "features": {"name": "disease1", "node_type": "Disease"},
        },
        "S1": {
            "neighbors": {},
            "features": {"name": "symptom1", "node_type": "Symptom"},
        },
    }
    return graph_funcs_module.graph_funcs(graph)


class DummyRetriever:
    def __init__(self, mapping):
        self.mapping = mapping

    def search_and_filter(self, keyword, k=3, min_score=0.50):
        return self.mapping.get(keyword, [])


class DummyDetector:
    """Detector that signals a milestone only once."""

    def __init__(self):
        self.enabled = True
        self.called = False

    def reached_milestone(self, state):
        if not self.called:
            self.called = True
            return True
        return False

    def next_milestone(self):
        return "next"

    def feed_types(self, *a, **k):
        pass

    def hint(self):
        return ""


def make_agent():
    replies = [
        "think1",
        {"name": "RetrieveNode", "args": {"keyword": "disease1"}},
        "think2",
        {"name": "Hop", "args": {"src": ["D1"], "rel": "Disease-presents-Symptom"}},
        "think3",
        {"name": "Finish", "args": {"final answer": "symptom1"}},
    ]
    llm = FakeLLM(replies)

    ag = GraphAgent.__new__(GraphAgent)
    ag.enable_branches = True
    ag.stage_budget = 2
    ag.max_steps = 6
    ag.llm = llm
    ag.agent_prompt = types.SimpleNamespace(
        format_prompt=lambda **kw: types.SimpleNamespace(
            to_messages=lambda: [types.SimpleNamespace(content=kw.get("scratchpad", ""))]
        )
    )
    ag.examples = ""
    ag.graph_def = ""
    ag.use_planner_hint = False
    ag.no_fallback_resolve = True
    ag.temperature = 0.0
    ag.eval_mode = "exact"
    ag.gfunc = build_graph()
    ag.retriever = DummyRetriever({"disease1": [(0.9, {"id": "D1", "type": "Disease"})]})
    ag.union_window = 3
    ag.allowed_relations = {"Disease-presents-Symptom"}
    ag.reverse_map = {}
    ag.type_constraints = {"Disease": {"Disease-presents-Symptom"}}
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
    ag.root_state_tpl = {
        "retrieved": {},
        "last_relations": [],
        "last_features": [],
        "allow_multi_src": False,
        "retrieved_nodes": [],
        "union_hist": [],
        "retr_phase": "INIT",
        "retr_after_hop": False,
        "last_valid_obs": "",
    }
    GraphAgent._init_state(ag)
    ag.detector = DummyDetector()
    return ag


def run_simple_question():
    agent = make_agent()
    agent.run("Which cellular component ...", "symptom1")
    return agent


def test_milestone_backbone():
    ag = run_simple_question()
    first_stage = ag.stage_mgr.stack[0]
    assert "RetrieveNode" in first_stage.static_backbone
    assert "Observation:" in first_stage.static_backbone
    assert first_stage.dynamic_log == ""


def test_finish_backbone():
    ag = run_simple_question()
    last_stage = ag.stage_mgr.stack[-1]
    assert len(last_stage.dynamic_log) <= MAX_BACKBONE_CHARS


def test_spawn_not_affect_backbone(monkeypatch):
    ag = run_simple_question()
    stage = ag.stage_mgr.stack[0]
    before = stage.static_backbone
    monkeypatch.setattr(ag.stage_mgr, "_spawn_branches", lambda st, n=4: [st.ventry_node])
    stage.branch_budget[ag.root] = 1
    ag.stage_mgr.tick()
    after = stage.static_backbone
    assert before == after

