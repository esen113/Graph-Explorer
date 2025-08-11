import copy
import importlib.util
import types
import sys
import os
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
    "graph_funcs",
    Path(__file__).resolve().parent.parent / "tot" / "agent" / "graph_funcs.py",
)
graph_funcs_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(graph_funcs_module)

from tot.agent.GraphAgent import GraphAgent
from tot.agent.search_node import SearchNode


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


@pytest.fixture
def agent():
    ag = GraphAgent.__new__(GraphAgent)
    ag.gfunc = build_graph()
    ag.retriever = DummyRetriever(
        {
            "disease1": [(0.9, {"id": "D1", "type": "Disease"})],
            "none": [],
        }
    )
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
    GraphAgent._init_state(ag)
    return ag


def test_cache_and_reflection_prompt(agent):
    st = copy.deepcopy(agent.root_state_tpl)
    # first retrieve success
    obs1, _, _, _, _, _ = agent._exec_single(
        {"name": "RetrieveNode", "args": {"keyword": "disease1"}}, st
    )
    assert st["last_valid_obs"].startswith("Candidates:")
    # hop success updates the cache
    obs2, _, _, _, _, _ = agent._exec_single(
        {"name": "Hop", "args": {"src": ["D1"], "rel": "Disease-presents-Symptom"}}, st
    )
    assert st["last_valid_obs"].startswith("Hop results")
    # failing retrieve keeps last_valid_obs
    obs3, _, _, _, _, _ = agent._exec_single(
        {"name": "RetrieveNode", "args": {"keyword": "none"}}, st
    )
    assert st["last_valid_obs"].startswith("Hop results")
    node = SearchNode(st, "", 1, None, backbone_log="")
    agent.stage_mgr.stack = [types.SimpleNamespace(static_backbone="", dynamic_log="")]
    agent.agent_prompt = types.SimpleNamespace(
        format_prompt=lambda **kw: types.SimpleNamespace(
            to_messages=lambda: [
                types.SimpleNamespace(content=kw.get("scratchpad", ""))
            ]
        )
    )
    agent.examples = ""
    agent.graph_def = ""
    agent.question = ""
    prompt = agent._reflection_text_prompt(
        node, {"name": "RetrieveNode", "args": {"keyword": "none"}}, obs3, 1
    )
    assert "Latest-Valid-Choices:" in prompt
    assert st["last_valid_obs"] in prompt
