import os
import importlib.util
from pathlib import Path
import types
import sys
import copy
import pytest

os.environ["TOT_SKIP_DOWNLOAD"] = "1"
if "inflect" not in sys.modules:
    mod = types.ModuleType("inflect")
    mod.engine = lambda: types.SimpleNamespace(singular_noun=lambda x: None)
    sys.modules["inflect"] = mod
for name in ["networkx", "numpy", "pandas"]:
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)

import tot.agent.GraphAgent as GA

spec = importlib.util.spec_from_file_location(
    "graph_funcs",
    Path(__file__).resolve().parent.parent / "tot" / "agent" / "graph_funcs.py",
)
graph_funcs_module = importlib.util.module_from_spec(spec)
for name in ["networkx", "numpy", "pandas"]:
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)
spec.loader.exec_module(graph_funcs_module)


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
    ag = GA.GraphAgent.__new__(GA.GraphAgent)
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
        "union_hist": [],
        "retr_phase": "INIT",
        "retr_after_hop": False,
        "latest_ids": set(),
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
    GA.GraphAgent._init_state(ag)
    return ag


def test_old_id_rejected_after_hop(agent):
    st = copy.deepcopy(agent.root_state_tpl)
    ob, dn, an, _, _, _ = agent._exec_single(
        {"name": "RetrieveNode", "args": {"keyword": "disease1"}}, st
    )
    assert st["latest_ids"] == {"D1"}
    ob, dn, an, _, _, _ = agent._exec_single(
        {"name": "Hop", "args": {"src": ["D1"], "rel": "Disease-presents-Symptom"}}, st
    )
    assert st["latest_ids"] == {"S1"}
    ob, dn, an, _, _, _ = agent._exec_single(
        {"name": "Hop", "args": {"src": ["D1"], "rel": "Disease-presents-Symptom"}}, st
    )
    assert st["last_err_code"] == "duplicate_action"
    assert ob.startswith("ERROR: duplicate_action:")


def test_retrieve_miss_clears_latest(agent):
    st = copy.deepcopy(agent.root_state_tpl)
    # first successful retrieve and hop
    agent._exec_single({"name": "RetrieveNode", "args": {"keyword": "disease1"}}, st)
    agent._exec_single(
        {"name": "Hop", "args": {"src": ["D1"], "rel": "Disease-presents-Symptom"}}, st
    )
    assert st["latest_ids"] == {"S1"}
    # failed retrieve should clear latest_ids
    agent._exec_single({"name": "RetrieveNode", "args": {"keyword": "none"}}, st)
    assert st["latest_ids"] == set()
    ob, dn, an, _, _, _ = agent._exec_single(
        {"name": "Hop", "args": {"src": ["D1"], "rel": "Disease-presents-Symptom"}}, st
    )
    assert st["last_err_code"] == "duplicate_action"
    assert ob.startswith("ERROR: duplicate_action:")


def test_duplicate_retrieve(agent):
    st = copy.deepcopy(agent.root_state_tpl)
    agent._exec_single({"name": "RetrieveNode", "args": {"keyword": "disease1"}}, st)
    agent._exec_single(
        {"name": "Hop", "args": {"src": ["D1"], "rel": "Disease-presents-Symptom"}}, st
    )
    ob, dn, an, _, _, _ = agent._exec_single(
        {"name": "RetrieveNode", "args": {"keyword": "disease1"}}, st
    )
    assert st["last_err_code"] == "duplicate_action"
    assert ob.startswith("ERROR: duplicate_action:")
