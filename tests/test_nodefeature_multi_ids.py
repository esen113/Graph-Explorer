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

from tot.agent.GraphAgent import GraphAgent


class DummyRetriever:
    def search_and_filter(self, keyword, k=3, min_score=0.50):
        if keyword == "item":
            return [
                (0.9, {"id": "A1", "type": "Anatomy"}),
                (0.8, {"id": "A2", "type": "Anatomy"}),
            ]
        return []


def make_agent():
    ag = GraphAgent.__new__(GraphAgent)
    graph = {
        "A1": {
            "neighbors": {},
            "features": {"name": "n1", "price": "10", "node_type": "Anatomy"},
        },
        "A2": {
            "neighbors": {},
            "features": {"name": "n2", "price": "20", "node_type": "Anatomy"},
        },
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
    GraphAgent._init_state(ag)
    return ag


def test_nodefeature_multi_ids():
    ag = make_agent()
    st = copy.deepcopy(ag.root_state_tpl)
    ag._exec_single({"name": "RetrieveNode", "args": {"keyword": "item"}}, st)
    obs, *_ = ag._exec_single(
        {"name": "NodeFeature", "args": {"ids": ["A1", "A2"], "attr": "price"}},
        st,
    )
    assert "[A1] price: 10" in obs
    assert "[A2] price: 20" in obs

    obs2, *_ = ag._exec_single(
        {"name": "NodeFeature", "args": {"ids": ["A1", "B3"], "attr": "price"}},
        st,
    )
    assert "[A1] price: 10" in obs2
    assert "[B3] price: <MISSING>" in obs2

