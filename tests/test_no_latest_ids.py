import pytest
from types import SimpleNamespace
import os
import importlib.util
from pathlib import Path
import types
import sys
import pytest

os.environ["TOT_SKIP_DOWNLOAD"] = "1"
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
from tests.dummy_llm import FakeLLM

def build_graph():
    graph = {
        "A": {
            "neighbors": {"Gene-interacts-Gene": ["B"]},
            "features": {"name": "geneA", "node_type": "Gene"},
        },
        "B": {
            "neighbors": {},
            "features": {"name": "geneB", "node_type": "Gene"},
        },
        "X": {
            "neighbors": {},
            "features": {"name": "geneX", "node_type": "Gene"},
        },
        "Y": {
            "neighbors": {},
            "features": {"name": "geneY", "node_type": "Gene"},
        },
    }
    return graph_funcs_module.graph_funcs(graph)

class DummyRetriever:
    def __init__(self, mapping=None):
        self.mapping = mapping or {}

    def search_and_filter(self, keyword, k=3, min_score=0.50):
        return self.mapping.get(keyword, [])

class MockPrompt:
    def format_prompt(self, **kw):
        return SimpleNamespace(to_messages=lambda: [SimpleNamespace(content="")])


def make_agent():
    ag = GraphAgent.__new__(GraphAgent)
    ag.gfunc = build_graph()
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
    ag.allowed_relations = {"Gene-interacts-Gene"}
    ag.reverse_map = {}
    ag.type_constraints = {"Gene": {"Gene-interacts-Gene"}}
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
    ag.llm = FakeLLM([])
    ag.agent_prompt = MockPrompt()
    GraphAgent._init_state(ag)
    ag.g_evidence = {
        "A": {"type": "Gene"},
        "B": {"type": "Gene"},
        "X": {"type": "Gene"},
        "Y": {"type": "Gene"},
    }
    return ag


def test_hop_old_id_allowed():
    """Hop should allow using previously retrieved IDs, not just the latest ones."""
    agent = make_agent()
    st = agent.root_state_tpl.copy()
    st["retrieved"] = {"A": True, "B": True}

    ok, err, _ = agent._validate(
        "Hop",
        {"src": ["A"], "rel": "Gene-interacts-Gene", "k": 1, "reverse": False},
        st,
    )
    assert ok, err


def test_old_id_error_is_gone():
    agent = make_agent()
    st = agent.root_state_tpl.copy()
    st["retrieved"] = {"X": True}
    ok, err, _ = agent._validate(
        "Hop",
        {"src": ["X"], "rel": "Gene-interacts-Gene", "k": 1, "reverse": False},
        st,
    )
    assert err != "id_not_latest"


def test_still_blocks_unknown_id():
    agent = make_agent()
    st = agent.root_state_tpl.copy()
    st["retrieved"] = {"Y": True}
    ok, err, _ = agent._validate(
        "Hop",
        {"src": ["Z"], "rel": "Gene-interacts-Gene", "k": 1, "reverse": False},
        st,
    )
    assert not ok and err == "id_not_retrieved"

