import os
import importlib.util
from pathlib import Path
import types
import sys

os.environ["TOT_SKIP_DOWNLOAD"] = "1"
if "inflect" not in sys.modules:
    mod = types.ModuleType("inflect")
    mod.engine = lambda: types.SimpleNamespace(singular_noun=lambda x: None)
    sys.modules["inflect"] = mod

# Load graph_funcs without optional deps
spec = importlib.util.spec_from_file_location(
    "graph_funcs", Path(__file__).resolve().parent.parent / "tot" / "agent" / "graph_funcs.py"
)
graph_funcs_module = importlib.util.module_from_spec(spec)
for name in ["networkx", "numpy", "pandas"]:
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)
spec.loader.exec_module(graph_funcs_module)

import tot.agent.GraphAgent as GA


def build_graph():
    graph = {
        "10143": {
            "neighbors": {"Gene-interacts-Gene": ["202"]},
            "features": {"name": "geneA", "node_type": "Gene"},
        },
        "202": {
            "neighbors": {},
            "features": {"name": "geneB", "node_type": "Gene"},
        },
    }
    return graph_funcs_module.graph_funcs(graph)


class DummyGA:
    pass


def test_hop_accepts_int_id():
    gfunc = build_graph()
    st = {
        "retrieved": {"10143": True},
        "latest_ids": {"10143"},
        "last_features": [],
        "last_relations": [],
    }
    ga = GA.GraphAgent.__new__(GA.GraphAgent)
    ga.gfunc = gfunc
    ga._validate_one_src = lambda *a, **kw: (True, "")

    ok, err, extra = GA.GraphAgent._validate(ga, "Hop", {"src": [10143], "rel": "Gene-interacts-Gene", "k": 1, "reverse": False}, st)
    assert ok
    assert extra["ok_ids"] == ["10143"]
