import importlib.util
from pathlib import Path

from tot.agent.GraphAgent import GraphAgent, Node

spec = importlib.util.spec_from_file_location(
    "graph_funcs", Path(__file__).resolve().parent.parent / "tot" / "agent" / "graph_funcs.py"
)
graph_funcs_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(graph_funcs_module)


def test_list_relations_with_counts():
    graph = {
        "1": {
            "neighbors": {"r1": ["2", "3"], "r2": []},
            "features": {},
        }
    }
    gfunc = graph_funcs_module.graph_funcs(graph)
    assert gfunc.list_relations_with_counts("1") == {"r1": 2, "r2": 0}


def test_list_relations_with_counts_handles_malformed_neighbors():
    graph = {
        "1": {"neighbors": {}, "features": {}},
        "2": {"neighbors": {}, "features": {}},
        "3": {"neighbors": {}, "features": {}},
    }
    gfunc = graph_funcs_module.graph_funcs(graph)
    gfunc.graph_index["1"]["neighbors"] = []
    gfunc.graph_index["2"]["neighbors"] = None
    gfunc.graph_index["3"]["neighbors"] = 123
    assert gfunc.list_relations_with_counts("1") == {}
    assert gfunc.list_relations_with_counts("2") == {}
    assert gfunc.list_relations_with_counts("3") == {}


def test_list_relations_with_counts_various_value_types():
    graph = {
        "1": {
            "neighbors": {
                "r1": {"a", "b"},
                "r2": ("c",),
                "r3": 5,
                "r4": None,
            },
            "features": {},
        }
    }
    gfunc = graph_funcs_module.graph_funcs(graph)
    assert gfunc.list_relations_with_counts("1") == {
        "r1": 2,
        "r2": 1,
        "r3": 5,
        "r4": 0,
    }


def test_format_candidates_shows_counts():
    graph = {
        "1": {
            "neighbors": {"r1": ["2"], "r2": []},
            "features": {},
        }
    }
    gfunc = graph_funcs_module.graph_funcs(graph)
    ag = GraphAgent.__new__(GraphAgent)
    ag.gfunc = gfunc
    ag.g_evidence = {}
    ag._feature_keys_from_any = lambda x: []
    ag._format_features_line = lambda *args, **kwargs: ""
    node = Node(id="1")
    out = ag._format_candidates([node])
    assert "relations=[r1(1), r2(0)]" in out


def test_format_candidates_orders_and_counts():
    graph = {
        "1": {
            "neighbors": {"b": [], "a": ["2"], "c": ("3", "4")},
            "features": {},
        }
    }
    gfunc = graph_funcs_module.graph_funcs(graph)
    ag = GraphAgent.__new__(GraphAgent)
    ag.gfunc = gfunc
    ag.g_evidence = {}
    ag._feature_keys_from_any = lambda x: []
    ag._format_features_line = lambda *args, **kwargs: ""
    node = Node(id="1")
    out = ag._format_candidates([node])
    assert "relations=[a(1), c(2), b(0)]" in out
