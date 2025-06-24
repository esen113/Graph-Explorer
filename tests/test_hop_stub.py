import importlib.util
from pathlib import Path
import types
import sys
import pytest

# Load graph_funcs directly without triggering package-level data download
spec = importlib.util.spec_from_file_location(
    "graph_funcs", Path(__file__).resolve().parent.parent / "tot" / "agent" / "graph_funcs.py"
)
graph_funcs_module = importlib.util.module_from_spec(spec)
# Provide dummy modules to satisfy optional imports inside graph_funcs
for name in ["networkx", "numpy", "pandas"]:
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)
spec.loader.exec_module(graph_funcs_module)

# Simple hop stub replicating auto-reverse logic

def hop_stub(gfunc, nid, rel, *, k=1, reverse=False, undirected_relations=None, auto_reverse_enabled=True):
    cur = {nid}
    for _ in range(k):
        if not cur:
            break
        if reverse:
            nxt = gfunc.hop_once_reverse(cur, rel)
        else:
            nxt = gfunc.hop_once(cur, rel)
        if not nxt:
            cur = set()
            break
        cur = nxt
    results = list(cur)
    tried_auto_reverse = False
    auto_reverse_fail = False
    if auto_reverse_enabled and not results and undirected_relations and rel in undirected_relations:
        cur = {nid}
        for _ in range(k):
            if not cur:
                break
            if not reverse:
                nxt = gfunc.hop_once_reverse(cur, rel)
            else:
                nxt = gfunc.hop_once(cur, rel)
            if not nxt:
                cur = set()
                break
            cur = nxt
        results = list(cur)
        tried_auto_reverse = True
        if not results:
            auto_reverse_fail = True
    if tried_auto_reverse and auto_reverse_fail:
        mark = " (auto-reverse-fail)"
    elif tried_auto_reverse:
        mark = " (auto-reverse)"
    else:
        mark = ""
    detail = f"\u2714 from {nid} \u2192 {results or '\u2205'}" + mark
    return results, detail


def build_graph():
    graph = {
        "D1": {"neighbors": {"Disease-presents-Symptom": ["S1"]},
                "features": {"name": "disease1", "node_type": "Disease"}},
        "S1": {"neighbors": {},
                "features": {"name": "symptom1", "node_type": "Symptom"}},
        "G1": {"neighbors": {},
                "features": {"name": "gene1", "node_type": "Gene"}},
        "P1": {"neighbors": {},
                "features": {"name": "pathway1", "node_type": "Pathway"}},
    }
    return graph_funcs_module.graph_funcs(graph)

ALL_REL = {
    "Disease-presents-Symptom",
    "Gene-participates-Pathway",
}


def test_forward_success():
    gfunc = build_graph()
    res, detail = hop_stub(gfunc, "D1", "Disease-presents-Symptom", undirected_relations=ALL_REL)
    assert set(res) == {"S1"}
    assert "(auto-reverse)" not in detail
    assert "(auto-reverse-fail)" not in detail


def test_auto_reverse_success():
    gfunc = build_graph()
    res, detail = hop_stub(gfunc, "S1", "Disease-presents-Symptom", undirected_relations=ALL_REL)
    assert set(res) == {"D1"}
    assert "(auto-reverse)" in detail
    assert "(auto-reverse-fail)" not in detail


def test_auto_reverse_fail():
    gfunc = build_graph()
    res, detail = hop_stub(gfunc, "P1", "Gene-participates-Pathway", undirected_relations=ALL_REL)
    assert set(res) == set()
    assert "(auto-reverse-fail)" in detail


def test_hop_k_no_neighbor_returns_empty():
    gfunc = build_graph()
    # G1 has no outgoing Gene-participates-Pathway edges
    results = gfunc.hop_k(["G1"], "Gene-participates-Pathway")
    assert results == set()
