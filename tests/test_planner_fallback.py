import os
import types
import pytest

os.environ["TOT_SKIP_DOWNLOAD"] = "1"
import sys

if "inflect" not in sys.modules:
    mod = types.ModuleType("inflect")
    mod.engine = lambda: types.SimpleNamespace(singular_noun=lambda x: None)
    sys.modules["inflect"] = mod
import tot.agent.GraphAgent as GA


def test_entity_hint_preserved(monkeypatch):
    def fake_pick(
        question, retriever, llm=None, temperature=0.0, return_entities=False
    ):
        return None, {"foo": "Gene"}

    monkeypatch.setattr(GA, "pick_best_path", fake_pick)
    monkeypatch.setattr(
        "tot.planner.keyword_extractor.extract_keywords",
        lambda q, l, temperature=0.0, max_retry=3: [],
    )
    monkeypatch.setattr(
        "tot.planner.type_classifier.classify_keywords",
        lambda t: {"types": [], "entities": []},
    )
    monkeypatch.setattr(
        "tot.planner.entity_resolver.resolve_entities", lambda e, r, q, top_k=3: {}
    )

    agent = GA.GraphAgent.__new__(GA.GraphAgent)
    agent.use_planner_hint = True
    agent.no_fallback_resolve = False
    agent.union_window = 3
    agent.retriever = None
    agent.llm = types.SimpleNamespace()
    agent.temperature = 0.0
    agent.root_state_tpl = {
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
    agent.allowed_relations = set()
    agent.reverse_map = {}
    agent.type_constraints = {}
    agent.undirected_relations = set()
    GA.GraphAgent._init_state(agent)
    agent.max_steps = 0

    agent.run("q", "a")
    assert agent.entity_hint == {"foo": "Gene"}
