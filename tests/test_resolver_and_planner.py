import types
import pytest

from tot.planner.entity_resolver import resolve_entities
from tot.planner.planner_glue import plan

class DummyRetriever:
    def search_many_score(self, token, k=3):
        return [
            (0.85, {"name": "Nicotine", "type": "Pharmacologic Class"}),
            (0.84, {"name": "Nicotine", "type": "Compound"}),
        ]

class DummyLLM:
    def invoke(self, *args, **kwargs):
        raise AssertionError("LLM should not be called")


def test_resolve_entities_tie():
    retr = DummyRetriever()
    llm = DummyLLM()
    res = resolve_entities(["Nicotine"], retr, "q", llm)
    assert res["Nicotine"] == ["Pharmacologic Class", "Compound"]


def test_plan_ambiguous(monkeypatch):
    retr = DummyRetriever()
    llm = types.SimpleNamespace()
    monkeypatch.setattr(
        "tot.planner.planner_glue.extract_keywords",
        lambda q, l, temperature=0.0: []
    )
    monkeypatch.setattr(
        "tot.planner.planner_glue.classify_keywords",
        lambda t, l, temperature=0.0: {"types": [], "entities": ["Nicotine"]}
    )
    results = plan("q", retr, llm)
    assert len(results) > 1
