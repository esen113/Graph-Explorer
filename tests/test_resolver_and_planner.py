import types
import pytest

from tot.planner.entity_resolver import resolve_entities

class DummyRetriever:
    def search_many_score(self, token, k=3):
        return [
            (0.85, {"id": "PC1", "name": "Nicotine", "type": "Pharmacologic Class"}),
            (0.84, {"id": "C1", "name": "Nicotine", "type": "Compound"}),
        ]

class DummyLLM:
    def invoke(self, *args, **kwargs):
        raise AssertionError("LLM should not be called")


def test_resolve_entities_tie():
    retr = DummyRetriever()
    res = resolve_entities(["Nicotine"], retr, "q")
    assert res["Nicotine"] == ["Pharmacologic Class", "Compound"]
    assert res.by_type["Nicotine"]["Compound"][0]["id"] == "C1"


