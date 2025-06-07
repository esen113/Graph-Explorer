# -*- coding: utf-8 -*-
"""High level planner glue utilities"""
# ------------------------------------------------
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any

from .keyword_extractor import extract_keywords_llm
from .type_classifier import classify_keywords_simple
from .entity_resolver import resolve_entities
from .path_finder import enumerate_type_paths


@dataclass
class PlannerResult:
    entities: Dict[str, Any]
    type_path: List[str]
    stages: List[Tuple[str, str]]


def _only_types(values: List[Any]) -> List[str]:
    out = []
    for v in values:
        if isinstance(v, tuple):
            out.append(v[0])
        else:
            out.append(v)
    return out


def plan(question: str, retriever) -> PlannerResult:
    kws = extract_keywords_llm(question)
    label = classify_keywords_simple(kws)
    ents = resolve_entities(label.get("entities", []), retriever)

    types_kw = [t.title() for t in label.get("types", [])]

    start_types = list(dict.fromkeys(_only_types(list(ents.values()))))
    paths = enumerate_type_paths(start_types, types_kw)
    if not paths:
        raise RuntimeError("No valid type-path found")
    best = min(paths, key=len)

    return PlannerResult(
        entities=ents,
        type_path=best,
        stages=list(zip(best[:-1], best[1:])),
    )


if __name__ == "__main__":
    class DummyRetriever:
        def find_node_by_name(self, name):
            class N:
                def __init__(self, t):
                    self.type = t
            if name == "TP53":
                return N("Gene")
            return None

    print(plan("TP53 gene pathway", DummyRetriever()))
