# -*- coding: utf-8 -*-
"""High level planner glue utilities — v2 (multi-path)"""
# ------------------------------------------------
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any

from .keyword_extractor import extract_keywords_llm
from .type_classifier import classify_keywords_simple, NODE_TYPES
from .entity_resolver import resolve_entities_llm
from .path_finder import enumerate_type_paths


@dataclass
class PlannerResult:
    entities: Dict[str, Any]
    type_path: List[str]
    stages: List[Tuple[str, str]]


def _only_types(values: List[Any]) -> List[str]:
    return [v[0] if isinstance(v, tuple) else v for v in values]


def plan(question: str, retriever) -> List[PlannerResult]:
    # —— 1. 预处理 —— #
    kws      = extract_keywords_llm(question)
    label    = classify_keywords_simple(kws)
    ents     = resolve_entities_llm(label.get("entities", []), retriever)
    # ---------- 收集“所有出现过的 node-type” ----------
    kw_types = [t.title() for t in label.get("types", [])]
    for tok in label.get("entities", []):
        if tok.title() in NODE_TYPES and tok.title() not in kw_types:
            kw_types.append(tok.title())
    # -----------------------------------------------

    # —— 2. 起点策略 —— #
    unique_types = list(dict.fromkeys(_only_types(list(ents.values()))))
    if len(unique_types) == 1:            # 同类型多实体 → 保留该类型作起点
        start_types = unique_types
    else:                                 # 异类型 → 不设起点
        start_types = []

    # —— 3. 路径列举 —— #
    paths = enumerate_type_paths(start_types, kw_types)
    if not paths:
        raise RuntimeError("No valid type-path found")

    # —— 4. 打包全部结果 —— #
    results: List[PlannerResult] = []
    for p in paths:
        # enumerate_type_paths() 返回字典 or 纯列表，两种都兼容
        type_seq = p["types"] if isinstance(p, dict) else p
        results.append(
            PlannerResult(
                entities=ents,
                type_path=type_seq,
                stages=list(zip(type_seq[:-1], type_seq[1:])),
            )
        )
    return results


if __name__ == "__main__":
    class DummyRetriever:
        def find_node_by_name(self, name):
            class N:
                def __init__(self, t):
                    self.type = t
            return N("Gene")               # 所有实体都是 Gene

    for r in plan("TP53, KRAS 相关通路", DummyRetriever()):
        print(r.type_path)
