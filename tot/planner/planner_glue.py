# -*- coding: utf-8 -*-
"""High level planner glue utilities — v2 (multi-path)"""
# ------------------------------------------------
from dataclasses import dataclass, field
from typing import Any, List, Tuple

from .entity_resolver import resolve_entities_llm
from .keyword_extractor import extract_keywords_llm
from .path_finder import enumerate_type_paths, reverse_map
from .type_classifier import NODE_TYPES, classify_keywords_simple


@dataclass
class PlannerResult:
    triples: List[Tuple[str, str, str]]
    entity_bind: dict[str, List[str]] = field(default_factory=dict)


def _only_types(values: List[Any]) -> List[str]:
    return [v[0] if isinstance(v, tuple) else v for v in values]


def _extend_unique(seq: List[str], items: List[str]) -> None:
    """Append items to ``seq`` in order if not already present."""
    for t in items:
        if t not in seq:
            seq.append(t)


def plan(
    question: str, retriever, return_entities: bool = False
) -> List[PlannerResult] | tuple[List[PlannerResult], dict]:
    # —— 1. 预处理 —— #
    kws   = extract_keywords_llm(question)
    label = classify_keywords_simple(kws)
    ents  = resolve_entities_llm(
        entity_tokens=label.get("entities", []),
        retriever=retriever,
        question=question,
        top_k=3,
    )

    entity_types  = list(dict.fromkeys(_only_types(ents.values())))
    concept_types = [t.title() for t in label.get("types", [])]
    kw_types = list(dict.fromkeys(concept_types + entity_types))

    # 判断“同型双关键词”是否放行同型 hop
    only_two_keywords = len(kws) == 2
    same_node_type = len(set(entity_types or kw_types)) == 1
    t = (entity_types or kw_types)[0] if (entity_types or kw_types) else None
    self_edge_exists = any(
        edge for edge, (src, dst) in reverse_map.items() if src == dst == t
    )
    allow_same_type_hop = only_two_keywords and same_node_type and self_edge_exists

    # —— 2. 决定 start_types & 匹配模式 —— #
    if len(entity_types) == 1:
        start_types = entity_types
        match_policy = "ordered_subseq"
    else:
        start_types = []
        match_policy = "cover_all_unordered"

    # —— 3. 路径列举 —— #
    hop_cap = len(kws)
    paths = enumerate_type_paths(
        start_types=start_types,
        kw_types=kw_types,
        max_hops=hop_cap,
        allow_same_type_hop=allow_same_type_hop,
        match_policy=match_policy,
        keyword_types=set(kw_types),
        entity_anchor=set(entity_types),
    )
    if not paths:
        raise RuntimeError("No valid type-path found")

    # —— 4. 打包全部结果 —— #
    # ① 生成 type → 多个实体名 的映射
    bind: dict[str, List[str]] = {}
    for name, typ in ents.items():  # ents 如 {'cranial nerve II':'Anatomy', ...}
        bind.setdefault(typ, []).append(name)

    # ② 把 triples 和 entity_bind 一起写入结果
    results: List[PlannerResult] = []
    for p in paths:
        results.append(PlannerResult(triples=p["triples"], entity_bind=bind))
    return (results, ents) if return_entities else results


if __name__ == "__main__":

    class DummyRetriever:
        def find_node_by_name(self, name):
            class N:
                def __init__(self, t):
                    self.type = t

            return N("Gene")  # 所有实体都是 Gene

    plans = plan("TP53, KRAS 相关通路", DummyRetriever())

    def show(ntype: str, bind: dict[str, List[str]]):
        names = bind.get(ntype, [])
        return f"{ntype}({'|'.join(names)})" if names else ntype

    for pr in plans:
        for s, r, t in pr.triples:
            print(show(s, pr.entity_bind), r, show(t, pr.entity_bind))
