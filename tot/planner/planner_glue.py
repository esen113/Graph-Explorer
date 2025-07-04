# -*- coding: utf-8 -*-
"""High level planner glue utilities — v2 (multi-path)"""
# ------------------------------------------------
from dataclasses import dataclass, field
from typing import Any, List, Tuple
from collections import Counter
import logging

logger = logging.getLogger("tot.planner")

from .entity_resolver import resolve_entities
from .keyword_extractor import extract_keywords
from .path_finder import enumerate_type_paths, reverse_map
from .type_classifier import NODE_TYPES, classify_keywords


@dataclass
class PlannerResult:
    triples: List[Tuple[str, str, str]]
    entity_bind: dict[str, List[str]] = field(default_factory=dict)
    kw_types: List[str] = field(default_factory=list)


def plan(
    question: str,
    retriever,
    llm,
    *,
    temperature: float = 0.0,
    return_entities: bool = False,
) -> List[PlannerResult] | tuple[List[PlannerResult], dict]:
    # —— 1. 预处理 —— #
    kws   = extract_keywords(question, llm, temperature=temperature)
    if isinstance(kws, dict):
        kw_tokens = kws.get("biomedical_keywords", [])
    else:
        kw_tokens = kws
        kws = {"biomedical_keywords": kw_tokens}
    label = classify_keywords(kw_tokens, llm, temperature=temperature)
    ents  = resolve_entities(
        entity_tokens=label.get("entities", []),
        retriever=retriever,
        question=question,
        llm=llm,
        temperature=temperature,
        top_k=3,
    )

    fixed_types: List[str] = []
    ambiguous: List[List[str]] = []
    for tlist in ents.values():
        if len(tlist) == 1:          # 唯一类型 ⇒ 取下标 0
            fixed_types.append(tlist[0])
        else:                        # 多类型保持原 list
            ambiguous.append(tlist)

    concept_types = [t.title() for t in label.get("types", [])]
    import itertools
    paths_all: List[dict] = []

    for combo in itertools.product(*ambiguous or [[]]):
        kw_types = concept_types + fixed_types + list(combo)

        distinct_types = list(dict.fromkeys(kw_types))

        # 判断“同型双关键词”是否放行同型 hop
        duplicate_types = {t for t, c in Counter(kw_types).items() if c >= 2}
        self_edge_types = {
            src for edge, (src, dst) in reverse_map.items() if src == dst
        }
        allow_same_type_hop = bool(duplicate_types & self_edge_types)

        # —— 2. 决定 start_types & 匹配模式 —— #
        entity_types_combo = fixed_types + list(combo)
        if len(entity_types_combo) == 1:
            start_types = entity_types_combo
            match_policy = "ordered_subseq"
        else:
            start_types = []
            match_policy = "cover_all_unordered"

        # —— 3. 路径列举 —— #
        distinct_cnt = len(distinct_types)
        dup_cnt      = len(kw_types) - distinct_cnt
        EXTRA_CAP    = 1
        hop_cap      = distinct_cnt + min(dup_cnt, EXTRA_CAP)
        logger.debug(
            "[planner] kw_types=%s  start_types=%s  hop_cap=%d",
            kw_types,
            start_types,
            hop_cap,
        )
        paths = enumerate_type_paths(
            start_types=start_types,
            kw_types=kw_types,
            max_hops=hop_cap,
            allow_same_type_hop=allow_same_type_hop,
            match_policy=match_policy,
            keyword_types=set(kw_types),
            entity_anchor=set(entity_types_combo),
        )
        paths_all.extend(paths)
    if not paths_all:
        raise RuntimeError("No valid type-path found")

    # —— 4. 打包全部结果 —— #
    # ① 生成 type → 多个实体名 的映射
    bind: dict[str, List[str]] = {}
    for name, tlist in ents.items():
        for t in tlist:
            lst = bind.setdefault(t, [])
            if name not in lst:
                lst.append(name)

    # ② 把 triples 和 entity_bind 一起写入结果
    results: List[PlannerResult] = []
    for p in paths_all:
        results.append(
            PlannerResult(
                triples=p["triples"],
                entity_bind=bind,
                kw_types=kw_types,
            )
        )
    return (results, ents) if return_entities else results


