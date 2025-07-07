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
    """Container for a single reasoning path."""

    # ``triples`` keeps only the first relation for backward compatibility.
    triples: List[Tuple[str, str, str]]
    # ``segments`` compresses consecutive hops between the same pair of node
    # types and keeps all candidate relations for that pair.
    segments: List[Tuple[str, str, List[str]]] = field(default_factory=list)
    # ``pairs`` stores only the source/target type pairs for LLM voting.
    pairs: List[Tuple[str, str]] = field(default_factory=list)

    entity_bind: dict[str, List[str]] = field(default_factory=dict)
    kw_types: List[str] = field(default_factory=list)


def _compress_backbone(triples: List[Tuple[str, str, str]]):
    """Group consecutive triples with the same source/target types."""

    if not triples:
        return [], []

    segments: List[Tuple[str, str, List[str]]] = []
    pairs: List[Tuple[str, str]] = []

    cur = (triples[0][0], triples[0][2])
    bucket = [triples[0][1]]
    for s, r, t in triples[1:]:
        if (s, t) == cur:
            bucket.append(r)
        else:
            segments.append((*cur, bucket[:5]))
            pairs.append(cur)
            cur = (s, t)
            bucket = [r]

    segments.append((*cur, bucket[:5]))
    pairs.append(cur)

    return segments, pairs


def plan(
    question: str,
    retriever,
    llm,
    *,
    temperature: float = 0.0,
    return_entities: bool = False,
) -> List[PlannerResult] | tuple[List[PlannerResult], dict]:
    # —— 1. 预处理 —— #
    kws   = extract_keywords(question, llm, temperature=temperature, max_retry=3)
    if isinstance(kws, dict):
        kw_tokens = kws.get("biomedical_keywords", [])
    else:
        kw_tokens = kws
        kws = {"biomedical_keywords": kw_tokens}
    label = classify_keywords(kw_tokens)
    ents  = resolve_entities(
        entity_tokens=label.get("entities", []),
        retriever=retriever,
        question=question,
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

    if ambiguous:
        combo_iter = itertools.product(*ambiguous)
    else:
        combo_iter = [()]

    for combo in combo_iter:
        # —— 2. 决定 start_types & 匹配模式 —— #
        entity_types_combo = fixed_types + list(combo)
        if len(entity_types_combo) == 1:                    # 单锚点
            anchor       = entity_types_combo[0]
            start_types  = [anchor]                          # 起点 = 锚点
            match_policy = "anchor_first_unordered"          # 新策略
            kw_types     = (
                concept_types + [anchor]
                if anchor not in concept_types
                else concept_types
            )
        else:                                               # 多锚点
            start_types  = []
            match_policy = "cover_all_unordered"
            kw_types     = concept_types + entity_types_combo

        distinct_types = list(dict.fromkeys(kw_types))

        # 判断“同型双关键词”是否放行同型 hop
        duplicate_types = {t for t, c in Counter(kw_types).items() if c >= 2}
        self_edge_types = {
            src for edge, (src, dst) in reverse_map.items() if src == dst
        }
        allow_same_type_hop = bool(duplicate_types & self_edge_types)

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

    # ② 把 triples 压缩成 segments & pairs，同时保留首选关系以向后兼容
    results: List[PlannerResult] = []
    for p in paths_all:
        segments, pairs = _compress_backbone(p["triples"])
        triples_show = [
            (s, seg_rels[0], t) for s, t, seg_rels in segments
        ]
        results.append(
            PlannerResult(
                triples=triples_show,
                segments=segments,
                pairs=pairs,
                entity_bind=bind,
                kw_types=kw_types,
            )
        )
    return (results, ents) if return_entities else results


