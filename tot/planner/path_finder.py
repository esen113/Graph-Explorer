# -*- coding: utf-8 -*-
"""Enumerate type-paths based on schema constraints"""
# ------------------------------------------------
from typing import Dict, List, Set, Tuple, Literal
from collections import deque
import itertools
import logging

logger = logging.getLogger("tot.planner")

type_constraints: Dict[str, Set[str]] = {
    "Anatomy": {
        "Anatomy-downregulates-Gene",
        "Anatomy-expresses-Gene",
        "Anatomy-upregulates-Gene",
    },
    "Compound": {
        "Compound-binds-Gene",
        "Compound-causes-Side Effect",
        "Compound-downregulates-Gene",
        "Compound-palliates-Disease",
        "Compound-resembles-Compound",
        "Compound-treats-Disease",
        "Compound-upregulates-Gene",
    },
    "Disease": {
        "Disease-associates-Gene",
        "Disease-downregulates-Gene",
        "Disease-localizes-Anatomy",
        "Disease-presents-Symptom",
        "Disease-resembles-Disease",
        "Disease-upregulates-Gene",
    },
    "Gene": {
        "Gene-covaries-Gene",
        "Gene-interacts-Gene",
        "Gene-participates-Biological Process",
        "Gene-participates-Cellular Component",
        "Gene-participates-Molecular Function",
        "Gene-participates-Pathway",
        "Gene-regulates-Gene",
    },
    "Pharmacologic Class": {
        "Pharmacologic Class-includes-Compound",
    },
}

reverse_map: Dict[str, Tuple[str, str]] = {
    # Anatomy →
    "Anatomy-downregulates-Gene": ("Anatomy", "Gene"),
    "Anatomy-expresses-Gene":     ("Anatomy", "Gene"),
    "Anatomy-upregulates-Gene":   ("Anatomy", "Gene"),
    # Compound →
    "Compound-binds-Gene":         ("Compound", "Gene"),
    "Compound-causes-Side Effect": ("Compound", "Side Effect"),
    "Compound-downregulates-Gene": ("Compound", "Gene"),
    "Compound-palliates-Disease":  ("Compound", "Disease"),
    "Compound-resembles-Compound": ("Compound", "Compound"),
    "Compound-treats-Disease":     ("Compound", "Disease"),
    "Compound-upregulates-Gene":   ("Compound", "Gene"),
    # Disease →
    "Disease-associates-Gene":    ("Disease", "Gene"),
    "Disease-downregulates-Gene": ("Disease", "Gene"),
    "Disease-localizes-Anatomy":  ("Disease", "Anatomy"),
    "Disease-presents-Symptom":   ("Disease", "Symptom"),
    "Disease-resembles-Disease":  ("Disease", "Disease"),
    "Disease-upregulates-Gene":   ("Disease", "Gene"),
    # Gene →
    "Gene-covaries-Gene":                     ("Gene", "Gene"),
    "Gene-interacts-Gene":                   ("Gene", "Gene"),
    "Gene-participates-Biological Process":  ("Gene", "Biological Process"),
    "Gene-participates-Cellular Component":  ("Gene", "Cellular Component"),
    "Gene-participates-Molecular Function":  ("Gene", "Molecular Function"),
    "Gene-participates-Pathway":             ("Gene", "Pathway"),
    "Gene-regulates-Gene":                   ("Gene", "Gene"),
    # Pharmacologic Class →
    "Pharmacologic Class-includes-Compound": ("Pharmacologic Class", "Compound"),
}

edge_idx: Dict[Tuple[str, str], Set[str]] = {}
for predicate, (src, dst) in reverse_map.items():
    edge_idx.setdefault((src, dst), []).append(predicate)
    edge_idx.setdefault((dst, src), []).append(predicate)
# Build adjacency list once

adj: Dict[str, Set[str]] = {}
for _, (src, dst) in reverse_map.items():
    adj.setdefault(src, set()).add(dst)
    adj.setdefault(dst, set()).add(src)


def enumerate_type_paths(
    start_types: List[str],
    kw_types: List[str],
    max_hops: int = 10,
    allow_same_type_hop: bool = False,
    *,
    match_policy: Literal[
        "ordered_subseq",
        "cover_all_unordered",
        "anchor_first_unordered",
    ] = "ordered_subseq",
    keyword_types: Set[str] | None = None,
    entity_anchor: Set[str] | None = None,
):
    """
    Return all simple paths that cover every type in ``kw_types`` (and
    ``start_types``), together with the edge predicates. Paths whose
    first and last types are not from this set are discarded. When
    ``allow_same_type_hop`` is ``True``, consecutive nodes of the same type
    are allowed. The ``match_policy`` controls how keyword types are matched
    along the path.
    together with the edge predicates. Paths whose first and last types are not
    from this set are discarded. When ``allow_same_type_hop`` is ``True``,
    consecutive nodes of the same type are allowed.

    输出示例:
    {
        'types':   ['Symptom','Disease','Gene','Cellular Component'],
        'triples': [
            ('Symptom', 'Disease-presents-Symptom', 'Disease'),
            ('Disease', 'Disease-upregulates-Gene', 'Gene'),
            ('Gene',    'Gene-participates-Cellular Component', 'Cellular Component')
        ]
    }
    """
    # 必须覆盖的类型
    keyword_types = keyword_types or set(kw_types)
    entity_anchor = entity_anchor or set(start_types)
    required = set(start_types) | keyword_types or set(adj.keys())
    starts   = start_types or list(adj.keys())

    results: List[Dict[str, List]] = []
    seen_paths: Set[Tuple[str, ...]] = set()

    def _record(path: List[str]):
        key = tuple(path)
        if key in seen_paths:
            return
        seen_paths.add(key)
        pred_lists = [sorted(edge_idx[(u, v)]) for u, v in zip(path, path[1:])]
        for combo in itertools.product(*pred_lists):
            triples = []
            for (u, v), pred in zip(zip(path, path[1:]), combo):
                triples.append((u, pred, v))
            results.append({"types": path, "triples": triples})

    if match_policy == "cover_all_unordered":
        start_candidates = start_types or list(entity_anchor or adj.keys())
        queue = deque(
            [([s], {s} if s in keyword_types else set()) for s in start_candidates]
        )
        while queue:
            path, seen = queue.popleft()
            cur = path[-1]
            if len(path) > max_hops:
                continue
            if seen.issuperset(keyword_types) and cur in keyword_types:
                _record(path)
                continue
            for nxt in adj.get(cur, []):
                if nxt not in path or (allow_same_type_hop and nxt == cur):
                    new_seen = set(seen)
                    if nxt in keyword_types:
                        new_seen.add(nxt)
                    queue.append((path + [nxt], new_seen))
    elif match_policy == "anchor_first_unordered":
        start_candidates = start_types or list(entity_anchor or adj.keys())
        queue = deque(
            [([s], {s} if s in keyword_types else set()) for s in start_candidates]
        )
        while queue:
            path, seen = queue.popleft()
            cur = path[-1]
            if len(path) > max_hops:
                continue
            if seen.issuperset(keyword_types):
                _record(path)
                continue
            for nxt in adj.get(cur, []):
                if nxt not in path or (allow_same_type_hop and nxt == cur):
                    new_seen = set(seen)
                    if nxt in keyword_types:
                        new_seen.add(nxt)
                    queue.append((path + [nxt], new_seen))
    else:  # ordered_subseq ——> 改成“seen-set 无序覆盖”
        # 初始化：每条候选起点 path 记录一个 seen 集合
        queue = deque([([s], {s} & keyword_types) for s in starts])
        while queue:
            path, seen = queue.popleft()
            cur = path[-1]

            # hop 限制：跳数不能超过关键词总数
            if len(path) > max_hops:
                continue

            # 成功条件：seen 已覆盖全部关键词类型
            if seen.issuperset(keyword_types):
                _record(path)
                continue

            # 拓展下一跳
            for nxt in adj.get(cur, []):
                if nxt not in path or (allow_same_type_hop and nxt == cur):
                    new_seen = seen | ({nxt} if nxt in keyword_types else set())
                    queue.append((path + [nxt], new_seen))

    return results



