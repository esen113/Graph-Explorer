# -*- coding: utf-8 -*-
"""Enumerate type-paths based on schema constraints"""
# ------------------------------------------------
from typing import Dict, List, Set, Tuple, Literal
from collections import deque
import itertools
import logging

logger = logging.getLogger("tot.planner")

# Reverse map and adjacency information are populated from dataset config
reverse_map: Dict[str, Tuple[str, str]] = {}
edge_idx: Dict[Tuple[str, str], List[str]] = {}
adj: Dict[str, Set[str]] = {}


def set_reverse_map(rmap: Dict[str, Tuple[str, str]]):
    """Configure global reverse_map and derived indices."""
    global reverse_map, edge_idx, adj
    reverse_map = dict(rmap)
    edge_idx = {}
    for predicate, (src, dst) in reverse_map.items():
        edge_idx.setdefault((src, dst), []).append(predicate)
        edge_idx.setdefault((dst, src), []).append(predicate)
    adj = {}
    for _, (src, dst) in reverse_map.items():
        adj.setdefault(src, set()).add(dst)
        adj.setdefault(dst, set()).add(src)


# Default to biomedical dataset for backwards compatibility in tests
try:  # pragma: no cover
    from tot.data.biomedical.graph_config import REVERSE_MAP as _DEFAULT_REVERSE_MAP

    set_reverse_map(_DEFAULT_REVERSE_MAP)
except Exception:  # pragma: no cover
    set_reverse_map({})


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
    entity_anchor: Set[str] | None = None,
):
    """
    Return all simple paths that cover every type in ``kw_types`` (and
    ``start_types``), together with the edge predicates. Paths whose
    first and last types are not from this set are discarded. When
    ``allow_same_type_hop`` is ``True``, consecutive nodes of the same type
    are allowed. The ``match_policy`` controls how keyword types are matched
    along the path.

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
    from collections import Counter
    kw_need = Counter(kw_types)
    keyword_types = set(kw_need)
    entity_anchor = entity_anchor or set(start_types)
    required = set(start_types) | keyword_types or set(adj.keys())
    starts = start_types or list(adj.keys())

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
        queue = deque([([s], Counter([s]) & kw_need) for s in start_candidates])
        while queue:
            path, cnt = queue.popleft()
            cur = path[-1]
            if len(path) > max_hops:
                continue
            if all(cnt[t] >= kw_need[t] for t in kw_need) and cur in keyword_types:
                _record(path)
                continue
            for nxt in adj.get(cur, []):
                if (nxt != cur or allow_same_type_hop) and cnt[nxt] < kw_need[nxt]:
                    new_cnt = cnt.copy()
                    new_cnt[nxt] += 1
                    queue.append((path + [nxt], new_cnt))
    elif match_policy == "anchor_first_unordered":
        start_candidates = start_types or list(entity_anchor or adj.keys())
        queue = deque([([s], Counter([s]) & kw_need) for s in start_candidates])
        while queue:
            path, cnt = queue.popleft()
            cur = path[-1]
            if len(path) > max_hops:
                continue
            if all(cnt[t] >= kw_need[t] for t in kw_need):
                _record(path)
                continue
            for nxt in adj.get(cur, []):
                if (nxt != cur or allow_same_type_hop) and cnt[nxt] < kw_need[nxt]:
                    new_cnt = cnt.copy()
                    new_cnt[nxt] += 1
                    queue.append((path + [nxt], new_cnt))
    else:  # ordered_subseq ——> 改成“seen-set 无序覆盖”
        # 初始化：每条候选起点 path 记录一个计数器
        queue = deque([([s], Counter([s]) & kw_need) for s in starts])
        while queue:
            path, cnt = queue.popleft()
            cur = path[-1]

            # hop 限制：跳数不能超过关键词总数
            if len(path) > max_hops:
                continue

            # 成功条件：cnt 已覆盖全部关键词类型
            if all(cnt[t] >= kw_need[t] for t in kw_need):
                _record(path)
                continue

            # 拓展下一跳
            for nxt in adj.get(cur, []):
                if (nxt != cur or allow_same_type_hop) and cnt[nxt] < kw_need[nxt]:
                    new_cnt = cnt.copy()
                    new_cnt[nxt] += 1
                    queue.append((path + [nxt], new_cnt))

    return results



