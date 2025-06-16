# -*- coding: utf-8 -*-
"""Enumerate type-paths based on schema constraints"""
# ------------------------------------------------
from typing import Dict, List, Set, Tuple
from collections import deque
import itertools 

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


def enumerate_type_paths(start_types: List[str],
                         end_types: List[str],
                         max_hops: int = 10,
                         allow_same_type_hop: bool = False):
    """
    Return all simple paths that cover every type in start_types ∪ end_types,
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
    required = set(start_types) | set(end_types) or set(adj.keys())
    starts   = start_types or list(adj.keys())

    queue = deque([[s] for s in starts])
    seen_paths: Set[Tuple[str, ...]] = set()
    results: List[Dict[str, List]] = []

    while queue:
        path = queue.popleft()
        if len(path) > max_hops:
            continue

        if required.issubset(path):
            if path[0] not in required or path[-1] not in required:
                continue
            key = tuple(path)
            if key not in seen_paths:      # 去重
                seen_paths.add(key)

                # ------- 把类型序列转换成三元组 -------
                pred_lists = [sorted(edge_idx[(u, v)])
                          for u, v in zip(path, path[1:])]
                for combo in itertools.product(*pred_lists):
                  triples = []
                  for (u, v), pred in zip(zip(path, path[1:]), combo):
                    triples.append((u, pred, v))
                  results.append({'types': path, 'triples': triples})
            continue                        # 已满足要求，不再向下扩展

        for nxt in adj.get(path[-1], []):
            # 若 allow_same_type_hop=False，禁止同型跳边；
            # 否则可相邻但仍不能回到更早的节点，避免死循环
            if nxt not in path or (allow_same_type_hop and nxt == path[-1]):
                queue.append(path + [nxt])

    return results



