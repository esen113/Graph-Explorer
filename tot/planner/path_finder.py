# -*- coding: utf-8 -*-
"""Enumerate type-paths based on schema constraints"""
# ------------------------------------------------
from typing import Dict, List, Set, Tuple
from collections import deque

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

# Build adjacency list once
adj: Dict[str, List[str]] = {}
for _, (src, dst) in reverse_map.items():
    adj.setdefault(src, []).append(dst)
    adj.setdefault(dst, []).append(src)


def enumerate_type_paths(start_types: List[str],
                         end_types: List[str],
                         max_hops: int = 4) -> List[List[str]]:
    """Return all simple type-paths covering start & end sets."""
    if not start_types:
        start_types = list(adj.keys())
    goals = set(end_types or adj.keys())

    paths, queue = [], deque([[s] for s in start_types])
    while queue:
        path = queue.popleft()
        if len(path) > max_hops:
            continue
        cur = path[-1]
        if goals.intersection(path) and set(start_types) <= set(path):
            paths.append(path)
        for nxt in adj.get(cur, []):
            if nxt not in path:
                queue.append(path + [nxt])
    return paths



