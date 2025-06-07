# -*- coding: utf-8 -*-
"""Enumerate type-paths based on schema constraints"""
# ------------------------------------------------
from typing import Dict, List, Set
from collections import deque

from tot.agent.graph_funcs import type_constraints, reverse_map

# Build adjacency list once
adj: Dict[str, List[str]] = {}
for _, (src, dst) in reverse_map.items():
    adj.setdefault(src, []).append(dst)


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


if __name__ == "__main__":
    print(enumerate_type_paths(["Disease"], ["Gene"], 3))
