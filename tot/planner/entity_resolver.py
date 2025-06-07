# -*- coding: utf-8 -*-
"""Map entity strings to real node types via existing retriever"""
# ------------------------------------------------------------
from typing import Dict, List, Any


def resolve_entities(entity_tokens: List[str], retriever) -> Dict[str, Any]:
    """Return {'EntityName': 'NodeType' or (NodeType, embedding), ...}. Warn if missing."""
    entities = {}
    for name in entity_tokens:
        node = retriever.find_node_by_name(name)
        if node:
            if hasattr(node, "embedding"):
                entities[name] = (node.type, node.embedding)
            else:
                entities[name] = node.type
        else:
            print(f"[WARN] entity not found in KG: {name}")
    return entities


if __name__ == "__main__":
    class DummyNode:
        def __init__(self, name):
            self.type = "Gene"
            self.embedding = [0.1, 0.2]

    class DummyRetriever:
        def find_node_by_name(self, n):
            if n == "TP53":
                return DummyNode(n)
            return None

    print(resolve_entities(["TP53", "XYZ"], DummyRetriever()))
