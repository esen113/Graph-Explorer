from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Any
from enum import Enum, auto
import json

class NodeType(Enum):
    ENTITY = auto()
    VALUE = auto()

@dataclass(slots=True)
class Node:
    id: str
    node_type: NodeType | str
    relations: List[str]
    features: List[str]

    def to_json(self) -> str:
        return json.dumps({
            "id": self.id,
            "type": (self.node_type.name if isinstance(self.node_type, NodeType) else self.node_type),
            "relations": self.relations,
            "features": self.features
        })

class SearchNode:
    __slots__ = (
        "state", "delta", "scratchpad",
        "finished", "answer", "depth",
        "parent", "children", "last_action", "failed"
    )

    def __init__(
        self,
        state: Dict[str, Any],
        delta: str,
        depth: int,
        parent: "SearchNode" | None = None
    ):
        self.state = state
        self.delta = delta
        self.scratchpad = delta if not parent else parent.scratchpad + "\n" + delta
        self.finished = False
        self.answer = None
        self.depth = depth
        self.parent = parent
        self.children: List["SearchNode"] = []
        self.last_action = None
        self.failed = False

    def clone_with(self, **kw) -> "SearchNode":
        data = {slot: getattr(self, slot) for slot in self.__slots__}
        data.update(kw)
        new = SearchNode(
            state=data["state"],
            delta=data["delta"],
            depth=data["depth"],
            parent=data["parent"],
        )
        new.scratchpad = data["scratchpad"]
        new.finished = data["finished"]
        new.answer = data["answer"]
        new.children = data["children"]
        new.last_action = data["last_action"]
        new.failed = data["failed"]
        return new
