from typing import List, Any, Dict


class SearchNode:
    __slots__ = (
        "state",
        "delta",
        "step_no",
        "finished",
        "answer",
        "depth",
        "parent",
        "children",
        "last_action",
        "failed",
        "backbone_log",
    )

    def __init__(
        self,
        state: Dict[str, Any],
        delta: str,
        depth: int,
        parent: "SearchNode" = None,
        *,
        backbone_log: str = "",
        step_no: int = None,
    ):
        self.state = state
        self.delta = delta
        self.step_no = step_no
        self.finished = False
        self.answer = None
        self.depth = depth
        self.parent = parent
        self.children: List["SearchNode"] = []
        self.last_action = None
        self.failed = False
        self.backbone_log = backbone_log

    @property
    def scratchpad(self) -> str:
        base = (self.parent.scratchpad if self.parent else self.backbone_log) or ""
        if not self.delta:
            return base
        sep = "" if not base or base.endswith("\n") else "\n"
        return base + sep + self.delta
