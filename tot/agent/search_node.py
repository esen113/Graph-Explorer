from typing import List, Any, Dict

class SearchNode:
    __slots__ = (
        "state",
        "delta",
        "scratchpad",
        "finished",
        "answer",
        "depth",
        "parent",
        "children",
        "last_action",
        "failed",
    )

    def __init__(self, state: Dict[str, Any], delta: str, depth: int,
                 parent: "SearchNode" = None, *, backbone_log: str = ""):
        self.state = state
        self.delta = delta
        # 主干只保存一次；分支只串自己的增量链
        if parent and parent.scratchpad:
            self.scratchpad = parent.scratchpad + "\n" + delta
        else:
            self.scratchpad = backbone_log + delta
        self.finished = False
        self.answer = None
        self.depth = depth
        self.parent = parent
        self.children: List["SearchNode"] = []
        self.last_action = None
        self.failed = False
