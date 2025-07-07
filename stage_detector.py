from typing import List, Tuple, Deque, Callable, Any
from collections import deque


def _compress_triples(triples: List[Tuple[str, str, str]]) -> List[Tuple[str, str, List[str]]]:
    """Convert a list of triples into segments with relation buckets."""
    if not triples:
        return []
    segments: List[Tuple[str, str, List[str]]] = []
    cur = (triples[0][0], triples[0][2])
    bucket = [triples[0][1]]
    for s, r, t in triples[1:]:
        if (s, t) == cur:
            bucket.append(r)
        else:
            segments.append((*cur, bucket[:5]))
            cur = (s, t)
            bucket = [r]
    segments.append((*cur, bucket[:5]))
    return segments


def build_prompt(info: dict, past_str: str) -> str:
    """Render the stage hint for the current step."""
    if info["idx"] == 0:
        # Stage 0 is just a virtual entry edge, guide the LLM to fetch the
        # first real node type right away.
        return (
            f"Completed path: {past_str}\n"
            f"You are on stage 0 (entry point)\n"
            f"Next stage: {info['nxt']}\n"
            f"Start by retrieving one '{info['nxt']}' node."
        )

    rel_line = ", ".join(info["rels"])
    return (
        f"Completed path: {past_str}\n"
        f"You are on stage {info['idx']}: {info['cur']}\n"
        f"Next stage: {info['nxt']}\n"
        f"Try ONE hop using: {rel_line}"
    )


class StageDetector:
    """Track progress along a planner path and generate hints."""

    def __init__(self, segments: List[Tuple[str, str, Any]], log_fn: Callable[[str, str], None] | None = None):
        self._log = log_fn if callable(log_fn) else (lambda phase, msg: None)
        if not segments:
            self.enabled = False
            return

        # Backward compatibility: input may be triples instead of segments
        if segments and segments and not isinstance(segments[0][2], list):
            segments = _compress_triples(segments)  # type: ignore[arg-type]

        self.segments: List[Tuple[str, str, List[str]]] = segments
        self.milestones = [segments[0][0]] + [t for _, t, _ in segments]
        self.rel_list = segments[0][2]
        self.rel = self.rel_list[0] if self.rel_list else ""
        self.enabled = True
        self._log("stage", f"init milestones={self.milestones}")

    def reset_runtime(self):
        # Stage 0 (ENT) counts as completed from the start so the
        # detector advances to stage 1 as soon as the first real node
        # type appears.
        self.idx = 0
        self.have_type: Deque[str] = deque(["ENT"], 32)

    def feed_types(self, new_types: List[str]) -> None:
        for tp in new_types:
            if tp and tp not in self.have_type:
                self.have_type.append(tp)
        old = self.idx
        while self.enabled and self.idx + 1 < len(self.milestones):
            nxt = self.milestones[self.idx + 1]
            if nxt not in self.have_type:
                break
            self.idx += 1
            if 0 <= self.idx < len(self.segments):
                self.rel_list = self.segments[self.idx][2]
                self.rel = self.rel_list[0] if self.rel_list else ""
        if self.idx != old:
            self._log("stage", f"advance {old}→{self.idx}  have={list(self.have_type)}")

    def current(self) -> dict:
        idx = max(self.idx, 0)
        if idx >= len(self.segments):
            idx = len(self.segments) - 1
        s, t, rels = self.segments[idx]
        return {"cur": s, "nxt": t, "rel": rels[0] if rels else "", "rels": rels, "idx": idx}

    def _past_path(self) -> str:
        if self.idx < 0:
            return self.segments[0][0]
        nodes = [self.segments[0][0]]
        for i in range(self.idx + 1):
            if i < len(self.segments):
                nodes.append(self.segments[i][1])
        return " ➜ ".join(nodes)

    def hint(self) -> str:
        if not self.enabled:
            return ""
        info = self.current()
        past_str = self._past_path()
        if self.idx >= len(self.segments) - 1:
            return f"Completed path: {past_str}\n[Milestone reached]\n"
        return build_prompt(info, past_str) + "\n"
