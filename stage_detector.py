from typing import List, Tuple, Deque, Callable
from collections import deque


class StageDetector:
    """根据 planner 路线实时判断所处阶段，并生成下一步提示"""

    def __init__(self, triples: List[Tuple[str, str, str]], log_fn: Callable[[str, str], None] | None = None):
        self._log = log_fn if callable(log_fn) else (lambda phase, msg: None)
        # 若 planner 没返回路线就直接 disable
        if not triples:  # ① 空路径
            self.enabled = False
            return

        mts, edges = [], []
        for s, r, t in triples:
            if not mts:
                mts.append(s)
            if t != mts[-1]:
                mts.append(t)
                edges.append((r, False))
        self.milestones = mts
        self.edges = edges
        self.enabled = True
        self._log("stage", f"init milestones={self.milestones}")

    def reset_runtime(self):
        # -1 表示尚未命中任何里程碑
        self.cur_idx: int = -1
        self.have_type: Deque[str] = deque([], 32)

    def feed_types(self, new_types: List[str]) -> None:
        """把 Observation 中出现的 node_type 刷进窗口，并尝试推进阶段"""
        for tp in new_types:
            if tp and tp not in self.have_type:
                self.have_type.append(tp)
        old = self.cur_idx
        while self.enabled and self.cur_idx + 1 < len(self.milestones):
            nxt = self.milestones[self.cur_idx + 1]
            if nxt not in self.have_type:
                break
            self.cur_idx += 1
        if self.cur_idx != old:
            self._log(
                "stage",
                f"advance {old}→{self.cur_idx}  have={list(self.have_type)}",
            )

    def hint(self) -> str:
        """返回给 prompt 的提示文本；若 disabled 则空串"""
        if not self.enabled:
            return ""

        if len(self.milestones) == 1:  # ② 单跳
            if self.cur_idx == -1:
                return (
                    "you are in Stage 0 (entity)\n"
                    f"Next milestone: {self.milestones[0]}\n"
                    f"Suggested: retrieve {self.milestones[0]}\n"
                )
            return (
                f"you are in Stage 0 ({self.milestones[0]})\n"
                "[Milestone reached]\n"
            )

        if self.cur_idx == -1:
            return (
                "you are in Stage 0 (entity)\n"
                f"Next milestone: {self.milestones[0]}\n"
                f"Suggested: retrieve {self.milestones[0]}\n"
            )

        cur = self.milestones[self.cur_idx]
        if self.cur_idx == 0:
            nxt = self.milestones[1]
            return (
                f"you are in Stage 0 (entity)\n"
                f"Next milestone: {nxt}\n"
                f"Suggested: retrieve {nxt}  (检索与 {nxt} 相关的关键词)\n"
            )

        cur_prompt = f"you are in Stage {self.cur_idx} ({cur})"
        if self.cur_idx >= len(self.milestones) - 1:
            return f"{cur_prompt}\n[Milestone reached]\n"

        nxt = self.milestones[self.cur_idx + 1]
        rel, rev = self.edges[self.cur_idx]
        sug = (
            f"retrieve {nxt}  (检索与 {nxt} 相关的关键词)"
            if nxt not in self.have_type
            else f"Hop {cur}→{nxt}  (rel = {rel}, reverse={str(rev).lower()})"
        )
        return f"{cur_prompt}\nNext milestone: {nxt}\nSuggested: {sug}\n"

