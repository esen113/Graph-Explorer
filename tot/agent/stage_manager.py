from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
from copy import deepcopy
import json, random
from tot.utils.json_fallback import safe_json_loads

from tot.agent.search_node import SearchNode
from tot.utils.utils_branch import build_branch_gen_prompt, apply_spec

@dataclass
class StageInfo:
    k: int
    milestone: Optional[str]
    backbone_log: str
    ventry_node: SearchNode
    budget_left: int
    active_branches: List[SearchNode] = field(default_factory=list)
    past_fail_specs: set = field(default_factory=set)

class StageManager:
    """维护阶段栈、预算、扰动分支。"""

    def __init__(self, agent):
        self.agent = agent
        self.stack: list[StageInfo] = []

    # ---------- 生命周期 ----------
    def start_stage(self, ventry: SearchNode, milestone):
        k = len(self.stack)
        info = StageInfo(
            k=k,
            milestone=milestone,
            backbone_log=ventry.scratchpad,
            ventry_node=ventry,
            budget_left=self.agent.stage_budget,
            active_branches=[ventry],
        )
        self.stack.append(info)

    def tick(self) -> int:
        self.stack[-1].budget_left -= 1
        return self.stack[-1].budget_left

    def recover(self) -> Optional[SearchNode]:
        """尝试在当前阶段生成新分支；必要时回滚上一阶段
        返回下一条可用 SearchNode；若已无可退则返回 None"""

        # -------- A. 预算耗尽 → 立即回滚 --------
        cur = self.stack[-1]
        if cur.budget_left <= 0:  # ⚠ 用 <=，避免出现负数
            self.agent._log("stage", "budget_exhausted, rollback")
            return self.rollback_prev_stage()

        # -------- B. 正常生成分支 --------
        cur.active_branches = self._spawn_branches(cur)

        # -------- C. 无可行分支 → 再次回滚 --------
        if all(n is cur.ventry_node for n in cur.active_branches):
            self.agent._log("stage", "no viable branch, rollback")
            return self.rollback_prev_stage()

        # 至少有 1 条可用分支
        return cur.active_branches[0]

    def rollback_prev_stage(self) -> Optional[SearchNode]:
        self.stack.pop()
        if not self.stack:
            self.agent.stopped = True
            return None
        return self.stack[-1].ventry_node

    # ---------- 分支生成 ----------
    def _spawn_branches(self, stage: StageInfo, n=4) -> List[SearchNode]:
        prompt = build_branch_gen_prompt(stage)
        try:
            raw = self.agent.llm.invoke(prompt, expect_json=True)
            specs = safe_json_loads(raw)
        except Exception as e:
            self.agent._log("stage", f"branch_gen_fail: {e}")
            return [stage.ventry_node]

        if isinstance(specs, dict):
            specs = [specs]
        if not isinstance(specs, list):
            self.agent._log("stage", f"branch_gen_bad_type: {type(specs)}")
            return [stage.ventry_node]

        branches = []
        for spec in specs[:n]:
            tri = (spec["keyword"], spec["rel"], spec["reverse"])
            if tri in stage.past_fail_specs:
                continue
            stage.past_fail_specs.add(tri)

            new_state = deepcopy(stage.ventry_node.state)
            apply_spec(new_state, spec)
            node = SearchNode(
                new_state, delta="", depth=stage.ventry_node.depth,
                parent=stage.ventry_node, backbone_log=stage.backbone_log
            )
            branches.append(node)

        return branches or [stage.ventry_node]
