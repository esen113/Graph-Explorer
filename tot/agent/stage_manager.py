from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING
from copy import deepcopy
import json, random
from tot.utils.json_fallback import safe_json_loads

from tot.utils.utils_branch import build_branch_gen_prompt, apply_spec

if TYPE_CHECKING:
    from .search_node import SearchNode

MAX_BACKBONE_CHARS = 4096  # 裁剪长度，可自由调大/调小

@dataclass
class StageInfo:
    k: int
    milestone: Optional[dict]
    static_backbone: str
    dynamic_log: str
    ventry_node: 'SearchNode'
    active_branches: List['SearchNode']
    branch_budget: dict = field(default_factory=dict)
    branch_idx: int = 0
    past_fail_specs: set = field(default_factory=set)
    spawned: bool = False
    stage_hint: str = ""
    executed_actions: set = field(default_factory=set)
    executed_thoughts: set = field(default_factory=set)

class StageManager:
    """维护阶段栈、预算、扰动分支。"""

    EXHAUSTED = -999

    def __init__(self, agent):
        self.agent = agent
        self.stack: list[StageInfo] = []

    def _cat_unique(self, base: str, tail: str, limit: int = MAX_BACKBONE_CHARS) -> str:
        """拼接两段文本并去重重叠部分，最后截断到 ``limit`` 长度。"""
        limit = max(limit, 1)
        if not tail:
            return base[-limit:]
        overlap = min(len(base), len(tail))
        head = tail[:overlap]
        for k in range(overlap, 0, -1):
            if base.endswith(head[:k]):
                return (base + tail[k:])[-limit:]
        return (base + tail)[-limit:]

    def _refresh_backbone(self, stage: StageInfo):
        """Refresh dynamic log and auto switch stage via StageDetector."""
        node = stage.active_branches[stage.branch_idx]
        stage.dynamic_log = self._cat_unique(stage.dynamic_log, node.scratchpad)

        # ----- NEW: auto stage switch, fully driven by StageDetector -----
        det = getattr(self.agent, "detector", None)
        if det and det.enabled and det.reached_milestone(node.state):
            # advance detector before starting the new stage
            finished_uid = det.next_milestone()
            if finished_uid:
                det.feed_types([finished_uid])
            nxt = det.current()
            if not self.stack or self.stack[-1].milestone.get("idx") != nxt["idx"]:
                self.agent._log("stage", f"auto_switch \u2192 idx={nxt['idx']} {nxt['nxt']}")
                self.start_stage(node, milestone=nxt)
        # 无论是否切换，都刷新一次 hint 以便下一轮提示更准确
        if det and det.enabled:
            stage.stage_hint = (det.hint() or "").strip()

    def build_prompt(
        self,
        phase: str,
        branch_point: Optional['SearchNode'] = None,
        *,
        add_sys_hint: bool = True,
    ) -> str:
        from .GraphAgent import _TIPS_EN
        if branch_point is not None:
            try:
                stage = self.agent._stage_of(branch_point)
            except Exception:
                stage = self.stack[-1]
            cur_node = branch_point
        else:
            stage = self.stack[-1]
            cur_node = stage.active_branches[stage.branch_idx]
        st = getattr(cur_node, "state", None)
        base_ctx = self._cat_unique(
            stage.static_backbone,
            cur_node.scratchpad if branch_point is not None else stage.dynamic_log,
        )
        prefix = stage.static_backbone
        delta = base_ctx[len(prefix):] if base_ctx.startswith(prefix) else base_ctx
        text = self.agent._render_prompt(prefix, delta, phase, st)
        history_actions = set()
        for s in self.stack:
            history_actions |= getattr(s, "executed_actions", set())
        if history_actions:
            actions_list = []
            for sig in sorted(history_actions):
                try:
                    name, args_json = sig.split(":", 1)
                    actions_list.append(f'{{"name":"{name}","args":{args_json}}}')
                except Exception:
                    continue
            if actions_list:
                do_not_repeat = ("Do not repeat any of the following actions:\n- "
                                 + "\n- ".join(actions_list))
                text += "\n\n" + do_not_repeat
                short = do_not_repeat if len(do_not_repeat) < 200 else do_not_repeat[:200] + "…"
                self.agent._log("prompt", f"Past-actions injected: {short}")
        if phase == "thought":
            history_thoughts = set()
            for s in self.stack:
                history_thoughts |= getattr(s, "executed_thoughts", set())
            if history_thoughts:
                thoughts_list = [f"Thought: {t}" for t in sorted(history_thoughts)]
                do_not_repeat_th = ("Do not repeat any of the following thoughts:\n- "
                                    + "\n- ".join(thoughts_list))
                text += "\n\n" + do_not_repeat_th
                short = do_not_repeat_th if len(do_not_repeat_th) < 200 else do_not_repeat_th[:200] + "…"
                self.agent._log("prompt", f"Past-thoughts injected: {short}")
        if phase == "thought" and st:
            err_code = st.get("last_err_code")
            if err_code:
                tip = _TIPS_EN.get(err_code)
                if tip:
                    hop_hint = "Hop"
                    last_act = st.get("last_action", {})
                    if last_act.get("name") == "Hop":
                        src = last_act.get("args", {}).get("src", [])
                        rel = last_act.get("args", {}).get("rel", "")
                        if src:
                            hop_hint += f" from {src[0]}"
                        if rel:
                            hop_hint += f" via {rel}"
                    text += (f"\n\n{tip}\nStart next Thought like: Thought: I should {hop_hint} …")
        if add_sys_hint:
            if phase == "thought":
                text += "\n\nSystem: Respond with 'Thought: <your thought>' only."
            elif phase == "action":
                text += ("\n\nSystem: If the previous Thought already output a valid Action JSON, "
                         "copy **exactly** that JSON here. Otherwise output ONE Action JSON.")
        return text

    # ---------- 生命周期 ----------
    def start_stage(self, ventry: SearchNode, milestone: dict | None):
        milestone = milestone or {"idx": -1, "cur": "ENT"}
        k = len(self.stack)
        if self.stack:
            prev_ctx = self.stack[-1].static_backbone
        else:
            prev_ctx = ""
        merged_ctx = self._cat_unique(prev_ctx, ventry.scratchpad)

        hint = ""
        if getattr(self.agent, "detector", None) and self.agent.detector.enabled:
            hint = (self.agent.detector.hint() or "").strip()

        info = StageInfo(
            k=k,
            milestone=milestone,
            static_backbone=merged_ctx,
            dynamic_log="",
            ventry_node=ventry,
            active_branches=[ventry],
            stage_hint=hint,
        )
        info.executed_actions = set(getattr(self.agent, "executed_actions", set()))
        info.executed_thoughts = set(getattr(self.agent, "executed_thoughts", set()))
        info.branch_budget[ventry] = self.agent.stage_budget
        info.branch_idx = 0
        self.stack.append(info)

    def tick(self) -> int:
        cur = self.stack[-1]
        cur.branch_idx %= max(1, len(cur.active_branches))
        node = cur.active_branches[cur.branch_idx]

        # A. 已废弃节点，直接返回
        if cur.branch_budget[node] == self.EXHAUSTED:
            return self.EXHAUSTED

        # B. 正常扣 1
        cur.branch_budget[node] -= 1

        # C. 刚好扣到 0 ——> 立刻多分枝（仅首次）
        if cur.branch_budget[node] == 0 and not cur.spawned:
            new_br = self._spawn_branches(cur)
            for b in new_br:
                cur.active_branches.append(b)
                # 若 spawn 时意外漏写，也给满额
                cur.branch_budget.setdefault(b, self.agent.stage_budget)
            # 标记旧链头已耗尽
            cur.branch_budget[node] = self.EXHAUSTED
            cur.spawned = True
            # 游标跳到第一条新分支
            cur.branch_idx = len(cur.active_branches) - len(new_br)
            # spawn 后游标已指向第一条新分支，刷新 backbone
            self._refresh_backbone(cur)
            return self.EXHAUSTED  # 让外层 run() 立即进入 recover()

        return cur.branch_budget[node]

    def recover(self) -> Optional[SearchNode]:
        """Handle branch exhaustion and spawning.
        Return the next available SearchNode or None if all stages end."""

        cur = self.stack[-1]
        # 防止外部传入的 branch_idx 越界
        cur.branch_idx %= max(1, len(cur.active_branches))
        node = cur.active_branches[cur.branch_idx]

        # (A) 不再负责 spawn，直接进入 (B)/(C)

        # -------- B. other branch exhausted -> switch to next --------
        if cur.branch_budget[node] <= 0:
            cur.branch_budget[node] = self.EXHAUSTED
            while True:
                cur.branch_idx += 1
                if cur.branch_idx >= len(cur.active_branches):
                    self.agent._log("stage", "all branches exhausted, stop TOT")
                    self.agent.stopped = True
                    return None
                nxt = cur.active_branches[cur.branch_idx]
                if cur.branch_budget.get(nxt, 0) > 0:
                    # 换到下一条活跃分支
                    self._refresh_backbone(cur)
                    return nxt

        # -------- C. still have budget -> stay on current --------
        return node


    # ---------- 分支生成 ----------
    def _spawn_branches(self, stage: StageInfo, n=4) -> List['SearchNode']:
        # --- merge accumulated dynamic_log into static_backbone ---
        stage.static_backbone = self._cat_unique(stage.static_backbone, stage.dynamic_log)
        stage.dynamic_log = ""

        # ---- 实时刷新 Stage-hint ----
        if getattr(self.agent, "detector", None) and self.agent.detector.enabled:
            stage.stage_hint = (self.agent.detector.hint() or "").strip()

        prompt = build_branch_gen_prompt(self.agent, stage,
                                         ctx_chars=MAX_BACKBONE_CHARS)

        # ==== DEBUG: 记录分支生成 prompt ====
        # 避免过长占日志，这里截到 1200 字符，可自行调
        pr_short = prompt if len(prompt) <= 1200 else prompt[:1200] + " …"
        self.agent._log("branch_prompt", pr_short)

        try:
            if hasattr(self.agent, "_call_llm"):
                raw = self.agent._call_llm(prompt, phase="branch")
            else:
                raw = self.agent.llm.invoke(prompt, expect_json=True)

            # ==== DEBUG: 记录 LLM 返回 ====
            # LLM 返的可能是 dict，也可能是 str，统一转成 str
            self.agent._log("branch_resp", str(raw))

            # 可选：顺手塞进 full_log
            if hasattr(self.agent, "full_log"):
                self.agent.full_log.append(
                    f"=== BRANCH PROMPT ===\n{prompt}\n=== RESPONSE ===\n{raw}"
                )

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
            # Skip invalid LLM outputs like integers/strings
            if not isinstance(spec, dict):
                self.agent._log("stage", f"skip non-dict spec: {spec!r}")
                continue
            new_state = deepcopy(stage.ventry_node.state)
            if "name" in spec and hasattr(self.agent, "_exec_single"):
                ob_text, done, ans, _, _, _ = self.agent._exec_single(spec, new_state)
                delta = (
                    f'Action: {json.dumps(spec,ensure_ascii=False)}\n'
                    f'Observation: {ob_text}'
                )
                from .search_node import SearchNode
                node = SearchNode(
                    new_state,
                    delta=delta,
                    depth=stage.ventry_node.depth,
                    parent=stage.ventry_node,
                    backbone_log=stage.static_backbone,
                )
                node.last_action = spec
                node.finished = done
                node.answer = ans
                # 新分支一律满额预算，不区分是否已执行 Action
                stage.branch_budget[node] = self.agent.stage_budget
            else:
                tri = (spec["keyword"], spec["rel"], spec["reverse"])
                if tri in stage.past_fail_specs:
                    continue
                stage.past_fail_specs.add(tri)
                apply_spec(new_state, spec)
                from .search_node import SearchNode
                node = SearchNode(
                    new_state,
                    delta="",
                    depth=stage.ventry_node.depth,
                    parent=stage.ventry_node,
                    backbone_log=stage.static_backbone,
                )
                stage.branch_budget[node] = self.agent.stage_budget
            branches.append(node)

        return branches or [stage.ventry_node]
