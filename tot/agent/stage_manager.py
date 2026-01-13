from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING
from copy import deepcopy
import json, random, logging, time
from tot.utils.json_fallback import safe_json_loads

from tot.utils.utils_branch import build_branch_gen_prompt, apply_spec

if TYPE_CHECKING:
    from .search_node import SearchNode

MAX_BACKBONE_CHARS = 4096  # 裁剪长度，可自由调大/调小
logger = logging.getLogger(__name__)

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
    timeline_idx: int = -1
    enter_action_idx: int = 0
    exit_action_idx: Optional[int] = None
    enter_time: float = 0.0
    exit_time: Optional[float] = None
    exit_reason: str = ""

class StageManager:
    """维护阶段栈、预算、扰动分支。"""

    def _trim_to_token_limit(self, text: str, token_limit: int) -> str:
        """
        基于 tokenizer 的严格截断：保留末尾 token_limit 个 token。
        若没有 tokenizer 或 limit 非法，则原样返回。
        """
        enc = getattr(getattr(self.agent, "llm", None), "enc", None)
        if not enc or token_limit is None or token_limit <= 0:
            return text
        ids = enc.encode(text)
        if len(ids) <= token_limit:
            return text
        trimmed = enc.decode(ids[-token_limit:])
        # 保险：再核对一次，必要时二次收紧
        return trimmed if len(enc.encode(trimmed)) <= token_limit else enc.decode(enc.encode(trimmed)[-token_limit:])

    EXHAUSTED = -999

    def __init__(self, agent):
        self.agent = agent
        self.stack: list[StageInfo] = []

    def _cat_unique(self, base: str, tail: str, limit: int = MAX_BACKBONE_CHARS) -> str:
        """拼接两段文本并去重重叠部分，最后截断到 ``limit`` 长度。"""
        limit = max(limit, 1)
        token_limit = getattr(self, "_ctx_limit", None)
        cpt = float(getattr(self, "_avg_chars_per_tok", 3.5))
        char_budget = int(max((token_limit or limit) * cpt, limit))
        if not tail:
            result = base[-char_budget:]
            if token_limit:
                result = self._trim_to_token_limit(result, token_limit)
            logger.debug(
                "STAGE/AFTER_CAT",
                extra={"result_len": len(result), "overlap_chars": 0, "overlap_lines": 0},
            )
            return result

        overlap = min(len(base), len(tail))
        head = tail[:overlap]
        overlap_count = 0
        for k in range(overlap, 0, -1):
            if base.endswith(head[:k]):
                overlap_count = k
                break

        merged = base + (tail[overlap_count:] if overlap_count else tail)
        # ① 按字符预算裁剪，避免字符串无限增长
        result = merged[-char_budget:]
        # ② 再做一次 token 级截断，确保满足 tokenizer 上限
        if token_limit:
            try:
                _ = len(self.agent.llm.enc.encode(result))
            except Exception:
                pass
            result = self._trim_to_token_limit(result, token_limit)

        overlap_text = head[:overlap_count] if overlap_count else ""
        overlap_lines = overlap_text.count("\n") if overlap_text else 0
        logger.debug(
            "STAGE/AFTER_CAT",
            extra={
                "merged_len": len(merged),
                "result_len": len(result),
                "overlap_chars": overlap_count,
                "overlap_lines": overlap_lines,
            },
        )
        return result

    def _refresh_backbone(self, stage: StageInfo):
        """Refresh dynamic log and auto switch stage via StageDetector."""
        node = stage.active_branches[stage.branch_idx]
        # 仅追加相对（static_backbone + dynamic_log）的增量，避免把整条 scratchpad 再拼一遍
        prefix_now = (stage.static_backbone or "") + (stage.dynamic_log or "")
        scr = node.scratchpad or ""
        # 计算两者最长公共前缀（LCP）
        i = 0
        lim = min(len(prefix_now), len(scr))
        while i < lim and prefix_now[i] == scr[i]:
            i += 1
        if i < len(scr):
            # 从“未覆盖的新内容”开始（不回退）
            start = i
            # 可选：若 i 落在行中间，小范围前看寻找下一个换行，避免截半行
            k = scr.find("\n", i)
            if k != -1 and (k - i) <= 2:
                start = k + 1
            tail = scr[start:]
        else:
            tail = ""
        stage.dynamic_log = self._cat_unique(
            stage.dynamic_log, tail,
            limit=getattr(self, "_ctx_limit", MAX_BACKBONE_CHARS),
        )

        # ----- NEW: auto stage switch, fully driven by StageDetector -----
        det = getattr(self.agent, "detector", None)
        if det and det.enabled and det.reached_milestone(node.state):
            # advance detector before starting the new stage
            finished_uid = det.next_milestone()
            if finished_uid:
                try:
                    det.feed_types([finished_uid])
                except Exception:
                    pass
            analytics = getattr(self.agent, "analytics", None)
            counter = getattr(analytics, "action_counter", getattr(self.agent, "_action_counter", 0))
            pending = 1 if bool(getattr(self.agent, "_in_step", False)) else 0
            counter_effective = counter + pending
            if stage.exit_action_idx is None:
                stage.exit_action_idx = counter_effective
            if stage.exit_time is None:
                stage.exit_time = time.time()
            if not stage.exit_reason:
                stage.exit_reason = "milestone"
            if analytics:
                try:
                    analytics.on_stage_complete(stage, finished_uid, reason=stage.exit_reason)
                except Exception as exc:
                    try:
                        self.agent._log("stage", f"stage_complete_callback_error: {exc}")
                    except Exception:
                        pass
            nxt = det.current(node.state)
            if isinstance(nxt, dict) and ("idx" in nxt):
                if (not self.stack) or ((self.stack[-1].milestone or {}).get("idx") != nxt.get("idx")):
                    self.agent._log("stage", f"auto_switch \u2192 idx={nxt.get('idx')} {nxt.get('nxt')}")
                    self.start_stage(node, milestone=nxt, enter_action_idx=counter_effective)
        # 无论是否切换，都刷新一次 hint 以便下一轮提示更准确
        if det and det.enabled:
            stage.stage_hint = (det.hint(node.state) or "").strip()

    def build_prompt(
        self,
        phase: str,
        branch_point: Optional['SearchNode'] = None,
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
            (cur_node.scratchpad if branch_point is not None else stage.dynamic_log),
            limit=getattr(self, "_ctx_limit", MAX_BACKBONE_CHARS),
        )
        alt_ctx = None
        if hasattr(self.agent, "_render_history_with_expand"):
            try:
                alt_ctx = self.agent._render_history_with_expand(
                    cur_node,
                    getattr(self, "_ctx_limit", MAX_BACKBONE_CHARS),
                    base_ctx,
                )
            except Exception as exc:
                try:
                    self.agent._log("prompt", f"expand_render_fail: {exc}")
                except Exception:
                    pass
        compress_window = getattr(getattr(self, "agent", None), "context_compress_window", 0)
        compress_trigger = getattr(getattr(self, "agent", None), "context_compress_trigger", 0)
        if alt_ctx:
            base_ctx = alt_ctx
            compress_window = 0
            compress_trigger = 0
        if compress_window and hasattr(self.agent, "_compress_context_window"):
            try:
                if compress_trigger <= 0 or len(base_ctx) >= compress_trigger:
                    base_ctx = self.agent._compress_context_window(base_ctx, compress_window)
            except Exception as exc:
                self.agent._log("prompt", f"context_compress_fail: {exc}")
        # 直接传完整上下文，避免无意义的前后缀拆分
        text = self.agent._render_prompt("", base_ctx, phase, st)
        # PROMPT/BUILD 统计
        try:
            logger.debug(
                "PROMPT/BUILD",
                extra={
                    "static_backbone_len": len(stage.static_backbone),
                    "dynamic_log_len": len(stage.dynamic_log),
                    "stage_entry_len": len(cur_node.scratchpad if branch_point is not None else stage.dynamic_log),
                    "final_prompt_len": len(text),
                    "sample_head": text[:400],
                },
            )
        except Exception:
            pass
        # === 注入历史动作（显示成“与当时输出一模一样”的 JSON） ===
        history_actions = set()
        for s in self.stack:
            history_actions |= getattr(s, "executed_actions", set())
        if history_actions:
            sig2pretty = getattr(self.agent, "_sig2pretty", {}) or {}

            def _fallback_pretty(sig: str):
                # 仅当缺少原样 JSON 时，用人类可读顺序做兜底（展示层，不影响去重）
                try:
                    name, args_json = sig.split(":", 1)
                    args_obj = json.loads(args_json)
                except Exception:
                    return None
                preferred = {
                    "Hop": ["src", "rel", "k", "reverse"],
                    "RetrieveNode": ["keyword"],
                    "NodeFeature": ["ids", "attr"],
                    "Finish": ["final answer"],
                }.get(name)
                if preferred:
                    ordered = {k: args_obj[k] for k in preferred if k in args_obj}
                    for k, v in args_obj.items():
                        if k not in ordered:
                            ordered[k] = v
                else:
                    ordered = args_obj
                return json.dumps({"name": name, "args": ordered}, ensure_ascii=False, separators=(",", ":"))

            if getattr(self.agent, "show_do_not_repeat", False):
                actions_list = []
                for sig in sorted(history_actions):
                    actions_list.append(sig2pretty.get(sig) or _fallback_pretty(sig) or sig)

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
            if history_thoughts and getattr(self.agent, "show_do_not_repeat", False):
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
        ph = getattr(self.agent, "phase_tail_placeholder", "{{PHASE_TAIL}}")
        if ph not in text:
            text = text.rstrip() + "\n\n" + ph
        return text

    # ---------- 生命周期 ----------
    def start_stage(self, ventry: SearchNode, milestone: dict | None, *, enter_action_idx: int | None = None):
        milestone = milestone or {"idx": -1, "cur": "ENT"}
        k = len(self.stack)
        if k == 0 and hasattr(self.agent, "llm") and hasattr(self.agent, "agent_prompt"):
            try:
                if hasattr(self.agent, "_build_fixed_head"):
                    base_head_prompt = self.agent._build_fixed_head("thought")
                    ph = getattr(self.agent, "phase_tail_placeholder", "{{PHASE_TAIL}}")
                    if ph in base_head_prompt:
                        base_head_prompt = base_head_prompt.replace(
                            ph, self.agent._compose_phase_tail("thought")
                        )
                else:
                    base_head_prompt = self.agent._render_prompt("", "", phase="thought")
                base_tokens = len(self.agent.llm.enc.encode(base_head_prompt))
            except Exception:
                base_head_prompt = ""
                base_tokens = 0
            max_ctx = (
                self.agent._max_ctx_len()
                if hasattr(self.agent, "_max_ctx_len")
                else getattr(self.agent.llm, "max_len", MAX_BACKBONE_CHARS)
            )
            self._prompt_head_tokens = base_tokens
            self._ctx_limit = max(max_ctx - base_tokens, 1)
            self._avg_chars_per_tok = (
                len(base_head_prompt) / base_tokens if base_tokens > 0 else 3.5
            )

        if self.stack:
            prev_ctx = self.stack[-1].static_backbone
        else:
            prev_ctx = ""
        # ventry.scratchpad 通常以 prev_ctx 为前缀，优先只拼增量
        if ventry.scratchpad and prev_ctx and ventry.scratchpad.startswith(prev_ctx):
            v_tail = ventry.scratchpad[len(prev_ctx) :]
        else:
            v_tail = ventry.scratchpad or ""
        merged_ctx = self._cat_unique(
            prev_ctx,
            v_tail,
            limit=getattr(self, "_ctx_limit", MAX_BACKBONE_CHARS),
        )
        # 合并后再打印一次完整的 STAGE/START 统计
        logger.debug(
            "STAGE/START",
            extra={
                "stage_index": k,
                "milestone": milestone,
                "prev_ctx_len": len(prev_ctx),
                "new_ctx_len": len(merged_ctx),
                "prev_tail_300": prev_ctx[-300:] if prev_ctx else "",
                "new_head_300": ventry.scratchpad[:300] if ventry.scratchpad else "",
                "token_limit": getattr(self, "_ctx_limit", None),
                "base_prompt_tokens": getattr(self, "_prompt_head_tokens", None),
            },
        )

        hint = ""
        if getattr(self.agent, "detector", None) and self.agent.detector.enabled:
            hint = (self.agent.detector.hint(getattr(ventry, "state", None)) or "").strip()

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
        analytics = getattr(self.agent, "analytics", None)
        counter = getattr(analytics, "action_counter", getattr(self.agent, "_action_counter", 0))
        info.enter_action_idx = counter if enter_action_idx is None else int(enter_action_idx)
        info.enter_time = time.time()
        if analytics:
            try:
                info.timeline_idx = analytics.on_stage_start(info)
            except Exception as exc:
                try:
                    self.agent._log("stage", f"stage_start_callback_error: {exc}")
                except Exception:
                    pass
        self.stack.append(info)

    def tick(self) -> int:
        cur = self.stack[-1]
        cur.branch_idx %= max(1, len(cur.active_branches))
        node = cur.active_branches[cur.branch_idx]

        # A. 已废弃节点，直接返回
        if cur.branch_budget[node] == self.EXHAUSTED:
            return self.EXHAUSTED

        # B. 正常扣 1（打点：预算前后）
        logger.debug(
            "STAGE/TICK",
            extra={
                "stage_k": cur.k,
                "branch_idx": cur.branch_idx,
                "node_id": id(node),
                "budget_before": cur.branch_budget.get(node),
            },
        )
        cur.branch_budget[node] -= 1
        logger.debug(
            "STAGE/TICK",
            extra={"node_id": id(node), "budget_after": cur.branch_budget.get(node)},
        )

        # C. 刚好扣到 0
        if cur.branch_budget[node] == 0 and not cur.spawned:
            if bool(getattr(self.agent, "enable_branches", False)):
                # 开启多分枝：按原逻辑 spawn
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
            else:
                # 关闭多分枝：不 spawn。
                # 仍然给 StageDetector 一次机会（若达里程碑会 start_stage 推进）。
                self._refresh_backbone(cur)
                # 交给 recover() 决定：若未推进阶段 ⇒ 停止；若已推进 ⇒ 切到新阶段继续。
                return self.EXHAUSTED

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
                    analytics = getattr(self.agent, "analytics", None)
                    counter = getattr(analytics, "action_counter", getattr(self.agent, "_action_counter", 0))
                    if cur.exit_action_idx is None:
                        cur.exit_action_idx = counter
                    if cur.exit_time is None:
                        cur.exit_time = time.time()
                    if not cur.exit_reason:
                        cur.exit_reason = "branch_exhausted"
                    if analytics:
                        try:
                            analytics.on_stage_complete(cur, None, reason=cur.exit_reason)
                        except Exception as exc:
                            try:
                                self.agent._log("stage", f"stage_complete_callback_error: {exc}")
                            except Exception:
                                pass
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
        # 若关闭多分枝，任何直接调用都回落到单分支（保护性短路）
        if not bool(getattr(self.agent, "enable_branches", False)):
            return [stage.ventry_node]

        # --- merge accumulated dynamic_log into static_backbone ---
        stage.static_backbone = self._cat_unique(
            stage.static_backbone,
            stage.dynamic_log,
            limit=getattr(self, "_ctx_limit", MAX_BACKBONE_CHARS),
        )
        stage.dynamic_log = ""

        # ---- 实时刷新 Stage-hint ----
        if getattr(self.agent, "detector", None) and self.agent.detector.enabled:
            state_for_hint = None
            try:
                state_for_hint = stage.active_branches[stage.branch_idx].state
            except Exception:
                state_for_hint = getattr(stage.ventry_node, "state", None)
            stage.stage_hint = (self.agent.detector.hint(state_for_hint) or "").strip()

        try:
            prompt = build_branch_gen_prompt(
                self.agent, stage, ctx_chars=getattr(self, "_ctx_limit", MAX_BACKBONE_CHARS)
            )
        except Exception as e:
            self.agent._log("stage", f"branch_prompt_fail: {e}")
            prompt = ""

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
                    depth=stage.ventry_node.depth + 1,
                    parent=stage.ventry_node,
                    backbone_log=stage.static_backbone,
                )
                node.last_action = spec
                node.finished = done
                node.answer = ans
                # 新分支一律满额预算，不区分是否已执行 Action
                stage.branch_budget[node] = self.agent.stage_budget
                self.agent._log(
                    "stage",
                    f"spawned branch depth={node.depth} finished={node.finished} bud={stage.branch_budget.get(node)}",
                )
            else:
                kw = spec.get("keyword", "")
                rel = spec.get("rel", "")
                rev = bool(spec.get("reverse", False))
                tri = (str(kw), str(rel), bool(rev))
                if tri in stage.past_fail_specs:
                    continue
                stage.past_fail_specs.add(tri)
                apply_spec(new_state, spec)
                from .search_node import SearchNode
                node = SearchNode(
                    new_state,
                    delta="",
                    depth=stage.ventry_node.depth + 1,
                    parent=stage.ventry_node,
                    backbone_log=stage.static_backbone,
                )
                stage.branch_budget[node] = self.agent.stage_budget
                self.agent._log(
                    "stage",
                    f"spawned branch depth={node.depth} finished={node.finished} bud={stage.branch_budget.get(node)}",
                )
            branches.append(node)

        # Fallback to the stage entry node when branch generation fails.
        return branches or [stage.ventry_node]
