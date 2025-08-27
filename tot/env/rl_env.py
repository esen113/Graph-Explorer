# -*- coding: utf-8 -*-
"""
Faithful RL wrapper for ToT GraphAgent with exact behavior mirroring GraphAgent.run.

Fixes:
- Use GraphAgent._norm for duplicate Thought detection (no local _norm drift).
- _next_action_prompt_after_internal_thought returns (obs, done, extra_reward) to bubble up reflection-finish.
- Stage reward is computed against prev→cur stage index after ANY internal ops (incl. _swap_branch auto switch).
- Implemented _info() to avoid runtime errors and provide useful diagnostics.

Observation = Action-phase prompt (string).
Action      = JSON string (policy output).
Reward      = final EM (or GPT-4 score) + optional stage_reward on stage changes within this step.
"""

import os
import json
import copy
import importlib.util
from typing import Any, Dict, Optional, Tuple, List, Union

# === Import ToT modules (do NOT re-implement logic) ===
from tot.agent.GraphAgent import GraphAgent, EM, _norm as GA_NORM
from tot.agent.search_node import SearchNode
from tot.agent.stage_detector import StageDetectorSteps
from tot.agent.stage_manager import MAX_BACKBONE_CHARS
from tot.planner.plan_driver_strong import (
    plan_strong_for_question,
    inject_boot_log,
    _dlog,
)

try:
    from gpt4_eval import gpt4_score
except Exception:
    gpt4_score = None

try:
    from tot.agent.retriever import Retriever as IndexRetriever
except Exception:
    IndexRetriever = None


class TotEnv:
    """
    完全复刻 GraphAgent.run 的强化学习环境封装（最小侵入、无硬编码路径）。

    - reset(): _hard_reset -> Planner(可选) -> StageDetector -> start_stage -> 生成 Thought -> 返回 Action prompt
    - step(action_json): 解析 -> _exec_single -> 反思/分支/阶段推进 -> 生成下一步 Thought -> 返回下一个 Action prompt
    - 所有去重/错误码/阶段与分支/反思逻辑均调用 GraphAgent 现有方法。
    """

    def __init__(
        self,
        dataset_name: Optional[str] = None,
        path: Optional[str] = None,
        llm: Optional[Any] = None,
        llm_config: Optional[Dict[str, Any]] = None,
        args: Optional[Any] = None,
        zero_shot: bool = False,
        use_planner: bool = True,
        eval_mode: str = "exact",
        stage_reward: float = 0.0,
        qa_override: Optional[List[Dict[str, str]]] = None,
        external_reflection: bool = True,
    ):
        # 路径与数据集
        self.dataset_name = dataset_name
        if path is None and dataset_name is not None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            path = os.path.join(base_dir, "data", dataset_name)
        self.data_path = path

        # LLM：优先外部 llm；否则用 llm_factory（例如 llama 3.1 预设）
        if llm is None:
            if llm_config is None:
                llm_config = {}
            from tot.llm_factory import get_llm
            preset = llm_config.get("preset", "llama31")
            llm = get_llm(preset, **{k: v for k, v in llm_config.items() if k != "preset"})

        # prompt 模板
        from tot.prompts.graph_prompts import graph_agent_prompt, graph_agent_prompt_zeroshot
        prompt_tmpl = graph_agent_prompt_zeroshot if zero_shot else graph_agent_prompt

        # GraphAgent args：不硬编码，外部可传；仅补 eval_mode
        if args is None:
            class _Args: pass
            args = _Args()
            setattr(args, "dataset", dataset_name or "")
            setattr(args, "path", self.data_path or "")
        setattr(args, "eval_mode", eval_mode)

        # 构造 GraphAgent（内部加载 graph.json / 初始化 StageManager 等）
        self.agent = GraphAgent(llm, args, prompt_tmpl)
        if not hasattr(self.agent, "args"):
            setattr(self.agent, "args", args)  # 防止后面取 agent.args.* 报错

        # ★ 兼容：有些 GraphAgent 不会 self.args=args，这里补上一份，避免 env.reset 访问报错
        if not hasattr(self.agent, "args"):
            try:
                setattr(self.agent, "args", args)
            except Exception:
                pass

        # 检索器（若未注入且 index 存在）
        if IndexRetriever is not None and getattr(self.agent, "retriever", None) is None and self.data_path:
            index_dir = os.path.join(self.data_path, "index")
            if os.path.isdir(index_dir):
                try:
                    retriever = IndexRetriever(index_dir=index_dir, graph=self.agent.graph)
                    if hasattr(self.agent, "set_retriever"):
                        self.agent.set_retriever(retriever)
                    else:
                        self.agent.retriever = retriever
                except Exception:
                    pass

        # 数据集（可外部覆盖）
        self.dataset: List[Dict[str, str]] = []
        if qa_override is not None:
            self.dataset = qa_override
        elif self.data_path:
            data_file = os.path.join(self.data_path, "data.json")
            if os.path.isfile(data_file):
                with open(data_file, "r", encoding="utf-8") as f:
                    raw = f.read().strip()
                try:
                    if raw.startswith("["):
                        self.dataset = json.loads(raw)
                    else:
                        self.dataset = [json.loads(line) for line in raw.splitlines() if line.strip()]
                except Exception:
                    try:
                        import jsonlines
                        with jsonlines.open(data_file, "r") as reader:
                            self.dataset = [obj for obj in reader]
                    except Exception:
                        pass

        # 运行时变量
        self.use_planner = bool(use_planner)
        self.eval_mode = eval_mode
        self.stage_reward = float(stage_reward)
        self.current_node: Optional[SearchNode] = None
        self.last_thought: str = ""
        self.cur_question: str = ""
        self.cur_answer: str = ""

        # 反思外部化（最小状态）
        self.external_reflection = bool(external_reflection)
        self.phase = "action"       # "action" | "reflection"
        self._ref_ctx = None        # {"node", "fail_action", "fail_obs"}
        self._ref_attempt = 0
        # 本步一次性错误码（训练侧 shaping 用），_info() 读后即清空
        self._transient_err_code = None

        # 用 GraphAgent 模块内的 _norm，避免重复判定漂移
        self._norm = GA_NORM

    # ---------------- 外部接口 ----------------

    def reset(
        self,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        sample: str = "random",
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        """开启新 episode，返回 (Action prompt, 0.0, False, info)。"""
        # 采样题目
        if question is None or answer is None:
            if not self.dataset:
                raise RuntimeError("No QA available. Provide question/answer or prepare dataset.")
            if sample == "sequence":
                qa = self.dataset.pop(0); self.dataset.append(qa)
            else:
                import random; qa = random.choice(self.dataset)
            question, answer = qa.get("question", ""), qa.get("answer", "")

        self.cur_question, self.cur_answer = question, answer

        # 重置反思相位（防止跨 episode 残留）
        self.phase = "action"
        self._ref_ctx = None
        self._ref_attempt = 0

        # 硬重置，写入 Q/GroundTruth（对齐 GraphAgent.run）
        self.agent._hard_reset()
        self.agent.question = question
        self.agent.key = answer
        if hasattr(self.agent, "_planner_injected"):
            delattr(self.agent, "_planner_injected")

        # Planner（可选；与 run.py 一致）
        plan_steps = []
        if self.use_planner:
            graph_cfg = self._load_graph_cfg(self.data_path)
            _dlog(
                self.agent,
                "[CFG] graph_cfg={} NODE_TYPES_n={} FEWSHOTS={}".format(
                    "OK" if graph_cfg else "None",
                    len(getattr(graph_cfg, "NODE_TYPES", [])) if graph_cfg else 0,
                    "YES" if (graph_cfg and getattr(graph_cfg, "KEYWORD_FEWSHOTS", None)) else "NO",
                ),
            )
            # 安全取值：先看 agent.args，没有就用默认
            aargs = getattr(self.agent, "args", None)
            _max_combo = getattr(aargs, "max_combo", 2048)
            _max_hops = getattr(aargs, "max_hops", 8)
            _temp = getattr(self.agent, "temperature", 0.0)
            bundle = plan_strong_for_question(
                question=question,
                agent=self.agent,
                graph_cfg=graph_cfg,
                max_combo=_max_combo,
                max_hops=_max_hops,
                temperature=_temp,
            )
            plan_steps = bundle.get("linear", []) or []
            self.agent.entity_hint = bundle.get("resolved_entities", {}) or {}
            self.agent._log("boot", f"received plan_linear.len={len(plan_steps)}")
            if not getattr(self.agent, "_planner_injected", False):
                inject_boot_log(
                    agent=self.agent,
                    qid=str(getattr(self.agent, "_qid", "env")),
                    question=question,
                    bundle=bundle,
                    extra={"max_combo": _max_combo,
                           "max_hops": _max_hops},
                )
                setattr(self.agent, "_planner_injected", True)

        # StageDetector + root + start_stage
        self.agent.plan_linear = list(plan_steps)
        self.agent.detector = StageDetectorSteps(self.agent.plan_linear, log_fn=self.agent._log)
        self.agent.detector.agent = self.agent
        self.agent.detector.reset_runtime()

        root_state = copy.deepcopy(self.agent.root_state_tpl)
        root = SearchNode(root_state, delta="", depth=0, parent=None, backbone_log="")
        self.agent.root = root

        first_ms = self.agent.detector.current() if (self.agent.detector and self.agent.detector.enabled) else None
        self.agent.stage_mgr.start_stage(root, milestone=first_ms)
        self.current_node = root

        # 生成首个 Thought（与 GraphAgent.run 一致）
        thought = self.agent._call_llm(
            self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
            phase="thought",
        )
        t_norm = self._norm(thought)
        if t_norm in self.agent.executed_thoughts:
            # 起手极少见：重复 Thought -> 标错并反思
            self.current_node.state["last_err_code"] = "duplicate_thought"
            err_obs = self._safe_error("duplicate_thought")
            failed = SearchNode(
                copy.deepcopy(self.current_node.state),
                delta=f"Thought: {thought}\nObservation: {err_obs}",
                depth=self.current_node.depth + 1,
                parent=self.current_node,
                backbone_log=self._stage_bb(),
            )
            failed.failed = True
            self.current_node.children.append(failed)

            if self.external_reflection:
                obs_ref, done_ref, _ = self._enter_reflection(
                    self.current_node,
                    {"name": "Thought", "args": {"text": str(thought)}},
                    err_obs,
                    attach_to=failed,
                )
                return obs_ref, 0.0, done_ref, self._info()
            else:
                ref = self.agent._reflection_and_retry(
                    self.current_node,
                    {"name": "Thought", "args": {"text": str(thought)}},
                    err_obs,
                    max_ref=getattr(self.agent, "max_steps", 8),
                    failed_child=failed,
                )
                if ref:
                    self._swap_to(ref)
                    if getattr(ref, "finished", False):
                        # 与 GraphAgent.run 对齐：写回 agent.* 并做终局骨干同步
                        self.agent.finished = True
                        self.agent.answer = getattr(ref, "answer", "")
                        self.agent.best_path = ref.scratchpad
                        self.agent.score = self._final_reward(self.agent.answer)
                        self._sync_finish_backbone(ref)
                        r_final = self.agent.score
                        # 启动阶段的变化也给中间奖励（如果开启）
                        r_final += self._stage_reward_delta(None)
                        return "Final answer: " + (self.agent.answer or ""), r_final, True, self._info()
                    # 否则继续 Thought
                    thought = self.agent._call_llm(
                        self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
                        phase="thought",
                    )
                else:
                    return "No valid thought. Terminated.", 0.0, True, self._info()

        # 记录 thought
        self.agent.executed_thoughts.add(self._norm(thought))
        if self.agent.stage_mgr.stack:
            self.agent.stage_mgr.stack[-1].executed_thoughts.add(self._norm(thought))
        self.last_thought = str(thought)

        # 首个 Action prompt
        obs = self.agent._prompt(self.current_node.scratchpad + f"\nThought: {self.last_thought}",
                                 "action",
                                 self.current_node.state)
        return obs, 0.0, False, self._info()

    def step(self, action_json: Union[str, Dict[str, Any]]) -> Tuple[str, float, bool, Dict[str, Any]]:
        """执行一轮：解析-执行-反思-阶段/分支推进-生成 Thought-返回下个 Action prompt。"""
        assert self.current_node is not None, "请先调用 reset()。"
        agent = self.agent
        total_reward = 0.0
        done = False
        prev_stage_idx = self._cur_stage_idx()  # 用于本 step 内阶段切换奖励

        # ===== 外部反思阶段 =====
        if self.external_reflection and self.phase == "reflection":
            ctx = self._ref_ctx or {}
            node = ctx.get("node", self.current_node)
            parent_ref = ctx.get("attach_to") or node
            # 1) 从 policy 的回复里拿到 JSON（两行/只 JSON 都可）
            reason_line = ""
            summary = ""
            raw_json_text = None
            if isinstance(action_json, str):
                lines = [l for l in action_json.splitlines() if l.strip()]
                reason_line = next((l for l in lines if l.lower().startswith("reason")), "")

                def _pick_summary(ls):
                    for l in ls:
                        s = l.strip()
                        # 跳过纯 JSON 或 Action/JSON 前缀
                        if not s or s[0] == "{" or s.lower().startswith(("action:", "json:")):
                            continue
                        return s
                    return ""

                summary = (reason_line or _pick_summary(lines)).strip()[:200]
                # 交给 GraphAgent._parse_action 做“平衡括号+容错”
                raw_json_text = action_json
            else:
                raw_json_text = json.dumps(action_json, ensure_ascii=False)
            # 2) 用原始解析器（它内部也会容错提取 JSON）
            try:
                new_a = agent._parse_action(raw_json_text)
            except Exception:
                # 解析失败 ⇒ 继续外部反思，并把错误码在本步抛出一次
                err_obs = "parse error: Could not parse your JSON."
                node.state["last_err_code"] = "parse"
                self._transient_err_code = "parse"
                obs_ref, done_ref, inner_r = self._enter_reflection(
                    node,
                    {"_raw_aline": raw_json_text, "_error": "parse_in_reflection"},
                    err_obs,
                    attach_to=ctx.get("attach_to"),
                )
                total_reward += inner_r
                total_reward += self._stage_reward_delta(prev_stage_idx)
                return ("" if done_ref else obs_ref), total_reward, done_ref, self._info()

            # 3) 执行反思给出的 JSON（完全复用 _exec_single）
            new_state = copy.deepcopy(node.state)
            ob2, dn2, an2, _, progress, _ = agent._exec_single(new_a, new_state)
            agent._log("observation", str(ob2))

            # 4) 构建带 [Reflection] 标记的子节点（字段与原实现一致）
            stage = agent.stage_mgr.stack[-1]
            json_line = TotEnv._extract_json_block(raw_json_text) or json.dumps(new_a, ensure_ascii=False)
            child_delta = f"[Reflection] {summary}\nAction: {json_line}\nObservation: {ob2}"
            child = SearchNode(
                new_state,
                child_delta,
                parent_ref.depth + 1,
                parent_ref,
                backbone_log=stage.static_backbone + stage.dynamic_log,
            )
            child.last_action = new_a
            child.finished = bool(dn2)
            child.answer = an2
            child.failed = bool(new_state.get("last_err_code"))
            parent_ref.children.append(child)
            if not child.failed:
                self._swap_to(child)

            # 5) 终局：与原逻辑完全一致
            if dn2:
                self.agent.finished = True
                self.agent.answer = an2 or ""
                self.agent.best_path = child.scratchpad
                self.agent.score = self._final_reward(self.agent.answer)
                self._sync_finish_backbone(child)
                total_reward += self.agent.score
                # 仅出于信息一致性：终局也显式回到 action 相位
                self.phase = "action"
                self._ref_ctx = None
                total_reward += self._stage_reward_delta(prev_stage_idx)
                return "", total_reward, True, self._info()

            # 6) 仍失败 ⇒ 继续给下一轮反思提示（预算继续在 _enter_reflection 里扣）
            if child.failed:
                # 把错误码上浮到父节点，并作为一次性错误码抛出
                if new_state.get("last_err_code"):
                    node.state["last_err_code"] = new_state.get("last_err_code")
                    self._transient_err_code = new_state.get("last_err_code")
                obs_ref, done_ref, inner_r = self._enter_reflection(
                    node, new_a, ob2, attach_to=child
                )
                total_reward += inner_r
                total_reward += self._stage_reward_delta(prev_stage_idx)
                return ("" if done_ref else obs_ref), total_reward, done_ref, self._info()

            # 7) 反思修正成功但未终局 ⇒ 退出反思态，按原逻辑生成新 Thought 与下一步 Action prompt
            self.phase = "action"; self._ref_ctx = None
            obs, inner_done, inner_r = self._next_action_prompt_after_internal_thought()
            total_reward += inner_r
            total_reward += self._stage_reward_delta(prev_stage_idx)
            return ("" if inner_done else obs), total_reward, inner_done, self._info()

        # 1) 解析 JSON（或直接使用 dict）
        try:
            if isinstance(action_json, dict):
                action_obj = action_json
            else:
                action_obj = agent._parse_action(action_json)
        except Exception as e:
            err_obs = "parse error: Could not parse your JSON."
            self.current_node.state["last_err_code"] = "parse"
            self._transient_err_code = "parse"
            failed = SearchNode(
                copy.deepcopy(self.current_node.state),
                delta=(
                    f"Thought: {self.last_thought}\nAction: {action_json}\nObservation: {err_obs}"
                ),
                depth=self.current_node.depth + 1,
                parent=self.current_node,
                backbone_log=self._stage_bb(),
            )
            failed.failed = True
            self.current_node.children.append(failed)

            if self.external_reflection:
                obs_ref, done_ref, inner_r = self._enter_reflection(
                    self.current_node,
                    {"_raw_aline": action_json, "_error": str(e)},
                    err_obs,
                    attach_to=failed,
                )
                total_reward += inner_r
                total_reward += self._stage_reward_delta(prev_stage_idx)
                return ("" if done_ref else obs_ref), total_reward, done_ref, self._info()
            else:
                ref = agent._reflection_and_retry(
                    self.current_node,
                    {"_raw_aline": action_json, "_error": str(e)},
                    err_obs,
                    max_ref=getattr(agent, "max_steps", 8),
                    failed_child=failed,
                )
                if ref:
                    self._swap_to(ref)
                    if getattr(ref, "finished", False):
                        # ★ 终局对齐：写回 & Backbone 同步
                        self.agent.finished = True
                        self.agent.answer = getattr(ref, "answer", "")
                        self.agent.best_path = ref.scratchpad
                        self.agent.score = self._final_reward(self.agent.answer)
                        self._sync_finish_backbone(ref)
                        total_reward += self.agent.score
                        total_reward += self._stage_reward_delta(prev_stage_idx)
                        return "", total_reward, True, self._info()
                    # 反思成功但未终局：内部先 Thought → 返回下个 Action prompt
                    obs, inner_done, inner_r = self._next_action_prompt_after_internal_thought()
                    total_reward += inner_r
                    total_reward += self._stage_reward_delta(prev_stage_idx)
                    return ("" if inner_done else obs), total_reward, inner_done, self._info()
                else:
                    # recover 尝试
                    nxt = agent.stage_mgr.recover()
                    if not nxt:
                        agent.stopped = True
                        total_reward += self._stage_reward_delta(prev_stage_idx)
                        return "Observation: parse error could not be resolved. (Terminated)", total_reward, True, self._info()
                    self.current_node = nxt
                    obs, inner_done, inner_r = self._next_action_prompt_after_internal_thought()
                    total_reward += inner_r
                    total_reward += self._stage_reward_delta(prev_stage_idx)
                    return ("" if inner_done else obs), total_reward, inner_done, self._info()

        # 2) 执行动作
        new_state = copy.deepcopy(self.current_node.state)
        ob_text, done_flag, ans, _, progress, _ = agent._exec_single(action_obj, new_state)
        agent._log("observation", str(ob_text))

        child = SearchNode(
            new_state,
            delta=(
                f"Thought: {self.last_thought}\n"
                f"Action: {json.dumps(action_obj, ensure_ascii=False)}\n"
                f"Observation: {ob_text}"
            ),
            depth=self.current_node.depth + 1,
            parent=self.current_node,
            backbone_log=self._stage_bb(),
        )
        child.last_action = action_obj
        child.finished = bool(done_flag)
        child.answer = ans
        child.failed = bool(new_state.get("last_err_code"))
        self.current_node.children.append(child)

        if not child.failed:
            self._swap_to(child)

        # 3) 终局
        if done_flag:
            # ★ 终局对齐：写回 & Backbone 同步
            self.agent.finished = True
            self.agent.answer = ans or ""
            self.agent.best_path = child.scratchpad
            self.agent.score = self._final_reward(self.agent.answer)
            self._sync_finish_backbone(child)
            total_reward += self.agent.score
            total_reward += self._stage_reward_delta(prev_stage_idx)
            return "", total_reward, True, self._info()

        # 4) 执行报错 → 反思修复
        if child.failed:
            if new_state.get("last_err_code"):
                self.current_node.state["last_err_code"] = new_state.get("last_err_code")
                self._transient_err_code = new_state.get("last_err_code")
            if self.external_reflection:
                obs_ref, done_ref, inner_r = self._enter_reflection(
                    self.current_node, action_obj, ob_text, attach_to=child
                )
                total_reward += inner_r
                total_reward += self._stage_reward_delta(prev_stage_idx)
                return ("" if done_ref else obs_ref), total_reward, done_ref, self._info()
            else:
                ref = agent._reflection_and_retry(
                    self.current_node,
                    action_obj,
                    ob_text,
                    max_ref=getattr(agent, "max_steps", 8),
                    failed_child=child,
                )
                if ref:
                    self._swap_to(ref)
                    if getattr(ref, "finished", False):
                        # ★ 终局对齐：写回 & Backbone 同步
                        self.agent.finished = True
                        self.agent.answer = getattr(ref, "answer", "")
                        self.agent.best_path = ref.scratchpad
                        self.agent.score = self._final_reward(self.agent.answer)
                        self._sync_finish_backbone(ref)
                        total_reward += self.agent.score
                        total_reward += self._stage_reward_delta(prev_stage_idx)
                        return "", total_reward, True, self._info()
                    obs, inner_done, inner_r = self._next_action_prompt_after_internal_thought()
                    total_reward += inner_r
                    total_reward += self._stage_reward_delta(prev_stage_idx)
                    return ("" if inner_done else obs), total_reward, inner_done, self._info()
                else:
                    # 分支失败：移除并 recover
                    st = agent.stage_mgr.stack[-1] if agent.stage_mgr.stack else None
                    if st and child in st.active_branches:
                        idx = st.active_branches.index(child)
                        st.active_branches.remove(child)
                        if st.branch_idx >= idx:
                            st.branch_idx = max(0, st.branch_idx - 1)
                    nxt = agent.stage_mgr.recover()
                    if not nxt:
                        agent.stopped = True
                        total_reward += self._stage_reward_delta(prev_stage_idx)
                        return "Observation: All search branches failed. (Terminated)", total_reward, True, self._info()
                    self.current_node = nxt
                    obs, inner_done, inner_r = self._next_action_prompt_after_internal_thought()
                    total_reward += inner_r
                    total_reward += self._stage_reward_delta(prev_stage_idx)
                    return ("" if inner_done else obs), total_reward, inner_done, self._info()

        # 5) 阶段预算 → tick/recover（可能自动切阶段/换分支）
        exhausted = (agent.stage_mgr.tick() <= 0)
        if exhausted:
            nxt = agent.stage_mgr.recover()
            if not nxt:
                agent.stopped = True
                total_reward += self._stage_reward_delta(prev_stage_idx)
                return "Observation: Stage budget exhausted, no solution found.", total_reward, True, self._info()
            self.current_node = nxt

        # 6) 继续：内部 Thought → 下个 Action prompt
        obs, inner_done, inner_r = self._next_action_prompt_after_internal_thought()
        total_reward += inner_r
        total_reward += self._stage_reward_delta(prev_stage_idx)
        return ("" if inner_done else obs), total_reward, inner_done, self._info()

    def close(self):
        try:
            import torch
            if hasattr(self.agent.llm, "model"):
                self.agent.llm.model.cpu()
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ---------------- 内部工具 ----------------

    def _final_reward(self, answer: str) -> float:
        """
        终局奖励 = max(EM, GPT-4 语义评分)
        - EM: 1.0 if EM(answer, gt) else 0.0
        - GPT: 调用 gpt4_score(question, gt, answer)，不做兜底/回退
        """
        if gpt4_score is None:
            raise RuntimeError("gpt4_eval.gpt4_score 不可用；请确认已安装 openai 并提供 OPENAI_API_KEY。")

        gt = self.cur_answer or ""
        # 计算两路分数
        em = 1.0 if EM(answer, gt) else 0.0
        gpt = float(gpt4_score(self.cur_question or "", gt, answer or ""))
        # 夹到 [0,1]，再取最大
        gpt = 0.0 if gpt < 0.0 else (1.0 if gpt > 1.0 else gpt)
        return em if em >= gpt else gpt

    def _next_action_prompt_after_internal_thought(self) -> Tuple[str, bool, float]:
        """
        生成 Thought 后返回 (下个 Action prompt, done, extra_reward)。
        若内部『反思』直接终局，done=True，并返回空 prompt 与最终奖励（交由上层 step 聚合 stage_reward 后返回）。
        """
        # 生成 Thought
        t = self.agent._call_llm(
            self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
            phase="thought",
        )
        t_norm = self._norm(t)
        if t_norm in self.agent.executed_thoughts:
            # 重复 Thought -> 标错 + 反思；反思可能直接终局
            self.current_node.state["last_err_code"] = "duplicate_thought"
            err_obs = self._safe_error("duplicate_thought")
            failed = SearchNode(
                copy.deepcopy(self.current_node.state),
                delta=f"Thought: {t}\nObservation: {err_obs}",
                depth=self.current_node.depth + 1,
                parent=self.current_node,
                backbone_log=self._stage_bb(),
            )
            failed.failed = True
            self.current_node.children.append(failed)
            if self.external_reflection:
                obs_ref, done_ref, inner_r = self._enter_reflection(
                    self.current_node,
                    {"name": "Thought", "args": {"text": str(t)}},
                    err_obs,
                    attach_to=failed,
                )
                # 这里直接把“外部反思 prompt”作为下一步 observation 交回上层
                return ("" if done_ref else obs_ref), done_ref, inner_r
            else:
                ref = self.agent._reflection_and_retry(
                    self.current_node,
                    {"name": "Thought", "args": {"text": str(t)}},
                    err_obs,
                    max_ref=getattr(self.agent, "max_steps", 8),
                    failed_child=failed,
                )
                if ref:
                    self._swap_to(ref)
                    if getattr(ref, "finished", False):
                        # ★ 终局对齐：写回 & Backbone 同步
                        self.agent.finished = True
                        self.agent.answer = getattr(ref, "answer", "")
                        self.agent.best_path = ref.scratchpad
                        self.agent.score = self._final_reward(self.agent.answer)
                        self._sync_finish_backbone(ref)
                        # 直接终局：返回 done=True 和最终奖励（上层会再加 stage 奖励）
                        return "", True, self.agent.score
                    # 未终局：继续生成新的 Thought
                    t = self.agent._call_llm(
                        self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
                        phase="thought",
                    )
                else:
                    # 无法修复：返回终止（无额外奖励）
                    return "Observation: duplicate thought could not be resolved. (Terminated)", True, 0.0

        # 记录 Thought
        self.agent.executed_thoughts.add(self._norm(t))
        if self.agent.stage_mgr.stack:
            self.agent.stage_mgr.stack[-1].executed_thoughts.add(self._norm(t))
        self.last_thought = str(t)

        # 返回下个 Action prompt
        prompt = self.agent._prompt(self.current_node.scratchpad + f"\nThought: {self.last_thought}",
                                    "action",
                                    self.current_node.state)
        return prompt, False, 0.0

    def _swap_to(self, node: SearchNode):
        """原子切换活动分支（GraphAgent._swap_branch 内部可能触发阶段自动切换）。"""
        st = self.agent._stage_of(self.current_node)
        self.agent._swap_branch(st, self.current_node, node)
        self.current_node = node

    def _cur_stage_idx(self) -> Optional[int]:
        if not self.agent.stage_mgr.stack:
            return None
        return getattr(self.agent.stage_mgr.stack[-1], "k", None)

    def _stage_bb(self) -> str:
        if not self.agent.stage_mgr.stack:
            return ""
        st = self.agent.stage_mgr.stack[-1]
        return (st.static_backbone + st.dynamic_log)

    def _safe_error(self, code: str) -> str:
        if hasattr(self.agent, "_error"):
            try:
                return self.agent._error(code)
            except Exception:
                pass
        return f"ERROR: {code}"

    def _load_graph_cfg(self, base_path: Optional[str]):
        if not base_path:
            return None
        cfg_py = os.path.join(base_path, "graph_config.py")
        if not os.path.isfile(cfg_py):
            return None
        spec = importlib.util.spec_from_file_location("graph_config", cfg_py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore
        return mod

    def _stage_reward_delta(self, prev_idx: Optional[int]) -> float:
        """对比本 step 开始与结束的 stage idx，若变化则给一次 stage 奖励。覆盖 _swap_branch 自动换阶段与 recover 场景。"""
        if self.stage_reward <= 0:
            return 0.0
        cur_idx = self._cur_stage_idx()
        if prev_idx is None or cur_idx is None:
            return 0.0
        return self.stage_reward if cur_idx != prev_idx else 0.0

    def _info(self) -> Dict[str, Any]:
        """统一返回当前阶段/分支/预算/状态信息（避免运行时缺失）。"""
        info: Dict[str, Any] = {}
        sm = getattr(self.agent, "stage_mgr", None)
        info["finished"] = bool(getattr(self.agent, "finished", False))
        info["stopped"] = bool(getattr(self.agent, "stopped", False))
        info["answer"] = getattr(self.agent, "answer", "")
        info["score"] = float(getattr(self.agent, "score", 0.0))
        # 仅在当前步抛出一次错误码（若无一次性错误码，则回退到当前节点 state）
        code_once = self._transient_err_code
        if code_once is None and self.current_node:
            code_once = self.current_node.state.get("last_err_code")
        info["last_err_code"] = code_once
        # 读后即清空，避免下一步重复扣罚
        self._transient_err_code = None
        info["phase"] = getattr(self, "phase", "action")
        info["reflection_attempt"] = int(getattr(self, "_ref_attempt", 0))

        if sm and sm.stack:
            st = sm.stack[-1]
            info.update({
                "stage_index": getattr(st, "k", None),
                "stage_count": len(sm.stack),
                "stage_hint": getattr(st, "stage_hint", ""),
                "milestone": (getattr(st, "milestone", {}) or {}).get("cur") if hasattr(st, "milestone") else None,
                "branch_idx": getattr(st, "branch_idx", None),
                "branches": len(getattr(st, "active_branches", []) or []),
                "budget_current": getattr(st, "branch_budget", {}).get(self.current_node, None) if self.current_node else None,
            })
        else:
            info.update({
                "stage_index": None, "stage_count": 0, "stage_hint": "", "milestone": None,
                "branch_idx": None, "branches": 0, "budget_current": None
            })
        return info

    # === 仅用于把 policy 的两行反思里提取第一段 JSON，逻辑与 GraphAgent 中一致（用于日志回显，不参与解析） ===
    @staticmethod
    def _extract_json_block(txt: str) -> Optional[str]:
        stack, start = [], None
        for i, ch in enumerate(str(txt)):
            if ch == "{":
                if not stack:
                    start = i
                stack.append("{")
            elif ch == "}":
                if stack:
                    stack.pop()
                if not stack and start is not None:
                    return txt[start : i + 1]
        return None

    def _enter_reflection(
        self,
        node: SearchNode,
        fail_action: dict,
        fail_obs: str,
        attach_to: Optional[SearchNode] = None,
    ) -> Tuple[str, bool, float]:
        """
        外部化反思的入口：保留 GraphAgent._reflection_and_retry 的预算/提示语义，
        只是把 LLM 生成的“反思两行”交给 policy。
        attach_to 指定反思结果应挂接的节点（默认为失败发生处）。
        返回 (obs, done, extra_reward)。extra_reward 一律 0，由 step 统一加 stage 奖励。
        """
        # 与原逻辑一致：先扣一次阶段预算
        ret = self.agent.stage_mgr.tick()
        if ret <= 0:
            # 预算耗尽时交给 recover（与原逻辑一致）
            nxt = self.agent.stage_mgr.recover()
            if not nxt:
                self.agent.stopped = True
                return "Observation: reflection budget exhausted, no solution found.", True, 0.0
            self.current_node = nxt
            # 预算用尽→中止反思，切回 action
            self.phase = "action"
            self._ref_ctx = None
            obs, inner_done, inner_r = self._next_action_prompt_after_internal_thought()
            return ("" if inner_done else obs), inner_done, inner_r

        # 切到反思阶段并保存上下文
        self.phase = "reflection"
        self._ref_ctx = {
            "node": node,
            "fail_action": fail_action,
            "fail_obs": fail_obs,
            "attach_to": attach_to,
        }
        self._ref_attempt += 1

        # 用原生的反思提示模板（**不**再调用 LLM；交给 policy 回答）
        rprompt = self.agent._reflection_text_prompt(node, fail_action, fail_obs, self._ref_attempt)
        return rprompt, False, 0.0

    # ---------- NEW: 终局骨干同步（与 GraphAgent.run 完全一致） ----------
    def _sync_finish_backbone(self, node: SearchNode) -> None:
        """把最后一步 delta 追入 static_backbone 并裁剪，避免和 run() 语义漂移。"""
        try:
            st = self.agent.stage_mgr.stack[-1]
            lim_tok = getattr(self.agent.stage_mgr, "_ctx_limit", MAX_BACKBONE_CHARS)
            cpt = float(getattr(self.agent.stage_mgr, "_avg_chars_per_tok", 3.5))
            char_budget = int(max(lim_tok * cpt, lim_tok))
            st.static_backbone = (st.static_backbone + (node.delta or ""))[-char_budget:]
            st.static_backbone = self.agent.stage_mgr._trim_to_token_limit(st.static_backbone, lim_tok)
        except Exception:
            # 同步失败不应影响流程
            pass


"""
使用说明（示例）：

1) 构造环境（使用你仓库的 LLM Factory - llama 3.1）：
------------------------------------------------
from tot.env.rl_env import TotEnv
env = TotEnv(
    dataset_name="goodreads",
    llm_config={"preset": "llama31"},  # 你 llm_factory 支持的预设名；无需硬编码路径
    eval_mode="exact",
    stage_reward=0.0,  # 保持与 run 等价；如需“进入新 stage 给奖励”，可设为 >0
)

2) 采样一个任务并拿到首个 Action prompt：
-----------------------------------------
obs, r, done, info = env.reset()  # obs 是完整的 Action 阶段 prompt（含最新 Thought）

3) 让策略模型（如 TRL 的 PPO）根据 obs 生成一个 JSON 字符串动作：
--------------------------------------------------------------
action = model.generate_json(obs)  # 伪代码：你会用 TRL 的 generate 完成
next_obs, reward, done, info = env.step(action)

4) 循环到 done=True；reward 默认仅在终局给 0/1（Exact-Match）。如你传了 stage_reward>0，
   每次自动进入新 stage 时也会给一次中间奖励（保持可选，不影响复刻一致性）。

5) 结束后清理（可选）：
----------------------
env.close()

与 TRL 对接要点：
- 你把 env.reset() 返回的字符串 prompt 喂给 policy（LLM），令其“只输出一个 JSON”。
- env.step(action_json) 会执行/反思/切换分支/推进阶段，返回下一个 prompt。
- TRL 的 reward_fn 中，直接用 env.step 的 reward 即可（你也可以自定义混合奖励）。
"""

