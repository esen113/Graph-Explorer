# -*- coding: utf-8 -*-
"""
Faithful RL wrapper for ToT GraphAgent with exact behavior mirroring GraphAgent.run.

【变更要点（无开关，固定“Action → 记到上一条 Thought”范式）】
- 环境不再在“下一条 Thought”发放镜像奖励；Thought 步的即时 reward 恒为 0。
- Action 步按原逻辑计算即时奖励（终局 EM/GPT-4 分 + 阶段奖励增量）；只将该值放入 info['last_action_reward']。
- 奖励的“转记给上一条 Thought”由评测/训练脚本（eval_rl_env.py）完成；环境层不参与转记。

【保持不变】
- external_thought=True 时：Thought 也暴露给 policy；环境仅做“拼接与调用”GraphAgent 现有接口。
- 反思（Reflection）、分支切换、阶段推进与预算管理，全部调用 GraphAgent 既有方法。
- external_thought=False 时，行为与旧版保持一致：环境内部生成 Thought，再进入 Action。

Observation:
  - external_thought=True : Thought-phase prompt（要求 policy 输出一行 Thought 文本）
  - external_thought=False: Action-phase prompt（要求 policy 输出一个 JSON）

Action:
  - phase == "thought"     : policy 输出 Thought 文本（字符串）
  - phase == "action"      : policy 输出 JSON（字符串或 dict，经 GraphAgent._parse_action 解析）
  - phase == "reflection"  : policy 输出“反思两行 + 纠正 JSON”，解析仍经 GraphAgent 现有解析器

Reward:
  - action 步：与原来一致（终局 EM/GPT-4 分 + 本步阶段奖励增量）
  - thought 步：恒为 0（把 action 的奖励在训练侧转记到上一条 thought）
"""

import os
import json
import copy
import importlib.util
import random
import hashlib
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
    external_thought=True 时把 Thought 外露给 policy；其它逻辑仍严格调用 GraphAgent 现有方法。

    - reset():
        _hard_reset -> Planner(可选) -> StageDetector -> start_stage
        若 external_thought=True: 返回 Thought-phase prompt
        否则：内部生成 Thought -> 返回 Action-phase prompt
    - step(action):
        若 phase="thought": 视 action 为“Thought 文本”，做重复检测/必要时进入反思；成功则转入 Action-phase prompt
        若 phase="action": 解析 JSON -> _exec_single -> 反思/分支/阶段推进 -> 返回下一个 prompt（取决于 external_thought）
        若 phase="reflection": 解析两行反思 + JSON -> _exec_single -> 如未终局按 external_thought 返回下一 prompt

    【奖励策略】（固定，无开关）
      • Thought 步：reward 恒为 0。
      • Action / Reflection 步：按原逻辑计算即时奖励并返回；此外把该值放到 info['last_action_reward']。
      • 把 Action 奖励转记到“上一条 Thought”的工作由上层训练脚本完成（见 eval_rl_env.py）。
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
        external_thought: bool = True,  # 默认对外暴露 Thought
    ):
        # 路径与数据集
        self.dataset_name = dataset_name
        if path is None and dataset_name is not None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            path = os.path.join(base_dir, "data", dataset_name)
        self.data_path = path

        # LLM：优先外部 llm；否则用 llm_factory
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

        # 构造 GraphAgent
        self.agent = GraphAgent(llm, args, prompt_tmpl)
        if not hasattr(self.agent, "args"):
            setattr(self.agent, "args", args)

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
        self.cur_qid: str = ""

        # 相位控制
        self.external_reflection = bool(external_reflection)
        self.external_thought = bool(external_thought)
        self.phase = "action"       # "thought" | "action" | "reflection_thought" | "reflection_action" （reset 时会重置）
        self._ref_ctx = None        # {"node", "fail_action", "fail_obs", "attach_to"}
        self._ref_attempt = 0

        # 错误码一次性抛出
        self._transient_err_code = None

        # 仅保留“最近一次 action 的总奖励”（方便 info 查看）
        self._last_action_reward_for_info: float = 0.0

        # 复用 GraphAgent 模块内 _norm
        self._norm = GA_NORM

        # ---- sampling cursor (for sequence/epoch) ----
        self._seq_seen: int = 0     # 当前 epoch 已发出的样本数
        self._epoch_idx: int = 0    # 已完成的 epoch 次数

    # ---------------- 外部接口 ----------------

    def reset(
        self,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        sample: str = "random",
        qid: Optional[str] = None,
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        """开启新 episode。根据 external_thought 返回 thought 或 action 阶段的首个 prompt。"""
        # 采样题目
        self.cur_qid = str(qid) if qid else ""
        if question is None or answer is None:
            if not self.dataset:
                raise RuntimeError("No QA available. Provide question/answer or prepare dataset.")
            if sample == "epoch":
                n = len(self.dataset)
                if n > 1 and (self._seq_seen % n == 0):
                    # 每个 epoch 开始处打乱一次（首次 _seq_seen=0 也会打乱）
                    random.shuffle(self.dataset)
                    self._epoch_idx += 1
                qa = self.dataset.pop(0); self.dataset.append(qa)
                self._seq_seen += 1
            elif sample == "sequence":
                qa = self.dataset.pop(0); self.dataset.append(qa)
                self._seq_seen += 1
            else:
                qa = random.choice(self.dataset)
            question, answer = qa.get("question", ""), qa.get("answer", "")
            if not self.cur_qid:
                raw_qid = qa.get("id") or qa.get("qid")
                if not raw_qid:
                    raw = (question + "\n" + answer).encode("utf-8")
                    raw_qid = hashlib.sha1(raw).hexdigest()[:12]
                self.cur_qid = str(raw_qid)

        self.cur_question, self.cur_answer = question, answer
        if not self.cur_qid:
            raw = (self.cur_question + "\n" + self.cur_answer).encode("utf-8")
            self.cur_qid = hashlib.sha1(raw).hexdigest()[:12]

        # 清理跨 episode 状态
        self.phase = "thought" if self.external_thought else "action"
        self._ref_ctx = None
        self._ref_attempt = 0
        self._last_action_reward_for_info = 0.0

        # 硬重置 + 注入 Q/GT
        self.agent._hard_reset()
        self.agent.question = question
        self.agent.key = answer
        if hasattr(self.agent, "_planner_injected"):
            delattr(self.agent, "_planner_injected")

        # Planner（可选）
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
                    extra={"max_combo": _max_combo, "max_hops": _max_hops},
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

        # === external_thought 模式：直接返回 Thought 提示 ===
        if self.external_thought:
            obs = self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state)
            return obs, 0.0, False, self._info()

        # === 旧模式：环境内部先生成一个 Thought，再返回 Action 提示（保持与旧逻辑一致） ===
        thought = self.agent._call_llm(
            self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
            phase="thought",
        )
        t_norm = self._norm(thought)
        if t_norm in self.agent.executed_thoughts:
            # 起手重复 Thought -> 标错并反思（完全复用 GraphAgent 的错误与反思逻辑）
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
                        self.agent.finished = True
                        self.agent.answer = getattr(ref, "answer", "")
                        self.agent.best_path = ref.scratchpad
                        self.agent.score = self._final_reward(self.agent.answer)
                        self._sync_finish_backbone(ref)
                        r_final = self.agent.score
                        r_final += self._stage_reward_delta(None)
                        return "Final answer: " + (self.agent.answer or ""), r_final, True, self._info()
                    # 否则继续 Thought
                    thought = self.agent._call_llm(
                        self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
                        phase="thought",
                    )
                else:
                    return "No valid thought. Terminated.", 0.0, True, self._info()

        self.agent.executed_thoughts.add(self._norm(thought))
        if self.agent.stage_mgr.stack:
            self.agent.stage_mgr.stack[-1].executed_thoughts.add(self._norm(thought))
        self.last_thought = str(thought)

        obs = self.agent._prompt(self.current_node.scratchpad + f"\nThought: {self.last_thought}",
                                 "action",
                                 self.current_node.state)
        return obs, 0.0, False, self._info()

    def step(self, action_or_text: Union[str, Dict[str, Any]]) -> Tuple[str, float, bool, Dict[str, Any]]:
        """执行一轮：解析/执行/反思/阶段推进，并按 external_thought 决定下一个 prompt 类型。"""
        assert self.current_node is not None, "请先调用 reset()。"
        agent = self.agent

        # 计算阶段奖励的“前态”
        prev_stage_idx = self._cur_stage_idx()

        # ====== ① Thought 相位：把 policy 的文本当作 Thought（不做任何新逻辑，只复用现有的去重/反思流程） ======
        if self.external_thought and self.phase == "thought":
            # 无镜像：Thought 步奖励恒为 0
            total_reward = 0.0
            obs, done, _ = self._consume_external_thought(str(action_or_text))
            return ("" if done else obs), total_reward, done, self._info()

        # ====== ② 反思相位（分为 thought 与 action 两步） ======
        # === reflection_thought ===
        if self.external_reflection and self.phase == "reflection_thought":
            th = self.agent._sanitize_thought_output(str(action_or_text))
            if not self._ref_ctx:
                self._ref_ctx = {}
            self._ref_ctx["prev_reflection_thought"] = th
            node = (self._ref_ctx or {}).get("node", self.current_node)
            fail_action = (self._ref_ctx or {}).get("fail_action", {})
            fail_obs = (self._ref_ctx or {}).get("fail_obs", "")
            obs_act = self.agent._reflection_action_prompt(node, fail_action, fail_obs, self._ref_attempt, th)
            self.phase = "reflection_action"
            return obs_act, 0.0, False, self._info()

        # === reflection_action ===
        if self.external_reflection and self.phase == "reflection_action":
            ctx = self._ref_ctx or {}
            node = ctx.get("node", self.current_node)
            parent_ref = ctx.get("attach_to") or node

            if isinstance(action_or_text, dict):
                raw_json_text = json.dumps(action_or_text, ensure_ascii=False)
            else:
                raw_json_text = str(action_or_text)
            try:
                new_a = self.agent._parse_action(raw_json_text)
            except Exception:
                err_obs = "parse error: Could not parse your JSON."
                node.state["last_err_code"] = "parse"
                self._transient_err_code = "parse"
                obs_ref, done_ref, inner_r = self._enter_reflection(
                    node, {"_raw_aline": raw_json_text, "_error": "parse_in_reflection"}, err_obs,
                    attach_to=ctx.get("attach_to"),
                )
                total_reward = float(inner_r or 0.0) + self._stage_reward_delta(prev_stage_idx)
                self._last_action_reward_for_info = total_reward
                return ("" if done_ref else obs_ref), total_reward, done_ref, self._info()

            new_state = copy.deepcopy(node.state)
            ob2, dn2, an2, _, progress, _ = self.agent._exec_single(new_a, new_state)
            self.agent._log("observation", str(ob2))

            stage = self.agent.stage_mgr.stack[-1]
            th_line = (ctx.get("prev_reflection_thought") or "").strip()
            json_line = self._extract_json_block(raw_json_text) or json.dumps(new_a, ensure_ascii=False)
            child = SearchNode(
                new_state,
                delta=f"{th_line}\nAction: {json_line}\nObservation: {ob2}",
                depth=parent_ref.depth + 1,
                parent=parent_ref,
                backbone_log=stage.static_backbone + stage.dynamic_log,
            )
            child.last_action = new_a
            child.finished = bool(dn2)
            child.answer = an2
            child.failed = bool(new_state.get("last_err_code"))
            parent_ref.children.append(child)
            if not child.failed:
                self._swap_to(child)

            if dn2:
                self.agent.finished = True
                self.agent.answer = an2 or ""
                self.agent.best_path = child.scratchpad
                self.agent.score = self._final_reward(self.agent.answer)
                self._sync_finish_backbone(child)
                total_reward = self.agent.score + self._stage_reward_delta(prev_stage_idx)
                self._last_action_reward_for_info = total_reward
                # 清理反思上下文
                self._ref_ctx = None
                return "", total_reward, True, self._info()

            if child.failed:
                if new_state.get("last_err_code"):
                    node.state["last_err_code"] = new_state.get("last_err_code")
                    self._transient_err_code = new_state.get("last_err_code")
                obs_ref, done_ref, inner_r = self._enter_reflection(node, new_a, ob2, attach_to=child)
                total_reward = float(inner_r or 0.0) + self._stage_reward_delta(prev_stage_idx)
                self._last_action_reward_for_info = total_reward
                return ("" if done_ref else obs_ref), total_reward, done_ref, self._info()

            obs, inner_done, inner_r = self._next_prompt_after_internal_ops()
            total_reward = float(inner_r or 0.0) + self._stage_reward_delta(prev_stage_idx)
            self._last_action_reward_for_info = total_reward
            # 反思修正成功且未终局：归位相位，并清理上下文
            if not self.external_thought:
                self.phase = "action"
            self._ref_ctx = None
            return ("" if inner_done else obs), total_reward, inner_done, self._info()

        # ====== ③ Action 相位 ======
        total_reward = 0.0
        # 解析 action JSON（或直接使用 dict），调用 GraphAgent 现有解析器
        try:
            if isinstance(action_or_text, dict):
                action_obj = action_or_text
            else:
                action_obj = agent._parse_action(action_or_text)
        except Exception as e:
            err_obs = "parse error: Could not parse your JSON."
            self.current_node.state["last_err_code"] = "parse"
            self._transient_err_code = "parse"
            failed = SearchNode(
                copy.deepcopy(self.current_node.state),
                delta=(
                    f"Thought: {self.last_thought}\nAction: {action_or_text}\nObservation: {err_obs}"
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
                    {"_raw_aline": action_or_text, "_error": str(e)},
                    err_obs,
                    attach_to=failed,
                )
                total_reward += float(inner_r or 0.0)
                total_reward += self._stage_reward_delta(prev_stage_idx)
                self._last_action_reward_for_info = total_reward
                return ("" if done_ref else obs_ref), total_reward, done_ref, self._info()
            else:
                ref = agent._reflection_and_retry(
                    self.current_node,
                    {"_raw_aline": action_or_text, "_error": str(e)},
                    err_obs,
                    max_ref=getattr(agent, "max_steps", 8),
                    failed_child=failed,
                )
                if ref:
                    self._swap_to(ref)
                    if getattr(ref, "finished", False):
                        agent.finished = True
                        agent.answer = getattr(ref, "answer", "")
                        agent.best_path = ref.scratchpad
                        agent.score = self._final_reward(agent.answer)
                        self._sync_finish_backbone(ref)
                        total_reward += agent.score
                        total_reward += self._stage_reward_delta(prev_stage_idx)
                        self._last_action_reward_for_info = total_reward
                        return "", total_reward, True, self._info()
                    # 未终局：进入下一轮 thought 或内部 thought
                    obs, inner_done, inner_r = self._next_prompt_after_internal_ops()
                    total_reward += float(inner_r or 0.0)
                    total_reward += self._stage_reward_delta(prev_stage_idx)
                    self._last_action_reward_for_info = total_reward
                    return ("" if inner_done else obs), total_reward, inner_done, self._info()
                else:
                    nxt = agent.stage_mgr.recover()
                    if not nxt:
                        agent.stopped = True
                        total_reward += self._stage_reward_delta(prev_stage_idx)
                        self._last_action_reward_for_info = total_reward
                        return "Observation: parse error could not be resolved. (Terminated)", total_reward, True, self._info()
                    self.current_node = nxt
                    obs, inner_done, inner_r = self._next_prompt_after_internal_ops()
                    total_reward += float(inner_r or 0.0)
                    total_reward += self._stage_reward_delta(prev_stage_idx)
                    self._last_action_reward_for_info = total_reward
                    return ("" if inner_done else obs), total_reward, inner_done, self._info()

        # 执行动作（完全复用 _exec_single）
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

        # 终局
        if done_flag:
            agent.finished = True
            agent.answer = ans or ""
            agent.best_path = child.scratchpad
            agent.score = self._final_reward(agent.answer)
            self._sync_finish_backbone(child)
            total_reward += agent.score
            total_reward += self._stage_reward_delta(prev_stage_idx)
            self._last_action_reward_for_info = total_reward
            return "", total_reward, True, self._info()

        # 执行报错 → 反思修复
        if child.failed:
            if new_state.get("last_err_code"):
                self.current_node.state["last_err_code"] = new_state.get("last_err_code")
                self._transient_err_code = new_state.get("last_err_code")
            if self.external_reflection:
                obs_ref, done_ref, inner_r = self._enter_reflection(
                    self.current_node, action_obj, ob_text, attach_to=child
                )
                total_reward += float(inner_r or 0.0)
                total_reward += self._stage_reward_delta(prev_stage_idx)
                self._last_action_reward_for_info = total_reward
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
                        agent.finished = True
                        agent.answer = getattr(ref, "answer", "")
                        agent.best_path = ref.scratchpad
                        agent.score = self._final_reward(agent.answer)
                        self._sync_finish_backbone(ref)
                        total_reward += agent.score
                        total_reward += self._stage_reward_delta(prev_stage_idx)
                        self._last_action_reward_for_info = total_reward
                        return "", total_reward, True, self._info()
                    obs, inner_done, inner_r = self._next_prompt_after_internal_ops()
                    total_reward += float(inner_r or 0.0)
                    total_reward += self._stage_reward_delta(prev_stage_idx)
                    self._last_action_reward_for_info = total_reward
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
                        self._last_action_reward_for_info = total_reward
                        return "Observation: All search branches failed. (Terminated)", total_reward, True, self._info()
                    self.current_node = nxt
                    obs, inner_done, inner_r = self._next_prompt_after_internal_ops()
                    total_reward += float(inner_r or 0.0)
                    total_reward += self._stage_reward_delta(prev_stage_idx)
                    self._last_action_reward_for_info = total_reward
                    return ("" if inner_done else obs), total_reward, inner_done, self._info()

        # 阶段预算 → tick/recover（可能自动切阶段/换分支）
        exhausted = (agent.stage_mgr.tick() <= 0)
        if exhausted:
            nxt = agent.stage_mgr.recover()
            if not nxt:
                agent.stopped = True
                total_reward += self._stage_reward_delta(prev_stage_idx)
                self._last_action_reward_for_info = total_reward
                return "Observation: Stage budget exhausted, no solution found.", total_reward, True, self._info()
            self.current_node = nxt

        # 继续：进入下一轮（external_thought 决定返回 thought 还是 action 提示）
        obs, inner_done, inner_r = self._next_prompt_after_internal_ops()
        total_reward += float(inner_r or 0.0)
        total_reward += self._stage_reward_delta(prev_stage_idx)
        self._last_action_reward_for_info = total_reward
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
        - GPT: 调用 gpt4_score(question, gt, answer)
        """
        if gpt4_score is None:
            raise RuntimeError("gpt4_eval.gpt4_score 不可用；请确认已安装 openai 并提供 OPENAI_API_KEY。")

        gt = self.cur_answer or ""
        em = 1.0 if EM(answer, gt) else 0.0
        gpt = float(gpt4_score(self.cur_question or "", gt, answer or ""))
        gpt = 0.0 if gpt < 0.0 else (1.0 if gpt > 1.0 else gpt)
        return em if em >= gpt else gpt

    # === external_thought=True：消费外部 Thought 文本（完全复用原有去重/反思逻辑） ===
    def _consume_external_thought(self, thought_text: str) -> Tuple[str, bool, float]:
        t = str(thought_text or "")
        t_norm = self._norm(t)

        # 重复 Thought -> 标错 + 反思（逻辑与 _next_action_prompt_after_internal_thought 一致）
        if t_norm in self.agent.executed_thoughts:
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
                # Thought 步奖励恒为 0
                return ("" if done_ref else obs_ref), done_ref, 0.0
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
                        self.agent.finished = True
                        self.agent.answer = getattr(ref, "answer", "")
                        self.agent.best_path = ref.scratchpad
                        self.agent.score = self._final_reward(self.agent.answer)
                        self._sync_finish_backbone(ref)
                        return "", True, self.agent.score
                    self.phase = "thought"
                    prompt = self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state)
                    return prompt, False, 0.0
                else:
                    return "Observation: duplicate thought could not be resolved. (Terminated)", True, 0.0

        # 记录 Thought，并切换到 Action 相位
        self.agent.executed_thoughts.add(t_norm)
        if self.agent.stage_mgr.stack:
            self.agent.stage_mgr.stack[-1].executed_thoughts.add(t_norm)
        self.last_thought = str(t)
        self.phase = "action"

        # 返回下个 Action prompt
        prompt = self.agent._prompt(self.current_node.scratchpad + f"\nThought: {self.last_thought}",
                                    "action",
                                    self.current_node.state)
        return prompt, False, 0.0

    # === 根据 external_thought 决定“内部操作后的下一步提示” ===
    def _next_prompt_after_internal_ops(self) -> Tuple[str, bool, float]:
        """
        - external_thought=True : 返回 thought-phase prompt（不在环境内部生成 Thought）
        - external_thought=False: 兼容旧逻辑，生成 Thought 后再返回 action-phase prompt
        """
        if self.external_thought:
            self.phase = "thought"
            prompt = self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state)
            return prompt, False, 0.0
        else:
            return self._next_action_prompt_after_internal_thought()

    def _next_action_prompt_after_internal_thought(self) -> Tuple[str, bool, float]:
        """
        （兼容旧逻辑）内部生成 Thought，随后返回下个 Action prompt。
        若内部『反思』直接终局，done=True，并返回最终奖励（上层会再加阶段奖励）。
        """
        t = self.agent._call_llm(
            self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
            phase="thought",
        )
        t_norm = self._norm(t)
        if t_norm in self.agent.executed_thoughts:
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
                return ("" if done_ref else obs_ref), done_ref, float(inner_r or 0.0)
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
                        self.agent.finished = True
                        self.agent.answer = getattr(ref, "answer", "")
                        self.agent.best_path = ref.scratchpad
                        self.agent.score = self._final_reward(self.agent.answer)
                        self._sync_finish_backbone(ref)
                        return "", True, self.agent.score
                    t = self.agent._call_llm(
                        self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
                        phase="thought",
                    )
                else:
                    return "Observation: duplicate thought could not be resolved. (Terminated)", True, 0.0

        self.agent.executed_thoughts.add(t_norm)
        if self.agent.stage_mgr.stack:
            self.agent.stage_mgr.stack[-1].executed_thoughts.add(t_norm)
        self.last_thought = str(t)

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
        """对比本 step 开始与结束的 stage idx，若变化则给一次阶段奖励。覆盖 _swap_branch 自动换阶段与 recover 场景。"""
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
        code_once = self._transient_err_code
        if code_once is None and self.current_node:
            code_once = self.current_node.state.get("last_err_code")
        info["last_err_code"] = code_once
        self._transient_err_code = None
        info["phase"] = getattr(self, "phase", "action")
        info["reflection_attempt"] = int(getattr(self, "_ref_attempt", 0))
        info["last_action_reward"] = float(getattr(self, "_last_action_reward_for_info", 0.0))
        # 为兼容旧日志字段，保持存在但恒为 0.0
        info["mirrored_reward_for_last_thought"] = 0.0
        info["dataset_qid"] = getattr(self, "cur_qid", None)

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
        # 扣阶段预算，与旧逻辑一致
        ret = self.agent.stage_mgr.tick()
        if ret <= 0:
            nxt = self.agent.stage_mgr.recover()
            if not nxt:
                self.agent.stopped = True
                return "Observation: reflection budget exhausted, no solution found.", True, 0.0
            self.current_node = nxt
            self.phase = "action" if not self.external_thought else "thought"
            self._ref_ctx = None
            obs, inner_done, inner_r = self._next_prompt_after_internal_ops()
            return ("" if inner_done else obs), inner_done, float(inner_r or 0.0)

        # 拆分反思——先发 Thought-only 提示
        self.phase = "reflection_thought"
        self._ref_ctx = {
            "node": node,
            "fail_action": fail_action,
            "fail_obs": fail_obs,
            "attach_to": attach_to,
        }
        self._ref_attempt += 1

        rprompt_th = self.agent._reflection_thought_prompt(node, fail_action, fail_obs, self._ref_attempt)
        return rprompt_th, False, 0.0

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
            pass

