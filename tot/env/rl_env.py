# -*- coding: utf-8 -*-
"""
Minimal, faithful RL environment wrapper of ToT GraphAgent.

- 完全复用 GraphAgent / Planner / StageDetector / StageManager / 反思 / 多分支 逻辑
- Observation = 当前 Action 阶段完整 prompt（含最新 Thought 与上下文）
- Action = 模型输出的 JSON 字符串（环境用 GraphAgent._parse_action 解析并执行）
- Reward = 默认仅终局 Exact-Match（与 run 保持一致）；可选每次进入新 stage 给予中间奖励（默认 0）
- 兼容 HuggingFace TRL（字符串 prompt -> 生成 JSON -> 环境 step -> 奖励）

用法举例见文件底部 docstring。
"""

import os
import json
import copy
import importlib.util
from typing import Any, Dict, Optional, Tuple, List

# === 复用现有 ToT 模块（不要复制逻辑） ===
from tot.agent.GraphAgent import GraphAgent, EM  # EM: exact match helper（项目里已有）
from tot.agent.search_node import SearchNode
from tot.agent.stage_detector import StageDetectorSteps
from tot.planner.plan_driver_strong import plan_strong_for_question, inject_boot_log

# 可选语义评分（不要求一定存在）
try:
    from gpt4_eval import gpt4_score
except Exception:
    gpt4_score = None

# 可选：索引检索器（若你的 GraphAgent 在构造时未自动注入）
try:
    from tot.agent.retriever import Retriever as IndexRetriever
except Exception:
    IndexRetriever = None


def _norm(s: str) -> str:
    """与 EM 一致的宽松标准化（兜底）。优先用项目自带 EM 进行最终比较。"""
    if s is None:
        return ""
    return " ".join(str(s).lower().split())


class TotEnv:
    """
    完整复刻 GraphAgent.run 的强化学习环境封装。
    - 支持从数据集随机抽题，或外部传入 question/answer
    - 严格复用 GraphAgent 的 prompt/解析/执行/反思/阶段管理/分支切换
    - 每个 step 等价于： (内部先生成 Thought) -> 等待外部 Action(JSON) -> 执行 -> 反思/分支/阶段推进 -> 返回下一个 Action prompt
    """

    def __init__(
        self,
        dataset_name: Optional[str] = None,
        path: Optional[str] = None,
        # LLM：优先接收外部已构造的 llm；否则用 llm_config 走你仓库的 llm_factory
        llm: Optional[Any] = None,
        llm_config: Optional[Dict[str, Any]] = None,
        # GraphAgent args（与 CLI 保持一致；这里不给默认硬编码，全部可传入）
        args: Optional[Any] = None,
        # prompt 模板：从项目 prompts 取，zero_shot=True 用零样例模板
        zero_shot: bool = False,
        # 是否在 reset() 时运行 Planner 并注入日志（与 run.py 一致）
        use_planner: bool = True,
        # 评估模式：exact / gpt4
        eval_mode: str = "exact",
        # 可选中间奖励：每进入新 stage 的奖励值；默认 0 以完全等价原 run 行为
        stage_reward: float = 0.0,
        # 当你需要外部自定义数据（不走 data.json）
        qa_override: Optional[List[Dict[str, str]]] = None,
    ):
        # --- 路径与数据集 ---
        self.dataset_name = dataset_name
        if path is None and dataset_name is not None:
            # 默认路径：tot/data/<dataset_name>
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            path = os.path.join(base_dir, "data", dataset_name)
        self.data_path = path

        # --- LLM 初始化：优先用传入 llm，其次用 llm_config 调 llm_factory（llama 3.1） ---
        if llm is None:
            if llm_config is None:
                llm_config = {}
            # 约定：你的 llm_factory 支持 "llama31" 预设，不做硬编码路径
            from tot.llm_factory import get_llm
            preset = llm_config.get("preset", "llama31")
            llm = get_llm(preset, **{k: v for k, v in llm_config.items() if k != "preset"})

        # --- prompt 模板 ---
        from tot.prompts.graph_prompts import graph_agent_prompt, graph_agent_prompt_zeroshot
        prompt_tmpl = graph_agent_prompt_zeroshot if zero_shot else graph_agent_prompt

        # --- GraphAgent 参数：不硬编码，优先用外部 args；否则最小化填充 ---
        if args is None:
            class _Args:  # 简单 Namespace；只放 GraphAgent 必需参数
                pass
            args = _Args()
            setattr(args, "dataset", dataset_name or "")
            setattr(args, "path", self.data_path or "")
            setattr(args, "eval_mode", eval_mode)
            # 以下不给死值，若调用方需要，可在外部构造 args 传进来
            # 例如：max_steps / stage_budget / temperature / max_combo / max_hops 等

        # 写回 eval_mode（便于后续奖励计算）
        setattr(args, "eval_mode", eval_mode)

        # --- 构造 GraphAgent（内部会加载 graph.json / 初始化 StageManager 等）---
        self.agent = GraphAgent(llm, args, prompt_tmpl)

        # --- 如需注入检索器（若你的 GraphAgent 未自动注入）---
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
                    # 索引缺失时允许继续（RetrieveNode 将给出错误观测，保持与原逻辑一致）
                    pass

        # --- 数据集加载（如未提供 qa_override）---
        self.dataset: List[Dict[str, str]] = []
        if qa_override is not None:
            self.dataset = qa_override
        elif self.data_path:
            data_file = os.path.join(self.data_path, "data.json")
            if os.path.isfile(data_file):
                try:
                    import jsonlines
                    with jsonlines.open(data_file, "r") as reader:
                        for obj in reader:
                            self.dataset.append(obj)
                except Exception:
                    # 兼容原始 JSONL 文本
                    with open(data_file, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                self.dataset.append(json.loads(line))

        # --- 运行时变量 ---
        self.current_node: Optional[SearchNode] = None
        self.last_thought: str = ""
        self.cur_question: str = ""
        self.cur_answer: str = ""
        self.stage_reward = float(stage_reward)
        self._prev_stage_idx: Optional[int] = None  # 用于判断是否进入新 stage

    # ========== 外部接口：reset / step / close ==========

    def reset(
        self,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        sample: str = "random",
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        """
        开启新 episode。返回 (observation_prompt, reward=0.0, done=False, info)
        - 若提供 question/answer，则直接用；否则从数据集采样（random/sequence）
        - 内部严格走：_hard_reset -> Planner -> StageDetector -> start_stage -> Thought -> Action prompt
        """
        # --- 采样题目 ---
        if question is None or answer is None:
            if not self.dataset:
                raise RuntimeError("No QA available. Provide question/answer or prepare dataset.")
            if sample == "sequence":
                qa = self.dataset.pop(0)
                self.dataset.append(qa)
            else:
                import random
                qa = random.choice(self.dataset)
            question = qa.get("question", "")
            answer = qa.get("answer", "")

        self.cur_question, self.cur_answer = question, answer

        # --- 确保与 GraphAgent.run 一致：硬重置内部状态 ---
        self.agent._hard_reset()
        self.agent.question = question
        self.agent.key = answer

        # --- Planner（可选，默认启用，与 run.py 一致）---
        plan_steps = []
        if self._bool(use_planner := True) and self._bool(getattr(self, "use_planner", True)):
            graph_cfg = self._load_graph_cfg(self.data_path)
            bundle = plan_strong_for_question(
                question=question,
                agent=self.agent,
                graph_cfg=graph_cfg,
                max_combo=getattr(self.agent.args, "max_combo", 2048),
                max_hops=getattr(self.agent.args, "max_hops", 8),
                temperature=getattr(self.agent, "temperature", 0.0),
            )
            plan_steps = bundle.get("linear", []) or []
            self.agent.entity_hint = bundle.get("resolved_entities", {}) or {}
            if not getattr(self.agent, "_planner_injected", False):
                inject_boot_log(
                    agent=self.agent,
                    qid=str(getattr(self.agent, "_qid", "env")),
                    question=question,
                    bundle=bundle,
                    extra={"max_combo": getattr(self.agent.args, "max_combo", 2048),
                           "max_hops": getattr(self.agent.args, "max_hops", 8)},
                )
                setattr(self.agent, "_planner_injected", True)

        # --- 阶段探测器 & 根节点 & 开启 stage0 ---
        self.agent.plan_linear = list(plan_steps)
        self.agent.detector = StageDetectorSteps(self.agent.plan_linear, log_fn=self.agent._log)
        self.agent.detector.agent = self.agent
        self.agent.detector.reset_runtime()

        root_state = copy.deepcopy(self.agent.root_state_tpl)
        root = SearchNode(root_state, delta="", depth=0, parent=None, backbone_log="")
        self.agent.root = root

        first_milestone = self.agent.detector.current() if (self.agent.detector and self.agent.detector.enabled) else None
        self.agent.stage_mgr.start_stage(root, milestone=first_milestone)
        self.current_node = root
        self._prev_stage_idx = self._cur_stage_idx()

        # --- 生成首个 Thought（与 GraphAgent.run 首轮一致）---
        thought = self.agent._call_llm(
            self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
            phase="thought",
        )
        t_norm = _norm(thought)
        if t_norm in self.agent.executed_thoughts:
            # 极少见：起手就重复 Thought，按 GraphAgent 处理：标错 + 反思
            self.current_node.state["last_err_code"] = "duplicate_thought"
            err_obs = self._safe_error("duplicate_thought")
            failed = SearchNode(copy.deepcopy(self.current_node.state),
                                delta=f"\nThought: {thought}\nObservation: {err_obs}",
                                depth=self.current_node.depth + 1,
                                parent=self.current_node,
                                backbone_log=self._stage_bb())
            failed.failed = True
            self.current_node.children.append(failed)

            ref = self.agent._reflection_and_retry(self.current_node,
                                                   {"name": "Thought", "args": {"text": str(thought)}},
                                                   err_obs,
                                                   max_ref=getattr(self.agent, "max_steps", 8))
            if ref:
                self._swap_to(ref)
                if getattr(ref, "finished", False):
                    # 直接终局（罕见）
                    r = self._final_reward(getattr(ref, "answer", ""))
                    return "Final answer: " + (getattr(ref, "answer", "") or ""), r, True, self._info()
                # 否则继续 Thought
                thought = self.agent._call_llm(
                    self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
                    phase="thought",
                )
            else:
                return "No valid thought. Terminated.", 0.0, True, self._info()

        # 记录 thought
        self.agent.executed_thoughts.add(_norm(thought))
        if self.agent.stage_mgr.stack:
            self.agent.stage_mgr.stack[-1].executed_thoughts.add(_norm(thought))
        self.last_thought = str(thought)

        # --- 返回首个 Action 阶段 prompt ---
        obs = self.agent._prompt(self.current_node.scratchpad + f"\nThought: {self.last_thought}",
                                 "action",
                                 self.current_node.state)
        return obs, 0.0, False, self._info()

    def step(self, action_json: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        """
        执行一次完整的「思考-行动-观察-阶段推进」循环。
        输入为外部策略生成的 Action(JSON 字符串)；
        返回 (下一个 Action prompt, reward, done, info)。
        """
        assert self.current_node is not None, "请先调用 reset()。"
        agent = self.agent
        reward = 0.0
        done = False

        # === 1) 解析外部 Action（严格用 GraphAgent._parse_action）===
        try:
            action_obj = agent._parse_action(action_json)
        except Exception as e:
            # 解析失败 -> 生成失败节点 -> 触发反思
            err_obs = "parse error: Could not parse your JSON."
            failed = SearchNode(copy.deepcopy(self.current_node.state),
                                delta=(self.current_node.delta +
                                       f"\nThought: {self.last_thought}\nAction: {action_json}\nObservation: {err_obs}"),
                                depth=self.current_node.depth + 1,
                                parent=self.current_node,
                                backbone_log=self._stage_bb())
            failed.failed = True
            self.current_node.children.append(failed)

            ref = agent._reflection_and_retry(self.current_node,
                                              {"_raw_aline": action_json, "_error": str(e)},
                                              err_obs,
                                              max_ref=getattr(agent, "max_steps", 8))
            if ref:
                self._swap_to(ref)
                if getattr(ref, "finished", False):
                    r = self._final_reward(getattr(ref, "answer", ""))
                    return "", r, True, self._info()
                # 反思成功但未终局 -> 内部先生成 Thought，再返回下一次 Action prompt
                return self._next_action_prompt_after_internal_thought(), 0.0, False, self._info()
            else:
                # 反思也失败 -> 尝试阶段恢复；无路可走则终止
                nxt = agent.stage_mgr.recover()
                if not nxt:
                    agent.stopped = True
                    return "Observation: parse error could not be resolved. (Terminated)", 0.0, True, self._info()
                self.current_node = nxt
                return self._next_action_prompt_after_internal_thought(), 0.0, False, self._info()

        # === 2) 执行动作（严格用 _exec_single）===
        new_state = copy.deepcopy(self.current_node.state)
        ob_text, done_flag, ans, _, progress, _ = agent._exec_single(action_obj, new_state)
        agent._log("observation", str(ob_text))

        # 生成子节点（严格拼接 Thought/Action/Observation 入 delta）
        child = SearchNode(new_state,
                           delta=(self.current_node.delta +
                                  f"\nThought: {self.last_thought}\nAction: {json.dumps(action_obj, ensure_ascii=False)}\nObservation: {ob_text}"),
                           depth=self.current_node.depth + 1,
                           parent=self.current_node,
                           backbone_log=self._stage_bb())
        child.last_action = action_obj
        child.finished = bool(done_flag)
        child.answer = ans
        child.failed = bool(new_state.get("last_err_code"))
        self.current_node.children.append(child)

        # 切换活动分支（成功才切）
        if not child.failed:
            self._swap_to(child)

        # === 3) 终局：Finish 动作 ===
        if done_flag:
            r = self._final_reward(ans or "")
            return "", r, True, self._info()

        # === 4) 若执行报错 -> 反思修复 ===
        if child.failed:
            ref = agent._reflection_and_retry(self.current_node, action_obj, ob_text, max_ref=getattr(agent, "max_steps", 8))
            if ref:
                self._swap_to(ref)
                if getattr(ref, "finished", False):
                    r = self._final_reward(getattr(ref, "answer", ""))
                    return "", r, True, self._info()
                return self._next_action_prompt_after_internal_thought(), 0.0, False, self._info()
            else:
                # 分支失败：从当前 stage 的 active_branches 中移除，并 recover
                st = agent.stage_mgr.stack[-1] if agent.stage_mgr.stack else None
                if st and child in st.active_branches:
                    idx = st.active_branches.index(child)
                    st.active_branches.remove(child)
                    if st.branch_idx >= idx:
                        st.branch_idx = max(0, st.branch_idx - 1)
                nxt = agent.stage_mgr.recover()
                if not nxt:
                    agent.stopped = True
                    return "Observation: All search branches failed. (Terminated)", 0.0, True, self._info()
                self.current_node = nxt
                return self._next_action_prompt_after_internal_thought(), 0.0, False, self._info()

        # === 5) 阶段 budget 消耗与自动切换（严格走 StageManager.tick/recover）===
        prev_stage = self._cur_stage_idx()
        exhausted = (agent.stage_mgr.tick() <= 0)
        if exhausted:
            nxt = agent.stage_mgr.recover()
            if not nxt:
                agent.stopped = True
                return "Observation: Stage budget exhausted, no solution found.", 0.0, True, self._info()
            self.current_node = nxt

        # 中间奖励：如果切到新 stage，奖励一次（默认 0）
        cur_stage = self._cur_stage_idx()
        if self.stage_reward and prev_stage is not None and cur_stage is not None and cur_stage != prev_stage:
            reward += float(self.stage_reward)

        # === 6) 继续：内部先生成新的 Thought，再返回新的 Action prompt ===
        return self._next_action_prompt_after_internal_thought(), reward, False, self._info()

    def close(self):
        """（可选）释放本地模型 GPU 显存等资源。"""
        try:
            import torch
            if hasattr(self.agent.llm, "model"):
                self.agent.llm.model.cpu()
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ========== 内部工具（全部仅做“拼装/判断/切换”，不复制业务逻辑） ==========

    def _final_reward(self, answer: str) -> float:
        """终局奖励：exact（默认）或 gpt4 语义评分。"""
        gt = self.cur_answer
        mode = getattr(self.agent, "eval_mode", "exact")
        if mode == "gpt4" and gpt4_score is not None:
            try:
                return float(gpt4_score(self.cur_question, gt, answer))
            except Exception:
                pass
        return 1.0 if EM(answer, gt) else 0.0

    def _next_action_prompt_after_internal_thought(self) -> str:
        """在当前节点上内部先生成 Thought（严格走 _prompt/_call_llm），再返回下一个 Action prompt。"""
        t = self.agent._call_llm(
            self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
            phase="thought",
        )
        t_norm = _norm(t)
        if t_norm in self.agent.executed_thoughts:
            # 重复 Thought -> 标错 + 反思；不可修复则终止
            self.current_node.state["last_err_code"] = "duplicate_thought"
            err_obs = self._safe_error("duplicate_thought")
            failed = SearchNode(copy.deepcopy(self.current_node.state),
                                delta=f"\nThought: {t}\nObservation: {err_obs}",
                                depth=self.current_node.depth + 1,
                                parent=self.current_node,
                                backbone_log=self._stage_bb())
            failed.failed = True
            self.current_node.children.append(failed)
            ref = self.agent._reflection_and_retry(self.current_node,
                                                   {"name": "Thought", "args": {"text": str(t)}},
                                                   err_obs,
                                                   max_ref=getattr(self.agent, "max_steps", 8))
            if ref:
                self._swap_to(ref)
                if getattr(ref, "finished", False):
                    # 极端：反思直接终局；这里交由 step 外层处理，不在此处返回奖励
                    pass
                else:
                    # 继续生成 Thought
                    t = self.agent._call_llm(
                        self.agent._prompt(self.current_node.scratchpad, "thought", self.current_node.state),
                        phase="thought",
                    )
            else:
                # 彻底无解的重复思考，交给 step 上层终止
                return "Observation: duplicate thought could not be resolved. (Terminated)"

        # 记录 Thought，拼装下一个 Action prompt
        self.agent.executed_thoughts.add(_norm(t))
        if self.agent.stage_mgr.stack:
            self.agent.stage_mgr.stack[-1].executed_thoughts.add(_norm(t))
        self.last_thought = str(t)
        return self.agent._prompt(self.current_node.scratchpad + f"\nThought: {self.last_thought}",
                                  "action",
                                  self.current_node.state)

    def _swap_to(self, node: SearchNode):
        """原子切换到新的活动分支（严格走 GraphAgent._swap_branch）"""
        st = self.agent._stage_of(self.current_node)
        self.agent._swap_branch(st, self.current_node, node)
        self.current_node = node

    def _cur_stage_idx(self) -> Optional[int]:
        if not self.agent.stage_mgr.stack:
            return None
        return getattr(self.agent.stage_mgr.stack[-1], "k", None)

    def _stage_bb(self) -> str:
        """获取当前 stage 的 backbone（日志骨架），用于构造子节点 delta 的 backbone_log。"""
        if not self.agent.stage_mgr.stack:
            return ""
        st = self.agent.stage_mgr.stack[-1]
        return (st.static_backbone + st.dynamic_log)

    def _safe_error(self, code: str) -> str:
        """安全调用 GraphAgent._error 以获取错误文本；若不存在该方法，则返回简易消息。"""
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

    @staticmethod
    def _bool(x) -> bool:
        return bool(x)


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
