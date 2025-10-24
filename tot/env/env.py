# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import re
import json
import random
import string
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

# === 依赖：GraphAgent/EM/StepOutcome（注意大小写） ===
from tot.agent.GraphAgent import GraphAgent, EM
from tot.agent.types import StepOutcome


# ========================= 小工具 / 数据集加载与采样 ========================= #

def _one(s: Any) -> str:
    if s is None:
        return ""
    if isinstance(s, (list, tuple, set)):
        return " ".join(map(str, s))
    return str(s)


@dataclass
class _Sample:
    qid: str
    question: str
    answer: Union[str, List[str]]


class _Dataset:
    def __init__(self, items: List[_Sample]):
        self.items = list(items)
        self._qid2idx: Dict[str, int] = {it.qid: i for i, it in enumerate(self.items)}
        self._ptr = 0

    def __len__(self) -> int:
        return len(self.items)

    def by_qid(self, qid: str) -> Optional[_Sample]:
        if qid is None:
            return None
        i = self._qid2idx.get(str(qid))
        return self.items[i] if i is not None else None

    def next_epoch(self) -> _Sample:
        if not self.items:
            raise RuntimeError("Dataset is empty.")
        it = self.items[self._ptr]
        self._ptr = (self._ptr + 1) % len(self.items)
        return it

    def random_one(self) -> _Sample:
        if not self.items:
            raise RuntimeError("Dataset is empty.")
        return random.choice(self.items)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def _coerce_sample(obj: Dict[str, Any]) -> Optional[_Sample]:
    q = _one(obj.get("question") or obj.get("query") or obj.get("q"))
    a = obj.get("answer") if ("answer" in obj) else (obj.get("answers") or obj.get("a"))
    if q.strip() == "" or a is None:
        return None
    # 兼容 list[str] / str
    if isinstance(a, (list, tuple, set)):
        gold = [str(x) for x in a if str(x).strip() != ""]
    else:
        gold = str(a)
    qid = str(obj.get("id") or obj.get("qid") or obj.get("uid") or obj.get("_id") or "")
    if not qid:
        # 无 qid 时用问题文本粗略归一后的前缀
        qid = ("q_" + re.sub(r"[^a-z0-9]+", "_", q.lower()))[:48]
    return _Sample(qid=qid, question=q, answer=gold)


def _load_dataset(data_dir: Optional[str], dataset_name: str) -> _Dataset:
    """
    尝试：
      1) {data_dir}/{dataset_name}.jsonl
      2) {data_dir}/train.jsonl
      3) {data_dir}/{dataset_name}.json
    均失败则抛错。
    """
    if not data_dir:
        raise RuntimeError("data_dir is required to load dataset files.")
    tried: List[str] = []

    cand = [
        os.path.join(data_dir, f"{dataset_name}.jsonl"),
        os.path.join(data_dir, "train.jsonl"),
        os.path.join(data_dir, f"{dataset_name}.json"),
    ]
    for p in cand:
        if os.path.isfile(p) and p.endswith(".jsonl"):
            tried.append(p)
            rows = _read_jsonl(p)
            items = []
            for r in rows:
                sm = _coerce_sample(r)
                if sm:
                    items.append(sm)
            if items:
                return _Dataset(items)
        elif os.path.isfile(p) and p.endswith(".json"):
            tried.append(p)
            try:
                obj = json.load(open(p, "r", encoding="utf-8"))
            except Exception:
                continue
            arr = obj.get("data") if isinstance(obj, dict) else obj
            if isinstance(arr, list):
                items = []
                for r in arr:
                    sm = _coerce_sample(r)
                    if sm:
                        items.append(sm)
                if items:
                    return _Dataset(items)

    raise FileNotFoundError(f"Failed to load dataset '{dataset_name}' under '{data_dir}'. Tried: {tried}")


# ========================= Env 实现（适配器） ========================= #

class TotEnv:
    """
    适配器：把旧的 (reset/step) 四元组接口对接到 GraphAgent 的单步 API。
      - reset(): 选题 → agent.reset_episode(...) → StepOutcome → (prompt, 0.0, done, info)
      - step(resp): agent.step_with_response(resp) → StepOutcome → (next_prompt, base_r, done, info)

    关键：info["phase"] 必须是 **out.phase_after**（下一步要生成的相位）。
    """

    def __init__(
        self,
        dataset_name: str,
        llm: Any,
        *,
        stage_reward: float = 0.25,
        final_success_reward: float = 1.0,
        eval_mode: str = "exact",
        agent_builder: Optional[Any] = None,      # 可注入：fn(llm, args, prompt_tmpl) -> GraphAgent
        prompt_tmpl: Any,                         # ★ 必传：来自 tot.prompts.graph_prompts
        data_dir: Optional[str] = None,
        # 传给 GraphAgent 的一些常用参数（按需扩展）
        kg_backend: str = "json",
        stage_budget: int = 6,
        temperature: float = 0.0,
        reason_max: int = 70,
        json_max: int = 80,
        refl_thought_max: Optional[int] = None,
        refl_json_max: Optional[int] = None,
        strict_plan: bool = False,
    ):
        self.dataset_name = str(dataset_name)
        self.data_dir = data_dir or os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "datasets",
            self.dataset_name,
        )
        self.dataset = _load_dataset(self.data_dir, self.dataset_name)

        self.stage_reward = float(stage_reward)
        self.final_success_reward = float(final_success_reward)
        self.eval_mode = str(eval_mode)

        if prompt_tmpl is None:
            raise ValueError("prompt_tmpl is required and must not be None.")

        # === Agent 构造 ===
        self.prompt_tmpl = prompt_tmpl

        class _Args:
            """GraphAgent 只按属性取值，这里提供裸属性包。"""
            pass

        args = _Args()
        args.dataset = self.dataset_name
        args.path = self.data_dir
        args.kg_backend = str(kg_backend)
        args.stage_budget = int(stage_budget)
        args.temperature = float(temperature)
        args.eval_mode = str(eval_mode)
        args.reason_max = int(reason_max)
        args.json_max = int(json_max)
        if refl_thought_max is not None:
            args.refl_thought_max = int(refl_thought_max)
        if refl_json_max is not None:
            args.refl_json_max = int(refl_json_max)
        if strict_plan:
            os.environ["TOT_STRICT_PLAN"] = "1"

        if agent_builder is not None:
            self.agent = agent_builder(llm, args, self.prompt_tmpl)
        else:
            self.agent = GraphAgent(llm, args, self.prompt_tmpl)

        # --- 运行期游标/状态 ---
        self._last_obs: str = ""
        self._last_info: Dict[str, Any] = {}
        self._last_done: bool = False
        self.cur_question: str = ""
        self.cur_answer: Union[str, List[str]] = ""
        self.cur_qid: Optional[str] = None

    # ------- 可选小糖 -------
    @property
    def obs(self) -> str:
        return self._last_obs

    @property
    def info(self) -> Dict[str, Any]:
        return dict(self._last_info)

    # ========================= Env <-> Agent 映射 ========================= #

    def _final_success(self, out: StepOutcome) -> bool:
        """用 GraphAgent.EM 判终局正确；支持多参考答案。"""
        gold = getattr(self.agent, "key", self.cur_answer)
        try:
            # 允许 gold 是列表/集合
            if isinstance(gold, (list, tuple, set)):
                return any(EM(out.answer, g) for g in gold)
            return EM(out.answer, gold)
        except Exception:
            return False

    def _map_outcome(self, out: StepOutcome) -> Tuple[str, float, bool, Dict[str, Any]]:
        """
        StepOutcome → (obs, base_reward, done, info)
          - base_reward: out.progress → stage_reward；终局且正确 → 追加 final_success_reward
          - info.phase = out.phase_after（下一步相位）
          - info.last_observation 恒回填
        """
        # 下一个要给策略的完整 prompt
        obs = out.prompt or ""

        # 基础阶段奖励
        base = self.stage_reward if bool(out.progress) else 0.0

        # 终局正向激励（只在“正确”时加）
        if bool(out.done) and out.answer and self._final_success(out):
            base += self.final_success_reward

        # “上一动作即时奖励”（仅用于漂亮日志，可无视）
        last_action_reward = (
            base if (
                str(out.phase_before) in {"action", "reflection_action"}
                and bool(out.progress)
                and (not bool(out.done))
                and (out.err_code is None)
            ) else 0.0
        )

        # dataset_qid 优先取 agent 输出，其次取 env 缓存
        dqid = (out.info or {}).get("dataset_qid", None)
        if dqid is None:
            dqid = self.cur_qid

        # 保持与旧日志结构兼容，并增加 last_observation
        info: Dict[str, Any] = {
            "phase": out.phase_after,                 # 下一步要生成的相位
            "phase_after": out.phase_after,
            "err_code": out.err_code,
            "last_action_reward": float(last_action_reward),
            "stage_index": out.stage_idx_after,
            "finished": bool(out.done),
            "done_after": bool(out.done),
            "dataset_qid": dqid,
            "last_action_json": (
                (out.info or {}).get("last_action_json")
                or (out.info or {}).get("last_action")  # 兼容某些驱动的字段名
            ),
            "last_observation": out.observation or "",  # ★ 恒回填
        }

        # 仅在终局时附带 0/1 score，给 RewardComputer 判终局惩罚
        if bool(out.done):
            info["score"] = 1.0 if self._final_success(out) else 0.0

        return (obs, float(base), bool(out.done), info)

    # ========================= 外部接口：reset/step ========================= #

    def _pick_sample(
        self,
        *,
        question: Optional[str],
        answer: Optional[Union[str, List[str]]],
        qid: Optional[str],
        sample: str,
    ) -> _Sample:
        # 优先使用外部给定 QA
        if question:
            gold = answer if (answer is not None) else ""
            sid = str(qid) if qid is not None else None
            return _Sample(qid=(sid or "external"), question=str(question), answer=gold)

        sm_mode = str(sample or "epoch").lower().strip()
        if qid and self.dataset.by_qid(str(qid)):
            return self.dataset.by_qid(str(qid))  # type: ignore[return-value]
        if sm_mode in {"epoch", "sequence"}:
            return self.dataset.next_epoch()
        if sm_mode == "random":
            return self.dataset.random_one()
        # 其它字符串：尝试按 qid 查找；找不到则顺序抽样
        s = self.dataset.by_qid(sm_mode)
        return s if s is not None else self.dataset.next_epoch()

    def reset(
        self,
        *,
        question: Optional[str] = None,
        answer: Optional[Union[str, List[str]]] = None,
        qid: Optional[str] = None,
        sample: str = "epoch",
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        """
        返回 (obs, base_reward=0.0, done, info)。
        - info['phase'] 为下一步相位（通常 'thought'）
        """
        s = self._pick_sample(question=question, answer=answer, qid=qid, sample=sample)
        self.cur_question = s.question
        self.cur_answer = s.answer
        self.cur_qid = str(s.qid)

        # 注入 qid 到 agent，便于日志透传
        try:
            setattr(self.agent, "_qid", self.cur_qid)
        except Exception:
            pass

        out = self.agent.reset_episode(s.question, s.answer, plan_bundle=None)
        obs, base_r, done, info = self._map_outcome(out)

        # 首步不计进展分
        base_r = 0.0

        # 缓存
        self._last_obs, self._last_info, self._last_done = obs, dict(info), bool(done)
        return (obs, float(base_r), bool(done), dict(info))

    def step(self, response: Union[str, Dict[str, Any], None]) -> Tuple[str, float, bool, Dict[str, Any]]:
        """
        把策略输出喂给 agent，推进一步，返回 (next_obs, base_reward, done, info)。
        """
        out = self.agent.step_with_response(response)
        obs, base_r, done, info = self._map_outcome(out)

        # 缓存
        self._last_obs, self._last_info, self._last_done = obs, dict(info), bool(done)
        return (obs, float(base_r), bool(done), dict(info))

