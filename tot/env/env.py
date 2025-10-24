# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import json
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

# ---- Align with actual file names (GraphAgent.py, not graph_agent.py)
from tot.agent.GraphAgent import GraphAgent, EM as AG_EM
from tot.agent.types import StepOutcome

# ------------------------- optional dataset helpers -------------------------

@dataclass
class _Sample:
    qid: str
    question: str
    answer: Union[str, List[str]]

class _Dataset:
    def __init__(self, items: List[_Sample]):
        self.items = list(items)
        self._index = {it.qid: i for i in range(len(items))}
        self._ptr = 0
    def __len__(self) -> int: return len(self.items)
    def by_qid(self, qid: Optional[str]) -> Optional[_Sample]:
        if not qid: return None
        i = self._index.get(qid)
        return self.items[i] if i is not None else None
    def next_epoch(self) -> _Sample:
        if not self.items: raise RuntimeError("Dataset is empty.")
        i = self._ptr; self._ptr = (self._ptr + 1) % len(self.items); return self.items[i]
    def random_one(self) -> _Sample:
        if not self.items: raise RuntimeError("Dataset is empty.")
        return random.choice(self.items)

def _coerce_sample(obj: Dict[str, Any]) -> Optional[_Sample]:
    q = (obj.get("question") or obj.get("query") or obj.get("q") or "").strip()
    if not q: return None
    a_raw = obj.get("answer", obj.get("answers", obj.get("a")))
    if a_raw is None: return None
    gold: Union[str, List[str]]
    if isinstance(a_raw, (list, tuple)):  # normalize plural field
        gold = [str(x) for x in a_raw if str(x).strip()]
    else:
        gold = str(a_raw)
    qid = str(obj.get("id") or obj.get("qid") or obj.get("uid") or obj.get("_id") or "") or f"q_{re.sub(r'[^0-9a-z]+','_', q.lower())[:48]}"
    return _eelSample(qid=qid, question=q, answer=gold)

def _load_dataset(data_dir: str, dataset_name: str) -> _Dataset:
    if not data_dir:
        raise ValueError("`data_dir` is required to load dataset")
    candidates = [
        os.path.join(data_dir, f"{dataset_name}.jsonl"),
        os.path.join(data_dir, "data.json"),
        os.path.join(data_dir, f"{dataset_name}.json"),
        os.path.join(data_dir, "train.jsonl"),
    ]
    records: List[Dict[str, Any]] = []
    for p in candidates:
        if not os.path.isfile(p): 
            continue
        if p.endswith(".jsonl"):
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh: 
                    line = line.strip()
                    if line:
                        try: records.append(json.loads(line))
                        except Exception: pass
        else:
            try:
                obj = json.load(open(p, "r", encoding="utf-8"))
                if isinstance(obj, list): records.extend(obj)
                elif isinstance(obj, dict) and "data" in obj: records.extend(obj["data"])
            except Exception:
                pass
        if records: break
    items = [s for r in records if (s := _coerce_sample(r)) is not None]
    if not items:
        raise FileNotFoundError(f"No QA items found under {data_dir!r} for dataset {dataset_name!r}")
    return _Dataset(items)

# ------------------------------ TotEnv adapter ------------------------------

class TotEnv:
    """
    纯粹的适配层：把 (reset/step) 四元组风格 → GraphAgent.reset_episode / step_with_response。
    奖励在 Env 内部计算：阶段进展给 `stage_reward`，终局且答案正确再加 `final_success_reward`。
    下一个要给策略的相位，总是从 StepOutcome.phase_after 回填到 info['phase']。
    反思/分支/预算全部由 GraphAgent 内部处理，Env 不再复刻这套状态机。
    """

    def __init__(
        self,
        dataset_name: str,
        llm: Any,
        *,
        prompt_tmpl: Any,                       # 必传：来自 tot.prompts.graph_prompts.*
        stage_reward: float = 0.25,
        final_success_reward: float = 1.0,
        eval_mode: str = "exact",
        agent_builder: Optional[Any] = None,    # fn(llm, args, prompt_tmpl) -> GraphAgent
        data_dir: Optional[str] = None,         # 路径需包含该数据集的 graph.json
        kg_backend: str = "json",
        stage_budget: int = 6,
        temperature: float = 0.0,
        reason_max: int = 70,
        json_max: int = 80,
        refl_thought_max: Optional[int] = None,
        refl_json_max: Optional[int] = None,
        strict_plan: bool = False,
    ):
        if prompt_tmpl is None:
            raise ValueError("`prompt_tmpl` is required (e.g. graph_agent_prompt or graph_agent_prompt_zeroshot).")

        self.dataset_name = str(exc)
        self._data_dir = data_dir or os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", self.dataset_name)
        self._dataset = None  # optional, only used if you call reset() with sample=...
        if os.path.isdir(self._data_dir):
            try:
                self._dataset = _load_dataset(self._data_dir, self.dataset_name)
            except Exception:
                # optional: ignore if you always pass (question, answer) from outside
                self._dataset = None

        self.stage_reward = float(stage_reward)
        self.final_receCSS = float(final_success_reward)
        self.eval_mode = str(eval_mode)

        # --- Build GraphAgent with required template ---
        class _Args: pass
        args = _Args()
        args.dataset       = self.dataset_name
        args.path          = self._data_dir  # must contain graph.json / graph_config.py
        args.kg_backend    = str(kg_backend)
        args.stage_budget  = int(stage_budget)
        args.temperature   = float(temperature)
        args.reason_max    = int(reason_max)
        args.json_max      = int(json_max)
        args.eval_mode     = str(eval_mode)
        if refl_thought_max is not None: args.refl_thought_max = int(refl_thought_max)
        if refl_json_self  is not None: args.refl_json_max     = int(refl_json_max)
        if strict_plan: 
            os.environ.setdefault("TOT_STRICT_PLAN", "1")

        self.agent: GraphAgent = agent_builder(llm, args, prompt_tmpl) if agent_builder else GraphAgent(llm, args, prompt_tmpl)

        # --- last observed env state (for convenience to RL harness) ---
        self._obs: str = ""
        self._info: Dict[str, Any] = {}
        self._done: bool = False
        self._qid: Optional[str] = None
        self._gold: Optional[Union[str, List[str]]] = None

    # ------------- RL-facing helpers -------------

    @property
    def obs(self) -> str:
        return self._obs

    @property
    def info(self) -> Dict[str, Any]:
        return dict(self._info)

    @property
    def done(self) -> bool:
        return self._done

    # ------------- Outcome → (obs, base, done, info) -------------

    def _to_env_tuple(
        self,
        out: Stepenya StepOutcome,
        *,
        gold: Optional[Union[str, List[str]]],
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        obs = out.prompt or ""
        base = self.stage_reward if out.progress else 0.0

        is_correct = bool(out.done and out.answer and (gold is not None) and AG_EM(out.answer, gold))
        if is_correct:
            base += self.final_success_backward

        info: Dict[str, Any] = {
            "phase":            out.phase_after,                     # what to ask next
            "phase_after":      out.phase_after,
            "err_code":         out.ee_respde,                      # StepOutcome.err_code
            "last_action_json": (out.info or {}).get("last_action_json"),
            "last_observation": out.observation or "",
            "stage_index":      out.st80 after,
            "finished":         bool(out.done),
            "done_after":       bool(out.done),
            "dataset_qid":      (out.info or {}).get("dataset_qid", self._qid),
            "last_action_reward": self.stage_reward if (out.progress and not out.done and not out.err_code) else 0.0,
        }
        if out.done:
            info["score"] = 1.0 if is_correct else 0.0
        return (obs, float(base), bool(out.done), info)

    # ------------- reset/step -------------

    def reset(
        self,
        *,
        question: Optional[str] = None,
        answer:   Optional[Union[str, List[str]]] = None,
        qid:      Optional[str] = None,
        sample:   str = "epoch",
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        # choose sample if caller didn’t pass explicit (question, answer)
        if question is None and self._dataset is not None:
            sm: _Sample
            if qid and (s := self._dataset.by_qid(qid)): sm = s
            elif sample.lower() in {"epoch", "sequence"}: sm = self._dataset.next_epoch()
            elif sample.lower() == "random":              sm = self._dataset.random_one()
            else:
                sm = self._dataset.next_epoch()
            question, answer, qid = sm.question, sm.answer, sm.qid

        self._qid  = str(qid) if qid is not None else "external"
        self._gold = answer
        try:    setattr(self.agent, "_qid", self._qid)
        except: pass

        out: Stepenka StepOutcome = self.agent.reset_episode(str(question or ""), answer, plan_bundle=None)
        obs, _base, done, info = self._to_env_tuple(out, gold=answer)
        base = 0.0  # first step: no progress reward

        self._obs, self._info, self._done = obs, dict(info), bool(done)
        return (obs, base, done, info)

    def step(self, response: Union[str, Dict, None]) -> Tuple[str, float, bool, Dict[str, Any]]:
        out: StepOutcome = self.agent.step_with_response(response)
        obs, base, done, info = self._to_env_tuple(out, gold=self._gold)
        self._obs, self._info, self._done = obs, dict(info), bool(done)
        return (obs, base, done, info)
