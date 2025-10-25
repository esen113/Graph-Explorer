# -*- coding: utf-8 -*-
"""
GraphAgentEnv
-------------

Ultra-thin environment wrapper that exposes GraphAgent's single-step API in the
state/action/reward form expected by the RL sampler. The environment itself does
**not** decide prompts, planners, or Freebase configs; callers create and
configure GraphAgent up front and simply pass it in here. We stick to the same
contract as tot.env.rl_env.TotEnv so existing sampler/train code can drop in.
"""
from __future__ import annotations

import os
import re
import json
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from tot.agent.GraphAgent import GraphAgent, EM
from tot.agent.types import StepOutcome


# ------------------------------------------------------------------------------
# Dataset helpers (kept minimal; env does no preprocessing beyond file loading)
# ------------------------------------------------------------------------------

def _one(obj: Any) -> str:
    if obj is None:
        return ""
    if isinstance(obj, (list, tuple, set)):
        return " ".join(str(x) for x in obj)
    return str(obj)


@dataclass
class _Sample:
    qid: str
    question: str
    answer: Union[str, List[str]]


class _Dataset(Iterable[_Sample]):
    def __init__(self, items: List[_Sample]):
        self.items = list(items)
        self._qid2idx: Dict[str, int] = {it.qid: idx for idx, it in enumerate(self.items)}
        self._ptr = 0

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        for it in self.items:
            yield {
                "question": it.question,
                "answer": it.answer,
                "qid": it.qid,
                "id": it.qid,
            }

    def by_qid(self, qid: str) -> Optional[_Sample]:
        if qid is None:
            return None
        idx = self._qid2idx.get(str(qid))
        return self.items[idx] if idx is not None else None

    def next_epoch(self) -> _Sample:
        if not self.items:
            raise RuntimeError("Dataset is empty.")
        item = self.items[self._ptr]
        self._ptr = (self._ptr + 1) % len(self.items)
        return item

    def random_one(self) -> _Sample:
        if not self.items:
            raise RuntimeError("Dataset is empty.")
        return random.choice(self.items)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _coerce_sample(obj: Dict[str, Any]) -> Optional[_Sample]:
    question = _one(obj.get("question") or obj.get("query") or obj.get("q"))
    answer_raw = obj.get("answer")
    if answer_raw is None:
        answer_raw = obj.get("answers") or obj.get("a")
    if question.strip() == "" or answer_raw is None:
        return None
    if isinstance(answer_raw, (list, tuple, set)):
        gold = [str(x) for x in answer_raw if str(x).strip()]
    else:
        gold = str(answer_raw)
    qid = str(
        obj.get("id")
        or obj.get("qid")
        or obj.get("uid")
        or obj.get("_id")
        or ("q_" + re.sub(r"[^a-z0-9]+", "_", question.lower()))[:48]
    )
    return _Sample(qid=qid, question=question, answer=gold)


def _load_dataset(data_dir: Optional[str], dataset_name: Optional[str]) -> _Dataset:
    if not data_dir:
        raise RuntimeError("data_dir is required to load dataset files.")
    tried: List[str] = []

    names = []
    if dataset_name:
        names.append(f"{dataset_name}.jsonl")
        names.append(f"{dataset_name}.json")
    names.append("train.jsonl")
    names.append("train.json")
    names.append("data.jsonl")
    names.append("data.json")

    for fname in names:
        path = os.path.join(data_dir, fname)
        if not os.path.isfile(path):
            continue
        tried.append(path)
        try:
            if path.endswith(".jsonl"):
                rows = _read_jsonl(path)
            else:
                data = json.load(open(path, "r", encoding="utf-8"))
                rows = data.get("data") if isinstance(data, dict) else data
                if not isinstance(rows, list):
                    continue
            items = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                sample = _coerce_sample(row)
                if sample:
                    items.append(sample)
            if items:
                return _Dataset(items)
        except Exception:
            continue

    raise FileNotFoundError(f"Failed to load dataset. Tried: {tried}")


# ------------------------------------------------------------------------------
# Environment wrapper
# ------------------------------------------------------------------------------

class GraphAgentEnv:
    """
    Thin step-wise adapter around GraphAgent.

    Core responsibilities:
      • Manage question sampling if dataset is provided.
      • Delegate reset/step to GraphAgent and adapt StepOutcome into PPO sampler format.
      • Do NOT alter planner/prompt/model behaviour; that belongs to the caller.
    """

    def __init__(
        self,
        agent: GraphAgent,
        *,
        stage_reward: float = 0.25,
        final_success_reward: float = 1.0,
        dataset: Optional[Iterable[Dict[str, Any]]] = None,
        dataset_name: Optional[str] = None,
        data_dir: Optional[str] = None,
    ) -> None:
        self.agent = agent
        self.stage_reward = float(stage_reward)
        self.final_success_reward = float(final_success_reward)

        if data_dir is None and dataset_name:
            base_dir = os.path.dirname(os.path.dirname(__file__))
            data_dir = os.path.join(base_dir, "data", dataset_name)

        if dataset is not None:
            items = []
            for obj in dataset:
                if not isinstance(obj, dict):
                    continue
                sample = _coerce_sample(obj)
                if sample:
                    items.append(sample)
            self.dataset = _Dataset(items)
        elif data_dir:
            self.dataset = _load_dataset(data_dir, dataset_name)
        else:
            self.dataset = _Dataset([])  # empty; caller must provide question manually

        self.dataset_name = dataset_name
        self.data_dir = data_dir

        self.cur_question: str = ""
        self.cur_answer: Union[str, List[str]] = ""
        self.cur_qid: Optional[str] = None

        self._last_obs: str = ""
        self._last_info: Dict[str, Any] = {}
        self._last_done: bool = False

    # ------------------------------------------------------------------ #
    # Public episode helpers
    # ------------------------------------------------------------------ #
    @property
    def obs(self) -> str:
        return self._last_obs

    @property
    def info(self) -> Dict[str, Any]:
        return dict(self._last_info)

    @property
    def done(self) -> bool:
        return bool(self._last_done)

    # ------------------------------------------------------------------ #
    # Sampling utilities
    # ------------------------------------------------------------------ #
    def _pick_sample(
        self,
        question: Optional[str],
        answer: Optional[Union[str, List[str]]],
        qid: Optional[str],
        sample: str,
    ) -> _Sample:
        if question is not None:
            gold = answer if answer is not None else ""
            sid = str(qid) if qid is not None else "external"
            return _Sample(qid=sid, question=str(question), answer=gold)

        if not len(self.dataset):
            raise RuntimeError("Dataset is empty; provide question/answer explicitly.")

        mode = str(sample or "epoch").lower()
        if qid:
            found = self.dataset.by_qid(str(qid))
            if found:
                return found
        if mode in {"epoch", "sequence"}:
            return self.dataset.next_epoch()
        if mode == "random":
            return self.dataset.random_one()
        fallback = self.dataset.by_qid(mode)
        return fallback if fallback is not None else self.dataset.next_epoch()

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def reset(
        self,
        *,
        question: Optional[str] = None,
        answer: Optional[Union[str, List[str]]] = None,
        qid: Optional[str] = None,
        sample: str = "epoch",
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        """
        Start a new episode. If question/answer not provided, sample from dataset.
        """
        s = self._pick_sample(question, answer, qid, sample)
        self.cur_question = s.question
        self.cur_answer = s.answer
        self.cur_qid = str(s.qid)

        try:
            setattr(self.agent, "_qid", self.cur_qid)
        except Exception:
            pass

        outcome = self.agent.reset_episode(self.cur_question, self.cur_answer)
        obs, reward, done, info = self._map_outcome(outcome)
        reward = 0.0  # first observation carries zero reward

        self._last_obs, self._last_info, self._last_done = obs, dict(info), bool(done)
        return obs, float(reward), bool(done), dict(info)

    def step(
        self,
        response: Union[str, Dict[str, Any], None],
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        outcome = self.agent.step_with_response(response)
        obs, reward, done, info = self._map_outcome(outcome)

        self._last_obs, self._last_info, self._last_done = obs, dict(info), bool(done)
        return obs, float(reward), bool(done), dict(info)

    # ------------------------------------------------------------------ #
    # Outcome mapping
    # ------------------------------------------------------------------ #
    def _final_success(self, outcome: StepOutcome) -> bool:
        gold = getattr(self.agent, "key", self.cur_answer)
        try:
            if isinstance(gold, (list, tuple, set)):
                return any(EM(outcome.answer, g) for g in gold)
            return EM(outcome.answer, gold)
        except Exception:
            return False

    def _map_outcome(self, outcome: StepOutcome) -> Tuple[str, float, bool, Dict[str, Any]]:
        obs = outcome.prompt or ""

        reward = self.stage_reward if bool(outcome.progress) else 0.0
        if bool(outcome.done) and outcome.answer and self._final_success(outcome):
            reward += self.final_success_reward

        last_action_reward = 0.0
        if (
            str(outcome.phase_before) in {"action", "reflection_action"}
            and bool(outcome.progress)
            and not bool(outcome.done)
            and outcome.err_code is None
        ):
            last_action_reward = reward

        info: Dict[str, Any] = dict(outcome.info or {})
        info.setdefault("dataset_qid", self.cur_qid)
        info.setdefault("last_action_json", info.get("last_action"))
        info["phase"] = outcome.phase_after
        info["phase_after"] = outcome.phase_after
        info["phase_before"] = outcome.phase_before
        info["err_code"] = outcome.err_code
        info["last_action_reward"] = float(last_action_reward)
        info["stage_index"] = outcome.stage_idx_after
        info["stage_index_before"] = outcome.stage_idx_before
        info["branch_idx"] = outcome.branch_idx
        info["budget_current"] = outcome.budget_current
        info["finished"] = bool(outcome.done)
        info["done_after"] = bool(outcome.done)
        info["last_observation"] = outcome.observation or info.get("last_observation", "")
        info.setdefault("mirrored_reward_for_last_thought", 0.0)

        if bool(outcome.done):
            info["score"] = 1.0 if self._final_success(outcome) else 0.0

        return obs, float(reward), bool(outcome.done), info
