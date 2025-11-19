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
import importlib.util
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
from types import SimpleNamespace

from tot.agent.GraphAgent import GraphAgent, EM
from tot.agent.types import StepOutcome

try:
    from tot.agent.retriever import Retriever as IndexRetriever
except Exception:
    IndexRetriever = None

try:
    from tot.planner.plan_driver_strong import plan_strong_for_question, inject_boot_log
    from tot.planner.linear_plan_generator import generate_linear_steps_from_sparql
except Exception:
    plan_strong_for_question = None
    inject_boot_log = None
    generate_linear_steps_from_sparql = None

try:
    from tot.planner.sql2linear_pipeline import compile_query as sql_compile_query
except Exception:
    sql_compile_query = None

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
    raw: Dict[str, Any] = field(default_factory=dict)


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


def _extract_sparql_from_parses(obj: Dict[str, Any]) -> Optional[str]:
    parses = obj.get("Parses") or obj.get("parses")
    if not isinstance(parses, list):
        return None
    for parse in parses:
        if not isinstance(parse, dict):
            continue
        sparql = parse.get("Sparql") or parse.get("sparql")
        if sparql:
            return sparql
    return None


def _answers_from_parses(obj: Dict[str, Any]) -> List[str]:
    parses = obj.get("Parses") or obj.get("parses")
    if not isinstance(parses, list):
        return []
    answers: List[str] = []
    for parse in parses:
        if not isinstance(parse, dict):
            continue
        parse_answers = parse.get("Answers") or parse.get("answers")
        if not isinstance(parse_answers, list):
            continue
        for ans in parse_answers:
            if isinstance(ans, dict):
                for key in ("AnswerArgument", "EntityName", "EntityMid", "TopicEntityMid"):
                    val = ans.get(key)
                    if isinstance(val, str) and val.strip():
                        answers.append(val.strip())
                        break
            elif isinstance(ans, str) and ans.strip():
                answers.append(ans.strip())
    return answers


def _coerce_sample(obj: Dict[str, Any]) -> Optional[_Sample]:
    question = _one(
        obj.get("question")
        or obj.get("query")
        or obj.get("q")
        or obj.get("RawQuestion")
        or obj.get("rawQuestion")
        or obj.get("question_text")
        or obj.get("utterance")
        or obj.get("machine_question")
        or obj.get("webqsp_question")
    )
    answer_raw = obj.get("answer")
    if answer_raw is None:
        answer_raw = obj.get("answers") or obj.get("a")
    if answer_raw is None:
        from_parses = _answers_from_parses(obj)
        if from_parses:
            answer_raw = from_parses

    if question.strip() == "":
        return None
    if answer_raw is None:
        gold = []
    elif isinstance(answer_raw, (list, tuple, set)):
        gold = [str(x) for x in answer_raw if str(x).strip()]
    else:
        gold = str(answer_raw).strip()
    normalized = dict(obj)
    if not normalized.get("sparql"):
        sparql = _extract_sparql_from_parses(obj)
        if sparql:
            normalized["sparql"] = sparql

    qid = str(
        obj.get("id")
        or obj.get("qid")
        or obj.get("uid")
        or obj.get("_id")
        or ("q_" + re.sub(r"[^a-z0-9]+", "_", question.lower()))[:48]
    )
    return _Sample(qid=qid, question=question, answer=gold, raw=normalized)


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
                if isinstance(data, dict):
                    rows = (
                        data.get("data")
                        or data.get("Data")
                        or data.get("questions")
                        or data.get("Questions")
                    )
                else:
                    rows = data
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

        # Optional retriever hookup (mirrors tot.env.rl_env behaviour)
        if (
            IndexRetriever is not None
            and getattr(self.agent, "retriever", None) is None
            and self.data_dir
        ):
            index_dir = os.path.join(self.data_dir, "index")
            if os.path.isdir(index_dir):
                try:
                    retriever = IndexRetriever(index_dir=index_dir, graph=self.agent.graph)
                    if hasattr(self.agent, "set_retriever"):
                        self.agent.set_retriever(retriever)
                    else:
                        self.agent.retriever = retriever
                except Exception:
                    pass

        # Planner support (keep parity with run.py when resources allow)
        self._plan_strong = plan_strong_for_question
        self._inject_boot_log = inject_boot_log
        self._generate_linear_plan = generate_linear_steps_from_sparql
        self._sql_compile_query = sql_compile_query
        agent_args = getattr(self.agent, "args", SimpleNamespace())
        backend = str(getattr(agent_args, "kg_backend", "json") or "json").lower()
        self._planner_backend = backend
        self._planner_max_combo = int(getattr(agent_args, "max_combo", 4048))
        self._planner_max_hops = int(getattr(agent_args, "max_hops", 8))
        self._planner_sql_enabled = bool(self._sql_compile_query and backend == "freebase_sparql")
        self._strong_planner_available = bool(self._plan_strong and self._inject_boot_log)
        self._planner_enabled = self._planner_sql_enabled or self._strong_planner_available
        self._graph_cfg = None
        if self._strong_planner_available:
            try:
                self._graph_cfg = self._load_graph_cfg(agent_args)
            except Exception:
                self._graph_cfg = None
            if self._graph_cfg is None:
                self._strong_planner_available = False
        if not self._strong_planner_available:
            self._graph_cfg = None
        self._planner_enabled = self._planner_sql_enabled or self._strong_planner_available
        self._last_sql_pipeline_output = None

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
            raw_obj: Dict[str, Any] = {
                "question": question,
                "answer": answer,
                "qid": qid,
            }
            return _Sample(qid=sid, question=str(question), answer=gold, raw=raw_obj)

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

        plan_bundle = self._build_plan_bundle(s)
        setattr(
            self.agent,
            "plan_linear",
            list(plan_bundle.get("linear", [])) if plan_bundle else [],
        )
        setattr(
            self.agent,
            "entity_hint",
            dict(plan_bundle.get("resolved_entities", {})) if plan_bundle else {},
        )
        anchors: List[str] = []
        if plan_bundle:
            subgraph = plan_bundle.get("subgraph")
            if isinstance(subgraph, dict):
                raw_anchors = subgraph.get("anchors") or []
                if isinstance(raw_anchors, (list, tuple, set)):
                    anchors = [str(a) for a in raw_anchors if a]
        setattr(self.agent, "anchor_pool", anchors)
        if hasattr(self.agent, "_planner_injected"):
            try:
                delattr(self.agent, "_planner_injected")
            except Exception:
                pass
        if plan_bundle:
            try:
                if self._last_sql_pipeline_output is not None:
                    self._inject_sql_linear_boot_log(
                        qid=self.cur_qid,
                        question=self.cur_question,
                        bundle=plan_bundle,
                        pipeline_output=self._last_sql_pipeline_output,
                    )
                    setattr(self.agent, "_planner_injected", True)
                elif self._inject_boot_log:
                    self._inject_boot_log(
                        agent=self.agent,
                        qid=self.cur_qid,
                        question=self.cur_question,
                        bundle=plan_bundle,
                        extra={
                            "max_combo": self._planner_max_combo,
                            "max_hops": self._planner_max_hops,
                        },
                    )
                    setattr(self.agent, "_planner_injected", True)
            except Exception:
                pass

        outcome = self.agent.reset_episode(
            self.cur_question,
            self.cur_answer,
            plan_bundle=plan_bundle,
        )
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

    # ------------------------------------------------------------------ #
    # Planner helpers
    # ------------------------------------------------------------------ #
    def _debug_log(self, text: str) -> None:
        try:
            self.agent.debug_log.append(text)
        except Exception:
            pass

    def _build_plan_bundle_sql(
        self, *, sparql_text: str, question: str, qid: str
    ) -> Optional[Dict[str, Any]]:
        if not (self._sql_compile_query and sparql_text):
            return None
        pipeline_output = self._sql_compile_query(sparql=sparql_text)
        self._last_sql_pipeline_output = pipeline_output
        bundle: Dict[str, Any] = {
            "linear": list(getattr(pipeline_output, "stage_linear_steps", []) or []),
            "resolved_entities": {},
            "plan_text": getattr(pipeline_output, "plan_text", ""),
            "native_plan_text": getattr(pipeline_output, "L2_native_plan_text", ""),
            "gated_reasons": list(getattr(pipeline_output, "gated_reasons", []) or []),
            "answer_agg": getattr(pipeline_output, "answer_agg", None),
            "answer_agg_var": getattr(pipeline_output, "answer_agg_var", None),
        }
        return bundle

    def _inject_sql_linear_boot_log(
        self,
        *,
        qid: str,
        question: str,
        bundle: Dict[str, Any],
        pipeline_output: Any,
    ) -> None:
        if pipeline_output is None:
            return
        summary = [
            "=== [BOOT/INJECT] Planner Snapshot (SQL2Linear) ===",
            f"[INJECT] qid={qid}",
            f"[INJECT] question={question}",
            f"[INJECT] plan_linear.len={len(bundle.get('linear') or [])}",
        ]
        reasons = bundle.get("gated_reasons") or []
        if reasons:
            summary.append(f"[INJECT] gated_reasons={reasons}")
        ans_agg = bundle.get("answer_agg")
        if ans_agg:
            summary.append(f"[INJECT] answer_agg={ans_agg} var={bundle.get('answer_agg_var')}")
        for line in summary:
            self._debug_log(line)

        native_text = (getattr(pipeline_output, "L2_native_plan_text", "") or "").strip()
        if native_text:
            self._debug_log("[INJECT] native_plan:\n" + native_text)
        visible_text = (getattr(pipeline_output, "plan_text", "") or "").strip()
        if visible_text:
            tail = "" if visible_text.endswith("\n") else "\n"
            self._debug_log("[INJECT] visible_plan:\n" + visible_text + tail)

    def _load_graph_cfg(self, agent_args: Any):
        backend = self._planner_backend
        data_path = getattr(agent_args, "path", self.data_dir)
        if backend == "freebase_sparql":
            gfunc = getattr(self.agent, "gfunc", None)
            reverse_map = getattr(gfunc, "reverse_map", {}) if gfunc else {}
            reverse_map = reverse_map or {}
            undirected = set(reverse_map.keys())
            type_vocab: set = set()
            if gfunc:
                for attr in ("type_vocab", "types", "type_vocabulary"):
                    tv = getattr(gfunc, attr, None)
                    if tv:
                        try:
                            type_vocab = set(tv)
                            if type_vocab:
                                break
                        except Exception:
                            type_vocab = set()
            if not type_vocab and isinstance(reverse_map, dict):
                for val in reverse_map.values():
                    if isinstance(val, (tuple, list)) and len(val) >= 2:
                        src_type, dst_type = val[0], val[1]
                        if isinstance(src_type, str):
                            type_vocab.add(src_type)
                        if isinstance(dst_type, str):
                            type_vocab.add(dst_type)
                    elif isinstance(val, dict):
                        for key in ("domain", "range", "src", "dst", "source_type", "target_type"):
                            t = val.get(key)
                            if isinstance(t, str):
                                type_vocab.add(t)
            return SimpleNamespace(
                NODE_TYPES=type_vocab,
                TYPE_CONSTRAINTS={},
                REVERSE_MAP=reverse_map,
                UNDIRECTED_RELATIONS=undirected,
                AUTO_REVERSE_SOURCE="reverse_map",
                AUTO_REVERSE_ENABLED=True,
                NODETYPE_KEYWORDS=set(),
                FEATURE_NODE_TYPES=set(),
            )

        if not data_path:
            return None
        cfg_path = os.path.join(data_path, "graph_config.py")
        if not os.path.isfile(cfg_path):
            return None
        spec = importlib.util.spec_from_file_location("graph_config", cfg_path)
        module = importlib.util.module_from_spec(spec)
        loader = getattr(spec, "loader", None)
        if loader is None:
            return None
        loader.exec_module(module)  # type: ignore[attr-defined]
        return module

    def _build_plan_bundle(self, sample: _Sample) -> Optional[Dict[str, Any]]:
        if not self._planner_enabled:
            return None

        question = (sample.question or "").strip()
        if not question:
            return None

        print(
            f"[planner-debug] qid={sample.qid} enabled={self._planner_enabled} backend={self._planner_backend}",
            flush=True,
        )

        bundle: Optional[Dict[str, Any]] = None
        raw = sample.raw or {}
        self._last_sql_pipeline_output = None

        if self._planner_sql_enabled and self._sql_compile_query is not None:
            sparql_text = raw.get("sparql") or raw.get("SPARQL") or ""
            if sparql_text:
                try:
                    bundle = self._build_plan_bundle_sql(
                        sparql_text=sparql_text,
                        question=question,
                        qid=str(sample.qid),
                    )
                except Exception:
                    traceback.print_exc()
                    bundle = None

        if (
            (bundle is None)
            and self._strong_planner_available
            and self._plan_strong is not None
            and self._graph_cfg is not None
        ):
            try:
                bundle = self._plan_strong(
                    question=question,
                    agent=self.agent,
                    graph_cfg=self._graph_cfg,
                    max_combo=self._planner_max_combo,
                    max_hops=self._planner_max_hops,
                    temperature=getattr(self.agent, "temperature", None),
                )
            except Exception:
                traceback.print_exc()
                bundle = None

        return bundle
