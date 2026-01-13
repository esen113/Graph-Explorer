#!/usr/bin/env python3
"""
Replay planner-produced linear plans inside GraphAgentEnv, automatically
materialising real graph actions (with concrete node IDs) and dumping
(state, action, next_state) triples to JSONL for SFT.

The script expects a Freebase-capable deployment (GraphAgent configured with
kg_backend=freebase_sparql, gfunc connected to the graph, and planner helpers
available). It mirrors the RL rollout loop:

    1. env.reset()  -> obtain initial prompt and planner bundle
    2. convert each plan step into an executable action JSON
    3. env.step(action) to get the next prompt / observation
    4. log (state_before_action, action_json, state_after_action) to disk

Only questions whose planner produces a non-empty plan are kept.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import copy
import logging
import posixpath
import random
import re
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:  # pragma: no cover - platform-specific
    import fcntl
except Exception:  # pragma: no cover
    fcntl = None  # type: ignore

from tot.agent.GraphAgent import GraphAgent
from tot.env.graph_agent_env import GraphAgentEnv
from tot.prompts.graph_prompts import graph_agent_prompt
from tot.utils.relation_alias import RelationAliasMapper, build_alias_mappers


class ConstantLLM:
    """Deterministic LLM stub to satisfy GraphAgent."""

    def __init__(self, thought_text: str = "Thought: Following planner instructions."):
        self.thought_text = thought_text

        class _Enc:
            @staticmethod
            def encode(text: str) -> List[str]:
                return text.split()

        self.enc = _Enc()
        self.max_len = 128_000

    def invoke(self, prompt: str, *, expect_json: bool = False, **_: Any) -> Any:
        if expect_json:
            # For our scripted rollouts we never rely on LLM actions.
            return {"name": "Finish", "args": {"final answer": ""}}
        return self.thought_text


def build_agent(
    dataset: str,
    data_dir: Path,
    hide_plan_hints: bool = False,
    noise_profile: Optional[Dict[str, Any]] = None,
    *,
    allow_duplicate_thought: bool = True,
) -> GraphAgent:
    args = SimpleNamespace()
    args.dataset = dataset
    args.path = str(data_dir)
    args.kg_backend = "freebase_sparql"
    args.max_combo = 4048
    args.max_hops = 8
    args.temperature = 0.0
    args.eval_mode = "exact"
    args.stage_budget = 6
    args.reason_max = 70
    args.json_max = 80
    args.hide_plan_hints = hide_plan_hints
    args.noise_profile = noise_profile
    args.allow_duplicate_thought = bool(allow_duplicate_thought)

    agent = GraphAgent(ConstantLLM(), args, graph_agent_prompt)
    if not hasattr(agent, "args"):
        setattr(agent, "args", args)
    agent.allow_duplicate_thought = bool(allow_duplicate_thought)
    # SFT rollout should NOT apply Filter empty-set icontains fallback (keep strict == semantics).
    try:
        if getattr(getattr(agent, "gfunc", None), "enable_filter_icontains_fallback", None) is not None:
            agent.gfunc.enable_filter_icontains_fallback = False
    except Exception:
        pass
    return agent


def _split_samples(samples: Sequence[Any], total: int) -> List[List[Any]]:
    items = list(samples)
    if total <= 1:
        return [items]
    n = len(items)
    base = n // total
    remainder = n % total
    shards: List[List[Any]] = []
    start = 0
    for shard_id in range(total):
        extra = 1 if shard_id < remainder else 0
        end = start + base + extra
        shards.append(items[start:end])
        start = end
    return shards


def _derive_shard_file(base_path: Path, shard_id: int) -> Path:
    base_path = Path(base_path)
    root, ext = os.path.splitext(base_path.name)
    if not ext:
        ext = ".jsonl"
    return base_path.with_name(f"{root}.shard{shard_id}{ext}")


def _derive_shard_artifacts(
    base_output: Path,
    base_warn: Path,
    base_text: Optional[Path],
    shard_id: int,
) -> Tuple[Path, Path, Optional[Path]]:
    shard_output = _derive_shard_file(base_output, shard_id)
    shard_warn = _derive_shard_file(base_warn, shard_id)
    shard_text = None
    if base_text is not None:
        shard_text = base_text / f"shard_{shard_id}"
    return shard_output, shard_warn, shard_text


def _strip_parallel_tokens(argv_tokens: Sequence[str]) -> List[str]:
    result: List[str] = []
    skip_next = False
    tokens = list(argv_tokens)
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if tok in {"--parallel-workers", "--parallel-index", "--parallel-total"}:
            skip_next = True
            continue
        if tok.startswith(("--parallel-workers=", "--parallel-index=", "--parallel-total=")):
            continue
        result.append(tok)
    return result


def _merge_jsonl_files(shard_paths: Sequence[Path], merged_path: Path) -> None:
    merged_path = Path(merged_path)
    tmp_path = merged_path.with_suffix(merged_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fout:
        for shard in shard_paths:
            shard = Path(shard)
            if not shard.is_file():
                continue
            with shard.open("r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)
    tmp_path.replace(merged_path)


def _merge_warning_logs(shard_paths: Sequence[Path], merged_path: Path) -> None:
    merged_path = Path(merged_path)
    tmp_path = merged_path.with_suffix(merged_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fout:
        for shard in shard_paths:
            shard = Path(shard)
            if not shard.is_file():
                continue
            with shard.open("r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)
    tmp_path.replace(merged_path)


_FILE_LOCK_WARNED = False


@contextlib.contextmanager
def _locked_file(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a+", encoding="utf-8")
    global _FILE_LOCK_WARNED
    try:
        if fcntl is not None:  # pragma: no cover - depends on platform
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        elif not _FILE_LOCK_WARNED:
            logging.warning("File locking unavailable on this platform; HF upload coordination may race.")
            _FILE_LOCK_WARNED = True
        fh.seek(0)
        yield fh
    finally:
        try:
            if fcntl is not None:  # pragma: no cover
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _derive_upload_state_path(base_output: Path) -> Path:
    base_output = Path(base_output)
    suffix = ".hf_state.json"
    if base_output.suffix:
        return base_output.with_suffix(base_output.suffix + suffix)
    return Path(str(base_output) + suffix)


def _read_progress_state(progress_path: Optional[Path]) -> Dict[str, int]:
    if not progress_path:
        return {"completed": 0, "generation": 0, "batch_size": 0, "offsets": {}}
    path = Path(progress_path)
    if not path.exists():
        return {"completed": 0, "generation": 0, "batch_size": 0, "offsets": {}}
    try:
        text = path.read_text(encoding="utf-8")
        raw = json.loads(text) if text.strip() else {}
        offsets_raw = raw.get("offsets") or {}
        offsets: Dict[str, int] = {}
        for key, value in offsets_raw.items():
            try:
                offsets[str(key)] = int(value)
            except Exception:
                continue
        return {
            "completed": int(raw.get("completed") or 0),
            "generation": int(raw.get("generation") or 0),
            "batch_size": int(raw.get("batch_size") or 0),
            "offsets": offsets,
        }
    except Exception:
        return {"completed": 0, "generation": 0, "batch_size": 0, "offsets": {}}


def _update_progress_file(
    progress_path: Path,
    batch_size: int,
    question_delta: int,
) -> Tuple[int, int]:
    if question_delta <= 0:
        state = _read_progress_state(progress_path)
        return state.get("completed", 0), state.get("generation", 0)
    with _locked_file(progress_path) as fh:
        try:
            raw = fh.read()
            state = json.loads(raw) if raw.strip() else {}
        except Exception:
            state = {}
        completed = int(state.get("completed") or 0) + question_delta
        prev_gen = int(state.get("generation") or 0)
        batch = int(state.get("batch_size") or 0) or int(batch_size)
        if batch <= 0:
            batch = 1
        new_gen = max(prev_gen, completed // batch)
        offsets = state.get("offsets") if isinstance(state.get("offsets"), dict) else {}
        new_state = {
            "completed": completed,
            "generation": new_gen,
            "batch_size": batch,
            "offsets": offsets,
        }
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps(new_state, ensure_ascii=False))
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except Exception:
            pass
        return completed, new_gen


def _progress_generation(progress_path: Optional[Path]) -> int:
    state = _read_progress_state(progress_path)
    return int(state.get("generation") or 0)


def _progress_offsets(progress_path: Optional[Path]) -> Dict[str, int]:
    state = _read_progress_state(progress_path)
    offsets = state.get("offsets")
    if isinstance(offsets, dict):
        return {str(k): int(v) for k, v in offsets.items()}
    return {}


def _update_progress_offsets(progress_path: Path, offsets: Dict[str, int]) -> None:
    with _locked_file(progress_path) as fh:
        try:
            raw = fh.read()
            state = json.loads(raw) if raw.strip() else {}
        except Exception:
            state = {}
        state["offsets"] = offsets
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps(state, ensure_ascii=False))
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except Exception:
            pass


def _derive_generation_chunk_path(base_output: Path, generation: int) -> Path:
    base_output = Path(base_output)
    suffix = base_output.suffix or ".jsonl"
    root = base_output.with_suffix("").name
    parent = base_output.parent
    return parent / f"{root}.gen{generation:04d}{suffix}"


def _collect_incremental_chunk(
    shard_paths: Sequence[Path],
    prior_offsets: Dict[str, int],
    chunk_path: Path,
) -> Tuple[bool, Dict[str, int]]:
    chunk_path = Path(chunk_path)
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    any_written = False
    new_offsets: Dict[str, int] = {}
    with chunk_path.open("wb") as fout:
        for shard in shard_paths:
            shard = Path(shard)
            key = str(shard)
            start = int(prior_offsets.get(key, 0))
            if not shard.exists():
                new_offsets[key] = start
                continue
            size = shard.stat().st_size
            new_offsets[key] = size
            if size <= start:
                continue
            with shard.open("rb") as fin:
                fin.seek(start)
                shutil.copyfileobj(fin, fout)
                any_written = True
    if not any_written:
        chunk_path.unlink(missing_ok=True)
    return any_written, new_offsets


class HFUploadManager:
    def __init__(
        self,
        *,
        repo_id: Optional[str],
        subdir: Optional[str],
        batch_questions: int,
        token: Optional[str],
        progress_path: Optional[Path],
        shard_label: str,
        local_output_path: Path,
        output_handle: Optional[Any],
        warn_output_path: Optional[Path] = None,
    ) -> None:
        self.enabled = bool(repo_id)
        if not self.enabled:
            self.repo_id = None
            return
        if batch_questions <= 0:
            raise ValueError("--hf-upload-batch-questions must be > 0 when --hf-upload-repo is set.")
        if progress_path is None:
            raise ValueError("progress_path is required for HF uploads.")
        self.repo_id = repo_id
        self.remote_prefix = (subdir or "").strip().strip("/")
        self.batch_questions = int(batch_questions)
        self.token = token or os.getenv("HF_TOKEN")
        self.progress_path = Path(progress_path)
        self.shard_label = shard_label or "worker"
        self.local_output_path = Path(local_output_path)
        self.output_handle = output_handle
        self.warn_output_path = Path(warn_output_path) if warn_output_path else None
        self.local_generation = 0
        self._api = None

    def _ensure_api(self):
        if self._api is None:
            try:
                from huggingface_hub import HfApi  # type: ignore
            except Exception as exc:  # pragma: no cover - requires hub
                raise RuntimeError(
                    "huggingface_hub is required for --hf-upload-repo. Install via `pip install huggingface_hub`."
                ) from exc
            self._api = HfApi()
        return self._api

    def _remote_path(self, local: Path) -> str:
        name = Path(local).name
        if self.remote_prefix:
            return posixpath.join(self.remote_prefix, name)
        return name

    def _flush_output(self) -> None:
        handle = self.output_handle
        if handle is None:
            return
        if getattr(handle, "closed", False):
            return
        try:
            handle.flush()
            os.fsync(handle.fileno())
        except Exception:
            logging.debug("Failed to fsync HF upload file handle.", exc_info=True)

    def _upload_file(self, path: Path, *, label: str, generation: int) -> None:
        path = Path(path)
        if not path.exists():
            return
        remote_path = self._remote_path(path)
        try:
            self._ensure_api().upload_file(
                repo_id=self.repo_id,
                repo_type="dataset",
                path_or_fileobj=str(path),
                path_in_repo=remote_path,
                token=self.token,
                commit_message=f"[{self.shard_label}] sync generation {generation} ({label})",
            )
            logging.info(
                "Uploaded %s to HF repo %s:%s (generation=%d)",
                path,
                self.repo_id,
                remote_path,
                generation,
            )
        except Exception as exc:  # pragma: no cover - network
            logging.error("HF upload failed for %s -> %s: %s", path, remote_path, exc)

    def _update_progress(self, question_delta: int) -> int:
        if not self.progress_path:
            return self.local_generation
        _, generation = _update_progress_file(self.progress_path, self.batch_questions, question_delta)
        return generation

    def _sync_generation(self, generation: int) -> None:
        if generation <= self.local_generation:
            return
        self.local_generation = generation
        self._flush_output()
        self._upload_file(self.local_output_path, label="records", generation=generation)

    def notify_question_finished(self, question_count: int = 1) -> None:
        if not self.enabled:
            return
        generation = self._update_progress(question_count)
        self._sync_generation(generation)

    def upload_chunk(self, path: Path, *, generation: int, label: str = "records-incremental") -> None:
        if not self.enabled:
            return
        self._upload_file(path, label=label, generation=generation)

    def finalize(self, upload_warnings: bool = False) -> None:
        if not self.enabled:
            return
        # Ensure final state is uploaded even if generation didn't advance.
        self._flush_output()
        generation = max(0, self.local_generation)
        self._upload_file(self.local_output_path, label="records-final", generation=generation)
        if upload_warnings and self.warn_output_path is not None:
            self._upload_file(self.warn_output_path, label="warnings", generation=generation)


def ensure_action_phase(env: GraphAgentEnv, thought_text: str) -> Tuple[str, Dict[str, Any], bool]:
    obs, _, done, info = env.obs, 0.0, env.done, env.info
    phase = info.get("phase")
    if not done and phase == "thought":
        obs, _, done, info = env.step(thought_text)
    return obs, info, done


def fetch_name(gfunc: Any, node_id: str) -> str:
    try:
        name = gfunc.get_feature(node_id, "name")
        if isinstance(name, list):
            return name[0]
        if isinstance(name, str) and name.strip():
            return name
    except Exception:
        pass
    return node_id


def safe_float(value: Any) -> Tuple[int, Any]:
    """Heuristic sort key supporting numeric/time strings."""
    if value is None:
        return (0, "")
    if isinstance(value, (int, float)):
        return (1, float(value))
    s = str(value).strip()
    if not s:
        return (0, "")
    try:
        return (1, float(s))
    except Exception:
        pass
    return (2, s)


def compute_hop_targets(
    gfunc: Any,
    sources: Sequence[str],
    rel: str,
    reverse: bool,
    k: int,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Returns (dest_nodes, kept_sources, pruned_sources, reverse_only_sources).
    reverse_only_sources lists the src IDs that only produced hits when we flipped direction.
    """
    result: List[str] = []
    kept_sources: List[str] = []
    pruned_sources: List[str] = []
    reverse_only_sources: List[str] = []
    seen: set[str] = set()

    def _safe_hop(direction_reverse: bool, sid: str) -> List[str]:
        try:
            return list(gfunc.hop_k([sid], rel, k=k, reverse=direction_reverse))
        except Exception as exc:
            logging.warning(
                "hop_k failed sid=%s rel=%s reverse=%s err=%s",
                sid,
                rel,
                direction_reverse,
                exc,
            )
            return []

    for sid in sources:
        if sid is None:
            continue
        primary_hits = _safe_hop(reverse, sid)
        used_reverse = False
        hits = primary_hits
        if not hits:
            alt_hits = _safe_hop(not reverse, sid)
            if alt_hits:
                hits = alt_hits
                used_reverse = True
        if not hits:
            pruned_sources.append(sid)
            continue
        kept_sources.append(sid)
        if used_reverse:
            reverse_only_sources.append(sid)
        for nid in hits:
            if nid not in seen:
                seen.add(nid)
                result.append(nid)

    return result, kept_sources, pruned_sources, reverse_only_sources


def compute_filter(
    gfunc: Any,
    node_ids: Sequence[str],
    attr: str,
    op: str,
    value: Any,
) -> List[str]:
    out: List[str] = []
    attr_key = (attr or "").strip().lower()
    normalized_value = value
    if isinstance(value, str):
        normalized_value = value.strip()
        if normalized_value.startswith("ns:"):
            normalized_value = normalized_value[3:]

    for nid in node_ids:
        nid_norm = nid
        if isinstance(nid_norm, str) and nid_norm.startswith("ns:"):
            nid_norm = nid_norm[3:]
        if attr_key in {"id", "mid", "node_id"} or attr_key.endswith(".id"):
            if not isinstance(normalized_value, str):
                continue
            lhs = nid_norm
            rhs = normalized_value
            if lhs == rhs:
                out.append(nid_norm if attr_key == "id" else nid)
            continue
        try:
            val = gfunc.get_feature(nid, attr)
        except Exception:
            val = None
        keep = False
        if op in {"=", "=="}:
            keep = val == value
        elif op in {"!=", "<>"}:
            keep = val != value
        elif op == ">":
            keep = safe_float(val) > safe_float(value)
        elif op == "<":
            keep = safe_float(val) < safe_float(value)
        elif op == ">=":
            keep = safe_float(val) >= safe_float(value)
        elif op == "<=":
            keep = safe_float(val) <= safe_float(value)
        elif op == "contains":
            if isinstance(val, (list, tuple, set)):
                keep = value in val
            elif isinstance(val, str):
                keep = str(value) in val
        elif op == "not_contains":
            if isinstance(val, (list, tuple, set)):
                keep = value not in val
            elif isinstance(val, str):
                keep = str(value) not in val
        if keep:
            out.append(nid)
    return out


def compute_order(
    gfunc: Any,
    node_ids: Sequence[str],
    attr: str,
    direction: str,
) -> List[str]:
    enriched: List[Tuple[Tuple[int, Any], str]] = []
    for nid in node_ids:
        try:
            val = gfunc.get_feature(nid, attr)
        except Exception:
            val = None
        enriched.append((safe_float(val), nid))

    reverse = str(direction or "ASC").upper() == "DESC"
    enriched.sort(key=lambda pair: pair[0], reverse=reverse)
    return [nid for _, nid in enriched]


def compute_node_feature(
    gfunc: Any,
    node_ids: Sequence[str],
    attr: str,
) -> List[Tuple[str, Any]]:
    results: List[Tuple[str, Any]] = []
    for nid in node_ids:
        try:
            val = gfunc.get_feature(nid, attr)
        except Exception:
            val = None
        results.append((nid, val))
    return results


def topk(ids: Sequence[str], k: int) -> List[str]:
    if k <= 0:
        return []
    return list(ids[:k])


class PlanRollout:
    def __init__(
        self,
        env: GraphAgentEnv,
        question: str,
        qid: str,
        answer: Any,
        text_output_dir: Optional[Path] = None,
        alias_view: Optional[RelationAliasMapper] = None,
    ):
        self.env = env
        self.agent = env.agent
        self.question = question
        self.qid = qid
        self.answer = answer
        self.sets: Dict[str, List[str]] = {}
        self.uid_to_set: Dict[str, str] = {}
        self.plan_goals: Dict[str, str] = {}
        self.records: List[Dict[str, Any]] = []
        self.warning_events: List[Dict[str, Any]] = []
        self.text_output_dir = text_output_dir
        self._question_dir: Optional[Path] = None
        self._question_hint = (question or "").strip().rstrip("?")
        self._value_label_cache: Dict[str, str] = {}
        self.alias_view = alias_view
        self.alias_mode = alias_view.mode if alias_view is not None else "canonical"
        # 默认：生成的 Retrieve 用可读文本（display/label），不强行用 MID；
        # 仅当显式设置 PLAN_RETRIEVE_USE_MID=1 时才改为 MID。
        env_flag = os.getenv("PLAN_RETRIEVE_USE_MID")
        self._retrieve_use_mid = env_flag is not None and env_flag.lower() in {"1", "true", "yes", "on"}
        # Thought 文案模式：
        #   - full (default): recap + desc + expect + fallback
        #   - recap_neutral: recap + neutral (无动作/答案提示)
        thought_mode_env = (os.getenv("PLAN_THOUGHT_MODE") or "").strip().lower()
        if thought_mode_env in {"recap+neutral", "recap-neutral", "recap_neutral", "neutral"}:
            thought_mode_env = "recap_neutral"
        self._thought_mode = thought_mode_env or "full"
        allow_duplicate_thought = bool(
            getattr(self.agent, "allow_duplicate_thought", False)
            or getattr(getattr(self.agent, "args", None), "allow_duplicate_thought", False)
        )
        # When duplicate-thought validation is enabled, we attach a nonce token so
        # recap_neutral thoughts remain unique and won't trigger reflection.
        self._include_thought_nonce = not allow_duplicate_thought
        self._plan_step_total: int = 0
        self.sets_meta_state: Optional[Dict[str, Any]] = None
        self._history_summaries: List[str] = []

        # 每条逻辑样本也输出单独的 text，覆盖反思/Expand 等合成步骤
        self._write_record_logs()

    def _truncate_for_warning(self, text: Any) -> Dict[str, Any]:
        if not isinstance(text, str):
            return {"state_tail": text, "state_len": None}
        max_chars = int(os.getenv("TOT_SFT_WARNING_STATE_MAX_CHARS", "6000"))
        if max_chars <= 0 or len(text) <= max_chars:
            return {"state_tail": text, "state_len": len(text)}
        return {"state_tail": text[-max_chars:], "state_len": len(text)}

    def _collect_evidence_debug(
        self,
        action: Dict[str, Any],
        *,
        phase: str,
        state_prompt: Optional[str],
    ) -> Dict[str, Any]:
        """Collect extra context for evidence-check failures (for manual debugging)."""
        agent = getattr(self, "agent", None)
        if agent is None:
            return {}

        rel_sample_n = int(os.getenv("TOT_SFT_WARNING_REL_SAMPLE_N", "50"))
        feat_sample_n = int(os.getenv("TOT_SFT_WARNING_FEAT_SAMPLE_N", "50"))
        set_ids_sample_n = int(os.getenv("TOT_SFT_WARNING_SETID_SAMPLE_N", "200"))

        # Snapshot compression/pinning status
        obs_entries = getattr(agent, "_obs_entries", []) or []
        compressed_steps: List[int] = []
        compressed_ids: Dict[int, Any] = {}
        for e in obs_entries:
            if not isinstance(e, dict):
                continue
            if not e.get("compressed"):
                continue
            step_idx = e.get("step_idx")
            if isinstance(step_idx, int):
                compressed_steps.append(step_idx)
                cid = e.get("compressed_id")
                if cid is not None:
                    compressed_ids[step_idx] = cid
        compressed_steps = sorted(set(compressed_steps))

        pinned_steps = sorted(int(k) for k in (getattr(agent, "_pinned_steps", {}) or {}).keys() if isinstance(k, int))

        # Compute evidence visible in the current prompt, plus a superset that also includes compressed steps
        # (to check if the evidence exists but is merely hidden by compression).
        try:
            visible = agent.get_visible_evidence(phase=phase)
        except Exception:
            visible = {}

        def _union_entries(include_compressed: bool) -> Dict[str, Any]:
            visible_mids: Set[str] = set()
            rels_by_mid: Dict[str, Set[str]] = collections.defaultdict(set)
            feat_keys_by_mid: Dict[str, Set[str]] = collections.defaultdict(set)
            visible_set_ids: Set[str] = set()
            for entry in obs_entries:
                if not isinstance(entry, dict):
                    continue
                if (not include_compressed) and bool(entry.get("compressed")):
                    continue
                for sid in entry.get("visible_set_ids") or []:
                    if sid:
                        visible_set_ids.add(str(sid))
                shown = entry.get("shown_nodes") or {}
                if not isinstance(shown, dict):
                    continue
                for mid, rec in shown.items():
                    mid_str = str(mid)
                    if not mid_str:
                        continue
                    visible_mids.add(mid_str)
                    if isinstance(rec, dict):
                        for rel in rec.get("rels") or []:
                            if rel:
                                rels_by_mid[mid_str].add(str(rel))
                        for k in rec.get("feat_keys") or []:
                            if k:
                                feat_keys_by_mid[mid_str].add(str(k))
            # Tail registry set IDs are outside Observation blocks (never compressed); include it in both modes.
            try:
                st_eff = agent._current_state_for_evidence()
                if getattr(agent, "set_registry_all_in_prompt", False) and phase in {
                    "action",
                    "reflection",
                    "reflection_action",
                    "reflection_thought",
                }:
                    visible_set_ids.update(agent._collect_registry_set_ids(st_eff, highlight=None))
            except Exception:
                pass
            return {
                "mids": visible_mids,
                "rels_by_mid": rels_by_mid,
                "feat_keys_by_mid": feat_keys_by_mid,
                "set_ids": visible_set_ids,
            }

        all_ev = _union_entries(include_compressed=True)

        visible_set_ids = sorted(list((visible.get("visible_set_ids") or set())))[:set_ids_sample_n]
        action_name = str(action.get("name") or "").strip()
        args = action.get("args") or {}
        if not isinstance(args, dict):
            args = {}

        summary: Dict[str, Any] = {
            "action_name": action_name,
            "visible_set_ids_sample": visible_set_ids,
            "visible_set_ids_count": len(visible.get("visible_set_ids") or []),
            "visible_mids_count": len(visible.get("visible_mids") or []),
            "compressed_steps": compressed_steps,
            "pinned_steps": pinned_steps,
        }

        # Hop debug: show src mids + relation visibility.
        if action_name in {"Hop", "ForwardHop", "ReverseHop"}:
            rel = str(args.get("rel") or "").strip()
            src = args.get("src") or []
            if not isinstance(src, (list, tuple)):
                src = [src]
            src_ids = [agent._normalize_mid(str(s)) for s in src if s]
            per_src = {}
            for mid in src_ids[:20]:
                vis_rels = sorted(list((visible.get("visible_rels_by_mid") or {}).get(mid) or []))
                all_rels = sorted(list((all_ev.get("rels_by_mid") or {}).get(mid) or []))
                per_src[mid] = {
                    "mid_visible": mid in (visible.get("visible_mids") or set()),
                    "mid_in_all": mid in (all_ev.get("mids") or set()),
                    "rel_in_visible": bool(rel and rel in (visible.get("visible_rels_by_mid") or {}).get(mid, set())),
                    "rel_in_all": bool(rel and rel in (all_ev.get("rels_by_mid") or {}).get(mid, set())),
                    "visible_rel_count": len(vis_rels),
                    "visible_rels_sample": vis_rels[:rel_sample_n],
                    "all_rel_count": len(all_rels),
                }
            summary["hop"] = {"rel": rel, "src": src_ids, "per_src": per_src}

        # Set-op debug: show from_set / attr visibility vs member feature keys.
        if action_name in {"Filter", "OrderBy", "TopK", "Union", "Intersect", "Diff"}:
            setop_args = {k: args.get(k) for k in ("from_set", "attr", "op", "value", "dir", "k", "sets") if k in args}
            setop_dbg: Dict[str, Any] = {"args": setop_args}

            st_eff = {}
            try:
                st_eff = agent._current_state_for_evidence() or {}
            except Exception:
                st_eff = {}

            disp_from = str(args.get("from_set") or "").strip()
            disp_from_eff = disp_from
            if disp_from and getattr(agent, "set_id_remap", False) and disp_from_eff not in (visible.get("visible_set_ids") or set()):
                try:
                    cand = agent._to_display_set_id(st_eff, disp_from_eff)
                    if isinstance(cand, str) and cand and cand not in {"<unassigned>", "?"}:
                        disp_from_eff = cand
                except Exception:
                    pass

            setop_dbg["from_set_display"] = disp_from_eff
            setop_dbg["from_set_visible"] = bool(disp_from_eff and disp_from_eff in (visible.get("visible_set_ids") or set()))
            setop_dbg["from_set_in_all_registry"] = bool(disp_from_eff and disp_from_eff in (all_ev.get("set_ids") or set()))

            # For Filter/OrderBy, also check whether the attr key is visible on any member in the set.
            if action_name in {"Filter", "OrderBy"} and disp_from_eff:
                attr_raw = str(args.get("attr") or "").strip()
                attr_clean = getattr(agent, "_clean_key", lambda s: str(s).strip().lower())(attr_raw)
                setop_dbg["attr_raw"] = attr_raw
                setop_dbg["attr_clean"] = attr_clean

                if attr_clean in {"id", "mid", "node_id"}:
                    setop_dbg["attr_whitelisted"] = True
                else:
                    internal_from = disp_from_eff
                    if getattr(agent, "set_id_remap", False):
                        try:
                            internal_from = agent._to_internal_set_id(st_eff, disp_from_eff)
                        except Exception:
                            internal_from = disp_from_eff
                    members: List[str] = []
                    try:
                        members_any = agent._members_of_set(st_eff.get("sets_meta") or {}, str(internal_from))
                        members = agent._normalize_members(members_any)
                    except Exception:
                        members = []
                    visible_member_ids = [m for m in members if m in (visible.get("visible_mids") or set())]
                    all_member_ids = [m for m in members if m in (all_ev.get("mids") or set())]
                    setop_dbg["members_count"] = len(members)
                    setop_dbg["visible_members_count"] = len(visible_member_ids)
                    setop_dbg["all_members_count"] = len(all_member_ids)
                    setop_dbg["visible_members_sample"] = visible_member_ids[:20]

                    if attr_clean == "overlap":
                        value = args.get("value")
                        if isinstance(value, (list, tuple)) and len(value) == 4:
                            start_pred = str(value[0] or "").strip()
                            end_pred = str(value[1] or "").strip()
                            start_clean = getattr(agent, "_clean_key", lambda s: str(s).strip().lower())(start_pred)
                            end_clean = getattr(agent, "_clean_key", lambda s: str(s).strip().lower())(end_pred)
                            setop_dbg["overlap_start_pred"] = start_pred
                            setop_dbg["overlap_end_pred"] = end_pred
                            setop_dbg["overlap_start_pred_visible_any"] = any(
                                (start_pred in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                                or (start_clean in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                                for m in visible_member_ids
                            )
                            setop_dbg["overlap_end_pred_visible_any"] = any(
                                (end_pred in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                                or (end_clean in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                                for m in visible_member_ids
                            )
                            setop_dbg["overlap_start_pred_in_all_any"] = any(
                                (start_pred in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                                or (start_clean in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                                for m in all_member_ids
                            )
                            setop_dbg["overlap_end_pred_in_all_any"] = any(
                                (end_pred in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                                or (end_clean in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                                for m in all_member_ids
                            )
                    else:
                        setop_dbg["attr_visible_any_member"] = any(
                            (attr_raw in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                            or (attr_clean in ((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set()))
                            for m in visible_member_ids
                        )
                        setop_dbg["attr_in_all_any_member"] = any(
                            (attr_raw in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                            or (attr_clean in ((all_ev.get("feat_keys_by_mid") or {}).get(m) or set()))
                            for m in all_member_ids
                        )
                        # Show a couple of member feature-key samples for inspection.
                        member_feat_samples: Dict[str, Any] = {}
                        for m in visible_member_ids[:5]:
                            keys = sorted(list(((visible.get("visible_feat_keys_by_mid") or {}).get(m) or set())))
                            member_feat_samples[m] = {"feat_keys_sample": keys[:feat_sample_n], "feat_keys_count": len(keys)}
                        setop_dbg["visible_member_feat_keys_sample"] = member_feat_samples

            summary["setop"] = setop_dbg

        out: Dict[str, Any] = {
            "gt_action_json": action,
            "compressed_steps": compressed_steps,
            "compressed_ids": compressed_ids,
            "pinned_steps": pinned_steps,
            "visible_summary": summary,
        }
        out.update(self._truncate_for_warning(state_prompt))
        return out

    def run(self, plan_steps: List[Dict[str, Any]]) -> None:
        """单轨 rollout：直接驱动带噪声的 GraphAgent，记录展示层轨迹。"""

        # 记录总的 planner step 数，写进每条 SFT record
        self._plan_step_total = len(plan_steps or [])

        # 和原实现一致：写一份 plan.json，便于 debug
        qdir = self._ensure_question_dir()
        if qdir is not None:
            plan_path = qdir / 'plan.json'
            try:
                plan_path.write_text(
                    json.dumps(plan_steps, ensure_ascii=False, indent=2),
                    encoding='utf-8',
                )
            except Exception:
                logging.debug('failed to write plan metadata for %s', self.qid)

        # 同步一次 sets meta / uid_to_set / plan_goals，保持行为和老版本一致
        self._sync_sets_from_agent()
        self.uid_to_set.clear()
        self.plan_goals.clear()
        for step in plan_steps or []:
            uid = step.get('uid')
            produces = step.get('produces')
            if not uid or produces is None:
                continue
            uid_str = str(uid)
            prod_str = str(produces)
            if not uid_str:
                continue
            self.uid_to_set[uid_str] = prod_str
            goal = self._infer_plan_goal(step)
            if goal:
                self.plan_goals[prod_str] = goal
            if uid_str.startswith(('s', 'S')) and uid_str[1:].isdigit():
                canonical = 'S' + uid_str[1:]
                self.uid_to_set.setdefault(canonical, prod_str)
                self.uid_to_set.setdefault(uid_str.lower(), prod_str)
                self.uid_to_set.setdefault(uid_str.upper(), prod_str)
            self.uid_to_set.setdefault(f'ret:{uid_str}', prod_str)

        # 清空历史摘要，用新的轨迹重新积累
        self._history_summaries.clear()

        # 预先规划噪声链，供 thought 噪声文案使用
        noise_mgr = getattr(self.agent, "noise_mgr", None)
        noise_for_step: Dict[int, Tuple[Any, int]] = {}
        if noise_mgr is not None and getattr(noise_mgr, "enabled", False):
            try:
                fake_records = [
                    SimpleNamespace(step_no=i, plan_step=step)
                    for i, step in enumerate(plan_steps)
                ]
                specs = noise_mgr.plan_noise_chains(fake_records) or []
                for spec in specs:
                    start = int(getattr(spec, "start_step", 0))
                    length = int(getattr(spec, "length", 0))
                    for offset in range(length):
                        noise_for_step[start + offset] = (spec, offset)
            except Exception:
                noise_for_step = {}

        # 单轨：直接驱动带噪声的 GraphAgent，实时记录 THOUGHT/ACTION/OBS（显示层）。
        obs = self.env.obs
        info = self.env.info
        done = self.env.done
        logical_idx = 0
        last_display_obs: Optional[str] = obs
        last_prompt: Optional[str] = obs  # 保留完整上下文（含历史）用于 state

        def _render_state(fallback: Any) -> Any:
            """
            优先返回调用方提供的完整 prompt（last_prompt/acc_state），
            若为空再回退到 Agent 的展示层 prompt。
            """
            if isinstance(fallback, str) and fallback.strip():
                text = fallback
                if ("Context information:" in text) or ("Question:" in text):
                    return text
            agent = getattr(self, "agent", None)
            if agent and hasattr(agent, "current_prompt"):
                try:
                    return agent.current_prompt()
                except Exception:
                    return fallback
            return fallback

        def _strip_replay_lines(txt: str) -> str:
            if not isinstance(txt, str):
                return txt
            out: List[str] = []
            for ln in txt.splitlines():
                if ln.lstrip().startswith("[Replay] "):
                    continue
                out.append(ln)
            return "\n".join(out).rstrip()

        def _assemble_thought(
            decision_sentence: str,
            action: Dict[str, Any],
            next_step: Optional[Dict[str, Any]] = None,
            *,
            nonce: Optional[str] = None,
            use_history_prefix: bool = True,
            include_expect: bool = True,
            include_fallback: bool = True,
        ) -> str:
            """
            用统一的框架拼接 thought：recap + 特殊决策 + 预期 + fallback。
            """
            name = action.get("name")
            context_hint = self._describe_step_context()
            recap_sentence = context_hint
            if use_history_prefix and not recap_sentence:
                recap_sentence = self._build_history_prefix()
            if self._thought_mode == "recap_neutral":
                return self._compose_recap_neutral_thought(
                    recap_sentence,
                    nonce=nonce or f"rec-{logical_idx}",
                )
            expect_sentence = self._build_expectation(name, action, next_step) if include_expect else ""
            fallback_sentence = self._build_fallback(name, action) if include_fallback else ""
            sentences: List[str] = []
            if recap_sentence:
                sentences.append(self._ensure_sentence(recap_sentence))
            if decision_sentence:
                sentences.append(self._ensure_sentence(decision_sentence))
            if expect_sentence:
                sentences.append(self._ensure_sentence(expect_sentence))
            if fallback_sentence:
                sentences.append(self._ensure_sentence(fallback_sentence))
            return " ".join(sentences).strip()

        for idx, step in enumerate(plan_steps):
            if done:
                break

            # 根据 planner step 实例化 GT action
            action_gt = self._materialise_action(step)
            if action_gt is None:
                break

            # 思考文案：先用脚本生成，再根据噪声链修饰（保持 strip 语义）
            thought = self._generate_thought(step, action_gt, nonce=f"rec-{logical_idx}")
            action_for_expect = action_gt
            info_noise = noise_for_step.get(idx)
            if info_noise and step.get("kind") == "hop" and noise_mgr is not None:
                spec, offset = info_noise
                try:
                    head_obs_only = getattr(spec, "head_obs_only", False)
                    # 如果有噪声关系，用于预期/后备的 action 也切换到展示层 noisy 版本
                    if not head_obs_only:
                        rel_noise = getattr(spec, "rel_noise_for_steps", {}).get(idx + (1 if offset == 0 else 0))
                        if rel_noise:
                            action_for_expect = copy.deepcopy(action_gt)
                            action_for_expect.setdefault("args", {})["rel"] = rel_noise
                    if offset == 0:
                        # 链头思考：head_obs_only 保持 GT；否则给出“先试 noisy，再换另一条”
                        if not head_obs_only and hasattr(noise_mgr, "build_chain_start_thought"):
                            special = noise_mgr.build_chain_start_thought(
                                rec=SimpleNamespace(step_no=idx, plan_step=step, action_gt_json=action_gt, obs_after=None),
                                spec=spec,
                                base_thought=thought,
                            )
                            thought = _assemble_thought(
                                special,
                                action_for_expect,
                                None,
                                nonce=f"rec-{logical_idx}",
                                use_history_prefix=False,
                                include_expect=True,
                                include_fallback=True,
                            )
                    elif offset == 1 and head_obs_only:
                        # 链头只改 obs 的情况下，第一条噪声 action 也使用 start_thought
                        if hasattr(noise_mgr, "build_chain_start_thought"):
                            special = noise_mgr.build_chain_start_thought(
                                rec=SimpleNamespace(step_no=idx, plan_step=step, action_gt_json=action_gt, obs_after=None),
                                spec=spec,
                                base_thought=thought,
                            )
                            thought = _assemble_thought(
                                special,
                                action_for_expect,
                                None,
                                nonce=f"rec-{logical_idx}",
                                use_history_prefix=False,
                                include_expect=True,
                                include_fallback=True,
                            )
                    else:
                        # 链内（含尾步）统一套 body_thought，保持与噪声 action 对齐
                        if hasattr(noise_mgr, "build_chain_body_thought"):
                            special = noise_mgr.build_chain_body_thought(
                                rec=SimpleNamespace(step_no=idx, plan_step=step, action_gt_json=action_gt, obs_after=None),
                                spec=spec,
                                offset=offset,
                                base_thought=thought,
                            )
                            thought = _assemble_thought(
                                special,
                                action_for_expect,
                                None,
                                nonce=f"rec-{logical_idx}",
                                use_history_prefix=False,
                                include_expect=True,
                                include_fallback=True,
                            )
                except Exception:
                    pass

            self._append_sft_record(
                step_index=logical_idx,
                phase='thought',
                state=_render_state(last_prompt or obs),  # 使用 Agent 展示层上下文
                action_text=thought,
                step_kind=step.get('kind'),
            )
            logical_idx += 1

            # 进入 action phase
            obs_action_prompt, info_action_prompt, done_th = ensure_action_phase(self.env, thought)
            if done_th:
                done = True
                break

            # Evidence check (default ON): drop the whole rollout if GT action relies on unseen evidence.
            try:
                checker = getattr(self.agent, "check_action_evidence", None)
                ok, reason = checker(action_gt, phase="action") if callable(checker) else (True, "")
            except Exception:
                ok, reason = True, ""
            if not ok:
                evt = {
                    "step_index": logical_idx,
                    "phase": "action",
                    "err_code": f"evidence_check_failed:{reason}" if reason else "evidence_check_failed",
                    "step_kind": step.get("kind"),
                }
                try:
                    evt.update(
                        self._collect_evidence_debug(
                            action_gt,
                            phase="action",
                            state_prompt=_render_state(obs_action_prompt or last_prompt),
                        )
                    )
                except Exception:
                    pass
                self.warning_events.append(evt)
                done = True
                break

            # 执行 GT action（env 内部会在展示层替换为噪声 rel）
            state_before_action = obs_action_prompt
            next_obs, reward, done_act, info_after = self.env.step(action_gt)

            # 展示层 action/obs
            # 展示层：对 RetrieveNode 用可读 keyword，去掉 _display_keyword
            if isinstance(action_gt, dict) and action_gt.get("name") == "RetrieveNode":
                disp_kw = action_gt.get("_display_keyword")
                if disp_kw:
                    act_disp = copy.deepcopy(action_gt)
                    try:
                        act_disp.pop("_display_keyword", None)
                        act_disp.setdefault("args", {})["keyword"] = disp_kw
                        action_display = json.dumps(act_disp, ensure_ascii=False)
                    except Exception:
                        action_display = info_after.get('last_action_json') or json.dumps(action_gt, ensure_ascii=False)
                else:
                    action_display = info_after.get('last_action_json') or json.dumps(action_gt, ensure_ascii=False)
            else:
                action_display = info_after.get('last_action_json') or json.dumps(action_gt, ensure_ascii=False)
            obs_display = info_after.get('last_observation') or next_obs

            meta = dict(info_after.get('meta') or {})
            meta.setdefault('action_gt_text', json.dumps(action_gt, ensure_ascii=False))
            tail_extra = info_after.get('tail_extra') if isinstance(info_after, dict) else None

            self._append_sft_record(
                step_index=logical_idx,
                phase='action',
                # Prefer the action-phase prompt; fall back to the previous prompt if missing.
                state=_render_state(state_before_action or last_prompt),
                action_text=action_display,
                step_kind=step.get('kind'),
                action_json=action_gt,
                reward=reward,
                done=done_act,
                err_code=info_after.get('err_code'),
                meta=meta,
                observation=obs_display,
            )
            action_idx = logical_idx
            logical_idx += 1

            last_prompt_override = None

            # 序列化尾部插入的反思/Expand（来自 GraphAgent _on_noise_chain_tail）
            if isinstance(tail_extra, dict):
                reflect_text = tail_extra.get('reflection')
                state_after_tail = None
                try:
                    state_after_tail = self.agent.current_prompt()
                except Exception:
                    state_after_tail = tail_extra.get('state_snapshot') if isinstance(tail_extra, dict) else _render_state(next_obs)

                if reflect_text:
                    reflect_text = _assemble_thought(reflect_text, action_gt, None, nonce=f"rec-{logical_idx}")
                    self._append_sft_record(
                        step_index=logical_idx,
                        phase='thought',
                        state=state_after_tail or _render_state(next_obs),  # 保留 Agent 展示层上下文
                        action_text=reflect_text,
                        step_kind='reflect',
                    )
                    logical_idx += 1

                expand_action = tail_extra.get('expand_action')
                expand_obs = tail_extra.get('expand_prompt') or ""
                expand_thought = tail_extra.get('expand_thought')
                if expand_action:
                    try:
                        expand_text = json.dumps(expand_action, ensure_ascii=False)
                    except Exception:
                        expand_text = str(expand_action)
                    state_for_expand = _strip_replay_lines(state_after_tail or _render_state(next_obs)) or ""
                    if expand_thought:
                        expand_thought = _assemble_thought(
                            expand_thought,
                            action_gt,
                            None,
                            nonce=f"rec-{logical_idx}",
                            use_history_prefix=False,
                            include_expect=True,
                            include_fallback=True,
                        )
                        self._append_sft_record(
                            step_index=logical_idx,
                            phase='thought',
                            state=state_for_expand,
                            action_text=expand_thought,
                            step_kind='expand_thought',
                        )
                        logical_idx += 1
                    self._append_sft_record(
                        step_index=logical_idx,
                        phase='action',
                        state=state_for_expand,
                        action_text=expand_text,
                        step_kind='expand',
                        action_json=expand_action if isinstance(expand_action, dict) else None,
                        reward=0.0,
                        done=done_act,
                        err_code=None,
                        meta=None,
                        observation="Expand applied.",
                    )
                    logical_idx += 1

                # Replay GT 轨迹（展示层）：首条加一行 Thought 串场
                resume_list = tail_extra.get('replay', []) if isinstance(tail_extra, dict) else []
                acc_state = _strip_replay_lines(state_after_tail or _render_state(next_obs)) or ""
                first_resume = True
                for resume in resume_list:
                    resume_action = resume.get('action_json')
                    resume_text = resume.get('action_text') or (
                        json.dumps(resume_action, ensure_ascii=False) if resume_action else ""
                    )
                    resume_obs = resume.get('observation') or obs_display

                    action_for_thought = resume_action if isinstance(resume_action, dict) else action_gt

                    if first_resume:
                        thought_text = _assemble_thought(
                            "Noise has been exposed; continue with the intended steps along the correct path.",
                            action_for_thought,
                            None,
                            nonce=f"rec-{logical_idx}",
                            use_history_prefix=False,
                            include_expect=True,
                            include_fallback=True,
                        )
                        first_resume = False
                    else:
                        thought_text = _assemble_thought(
                            "",
                            action_for_thought,
                            None,
                            nonce=f"rec-{logical_idx}",
                            use_history_prefix=True,
                            include_expect=True,
                            include_fallback=True,
                        )

                    self._append_sft_record(
                        step_index=logical_idx,
                        phase='thought',
                        state=acc_state or _render_state(next_obs),
                        action_text=thought_text,
                    )
                    logical_idx += 1

                    step_kind_resume = None
                    if isinstance(resume_action, dict):
                        name = str(resume_action.get("name") or "").lower()
                        step_kind_resume = {
                            "retrievenode": "retrieve",
                            "hop": "hop",
                            "intersect": "intersect",
                            "filter": "filter",
                            "diff": "diff",
                            "nodefeature": "node_feature",
                        }.get(name)

                    self._append_sft_record(
                        step_index=logical_idx,
                        phase='action',
                        state=acc_state or _render_state(next_obs),  # 保留 Agent 展示层上下文
                        action_text=resume_text,
                        step_kind=step_kind_resume,
                        action_json=resume_action if isinstance(resume_action, dict) else None,
                        reward=0.0,
                        done=done_act,
                        err_code=None,
                        meta=None,
                        observation=resume_obs,
                    )
                    logical_idx += 1

                    if thought_text:
                        acc_state = (acc_state + "\n" + thought_text).rstrip()
                    if resume_text:
                        acc_state = (acc_state + f"\nAction: {resume_text}").rstrip()
                    if resume_obs:
                        acc_state = (acc_state + f"\nObservation: {resume_obs}").rstrip()

                if resume_list:
                    last_prompt_override = acc_state

            obs, info, done = next_obs, info_after, done_act
            last_prompt = last_prompt_override or next_obs  # 更新完整上下文
            last_display_obs = obs_display
            self._sync_sets_from_agent()
            if done:
                break

        # 如果还没 Finish，追加 Finish 样本（沿用原逻辑）
        if not done:
            produces = (plan_steps[-1] or {}).get("produces") if plan_steps else None
            final_nodes = list(self.sets.get(produces, [])) if produces else []
            final_attr: Optional[str] = None
            final_values: List[str] = []

            last_step = plan_steps[-1] if plan_steps else None
            if last_step:
                kind = last_step.get("kind")
                if kind == "node_feature":
                    nf_cfg = last_step.get("node_feature") or {}
                    final_attr = nf_cfg.get("attr")
                    if not final_nodes:
                        ref = nf_cfg.get("id")
                        if not ref:
                            requires = last_step.get("requires") or []
                            ref = requires[-1] if requires else None
                        final_nodes = list(self._members_for_ref(ref))
                    final_values = self._node_feature_values(final_nodes, final_attr)
                else:
                    if not final_nodes:
                        requires = last_step.get("requires") or []
                        ref = requires[-1] if requires else None
                        final_nodes = list(self._members_for_ref(ref))
                    final_values = self._format_general_values(final_nodes)

            cleaned_values = [
                val.strip() for val in final_values if isinstance(val, str) and val.strip()
            ]
            if cleaned_values:
                ordered_unique = list(dict.fromkeys(cleaned_values))
                final_answer = ", ".join(ordered_unique)
            else:
                final_answer = ""

            finish_step_idx = logical_idx
            finish_step = {"kind": "finish", "uid": "finish"}
            if self._thought_mode == "recap_neutral":
                recap_sentence = self._describe_step_context() or self._build_history_prefix()
                finish_thought = self._wrap_thought(
                    self._compose_recap_neutral_thought(
                        recap_sentence,
                        nonce=f"rec-{finish_step_idx}",
                    )
                )
            else:
                answer_hint = final_answer or "the derived answer"
                finish_thought = self._wrap_thought(f"Confirm {answer_hint} and finish the task.")

            self._append_sft_record(
                step_index=finish_step_idx,
                phase="thought",
                state=obs,
                action_text=finish_thought,
                step_kind="finish",
            )
            obs, info, done = ensure_action_phase(self.env, finish_thought)

            if not done:
                finish_action = {
                    "name": "Finish",
                    "args": {"final answer": final_answer},
                }
                action_text = json.dumps(finish_action, ensure_ascii=False)
                state_before_action = obs
                next_obs, reward, done, step_info = self.env.step(finish_action)
                self._append_sft_record(
                    step_index=finish_step_idx + 1,
                    phase="action",
                    state=state_before_action,
                    action_text=action_text,
                    step_kind="finish",
                    action_json=finish_action,
                    reward=reward,
                    done=done,
                    err_code=step_info.get("err_code"),
                    observation=step_info.get("last_observation") or next_obs,
                )
                obs, info = next_obs, step_info
                self._sync_sets_from_agent()

    def _merge_history(self, last_display_obs: Optional[str], current_obs: str) -> str:
        """给 thought 用的 state 构造器。

        目前简单返回当前 obs；如果你想把前史串进去，可以在这里接入
        self._build_history_prefix 之类的逻辑。
        """
        return current_obs

    # --- helpers ---------------------------------------------------------
    def _node_label(self, node_id: str) -> str:
        name = fetch_name(self.agent.gfunc, node_id)
        if name and name != node_id:
            return f"{name} ({node_id})"
        return node_id

    def _set_preview(self, set_name: str, limit: int = 3) -> str:
        nodes = self.sets.get(set_name, [])
        if not nodes:
            return set_name
        labels = [self._node_label(n) for n in nodes[:limit]]
        suffix = "" if len(nodes) <= limit else f" …(+{len(nodes)-limit})"
        return f"{set_name}=[{', '.join(labels)}{suffix}]"

    def _normalize_mid(self, value: str) -> str:
        val = str(value or "").strip()
        if val.startswith("ns:"):
            val = val[3:]
        return val

    def _as_mid(self, value: Any) -> Optional[str]:
        if not isinstance(value, str):
            return None
        norm = self._normalize_mid(value)
        if norm.startswith(("m.", "g.")):
            return norm
        return None

    def _stringify_feature_value(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, (list, tuple, set)):
            for item in value:
                text = self._stringify_feature_value(item)
                if text:
                    return text
            return None
        text = str(value).strip()
        return text or None

    def _members_for_ref(self, ref: Any) -> List[Any]:
        if ref is None:
            return []
        resolved = self._resolve_ref(ref)
        refs: Sequence[Any]
        if isinstance(resolved, (list, tuple)):
            refs = list(resolved)
        else:
            refs = [resolved]
        members: List[Any] = []
        for item in refs:
            key = item if isinstance(item, str) else None
            if key:
                seq = self.sets.get(key, [])
                if seq:
                    members.extend(seq)
                    continue
            if isinstance(ref, str):
                seq = self.sets.get(ref, [])
                if seq:
                    members.extend(seq)
        return members

    def _node_feature_values(self, candidates: Sequence[Any], attr: Optional[str]) -> List[str]:
        results: List[str] = []
        for item in candidates:
            if item is None:
                continue
            mid = self._as_mid(item)
            if mid:
                value_text: Optional[str] = None
                if attr and attr != "name":
                    try:
                        raw_value = self.agent.gfunc.get_feature(mid, attr)
                    except Exception:
                        raw_value = None
                    value_text = self._stringify_feature_value(raw_value)
                elif attr == "name":
                    value_text = fetch_name(self.agent.gfunc, mid)
                if not value_text:
                    value_text = self._node_label(mid)
                if value_text:
                    results.append(value_text)
                continue
            value_text = self._stringify_feature_value(item)
            if value_text:
                results.append(value_text)
        return results

    def _format_general_values(self, candidates: Sequence[Any]) -> List[str]:
        out: List[str] = []
        for item in candidates:
            if item is None:
                continue
            mid = self._as_mid(item)
            if mid:
                value = self._node_label(mid)
            else:
                value = self._stringify_feature_value(item)
            if value:
                out.append(value)
        return out

    def _value_label(self, value: str) -> Optional[str]:
        mid = self._normalize_mid(value)
        if not mid.startswith(("m.", "g.")):
            return None
        if mid in self._value_label_cache:
            return self._value_label_cache[mid]
        label = fetch_name(self.agent.gfunc, mid)
        if label:
            self._value_label_cache[mid] = label
            return label
        return None

    def _format_value(self, attr: Optional[str], value: Any) -> str:
        if isinstance(value, str):
            label = self._value_label(value)
            mid = self._normalize_mid(value)
            if label and label != mid:
                return f'"{label}" ({mid})'
            if mid.startswith(("m.", "g.")):
                return mid
            return f'"{value}"'
        if isinstance(value, (int, float)):
            return str(value)
        return json.dumps(value, ensure_ascii=False)

    def _relation_hint(self, rel: str, reverse: bool) -> str:
        if not rel:
            return "the relation"
        direction = "reverse " if reverse else ""
        return f"{direction}{rel}"

    def _sets_meta_summary(self, set_name: Optional[str]) -> Optional[str]:
        if not set_name or not self.sets_meta_state:
            return None
        sets_meta = self.sets_meta_state.get("sets_meta") or {}
        meta = sets_meta.get(set_name)
        if not isinstance(meta, dict):
            return None
        summary = meta.get("summary") or (meta.get("actual") or {}).get("summary")
        if summary:
            return summary
        size = meta.get("size")
        if isinstance(size, int):
            return f"{size} candidate{'s' if size != 1 else ''}"
        return None

    def _relation_keyword(self, rel: Optional[str]) -> str:
        if not rel:
            return ""
        parts = rel.split(".")
        keyword = parts[-1] if parts else rel
        keyword = keyword.replace("_", " ").strip()
        return keyword

    def _relation_goal_from_name(self, rel: Optional[str]) -> Optional[str]:
        keyword = self._relation_keyword(rel)
        if not keyword:
            return None
        return f"{keyword} candidates"

    def _target_label_for_produces(self, produces: Optional[str], rel: Optional[str]) -> str:
        summary = self._sets_meta_summary(produces)
        if summary:
            return summary
        if produces:
            goal = self.plan_goals.get(str(produces))
            if goal:
                return goal
        rel_goal = self._relation_goal_from_name(rel)
        if rel_goal:
            return rel_goal
        return "the next nodes needed"

    def _infer_plan_goal(self, step: Dict[str, Any]) -> str:
        produces = step.get("produces")
        summary = self._sets_meta_summary(produces)
        if summary:
            return summary
        kind = step.get("kind")
        if kind == "hop":
            rel = (step.get("hop") or {}).get("rel")
            rel_goal = self._relation_goal_from_name(rel)
            if rel_goal:
                return rel_goal
        if kind == "node_feature":
            nf_cfg = step.get("node_feature") or {}
            attr = nf_cfg.get("attr")
            if attr:
                attr_text = attr.replace("_", " ")
                return f"{attr_text} values"
        if kind == "retrieve":
            anchor_id = (step.get("retrieve") or {}).get("anchor_id")
            label = self._value_label(anchor_id) if anchor_id else None
            if label:
                return f"{label} as the anchor entity"
        return "the next nodes needed"

    def _question_mentions(self, text: Optional[str]) -> bool:
        if not text:
            return False
        clean = re.sub(r"[^a-z0-9]+", " ", text.lower())
        if not clean:
            return False
        question = re.sub(r"[^a-z0-9]+", " ", (self._question_hint or "").lower())
        compressed_question = question.replace(" ", "")
        compressed_clean = clean.replace(" ", "")
        return clean in question or compressed_clean in compressed_question

    def _ensure_sentence(self, text: str) -> str:
        clean = (text or "").strip()
        if not clean:
            return ""
        if clean[-1] not in ".!?":
            clean += "."
        return clean

    def _describe_step_context(self) -> str:
        if self.sets_meta_state is None:
            return ""
        last_id = (self.sets_meta_state.get("last_set_id") or "").strip()
        sets_meta = self.sets_meta_state.get("sets_meta") or {}
        if not last_id or last_id not in sets_meta:
            return ""
        nodes = self.sets.get(last_id, [])
        if nodes:
            labels = [self._node_label(n) for n in nodes[:3]]
            label_text = ", ".join(labels)
            if len(nodes) > 3:
                label_text += f" …(+{len(nodes) - 3})"
            return f"I'm currently holding {label_text} from the previous step."
        summary = self._sets_meta_summary(last_id)
        if summary:
            return f"So far I've gathered {summary}."
        return ""

    def _describe_retrieve(self, action: Dict[str, Any], planner_step: Optional[Dict[str, Any]]) -> str:
        args = action.get("args", {})
        display = args.get("display")
        keyword = args.get("keyword") or ""
        target = display or keyword
        if not target and planner_step:
            anchor_id = (planner_step.get("retrieve") or {}).get("anchor_id")
            if anchor_id:
                label = self._value_label(anchor_id)
                target = label or anchor_id
        if target:
            return f'Pin down key entity "{target}" to anchor the reasoning.'
        return "Locate the most relevant entity mentioned in the question."

    def _describe_hop(self, action: Dict[str, Any], planner_step: Optional[Dict[str, Any]]) -> str:
        args = action.get("args", {})
        rel = args.get("rel", "")
        reverse = bool(args.get("reverse", False)) or action.get("name") == "ReverseHop"
        src_ids = args.get("src") or []
        if src_ids:
            src_preview = ", ".join(self._node_label(n) for n in src_ids[:2])
            if len(src_ids) > 2:
                src_preview += " …"
        else:
            src_preview = "the current candidates"
        hint = self._relation_hint(rel, reverse)
        produces = planner_step.get("produces") if planner_step else None
        target_text = self._target_label_for_produces(produces, rel)
        reason = ""
        rel_keyword = self._relation_keyword(rel)
        if rel_keyword and self._question_mentions(rel_keyword):
            reason = f" because the question mentions {rel_keyword}"
        return f"Follow {hint} from {src_preview} to reach {target_text}{reason}."

    def _attribute_domain_hint(self, attr: Optional[str]) -> str:
        if not attr:
            return "relevant"
        a = str(attr).lower()
        if a.startswith("location") or "country" in a or "state" in a or "city" in a:
            return "location-related"
        if a.startswith("film") or "movie" in a:
            return "film-related"
        if a.startswith("sports") or "team" in a or "league" in a:
            return "sports-related"
        if a.startswith("people") or "person" in a:
            return "person-related"
        if a.startswith("organization") or "org" in a:
            return "organization-related"
        if a.startswith("education") or "school" in a or "university" in a:
            return "education-related"
        if a.startswith("music") or "song" in a:
            return "music-related"
        if a.startswith("date") or "year" in a or "time" in a:
            return "time-related"
        if a in {"name"}:
            return "factual"
        if a in {"id", "mid", "node_id"}:
            return "identifier-related"
        return "relevant"

    def _describe_filter(self, action: Dict[str, Any], planner_step: Optional[Dict[str, Any]]) -> str:
        args = action.get("args", {})
        from_set = args.get("from_set")
        attr = args.get("attr")
        op = args.get("op", "==")
        value = args.get("value")
        from_text = self._set_preview(from_set) if from_set else "current candidates"
        if attr in {"id", "mid", "node_id"}:
            mid = self._normalize_mid(str(value))
            label = self._value_label(value) if isinstance(value, str) else None
            if label:
                return (
                    f'Keep nodes in {from_text} whose identifiers match "{label}" ({mid}).'
                )
            return f"Keep nodes in {from_text} whose identifier {op} {mid}."
        formatted_value = self._format_value(attr, value)
        domain = self._attribute_domain_hint(attr)
        goal = ""
        if planner_step:
            produces = planner_step.get("produces")
            if produces:
                target = self._target_label_for_produces(produces, None)
                goal = f" to refine {target}"
        expect = f" Expect the candidates to become more focused based on {domain} attributes."
        return f"Filter {from_text} keeping nodes where {attr} {op} {formatted_value}{goal}.{expect}"

    def _describe_order(self, action: Dict[str, Any]) -> str:
        args = action.get("args", {})
        attr = args.get("attr")
        direction = str(args.get("dir", "ASC")).upper()
        from_set = args.get("from_set")
        from_text = self._set_preview(from_set) if from_set else "current candidates"
        reason = ""
        if attr and attr.lower() in (self._question_hint or "").lower():
            reason = " so the attribute mentioned in the question surfaces early"
        domain = self._attribute_domain_hint(attr)
        expect = f" Expect the candidates to become more focused based on {domain} attributes."
        return f"Sort {from_text} by {attr} in {direction} order{reason}.{expect}"

    def _describe_topk(self, action: Dict[str, Any]) -> str:
        args = action.get("args", {})
        k = int(args.get("k", 1))
        from_set = args.get("from_set")
        from_text = self._set_preview(from_set) if from_set else "the sorted candidates"
        qualifier = "most relevant nodes"
        if k == 1:
            qualifier = "single best candidate"
        return f"Keep the top {k} entries from {from_text} to focus on the {qualifier}."

    def _describe_set_op(self, name: str, action: Dict[str, Any]) -> str:
        args = action.get("args", {})
        sets = args.get("sets") or []
        previews = [self._set_preview(s) for s in sets]
        joined = ", ".join(previews)
        if name == "Union":
            return f"Combine sets {joined} to gather all supporting candidates."
        if name == "Intersect":
            return f"Keep the overlap of sets {joined} so only jointly supported nodes remain."
        return f"Remove later sets from {joined} to eliminate already-handled nodes."

    def _describe_node_feature(self, action: Dict[str, Any]) -> str:
        args = action.get("args", {})
        ids = args.get("ids") or []
        attr = args.get("attr")
        if ids:
            labels = ", ".join(self._node_label(n) for n in ids[:2])
            if len(ids) > 2:
                labels += " …"
        else:
            labels = "the target node"
        attr_text = attr or "the requested attribute"
        attr_hint = attr.replace("_", " ") if attr else ""
        reason = ""
        if attr_hint and self._question_mentions(attr_hint):
            reason = f" because the question asks about {attr_hint}"
        domain = self._attribute_domain_hint(attr)
        expect = f" Expect to surface some {domain} attributes from the target nodes."
        return f"Read {attr_text} from {labels} to surface concrete facts{reason}.{expect}"

    def _lowercase_leading_word(self, text: str) -> str:
        for idx, ch in enumerate(text):
            if ch.isalpha():
                return text[:idx] + ch.lower() + text[idx + 1 :]
        return text

    def _wrap_thought(self, text: str, hint: Optional[str] = None) -> str:
        # Guard: ensure textual thought even if caller passes non-string.
        if isinstance(text, (dict, list)):
            try:
                text = json.dumps(text, ensure_ascii=False)
            except Exception:
                text = str(text)
        clean = (text or "").strip()
        # Strip any existing 'Thought:' prefix to avoid double-wrapping.
        low = clean.lower()
        if low.startswith("thought:"):
            clean = clean[len("thought:") :].lstrip(" :")
        # If the content still looks like raw JSON/dict, fallback to a safe sentence.
        if clean.startswith("{") or clean.startswith("["):
            clean = "Execute the planned action to continue solving the question."
        if not clean:
            clean = "Execute the planned action to continue solving the question."
        if hint:
            clean = f"{clean} {hint}".strip()
        if clean[-1] not in ".!?":
            clean += "."
        return f"Thought: {clean}"
    
    def _stringify_state(self, state: Any) -> str:
        if isinstance(state, str):
            return state
        return json.dumps(state, ensure_ascii=False)

    def _append_sft_record(
        self,
        *,
        step_index: int,
        phase: str,
        state: Any,
        action_text: str,
        step_kind: Optional[str] = None,
        action_json: Optional[Dict[str, Any]] = None,
        reward: Optional[float] = None,
        done: Optional[bool] = None,
        err_code: Optional[Any] = None,
        meta: Optional[Dict[str, Any]] = None,
        observation: Optional[Any] = None,
    ) -> None:
        state_text = self._stringify_state(state)
        action_text_out = action_text
        action_json_out = copy.deepcopy(action_json) if action_json is not None else None
        observation_text = self._stringify_state(observation) if observation is not None else None

        # 若是 RetrieveNode 且存在展示用 keyword，则写盘时改为可读文本，不影响执行时的 MID。
        if (
            isinstance(action_json_out, dict)
            and (action_json_out.get("name") or "").strip() == "RetrieveNode"
        ):
            disp_kw = action_json_out.pop("_display_keyword", None)
            if disp_kw:
                try:
                    args = action_json_out.setdefault("args", {})
                    args["keyword"] = disp_kw
                    action_text_out = json.dumps(action_json_out, ensure_ascii=False)
                except Exception:
                    pass

        if self.alias_view is not None:
            try:
                state_text = self.alias_view.text_to_alias(state_text)
            except Exception:
                pass
            if action_json is not None:
                try:
                    aliased = self.alias_view.action_to_alias(action_json)
                except Exception:
                    aliased = action_json
                action_json_out = aliased
                try:
                    action_text_out = json.dumps(aliased, ensure_ascii=False)
                except Exception:
                    action_text_out = action_text
            try:
                action_text_out = self.alias_view.text_to_alias(action_text_out)
            except Exception:
                pass
            if observation_text is not None:
                try:
                    observation_text = self.alias_view.text_to_alias(observation_text)
                except Exception:
                    pass

        record: Dict[str, Any] = {
            "qid": self.qid,
            "question": self.question,
            "step_index": step_index,
            "phase": phase,
            "state": state_text,
            "state_linear": state_text,
            "action": action_text_out,
        }
        if self._plan_step_total > 0:
            record["plan_step_total"] = self._plan_step_total
        if step_kind is not None:
            record["step_kind"] = step_kind
        if self.alias_view is not None:
            record["alias_mode"] = self.alias_mode
        if action_json_out is not None:
            record["action_json"] = action_json_out
            if self.alias_view is not None and action_json is not None and action_json_out != action_json:
                record["action_canonical"] = action_json
        if reward is not None:
            record["reward"] = reward
        if done is not None:
            record["done"] = bool(done)
        if err_code is not None:
            record["err_code"] = err_code
        if meta is not None:
            record["meta"] = meta
        if observation_text is not None:
            record["observation"] = observation_text
        self.records.append(record)
        warn_flag = bool(err_code)
        warn_label = err_code
        if not warn_flag and isinstance(meta, dict) and meta.get("auto_reverse"):
            warn_flag = True
            warn_label = "auto_reverse_applied"
        if warn_flag:
            self.warning_events.append(
                {
                    "step_index": step_index,
                    "phase": phase,
                    "err_code": warn_label,
                }
            )

    def _resolve_ref(self, ref: Any) -> Any:
        if isinstance(ref, list):
            return [self._resolve_ref(r) for r in ref]
        if isinstance(ref, tuple):
            return tuple(self._resolve_ref(list(ref)))
        if not isinstance(ref, str):
            return ref
        key = ref
        if key in self.sets:
            return key
        if key in self.uid_to_set:
            mapped = self.uid_to_set[key]
            if mapped in self.sets:
                return mapped
            return mapped
        if key.startswith("ret:"):
            inner = key[4:]
            mapped = self.uid_to_set.get(inner)
            if mapped:
                return mapped
        if key and key[0] in {"s", "S"} and key[1:].isdigit():
            alt = "S" + key[1:]
            if alt in self.sets:
                return alt
            mapped = self.uid_to_set.get(alt) or self.uid_to_set.get(key)
            if mapped:
                return mapped
        return key

    def _extract_members(self, members: Any) -> List[str]:
        if members is None:
            return []
        if isinstance(members, (set, tuple)):
            members = list(members)
        if not isinstance(members, list):
            return [str(members)]
        out: List[str] = []
        for item in members:
            if isinstance(item, dict):
                sig = None
                for key in ("mid", "id", "to", "src", "value"):
                    val = item.get(key)
                    if val:
                        sig = val
                        break
                if sig is None and hasattr(self.agent, "_record_signature"):
                    try:
                        sig = self.agent._record_signature(item)
                    except Exception:
                        sig = None
                if sig is not None:
                    out.append(str(sig))
                    continue
            out.append(str(item))
        return out

    def _sync_sets_from_agent(self) -> None:
        cur = getattr(self.agent, "_current", None)
        state = getattr(cur, "state", None) if cur is not None else None
        if not isinstance(state, dict):
            return
        sets_meta = state.get("sets_meta") or {}
        if not isinstance(sets_meta, dict):
            return
        self.sets_meta_state = {
            "sets_meta": sets_meta,
            "last_set_id": state.get("last_set_id"),
        }
        for name, meta in sets_meta.items():
            if not name or not isinstance(meta, dict):
                continue
            members = meta.get("members")
            if members is None:
                actual = meta.get("actual")
                if isinstance(actual, dict):
                    members = actual.get("members")
            if members is None:
                continue
            extracted = self._extract_members(members)
            self.sets[str(name)] = extracted

    def _materialise_action(self, step: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        kind = step.get("kind")
        produces = step.get("produces")
        if kind == "retrieve":
            anchor_id = (step.get("retrieve") or {}).get("anchor_id")
            if not anchor_id:
                return None
            name = fetch_name(self.agent.gfunc, anchor_id)
            self.sets[produces] = [anchor_id]
            # 生成 Retrieve 时仅用 keyword，不附带 display。keyword 优先用名称，否则用 anchor_id。
            disp = name or anchor_id
            args_payload = {"keyword": anchor_id if self._retrieve_use_mid else disp}
            # 记录一个展示用的 keyword，写出 SFT 时替换成名称但执行仍用 MID。
            return {"name": "RetrieveNode", "args": args_payload, "_display_keyword": disp}

        if kind == "hop":
            hop_cfg = step.get("hop") or {}
            bind_from_raw = hop_cfg.get("bind_from")
            bind_from = self._resolve_ref(bind_from_raw)
            rel = hop_cfg.get("rel")
            reverse = bool(hop_cfg.get("reverse", False))
            k = int(hop_cfg.get("k", 1))
            src_nodes = list(self.sets.get(bind_from, []))
            if not src_nodes:
                fallback = self._resolve_ref((step.get("requires") or [None])[-1])
                src_nodes = list(self.sets.get(fallback, []))
                if src_nodes:
                    bind_from = fallback
            if not src_nodes or not rel:
                logging.warning(
                    "hop unsupported (missing data) uid=%s bind_from_raw=%s bind_from=%s rel=%s reverse=%s src_nodes=%s available_sets=%s",
                    step.get("uid"),
                    bind_from_raw,
                    bind_from,
                    rel,
                    reverse,
                    src_nodes,
                    sorted(self.sets.keys()),
                )
                return None
            dest_nodes, filtered_srcs, pruned_srcs, reverse_only = compute_hop_targets(
                self.agent.gfunc, src_nodes, rel, reverse, k
            )
            if filtered_srcs:
                if pruned_srcs:
                    logging.info(
                        "hop prune uid=%s rel=%s removed=%d kept=%d first_removed=%s",
                        step.get("uid"),
                        rel,
                        len(pruned_srcs),
                        len(filtered_srcs),
                        pruned_srcs[:3],
                    )
                src_for_action = filtered_srcs
            else:
                src_for_action = src_nodes
                if pruned_srcs:
                    logging.warning(
                        "hop prune dropped all candidates uid=%s rel=%s; keeping original list",
                        step.get("uid"),
                        rel,
                    )
            if reverse_only:
                logging.info(
                    "hop reverse-only sources uid=%s rel=%s count=%d sample=%s",
                    step.get("uid"),
                    rel,
                    len(reverse_only),
                    reverse_only[:3],
                )
            self.sets[produces] = dest_nodes
            logging.info(
                "hop materialised uid=%s from=%s rel=%s reverse=%s src_size=%d dest_size=%d",
                step.get("uid"),
                bind_from,
                rel,
                reverse,
                len(src_nodes),
                len(dest_nodes),
            )
            hop_name = "ReverseHop" if reverse else "ForwardHop"
            return {
                "name": hop_name,
                "args": {"src": src_for_action, "rel": rel, "k": k},
            }

        if kind == "sort":
            sort_cfg = step.get("sort") or {}
            from_set = self._resolve_ref(sort_cfg.get("from_set") or (step.get("requires") or [None])[-1])
            attr = sort_cfg.get("attr")
            direction = sort_cfg.get("dir", "ASC")
            base = self.sets.get(from_set, [])
            ordered = compute_order(self.agent.gfunc, base, attr, direction)
            self.sets[produces] = ordered
            return {
                "name": "OrderBy",
                "args": {"from_set": from_set, "attr": attr, "dir": direction},
            }

        if kind == "topk":
            top_cfg = step.get("topk") or {}
            from_set = self._resolve_ref(top_cfg.get("from_set") or (step.get("requires") or [None])[-1])
            k = int(top_cfg.get("k", 1))
            base = self.sets.get(from_set, [])
            self.sets[produces] = topk(base, k)
            return {"name": "TopK", "args": {"from_set": from_set, "k": k}}

        if kind == "filter":
            filt_cfg = step.get("filter") or {}
            from_set = self._resolve_ref(filt_cfg.get("from_set") or (step.get("requires") or [None])[-1])
            attr = filt_cfg.get("attr")
            op = filt_cfg.get("op", "==")
            value = filt_cfg.get("value")
            base = self.sets.get(from_set, [])
            helpers = list(step.get("helpers") or [])
            if helpers:
                # Defer to env.step so GraphAgent applies helper logic (reverse hops/intersect)
                self.sets.pop(produces, None)
                logging.debug(
                    "filter deferred to helpers uid=%s from=%s attr=%s helper_count=%d",
                    step.get("uid"),
                    from_set,
                    attr,
                    len(helpers),
                )
                if isinstance(value, str):
                    label = self._value_label(value)
                    if label:
                        self._value_label_cache[self._normalize_mid(value)] = label
                return {
                    "name": "Filter",
                    "args": {"from_set": from_set, "attr": attr, "op": op, "value": value},
                }
            filtered = compute_filter(self.agent.gfunc, base, attr, op, value)
            self.sets[produces] = filtered
            logging.info(
                "filter materialised uid=%s from=%s attr=%s op=%s value=%s base_size=%d kept=%d",
                step.get("uid"),
                from_set,
                attr,
                op,
                value,
                len(base),
                len(filtered),
            )
            if isinstance(value, str):
                label = self._value_label(value)
                if label:
                    self._value_label_cache[self._normalize_mid(value)] = label
            return {"name": "Filter", "args": {"from_set": from_set, "attr": attr, "op": op, "value": value}}

        if kind in {"union", "intersect", "diff"}:
            sets = (step.get(kind) or {}).get("sets") or list(step.get("requires") or [])
            resolved_sets = [self._resolve_ref(s) for s in sets]
            expanded = [self.sets.get(s, []) for s in resolved_sets]
            if not expanded:
                return None
            base = set(expanded[0])
            if kind == "union":
                for seq in expanded[1:]:
                    base.update(seq)
                result = list(base)
                op_name = "Union"
            elif kind == "intersect":
                for seq in expanded[1:]:
                    base.intersection_update(seq)
                result = list(base)
                op_name = "Intersect"
            else:
                for seq in expanded[1:]:
                    base.difference_update(seq)
                result = list(base)
                op_name = "Diff"
            self.sets[produces] = result
            return {"name": op_name, "args": {"sets": resolved_sets}}

        if kind == "node_feature":
            nf_cfg = step.get("node_feature") or {}
            attr = nf_cfg.get("attr")
            id_ref = self._resolve_ref(nf_cfg.get("id") or (step.get("requires") or [None])[-1])
            ids = list(self.sets.get(id_ref, []))
            if not ids:
                return None
            self.sets[produces] = ids
            return {"name": "NodeFeature", "args": {"ids": ids, "attr": attr}}

        logging.debug("unsupported step kind=%s uid=%s", kind, step.get("uid"))
        return None

    def _build_history_prefix(self) -> str:
        if not self._history_summaries:
            return ""
        tail = self._history_summaries[-3:]
        templates = [
            "So far, {}",
            "Previously, {}",
            "Up to this point, {}",
            "With that done, {}",
        ]
        start_idx = len(self._history_summaries) - len(tail)
        sentences: List[str] = []
        for offset, summary in enumerate(tail):
            clean = summary.strip().rstrip(". ")
            idx = (start_idx + offset) % len(templates)
            base = templates[idx].format(self._lowercase_leading_word(clean))
            sentences.append(self._ensure_sentence(base))
        return " ".join(sentences)

    def _neutral_thought_sentence(self, *, nonce: str) -> str:
        if not self._include_thought_nonce:
            return "I should decide the next action based on the current context."
        token = hashlib.sha1(f"{self.qid}|{nonce}".encode("utf-8")).hexdigest()[:8]
        # Keep the nonce in the same sentence so GraphAgent thought sanitization
        # doesn't drop it during sentence selection.
        return f"I should decide the next action based on the current context [t={token}]."

    def _compose_recap_neutral_thought(self, recap_sentence: str, *, nonce: str) -> str:
        sentences: List[str] = []
        if recap_sentence:
            sentences.append(self._ensure_sentence(recap_sentence))
        sentences.append(self._ensure_sentence(self._neutral_thought_sentence(nonce=nonce)))
        return " ".join([s for s in sentences if s]).strip()

    def _generate_thought(
        self,
        step: Dict[str, Any],
        action: Dict[str, Any],
        next_step: Optional[Dict[str, Any]] = None,
        *,
        nonce: Optional[str] = None,
    ) -> str:
        name = action.get("name")
        text: Optional[str] = None
        context_hint = self._describe_step_context()
        if self._thought_mode == "recap_neutral":
            recap_sentence = context_hint or self._build_history_prefix()
            combined = self._compose_recap_neutral_thought(
                recap_sentence,
                nonce=nonce or f"hist-{len(self._history_summaries)}",
            )
            self._history_summaries.append(
                self._ensure_sentence("I should decide the next action based on the current context")
            )
            return combined
        if name == "RetrieveNode":
            text = self._describe_retrieve(action, step)
        elif name == "Hop":
            text = self._describe_hop(action, step)
        elif name == "Filter":
            text = self._describe_filter(action, step)
        elif name == "OrderBy":
            text = self._describe_order(action)
        elif name == "TopK":
            text = self._describe_topk(action)
        elif name in {"Union", "Intersect", "Diff"}:
            text = self._describe_set_op(name, action)
        elif name == "NodeFeature":
            text = self._describe_node_feature(action)
        fallback = f"Continue executing {name or 'this step'}."
        desc_sentence = text or fallback
        recap_sentence = context_hint or self._build_history_prefix()
        expect_sentence = self._build_expectation(name, action, next_step)
        fallback_sentence = self._build_fallback(name, action)
        sentences: List[str] = []
        if recap_sentence:
            sentences.append(self._ensure_sentence(recap_sentence))
        sentences.append(self._ensure_sentence(desc_sentence))
        if expect_sentence:
            sentences.append(self._ensure_sentence(expect_sentence))
        if fallback_sentence:
            sentences.append(self._ensure_sentence(fallback_sentence))
        combined = " ".join(sentences).strip()
        summary = self._ensure_sentence(text or fallback)
        self._history_summaries.append(summary)
        return combined

    def _build_ambiguous_thought(self, step: Dict[str, Any], action: Dict[str, Any], noise_meta: Dict[str, Any]) -> Optional[str]:
        """Build an ambiguous thought mentioning two plausible choices (current vs alternative)."""
        name = action.get("name")
        args = action.get("args") or {}
        alt_rel = noise_meta.get("relation")
        alt_feat = noise_meta.get("feature")
        # Only proceed if we have an alternative signal
        if name in {"Hop", "ForwardHop", "ReverseHop"}:
            rel_gt = args.get("rel")
            if not alt_rel or not rel_gt or alt_rel == rel_gt:
                return None
            return (
                f"Thought: I currently hold {self._describe_step_context() or 'the latest set'}. "
                f"Two relations look plausible: {alt_rel} (trying now) vs {rel_gt} (backup). "
                f"I will try this path first; if it is empty or odd, I will Expand back to the previous step and switch to the alternative."
            )
        if name == "NodeFeature":
            attr_gt = args.get("attr")
            if not alt_feat or not attr_gt or alt_feat == attr_gt:
                return None
            return (
                f"Thought: I have the current candidates ready. Two attributes could work: {alt_feat} (trying now) vs {attr_gt} (backup). "
                f"I will read this first; if missing or odd, I will Expand back to the previous step and try the alternative."
            )
        return None

    def _build_expectation(self, name: Optional[str], action: Dict[str, Any], next_step: Optional[Dict[str, Any]]) -> Optional[str]:
        if not name:
            return None
        args = action.get("args", {}) or {}
        if name in {"Hop", "ForwardHop", "ReverseHop"}:
            rel = args.get("rel") or ""
            direction = self._relation_direction_hint(rel) or "relevant"
            next_attr = self._next_attr_hint(next_step)
            core = f"Expect to expand into {direction} neighbors"
            if next_attr:
                core += f" and surface context for later checks on {next_attr}"
            else:
                core += " and surface candidates for later steps"
            return core + "."
        if name == "Filter":
            next_attr = self._next_attr_hint(next_step)
            if next_attr:
                return f"Expect to narrow the current set before examining {next_attr} later."
            return "Expect to narrow the current set so following steps can use it more precisely."
        if name == "OrderBy":
            next_attr = self._next_attr_hint(next_step)
            if next_attr:
                return f"Expect to reorder candidates to make later checks on {next_attr} simpler."
            return "Expect to reorder candidates so the next selection is simpler."
        if name == "TopK":
            k = args.get("k")
            return f"Keep top-{k} items to focus subsequent reasoning."
        if name in {"Union", "Intersect", "Diff"}:
            return f"Combine sets to reshape candidates before moving on."
        if name == "NodeFeature":
            attr = args.get("attr") or ""
            return f"Read {attr} to surface facts for the following decision."
        if name == "RetrieveNode":
            return "Ground the query with anchor entities to start the path."
        return None

    def _build_fallback(self, name: Optional[str], action: Dict[str, Any]) -> Optional[str]:
        if not name:
            return None
        if name in {"Hop", "ForwardHop", "ReverseHop", "Filter", "OrderBy", "TopK"}:
            return "If this step is empty or looks off, I will Expand back to the previous step and try another path."
        return None

    def _relation_direction_hint(self, rel: Optional[str]) -> Optional[str]:
        if not rel:
            return None
        s = str(rel).lower()
        if any(tok in s for tok in ["education", "school", "university", "college"]):
            return "school-related"
        if any(tok in s for tok in ["person", "people", "actor", "artist", "author"]):
            return "person-related"
        if any(tok in s for tok in ["location", "place", "city", "country", "state"]):
            return "location-related"
        if any(tok in s for tok in ["film", "movie", "tv", "media", "episode", "character"]):
            return "media-related"
        if any(tok in s for tok in ["sports", "team", "athlete", "league", "coach"]):
            return "sports-related"
        if any(tok in s for tok in ["government", "politic", "office", "position", "election"]):
            return "government-related"
        return None

    def _next_attr_hint(self, next_step: Optional[Dict[str, Any]]) -> Optional[str]:
        if not isinstance(next_step, dict):
            return None
        kind = str(next_step.get("kind") or "").lower()
        if kind == "filter":
            nf = next_step.get("filter") or {}
            return nf.get("attr")
        if kind == "orderby":
            nf = next_step.get("order_by") or next_step.get("order") or {}
            return nf.get("attr")
        if kind == "node_feature":
            nf = next_step.get("node_feature") or {}
            return nf.get("attr")
        # For hop/topk/others we skip exposing action/type, keep it abstract
        return None


    def _ensure_question_dir(self) -> Optional[Path]:
        if not self.text_output_dir:
            return None
        if self._question_dir is None:
            safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", self.qid).strip("_") or "question"
            qdir = self.text_output_dir / safe
            qdir.mkdir(parents=True, exist_ok=True)
            meta_path = qdir / "question.txt"
            meta_path.write_text(f"Question: {self.question}\n", encoding="utf-8")
            self._question_dir = qdir
        return self._question_dir

    def _write_full_log(self, records: list[dict]) -> None:
        """按 JSONL 顺序输出文本日志，每条记录一个文件，避免跳步。"""
        qdir = self._ensure_question_dir()
        if qdir is None:
            return
        # 清理旧的逐步日志
        for old in qdir.glob("step_*.txt"):
            try:
                old.unlink()
            except Exception:
                pass

        ordered = sorted(records, key=lambda r: (int(r.get("step_index", 0)), str(r.get("phase", ""))))
        for rec in ordered:
            step_idx = int(rec.get("step_index", 0))
            phase = str(rec.get("phase") or "")
            fname = qdir / f"step_{step_idx:03d}_{phase}.txt"
            lines: list[str] = [
                f"Question: {self.question}",
                f"QID: {self.qid}",
                f"Step index: {step_idx}",
                f"Phase: {phase}",
                f"Step kind: {rec.get('step_kind')}",
                "",
                "State:",
            ]
            state = rec.get("state_linear") or rec.get("state")
            lines.append(state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=2))
            lines.append("")
            lines.append("Action:")
            action = rec.get("action")
            lines.append(action if isinstance(action, str) else json.dumps(action, ensure_ascii=False))
            obs = rec.get("observation")
            if obs is not None:
                lines.append("")
                lines.append("Observation:")
                lines.append(obs if isinstance(obs, str) else json.dumps(obs, ensure_ascii=False))
            reward = rec.get("reward")
            if reward is not None:
                lines.append(f"Reward: {reward}")
            done = rec.get("done")
            if done is not None:
                lines.append(f"Done: {bool(done)}")
            err = rec.get("err_code")
            if err is not None:
                lines.append(f"Err code: {err}")
            fname.write_text("\n".join(str(line) for line in lines) + "\n", encoding="utf-8")

    def _write_record_logs(self) -> None:
        """为每条 record 生成单独的文本，方便逐步对照 JSONL。"""
        qdir = self._ensure_question_dir()
        if qdir is None or not self.records:
            return

        def _safe_json(obj: Any) -> str:
            try:
                return json.dumps(obj, ensure_ascii=False)
            except Exception:
                return str(obj)

        for rec in self.records:
            idx = int(rec.get("step_index", -1))
            phase = str(rec.get("phase") or "unknown")
            fname = qdir / f"step_{idx:03d}_{phase}.txt"
            lines = [
                f"Question: {self.question}",
                f"Step index: {idx}",
                f"Phase: {phase}",
                f"Step kind: {rec.get('step_kind')}",
            ]
            if "plan_step_total" in rec:
                lines.append(f"Plan step total: {rec.get('plan_step_total')}")
            lines.append("")
            lines.append("State:")
            lines.append(str(rec.get("state_linear") or rec.get("state") or ""))
            lines.append("")
            label = "Thought" if phase == "thought" else "Action"
            action_line = rec.get("action")
            if phase == "action" and isinstance(rec.get("action_json"), dict):
                action_line = _safe_json(rec.get("action_json"))
            lines.append(f"{label}: {action_line}")
            if phase == "action":
                if "reward" in rec:
                    lines.append(f"Reward: {rec.get('reward')}")
                if "done" in rec:
                    lines.append(f"Done: {rec.get('done')}")
                if "err_code" in rec:
                    lines.append(f"Err code: {rec.get('err_code')}")
            lines.append("")
            if "meta" in rec:
                lines.append(f"Meta: {_safe_json(rec.get('meta'))}")
            fname.write_text("\n".join(str(l) for l in lines).rstrip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Freebase SFT data by replaying planner actions.")
    parser.add_argument("--dataset-name", required=True, help="Dataset name under tot/data (e.g. CWQ).")
    parser.add_argument("--data-dir", type=Path, help="Override dataset directory (default: tot/data/<dataset>).")
    parser.add_argument("--output", type=Path, default=Path("tot/sft/freebase_plan_sft.jsonl"))
    parser.add_argument("--text-output", type=Path, help="Optional human-readable log file for quick inspection.")
    parser.add_argument(
        "--warn-qids-output",
        type=Path,
        help="File to write questions filtered due to warnings (JSONL; defaults to <output>.warnings.txt).",
    )
    parser.add_argument("--limit", type=int, default=0, help="Number of questions to process (0 = all).")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--plan-retrieve-use-mid",
        action="store_true",
        help="Use planner anchor MIDs as RetrieveNode keywords to skip keyword search.",
    )
    parser.add_argument(
        "--hide-plan-in-prompt",
        action="store_true",
        help="Suppress planner stage progress/hints in rendered prompts while keeping the planner active.",
    )
    parser.add_argument(
        "--enforce-duplicate-thought",
        action="store_true",
        help="Keep GraphAgent duplicate-thought validation (may introduce reflection prompts). Default disables it for rollouts.",
    )
    parser.add_argument(
        "--schema-alias-modes",
        nargs="+",
        default=["canonical"],
        help="Schema alias modes to sample from (prop_only, short, nl, dbpedia, id). Include canonical to keep originals.",
    )
    parser.add_argument(
        "--schema-alias-ratio",
        type=float,
        default=0.0,
        help="Probability to replace canonical relations with aliases when dumping SFT (0 disables).",
    )
    parser.add_argument(
        "--schema-alias-map-out",
        type=Path,
        help="Optional path to save the alias tables used for this run (JSON). Defaults to <output>.alias_map.json when ratio>0.",
    )
    parser.add_argument(
        "--schema-alias-id-map",
        type=Path,
        help="Optional canonical->id JSON mapping for alias mode 'id'.",
    )
    parser.add_argument(
        "--schema-alias-id-prefix",
        default="r",
        help="Prefix when synthesizing id-style aliases.",
    )
    parser.add_argument(
        "--skip-qids-file",
        type=Path,
        help="Optional file containing question IDs to skip (one per line).",
    )
    parser.add_argument(
        "--only-qids-file",
        type=Path,
        help="Optional file containing question IDs to process exclusively; when set, other questions are skipped.",
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=1,
        help="Spawn N worker processes automatically (each handles one shard).",
    )
    parser.add_argument(
        "--parallel-index",
        type=int,
        default=None,
        help="Shard index for manual splitting (0-based, use with --parallel-total).",
    )
    parser.add_argument(
        "--parallel-total",
        type=int,
        default=None,
        help="Total shard count when using --parallel-index for manual parallelism.",
    )
    parser.add_argument(
        "--noise-enable",
        action="store_true",
        help="Enable noise injection during replay (uses NoiseManager profile).",
    )
    parser.add_argument(
        "--noise-prob",
        type=float,
        default=0.3,
        help="Base probability for noise per step (applied to hop/node_feature/retrieve).",
    )
    parser.add_argument(
        "--noise-chain-len",
        type=int,
        default=2,
        help="Noise chain length (number of consecutive noisy steps).",
    )
    parser.add_argument(
        "--noise-expose-mode",
        choices=["soft", "hard", "real", "strip"],
        default="soft",
        help="Exposure mode at the end of a noise chain.",
    )
    parser.add_argument(
        "--noise-expose-hint",
        action="store_true",
        help="Append a hint line when noise exposure happens.",
    )
    parser.add_argument(
        "--hf-upload-repo",
        default=None,
        help="HuggingFace dataset repo to upload partial outputs for durability (e.g. user/repo).",
    )
    parser.add_argument(
        "--hf-upload-subdir",
        default=None,
        help="Optional subdirectory inside the HF repo (e.g. CWQ_CP).",
    )
    parser.add_argument(
        "--hf-upload-token",
        default=os.getenv("HF_TOKEN"),
        help="Token for HuggingFace Hub uploads (defaults to HF_TOKEN env).",
    )
    parser.add_argument(
        "--hf-upload-batch-questions",
        type=int,
        default=0,
        help="Upload to HF after this many successfully generated questions across all workers.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.schema_alias_ratio < 0 or args.schema_alias_ratio > 1:
        raise ValueError("--schema-alias-ratio must be between 0 and 1.")

    base_out_path = args.output
    hf_progress_path: Optional[Path] = None
    if args.hf_upload_repo:
        if args.hf_upload_batch_questions <= 0:
            raise ValueError("--hf-upload-batch-questions must be > 0 when using --hf-upload-repo.")
        hf_progress_path = _derive_upload_state_path(base_out_path)
        if args.parallel_index is None:
            hf_progress_path.parent.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(FileNotFoundError):
                hf_progress_path.unlink()

    out_path = args.output
    warn_output_path = args.warn_qids_output
    if warn_output_path is None:
        warn_output_path = (
            out_path.with_suffix(out_path.suffix + ".warnings.txt")
            if out_path.suffix
            else Path(str(out_path) + ".warnings.txt")
        )

    if args.parallel_index is None and args.parallel_workers > 1:
        total = args.parallel_workers
        filtered_args = _strip_parallel_tokens(sys.argv[1:])
        processes: List[Tuple[subprocess.Popen, int]] = []
        shard_outputs: List[Path] = []
        shard_warnings: List[Path] = []
        coordinator: Optional[HFUploadManager] = None
        last_uploaded_generation = -1
        if args.hf_upload_repo and hf_progress_path is not None:
            coordinator = HFUploadManager(
                repo_id=args.hf_upload_repo,
                subdir=args.hf_upload_subdir,
                batch_questions=args.hf_upload_batch_questions,
                token=args.hf_upload_token,
                progress_path=hf_progress_path,
                shard_label="coordinator",
                local_output_path=out_path,
                output_handle=None,
                warn_output_path=warn_output_path,
            )
        logging.info(
            "Spawning %d workers for parallel execution (base output=%s)",
            total,
            out_path,
        )
        for shard_id in range(total):
            shard_cmd = (
                [sys.executable, "-m", "tot.sft.generate_freebase_plan_sft"]
                + filtered_args
                + [
                    f"--parallel-index={shard_id}",
                    f"--parallel-total={total}",
                ]
            )
            env = os.environ.copy()
            env["TOT_PARALLEL_SHARD"] = str(shard_id)
            if args.hf_upload_repo:
                env["TOT_COORDINATED_HF_UPLOAD"] = "1"
            proc = subprocess.Popen(shard_cmd, env=env)
            processes.append((proc, shard_id))
            shard_output, shard_warn, _ = _derive_shard_artifacts(
                out_path, warn_output_path, args.text_output, shard_id
            )
            shard_outputs.append(shard_output)
            shard_warnings.append(shard_warn)
        exit_code = 0
        active = {proc: shard_id for proc, shard_id in processes}
        try:
            while active:
                time.sleep(2.0)
                for proc in list(active.keys()):
                    ret = proc.poll()
                    if ret is None:
                        continue
                    shard_id = active.pop(proc)
                    if ret != 0:
                        logging.error("Shard %d exited with status %d", shard_id, ret)
                        exit_code = ret
                if coordinator:
                    generation = _progress_generation(hf_progress_path)
                    if generation > last_uploaded_generation:
                        logging.info("HF coordinator preparing incremental chunk for generation %d", generation)
                        offsets = _progress_offsets(hf_progress_path)
                        chunk_path = _derive_generation_chunk_path(out_path, generation)
                        chunk_written, new_offsets = _collect_incremental_chunk(
                            shard_outputs, offsets, chunk_path
                        )
                        if chunk_written:
                            coordinator.upload_chunk(chunk_path, generation=generation)
                            _update_progress_offsets(hf_progress_path, new_offsets)
                            logging.info(
                                "HF coordinator uploaded incremental file %s for generation %d",
                                chunk_path,
                                generation,
                            )
                        else:
                            logging.info(
                                "HF coordinator found no new data for generation %d; skipping upload",
                                generation,
                            )
                        last_uploaded_generation = generation
        except KeyboardInterrupt:
            logging.warning("KeyboardInterrupt received. Terminating workers...")
            for proc in list(active.keys()):
                proc.terminate()
            for proc in list(active.keys()):
                proc.wait()
            raise
        if exit_code != 0:
            sys.exit(exit_code)
        logging.info("All shards finished; merging outputs into %s", out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _merge_jsonl_files(shard_outputs, out_path)
        warn_output_path.parent.mkdir(parents=True, exist_ok=True)
        _merge_warning_logs(shard_warnings, warn_output_path)
        if coordinator:
            final_generation = max(last_uploaded_generation, _progress_generation(hf_progress_path))
            if final_generation > last_uploaded_generation:
                offsets = _progress_offsets(hf_progress_path)
                chunk_path = _derive_generation_chunk_path(out_path, final_generation)
                chunk_written, new_offsets = _collect_incremental_chunk(shard_outputs, offsets, chunk_path)
                if chunk_written:
                    coordinator.upload_chunk(chunk_path, generation=final_generation)
                    _update_progress_offsets(hf_progress_path, new_offsets)
            coordinator.finalize(upload_warnings=True)
        return

    data_dir = args.data_dir or (Path("tot") / "data" / args.dataset_name)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    noise_profile = None
    if args.noise_enable:
        p = max(0.0, float(args.noise_prob))
        noise_profile = {
            "enabled": True,
            "prob": p,
            "per_kind": {"hop": p},  # 只对 hop 生效
            "chain_len": int(args.noise_chain_len),
            "expose_mode": args.noise_expose_mode,
            "expose_hint": bool(args.noise_expose_hint),
            "skip_graph_prob": 0.0,  # 仅注入，不伪造
            "rel_synonyms_file": "tot/ontology/fb_synonyms.jsonl",
        }
    agent = build_agent(
        args.dataset_name,
        data_dir,
        hide_plan_hints=args.hide_plan_in_prompt,
        noise_profile=noise_profile,
        allow_duplicate_thought=not bool(args.enforce_duplicate_thought),
    )
    if args.plan_retrieve_use_mid:
        setattr(agent.args, "plan_retrieve_use_mid", True)
    env = GraphAgentEnv(
        agent=agent,
        stage_reward=0.0,
        final_success_reward=1.0,
        dataset_name=args.dataset_name,
        data_dir=str(data_dir),
    )

    dataset_items: List[Any] = list(getattr(env.dataset, "items", []))
    if not dataset_items:
        logging.warning("Dataset is empty; nothing to process.")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    written = 0
    skipped = 0
    skipped_by_list = 0
    skipped_not_in_only = 0
    warning_filtered = 0
    warning_entries: List[Dict[str, Any]] = []

    skip_qids: set[str] = set()
    if args.skip_qids_file:
        if not args.skip_qids_file.is_file():
            raise FileNotFoundError(f"Skip list not found: {args.skip_qids_file}")
        content = args.skip_qids_file.read_text(encoding="utf-8")
        skip_qids = {line.strip() for line in content.splitlines() if line.strip()}

    only_qids: set[str] = set()
    if args.only_qids_file:
        if not args.only_qids_file.is_file():
            raise FileNotFoundError(f"Only-list not found: {args.only_qids_file}")
        content = args.only_qids_file.read_text(encoding="utf-8")
        only_qids = {line.strip() for line in content.splitlines() if line.strip()}

    text_root: Optional[Path] = args.text_output
    if args.parallel_index is not None:
        if args.parallel_total is None or args.parallel_total <= 0:
            raise ValueError("--parallel-total must be provided when using --parallel-index")
        total = args.parallel_total
        if not (0 <= args.parallel_index < total):
            raise ValueError(f"--parallel-index must be in [0, {total}); got {args.parallel_index}")
        splits = _split_samples(dataset_items, total)
        dataset_items = splits[args.parallel_index]
        out_path, warn_output_path, shard_text_root = _derive_shard_artifacts(
            out_path, warn_output_path, text_root, args.parallel_index
        )
        if shard_text_root is not None:
            text_root = shard_text_root
        logging.info(
            "Shard %d/%d assigned %d samples. Output -> %s",
            args.parallel_index,
            total,
            len(dataset_items),
            out_path,
        )
    if text_root:
        text_root.mkdir(parents=True, exist_ok=True)
    text_handle: Optional[Any] = None  # legacy compat; no longer used

    # ---------------- Relation alias config (I/O only) ----------------
    alias_tables: Dict[str, RelationAliasMapper] = {}
    rel2id_map: Optional[Dict[str, str]] = None
    if args.schema_alias_id_map:
        try:
            raw = json.loads(Path(args.schema_alias_id_map).read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                rel2id_map = {str(k): str(v) for k, v in raw.items()}
        except Exception as exc:
            logging.warning("Failed to read --schema-alias-id-map=%s err=%s", args.schema_alias_id_map, exc)
    alias_map_out = args.schema_alias_map_out
    if alias_map_out is None and args.schema_alias_ratio > 0:
        alias_map_out = out_path.with_suffix(out_path.suffix + ".alias_map.json")
    if args.parallel_index is not None and alias_map_out is not None:
        alias_map_out = _derive_shard_file(alias_map_out, args.parallel_index)

    relation_vocab = sorted({str(r) for r in getattr(agent, "allowed_relations", []) if r})
    if not relation_vocab:
        relation_vocab = sorted({str(r) for r in getattr(agent.gfunc, "rel_types", []) if r})

    alias_plan_enabled = (args.schema_alias_ratio > 0 or alias_map_out is not None) and bool(relation_vocab)
    if alias_plan_enabled:
        alias_tables = build_alias_mappers(
            relation_vocab,
            args.schema_alias_modes,
            rel2id=rel2id_map,
            id_prefix=args.schema_alias_id_prefix,
        )
        if alias_map_out:
            payload = {
                "relations": relation_vocab,
                "modes": list(alias_tables.keys()),
                "tables": {
                    mode: {
                        "rel2alias": mapper.rel2alias,
                        "alias2rel": mapper.alias2rel,
                        "collisions": mapper.collisions,
                    }
                    for mode, mapper in alias_tables.items()
                },
            }
            alias_map_out.parent.mkdir(parents=True, exist_ok=True)
            alias_map_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            logging.info("Wrote alias map -> %s", alias_map_out)
        collisions_total = sum(len(v) for m in alias_tables.values() for v in m.collisions.values())
        logging.info(
            "Alias config: modes=%s ratio=%.3f relations=%d collisions=%d",
            ",".join(alias_tables.keys()),
            args.schema_alias_ratio,
            len(relation_vocab),
            collisions_total,
        )

    try:
        fout = out_path.open("w", encoding="utf-8")
    except Exception as exc:
        raise exc

    def _pick_alias_view() -> Optional[RelationAliasMapper]:
        if not alias_tables or args.schema_alias_ratio <= 0:
            return None
        if random.random() >= args.schema_alias_ratio:
            return None
        candidates = [m for m in alias_tables.keys() if m != "canonical"]
        if not candidates:
            return None
        mode = random.choice(candidates)
        return alias_tables.get(mode)

    shard_label = os.getenv("TOT_PARALLEL_SHARD")
    if not shard_label:
        shard_label = f"shard-{args.parallel_index}" if args.parallel_index is not None else "worker"
    coordinated_upload_mode = os.getenv("TOT_COORDINATED_HF_UPLOAD") == "1"
    progress_tracker_only = False
    upload_manager: Optional[HFUploadManager] = None
    if args.hf_upload_repo:
        if coordinated_upload_mode and args.parallel_index is not None:
            progress_tracker_only = True
        else:
            upload_manager = HFUploadManager(
                repo_id=args.hf_upload_repo,
                subdir=args.hf_upload_subdir,
                batch_questions=args.hf_upload_batch_questions,
                token=args.hf_upload_token,
                progress_path=hf_progress_path,
                shard_label=shard_label,
                local_output_path=out_path,
                output_handle=fout,
                warn_output_path=warn_output_path,
            )

    with fout:
        for sample in dataset_items:
            if args.limit and processed >= args.limit:
                break
            processed += 1

            qid = str(sample.qid)
            if only_qids and qid not in only_qids:
                skipped_not_in_only += 1
                continue
            if skip_qids and qid in skip_qids:
                skipped_by_list += 1
                continue

            try:
                obs, reward, done, info = env.reset(qid=sample.qid)
            except Exception as exc:
                logging.warning("reset failed qid=%s err=%s", sample.qid, exc)
                continue

            plan_steps = list(getattr(agent, "plan_linear", []) or [])
            if not plan_steps:
                skipped += 1
                continue

            rollout = PlanRollout(
                env,
                sample.question,
                str(sample.qid),
                sample.answer,
                text_output_dir=text_root,
                alias_view=_pick_alias_view(),
            )
            rollout.run(plan_steps)
            if not rollout.records:
                skipped += 1
                continue

            if rollout.warning_events:
                warning_filtered += 1
                warning_entries.append(
                    {
                        "qid": qid,
                        "question": sample.question,
                        "err_codes": sorted(
                            {
                                str(evt.get("err_code"))
                                for evt in rollout.warning_events
                                if evt.get("err_code")
                            }
                        ),
                        # Keep full per-step payloads (including evidence snapshots) for debugging.
                        "warning_steps": [
                            {k: v for k, v in (evt or {}).items() if v is not None}
                            for evt in rollout.warning_events
                            if isinstance(evt, dict)
                        ],
                    }
                )
                continue

            # 额外输出文本日志，按 JSONL 顺序写在 steps.txt
            try:
                rollout._write_full_log(rollout.records)
            except Exception:
                pass

            for rec in rollout.records:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += len(rollout.records)
            fout.flush()
            if upload_manager:
                upload_manager.notify_question_finished()
            elif progress_tracker_only and hf_progress_path is not None:
                _update_progress_file(hf_progress_path, args.hf_upload_batch_questions, 1)

            if processed % max(1, args.log_every) == 0:
                logging.info(
                    "processed=%d written=%d skipped=%d skip_list=%d skip_not_in_only=%d warn_filtered=%d output=%s",
                    processed,
                    written,
                    skipped,
                    skipped_by_list,
                    skipped_not_in_only,
                    warning_filtered,
                    out_path,
                )

    warn_output_path.parent.mkdir(parents=True, exist_ok=True)
    with warn_output_path.open("w", encoding="utf-8") as wout:
        for entry in warning_entries:
            wout.write(json.dumps(entry, ensure_ascii=False) + "\n")

    if upload_manager:
        upload_manager.finalize(upload_warnings=True)

    logging.info(
        "Done processed=%d written=%d skipped=%d skip_list=%d skip_not_in_only=%d warn_filtered=%d output=%s warn_log=%s",
        processed,
        written,
        skipped,
        skipped_by_list,
        skipped_not_in_only,
        warning_filtered,
        out_path,
        warn_output_path,
    )


if __name__ == "__main__":
    main()
