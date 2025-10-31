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
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from tot.agent.GraphAgent import GraphAgent
from tot.env.graph_agent_env import GraphAgentEnv
from tot.prompts.graph_prompts import graph_agent_prompt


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


def build_agent(dataset: str, data_dir: Path) -> GraphAgent:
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

    agent = GraphAgent(ConstantLLM(), args, graph_agent_prompt)
    if not hasattr(agent, "args"):
        setattr(agent, "args", args)
    return agent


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
) -> List[str]:
    result: List[str] = []
    seen: set[str] = set()
    for sid in sources:
        if sid is None:
            continue
        try:
            neighbors = gfunc.hop_k([sid], rel, k=k, reverse=reverse)
        except Exception as exc:
            logging.warning("hop_k failed sid=%s rel=%s reverse=%s err=%s", sid, rel, reverse, exc)
            neighbors = []
        for nid in neighbors:
            if nid not in seen:
                seen.add(nid)
                result.append(nid)
    return result


def compute_filter(
    gfunc: Any,
    node_ids: Sequence[str],
    attr: str,
    op: str,
    value: Any,
) -> List[str]:
    out: List[str] = []
    for nid in node_ids:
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
        text_output_dir: Optional[Path] = None,
    ):
        self.env = env
        self.agent = env.agent
        self.question = question
        self.qid = qid
        self.sets: Dict[str, List[str]] = {}
        self.records: List[Dict[str, Any]] = []
        self.text_output_dir = text_output_dir
        self._question_dir: Optional[Path] = None

    def run(self, plan_steps: List[Dict[str, Any]]) -> None:
        obs = self.env.obs
        info = self.env.info
        done = self.env.done

        for idx, step in enumerate(plan_steps):
            if done:
                break
            action = self._materialise_action(step)
            if action is None:
                logging.warning("skip step uid=%s kind=%s (unsupported)", step.get("uid"), step.get("kind"))
                continue
            thought = self._generate_thought(step, action)
            if not done:
                obs, info, done = ensure_action_phase(self.env, thought)
            if done:
                break
            state_before = obs
            next_obs, reward, done, step_info = self.env.step(action)
            self.records.append(
                {
                    "qid": self.qid,
                    "question": self.question,
                    "step_index": idx,
                    "step_uid": step.get("uid"),
                    "step_kind": step.get("kind"),
                    "thought": thought,
                    "state": state_before,
                    "action": action,
                    "next_state": next_obs,
                    "reward": reward,
                    "done": bool(done),
                    "err_code": step_info.get("err_code"),
                    "phase_after": step_info.get("phase"),
                }
            )
            obs, info = next_obs, step_info
            self._write_step_log(
                step_index=idx,
                step=step,
                action=action,
                thought=thought,
                state_before=state_before,
                next_state=next_obs,
                reward=reward,
                done=done,
                info=step_info,
            )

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

    def _materialise_action(self, step: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        kind = step.get("kind")
        produces = step.get("produces")
        if kind == "retrieve":
            anchor_id = (step.get("retrieve") or {}).get("anchor_id")
            if not anchor_id:
                return None
            name = fetch_name(self.agent.gfunc, anchor_id)
            self.sets[produces] = [anchor_id]
            return {"name": "RetrieveNode", "args": {"keyword": name}}

        if kind == "hop":
            hop_cfg = step.get("hop") or {}
            bind_from = hop_cfg.get("bind_from")
            rel = hop_cfg.get("rel")
            reverse = bool(hop_cfg.get("reverse", False))
            k = int(hop_cfg.get("k", 1))
            src_nodes = list(self.sets.get(bind_from, []))
            if not src_nodes or not rel:
                return None
            dest_nodes = compute_hop_targets(self.agent.gfunc, src_nodes, rel, reverse, k)
            self.sets[produces] = dest_nodes
            return {
                "name": "Hop",
                "args": {"src": src_nodes, "rel": rel, "k": k, "reverse": reverse},
            }

        if kind == "sort":
            sort_cfg = step.get("sort") or {}
            from_set = sort_cfg.get("from_set") or (step.get("requires") or [None])[-1]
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
            from_set = top_cfg.get("from_set") or (step.get("requires") or [None])[-1]
            k = int(top_cfg.get("k", 1))
            base = self.sets.get(from_set, [])
            self.sets[produces] = topk(base, k)
            return {"name": "TopK", "args": {"from_set": from_set, "k": k}}

        if kind == "filter":
            filt_cfg = step.get("filter") or {}
            from_set = filt_cfg.get("from_set") or (step.get("requires") or [None])[-1]
            attr = filt_cfg.get("attr")
            op = filt_cfg.get("op", "==")
            value = filt_cfg.get("value")
            base = self.sets.get(from_set, [])
            filtered = compute_filter(self.agent.gfunc, base, attr, op, value)
            self.sets[produces] = filtered
            return {"name": "Filter", "args": {"from_set": from_set, "attr": attr, "op": op, "value": value}}

        if kind in {"union", "intersect", "diff"}:
            sets = (step.get(kind) or {}).get("sets") or list(step.get("requires") or [])
            expanded = [self.sets.get(s, []) for s in sets]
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
            return {"name": op_name, "args": {"sets": sets}}

        if kind == "node_feature":
            nf_cfg = step.get("node_feature") or {}
            attr = nf_cfg.get("attr")
            id_ref = nf_cfg.get("id") or (step.get("requires") or [None])[-1]
            ids = list(self.sets.get(id_ref, []))
            if not ids:
                return None
            self.sets[produces] = ids
            return {"name": "NodeFeature", "args": {"ids": ids, "attr": attr}}

        logging.debug("unsupported step kind=%s uid=%s", kind, step.get("uid"))
        return None

    def _generate_thought(self, step: Dict[str, Any], action: Dict[str, Any]) -> str:
        name = action.get("name")
        args = action.get("args", {})
        question_hint = self.question.strip().rstrip("?")

        if name == "RetrieveNode":
            keyword = args.get("keyword") or ""
            anchor_id = (step.get("retrieve") or {}).get("anchor_id")
            anchor_label = self._node_label(anchor_id) if anchor_id else keyword
            return f'Thought: Ground the question "{question_hint}" by retrieving entity "{anchor_label}".'

        if name == "Hop":
            rel = args.get("rel", "")
            reverse = bool(args.get("reverse", False))
            dir_text = "reverse" if reverse else "forward"
            src_ids = args.get("src") or []
            if src_ids:
                src_preview = ", ".join(self._node_label(n) for n in src_ids[:2])
                if len(src_ids) > 2:
                    src_preview += " …"
                src_text = f"from {src_preview}"
            else:
                src_text = "from current candidates"
            return (
                f'Thought: To progress on "{question_hint}", {dir_text} hop {src_text} '
                f'via relation {rel}.'
            )

        if name == "OrderBy":
            attr = args.get("attr")
            direction = str(args.get("dir", "ASC")).upper()
            from_set = args.get("from_set")
            from_text = self._set_preview(from_set) if from_set else "current candidates"
            return (
                f"Thought: Sort {from_text} by attribute {attr} in {direction} order "
                f"to prioritize relevant answers."
            )

        if name == "TopK":
            k = int(args.get("k", 1))
            from_set = args.get("from_set")
            from_text = self._set_preview(from_set) if from_set else "the sorted candidates"
            return (
                f"Thought: Take the top {k} entries from {from_text} to narrow down the answer set."
            )

        if name == "Filter":
            from_set = args.get("from_set")
            attr = args.get("attr")
            op = args.get("op")
            val = args.get("value")
            from_text = self._set_preview(from_set) if from_set else "current candidates"
            return (
                f"Thought: Filter {from_text} keeping nodes where {attr} {op} {val}."
            )

        if name in {"Union", "Intersect", "Diff"}:
            sets = args.get("sets") or []
            set_text = ", ".join(self._set_preview(s) for s in sets)
            op_desc = {
                "Union": "combine",
                "Intersect": "keep common elements of",
                "Diff": "subtract later sets from",
            }[name]
            return f"Thought: {op_desc.capitalize()} sets {set_text} to refine candidates."

        if name == "NodeFeature":
            ids = args.get("ids") or []
            attr = args.get("attr")
            if ids:
                labels = ", ".join(self._node_label(n) for n in ids[:2])
                if len(ids) > 2:
                    labels += " …"
                target = labels
            else:
                target = "the selected node"
            return f"Thought: Read attribute {attr} from {target} to form the final answer."

        return "Thought: Execute the planned action to continue solving the question."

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

    def _write_step_log(
        self,
        *,
        step_index: int,
        step: Dict[str, Any],
        action: Dict[str, Any],
        thought: str,
        state_before: Any,
        next_state: Any,
        reward: float,
        done: bool,
        info: Dict[str, Any],
    ) -> None:
        qdir = self._ensure_question_dir()
        if qdir is None:
            return
        fname = qdir / f"step_{step_index:03d}.txt"
        nice_thought = thought
        if isinstance(nice_thought, str) and nice_thought.lower().startswith("thought:"):
            nice_thought = nice_thought[len("thought:"):].lstrip()
        if nice_thought:
            nice_thought = f"Thought: {nice_thought}"
        else:
            nice_thought = "Thought: "
        lines = [
            f"Question: {self.question}",
            f"Step index: {step_index}",
            f"Step uid: {step.get('uid')}",
            f"Step kind: {step.get('kind')}",
            "",
            nice_thought,
            f"Action: {json.dumps(action, ensure_ascii=False)}",
            "",
            "State before:",
            state_before if isinstance(state_before, str) else json.dumps(state_before, ensure_ascii=False, indent=2),
            "",
            "Next state:",
            next_state if isinstance(next_state, str) else json.dumps(next_state, ensure_ascii=False, indent=2),
            "",
            f"Reward: {reward}",
            f"Done: {done}",
            f"Err code: {info.get('err_code')}",
            f"Phase after: {info.get('phase')}",
        ]
        fname.write_text("\n".join(str(line) for line in lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Freebase SFT data by replaying planner actions.")
    parser.add_argument("--dataset-name", required=True, help="Dataset name under tot/data (e.g. CWQ).")
    parser.add_argument("--data-dir", type=Path, help="Override dataset directory (default: tot/data/<dataset>).")
    parser.add_argument("--output", type=Path, default=Path("tot/sft/freebase_plan_sft.jsonl"))
    parser.add_argument("--text-output", type=Path, help="Optional human-readable log file for quick inspection.")
    parser.add_argument("--limit", type=int, default=0, help="Number of questions to process (0 = all).")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data_dir = args.data_dir or (Path("tot") / "data" / args.dataset_name)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    agent = build_agent(args.dataset_name, data_dir)
    env = GraphAgentEnv(
        agent=agent,
        stage_reward=0.0,
        final_success_reward=1.0,
        dataset_name=args.dataset_name,
        data_dir=str(data_dir),
    )

    dataset: Iterable[Any] = getattr(env.dataset, "items", [])
    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    written = 0
    skipped = 0

    text_root: Optional[Path] = None
    if args.text_output:
        text_root = args.text_output
        text_root.mkdir(parents=True, exist_ok=True)
    text_handle: Optional[Any] = None  # legacy compat; no longer used

    try:
        fout = out_path.open("w", encoding="utf-8")
    except Exception as exc:
        raise exc

    with fout:
        for sample in dataset:
            if args.limit and processed >= args.limit:
                break
            processed += 1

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
                text_output_dir=text_root,
            )
            rollout.run(plan_steps)
            if not rollout.records:
                skipped += 1
                continue

            for rec in rollout.records:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += len(rollout.records)

            if processed % max(1, args.log_every) == 0:
                logging.info(
                    "processed=%d written=%d skipped=%d output=%s",
                    processed,
                    written,
                    skipped,
                    out_path,
                )

    logging.info(
        "Done processed=%d written=%d skipped=%d output=%s",
        processed,
        written,
        skipped,
        out_path,
    )


if __name__ == "__main__":
    main()
