from __future__ import annotations

import time
from copy import deepcopy
from typing import Any, Dict, List, Optional


class StageAnalytics:
    """Track stage transitions and per-action metadata for downstream analysis."""

    def __init__(self, agent):
        self.agent = agent
        self.reset()

    # ---------- lifecycle ----------
    def reset(self) -> None:
        self.action_counter: int = 0
        self.llm_counter: int = 0
        self.stage_timeline: List[Dict[str, Any]] = []
        self.stage_map: Dict[int, Dict[str, Any]] = {}
        self.action_events: List[Dict[str, Any]] = []
        # Full (unclipped) action events for offline reconstruction; NOT included in export().
        self.action_events_full: List[Dict[str, Any]] = []
        # Full LLM call trace (prompt + raw/clean outputs + optional oracle metadata).
        # This is intended for offline SFT/DPO synthesis; NOT included in export().
        self.llm_events: List[Dict[str, Any]] = []
        self.stats: Dict[str, Any] = {
            "reflection_events": 0,
            "duplicate_thoughts": 0,
        }

    # ---------- helpers ----------
    def _clip_text(self, text: Any, limit: int = 800) -> str:
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
        elif not isinstance(text, str):
            text = "" if text is None else str(text)
        if len(text) <= limit:
            return text
        return text[:limit] + "..."

    def current_stage_info(self):
        mgr = getattr(self.agent, "stage_mgr", None)
        if mgr and getattr(mgr, "stack", None):
            if mgr.stack:
                return mgr.stack[-1]
        return None

    def note_duplicate_thought(self) -> None:
        self.stats["duplicate_thoughts"] = self.stats.get("duplicate_thoughts", 0) + 1

    # ---------- llm logging ----------
    def record_llm_event(
        self,
        *,
        phase: str,
        prompt_text: str,
        raw_output: Any,
        clean_output: Any,
        meta: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Record one LLM call.
        Returns a 1-based index that can be used to attach parse results later.
        """
        self.llm_counter += 1
        idx = self.llm_counter
        event: Dict[str, Any] = {
            "index": idx,
            "phase": phase,
            "prompt_text": prompt_text,
            "raw_output": raw_output,
            "clean_output": clean_output,
        }
        if meta:
            event.update(meta)
        self.llm_events.append(event)
        return idx

    def attach_llm_parse_result(
        self,
        llm_event_index: int,
        *,
        parsed_action: Optional[Dict[str, Any]] = None,
        parse_error: Optional[str] = None,
    ) -> None:
        """Attach parsed action (or parse error) to a previously recorded LLM event."""
        if not llm_event_index:
            return
        # events are stored 1-based in "index"
        pos = llm_event_index - 1
        if pos < 0 or pos >= len(self.llm_events):
            return
        if parsed_action is not None:
            self.llm_events[pos]["parsed_action"] = deepcopy(parsed_action)
        if parse_error is not None:
            self.llm_events[pos]["parse_error"] = str(parse_error)

    # ---------- stage hooks ----------
    def on_stage_start(self, stage_info) -> int:
        milestone = stage_info.milestone or {}

        det = getattr(self.agent, "detector", None)
        step_dict: Optional[Dict[str, Any]] = None
        step_idx: Optional[int] = None
        if det and getattr(det, "enabled", False) and hasattr(det, "current_step"):
            try:
                step_dict = det.current_step()
            except Exception:
                step_dict = None
            if step_dict and hasattr(det, "steps"):
                uid = step_dict.get("uid")
                if uid is not None:
                    try:
                        step_idx = next(
                            i for i, st in enumerate(getattr(det, "steps", [])) if st.get("uid") == uid
                        )
                    except StopIteration:
                        step_idx = None

        entry: Dict[str, Any] = {
            "timeline_idx": len(self.stage_timeline),
            "stage_stack_k": getattr(stage_info, "k", None),
            "stage_info_id": id(stage_info),
            "milestone_idx": milestone.get("idx"),
            "current_type": milestone.get("cur"),
            "next_type": milestone.get("nxt"),
            "relations": list(milestone.get("rels") or []),
            "stage_hint": getattr(stage_info, "stage_hint", ""),
            "enter_action_idx": getattr(stage_info, "enter_action_idx", self.action_counter),
            "enter_ts": getattr(stage_info, "enter_time", time.time()),
            "status": "active",
            "actions": [],
            "reflections": [],
        }

        if step_dict:
            plan_meta = {
                "uid": step_dict.get("uid"),
                "kind": step_dict.get("kind"),
                "produces": step_dict.get("produces"),
                "requires": list(step_dict.get("requires") or []),
            }
            if "retrieve" in step_dict:
                plan_meta["retrieve"] = step_dict.get("retrieve")
            if "hop" in step_dict:
                plan_meta["hop"] = step_dict.get("hop")
            if step_idx is not None:
                plan_meta["index"] = step_idx
            entry["plan_step"] = plan_meta
        else:
            entry["plan_step"] = None

        self.stage_timeline.append(entry)
        self.stage_map[id(stage_info)] = entry
        stage_info.timeline_idx = entry["timeline_idx"]
        return entry["timeline_idx"]

    def on_stage_complete(self, stage_info, finished_uid, *, reason: str = "") -> int:
        entry = self.stage_map.get(id(stage_info))
        if not entry:
            return -1
        if entry.get("status") == "completed":
            return entry["timeline_idx"]

        exit_idx = getattr(stage_info, "exit_action_idx", None)
        if exit_idx is None:
            exit_idx = self.action_counter
        exit_ts = time.time()
        entry["status"] = "completed"
        entry["exit_action_idx"] = exit_idx
        entry["exit_ts"] = exit_ts
        entry["exit_reason"] = reason or getattr(stage_info, "exit_reason", "")
        entry["completed_uid"] = finished_uid
        entry["duration_actions"] = exit_idx - entry.get("enter_action_idx", exit_idx)
        enter_ts = entry.get("enter_ts")
        entry["duration_seconds"] = (exit_ts - enter_ts) if enter_ts else None

        stage_info.exit_action_idx = exit_idx
        stage_info.exit_time = exit_ts
        if reason:
            stage_info.exit_reason = reason

        return entry["timeline_idx"]

    def finalize_active_stage(self, *, reason: str = "finished", finished_uid: Any = None) -> None:
        stage = self.current_stage_info()
        if not stage:
            return
        self.on_stage_complete(stage, finished_uid, reason=reason)

    # ---------- action logging ----------
    def record_action_event(
        self,
        *,
        phase: str,
        action_obj: Optional[Dict[str, Any]],
        raw_action: Optional[str],
        observation: str,
        err_code: Optional[str],
        success: bool,
        done: bool,
        stage_before,
        stage_after,
        reflection_triggered: bool,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.action_counter += 1
        idx = self.action_counter

        before_entry = self.stage_map.get(id(stage_before)) if stage_before else None
        after_entry = self.stage_map.get(id(stage_after)) if stage_after else None

        event: Dict[str, Any] = {
            "index": idx,
            "phase": phase,
            "action_name": action_obj.get("name") if isinstance(action_obj, dict) else None,
            "action_args": action_obj.get("args") if isinstance(action_obj, dict) else None,
            "raw_action": raw_action,
            "observation": self._clip_text(observation, limit=1200),
            "error_code": err_code,
            "success": bool(success),
            "done": bool(done),
            "reflection_triggered": bool(reflection_triggered),
            "stage_before": before_entry["timeline_idx"] if before_entry else None,
            "stage_after": after_entry["timeline_idx"] if after_entry else None,
            "stage_transition": (
                before_entry
                and after_entry
                and before_entry["timeline_idx"] != after_entry["timeline_idx"]
            ),
        }
        if meta:
            event.update(meta)

        # Full event for offline reconstruction (kept separate to avoid bloating analysis.json).
        full_event = dict(event)
        full_event["observation_full"] = observation
        self.action_events_full.append(full_event)

        if before_entry:
            before_entry.setdefault("actions", []).append(idx)
            if event["reflection_triggered"] or str(phase).startswith("reflection"):
                before_entry.setdefault("reflections", []).append(idx)
                before_entry["used_reflection"] = True

        if after_entry and after_entry is not before_entry:
            after_entry.setdefault("actions", [])

        if event["reflection_triggered"] or str(phase).startswith("reflection"):
            self.stats["reflection_events"] = self.stats.get("reflection_events", 0) + 1

        self.action_events.append(event)
        return event

    # ---------- export ----------
    def export(self) -> Dict[str, Any]:
        return {
            "stage_timeline": deepcopy(self.stage_timeline),
            "action_events": deepcopy(self.action_events),
            "stats": dict(self.stats),
        }

    def export_trace(self) -> Dict[str, Any]:
        """
        Export a structured trace for offline SFT/DPO synthesis.
        This intentionally includes large fields (full prompts / observations) and is NOT meant
        to be embedded into the per-qid analysis.json.
        """
        agent = self.agent
        trace: Dict[str, Any] = {
            "summary": {
                "qid": getattr(agent, "_qid", None),
                "question": getattr(agent, "question", None),
                "finished": bool(getattr(agent, "finished", False)),
                "stopped": bool(getattr(agent, "stopped", False)),
            },
            "llm_events": deepcopy(self.llm_events),
            "action_events_full": deepcopy(self.action_events_full),
            "obs_entries": deepcopy(getattr(agent, "_obs_entries", []) or []),
            "pinned_steps": deepcopy(getattr(agent, "_pinned_steps", {}) or {}),
            "pinned_order": deepcopy(getattr(agent, "_pinned_order", []) or []),
        }
        # Optional debug aids (best-effort).
        for key in ("_compressed_map", "_plan_step_to_exec_step"):
            if hasattr(agent, key):
                try:
                    trace[key.lstrip("_")] = deepcopy(getattr(agent, key))
                except Exception:
                    pass
        return trace

    # ---------- human-readable rendering ----------
    def _describe_plan_step(self, step: Dict[str, Any], index: int) -> str:
        kind = str(step.get("kind") or "").upper()
        uid = step.get("uid")
        produces = step.get("produces")
        requires = step.get("requires")
        parts: List[str] = [f"{index}. {kind}"]
        if uid is not None:
            parts.append(f"uid={uid}")
        if produces is not None:
            parts.append(f"produces={produces}")
        if requires:
            parts.append(f"requires={requires}")
        if kind == "RETRIEVE" and "retrieve" in step:
            parts.append(f"retrieve={step['retrieve']}")
        if kind == "HOP" and "hop" in step:
            parts.append(f"hop={step['hop']}")
        if kind in {"NODE_FEATURE", "NODE_FEATURE_SCAN"} and "node_feature" in step:
            parts.append(f"node_feature={step['node_feature']}")
        if kind == "NODE_FEATURE_SCAN" and "node_feature_scan" in step:
            parts.append(f"node_feature_scan={step['node_feature_scan']}")
        return " | ".join(parts)

    def _indent_block(self, text: str, indent: str = "    ") -> str:
        return "\n".join(f"{indent}{line}" for line in text.splitlines())

    def render_text(self, *, question: str = "", plan_steps: Optional[List[Dict[str, Any]]] = None) -> str:
        lines: List[str] = []
        if question:
            lines.append(f"Question: {question}")
            lines.append("")

        if plan_steps is None:
            det = getattr(self.agent, "detector", None)
            if det and getattr(det, "enabled", False):
                plan_steps = list(getattr(det, "steps", []) or [])
            else:
                plan_steps = []

        if plan_steps:
            lines.append("Plan Steps:")
            for idx, step in enumerate(plan_steps):
                lines.append(f"  {self._describe_plan_step(step, idx)}")
            lines.append("")

        lines.append("Action Timeline:")
        if not self.action_events:
            lines.append("  (no actions recorded)")
        else:
            for evt in self.action_events:
                idx = evt.get("index")
                phase = evt.get("phase")
                name = evt.get("action_name") or "N/A"
                success = "✓" if evt.get("success") else "✗"
                error = evt.get("error_code") or "-"
                lines.append(f"  #{idx} [{phase}] {name} ({success}, error={error})")

                args = evt.get("action_args")
                if args:
                    lines.append(f"    Args: {args}")

                raw_action = evt.get("raw_action")
                if raw_action:
                    lines.append("    Action JSON:")
                    lines.append(self._indent_block(raw_action))

                stage_entry = None
                if evt.get("stage_before") is not None:
                    stage_entry = self.stage_timeline[evt["stage_before"]]
                elif evt.get("stage_after") is not None:
                    stage_entry = self.stage_timeline[evt["stage_after"]]

                if stage_entry:
                    plan_meta = stage_entry.get("plan_step")
                    if plan_meta:
                        plan_desc = self._describe_plan_step(
                            plan_meta, plan_meta.get("index", -1)
                        )
                        lines.append(f"    Plan expectation: {plan_desc}")
                    hint = stage_entry.get("stage_hint")
                    if hint:
                        lines.append("    Stage hint:")
                        lines.append(self._indent_block(hint))

                observation = evt.get("observation") or ""
                if observation:
                    lines.append("    Observation:")
                    lines.append(self._indent_block(observation))

                if evt.get("reflection_triggered"):
                    lines.append("    [Reflection triggered]")
                if evt.get("done"):
                    lines.append("    [Episode marked done]")
                lines.append("")

        return "\n".join(lines).rstrip() + "\n"
