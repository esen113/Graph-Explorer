#!/usr/bin/env python3
"""
Build corrective SFT/DPO samples from structured GraphAgent traces.

This script is designed to work with `tot.run` logs when `logs/{qid}_trace.json`
is enabled (see `tot/run.py` + `tot/agent/analytics.py`).

It consumes:
  1) `*_trace.json` files containing full prompt_text + oracle metadata
  2) an eval details JSONL (e.g. from `scripts/eval_hit1_from_mid_labels.py --out_jsonl`)

And produces:
  - SFT JSONL records compatible with `tot.sft.download_and_prepare_sft` (needs `state` + `action`)
  - Optional DPO pairs JSONL (prompt/chosen/rejected), for later training pipelines.

Cases (for eval-wrong samples only):
  - If a `reflection_action` LLM event exists:
      * If `expand_suggestion.step_ids` is present -> emit 2-step SFT:
          (A) reflection_action prompt -> Expand(step_ids)
          (B) "expanded" prompt (replace compressed placeholders) -> oracle_expected_action
      * Else -> emit 1-step SFT: reflection_action prompt -> oracle_expected_action
  - Else (no reflection):
      * Emit DPO at the first mismatching `action` LLM event (default: only if finished==True).

Note: "expanded prompt" is reconstructed without rerunning Freebase, by replacing
`[Observation compressed id=...]` placeholders using `trace["obs_entries"][].raw`.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _json_dumps_one_line(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _as_int(x: Any) -> Optional[int]:
    try:
        return int(x)
    except Exception:
        return None


def _norm_mid(x: Any) -> str:
    s = str(x or "").strip()
    if s.startswith("ns:"):
        s = s[3:]
    return s


def _canon_action(action: Any) -> Optional[Dict[str, Any]]:
    """
    Canonicalize an action dict for robust equality checks.
    - Map Hop(reverse=bool) -> ForwardHop/ReverseHop
    - Normalize mids and common scalar types.
    """
    if not isinstance(action, dict):
        return None
    name = str(action.get("name") or "").strip()
    args = action.get("args") if isinstance(action.get("args"), dict) else {}
    args = dict(args or {})

    if name == "Hop":
        reverse = bool(args.pop("reverse", False))
        name = "ReverseHop" if reverse else "ForwardHop"

    def _norm_value(v: Any) -> Any:
        if isinstance(v, str):
            return v.strip()
        if isinstance(v, list):
            return [_norm_value(x) for x in v]
        if isinstance(v, dict):
            return {str(k): _norm_value(val) for k, val in v.items()}
        return v

    args = _norm_value(args)

    # Per-action normalization.
    if name in {"ForwardHop", "ReverseHop"}:
        src = args.get("src")
        if isinstance(src, list):
            src_norm = [_norm_mid(x) for x in src if str(x or "").strip()]
            args["src"] = src_norm
        rel = args.get("rel")
        if isinstance(rel, str):
            args["rel"] = rel.strip()
        k = _as_int(args.get("k"))
        if k is not None:
            args["k"] = k
    elif name == "RetrieveNode":
        kw = args.get("keyword")
        if isinstance(kw, str):
            args["keyword"] = kw.strip()
    elif name == "NodeFeature":
        ids = args.get("ids")
        if isinstance(ids, list):
            args["ids"] = [_norm_mid(x) for x in ids if str(x or "").strip()]
        attr = args.get("attr")
        if isinstance(attr, str):
            args["attr"] = attr.strip()
    elif name in {"Filter", "OrderBy", "TopK"}:
        # keep from_set as-is (string remap happens upstream)
        if "k" in args:
            k = _as_int(args.get("k"))
            if k is not None:
                args["k"] = k
        if "dir" in args and isinstance(args.get("dir"), str):
            args["dir"] = str(args["dir"]).strip().upper()
        for key in ("attr", "op"):
            if key in args and isinstance(args.get(key), str):
                args[key] = str(args[key]).strip()
    elif name in {"Union", "Intersect", "Diff"}:
        sets = args.get("sets")
        if isinstance(sets, list):
            args["sets"] = [str(x).strip() for x in sets if str(x).strip()]
    elif name == "Expand":
        step_ids = args.get("step_ids")
        if isinstance(step_ids, list):
            norm = []
            for s in step_ids:
                si = _as_int(s)
                if si is not None:
                    norm.append(si)
            args["step_ids"] = sorted(set(norm))

    return {"name": name, "args": args}


def _actions_equivalent(a: Any, b: Any) -> bool:
    ca = _canon_action(a)
    cb = _canon_action(b)
    if ca is None or cb is None:
        return False
    if ca["name"] != cb["name"]:
        return False
    name = ca["name"]
    aa = ca.get("args") or {}
    bb = cb.get("args") or {}

    if name in {"ForwardHop", "ReverseHop"}:
        if str(aa.get("rel") or "") != str(bb.get("rel") or ""):
            return False
        if int(aa.get("k") or 0) != int(bb.get("k") or 0):
            return False
        src_a = aa.get("src") if isinstance(aa.get("src"), list) else []
        src_b = bb.get("src") if isinstance(bb.get("src"), list) else []
        return set(src_a) == set(src_b)

    if name == "RetrieveNode":
        return str(aa.get("keyword") or "") == str(bb.get("keyword") or "")

    if name == "NodeFeature":
        if str(aa.get("attr") or "") != str(bb.get("attr") or ""):
            return False
        ida = aa.get("ids") if isinstance(aa.get("ids"), list) else []
        idb = bb.get("ids") if isinstance(bb.get("ids"), list) else []
        return set(ida) == set(idb)

    if name in {"Filter", "OrderBy", "TopK"}:
        return aa == bb

    if name in {"Union", "Intersect", "Diff"}:
        sa = aa.get("sets") if isinstance(aa.get("sets"), list) else []
        sb = bb.get("sets") if isinstance(bb.get("sets"), list) else []
        aa2 = dict(aa)
        bb2 = dict(bb)
        aa2["sets"] = sorted(set(sa))
        bb2["sets"] = sorted(set(sb))
        return aa2 == bb2

    if name == "Expand":
        return aa == bb

    # Default strict dict equality for other actions.
    return aa == bb


def _infer_metric_key(sample: Dict[str, Any]) -> str:
    for cand in ("subset", "hit1"):
        if cand in sample:
            return cand
    raise ValueError("Could not infer metric key from eval jsonl; expected 'hit1' or 'subset'.")


@dataclass(frozen=True)
class EvalRow:
    qid: str
    finished: bool
    correct: bool
    raw: Dict[str, Any]


def _load_eval_rows(path: Path, *, metric: Optional[str]) -> Tuple[str, Dict[str, EvalRow]]:
    rows: Dict[str, EvalRow] = {}
    metric_key = metric
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            qid = str(obj.get("qid") or "").strip()
            if not qid:
                continue
            if metric_key is None:
                metric_key = _infer_metric_key(obj)
            val = obj.get(metric_key)
            try:
                ok = bool(int(val))
            except Exception:
                ok = bool(val)
            finished = bool(obj.get("finished", False))
            rows[qid] = EvalRow(qid=qid, finished=finished, correct=ok, raw=obj)
    if metric_key is None:
        raise ValueError(f"Empty eval jsonl: {path}")
    return metric_key, rows


def _find_first_event(events: Sequence[Dict[str, Any]], phase: str) -> Optional[Dict[str, Any]]:
    for ev in events:
        if str(ev.get("phase") or "") == phase:
            return ev
    return None


def _find_first_mismatch_action_event(
    llm_events: Sequence[Dict[str, Any]],
) -> Optional[Tuple[Dict[str, Any], str]]:
    """
    Return the first action-phase llm_event where parsed_action != oracle_expected_action.
    """
    for ev in llm_events:
        if str(ev.get("phase") or "") != "action":
            continue
        expected = ev.get("oracle_expected_action")
        expected_text = ev.get("oracle_expected_action_text")
        if expected is None and expected_text is None:
            continue
        parsed = ev.get("parsed_action")
        if parsed is None:
            if ev.get("parse_error") is not None:
                return ev, "parse_error"
            # If we don't have a parsed action, conservatively skip.
            continue
        if expected is None:
            # Best-effort parse expected from text.
            try:
                expected = json.loads(str(expected_text))
            except Exception:
                return ev, "expected_missing"
        if not _actions_equivalent(parsed, expected):
            return ev, "mismatch"
    return None


def _build_expand_prompt(prompt: str, trace: Dict[str, Any], expand: Dict[str, Any]) -> Tuple[str, List[str]]:
    """
    Replace `[Observation compressed id=...]` placeholders with raw text for the referenced step_ids/cids.
    Returns (expanded_prompt, replaced_cids).
    """
    step_ids_raw = expand.get("step_ids") or []
    cids_raw = expand.get("compressed_ids") or []
    step_ids = {_as_int(x) for x in step_ids_raw}
    step_ids.discard(None)
    cids = {str(x) for x in cids_raw if str(x)}

    # Build placeholder -> raw map.
    mapping: Dict[str, str] = {}
    replaced: List[str] = []
    for ent in trace.get("obs_entries") or []:
        if not isinstance(ent, dict):
            continue
        step_idx = _as_int(ent.get("step_idx"))
        cid = str(ent.get("compressed_id") or "").strip()
        raw = ent.get("raw")
        if raw is None:
            continue
        use = False
        if cids and cid and cid in cids:
            use = True
        if (not cids) and (step_idx is not None) and (step_idx in step_ids):
            use = True
        if not use:
            continue
        if not cid:
            continue
        placeholder = f"[Observation compressed id={cid}]"
        mapping[placeholder] = str(raw)
        replaced.append(cid)

    out = str(prompt)
    for placeholder, raw_text in mapping.items():
        out = out.replace(placeholder, raw_text)
    return out, sorted(set(replaced))


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace_dir", type=Path, required=True, help="Directory containing *_trace.json files.")
    ap.add_argument(
        "--eval_jsonl",
        type=Path,
        required=True,
        help="Eval details JSONL (e.g. from eval_hit1_from_mid_labels.py --out_jsonl).",
    )
    ap.add_argument(
        "--metric",
        type=str,
        default=None,
        choices=[None, "hit1", "subset"],
        help="Metric key in eval jsonl; if omitted, inferred from the first row.",
    )
    ap.add_argument("--out_sft_jsonl", type=Path, required=True, help="Output SFT JSONL path.")
    ap.add_argument("--out_dpo_jsonl", type=Path, default=None, help="Optional output DPO JSONL path.")
    ap.add_argument(
        "--dpo_requires_finished",
        action="store_true",
        default=True,
        help="Only emit DPO pairs for finished==True (default: true).",
    )
    ap.add_argument(
        "--include_unfinished_dpo",
        action="store_true",
        help="Override: allow DPO for unfinished samples too.",
    )
    ap.add_argument(
        "--max_qids",
        type=int,
        default=None,
        help="Optional cap: only process at most this many wrong qids (deterministic order).",
    )
    ap.add_argument("--log_level", type=str, default="INFO")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    metric_key, eval_rows = _load_eval_rows(args.eval_jsonl, metric=args.metric)
    logging.info("Loaded eval rows=%d metric=%s", len(eval_rows), metric_key)

    wrong_qids = sorted([qid for qid, r in eval_rows.items() if not r.correct])
    if args.max_qids is not None:
        wrong_qids = wrong_qids[: int(args.max_qids)]
    logging.info("Wrong qids=%d", len(wrong_qids))

    out_sft: List[Dict[str, Any]] = []
    out_dpo: List[Dict[str, Any]] = []

    dpo_require_finished = bool(args.dpo_requires_finished) and (not bool(args.include_unfinished_dpo))

    missing_trace = 0
    skipped_no_oracle = 0

    for qid in wrong_qids:
        trace_path = args.trace_dir / f"{qid}_trace.json"
        if not trace_path.is_file():
            missing_trace += 1
            continue
        try:
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
        except Exception:
            missing_trace += 1
            continue

        summ = trace.get("summary") or {}
        question = str(summ.get("question") or "")
        llm_events = trace.get("llm_events") or []
        if not isinstance(llm_events, list):
            llm_events = []

        # Prefer reflection-based SFT when available.
        refl = _find_first_event(llm_events, "reflection_action")
        if refl is not None:
            prompt_text = refl.get("prompt_text") or ""
            expected_text = refl.get("oracle_expected_action_text")
            expected_obj = refl.get("oracle_expected_action")
            if expected_text is None and expected_obj is not None:
                expected_text = _json_dumps_one_line(expected_obj)
            if not expected_text:
                skipped_no_oracle += 1
                continue

            expand = refl.get("expand_suggestion") or {}
            step_ids = expand.get("step_ids") or []
            # Case 3: emit Expand + oracle action on expanded prompt.
            if isinstance(step_ids, list) and len(step_ids) > 0:
                step_ids_int = sorted({x for x in (_as_int(s) for s in step_ids) if x is not None})
                expand_action = {"name": "Expand", "args": {"step_ids": step_ids_int}}
                out_sft.append(
                    {
                        "qid": qid,
                        "question": question,
                        "phase": "reflection_action",
                        "step_kind": "correction_expand",
                        "state": str(prompt_text),
                        "action": _json_dumps_one_line(expand_action),
                        "meta": {
                            "case": "case3_expand_then_oracle",
                            "metric": metric_key,
                            "oracle_step_index": refl.get("oracle_step_index"),
                            "oracle_step_uid": refl.get("oracle_step_uid"),
                            "expand_step_ids": step_ids_int,
                        },
                    }
                )
                expanded_prompt, replaced_cids = _build_expand_prompt(str(prompt_text), trace, expand)
                out_sft.append(
                    {
                        "qid": qid,
                        "question": question,
                        "phase": "reflection_action",
                        "step_kind": "correction_oracle_action",
                        "state": expanded_prompt,
                        "action": str(expected_text).strip(),
                        "meta": {
                            "case": "case3_expand_then_oracle",
                            "metric": metric_key,
                            "oracle_step_index": refl.get("oracle_step_index"),
                            "oracle_step_uid": refl.get("oracle_step_uid"),
                            "expand_step_ids": step_ids_int,
                            "expanded_replaced_cids": replaced_cids,
                        },
                    }
                )
            else:
                # Case 1: direct oracle action under reflection prompt.
                out_sft.append(
                    {
                        "qid": qid,
                        "question": question,
                        "phase": "reflection_action",
                        "step_kind": "correction_oracle_action",
                        "state": str(prompt_text),
                        "action": str(expected_text).strip(),
                        "meta": {
                            "case": "case1_reflection_oracle",
                            "metric": metric_key,
                            "oracle_step_index": refl.get("oracle_step_index"),
                            "oracle_step_uid": refl.get("oracle_step_uid"),
                        },
                    }
                )
            continue

        # Case 2: no reflection; emit DPO pair at the first mismatch action.
        ev_row = eval_rows.get(qid)
        if ev_row is None:
            continue
        if dpo_require_finished and (not ev_row.finished):
            continue

        mismatch = _find_first_mismatch_action_event(llm_events)
        if mismatch is None:
            skipped_no_oracle += 1
            continue
        ev, reason = mismatch

        prompt_text = ev.get("prompt_text") or ""
        expected_text = ev.get("oracle_expected_action_text")
        expected_obj = ev.get("oracle_expected_action")
        if expected_text is None and expected_obj is not None:
            expected_text = _json_dumps_one_line(expected_obj)
        if not expected_text:
            skipped_no_oracle += 1
            continue

        parsed = ev.get("parsed_action")
        rejected_text = None
        rejected_obj = None
        if isinstance(parsed, dict):
            rejected_obj = parsed
            rejected_text = _json_dumps_one_line(parsed)
        else:
            # fall back to the cleaned output string
            rejected_text = str(ev.get("clean_output") or "").strip()
        if not rejected_text:
            skipped_no_oracle += 1
            continue

        out_dpo.append(
            {
                "qid": qid,
                "question": question,
                "metric": metric_key,
                "prompt": str(prompt_text),
                "chosen": str(expected_text).strip(),
                "rejected": str(rejected_text).strip(),
                "meta": {
                    "case": "case2_no_reflection_dpo",
                    "mismatch_reason": reason,
                    "oracle_step_index": ev.get("oracle_step_index"),
                    "oracle_step_uid": ev.get("oracle_step_uid"),
                    "oracle_expected_action": expected_obj,
                    "model_parsed_action": rejected_obj,
                },
            }
        )

    n_sft = _write_jsonl(args.out_sft_jsonl, out_sft)
    logging.info("Wrote SFT=%d -> %s", n_sft, args.out_sft_jsonl)

    if args.out_dpo_jsonl is not None:
        n_dpo = _write_jsonl(args.out_dpo_jsonl, out_dpo)
        logging.info("Wrote DPO=%d -> %s", n_dpo, args.out_dpo_jsonl)
    else:
        n_dpo = 0

    logging.info(
        "Done. wrong=%d missing_trace=%d skipped_no_oracle=%d sft=%d dpo=%d",
        len(wrong_qids),
        missing_trace,
        skipped_no_oracle,
        n_sft,
        n_dpo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

