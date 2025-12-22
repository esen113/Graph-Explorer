#!/usr/bin/env python3
"""
Lightweight plan overlap scoring from *_analysis.json.

We compare:
  - plan retrieve/hop steps (from analysis["plan"]["steps"])
  - executed retrieve/hop actions (from analysis["action_events"])

Outputs per-qid overlap ratios and summary stats.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

MID_RE = re.compile(r"m\\.[0-9A-Za-z_\\-]+")


def _iter_analysis_files(path: Path) -> List[Path]:
    if path.is_dir():
        return sorted(path.glob("*_analysis.json"))
    return [path]


def _extract_mids(text: str) -> List[str]:
    if not text:
        return []
    return MID_RE.findall(text)


def _collect_plan_steps(plan: Dict) -> Tuple[List[str], List[Tuple[str, bool]]]:
    retrieves: List[str] = []
    hops: List[Tuple[str, bool]] = []
    for step in plan.get("steps", []) or []:
        kind = str(step.get("kind") or "").lower().strip()
        if kind == "retrieve":
            anchor = (step.get("retrieve") or {}).get("anchor_id") or ""
            if anchor:
                retrieves.append(str(anchor))
        elif kind == "hop":
            hop = step.get("hop") or {}
            rel = hop.get("rel")
            if rel:
                hops.append((str(rel), bool(hop.get("reverse", False))))
    return retrieves, hops


def _norm_hop(name: str, args: Dict) -> Optional[Tuple[str, bool]]:
    rel = args.get("rel")
    if not rel:
        return None
    if name == "ForwardHop":
        rev = False
    elif name == "ReverseHop":
        rev = True
    elif name == "Hop":
        rev = bool(args.get("reverse", False))
    else:
        return None
    return (str(rel), rev)


def _collect_executed_actions(action_events: List[Dict]) -> Tuple[List[str], List[Tuple[str, bool]]]:
    retrieves: List[str] = []
    hops: List[Tuple[str, bool]] = []
    for ev in action_events or []:
        name = str(ev.get("action_name") or "")
        args = ev.get("action_args") or {}
        if name == "RetrieveNode":
            kw = str(args.get("keyword") or "")
            if kw.startswith("m."):
                retrieves.append(kw)
            obs = ev.get("observation") or ""
            retrieves.extend(_extract_mids(obs))
        else:
            hop = _norm_hop(name, args)
            if hop is not None:
                hops.append(hop)
    return retrieves, hops


def _safe_ratio(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def _analyze_one(path: Path) -> Dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    summary = obj.get("summary") or {}
    qid = summary.get("qid") or path.name.replace("_analysis.json", "")
    plan = obj.get("plan") or {}
    action_events = obj.get("action_events") or []

    plan_retrieves, plan_hops = _collect_plan_steps(plan)
    exec_retrieves, exec_hops = _collect_executed_actions(action_events)

    plan_retrieve_set = set(plan_retrieves)
    plan_hop_set = set(plan_hops)
    exec_retrieve_set = set(exec_retrieves)
    exec_hop_set = set(exec_hops)

    hit_retrieve = len(plan_retrieve_set & exec_retrieve_set)
    hit_hop = len(plan_hop_set & exec_hop_set)

    plan_retrieve_total = len(plan_retrieve_set)
    plan_hop_total = len(plan_hop_set)
    exec_retrieve_total = len(exec_retrieve_set)
    exec_hop_total = len(exec_hop_set)

    plan_total = plan_retrieve_total + plan_hop_total
    exec_total = exec_retrieve_total + exec_hop_total

    return {
        "qid": qid,
        "finished": bool(summary.get("finished", False)),
        "plan_retrieve_total": plan_retrieve_total,
        "plan_hop_total": plan_hop_total,
        "exec_retrieve_total": exec_retrieve_total,
        "exec_hop_total": exec_hop_total,
        "hit_retrieve": hit_retrieve,
        "hit_hop": hit_hop,
        "retrieve_overlap": _safe_ratio(hit_retrieve, plan_retrieve_total),
        "hop_overlap": _safe_ratio(hit_hop, plan_hop_total),
        "plan_overlap": _safe_ratio(hit_retrieve + hit_hop, plan_total),
        "exec_precision": _safe_ratio(hit_retrieve + hit_hop, exec_total),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--analysis_path",
        type=Path,
        required=True,
        help="Single *_analysis.json file or a directory containing them.",
    )
    ap.add_argument("--out_jsonl", type=Path, default=None)
    args = ap.parse_args()

    files = _iter_analysis_files(args.analysis_path)
    rows: List[Dict] = []
    for path in files:
        try:
            rows.append(_analyze_one(path))
        except Exception as exc:
            print(f"[skip] {path}: {exc}")

    if not rows:
        print("No analysis files processed.")
        return 0

    # Aggregate summary.
    n = len(rows)
    avg = lambda k: sum(r.get(k, 0.0) for r in rows) / n
    print(f"N={n}")
    print(f"avg_plan_overlap={avg('plan_overlap'):.4%}")
    print(f"avg_retrieve_overlap={avg('retrieve_overlap'):.4%}")
    print(f"avg_hop_overlap={avg('hop_overlap'):.4%}")
    print(f"avg_exec_precision={avg('exec_precision'):.4%}")

    if args.out_jsonl:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote: {args.out_jsonl}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
