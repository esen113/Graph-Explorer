#!/usr/bin/env python3
"""
Lightweight plan overlap scoring from *_analysis.json.

We compare:
  - plan retrieve/hop steps (from analysis["plan"]["steps"])
  - executed retrieve/hop actions (from analysis["action_events"])

This script reports two levels of matching:

1) Retrieve/Hop overlap (order-free, set based; existing behavior)
   - retrieve_overlap: |plan_retrieve ∩ exec_retrieve| / |plan_retrieve|
   - hop_overlap:      |plan_hops ∩ exec_hops| / |plan_hops|
   - plan_overlap:     (hits over retrieve+hop) / (plan retrieve+hop total)

2) Whole-plan match (order-free "coverage")
   We treat each plan step as a signature and check whether it ever appeared
   in successful executed actions:
     - ('retrieve', mid)
     - ('hop', rel, reverse)
     - ('filter',), ('intersect',), ('diff',), ('sort',), ('topk',), ('node_feature',) ...
   plan_match = |plan_sig ∩ exec_sig| / |plan_sig|

3) Strict plan prefix completion (order-sensitive)
   We use the exported stage detector info: plan["detector"]["completed_uids"].
   strict_prefix = longest prefix of plan.steps whose uid is completed, and
   strict_prefix_ratio = strict_prefix / len(plan.steps).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# Freebase MIDs look like: m.04dq9c9
MID_RE = re.compile(r"m\.[0-9A-Za-z_-]+")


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


def _collect_plan_signatures(plan: Dict) -> Tuple[set, int]:
    sig = set()
    hop_total = 0
    for step in plan.get("steps", []) or []:
        if not isinstance(step, dict):
            continue
        kind = str(step.get("kind") or "").lower().strip()
        if kind == "retrieve":
            anchor = (step.get("retrieve") or {}).get("anchor_id") or ""
            if anchor:
                sig.add(("retrieve", str(anchor)))
        elif kind == "hop":
            hop = step.get("hop") or {}
            rel = hop.get("rel")
            if rel:
                hop_total += 1
                sig.add(("hop", str(rel), bool(hop.get("reverse", False))))
        else:
            if kind:
                sig.add((kind,))
    return sig, hop_total


def _collect_exec_signatures(action_events: List[Dict]) -> set:
    sig = set()
    for ev in action_events or []:
        if not isinstance(ev, dict):
            continue
        if ev.get("success", True) is False:
            continue
        name = str(ev.get("action_name") or "")
        args = ev.get("action_args") or {}

        if name == "Finish":
            continue

        if name == "RetrieveNode":
            kw = str(args.get("keyword") or "") if isinstance(args, dict) else ""
            if kw.startswith("m."):
                sig.add(("retrieve", kw))
            obs = ev.get("observation") or ""
            for mid in _extract_mids(obs):
                sig.add(("retrieve", mid))
            continue

        hop = _norm_hop(name, args if isinstance(args, dict) else {})
        if hop is not None:
            rel, rev = hop
            sig.add(("hop", rel, rev))
            continue

        # Map remaining action types to plan operator kinds.
        low = name.lower().strip()
        if low == "nodefeature":
            sig.add(("node_feature",))
        elif low == "orderby":
            sig.add(("sort",))
        elif low == "topk":
            sig.add(("topk",))
        elif low == "intersect":
            sig.add(("intersect",))
        elif low == "diff":
            sig.add(("diff",))
        elif low == "filter":
            sig.add(("filter",))
        elif low == "union":
            sig.add(("union",))
    return sig


def _strict_prefix_completion(plan: Dict) -> Tuple[int, int, float]:
    steps = plan.get("steps", []) or []
    total = len(steps)
    det = plan.get("detector") or {}
    done = set(det.get("completed_uids") or [])
    prefix = 0
    for st in steps:
        if not isinstance(st, dict):
            break
        uid = st.get("uid")
        if uid is None:
            break
        if uid in done:
            prefix += 1
        else:
            break
    return prefix, total, _safe_ratio(prefix, total)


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

    plan_sig, plan_hops_all = _collect_plan_signatures(plan)
    exec_sig = _collect_exec_signatures(action_events)
    hit_sig = len(plan_sig & exec_sig)
    plan_sig_total = len(plan_sig)
    exec_sig_total = len(exec_sig)

    prefix_done, prefix_total, prefix_ratio = _strict_prefix_completion(plan)

    return {
        "qid": qid,
        "finished": bool(summary.get("finished", False)),
        "score": float(summary.get("score") or 0.0),
        "plan_retrieve_total": plan_retrieve_total,
        "plan_hop_total": plan_hop_total,
        "plan_hop_total_all": plan_hops_all,
        "exec_retrieve_total": exec_retrieve_total,
        "exec_hop_total": exec_hop_total,
        "hit_retrieve": hit_retrieve,
        "hit_hop": hit_hop,
        "retrieve_overlap": _safe_ratio(hit_retrieve, plan_retrieve_total),
        "hop_overlap": _safe_ratio(hit_hop, plan_hop_total),
        "plan_overlap": _safe_ratio(hit_retrieve + hit_hop, plan_total),
        "exec_precision": _safe_ratio(hit_retrieve + hit_hop, exec_total),
        "plan_sig_total": plan_sig_total,
        "exec_sig_total": exec_sig_total,
        "hit_sig": hit_sig,
        "plan_match": _safe_ratio(hit_sig, plan_sig_total),
        "exec_precision_all": _safe_ratio(hit_sig, exec_sig_total),
        "strict_prefix_done": prefix_done,
        "strict_prefix_total": prefix_total,
        "strict_prefix_ratio": prefix_ratio,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--analysis_path",
        type=Path,
        required=True,
        help="Single *_analysis.json file or a directory containing them.",
    )
    ap.add_argument(
        "--bucket_plan_hops",
        action="store_true",
        help="Group by plan_hop_total and print hop-overlap per bucket.",
    )
    ap.add_argument(
        "--bucket_plan_hops_plan_match",
        action="store_true",
        help="Group by plan_hop_total and print whole-plan match (coverage) and strict prefix completion.",
    )
    ap.add_argument(
        "--within_bucket_overlap_quantiles",
        action="store_true",
        help="Within each plan_hop_total bucket, split by hop_overlap quantiles and report hit@1.",
    )
    ap.add_argument(
        "--quantiles",
        type=int,
        default=3,
        help="Number of quantile bins to use with --within_bucket_overlap_quantiles.",
    )
    ap.add_argument("--out_jsonl", type=Path, default=None)
    ap.add_argument(
        "--total_n",
        type=int,
        default=0,
        help="Optional: treat missing samples as zeros and report rates over this total (e.g., 1000).",
    )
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
    loaded = len(rows)
    total_n = int(args.total_n or 0)
    denom = total_n if total_n > 0 else loaded
    if total_n > 0 and total_n < loaded:
        total_n = loaded
        denom = loaded

    avg = lambda k: sum(float(r.get(k, 0.0) or 0.0) for r in rows) / denom
    if total_n > 0:
        print(f"N={total_n} (loaded={loaded})")
    else:
        print(f"N={loaded}")
    print(f"avg_plan_overlap={avg('plan_overlap'):.4%}")
    print(f"avg_retrieve_overlap={avg('retrieve_overlap'):.4%}")
    print(f"avg_hop_overlap={avg('hop_overlap'):.4%}")
    print(f"avg_exec_precision={avg('exec_precision'):.4%}")
    print(f"avg_plan_match={avg('plan_match'):.4%}")
    print(f"avg_strict_prefix_ratio={avg('strict_prefix_ratio'):.4%}")

    if args.bucket_plan_hops:
        buckets: Dict[int, Dict[str, int]] = {}
        for r in rows:
            k = int(r.get("plan_hop_total") or 0)
            b = buckets.setdefault(k, {"n": 0, "plan": 0, "hit": 0, "score_sum": 0})
            b["n"] += 1
            b["plan"] += int(r.get("plan_hop_total") or 0)
            b["hit"] += int(r.get("hit_hop") or 0)
            b["score_sum"] += float(r.get("score") or 0.0)

        print("\n# Buckets: plan_hop_total -> hop_overlap")
        print("plan_hops\tn\thit1\thop_overlap")
        for k in sorted(buckets):
            b = buckets[k]
            hit1 = (b["score_sum"] / b["n"]) if b["n"] else 0.0
            if b["plan"] <= 0:
                hop_overlap = "N/A"
            else:
                hop_overlap = f"{_safe_ratio(b['hit'], b['plan']):.4%}"
            print(f"{k}\t{b['n']}\t{hit1:.2%}\t{hop_overlap}")

    if args.bucket_plan_hops_plan_match:
        buckets: Dict[int, Dict[str, float]] = {}
        for r in rows:
            k = int(r.get("plan_hop_total") or 0)
            b = buckets.setdefault(
                k,
                {
                    "n": 0,
                    "score_sum": 0.0,
                    "finished_n": 0,
                    "score_sum_finished": 0.0,
                    "plan_sig_total": 0,
                    "hit_sig": 0,
                    "prefix_done": 0,
                    "prefix_total": 0,
                },
            )
            b["n"] += 1
            b["score_sum"] += float(r.get("score") or 0.0)
            b["plan_sig_total"] += int(r.get("plan_sig_total") or 0)
            b["hit_sig"] += int(r.get("hit_sig") or 0)
            b["prefix_done"] += int(r.get("strict_prefix_done") or 0)
            b["prefix_total"] += int(r.get("strict_prefix_total") or 0)
            if r.get("finished"):
                b["finished_n"] += 1
                b["score_sum_finished"] += float(r.get("score") or 0.0)

        print("\n# Buckets: plan_hop_total -> plan_match + strict_prefix_ratio")
        print("plan_hops\tn\thit1\thit1|finish\tplan_match\tstrict_prefix_ratio")
        for k in sorted(buckets):
            b = buckets[k]
            n_b = int(b["n"] or 0)
            hit1 = (b["score_sum"] / n_b) if n_b else 0.0
            fin = int(b["finished_n"] or 0)
            hit1f = (b["score_sum_finished"] / fin) if fin else 0.0
            plan_match = _safe_ratio(int(b["hit_sig"]), int(b["plan_sig_total"]))
            strict_ratio = _safe_ratio(int(b["prefix_done"]), int(b["prefix_total"]))
            print(f"{k}\t{n_b}\t{hit1:.2%}\t{hit1f:.2%}\t{plan_match:.4%}\t{strict_ratio:.4%}")

        if total_n > 0 and total_n > loaded:
            missing = total_n - loaded
            print(f"missing\t{missing}\t0.00%\t0.00%\t0.0000%\t0.0000%")

    if args.within_bucket_overlap_quantiles:
        q = max(int(args.quantiles), 2)

        def _bins(items: List[Tuple[float, float]]) -> List[List[Tuple[float, float]]]:
            items = sorted(items, key=lambda t: t[0])
            n = len(items)
            bins: List[List[Tuple[float, float]]] = []
            for i in range(q):
                start = (i * n) // q
                end = ((i + 1) * n) // q if i < q - 1 else n
                if start >= end:
                    continue
                bins.append(items[start:end])
            return bins

        buckets: Dict[int, List[Tuple[float, float]]] = {}
        for r in rows:
            k = int(r.get("plan_hop_total") or 0)
            if k <= 0:
                continue
            buckets.setdefault(k, []).append((float(r.get("hop_overlap") or 0.0), float(r.get("score") or 0.0)))

        print("\n# Within-bucket quantiles: plan_hops x hop_overlap -> hit@1")
        print("plan_hops\tbin\tbin_n\toverlap_avg\toverlap_min\toverlap_max\thit1")
        for k in sorted(buckets):
            b = buckets[k]
            for idx, chunk in enumerate(_bins(b), start=1):
                overlaps = [x for x, _ in chunk]
                scores = [s for _, s in chunk]
                overlap_avg = sum(overlaps) / len(overlaps)
                overlap_min = min(overlaps)
                overlap_max = max(overlaps)
                hit1 = sum(scores) / len(scores)
                print(
                    f"{k}\tQ{idx}\t{len(chunk)}\t{overlap_avg:.4%}\t{overlap_min:.4%}\t{overlap_max:.4%}\t{hit1:.2%}"
                )

    if args.out_jsonl:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote: {args.out_jsonl}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
