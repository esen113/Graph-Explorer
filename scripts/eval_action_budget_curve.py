#!/usr/bin/env python3
"""
Compute deterministic Hit@1 / Subset curves under an *action budget* (1..K),
using per-qid `*_analysis.json` logs (not the JSONL `steps_used`).

Definitions:
  - budget unit depends on --budget_mode:
      * actions: count all executed actions (stats.total_actions / len(action_events))
      * hops:    count only hop actions (Hop/ForwardHop/ReverseHop)
  - a sample is considered "finished under budget b" iff:
        summary.finished == True AND finish_budget <= b
  - hit@1 / subset are computed on summary.answer with the same matching logic
    as `scripts/eval_hit1_from_mid_labels.py`, and then masked by "finished under budget".

Example:
  python scripts/eval_action_budget_curve.py \
    --logs_dir outputs/outputs_qwen3/logs \
    --cwq_file tot/data/CWQ/ComplexWebQuestions_dev.json \
    --mid_labels outputs/cwq_dev_mid_labels.json \
    --max_budget 15
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


try:
    # Reuse the exact deterministic matching from the existing evaluator.
    from scripts.eval_hit1_from_mid_labels import (  # type: ignore
        _load_mid_labels,
        _load_qid_to_gold_mids,
        _match_hit1,
        _match_subset,
    )
except Exception:
    # Fallback when executed with sys.path[0]=scripts
    from eval_hit1_from_mid_labels import (  # type: ignore
        _load_mid_labels,
        _load_qid_to_gold_mids,
        _match_hit1,
        _match_subset,
    )


@dataclass(frozen=True)
class Sample:
    qid: str
    answer: str
    finished: bool
    total_actions: int
    finish_action_idx: Optional[int]
    hit1: bool
    subset: bool


def _iter_analysis_files(logs_dir: Path) -> Iterable[Path]:
    # Keep deterministic order for stable output.
    return sorted(logs_dir.glob("*_analysis.json"))


def _safe_int(x: object, default: int) -> int:
    try:
        return int(x)  # type: ignore[arg-type]
    except Exception:
        return default


_HOP_ACTION_NAMES = {"Hop", "ForwardHop", "ReverseHop"}


def _get_action_name(ev: dict) -> str:
    name = ev.get("action_name")
    if not name:
        name = ev.get("name")
    return str(name or "").strip()


def _is_finish_event(ev: dict) -> bool:
    if _get_action_name(ev) == "Finish":
        return True
    reason = str(ev.get("reason") or "").strip().lower()
    return reason == "finish"


def _iter_ordered_events(action_events: object) -> Iterable[dict]:
    if not isinstance(action_events, list):
        return []
    # Most logs use 1-based "index". If missing, preserve list order.
    indexed: List[Tuple[int, dict]] = []
    for i, ev in enumerate(action_events):
        if not isinstance(ev, dict):
            continue
        idx = _safe_int(ev.get("index"), i + 1)
        indexed.append((idx, ev))
    indexed.sort(key=lambda x: x[0])
    return [ev for _, ev in indexed]


def _count_hops_and_finish_hops(action_events: object) -> Tuple[int, Optional[int]]:
    """
    Return (hop_total, hop_count_at_finish).
    hop_count_at_finish counts hops *before* the Finish action (Finish itself is not a hop).
    """
    hop_cnt = 0
    finish_hops: Optional[int] = None
    for ev in _iter_ordered_events(action_events):
        if _is_finish_event(ev):
            finish_hops = hop_cnt
            break
        if _get_action_name(ev) in _HOP_ACTION_NAMES:
            hop_cnt += 1
    return hop_cnt, finish_hops


def _load_samples(
    logs_dir: Path,
    qid2mids: Dict[str, List[str]],
    mid_labels: Dict[str, List[str]],
    *,
    budget_mode: str,
) -> Tuple[List[Sample], List[str]]:
    samples: List[Sample] = []
    warnings: List[str] = []

    for path in _iter_analysis_files(logs_dir):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            warnings.append(f"skip_bad_json: {path} ({e})")
            continue

        summ = obj.get("summary") or {}
        stats = obj.get("stats") or {}

        qid = str(summ.get("qid") or "").strip()
        if not qid:
            warnings.append(f"skip_missing_qid: {path}")
            continue

        answer = str(summ.get("answer") or "")
        finished = bool(summ.get("finished", False))

        action_events = obj.get("action_events") or []

        if budget_mode == "hops":
            hop_total, finish_hops = _count_hops_and_finish_hops(action_events)
            total_actions = hop_total
            finish_action_idx = finish_hops
            # Robustness: if summary says finished but no Finish action is found, fall back to total hops.
            if finished and finish_action_idx is None:
                finish_action_idx = hop_total
        else:
            # budget_mode == "actions"
            # Prefer the logged counter; fall back to action_events length.
            total_actions = _safe_int(
                stats.get("total_actions"),
                len(action_events) if isinstance(action_events, list) else 0,
            )

            finish_action_idx: Optional[int] = None
            for ev in _iter_ordered_events(action_events):
                if _is_finish_event(ev):
                    idx = _safe_int(ev.get("index"), -1)
                    if idx >= 0:
                        finish_action_idx = idx
                        break

            # Robustness: if summary says finished but no Finish action is found, fall back to total_actions.
            if finished and finish_action_idx is None:
                finish_action_idx = total_actions

        gold_mids = qid2mids.get(qid, [])
        if not gold_mids:
            # This can happen if logs are not aligned with the given CWQ split.
            # Keep the sample but it will be evaluated as miss.
            warnings.append(f"missing_gold_mids: {qid} ({path.name})")

        hit1_ok, _, _, _ = _match_hit1(answer, gold_mids, mid_labels)
        subset_ok, _, _, _ = _match_subset(answer, gold_mids, mid_labels)

        samples.append(
            Sample(
                qid=qid,
                answer=answer,
                finished=finished,
                total_actions=total_actions,
                finish_action_idx=finish_action_idx,
                hit1=bool(hit1_ok),
                subset=bool(subset_ok),
            )
        )

    return samples, warnings


def _pct(num: int, den: int) -> float:
    if den <= 0:
        return 0.0
    return float(num) / float(den)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs_dir", type=Path, required=True, help="Directory containing per-qid *_analysis.json logs.")
    ap.add_argument(
        "--cwq_file",
        type=Path,
        default=Path("tot/data/CWQ/ComplexWebQuestions_dev.json"),
        help="CWQ dev/test JSON array file.",
    )
    ap.add_argument(
        "--mid_labels",
        type=Path,
        default=Path("outputs/cwq_dev_mid_labels.json"),
        help="MID->labels JSON from build script.",
    )
    ap.add_argument("--max_budget", type=int, default=15, help="Max action budget K (compute for 1..K).")
    ap.add_argument(
        "--budget_mode",
        choices=["actions", "hops"],
        default="actions",
        help="Budget unit: count all actions, or only hops (Hop/ForwardHop/ReverseHop).",
    )
    ap.add_argument(
        "--pad_to_cwq",
        action="store_true",
        help="Pad missing qids (no *_analysis.json) as unfinished so N matches CWQ split size.",
    )
    ap.add_argument(
        "--total_n",
        type=int,
        default=None,
        help="Override denominator N for rates (useful when some qids are missing logs but you know the run size).",
    )
    ap.add_argument(
        "--out_json",
        type=Path,
        default=None,
        help="Optional: write the curve as a JSON list.",
    )
    ap.add_argument(
        "--quiet_warnings",
        action="store_true",
        help="Do not print warnings (e.g., missing gold mids).",
    )
    args = ap.parse_args()

    if not args.logs_dir.is_dir():
        raise SystemExit(f"--logs_dir is not a directory: {args.logs_dir}")

    qid2mids = _load_qid_to_gold_mids(args.cwq_file)
    mid_labels = _load_mid_labels(args.mid_labels)

    samples, warnings = _load_samples(args.logs_dir, qid2mids, mid_labels, budget_mode=args.budget_mode)
    if not samples:
        raise SystemExit(f"No *_analysis.json loaded from: {args.logs_dir}")

    if args.pad_to_cwq:
        present = {s.qid for s in samples}
        missing = sorted(q for q in qid2mids.keys() if q and q not in present)
        for qid in missing:
            samples.append(
                Sample(
                    qid=qid,
                    answer="",
                    finished=False,
                    total_actions=0,
                    finish_action_idx=None,
                    hit1=False,
                    subset=False,
                )
            )
        if missing:
            warnings.append(f"padded_missing_qids={len(missing)} (treated as unfinished)")

    n_loaded = len(samples)
    denom_n = n_loaded
    if args.total_n is not None:
        denom_n = int(args.total_n)
        if denom_n < n_loaded:
            raise SystemExit(f"--total_n ({denom_n}) must be >= loaded samples ({n_loaded})")
    max_budget = max(1, int(args.max_budget))

    curve: List[Dict[str, object]] = []

    if denom_n != n_loaded:
        print(f"N={denom_n} (loaded={n_loaded}) budget_mode={args.budget_mode}")
    else:
        print(f"N={denom_n} budget_mode={args.budget_mode}")
    print("budget\tfinish_rate\thit@1\thit@1|finish\tsubset\tsubset|finish")
    for b in range(1, max_budget + 1):
        finished_under = [s for s in samples if s.finished and s.finish_action_idx is not None and s.finish_action_idx <= b]
        finished_cnt = len(finished_under)

        hit1_cnt = sum(1 for s in finished_under if s.hit1)
        subset_cnt = sum(1 for s in finished_under if s.subset)

        finish_rate = _pct(finished_cnt, denom_n)
        hit1 = _pct(hit1_cnt, denom_n)
        subset = _pct(subset_cnt, denom_n)
        hit1_given_finish = _pct(hit1_cnt, finished_cnt)
        subset_given_finish = _pct(subset_cnt, finished_cnt)

        print(
            f"{b}\t"
            f"{finish_rate:.4%}\t"
            f"{hit1:.4%}\t"
            f"{hit1_given_finish:.4%}\t"
            f"{subset:.4%}\t"
            f"{subset_given_finish:.4%}"
        )

        curve.append(
            {
                "budget": b,
                "budget_mode": args.budget_mode,
                "N": denom_n,
                "N_loaded": n_loaded,
                "finished": finished_cnt,
                "hit1": hit1_cnt,
                "subset": subset_cnt,
                "finish_rate": finish_rate,
                "hit1_rate": hit1,
                "subset_rate": subset,
                "hit1_given_finish": hit1_given_finish,
                "subset_given_finish": subset_given_finish,
            }
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(curve, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote: {args.out_json}")

    if warnings and not args.quiet_warnings:
        # Print at the end to keep the curve readable.
        uniq = []
        seen = set()
        for w in warnings:
            if w in seen:
                continue
            seen.add(w)
            uniq.append(w)
        print(f"warnings={len(uniq)}")
        for w in uniq[:50]:
            print(f"  - {w}")
        if len(uniq) > 50:
            print(f"  ... (+{len(uniq) - 50} more)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
