#!/usr/bin/env python3
"""
Compute deterministic Hit@1 / Subset curves under an *action budget* (1..K),
using per-qid `*_analysis.json` logs (not the JSONL `steps_used`).

Definitions:
  - action_budget = maximum number of executed actions (stats.total_actions)
  - a sample is considered "finished under budget b" iff:
        summary.finished == True AND stats.total_actions <= b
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


def _load_samples(
    logs_dir: Path,
    qid2mids: Dict[str, List[str]],
    mid_labels: Dict[str, List[str]],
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

        # Prefer the logged counter; fall back to action_events length.
        action_events = obj.get("action_events") or []
        total_actions = _safe_int(stats.get("total_actions"), len(action_events) if isinstance(action_events, list) else 0)

        finish_action_idx: Optional[int] = None
        if isinstance(action_events, list):
            for ev in action_events:
                if not isinstance(ev, dict):
                    continue
                if ev.get("action_name") == "Finish" or ev.get("reason") == "finish":
                    idx = _safe_int(ev.get("index"), -1)
                    if idx > 0:
                        if finish_action_idx is None or idx < finish_action_idx:
                            finish_action_idx = idx

        # Robustness: if summary says finished but no Finish action is found, fall back to total_actions.
        if finished and finish_action_idx is None:
            finish_action_idx = total_actions if total_actions > 0 else None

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

    samples, warnings = _load_samples(args.logs_dir, qid2mids, mid_labels)
    if not samples:
        raise SystemExit(f"No *_analysis.json loaded from: {args.logs_dir}")

    n = len(samples)
    max_budget = max(1, int(args.max_budget))

    curve: List[Dict[str, object]] = []

    print(f"N={n}")
    print("budget\tfinish_rate\thit@1\thit@1|finish\tsubset\tsubset|finish")
    for b in range(1, max_budget + 1):
        finished_under = [s for s in samples if s.finished and s.finish_action_idx is not None and s.finish_action_idx <= b]
        finished_cnt = len(finished_under)

        hit1_cnt = sum(1 for s in finished_under if s.hit1)
        subset_cnt = sum(1 for s in finished_under if s.subset)

        finish_rate = _pct(finished_cnt, n)
        hit1 = _pct(hit1_cnt, n)
        subset = _pct(subset_cnt, n)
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
                "N": n,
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
