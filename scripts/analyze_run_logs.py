#!/usr/bin/env python3
"""
Analyze TOT run outputs (JSONL + per-qid *_analysis.json logs) for base vs sft runs.

This script is intentionally dependency-free (stdlib only).

Example:
  python scripts/analyze_run_logs.py \
    --base_dir outputs/base_1000 \
    --sft_dir outputs/sft_1000
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


def _safe_mean(values: Iterable[Optional[float]]) -> Optional[float]:
    xs = [v for v in values if isinstance(v, (int, float)) and not math.isnan(float(v))]
    if not xs:
        return None
    return float(mean(xs))


def _pct(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:.2f}%"


def _fmt(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    return f"{x:.4f}"


def _quantiles(values: List[float], qs: List[float]) -> Dict[float, float]:
    if not values:
        return {}
    xs = sorted(values)
    out: Dict[float, float] = {}
    for q in qs:
        if q <= 0:
            out[q] = xs[0]
            continue
        if q >= 1:
            out[q] = xs[-1]
            continue
        pos = q * (len(xs) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            out[q] = float(xs[lo])
        else:
            frac = pos - lo
            out[q] = float(xs[lo] * (1 - frac) + xs[hi] * frac)
    return out


def _quantile_value(values: List[float], q: float) -> Optional[float]:
    out = _quantiles(values, [q])
    return out.get(q)


def _pick_result_jsonl(run_dir: Path) -> Path:
    cand = sorted(run_dir.glob("*.jsonl"))
    if cand:
        return cand[0]
    cand_bak = sorted(run_dir.glob("*.jsonl.bak*"))
    if cand_bak:
        return cand_bak[0]
    raise FileNotFoundError(f"No .jsonl found in {run_dir}")


@dataclass(frozen=True)
class ResultRow:
    qid: str
    finished: bool
    model_answer: str
    gpt4_score_raw: float
    steps_used: Optional[int]
    max_steps: Optional[int]

    @property
    def budget_util(self) -> Optional[float]:
        if self.steps_used is None or self.max_steps in (None, 0):
            return None
        try:
            return float(self.steps_used) / float(self.max_steps)
        except Exception:
            return None


@dataclass(frozen=True)
class ExecRow:
    qid: str
    plan_len: Optional[int]
    plan_progress: Optional[int]
    plan_progress_ratio: Optional[float]
    plan_complete: Optional[bool]
    first_mismatch_step: Optional[int]


def load_results(jsonl_path: Path) -> Dict[str, ResultRow]:
    out: Dict[str, ResultRow] = {}
    for ln, line in enumerate(jsonl_path.open("r", encoding="utf-8"), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        qid = str(obj.get("qid") or "")
        if not qid:
            raise ValueError(f"Missing qid at {jsonl_path}:{ln}")
        finished = bool(obj.get("finished", False))
        model_answer = obj.get("model_answer", "")
        gpt4_score = float(obj.get("gpt4_score", 0.0) or 0.0)
        steps_used = obj.get("steps_used", None)
        max_steps = obj.get("max_steps", None)
        try:
            steps_used_i = int(steps_used) if steps_used is not None else None
        except Exception:
            steps_used_i = None
        try:
            max_steps_i = int(max_steps) if max_steps is not None else None
        except Exception:
            max_steps_i = None
        out[qid] = ResultRow(
            qid=qid,
            finished=finished,
            model_answer=str(model_answer or ""),
            gpt4_score_raw=gpt4_score,
            steps_used=steps_used_i,
            max_steps=max_steps_i,
        )
    return out


def load_exec(logs_dir: Path) -> Dict[str, ExecRow]:
    out: Dict[str, ExecRow] = {}
    if not logs_dir.is_dir():
        return out
    for path in logs_dir.glob("*_analysis.json"):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        summ = obj.get("summary") or {}
        qid = str(summ.get("qid") or "")
        if not qid:
            continue
        plan = obj.get("plan") or {}
        plan_len = plan.get("step_count")
        if plan_len is None:
            try:
                plan_len = len(plan.get("steps") or [])
            except Exception:
                plan_len = None
        try:
            plan_len_i = int(plan_len) if plan_len is not None else None
        except Exception:
            plan_len_i = None

        det = plan.get("detector") or {}
        completed_uids = det.get("completed_uids") or []
        if not isinstance(completed_uids, list):
            completed_uids = []
        plan_progress = len(completed_uids) if completed_uids is not None else None
        plan_complete = det.get("is_complete")
        if isinstance(plan_complete, bool):
            plan_complete_b = plan_complete
        else:
            plan_complete_b = None
        ratio: Optional[float]
        if plan_len_i and plan_progress is not None:
            ratio = float(plan_progress) / float(plan_len_i)
        else:
            ratio = None
        # In sequential plans, the "first mismatch" can be approximated as the first uncompleted step index.
        first_mismatch_step = None
        if plan_progress is not None:
            if plan_len_i is not None:
                if plan_progress < plan_len_i:
                    first_mismatch_step = int(plan_progress)
                elif plan_complete_b is False:
                    # If detector says incomplete but progress >= plan_len, treat mismatch as "after last step".
                    first_mismatch_step = int(plan_len_i)
            elif plan_complete_b is False:
                first_mismatch_step = int(plan_progress)
        out[qid] = ExecRow(
            qid=qid,
            plan_len=plan_len_i,
            plan_progress=plan_progress,
            plan_progress_ratio=ratio,
            plan_complete=plan_complete_b,
            first_mismatch_step=first_mismatch_step,
        )
    return out


@dataclass(frozen=True)
class ScoredItem:
    result: ResultRow
    exec: Optional[ExecRow]
    score: float
    correct: bool


def _print_model_summary(label: str, rows: List[ScoredItem], *, metric_name: str) -> None:
    n = len(rows)
    if n == 0:
        print(f"\n== {label} ==")
        print("N=0 (no data)")
        return
    finished_rate = sum(1 for it in rows if it.result.finished) / n
    acc = sum(1 for it in rows if it.correct) / n
    finish_wrong = sum(1 for it in rows if it.result.finished and (not it.correct)) / n

    steps_used_vals = [it.result.steps_used for it in rows if isinstance(it.result.steps_used, int)]
    steps_used_f = [float(x) for x in steps_used_vals]
    util_vals = [it.result.budget_util for it in rows if it.result.budget_util is not None]
    util_f = [float(x) for x in util_vals]

    plan_ratio_vals = [it.exec.plan_progress_ratio for it in rows if it.exec and it.exec.plan_progress_ratio is not None]
    plan_ratio_f = [float(x) for x in plan_ratio_vals]

    print(f"\n== {label} ==")
    print(f"N={n}")
    print(f"accuracy({metric_name})={_pct(acc)}")
    print(f"finish_rate={_pct(finished_rate)}")
    print(f"finish_but_wrong_rate={_pct(finish_wrong)}")
    print(f"steps_used_mean={_fmt(_safe_mean([float(x) for x in steps_used_vals]))}")
    if steps_used_f:
        qs = _quantiles(steps_used_f, [0.5, 0.9, 0.95])
        print(f"steps_used_p50={_fmt(qs.get(0.5))} p90={_fmt(qs.get(0.9))} p95={_fmt(qs.get(0.95))}")
    print(f"budget_util_mean={_fmt(_safe_mean(util_f))}")
    if util_f:
        qs = _quantiles(util_f, [0.5, 0.9, 0.95])
        print(f"budget_util_p50={_fmt(qs.get(0.5))} p90={_fmt(qs.get(0.9))} p95={_fmt(qs.get(0.95))}")
    print(f"plan_progress_ratio_mean={_fmt(_safe_mean(plan_ratio_f))}")


def _group_stats(rows: List[Tuple[str, ScoredItem]]) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[str, bool, bool], List[ScoredItem]] = defaultdict(list)
    for model, it in rows:
        buckets[(model, it.result.finished, it.correct)].append(it)

    out: List[Dict[str, Any]] = []
    for (model, finished, correct), items in sorted(
        buckets.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])
    ):
        n = len(items)
        steps_used = [float(it.result.steps_used) for it in items if it.result.steps_used is not None]
        util = [float(it.result.budget_util) for it in items if it.result.budget_util is not None]
        plan_len = [float(it.exec.plan_len) for it in items if it.exec and it.exec.plan_len is not None]
        plan_prog = [float(it.exec.plan_progress) for it in items if it.exec and it.exec.plan_progress is not None]
        plan_ratio = [
            float(it.exec.plan_progress_ratio)
            for it in items
            if it.exec and it.exec.plan_progress_ratio is not None
        ]
        out.append(
            {
                "model": model,
                "finished": int(finished),
                "correct": int(correct),
                "N": n,
                "steps_used_mean": _safe_mean(steps_used),
                "budget_util_mean": _safe_mean(util),
                "plan_len_mean": _safe_mean(plan_len),
                "plan_progress_mean": _safe_mean(plan_prog),
                "plan_progress_ratio_mean": _safe_mean(plan_ratio),
            }
        )
    return out


def _print_group_table(stats: List[Dict[str, Any]]) -> None:
    cols = [
        "model",
        "finished",
        "correct",
        "N",
        "steps_used_mean",
        "budget_util_mean",
        "plan_len_mean",
        "plan_progress_mean",
        "plan_progress_ratio_mean",
    ]
    print("\n== GroupBy(model, finished, correct) ==")
    print("\t".join(cols))
    for row in stats:
        parts = []
        for c in cols:
            v = row.get(c)
            if isinstance(v, float):
                parts.append(_fmt(v))
            else:
                parts.append(str(v))
        print("\t".join(parts))


def _print_mismatch_hist(model: str, rows: List[ScoredItem]) -> None:
    # All incorrect samples (includes unfinished).
    bad = [it for it in rows if not it.correct]
    hist: Dict[str, int] = defaultdict(int)
    for it in bad:
        e = it.exec
        if e and e.first_mismatch_step is not None:
            hist[str(e.first_mismatch_step)] += 1
        elif e and e.plan_complete is True:
            # Plan appears complete but the sample is still incorrect -> treat as failure at final answer stage.
            hist["final"] += 1
        else:
            hist["unknown"] += 1
    print(f"\n== Failure mode: first_mismatch_step (correct=0; includes unfinished) [{model}] ==")
    total = len(bad)
    print(f"N={total}")
    def _sort_key(item: Tuple[str, int]) -> Tuple[int, int]:
        key, _count = item
        if key == "unknown":
            return (2, 10**9)
        if key == "final":
            return (1, 10**9 - 1)
        if key.isdigit():
            return (0, int(key))
        return (0, 10**9)

    for k, v in sorted(hist.items(), key=_sort_key):
        share = (v / total) if total else 0.0
        print(f"{k}\t{v}\t{share:.2%}")


def _bucket_plan_len(
    plan_len: Optional[int],
    *,
    q33: Optional[float],
    q67: Optional[float],
) -> str:
    if plan_len is None or q33 is None or q67 is None:
        return "unknown"
    if plan_len <= q33:
        return "short"
    if plan_len <= q67:
        return "medium"
    return "long"


def _print_planlen_bucket_table(
    *,
    base_scored: Dict[str, ScoredItem],
    sft_scored: Dict[str, ScoredItem],
    base_exec: Dict[str, ExecRow],
    sft_exec: Dict[str, ExecRow],
) -> None:
    common_qids = sorted(set(base_scored) & set(sft_scored))
    if not common_qids:
        print("\n== PlanLen Buckets ==")
        print("No overlapping qids between base and sft results.")
        return

    # Treat plan_len as "oracle": prefer base logs, fallback to sft logs.
    plan_len_by_qid: Dict[str, Optional[int]] = {}
    for qid in common_qids:
        pl = None
        if qid in base_exec and base_exec[qid].plan_len is not None:
            pl = base_exec[qid].plan_len
        elif qid in sft_exec and sft_exec[qid].plan_len is not None:
            pl = sft_exec[qid].plan_len
        plan_len_by_qid[qid] = pl

    lens = [float(v) for v in plan_len_by_qid.values() if isinstance(v, int)]
    q33 = _quantile_value(lens, 1 / 3) if lens else None
    q67 = _quantile_value(lens, 2 / 3) if lens else None

    # Group by (model, bucket)
    buckets: Dict[Tuple[str, str], List[Tuple[ScoredItem, Optional[int]]]] = defaultdict(list)
    for qid in common_qids:
        pl = plan_len_by_qid.get(qid)
        bkt = _bucket_plan_len(pl, q33=q33, q67=q67)
        buckets[("base", bkt)].append((base_scored[qid], pl))
        buckets[("sft", bkt)].append((sft_scored[qid], pl))

    print("\n== PlanLen Buckets (quantile) ==")
    if q33 is not None and q67 is not None:
        print(f"q33={q33:.2f} q67={q67:.2f} (computed on common qids, oracle plan_len)")
    else:
        print("q33/q67 unavailable (missing plan_len)")

    cols = [
        "model",
        "bucket",
        "N",
        "plan_len_mean",
        "accuracy",
        "finish_rate",
        "acc|finish",
        "plan_prog_ratio_mean",
        "plan_prog_ratio_mean@finish&correct",
        "steps_used_p50",
        "steps_used_p90",
    ]
    print("\t".join(cols))

    bucket_order = {"short": 0, "medium": 1, "long": 2, "unknown": 3}
    for (model, bkt), items in sorted(
        buckets.items(),
        key=lambda x: (x[0][0], bucket_order.get(x[0][1], 99)),
    ):
        n = len(items)
        plan_lens = [float(pl) for _it, pl in items if isinstance(pl, int)]
        acc = sum(1 for it, _pl in items if it.correct) / n if n else 0.0
        finish_n = sum(1 for it, _pl in items if it.result.finished)
        finish_rate = (finish_n / n) if n else 0.0
        acc_given_finish = (
            (sum(1 for it, _pl in items if it.result.finished and it.correct) / finish_n) if finish_n else None
        )

        pr_all = [
            float(it.exec.plan_progress_ratio)
            for it, _pl in items
            if it.exec and it.exec.plan_progress_ratio is not None
        ]
        pr_fc = [
            float(it.exec.plan_progress_ratio)
            for it, _pl in items
            if it.result.finished and it.correct and it.exec and it.exec.plan_progress_ratio is not None
        ]

        steps_used = [float(it.result.steps_used) for it, _pl in items if it.result.steps_used is not None]
        qs = _quantiles(steps_used, [0.5, 0.9]) if steps_used else {}

        row = {
            "model": model,
            "bucket": bkt,
            "N": n,
            "plan_len_mean": _safe_mean(plan_lens),
            "accuracy": acc,
            "finish_rate": finish_rate,
            "acc|finish": acc_given_finish,
            "plan_prog_ratio_mean": _safe_mean(pr_all),
            "plan_prog_ratio_mean@finish&correct": _safe_mean(pr_fc),
            "steps_used_p50": qs.get(0.5),
            "steps_used_p90": qs.get(0.9),
        }
        parts: List[str] = []
        for c in cols:
            v = row.get(c)
            if c in {"accuracy", "finish_rate", "acc|finish"}:
                parts.append(_pct(v) if isinstance(v, (int, float)) else "n/a")
            elif isinstance(v, float):
                parts.append(_fmt(v))
            else:
                parts.append(str(v))
        print("\t".join(parts))

_SPLIT_SEPS = ["\n", ";", "|", "；", "、", "•", "·"]
_LIST_SEPS = [",", "，", "、", ";", "；", "|", "\n", "•", "·"]
_SUFFIX_TOKENS = {
    "jr",
    "jr.",
    "sr",
    "sr.",
    "ii",
    "iii",
    "iv",
    "v",
    "vi",
    "vii",
    "viii",
    "ix",
    "x",
}


def _normalize_text(s: str) -> str:
    s = str(s or "")
    s = unicodedata.normalize("NFKC", s).strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1].strip()
    s = re.sub(r"\s+", " ", s)
    return s.casefold().strip()


def _extract_candidates(pred_text: str) -> List[str]:
    if pred_text is None:
        return []
    text = str(pred_text).strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                out = [x.strip() for x in obj if isinstance(x, str) and x.strip()]
                if out:
                    return out
        except Exception:
            pass
    tmp = text
    for sep in _SPLIT_SEPS:
        tmp = tmp.replace(sep, "\n")
    parts: List[str] = []
    for line in tmp.split("\n"):
        seg = line.strip()
        if not seg:
            continue
        seg = re.sub(r"^[\-\*\u2022]+\s*", "", seg).strip()
        if seg:
            parts.append(seg)
    return parts[:256]


def _merge_suffix_tokens(parts: List[str]) -> List[str]:
    merged: List[str] = []
    for seg in parts:
        if not seg:
            continue
        key = _normalize_text(seg)
        if merged and key in _SUFFIX_TOKENS:
            merged[-1] = f"{merged[-1]}, {seg}"
        else:
            merged.append(seg)
    return merged


def _extract_list_items(pred_text: str) -> List[str]:
    if pred_text is None:
        return []
    text = str(pred_text).strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                out = [x.strip() for x in obj if isinstance(x, str) and x.strip()]
                if out:
                    return out[:256]
        except Exception:
            pass
    tmp = text
    for sep in _LIST_SEPS:
        if sep != ",":
            tmp = tmp.replace(sep, ",")
    parts: List[str] = []
    for raw in tmp.split(","):
        seg = raw.strip()
        if not seg:
            continue
        seg = re.sub(r"^[\-\*\u2022]+\s*", "", seg).strip()
        if seg:
            parts.append(seg)
    return _merge_suffix_tokens(parts)[:256]


def _contains_label(pred_norm: str, label_norm: str) -> bool:
    if not pred_norm or not label_norm:
        return False
    if len(label_norm) <= 2:
        return False
    if re.fullmatch(r"[a-z0-9][a-z0-9 ._\\-]*", label_norm):
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(label_norm)}(?![a-z0-9])")
        return bool(pat.search(pred_norm))
    return label_norm in pred_norm


def _load_qid_to_gold_mids(cwq_file: Path) -> Dict[str, List[str]]:
    raw = json.loads(cwq_file.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"CWQ file must be a JSON array: {cwq_file}")
    out: Dict[str, List[str]] = {}
    for i, obj in enumerate(raw):
        if not isinstance(obj, dict):
            continue
        qid = str(obj.get("ID") or obj.get("qid") or f"cwq_{i}")
        answers = obj.get("answers") or []
        mids: List[str] = []
        if isinstance(answers, list):
            for a in answers:
                if not isinstance(a, dict):
                    continue
                mid = str(a.get("answer_id") or "").strip()
                if mid.startswith("m."):
                    mids.append(mid)
        seen = set()
        uniq: List[str] = []
        for m in mids:
            if m in seen:
                continue
            seen.add(m)
            uniq.append(m)
        out[qid] = uniq
    return out


def _load_mid_labels(path: Path) -> Dict[str, List[str]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"mid_labels must be a JSON object: {path}")
    out: Dict[str, List[str]] = {}
    for k, v in obj.items():
        mid = str(k).strip()
        if not mid.startswith("m."):
            continue
        if isinstance(v, list):
            out[mid] = [str(x).strip() for x in v if str(x).strip()]
    return out


def _build_score_fn(
    metric: str,
    *,
    cwq_file: Optional[Path],
    mid_labels_path: Optional[Path],
    allow_unfinished: bool,
) -> Tuple[str, Callable[[ResultRow], float]]:
    metric = (metric or "").strip().lower()
    if metric == "gpt4":
        def score_fn(row: ResultRow) -> float:
            return float(row.gpt4_score_raw) if row.finished else 0.0
        return "gpt4_score>=0.5", score_fn

    if metric not in {"hit1", "subset"}:
        raise ValueError(f"Unknown --metric: {metric}")
    if cwq_file is None or mid_labels_path is None:
        raise ValueError("--cwq_file and --mid_labels are required for --metric hit1/subset")

    qid2mids = _load_qid_to_gold_mids(cwq_file)
    mid_labels = _load_mid_labels(mid_labels_path)
    norm_cache: Dict[str, Dict[str, str]] = {}

    def _norm2raw_for_mid(mid: str) -> Dict[str, str]:
        if mid in norm_cache:
            return norm_cache[mid]
        labels = mid_labels.get(mid, [])
        norm2raw: Dict[str, str] = {}
        for lab in labels:
            n = _normalize_text(lab)
            if n and n not in norm2raw:
                norm2raw[n] = lab
        norm_cache[mid] = norm2raw
        return norm2raw

    if metric == "hit1":
        def score_fn(row: ResultRow) -> float:
            if (not allow_unfinished) and (not row.finished):
                return 0.0
            pred_text = row.model_answer or ""
            pred_norm = _normalize_text(pred_text)
            cands = _extract_candidates(pred_text)
            cand_norms = [_normalize_text(x) for x in cands if _normalize_text(x)]

            gold_mids = qid2mids.get(row.qid, [])
            for mid in gold_mids:
                norm2raw = _norm2raw_for_mid(mid)
                if not norm2raw:
                    continue
                for cn in cand_norms:
                    if cn in norm2raw:
                        return 1.0
                for ln in norm2raw.keys():
                    if _contains_label(pred_norm, ln):
                        return 1.0
            return 0.0

        return "hit@1", score_fn

    def score_fn(row: ResultRow) -> float:
        if (not allow_unfinished) and (not row.finished):
            return 0.0
        pred_text = row.model_answer or ""
        items = _extract_list_items(pred_text)
        if not items:
            return 0.0

        gold_mids = qid2mids.get(row.qid, [])
        if not gold_mids:
            return 0.0

        matched_any = False
        for item in items:
            cn = _normalize_text(item)
            if not cn:
                continue
            ok_item = False
            for mid in gold_mids:
                norm2raw = _norm2raw_for_mid(mid)
                if not norm2raw:
                    continue
                if cn in norm2raw:
                    ok_item = True
                    break
                for ln in norm2raw.keys():
                    if _contains_label(cn, ln):
                        ok_item = True
                        break
                if ok_item:
                    break
            if not ok_item:
                return 0.0  # extra item
            matched_any = True

        return 1.0 if matched_any else 0.0

    return "subset(no_extra)", score_fn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=Path, default=Path("outputs/base_1000"))
    ap.add_argument("--sft_dir", type=Path, default=Path("outputs/sft_1000"))
    ap.add_argument("--base_jsonl", type=Path, default=None)
    ap.add_argument("--sft_jsonl", type=Path, default=None)
    ap.add_argument("--metric", type=str, default="gpt4", choices=["gpt4", "hit1", "subset"])
    ap.add_argument("--cwq_file", type=Path, default=None, help="Required for --metric hit1/subset.")
    ap.add_argument("--mid_labels", type=Path, default=None, help="Required for --metric hit1/subset.")
    ap.add_argument(
        "--allow_unfinished",
        action="store_true",
        help="For --metric hit1 only: allow unfinished samples to score as correct.",
    )
    args = ap.parse_args()

    base_jsonl = args.base_jsonl or _pick_result_jsonl(args.base_dir)
    sft_jsonl = args.sft_jsonl or _pick_result_jsonl(args.sft_dir)
    print(f"base jsonl: {base_jsonl}")
    print(f"sft  jsonl: {sft_jsonl}")

    base_res = load_results(base_jsonl)
    sft_res = load_results(sft_jsonl)
    base_exec = load_exec(args.base_dir / "logs")
    sft_exec = load_exec(args.sft_dir / "logs")

    metric_name, score_fn = _build_score_fn(
        args.metric,
        cwq_file=args.cwq_file,
        mid_labels_path=args.mid_labels,
        allow_unfinished=bool(args.allow_unfinished),
    )

    base_scored: Dict[str, ScoredItem] = {}
    for qid, r in base_res.items():
        s = float(score_fn(r))
        base_scored[qid] = ScoredItem(result=r, exec=base_exec.get(qid), score=s, correct=(s >= 0.5))

    sft_scored: Dict[str, ScoredItem] = {}
    for qid, r in sft_res.items():
        s = float(score_fn(r))
        sft_scored[qid] = ScoredItem(result=r, exec=sft_exec.get(qid), score=s, correct=(s >= 0.5))

    base_rows = list(base_scored.values())
    sft_rows = list(sft_scored.values())

    _print_model_summary("base", base_rows, metric_name=metric_name)
    _print_model_summary("sft", sft_rows, metric_name=metric_name)

    merged: List[Tuple[str, ScoredItem]] = [("base", it) for it in base_rows] + [("sft", it) for it in sft_rows]

    _print_group_table(_group_stats(merged))
    _print_mismatch_hist("base", base_rows)
    _print_mismatch_hist("sft", sft_rows)
    _print_planlen_bucket_table(
        base_scored=base_scored,
        sft_scored=sft_scored,
        base_exec=base_exec,
        sft_exec=sft_exec,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
