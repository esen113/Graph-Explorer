#!/usr/bin/env python3
"""
Evaluate Hit@1 for CWQ "plan shard" JSONL logs by comparing the episode Finish answer
against CWQ dataset gold answers (answer_id labels).

This is for files like:
  outputs/cwq_train_plan/.../cwq_train_plan.shard00.jsonl

Those files contain many lines per qid (step-by-step). We:
  - group by qid
  - extract the (last) Finish action final answer string (if any)
  - map the episode to CWQ gold answers by matching the *question string*
  - compute deterministic Hit@1 using a cached MID->labels map

Hit@1 definition:
  hit = 1 if pred_text matches ANY label of ANY gold MID for this example.
  default strict: no Finish => hit=0.

Usage:
  # 1) build label map for train (once)
  python scripts/build_cwq_mid_label_map.py \
    --cwq_file tot/data/CWQ/ComplexWebQuestions_train.json \
    --out outputs/cwq_train_mid_labels.json

  # 2) evaluate a shard
  python scripts/eval_hit1_from_cwq_plan_shard.py \
    --cwq_file tot/data/CWQ/ComplexWebQuestions_train.json \
    --mid_labels outputs/cwq_train_mid_labels.json \
    --plan_jsonl outputs/cwq_train_plan/CWQ_test_007/cwq_train_plan.shard00.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_SPLIT_SEPS = ["\n", ";", "|", "；", "、", "•", "·"]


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


def _contains_label(pred_norm: str, label_norm: str) -> bool:
    if not pred_norm or not label_norm:
        return False
    if len(label_norm) <= 2:
        return False
    if re.fullmatch(r"[a-z0-9][a-z0-9 ._\\-]*", label_norm):
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(label_norm)}(?![a-z0-9])")
        return bool(pat.search(pred_norm))
    return label_norm in pred_norm


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in items:
        s = str(x or "").strip()
        if not s or s in seen:
            continue
        out.append(s)
        seen.add(s)
    return out


def _load_question_to_gold(cwq_file: Path) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Returns:
      - question -> [gold_mids...]
      - question -> [dataset_ID...]
    """
    raw = json.loads(cwq_file.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"CWQ file must be a JSON array: {cwq_file}")
    q2mids: Dict[str, List[str]] = {}
    q2ids: Dict[str, List[str]] = {}
    for obj in raw:
        if not isinstance(obj, dict):
            continue
        q = obj.get("question")
        if not isinstance(q, str) or not q.strip():
            continue
        q = q.strip()
        did = str(obj.get("ID") or obj.get("qid") or "")
        answers = obj.get("answers") or []
        mids: List[str] = []
        if isinstance(answers, list):
            for a in answers:
                if not isinstance(a, dict):
                    continue
                mid = str(a.get("answer_id") or "").strip()
                if mid.startswith("m."):
                    mids.append(mid)
        q2mids[q] = _dedupe_preserve_order([*(q2mids.get(q, [])), *mids])
        if did:
            q2ids[q] = _dedupe_preserve_order([*(q2ids.get(q, [])), did])
    return q2mids, q2ids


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


def _hit1(pred_text: str, gold_mids: Sequence[str], mid_labels: Dict[str, List[str]]) -> bool:
    pred_norm = _normalize_text(pred_text)
    cands = _extract_candidates(pred_text)
    cand_norms = [_normalize_text(x) for x in cands if _normalize_text(x)]
    for mid in gold_mids:
        labels = mid_labels.get(mid, [])
        if not labels:
            continue
        norm2raw: Dict[str, str] = {}
        for lab in labels:
            n = _normalize_text(lab)
            if n and n not in norm2raw:
                norm2raw[n] = lab
        for cn in cand_norms:
            if cn in norm2raw:
                return True
        for ln in norm2raw.keys():
            if _contains_label(pred_norm, ln):
                return True
    return False


@dataclass
class EpisodeResult:
    qid: str
    question: str
    finished: bool
    final_answer: str
    last_step: Optional[int]


def _extract_episode_results(plan_jsonl: Path) -> Dict[str, EpisodeResult]:
    """
    For each qid, extract:
      - question (first seen)
      - final Finish answer (last seen Finish)
      - finished flag (True if any Finish exists)
      - last_step (max step_index seen)
    """
    out: Dict[str, EpisodeResult] = {}
    for ln, line in enumerate(plan_jsonl.open("r", encoding="utf-8"), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        qid = obj.get("qid") or obj.get("ID") or obj.get("id")
        if not isinstance(qid, str) or not qid:
            continue
        question = obj.get("question")
        if not isinstance(question, str):
            question = ""
        step_index = obj.get("step_index")
        try:
            step_i = int(step_index) if step_index is not None else None
        except Exception:
            step_i = None

        cur = out.get(qid)
        if cur is None:
            cur = EpisodeResult(qid=qid, question=question.strip(), finished=False, final_answer="", last_step=step_i)
        else:
            if (not cur.question) and question.strip():
                cur.question = question.strip()
            if step_i is not None:
                if cur.last_step is None or step_i > cur.last_step:
                    cur.last_step = step_i

        action_json = obj.get("action_json")
        if isinstance(action_json, dict) and action_json.get("name") == "Finish":
            args = action_json.get("args") or {}
            if isinstance(args, dict):
                fa = args.get("final answer")
                if isinstance(fa, str):
                    cur.final_answer = fa
                    cur.finished = True

        out[qid] = cur
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwq_file", type=Path, required=True, help="CWQ train/dev/test JSON array file.")
    ap.add_argument("--mid_labels", type=Path, required=True, help="MID->labels JSON (build_cwq_mid_label_map.py).")
    ap.add_argument("--plan_jsonl", type=Path, required=True, help="Plan shard JSONL (many lines per qid).")
    ap.add_argument(
        "--require_finish",
        action="store_true",
        default=True,
        help="Strict: if no Finish in the shard for a qid => hit=0 (default: true).",
    )
    ap.add_argument("--out_jsonl", type=Path, default=None, help="Optional per-qid output JSONL.")
    args = ap.parse_args()

    q2mids, q2ids = _load_question_to_gold(args.cwq_file)
    mid_labels = _load_mid_labels(args.mid_labels)
    ep = _extract_episode_results(args.plan_jsonl)

    total = len(ep)
    mapped = 0
    multi_id = 0
    missing_question = 0
    finished = 0
    hit = 0
    hit_finish = 0

    err = Counter()

    out_rows: List[Dict[str, Any]] = []

    for qid, e in ep.items():
        question = e.question
        gold_mids = q2mids.get(question, [])
        ids = q2ids.get(question, [])
        if not question or question not in q2mids:
            missing_question += 1
            err["missing_question"] += 1
        else:
            mapped += 1
            if len(ids) > 1:
                multi_id += 1

        if e.finished:
            finished += 1

        if args.require_finish and (not e.finished):
            ok = False
            mode = "no_finish"
        elif not gold_mids:
            ok = False
            mode = "no_gold"
        else:
            ok = _hit1(e.final_answer, gold_mids, mid_labels)
            mode = "hit" if ok else "miss"

        if ok:
            hit += 1
            if e.finished:
                hit_finish += 1

        if args.out_jsonl is not None:
            out_rows.append(
                {
                    "qid": qid,
                    "dataset_ids": ids,
                    "question": question,
                    "finished": e.finished,
                    "final_answer": e.final_answer,
                    "hit1": int(ok),
                    "mode": mode,
                    "gold_mids": gold_mids,
                    "last_step": e.last_step,
                }
            )

    acc = hit / total if total else 0.0
    finish_rate = finished / total if total else 0.0
    acc_finish = (hit_finish / finished) if finished else 0.0

    print(f"N={total}")
    print(f"mapped_by_question={mapped} ({mapped}/{total})")
    if multi_id:
        print(f"multi_dataset_id_questions={multi_id}")
    if missing_question:
        print(f"missing_question={missing_question}")
    print(f"finish_rate={finish_rate:.4%} ({finished}/{total})")
    print(f"hit@1={acc:.4%} ({hit}/{total})")
    print(f"hit@1|finish={acc_finish:.4%} ({hit_finish}/{finished})")

    if err:
        print("\nError breakdown:")
        for k, v in err.most_common(20):
            print(f"{k}\t{v}")

    if args.out_jsonl is not None:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as f:
            for row in out_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\nWrote per-qid details to: {args.out_jsonl}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

