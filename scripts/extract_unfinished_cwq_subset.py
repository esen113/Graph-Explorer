#!/usr/bin/env python3
"""
Extract unfinished qids from a tot.run predictions JSONL, and build a CWQ JSON array
subset (compatible with `tot/run.py --qa_file ...`) for reruns.

Typical use (rerun only unfinished with fallback enabled):
  python scripts/extract_unfinished_cwq_subset.py \
    --pred_jsonl outputs/outputs_qwen3/cwq_freebase_linear_qwen3_lora1662.jsonl \
    --cwq_file tot/data/CWQ/ComplexWebQuestions_dev.json \
    --out_cwq_json outputs/outputs_qwen3/unfinished_cwq_dev.json \
    --out_qids outputs/outputs_qwen3/unfinished_qids.txt

Then run:
  export TOT_FINAL_GUESS_ON_BUDGET=1
  # keep your original tot.run commandline, but replace --qa_file with the subset file
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Set


def _load_unfinished_qids(pred_jsonl: Path) -> Set[str]:
    qids: Set[str] = set()
    for ln, line in enumerate(pred_jsonl.open("r", encoding="utf-8"), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            raise ValueError(f"Bad JSON at {pred_jsonl}:{ln}")
        qid = str(obj.get("qid") or "").strip()
        if not qid:
            continue
        finished = bool(obj.get("finished", False))
        if not finished:
            qids.add(qid)
    return qids


def _load_cwq_array(path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"CWQ file must be a JSON array: {path}")
    out: List[Dict[str, Any]] = []
    for obj in raw:
        if isinstance(obj, dict):
            out.append(obj)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_jsonl", type=Path, required=True, help="Predictions JSONL from tot.run.")
    ap.add_argument("--cwq_file", type=Path, required=True, help="CWQ dev/test JSON array file.")
    ap.add_argument("--out_cwq_json", type=Path, required=True, help="Output CWQ JSON array subset.")
    ap.add_argument("--out_qids", type=Path, default=None, help="Optional: write unfinished qids (one per line).")
    args = ap.parse_args()

    unfinished = _load_unfinished_qids(args.pred_jsonl)
    cwq = _load_cwq_array(args.cwq_file)

    kept: List[Dict[str, Any]] = []
    missing: List[str] = []

    # Build an index for faster filtering.
    by_id: Dict[str, Dict[str, Any]] = {}
    for obj in cwq:
        qid = str(obj.get("ID") or obj.get("qid") or "").strip()
        if qid:
            by_id[qid] = obj

    for qid in sorted(unfinished):
        obj = by_id.get(qid)
        if obj is None:
            missing.append(qid)
            continue
        kept.append(obj)

    args.out_cwq_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_cwq_json.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.out_qids is not None:
        args.out_qids.parent.mkdir(parents=True, exist_ok=True)
        args.out_qids.write_text("\n".join(sorted(unfinished)) + "\n", encoding="utf-8")

    print(f"pred_unfinished={len(unfinished)}")
    print(f"cwq_subset_written={len(kept)} -> {args.out_cwq_json}")
    if args.out_qids is not None:
        print(f"qid_list_written={args.out_qids}")
    if missing:
        print(f"missing_in_cwq={len(missing)} (show first 20)")
        for qid in missing[:20]:
            print(f"  - {qid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

