#!/usr/bin/env python3
"""
Compute the compile success rate of CWQ gold SPARQL -> sql2linear plan.

Definition:
  compiled = compile_query(sparql=...) returns without raising
  total    = number of examples evaluated

Default behavior:
  - Use the first 1/3 of the CWQ train split (preserves ordering).
  - Report numerator/denominator + percentage.

Example:
  python scripts/cwq_sql2linear_compile_rate.py \
    --cwq_file tot/data/CWQ/ComplexWebQuestions_train.json

  python scripts/cwq_sql2linear_compile_rate.py \
    --cwq_file tot/data/CWQ/ComplexWebQuestions_train.json \
    --take 1000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tot.planner.sql2linear_pipeline import compile_query


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _parse_fraction(text: str) -> Fraction:
    text = (text or "").strip()
    if not text:
        raise ValueError("empty fraction")
    if "/" in text:
        return Fraction(text)
    # Accept decimals like 0.333
    return Fraction(text).limit_denominator(1_000_000)


def _load_cwq(path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"CWQ file must be a JSON array: {path}")
    out: List[Dict[str, Any]] = []
    for obj in raw:
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _compute_take(n_total: int, *, take: Optional[int], fraction: Fraction) -> int:
    if take is not None:
        return max(0, min(n_total, int(take)))
    # floor(total * fraction) without float error
    return max(0, min(n_total, (n_total * fraction.numerator) // fraction.denominator))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cwq_file",
        type=Path,
        default=Path("tot/data/CWQ/ComplexWebQuestions_train.json"),
        help="CWQ train/dev/test JSON file (array).",
    )
    ap.add_argument(
        "--fraction",
        type=str,
        default="1/3",
        help="Evaluate the first fraction of the dataset (default: 1/3). Ignored if --take is set.",
    )
    ap.add_argument("--take", type=int, default=None, help="Evaluate the first N examples (overrides --fraction).")
    ap.add_argument("--progress_every", type=int, default=200, help="Print progress every N examples.")
    ap.add_argument(
        "--gate_property_path",
        action="store_true",
        default=True,
        help="Pass gate_property_path=True to compile_query (default: true).",
    )
    ap.add_argument(
        "--no_gate_property_path",
        action="store_true",
        help="Override: pass gate_property_path=False to compile_query.",
    )
    ap.add_argument(
        "--ignore_var_neq",
        action="store_true",
        default=True,
        help="Pass ignore_var_neq=True to compile_query (default: true).",
    )
    ap.add_argument(
        "--no_ignore_var_neq",
        action="store_true",
        help="Override: pass ignore_var_neq=False to compile_query.",
    )
    ap.add_argument(
        "--dump_failures",
        type=Path,
        default=None,
        help="Optional: write failed qids to this JSONL file (qid + error_type).",
    )
    args = ap.parse_args()

    if not args.cwq_file.is_file():
        raise SystemExit(f"Missing file: {args.cwq_file}")

    frac = _parse_fraction(args.fraction)
    data = _load_cwq(args.cwq_file)
    n_total = len(data)
    n_eval = _compute_take(n_total, take=args.take, fraction=frac)

    gate_property_path = bool(args.gate_property_path) and (not bool(args.no_gate_property_path))
    ignore_var_neq = bool(args.ignore_var_neq) and (not bool(args.no_ignore_var_neq))

    print(f"[{_now()}] file={args.cwq_file} total={n_total} eval_first={n_eval}")
    print(f"[{_now()}] compile_query(gate_property_path={gate_property_path}, ignore_var_neq={ignore_var_neq})")

    compiled = 0
    missing_sparql = 0
    err_types: Counter[str] = Counter()
    failures: List[Tuple[str, str]] = []

    t0 = time.time()
    for i in range(n_eval):
        obj = data[i]
        qid = str(obj.get("ID") or obj.get("qid") or f"row_{i}")
        sparql = obj.get("sparql")
        if not isinstance(sparql, str) or not sparql.strip():
            missing_sparql += 1
            err_types["missing_sparql"] += 1
            failures.append((qid, "missing_sparql"))
        else:
            try:
                compile_query(
                    sparql=sparql,
                    gate_property_path=gate_property_path,
                    ignore_var_neq=ignore_var_neq,
                )
                compiled += 1
            except Exception as e:  # noqa: BLE001 - intentionally count all failures
                et = type(e).__name__
                err_types[et] += 1
                failures.append((qid, et))

        if args.progress_every and (i + 1) % int(args.progress_every) == 0:
            dt = time.time() - t0
            rate = (compiled / (i + 1)) if (i + 1) else 0.0
            print(f"[{_now()}] {i+1}/{n_eval} compiled={compiled} rate={rate:.2%} elapsed={dt:.1f}s")

    total = n_eval
    compile_rate = (compiled / total) if total else 0.0
    print("\nCompileRate")
    print(f"compiled={compiled}")
    print(f"total={total}")
    print(f"CompileRate={compile_rate:.2%}")

    if missing_sparql:
        print(f"missing_sparql={missing_sparql}")

    if err_types:
        print("\nTop error types:")
        for k, v in err_types.most_common(20):
            print(f"{k}\t{v}")

    if args.dump_failures is not None:
        args.dump_failures.parent.mkdir(parents=True, exist_ok=True)
        with args.dump_failures.open("w", encoding="utf-8") as f:
            for qid, et in failures:
                f.write(json.dumps({"qid": qid, "error_type": et}, ensure_ascii=False) + "\n")
        print(f"\nWrote failures to: {args.dump_failures}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
