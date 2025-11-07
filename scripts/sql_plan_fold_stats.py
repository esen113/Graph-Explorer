#!/usr/bin/env python3
"""
Compile CWQ SPARQL queries into planner stage steps and report how many
generated plans contain folded type filters.

Example:
    python scripts/sql_plan_fold_stats.py \
        --dataset tot/data/CWQ/ComplexWebQuestions_test.json --verbose
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Dict, Iterable, List, Sequence

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def slugify(question: str) -> str:
    if not question:
        return "q_"
    text = _NON_ALNUM_RE.sub("_", question.lower())
    return (f"q_{text}")[:48]


# Ensure folding is enabled before importing the pipeline.
os.environ.setdefault("TOT_PLAN_COLLAPSE_HELPERS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tot.planner.sql2linear_pipeline import compile_query  # noqa: E402,E501


def load_rows(path: Path) -> List[Dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        rows = data.get("data")
        if not isinstance(rows, list):
            raise ValueError(f"Unsupported CWQ JSON format at {path}")
        return rows
    if not isinstance(data, list):
        raise ValueError(f"Unexpected JSON top-level type {type(data)} in {path}")
    return data


def has_folded_helper(stage_steps: Sequence[Dict]) -> bool:
    for step in stage_steps or []:
        helpers = step.get("helpers")
        if not helpers:
            continue
        for helper in helpers:
            if (helper or {}).get("op") == "relation_filter":
                return True
    return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SQL-to-plan fold statistics.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("tot/data/CWQ/ComplexWebQuestions_test.json"),
        help="CWQ JSON file containing SPARQL queries.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional maximum number of queries to compile (0 = all).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print IDs of questions whose plans contain folded helpers.",
    )
    parser.add_argument(
        "--histogram",
        action="store_true",
        help="Print a histogram of plan step counts (all visible plans).",
    )
    parser.add_argument(
        "--folded-output",
        type=Path,
        help="Optional path to save folded question IDs (one per line).",
    )
    args = parser.parse_args(argv)

    dataset_path = args.dataset
    if not dataset_path.is_file():
        parser.error(f"Dataset not found: {dataset_path}")

    rows = load_rows(dataset_path)
    limit = args.limit if args.limit and args.limit > 0 else len(rows)

    total = 0
    gated = 0
    folded = 0
    folded_ids: List[str] = []
    folded_step_total = 0
    plain_step_total = 0
    plain_count = 0
    hist: Dict[int, int] = {}
    parse_fail = 0
    folded_list: List[str] = []

    for row in rows[:limit]:
        sparql = row.get("sparql")
        if not sparql:
            continue
        question = row.get("question") or row.get("webqsp_question") or row.get("machine_question")
        qid = slugify(question or "")
        total += 1
        try:
            output = compile_query(sparql=sparql)
        except Exception as exc:
            parse_fail += 1
            if args.verbose:
                print(f"[WARN] compile failed for {qid}: {exc}")
            continue
        if output.gated_reasons:
            gated += 1
            continue
        stage_steps = output.stage_linear_steps
        steps_len = len(stage_steps or [])
        hist[steps_len] = hist.get(steps_len, 0) + 1
        if has_folded_helper(stage_steps):
            folded += 1
            folded_step_total += steps_len
            if args.verbose:
                folded_ids.append(str(qid))
            if args.folded_output:
                folded_list.append(str(qid))
        else:
            plain_count += 1
            plain_step_total += steps_len

    effective = total - gated
    pct_folded = (folded / effective * 100) if effective else 0.0
    avg_folded = (folded_step_total / folded) if folded else 0.0
    avg_plain = (plain_step_total / plain_count) if plain_count else 0.0

    print(f"Dataset            : {dataset_path}")
    print(f"Queries processed  : {total}")
    print(f"Compile failures   : {parse_fail}")
    print(f"Gated (no visible plan): {gated}")
    print(f"Visible plans      : {effective}")
    print(f"Folded plans       : {folded} ({pct_folded:5.2f}%)")
    print(f"Avg steps (folded) : {avg_folded:5.2f}")
    print(f"Avg steps (plain)  : {avg_plain:5.2f}")
    if args.histogram:
        print("\nPlan length histogram (steps: count):")
        for steps in sorted(hist):
            print(f"{steps:2d}: {hist[steps]}")

    if args.verbose and folded_ids:
        print("\nFolded plan IDs:")
        for qid in folded_ids:
            print(f"- {qid}")
    if args.folded_output:
        args.folded_output.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(folded_list) + ("\n" if folded_list else "")
        args.folded_output.write_text(text, encoding="utf-8")
        print(f"\nFolded ID list written to: {args.folded_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
