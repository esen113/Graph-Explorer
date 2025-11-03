#!/usr/bin/env python3
"""
Utility to execute the CWQ-provided SPARQL against the configured Freebase backend.

It iterates over the JSON dataset, runs each `sparql` query, and separates the
questions into two reports:
    * success file   – queries that returned at least one row
    * failure file   – queries that raised an error or returned no rows

Both reports are written as JSON arrays for easier downstream inspection.
The success file includes a small sample of the result rows (by default 5) and
their count so that large answers do not bloat the file.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from tot.agent.fb_graph_funcs import FBGraphFuncs


def _coerce_row(row: Sequence[Any]) -> List[str]:
    """Convert a DB row into JSON-serialisable strings."""
    return ["" if value is None else str(value) for value in row]


def _load_dataset(path: Path) -> List[Dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise SystemExit(f"Dataset file not found: {path}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Failed to parse JSON at {path}: {exc}") from exc

    if not isinstance(data, list):
        raise SystemExit(f"Expected dataset JSON to be a list, got {type(data).__name__}")
    return data


def run_queries(
    dataset: Iterable[Dict[str, Any]],
    *,
    limit: int | None = None,
    sample_rows: int = 5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    gfunc = FBGraphFuncs()

    successes: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    processed = 0
    for idx, example in enumerate(dataset):
        if limit is not None and processed >= limit:
            break

        qid = example.get("ID") or example.get("webqsp_ID") or f"example_{idx}"
        question = example.get("question") or example.get("webqsp_question") or ""
        sparql = example.get("sparql")

        if not sparql:
            failures.append(
                {
                    "id": qid,
                    "question": question,
                    "reason": "missing_sparql",
                }
            )
            processed += 1
            continue

        try:
            rows = gfunc._sparql_rows(sparql)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            logging.exception("Query failed for %s", qid)
            failures.append(
                {
                    "id": qid,
                    "question": question,
                    "reason": "exception",
                    "detail": str(exc),
                }
            )
            processed += 1
            continue

        if rows:
            successes.append(
                {
                    "id": qid,
                    "question": question,
                    "row_count": len(rows),
                    "rows_sample": [_coerce_row(r) for r in rows[:sample_rows]],
                }
            )
        else:
            failures.append(
                {
                    "id": qid,
                    "question": question,
                    "reason": "empty_result",
                }
            )
        processed += 1

    return successes, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CWQ SPARQL queries and separate successes/failures.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("tot/data/CWQ/ComplexWebQuestions_test.json"),
        help="Path to the CWQ JSON dataset (default: %(default)s).",
    )
    parser.add_argument(
        "--success-out",
        type=Path,
        default=Path("cwq_sparql_success.json"),
        help="Where to write the successful query summary (default: %(default)s).",
    )
    parser.add_argument(
        "--failure-out",
        type=Path,
        default=Path("cwq_sparql_failures.json"),
        help="Where to write failures (default: %(default)s).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on how many queries to run (default: run all).",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=5,
        help="How many result rows to store per successful query (default: %(default)s).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    dataset = _load_dataset(args.dataset)
    logging.info("Loaded %d questions from %s", len(dataset), args.dataset)

    successes, failures = run_queries(dataset, limit=args.limit, sample_rows=args.sample_rows)

    args.success_out.write_text(json.dumps(successes, ensure_ascii=False, indent=2), encoding="utf-8")
    args.failure_out.write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")

    logging.info("Finished: %d successes, %d failures", len(successes), len(failures))
    logging.info("Successes written to %s", args.success_out)
    logging.info("Failures written to %s", args.failure_out)


if __name__ == "__main__":
    main()
