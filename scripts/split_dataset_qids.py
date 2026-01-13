#!/usr/bin/env python3
"""Split dataset question IDs into deterministic shards.

This utility mirrors the dataset loading logic used by
``tot.sft.generate_freebase_plan_sft`` so that every shard receives exactly
the same question IDs GraphAgent would otherwise iterate over.  Each shard is
written as ``<prefix><idx>.txt`` where every line stores one question ID.

Example:
    python scripts/split_dataset_qids.py \
        --dataset-name CWQ \
        --data-dir tot/data/CWQ \
        --total-shards 8 \
        --output-dir tot/sft/qid_splits
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
from typing import Iterable, List

from tot.env.graph_agent_env import _load_dataset


def _split(items: List[str], total: int) -> List[List[str]]:
    if total <= 1:
        return [list(items)]
    n = len(items)
    base = n // total
    remainder = n % total
    chunks: List[List[str]] = []
    start = 0
    for idx in range(total):
        extra = 1 if idx < remainder else 0
        end = start + base + extra
        chunks.append(items[start:end])
        start = end
    return chunks


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Split dataset qids into shards.")
    ap.add_argument(
        "--dataset-name",
        required=True,
        help="Dataset name (e.g., CWQ). Used to mirror tot.sft data loading.",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory that contains the dataset JSON/JSONL (same as --data-dir in generate_freebase_plan_sft).",
    )
    ap.add_argument(
        "--total-shards",
        type=int,
        required=True,
        help="How many equally sized qid files to produce.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for the generated shard text files.",
    )
    ap.add_argument(
        "--prefix",
        default="shard",
        help="Filename prefix (default: shard -> shard0.txt, shard1.txt, ...).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed to shuffle qids before splitting. If omitted, keeps original order.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.total_shards <= 0:
        raise ValueError("--total-shards must be positive")

    dataset = _load_dataset(str(args.data_dir), args.dataset_name)
    qids: List[str] = []
    if hasattr(dataset, "items"):
        qids = [sample.qid for sample in dataset.items]
    if not qids:
        qids = [str(entry.get("qid") or entry.get("id")) for entry in dataset]
        qids = [qid for qid in qids if qid]
    if not qids:
        raise RuntimeError("Dataset has no samples or qids could not be derived.")

    if args.seed is not None:
        rng = random.Random(args.seed)
        rng.shuffle(qids)

    chunks = _split(qids, args.total_shards)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    width = max(2, len(str(args.total_shards - 1)))

    for shard_idx, shard_qids in enumerate(chunks):
        shard_path = args.output_dir / f"{args.prefix}{shard_idx:0{width}d}.txt"
        shard_path.write_text("\n".join(shard_qids) + "\n", encoding="utf-8")
        print(f"[shard {shard_idx}] wrote {len(shard_qids)} qids -> {shard_path}")

    print(f"Total samples: {len(qids)}; shards: {args.total_shards}")


if __name__ == "__main__":
    main()
