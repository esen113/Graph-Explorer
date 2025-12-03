#!/usr/bin/env python3
"""
Enumerate literal features for a list of Freebase node IDs using the existing GraphAgent
stack (which builds the Freebase graph functions). Results are de-duplicated and written
to a file under tot/ontology by default.

Usage:
    PYTHONPATH=. python scripts/export_freebase_features.py \
      --dataset-name CWQ \
      --data-dir tot/data/CWQ \
      --ids-file ids.txt \
      --output tot/ontology/freebase_features.txt
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, List, Set

from tot.agent.GraphAgent import GraphAgent
from tot.env.graph_agent_env import GraphAgentEnv
from tot.prompts.graph_prompts import graph_agent_prompt


class ConstantLLM:
    """Deterministic stub to satisfy GraphAgent."""

    def __init__(self, thought_text: str = "Thought: Following planner instructions."):
        self.thought_text = thought_text

        class _Enc:
            @staticmethod
            def encode(text: str) -> List[str]:
                return text.split()

        self.enc = _Enc()
        self.max_len = 128_000

    def invoke(self, prompt: str, *, expect_json: bool = False, **_: Any) -> Any:
        if expect_json:
            return {"name": "Finish", "args": {"final answer": ""}}
        return self.thought_text


def build_agent(dataset: str, data_dir: Path) -> GraphAgent:
    args = SimpleNamespace()
    args.dataset = dataset
    args.path = str(data_dir)
    args.kg_backend = "freebase_sparql"
    args.max_combo = 4048
    args.max_hops = 8
    args.temperature = 0.0
    args.eval_mode = "exact"
    args.stage_budget = 6
    args.reason_max = 70
    args.json_max = 80
    args.hide_plan_hints = True
    # 压缩/压缩触发等参数可按需继续在 args 上设置

    agent = GraphAgent(ConstantLLM(), args, graph_agent_prompt)
    if not hasattr(agent, "args"):
        setattr(agent, "args", args)
    return agent


def load_ids(path: Path) -> List[str]:
    ids: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line)
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump Freebase literal feature predicates for given node IDs.")
    parser.add_argument("--dataset-name", required=True, help="Dataset name (e.g., CWQ).")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset directory (for agent/env init).")
    parser.add_argument("--ids-file", type=Path, required=True, help="File containing node IDs (one per line).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tot/ontology/freebase_features.txt"),
        help="Output file to write unique feature predicates.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional limit of IDs to process (0 = all).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ids = load_ids(args.ids_file)
    if args.limit and args.limit > 0:
        ids = ids[: args.limit]
    if not ids:
        raise ValueError("No node IDs found in ids-file.")

    agent = build_agent(args.dataset_name, args.data_dir)
    env = GraphAgentEnv(
        agent=agent,
        stage_reward=0.0,
        final_success_reward=1.0,
        dataset_name=args.dataset_name,
        data_dir=str(args.data_dir),
    )

    gfunc = env.agent.gfunc
    features: Set[str] = set()
    for idx, nid in enumerate(ids, 1):
        try:
            feats = gfunc.list_features(nid) or []
            features.update(feats)
        except Exception as exc:
            logging.warning("list_features failed for %s: %s", nid, exc)
        if idx % 50 == 0:
            logging.info("Processed %d/%d ids, unique features=%d", idx, len(ids), len(features))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(sorted(features)) + "\n", encoding="utf-8")
    logging.info("Done. Unique features=%d written to %s", len(features), args.output)


if __name__ == "__main__":
    main()
