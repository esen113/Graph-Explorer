# -*- coding: utf-8 -*-
"""select_best_path

Utility script to pick the best reasoning path returned by
``plan()`` via an LLM vote.
"""
import os
import math
import json
import textwrap
from typing import List

from tot.planner.planner_glue import plan, PlannerResult
from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

# ============ 1. Configuration ============ #
MAX_PER_BATCH = 20           # Threshold
FINAL_PLAYOFF = True         # Whether to run a final playoff between batch winners

LLM_MODEL = "gpt-3.5-turbo"  # or "gpt-4o-..."
LLM_TEMPERATURE = 0.0

# Provide your own graph-agent prompt here
AGENT_CONTEXT = """
You are a biomedical KG assistant.
"There are eleven types of nodes in the graph: Anatomy, Biological Process, Cellular Component, Compound, Disease, Gene, Molecular Function, Pathway, Pharmacologic Class, Side Effect, Symptom.\n"
        "Each node has name feature.\n"
        "There are these types of edges: Anatomy-downregulates-Gene, Anatomy-expresses-Gene, Anatomy-upregulates-Gene, Compound-binds-Gene, Compound-causes-Side Effect, Compound-downregulates-Gene, Compound-palliates-Disease, Compound-resembles-Compound, Compound-treats-Disease, Compound-upregulates-Gene, Disease-associates-Gene, Disease-downregulates-Gene, Disease-localizes-Anatomy, Disease-presents-Symptom, Disease-resembles-Disease, Disease-upregulates-Gene, Gene-covaries-Gene, Gene-interacts-Gene, Gene-participates-Biological Process, Gene-participates-Cellular Component, Gene-participates-Molecular Function, Gene-participates-Pathway, Gene-regulates-Gene, Pharmacologic Class-includes-Compound."
"""

# ============ 2. Helper Functions ============ #
def split_batches(paths: List[PlannerResult], max_per_batch: int = MAX_PER_BATCH) -> List[List[PlannerResult]]:
    """Split all paths into a number of batches."""
    n = len(paths)
    if n <= max_per_batch:
        return [paths]

    batch_num = n // max_per_batch + 1  # ceil(n/20)
    avg_size = math.ceil(n / batch_num)
    return [paths[i : i + avg_size] for i in range(0, n, avg_size)]


def path2text(pr: PlannerResult, idx: int) -> str:
    """Format a single PlannerResult into a human readable string with index."""
    triples = " | ".join([f"({s},{r},{t})" for s, r, t in pr.triples])
    return f"{idx}. {triples}"


def build_prompt(batch: List[PlannerResult], question: str, entity_summary: str = "") -> str:
    """Assemble the prompt for the LLM."""
    header = textwrap.dedent(
        f"""
        {AGENT_CONTEXT}

        Question: {question}

        {entity_summary}

        Below are {len(batch)} candidate reasoning paths (indexed 1-{len(batch)}).
        Choose the SINGLE path id that is **most likely** to answer the question.

        Answer format **MUST BE** a pure JSON like: {{"best_id": 3}}
        Do **NOT** output anything else.
        """
    )
    body = "\n".join([path2text(pr, i + 1) for i, pr in enumerate(batch)])
    return header + "\n" + body


def ask_llm(prompt: str) -> int:
    """Send the prompt to an LLM and parse the returned JSON."""
    llm = ChatOpenAI(model_name=LLM_MODEL, temperature=LLM_TEMPERATURE, max_tokens=100)
    resp = llm([
        SystemMessage(content="You are ChatGPT."),
        HumanMessage(content=prompt),
    ]).content.strip()

    try:
        best_id = json.loads(resp)["best_id"]
        return int(best_id)
    except Exception as exc:
        raise ValueError(f"Failed to parse LLM output: {resp}") from exc


# ============ 3. Main Process ============ #
def pick_best_path(
    question: str,
    retriever,
    *,
    return_entities: bool = False,
) -> PlannerResult | tuple[PlannerResult, dict]:
    """Call ``plan`` and select the best path via LLM voting."""
    all_paths, ents = plan(question, retriever, return_entities=True)
    if not all_paths:
        raise RuntimeError("PlannerGlue returned no paths")

    if ents:
        entity_summary = "Entity mapping detected: " + ", ".join(
            f"{k} → {v}" for k, v in ents.items()
        )
    else:
        entity_summary = "(No entity resolved)"

    batches = split_batches(all_paths, MAX_PER_BATCH)

    winners: List[PlannerResult] = []
    for b_idx, batch in enumerate(batches, 1):
        prompt = build_prompt(batch, question, entity_summary)
        best_id = ask_llm(prompt)
        assert 1 <= best_id <= len(batch), "best_id out of range"
        winners.append(batch[best_id - 1])
        print(f"✔ Batch {b_idx}: LLM chose path #{best_id}")

    if FINAL_PLAYOFF and len(winners) > 1:
        final_prompt = build_prompt(winners, question, entity_summary)
        best_idx = ask_llm(final_prompt)
        print(f"🏆 Play-off selected final path #{best_idx}")
        best = winners[best_idx - 1]
    else:
        best = winners[0]

    if return_entities:
        return best, ents
    return best


# ---------------- demo ----------------
if __name__ == "__main__":
    from tot.agent.retriever import Retriever

    retr = Retriever(
        embedding_pkl="tot/data/my_precomputed_embeddings.pkl",
        graph=json.load(open("tot/data/graph.json")),
        embed_model_name="sentence-transformers/all-mpnet-base-v2",
        use_gpu=False,
    )

    q = "Can you tell me the disease connected to SCT and based in the lymph node?"
    best = pick_best_path(q, retr)

    print("\n===== BEST PATH =====")
    for tri in best.triples:
        print("  ", tri)
