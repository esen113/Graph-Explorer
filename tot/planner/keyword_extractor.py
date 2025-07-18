# -*- coding: utf-8 -*-
"""Extracts raw keywords from HL question via LLM"""
# ------------------------------------------------
import json
from typing import List
import logging

logger = logging.getLogger("tot.planner")

def extract_keywords(
    question: str,
    llm,
    *,
    temperature: float = 0.0,
    max_retry: int = 3,
) -> List[str]:
    """Return raw keyword list (no type/entity judgment)."""
    sys_prompt = """
You are a biomedical keyword extractor.
Your job is to pull out ONLY biomedical noun phrases
(e.g., Anatomy, Biological Process, Cellular Component, Compound,
Disease, Gene, Molecular Function, Pathway,
Pharmacologic Class, Side Effect, Symptom).
Ignore verbs, stop-words, generic words, or anything that is
not a concrete biomedical concept.

Rules:
1. Return unique *singular* forms (no plurals, no duplicates).
2. Do NOT include the same word in different inflections.
3. The array MUST contain at least 2 items; if unsure, make a best guess.
4. Output MUST be a pure JSON array of strings, nothing else.

Examples:
Q: "What is the disease related to TCTE1 and located in the strand of hair?"
A: ["disease", "TCTE1", "strand of hair"]
""".strip()

    feedback_tail = ""
    last_err = ""

    for attempt in range(1, max_retry + 1):
        prompt = sys_prompt + feedback_tail + f"\n\nQuestion: \"{question}\""
        rsp = llm.invoke(prompt, temperature=temperature, expect_json=True)

        try:
            result = json.loads(rsp)
        except Exception as e:
            last_err = f"JSON parse error: {e}"
            result = None

        if isinstance(result, dict):
            # 遍历字典的所有 value，取第一个 "字符串列表" 的字段
            for v in result.values():
                if isinstance(v, list) and all(isinstance(x, str) for x in v):
                    result = v
                    break

        if isinstance(result, list) and all(isinstance(x, str) for x in result):
            if attempt > 1:
                logger.debug("[extract_keywords] fixed in retry #%d", attempt)
            return result

        feedback_tail = (
            "\nYour last answer was INVALID. "
            "Please reply with **ONLY** a JSON array of singular biomedical keywords."
        )

    raise ValueError(
        f"LLM did not return a valid keyword list after {max_retry} tries. "
        f"Last error: {last_err}"
    )


