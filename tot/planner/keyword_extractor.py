# -*- coding: utf-8 -*-
"""Extracts raw keywords from HL question via LLM"""
# ------------------------------------------------
import json
from typing import List
import logging

logger = logging.getLogger("tot.planner")

def extract_keywords(question: str, llm, *, temperature: float = 0.0) -> List[str]:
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
Q: "What compounds treat fever?"
A: ["Compound", "fever"]
""".strip()

    prompt = sys_prompt + "\n\nQuestion: \"" + question + "\""
    rsp = llm.invoke(prompt, temperature=temperature, expect_json=True)
    return json.loads(rsp)


