# -*- coding: utf-8 -*-
"""Extracts raw keywords from HL question via LLM"""
# ------------------------------------------------
import json
import os
from typing import List
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))


def _get_model(llm_version: str | None) -> str:
    """Return the model name from arg or OPENAI_MODEL env."""
    if llm_version:
        return llm_version
    return os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

def extract_keywords_llm(question: str, llm_version: str | None = None) -> List[str]:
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

    user_prompt = f'Question: "{question}"'

    rsp = client.chat.completions.create(
        model=_get_model(llm_version),
        temperature=0,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    return json.loads(rsp.choices[0].message.content)


if __name__ == "__main__":
    q = "What drugs treat fever?"
    print(extract_keywords_llm(q))
