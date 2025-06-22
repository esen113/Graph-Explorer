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
    result = json.loads(rsp)

    # -- 兼容 "字典包数组" & 直接数组 两种格式 --
    if isinstance(result, dict):
        # 遍历字典的所有 value，取第一个 "字符串列表" 的字段
        for v in result.values():
            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                result = v
                break

    # 若最终不是 list[str]，说明 LLM 格式不符合约定，抛错方便排查
    if not (isinstance(result, list) and
            all(isinstance(x, str) for x in result)):
        raise ValueError("LLM did not return a valid keyword list")

    return result


