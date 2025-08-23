# -*- coding: utf-8 -*-
"""Extracts raw keywords from HL question via LLM"""
# ------------------------------------------------
import json
import ast
from typing import List, Optional
import logging

logger = logging.getLogger("tot.planner")

def extract_keywords(
    question: str,
    llm,
    *,
    graph_cfg=None,
    few_shots: Optional[str] = None,
    temperature: float = 0.0,
    max_retry: int = 3,
) -> List[str]:
    """Return raw keyword list (no type/entity judgment)."""
    # 组装数据集类型提示（动态）
    _real = list(getattr(graph_cfg, "NODE_TYPES", [])) if graph_cfg else []
    _feat = list(getattr(graph_cfg, "FEATURE_NODE_TYPES", [])) if graph_cfg else []
    _types = sorted({str(x) for x in (_real + _feat)})
    types_hint = ", ".join(_types) if _types else "your dataset's node types"

    sys_prompt = f"""
You are a keyword extractor for a graph dataset.
Your job is to extract ONLY noun phrases that correspond to the dataset's node types
({types_hint}). Ignore verbs, stop-words, generic words, or anything
that is not a concrete concept in this graph.

Rules:
1. Return unique *singular* forms (no plurals, no duplicates).
2. Do NOT include the same word in different inflections.
3. The array MUST contain at least 2 items; if unsure, make a best guess.
4. Output MUST be a pure JSON array of strings, nothing else.
Output formatting is STRICT and MUST be followed:
• The **top-level** MUST be a JSON **array**.
• NEVER return a JSON object/dictionary — no top-level braces `{{}}`. The following is **INVALID**: {{"items": "..."}}.
• NEVER use a colon `:` to assign values. Commas **`,`** separate array elements. Colons may appear **only inside quotes** as part of a title/seed string.
• Do not add explanations, comments, or extra text before/after the array.
""".strip()

    feedback_tail = ""
    last_err = ""

    for attempt in range(1, max_retry + 1):
        # few-shots（可选）：从参数或 graph_cfg 读取
        shots = few_shots
        if shots is None and graph_cfg is not None:
            shots = getattr(graph_cfg, "KEYWORD_FEWSHOTS", "")
        prompt = sys_prompt
        if shots:
            prompt += "\n\n" + str(shots).strip()
        prompt += feedback_tail + f'\n\nQuestion: "{question}"'
        # 这里仍然 expect_json=True，但显式关闭“必须是 JSON 对象”的强制，让模型可以直接返回 JSON 数组
        rsp = llm.invoke(
            prompt, temperature=temperature, expect_json=True, json_object=False
        )
        # 兼容 llm 直接返回 Python 对象的情况
        try:
            if isinstance(rsp, (list, dict)):
                result = rsp
            else:
                result = json.loads(rsp)
        except Exception as e:
            # 尝试 Python 字面量（如 "['a','b']"）
            try:
                result = ast.literal_eval(rsp)
            except Exception as e2:
                last_err = f"JSON parse error: {e}; literal_eval error: {e2}"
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
            "Please reply with **ONLY** a JSON array of singular keywords."
        )

    raise ValueError(
        f"LLM did not return a valid keyword list after {max_retry} tries. "
        f"Last error: {last_err}"
    )


