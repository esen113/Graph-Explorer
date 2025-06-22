# -*- coding: utf-8 -*-
"""Classifies keyword tokens into NODE_TYPE vs ENTITY"""
# --------------------------------------------------
import json
import re
from typing import Dict, List
import logging

logger = logging.getLogger("tot.planner")

import inflect
p = inflect.engine()

NODE_TYPES = [
    "Anatomy", "Biological Process", "Cellular Component", "Compound",
    "Disease", "Gene", "Molecular Function", "Pathway",
    "Pharmacologic Class", "Side Effect", "Symptom",
]


def _call_llm(keywords: List[str], llm, *, temperature: float = 0.0) -> Dict[str, List[str]]:
    """Return the raw classification result from the LLM."""
    N = len(keywords)

    # few-shot example to show desired output
    few_shot = """

Example >>
keywords: ["liver", "Anatomies", "TP53"]
assistant: {"types":["Anatomy"],"entities":["liver","TP53"]}
""".strip()

    sys_prompt = "You are a biomedical KG assistant."
    user_prompt = f"""
Node-type list (11 canonical forms; plural / lower-case counts as SAME):
{NODE_TYPES}

**{N} keywords** extracted:
{keywords}

Task
  • Put each keyword either in "types" (if it IS one of the 11 node-types)
    or in "entities" (otherwise).
  • The two arrays must be non-overlapping **and cover all {N} keywords**:
        len(types) + len(entities) == {N}
  • A keyword may go to "types" _only if it _exactly_ matches one of the
   11 canonical names (after lower-casing & singularizing).  Otherwise,
   even if semantically related, put it into "entities


Output JSON **only**, no extra commentary.

{few_shot}
""".strip()
    prompt = sys_prompt + "\n" + user_prompt
    rsp = llm.invoke(prompt, temperature=temperature, expect_json=True)
    return json.loads(rsp)


def _normalize(token: str) -> str:
    """Return lower-case singular form with collapsed whitespace."""
    token = token.lower()
    token = p.singular_noun(token) or token
    return re.sub(r"\s+", " ", token).strip()


def classify_keywords(keywords: List[str],
                      llm,
                      *,
                      temperature: float = 0.0,
                      max_retry: int = 3) -> Dict[str, List[str]]:
    """调 LLM 把关键词分成 {"types": [...], "entities": [...]}。

    若 len(types)+len(entities) != len(keywords)（或有重叠），会自动反馈错误
    信息给 LLM，最多重试 ``max_retry`` 次。
    """

    norm_set = {_normalize(k) for k in keywords}

    def _validate(raw) -> Dict[str, List[str]] | None:
        # 去重、去交集
        types = {_normalize(t): t for t in raw.get("types", [])}
        entities = []
        for e in raw.get("entities", []):
            if _normalize(e) not in types:
                entities.append(e)

        merged = set(types.keys()) | {_normalize(e) for e in entities}
        if merged == norm_set:
            return {"types": list(types.values()), "entities": entities}
        return None

    # ----------- 主循环尝试 -----------
    feedback = None
    for attempt in range(1, max_retry + 1):
        # 第 1 次用原 prompt，后续把 feedback 拼到末尾
        raw = (_call_llm(keywords, llm, temperature=temperature)
               if feedback is None
               else json.loads(llm.invoke(feedback, expect_json=True)))

        result = _validate(raw)
        if result:
            if attempt > 1:
                logger.debug(f"[classify_keywords] fixed in retry #{attempt}")
            return result

        miss = norm_set - (set(map(_normalize, raw.get("types", []))) |
                           set(map(_normalize, raw.get("entities", []))))
        dup = set(map(_normalize, raw.get("types", []))) & \
              set(map(_normalize, raw.get("entities", [])))

        feedback = (
            "Your last JSON is invalid because "
            f"len(types)+len(entities) != {len(keywords)} "
            "or the two arrays overlap.\n\n"
            f"Missing keywords: {list(miss)}\n"
            f"Duplicated keywords: {list(dup)}\n\n"
            "Please output a *corrected* JSON object only."
        )

    # 如果多次仍失败，返回最后一次去重版本，避免流程中断
    logger.warning("[classify_keywords] fallback after max retries")
    return _validate(raw) or {"types": [], "entities": keywords}


