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


def _normalize(token: str) -> str:
    """Return lower-case singular form with collapsed whitespace."""
    token = token.lower()
    token = p.singular_noun(token) or token
    return re.sub(r"\s+", " ", token).strip()


# ------ canonical normalization ------
CANONICAL_NORM = {
    re.sub(r"\s+", " ", p.singular_noun(t.lower()) or t.lower()).strip(): t
    for t in NODE_TYPES
}


def as_canonical(word: str) -> str | None:
    """大小写、复数统一后，若是合法 node-type 则返回其规范写法，否则 None"""
    n = _normalize(word)
    return CANONICAL_NORM.get(n)


def _build_prompt(keywords: List[str], N: int) -> str:
    few_shot = """

Example >>
keywords: ["liver", "Anatomies", "TP53"]
assistant: {"types":["Anatomy"],"entities":["liver","TP53"]}
""".strip()

    user_prompt = f"""
Node-type list (11 canonical forms; plural / lower-case counts as SAME):
{NODE_TYPES}

**{N} keywords** extracted:
{keywords}

Task
  • Put each keyword either in "types" (if it IS or maps to one of the 11 node-types)
    or in "entities" (otherwise).
  • Arrays must be non-overlapping and cover all {N} keywords.
  • If a keyword is a simple plural/case variant or a near synonym
    (e.g. illness → Disease), convert it to the canonical node-type
    spelling and put it in "types".
Output JSON **only**, no extra commentary.

{few_shot}
""".strip()
    return "You are a biomedical KG assistant.\n" + user_prompt


def classify_keywords(keywords: List[str],
                      llm,
                      *,
                      temperature: float = 0.0,
                      max_retry: int = 5) -> Dict[str, List[str]]:
    """调 LLM 把关键词分成 {"types": [...], "entities": [...]}。

    若 len(types)+len(entities) != len(keywords)（或有重叠），会自动反馈错误
    信息给 LLM，最多重试 ``max_retry`` 次（默认 5）。
    """

    norm_set = {_normalize(k) for k in keywords}

    def _validate(raw) -> tuple[Dict[str, List[str]] | None,
                                list, list, set, set]:
        # a) 结构去重
        types_map = {}
        for t in raw.get("types", []):
            canon = as_canonical(t) or t
            types_map[_normalize(t)] = canon
        entities = [e for e in raw.get("entities", [])
                    if _normalize(e) not in types_map]

        merged = set(types_map) | {_normalize(e) for e in entities}

        # b) 语义合法性
        bad_types = [t for t in raw.get("types", [])
                     if as_canonical(t) is None]
        bad_entities = [e for e in raw.get("entities", [])
                        if as_canonical(e) is not None]

        if merged == norm_set and not bad_types and not bad_entities:
            return {"types": list(types_map.values()), "entities": entities}, \
                   [], [], set(), set()

        miss = norm_set - merged
        dup = set(types_map) & {_normalize(e) for e in entities}
        return None, bad_types, bad_entities, miss, dup

    # ----------- 主循环尝试 -----------
    base_prompt = _build_prompt(keywords, len(keywords))
    feedback_tail = ""
    last_raw = None

    for attempt in range(1, max_retry + 1):
        prompt = base_prompt + feedback_tail
        rsp = llm.invoke(prompt, temperature=temperature, expect_json=True)
        raw = json.loads(rsp)
        last_raw = raw

        result, bad_t, bad_e, miss, dup = _validate(raw)
        if result:
            if attempt > 1:
                logger.debug(f"[classify_keywords] fixed in retry #{attempt}")
            return result

        parts = []
        if miss or dup:
            parts.append(f"Missing keywords: {list(miss)}")
            parts.append(f"Duplicated keywords: {list(dup)}")
        if bad_t:
            parts.append(f"❌ Invalid types (not canonical): {bad_t}")
        if bad_e:
            parts.append(f"❌ entities must NOT contain node-types: {bad_e}")

        feedback_tail = "\n\nYour last JSON is invalid.\n" + \
                        "\n".join(parts) + \
                        "\nPlease output a *corrected* JSON object only."

    # 如果多次仍失败，返回最后一次去重版本，避免流程中断
    logger.warning("[classify_keywords] fallback after max retries")
    if last_raw:
        types_f = list(dict.fromkeys(last_raw.get("types", [])))
        # canonicalize deduplicated types
        types_f = [as_canonical(t) or t for t in types_f]
        norm_types = {_normalize(t) for t in types_f}
        seen = set()
        entities_f = []
        for e in last_raw.get("entities", []):
            n = _normalize(e)
            if n in norm_types or n in seen:
                continue
            seen.add(n)
            entities_f.append(e)
        return {"types": types_f, "entities": entities_f}
    return {"types": [], "entities": keywords}


