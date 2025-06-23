# -*- coding: utf-8 -*-
"""Classifies keyword tokens into NODE_TYPE vs ENTITY"""
# --------------------------------------------------
import json
import re
from typing import Dict, List, Tuple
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

    # ---------- New validator: one-shot covers 3 error types ----------
    def _validate_v2(raw: dict, kw_orig: set[str]) -> Tuple[dict | None, str]:
        """
        返回 (result|None, feedback_msg)
        feedback_msg 同时包含 Missing / Extra / Wrong-bucket 三类信息，
        若 result 不为 None 则说明校验通过。
        """
        types   = [t.strip() for t in raw.get("types", [])]
        entities= [e.strip() for e in raw.get("entities", [])]
        types_l = {_normalize(t) for t in types}
        ents_l  = {_normalize(e) for e in entities}

        missing = kw_orig - types_l - ents_l
        extra   = (types_l | ents_l) - kw_orig
        # wrong-bucket 判定：
        # • entity 列里出现了「其实是 node-type」的词
        # • types 列里放了非 node-type（例如 illness 之类的近义词）
        wrong   = [e for e in entities if as_canonical(e)] + \
                  [t for t in types    if not as_canonical(t)]
        # 重复同时出现在两桶 → dup
        dup     = types_l & ents_l

        if not (missing or extra or wrong or dup):
            # 通过；types 统一 canonical、去重并排序，避免 diff 抖动
            types_can = sorted({as_canonical(t) or t for t in types})
            return {"types": types_can, "entities": entities}, ""

        fb = []
        if missing: fb.append(f"Missing: {sorted(missing)}")
        if extra:   fb.append(f"Extra: {sorted(extra)}")
        if wrong:   fb.append(f"Wrong-bucket: {sorted(wrong)}")
        if dup:     fb.append(f"Duplicated: {sorted(dup)}")
        return None, " | ".join(fb)

    # ----------- 主循环尝试 -----------
    base_prompt = _build_prompt(keywords, len(keywords))
    feedback_tail = ""
    last_raw = None

    for attempt in range(1, max_retry + 1):
        prompt = base_prompt + feedback_tail
        rsp = llm.invoke(prompt, temperature=temperature, expect_json=True)
        raw = json.loads(rsp)
        last_raw = raw

        result, fb_msg = _validate_v2(raw, norm_set)
        if result:
            if attempt > 1:
                logger.debug(
                    "[classify_keywords] fixed in retry #%d, fb=%s",
                    attempt, fb_msg
                )
            return result

        feedback_tail = (
            "\n\nYour last JSON is invalid.\n"
            f"Keywords: {keywords}\n"
            f"{fb_msg}\n"
            "Please output a *corrected* JSON object only. "
            "Do not add or remove keys other than 'types' / 'entities'."
        )

    # 如果多次仍失败，返回最后一次去重版本，避免流程中断
    logger.warning("[classify_keywords] fallback after max retries")
    if last_raw:
        # canonicalize + 去重 + 排序
        types_f = sorted({as_canonical(t) or t for t in last_raw.get("types", [])})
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


