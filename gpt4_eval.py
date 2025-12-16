# -*- coding: utf-8 -*-
"""
gpt4_eval.py — 使用 OpenAI Python SDK 1.x 的语义评分工具

用法：
    from gpt4_eval import gpt4_score
    sc = gpt4_score(question, reference, candidate)  # 0.0 ~ 1.0

环境变量：
    OPENAI_API_KEY       必须提供
    OPENAI_EVAL_MODEL    可选，默认 "gpt-4o-mini"
"""
import os
import re
import json
from typing import Any, Optional

try:
    from openai import OpenAI  # 1.x 客户端
except Exception as e:
    OpenAI = None  # 允许导入失败；调用时抛异常


MODEL = os.getenv("OPENAI_EVAL_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = (
    "You are an impartial grader.\n"
    "Given a question, a reference answer, and a candidate answer, "
    "return ONLY a JSON object like {\"score\": 0.0-1.0}.\n\n"
    "Scoring policy (lenient semantic match):\n"
    "• If answers contain multiple items (comma/newline separated or a JSON array), treat them as SETS: order and duplicates do not matter.\n"
    "• For multi-item answers, score using set-F1:\n"
    "  precision = |pred ∩ ref| / |pred|, recall = |pred ∩ ref| / |ref|, score = 2PR/(P+R).\n"
    "  If both sets are empty, score = 1.0.\n"
    "• Treat aliases/translations/different-language names for the SAME entity as a match (e.g., \"Hochchinesisch\" ≈ \"Standard Chinese\").\n"
    "• Grade 1.0 if the candidate conveys the SAME MEANING as the reference even if wording differs.\n"
    "• Penalize only when meaning changes (missing/extra key facts, wrong polarity/entities/numbers, contradictions).\n"
    "• Output ONLY: {\"score\": <float in [0,1]>}"
)

def _stringify_answer(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        items = []
        for x in value:
            if x is None:
                continue
            s = str(x).strip()
            if s:
                items.append(s)
        return json.dumps(items, ensure_ascii=False)
    return str(value)


def _extract_score(raw: str) -> Optional[float]:
    """从模型回复中提取 {"score": x} 或裸数字/百分比。"""
    if not raw:
        return None
    # JSON 块
    m = re.search(r'\{[^{}]*"score"[^{}]*\}', raw, re.I | re.S)
    if m:
        try:
            val = json.loads(m.group(0))["score"]
            return max(0.0, min(1.0, float(val)))
        except Exception:
            pass
    # 裸数字或百分比
    m = re.search(r'(-?\d+(?:\.\d+)?)(\s*%)?', raw)
    if m:
        val = float(m.group(1))
        if m.group(2):
            val /= 100.0
        return max(0.0, min(1.0, val))
    return None


def gpt4_score(
    question: str,
    reference: Any,
    candidate: Any,
    *,
    model: str = MODEL,
    max_retry: int = 2,
    temperature: float = 0.0,
) -> float:
    """
    用 OpenAI 1.x 客户端打分。成功返回 [0,1] 浮点；失败抛 RuntimeError。
    """
    if OpenAI is None:
        raise RuntimeError("OpenAI SDK 未安装或非 1.x 版本；请 `pip install -U openai>=1,<2`。")

    client = OpenAI()  # 读取 OPENAI_API_KEY 环境变量
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Question:\n{q}\n\nReference answer:\n{ref}\n\nCandidate answer:\n{cand}"
            ).format(
                q=str(question or ""),
                ref=_stringify_answer(reference),
                cand=_stringify_answer(candidate),
            )
        },
    ]

    last_err = None
    for _ in range(max_retry + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
            txt = resp.choices[0].message.content or ""
            sc = _extract_score(txt)
            if sc is None:
                raise RuntimeError(f"解析评分失败：{txt[:200]}")
            return float(sc)
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"GPT 评测调用失败：{last_err}")
