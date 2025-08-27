# -*- coding: utf-8 -*-
"""
gpt4_eval.py — 仅用 GPT 语义打分（无任何兜底）

用法保持不变：
    from gpt4_eval import gpt4_score
    score = gpt4_score(question, reference, candidate)  # 0.0 ~ 1.0

环境变量：
    OPENAI_EVAL_MODEL   默认 "gpt-4o-mini"
    OPENAI_API_KEY      必须提供
"""

import os, re, json
from typing import Optional

try:
    import openai
except Exception as e:
    openai = None

MODEL = os.getenv("OPENAI_EVAL_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = (
    "You are an impartial grader.\n"
    "Given a question, a reference answer, and a candidate answer, "
    "return ONLY a JSON object like {\"score\": 0.0-1.0}.\n\n"
    "Scoring policy (lenient semantic match):\n"
    "• Grade 1.0 if the candidate conveys the SAME MEANING as the reference even if wording differs.\n"
    "• Treat lists as sets (order does not matter) and allow minor formatting differences.\n"
    "• Penalize only when meaning changes (missing/extra key facts, wrong polarity/entities/numbers, contradictions).\n"
    "• Output ONLY: {\"score\": <float in [0,1]>}"
)

def _extract_score(raw: str) -> Optional[float]:
    m = re.search(r'\{[^{}]*"score"[^{}]*\}', raw or "", re.I | re.S)
    if m:
        try:
            val = json.loads(m.group(0))["score"]
            return max(0.0, min(1.0, float(val)))
        except Exception:
            return None
    m = re.search(r'(-?\d+(?:\.\d+)?)(\s*%)?', raw or "")
    if m:
        val = float(m.group(1))
        if m.group(2):
            val /= 100.0
        return max(0.0, min(1.0, val))
    return None

def gpt4_score(
    question: str,
    reference: str,
    candidate: str,
    *,
    model: str = MODEL,
    max_retry: int = 2,
    temperature: float = 0.0,
) -> float:
    """
    返回 0~1 浮点；只用 OpenAI GPT 模型评分。
    要求：
      - pip 安装 openai 包
      - 设置 OPENAI_API_KEY
    出错：抛 RuntimeError（无兜底）。
    """
    if openai is None:
        raise RuntimeError("openai 包不可用，请先 `pip install openai` 并设置 OPENAI_API_KEY。")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Question:\n{q}\n\nReference answer:\n{ref}\n\nCandidate answer:\n{cand}"
            ).format(q=str(question or ""), ref=str(reference or ""), cand=str(candidate or ""))
        },
    ]

    last_err = None
    for _ in range(max_retry + 1):
        try:
            # 兼容旧版 SDK（按你现有用法）
            resp = openai.ChatCompletion.create(
                model=model, messages=messages, temperature=temperature
            )
            txt = resp.choices[0].message.content
            sc = _extract_score(txt)
            if sc is None:
                raise RuntimeError(f"解析评分失败：{txt[:200]}")
            return sc
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"GPT 评测调用失败：{last_err}")

