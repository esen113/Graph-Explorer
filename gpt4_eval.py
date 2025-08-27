# -*- coding: utf-8 -*-
"""
gpt4_eval.py — 仅用 GPT 语义打分（OpenAI Python >=1,<2；无兜底）
"""
import os, re, json
from typing import Optional
from openai import OpenAI

MODEL = os.getenv("OPENAI_EVAL_MODEL", "gpt-4o-mini")

_SYSTEM = (
    "You are an impartial grader.\n"
    "Given a question, a reference answer, and a candidate answer, "
    "return ONLY a JSON object like {\"score\": 0.0-1.0}.\n\n"
    "Scoring policy (lenient semantic match):\n"
    "• Grade 1.0 if the candidate conveys the SAME MEANING as the reference.\n"
    "• Treat lists as sets; ignore minor formatting.\n"
    "• Penalize only meaning changes (missing/extra key facts, wrong polarity/entities/numbers, contradictions).\n"
    "• Output ONLY: {\"score\": <float in [0,1]>}"
)

def _extract_score(raw: str) -> Optional[float]:
    m = re.search(r'\{[^{}]*"score"[^{}]*\}', raw or "", re.I | re.S)
    if m:
        try:
            v = float(json.loads(m.group(0))["score"])
            return max(0.0, min(1.0, v))
        except Exception:
            return None
    m = re.search(r'(-?\d+(?:\.\d+)?)(\s*%)?', raw or "")
    if m:
        v = float(m.group(1))
        if m.group(2): v /= 100.0
        return max(0.0, min(1.0, v))
    return None

def gpt4_score(question: str, reference: str, candidate: str,
               *, model: str = MODEL, max_retry: int = 2, temperature: float = 0.0) -> float:
    """
    返回 0~1 浮点。仅用 OpenAI GPT 评分，失败直接抛异常（无兜底）。
    需要环境变量 OPENAI_API_KEY。
    """
    client = OpenAI()
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"Question:\n{question}\n\nReference answer:\n{reference}\n\nCandidate answer:\n{candidate}"},
    ]
    err = None
    for _ in range(max_retry + 1):
        try:
            resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature)
            txt = resp.choices[0].message.content
            score = _extract_score(txt)
            if score is None:
                raise RuntimeError(f"评分解析失败: {txt[:200]}")
            return score
        except Exception as e:
            err = e
            continue
    raise RuntimeError(f"GPT 评测调用失败: {err}")


