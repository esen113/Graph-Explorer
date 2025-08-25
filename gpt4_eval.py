# -*- coding: utf-8 -*-
"""
gpt4_eval.py — 宽松语义打分（语言差不多就算对）

用法保持不变：
    from gpt4_eval import gpt4_score
    score = gpt4_score(question, reference, candidate)  # 0.0 ~ 1.0

环境变量：
    OPENAI_EVAL_MODEL   默认 "gpt-4o-mini"
    GPT4_EVAL_TOL_PCT   数值容差百分比（默认 5）
"""

import os, re, json, math
from typing import Optional, List, Tuple

try:
    import openai
except Exception:
    openai = None


MODEL = os.getenv("OPENAI_EVAL_MODEL", "gpt-4o-mini")
TOL_PCT = float(os.getenv("GPT4_EVAL_TOL_PCT", "5"))  # 数值±百分比容差
SYSTEM_PROMPT = (
    "You are an impartial grader.\n"
    "Given a question, a reference answer, and a candidate answer, "
    "return ONLY a JSON object like {\"score\": 0.0-1.0}.\n\n"
    "Scoring policy (lenient semantic match):\n"
    "• Grade 1.0 if the candidate conveys the SAME MEANING as the reference even if wording differs "
    "(synonyms, paraphrases, order differences, punctuation, politeness/fillers, function words).\n"
    "• Treat lists as sets (order does not matter) and allow minor formatting differences.\n"
    "• Accept minor numeric deviations within ~{tol}% (rounding, unit formatting) as equivalent.\n"
    "• Penalize only when meaning changes (missing/extra key facts, wrong polarity, wrong entities, "
    "wrong numbers beyond tolerance, contradictions).\n"
    "• Output ONLY: {\"score\": <float in [0,1]>}"
).format(tol=int(TOL_PCT))


# ---------- 轻量文本处理 ----------
_WS = re.compile(r"\s+")
def _norm(t: str) -> str:
    return _WS.sub(" ", (t or "").strip().lower())

def _tokenize_sets(t: str) -> List[str]:
    # 尝试把“列表型”答案按常见分隔符切成项，供集合相似度/Jaccard
    if not t:
        return []
    s = t
    # 常见分隔符：中文/英文逗号、分号、顿号、and、or
    s = re.sub(r"\s+(and|or|以及|和|或)\s+", ",", s, flags=re.I)
    parts = re.split(r"[，,;；、]\s*", s.strip())
    parts = [p.strip().lower() for p in parts if p.strip()]
    return parts

def _extract_numbers(t: str) -> List[float]:
    # 简单抽取文中的数字（包含小数），不处理单位换算
    out = []
    for m in re.finditer(r"-?\d+(?:\.\d+)?", t or ""):
        try:
            out.append(float(m.group(0)))
        except Exception:
            pass
    return out

def _binary_yes_no_equiv(a: str, b: str) -> bool:
    YES = {"yes","true","y","是","对","正确","没错","是的","对的"}
    NO  = {"no","false","n","否","不对","错误","不是","不正确"}
    sa, sb = _norm(a), _norm(b)
    return (sa in YES and sb in YES) or (sa in NO and sb in NO)

# ---------- 传统相似度（后备与融合） ----------
def rouge_l_f1(reference: str, candidate: str) -> float:
    ref = (reference or "").split()
    cand = (candidate or "").split()
    n, m = len(ref), len(cand)
    if n == 0 or m == 0:
        return 0.0
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n-1, -1, -1):
        for j in range(m-1, -1, -1):
            dp[i][j] = dp[i+1][j+1] + 1 if ref[i]==cand[j] else max(dp[i+1][j], dp[i][j+1])
    lcs = dp[0][0]
    prec = lcs / m
    rec  = lcs / n
    return 0.0 if (prec+rec)==0 else 2*prec*rec/(prec+rec)

def jaccard_setish(a: str, b: str) -> float:
    A, B = set(_tokenize_sets(a)), set(_tokenize_sets(b))
    if not A or not B:
        return 0.0
    inter = len(A & B)
    union = len(A | B)
    return inter / union if union else 0.0

def numeric_close(a: str, b: str, tol_pct: float = TOL_PCT) -> bool:
    xs, ys = _extract_numbers(a), _extract_numbers(b)
    if not xs or not ys:
        return False
    # 尝试一一匹配（长度不同就放弃宽松数值判断）
    if len(xs) != len(ys):
        return False
    tol = tol_pct / 100.0
    for u, v in zip(xs, ys):
        base = max(1.0, abs(u))
        if abs(u - v) > tol * base:
            return False
    return True

# ---------- GPT 结果抽取 ----------
def _extract_score(raw: str) -> Optional[float]:
    m = re.search(r'\{[^{}]*"score"[^{}]*\}', raw or "", re.I | re.S)
    if m:
        try:
            val = json.loads(m.group(0))["score"]
            return max(0.0, min(1.0, float(val)))
        except Exception:
            pass
    m = re.search(r'(-?\d+(?:\.\d+)?)(\s*%)?', raw or "")
    if m:
        val = float(m.group(1))
        if m.group(2):
            val /= 100.0
        return max(0.0, min(1.0, val))
    return None

# ---------- 主入口：宽松版 GPT 评分 ----------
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
    返回 0~1 浮点。语义近似（语言差不多）会给高分。
    无 openai 包或请求失败时，会回退到传统相似度的融合。
    """
    # 先做一些 cheap 的“宽松同义”捷径：
    if _binary_yes_no_equiv(reference, candidate):
        return 1.0
    if numeric_close(reference, candidate, TOL_PCT):
        return 1.0
    if _norm(reference) == _norm(candidate):
        return 1.0

    # 无 openai 时的后备
    if openai is None:
        # 融合：max(ROUGE-L, Jaccard-setish)，再视情况抬一手
        r = rouge_l_f1(reference or "", candidate or "")
        j = jaccard_setish(reference or "", candidate or "")
        return max(r, j)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Question:\n{q}\n\nReference answer:\n{ref}\n\nCandidate answer:\n{cand}"
            ).format(q=str(question or ""), ref=str(reference or ""), cand=str(candidate or ""))
        },
    ]
    last_txt = ""
    for _ in range(max_retry + 1):
        try:
            # 兼容旧版 SDK
            resp = openai.ChatCompletion.create(
                model=model, messages=messages, temperature=temperature
            )
            last_txt = resp.choices[0].message.content
            sc = _extract_score(last_txt)
            if sc is not None:
                return sc
        except Exception:
            continue

    # GPT 完全失败：退回传统相似度
    r = rouge_l_f1(reference or "", candidate or "")
    j = jaccard_setish(reference or "", candidate or "")
    return max(r, j)


# 便于单测 / 统计
def evaluate(question: str, reference: str, candidate: str) -> dict:
    return {
        "gpt4": gpt4_score(question, reference, candidate),
        "rouge_l": rouge_l_f1(reference, candidate),
        "jaccard_set": jaccard_setish(reference, candidate),
    }


if __name__ == "__main__":
    q = "Who wrote the novel '1984'?"
    ref = "George Orwell"
    cand = "It was written by George Orwell."
    print(evaluate(q, ref, cand))
