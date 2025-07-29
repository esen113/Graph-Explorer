import os, re, json, math
from typing import Optional

try:
    import openai
except ImportError:
    openai = None

DEFAULT_MODEL = os.getenv("OPENAI_EVAL_MODEL", "gpt-4o-mini")
SYSTEM_PROMPT = (
    "You are an impartial grader.\n"
    "Given a question, a reference answer, and a candidate answer, "
    "respond ONLY with a JSON object like {\"score\": 0.83} where "
    "\"score\" is a float in [0,1] indicating semantic equivalence "
    "(1 = perfectly same meaning, 0 = completely wrong)."
)


def _norm(t: str) -> str:
    """大小写 + 多空格归一，用于 fallback Exact-Match。"""
    return re.sub(r"\s+", " ", t.strip().lower())


def rouge_l_f1(reference: str, candidate: str) -> float:
    """简单 Rouge-L F1（token级），对非常规输入做健壮性处理。"""
    # -- 将非字符串或 None 的输入统一转换为字符串 --
    if reference is None:
        reference = ""
    if candidate is None:
        candidate = ""
    if isinstance(reference, list):
        reference = " ".join(str(x) for x in reference)
    elif not isinstance(reference, str):
        reference = str(reference)
    if isinstance(candidate, list):
        candidate = " ".join(str(x) for x in candidate)
    elif not isinstance(candidate, str):
        candidate = str(candidate)

    # -- 拆分为 token 序列 --
    ref_tokens = reference.split()
    cand_tokens = candidate.split()
    n, m = len(ref_tokens), len(cand_tokens)
    if n == 0 or m == 0:
        return 0.0

    # -- 计算 LCS 长度 --
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if ref_tokens[i] == cand_tokens[j]:
                dp[i][j] = dp[i + 1][j + 1] + 1
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    lcs = dp[0][0]
    if lcs == 0:
        return 0.0

    # -- 根据 LCS 长度计算 Rouge-L F1 --
    prec = lcs / m
    rec = lcs / n
    return 2 * prec * rec / (prec + rec)


def _extract_score(raw: str) -> Optional[float]:
    """从 GPT-4 回复中提取分数"""
    m = re.search(r'\{[^{}]*"score"[^{}]*\}', raw, re.I | re.S)
    if m:
        try:
            return float(json.loads(m.group(0))["score"])
        except Exception:
            pass
    m = re.search(r'(-?\d+(?:\.\d+)?)(\s*%)?', raw)
    if m:
        val = float(m.group(1))
        if m.group(2):
            val /= 100.0
        return max(0.0, min(1.0, val))
    return None


def gpt4_semantic_score(
    question: str,
    reference: str,
    candidate: str,
    *,
    model: str = DEFAULT_MODEL,
    max_retry: int = 2,
    temperature: float = 0.0,
) -> float:
    """GPT-4 语义评分，返回 0~1 浮点；解析失败会 fallback 到 EM / Rouge-L。"""
    if openai is None:
        return 1.0 if _norm(reference) == _norm(candidate) else rouge_l_f1(reference, candidate)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Question:\n{question}\n\nReference answer:\n{reference}\n\nCandidate answer:\n{candidate}",
        },
    ]
    reply_txt = ""
    for _ in range(max_retry + 1):
        try:
            resp = openai.ChatCompletion.create(model=model, messages=messages, temperature=temperature)
            reply_txt = resp.choices[0].message.content
            score = _extract_score(reply_txt)
            if score is not None:
                return score
        except Exception:
            continue

    return 1.0 if _norm(reference) == _norm(candidate) else rouge_l_f1(reference, candidate)


def evaluate(question: str, reference: str, candidate: str) -> dict:
    rouge = rouge_l_f1(reference, candidate)
    gpt4 = gpt4_semantic_score(question, reference, candidate)
    return {"gpt4": gpt4, "rouge_l": rouge}


if __name__ == "__main__":
    q = "Who wrote the novel '1984'?"
    ref = "George Orwell"
    cand = "It was written by George Orwell."
    scores = evaluate(q, ref, cand)
    print(scores)
