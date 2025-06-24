import os, json
try:
    import openai
except Exception:  # pragma: no cover - openai might not be installed in tests
    openai = None

MODEL = os.getenv("OPENAI_EVAL_MODEL", "gpt-4o-mini")
SYSTEM_PROMPT = (
    "You are an impartial grader.\n"
    "Given a question, a reference answer, and a candidate answer, "
    "return ONLY a JSON object with a key 'score' whose value is "
    "a float between 0 and 1 indicating semantic equivalence "
    "(1 = perfectly same meaning, 0 = completely wrong)."
)


def gpt4_score(question: str, reference: str, candidate: str) -> float:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\nReference answer: {reference}\nCandidate answer: {candidate}"},
    ]
    if openai is None:
        return 0.0
    resp = openai.ChatCompletion.create(
        model=MODEL,
        messages=messages,
        temperature=0,
    )
    txt = resp.choices[0].message.content
    try:
        score = json.loads(txt)["score"]
        return float(score)
    except Exception:
        return 0.0
