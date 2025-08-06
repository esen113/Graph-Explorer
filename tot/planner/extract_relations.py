import json, logging
from typing import Dict

def extract_relations_simple(
        question: str,
        entities: Dict[str, str],
        llm,
        temperature: float = 0.3,# 你的 LLM 调用对象
        max_retry: int = 2) -> Dict:
    """
    最小化的关系抽取函数：
      - question: 原始查询句
      - entities: {实体名: 类型名}（已做完 Entity Resolve & 过滤）
      - llm:    LLM 调用接口，须支持 llm.invoke(prompt, **kwargs) -> str
    返回:
      - {"relations": [[subj, pred, obj_or_list], ...]}  如果失败则返回 {}
    """
    # ---------- 1. 构造 Prompt ----------
    system_prompt = (
        "You are an extraction agent.\n"
        "Only use the *exact* entity names given below (case–insensitive match is OK).\n"
        "Return ONE JSON object with a key \"relations\".\n"
        "Each relation = [Subject, Predicate, ObjectOrList].\n"
        "Predicate = main verb or preposition **as it appears in the query** "
        "(use underscore to join multi‑word phrases).\n"
        "Do NOT invent extra entities. Do NOT output any text outside the JSON."
    )

    node_lines = "\n".join(f"{name}: {etype}" for name, etype in entities.items())
    user_prompt = f"Query: {question}\nNodes:\n{node_lines}"
    prompt = system_prompt + "\n\n" + user_prompt

    # ---------- 2. 调用 LLM ----------
    feedback = ""
    for attempt in range(max_retry + 1):
        resp = llm.invoke(prompt + feedback, temperature=temperature)
        try:
            data = json.loads(resp)
            if isinstance(data, dict) and "relations" in data:
                return data
        except Exception as e:
            logging.debug(f"[extract_relations_simple] JSON 解析失败: {e}")

        # 反馈让 LLM 再试（仅限 max_retry 次）
        if attempt < max_retry:
            feedback = (
                "\n\nThe output **must be only a valid JSON object** with a top‑level key "
                "\"relations\". No extra commentary."
            )

    logging.warning("[extract_relations_simple] LLM 多次未返回合法 JSON")
    return {}
