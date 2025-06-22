# -*- coding: utf-8 -*-
"""
entity_resolver.py
------------------
调用 retriever 获取候选节点摘要，再交给 GPT-3.5-turbo 判定 11 类 node-type。

公开函数
--------
resolve_entities(entity_tokens: List[str],
                 retriever,
                 question: str,
                 top_k: int = 3,
                 model: str = "gpt-3.5-turbo") -> Dict[str, str]
"""
from typing import Dict, List, Any
import json, re, ast
import logging

logger = logging.getLogger("tot.planner")


NODE_TYPES = [
    "Anatomy", "Biological Process", "Cellular Component", "Compound",
    "Disease", "Gene", "Molecular Function", "Pathway",
    "Pharmacologic Class", "Side Effect", "Symptom",
]

# 最低相似度阈值（可按需要微调）
MIN_SCORE = 0.70
# ★ 新增：高置信度直接命中的阈值
HI_SIM_THRESH = 0.80


# ---------- util ----------------------------------------------------
def _safe_json(text: str):
    """strip ```json``` wrapper & parse into Python object"""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```.*?\\n|```$", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except Exception:
        return ast.literal_eval(text)


def _gather(retriever: Any, token: str, k: int = 3) -> List[str]:
    """
    返回形如 'name=... | type=... | score=...' 的候选行，低于阈值的过滤掉。
    优先使用新接口 search_many_score/search_single_score，
    向后兼容旧接口 search_many/search_single。
    """
    pairs = []
    if hasattr(retriever, "search_many_score"):
        pairs = retriever.search_many_score(token, k=k)
    elif hasattr(retriever, "search_single_score"):
        try:
            pairs = [retriever.search_single_score(token, top_k=k)]
        except Exception:
            pairs = []
    elif hasattr(retriever, "search_many"):
        old_pairs = retriever.search_many(token, k=k)
        for nid, ntype in old_pairs:
            node = getattr(retriever, "graph", {}).get(f"{ntype}_nodes", {}).get(nid, {"id": nid, "type": ntype})
            pairs.append((None, node))
    elif hasattr(retriever, "search_single"):
        try:
            nid, ntype = retriever.search_single(token, top_k=k)
            node = getattr(retriever, "graph", {}).get(f"{ntype}_nodes", {}).get(nid, {"id": nid, "type": ntype})
            pairs = [(None, node)] if nid is not None else []
        except Exception:
            pairs = []

    lines = []
    for score, node in pairs:
        if score is None or score < MIN_SCORE or not node:
            continue
        name  = node.get("name") if isinstance(node, dict) else getattr(node, "name", "")
        if not name and isinstance(node, dict):
            name = node.get("id", "")
        ntype = node.get("type") if isinstance(node, dict) else getattr(node, "type", "")
        lines.append(f"name={name} | type={ntype} | score={score:.2f}")
    return lines


# ---------- LLM helper ----------------------------------------------
def _ask_single(token: str,
                question: str,
                retriever,
                top_k: int,
                llm,
                *,
                temperature: float = 0.0,
                model: str = "gpt-3.5-turbo") -> str:
    """
    先用检索的高置信度结果做快速裁决：
      • 取前 top_k 个候选，过滤 score ≥ HI_SIM_THRESH
      • 若过滤后仍有结果且 node-type 全一致 → 直接返回该类型
      • 否则走原有 LLM 判断流程
    """
    # ---------- 1) 检索候选 ----------
    pairs = retriever.search_many_score(token, k=top_k)

    # 只保留高分
    hi_pairs = [(s, n) for s, n in pairs if s is not None and s >= HI_SIM_THRESH]

    if hi_pairs:
        # 统计高分候选的 node-type
        types = [n.get("type") for _, n in hi_pairs if n]
        maj_type = types[0]
        if all(t == maj_type for t in types):
            return maj_type.title()

    # ---------- 2) 走原有 LLM 逻辑 ----------
    cand_lines = [
        f"name={n.get('name','')} | type={n.get('type','')} | score={s:.2f}"
        for s, n in pairs if n and s is not None and s >= MIN_SCORE
    ]

    # ★ 若 cand_lines 为空，直接忽略这个 token
    if not cand_lines:          # => 没有任何像样候选
        return "UNKNOWN"

    user_prompt = (
        f'Question: "{question}"\n'
        f'Token: "{token}"\n'
        + "\n".join(cand_lines) +
        f'\n\nReturn a JSON object mapping THIS token to ONE of: '
        f'{", ".join(NODE_TYPES)}'
    )

    sys_prompt = (
        "You are a biomedical KG assistant. "
        "Given the **question context**, decide which node-type the token belongs to. "
        "Return JSON with the token as key and one node-type as value."
    )
    prompt = sys_prompt + "\n" + user_prompt
    rsp = llm.invoke(prompt, temperature=temperature, expect_json=True)
    return _safe_json(rsp).get(token, "UNKNOWN")


# ---------- public API ---------------------------------------------
def resolve_entities(entity_tokens: List[str],
                         retriever,
                         question: str,
                         llm,
                         *,
                         temperature: float = 0.0,
                         top_k: int = 3,
                         model: str = "gpt-3.5-turbo") -> Dict[str, str]:
    """根据问题上下文判定每个实体 token 的节点类型。

    Parameters
    ----------
    entity_tokens : List[str]
        待判定的实体名称列表。
    retriever : Any
        提供 ``search_many_score`` 等检索接口的对象。
    question : str
        原始问题文本。
    top_k : int, default ``3``
        为每个实体检索的候选节点数。
    model : str, default ``"gpt-3.5-turbo"``
        调用的 OpenAI 模型名称。
    """
    if not hasattr(retriever, "search_many_score") and hasattr(question, "search_many_score"):
        raise TypeError(
            "参数顺序应为 (entity_tokens, retriever, question)。"
            " 似乎将 question 和 retriever 位置写反了。"
        )

    result = {}
    for tok in entity_tokens:
        typ = _ask_single(
            tok,
            question,
            retriever,
            top_k,
            llm,
            temperature=temperature,
            model=model,
        )
        if typ != "UNKNOWN":
            result[tok] = typ
    return result
