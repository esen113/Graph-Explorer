# -*- coding: utf-8 -*-
"""
entity_resolver.py
------------------
调用 retriever 获取候选节点摘要，判定 11 类 node-type。

公开函数
--------
resolve_entities(entity_tokens: List[str],
                 retriever,
                 question: str,
                 top_k: int = 3) -> Dict[str, List[str]]
"""
import json, re, ast
from typing import Dict, List, Any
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


def _gather(retriever: Any, token: str, k: int = 3) -> List[tuple[float, Any]]:
    """
    返回 ``(score, node)`` 形式的候选列表，过滤掉低于阈值的项。
    优先使用新接口 ``search_many_score``/``search_single_score``，
    向后兼容旧接口 ``search_many``/``search_single``。
    """
    TIE_TOL = 0.03       # ≤3 % 分差算并列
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

    cand = [(s, n) for s, n in pairs if s and s >= MIN_SCORE and n]
    # 按节点名称分组，保留分差≤TIE_TOL
    by_name = {}
    for s, n in cand:
        by_name.setdefault(n["name"].lower(), []).append((s, n))

    filtered = []
    for lst in by_name.values():
        top = max(lst, key=lambda x: x[0])[0]
        filtered.extend([(s, n) for s, n in lst if top - s <= TIE_TOL])
    return filtered


# ---------- helper ----------------------------------------------
def _ask_single(token: str,
                question: str,
                retriever,
                top_k: int) -> List[str]:
    """Return candidate node types based solely on retrieval results."""
    # ---------- 1) 检索候选 ----------
    pairs = _gather(retriever, token, k=top_k)
    # 高置信度早裁决
    hi_pairs = [(s, n) for s, n in pairs if s and s >= HI_SIM_THRESH]
    if hi_pairs:
        hi_types = [n["type"] for _, n in hi_pairs]
        # 去重保持原顺序
        uniq = list(dict.fromkeys(hi_types))
        return uniq

    # 若没有高置信度候选，直接返回所有候选类型（去重保持顺序）
    return list(dict.fromkeys(n["type"] for _, n in pairs))


# ---------- public API ---------------------------------------------
def resolve_entities(entity_tokens: List[str],
                         retriever,
                         question: str,
                         *,
                         top_k: int = 3) -> Dict[str, List[str]]:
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
    """
    if not hasattr(retriever, "search_many_score") and hasattr(question, "search_many_score"):
        raise TypeError(
            "参数顺序应为 (entity_tokens, retriever, question)。"
            " 似乎将 question 和 retriever 位置写反了。"
        )

    result = {}
    for tok in entity_tokens:
        typs = _ask_single(
            tok,
            question,
            retriever,
            top_k,
        )
        if typs:
            result[tok] = typs
    return result
