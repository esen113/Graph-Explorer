# -*- coding: utf-8 -*-
"""
entity_resolver.py
------------------
调用 retriever 获取候选节点摘要，判定 11 类 node-type。

在保持原有返回 ``Dict[token, List[type]]`` 的同时，额外提供按类型分组的
候选真实 ID，访问方式为 ``result.by_type[token][type]``。
"""

import json, re, ast
from typing import Dict, List, Any, Tuple
import logging

logger = logging.getLogger("tot.planner")

# 最低相似度阈值；保持与原判型逻辑一致
MIN_SCORE = 0.70
# 高置信度直接命中的阈值
HI_SIM_THRESH = 0.80


class EntitiesResolution(dict):
    """Dict[token, List[type]] with an extra read-only ``by_type`` attribute."""

    __slots__ = ("by_type",)

    def __init__(self, base: Dict[str, List[str]]):
        super().__init__(base)
        self.by_type: Dict[str, Dict[str, List[Dict[str, float]]]] = {}


# ---------- util ----------------------------------------------------
def _safe_json(text: str):
    """strip ```json``` wrapper & parse into Python object"""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```.*?\n|```$", "", text, flags=re.S).strip()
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
            node = getattr(retriever, "graph", {}).get(f"{ntype}_nodes", {}).get(
                nid, {"id": nid, "type": ntype}
            )
            pairs.append((None, node))
    elif hasattr(retriever, "search_single"):
        try:
            nid, ntype = retriever.search_single(token, top_k=k)
            node = getattr(retriever, "graph", {}).get(f"{ntype}_nodes", {}).get(
                nid, {"id": nid, "type": ntype}
            )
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


def _collect_ids_by_type(
    retriever: Any, token: str, *, top_k: int = 3
) -> List[Tuple[float, Dict[str, Any]]]:
    """
    返回 ``(score, node)`` 列表，尽量走带分数的接口；仅用于收集 id，不改变原有类型逻辑。
    node 至少包含 ``{"id": ..., "type": ...}``。
    """
    pairs: List[Tuple[float, Dict[str, Any]]] = []
    if hasattr(retriever, "search_many_score"):
        pairs = retriever.search_many_score(token, k=max(top_k, 5))
    elif hasattr(retriever, "search_single_score"):
        try:
            p = retriever.search_single_score(token, top_k=max(top_k, 5))
            pairs = [p] if p and p[1] else []
        except Exception:
            pairs = []
    elif hasattr(retriever, "search_many"):
        for nid, ntype in retriever.search_many(token, k=max(top_k, 5)):
            node = getattr(retriever, "graph", {}).get(f"{ntype}_nodes", {}).get(
                nid, {"id": nid, "type": ntype}
            )
            pairs.append((1.0, node))  # 无分数接口时给个哑分数
    elif hasattr(retriever, "search_single"):
        try:
            nid, ntype = retriever.search_single(token, top_k=max(top_k, 5))
            if nid is not None:
                node = getattr(retriever, "graph", {}).get(f"{ntype}_nodes", {}).get(
                    nid, {"id": nid, "type": ntype}
                )
                pairs = [(1.0, node)]
        except Exception:
            pairs = []
    return [(float(s) if s is not None else 1.0, n) for s, n in pairs if n]


# ---------- helper ----------------------------------------------
def _ask_single(token: str, question: str, retriever, top_k: int) -> List[str]:
    """Return candidate node types based solely on retrieval results."""
    pairs = _gather(retriever, token, k=top_k)
    hi_pairs = [(s, n) for s, n in pairs if s and s >= HI_SIM_THRESH]
    if hi_pairs:
        hi_types = [n["type"] for _, n in hi_pairs]
        uniq = list(dict.fromkeys(hi_types))
        return uniq
    return list(dict.fromkeys(n["type"] for _, n in pairs))


# ---------- public API ---------------------------------------------
def resolve_entities(
    entity_tokens: List[str],
    retriever,
    question: str,
    *,
    top_k: int = 3,
) -> Dict[str, List[str]]:
    """根据问题上下文判定每个实体 token 的节点类型。

    返回值本身是 ``Dict[token, List[type]]``，并在 ``.by_type`` 属性中额外提供
    ``Dict[token, Dict[type, List[{id, score}]]]``。
    """
    if not hasattr(retriever, "search_many_score") and hasattr(question, "search_many_score"):
        raise TypeError(
            "参数顺序应为 (entity_tokens, retriever, question)。 似乎将 question 和 retriever 位置写反了。"
        )

    # ======== 原有类型判定逻辑 ========================================
    base: Dict[str, List[str]] = {}
    for tok in entity_tokens:
        typs = _ask_single(
            tok,
            question,
            retriever,
            top_k,
        )
        if typs:
            base[tok] = typs

    # ======== 额外收集按类型的真实 ID ================================
    out = EntitiesResolution(base)

    for tok, types in base.items():
        try:
            pairs = _collect_ids_by_type(retriever, tok, top_k=top_k)
        except Exception as e:
            logger.warning("[entity_resolver] collect ids failed for %r: %s", tok, e)
            continue

        grouped: Dict[str, List[Dict[str, float]]] = {t: [] for t in types}
        for score, node in pairs:
            tp = node.get("type")
            nid = node.get("id")
            if not tp or not nid or tp not in grouped:
                continue
            if score is not None and score < MIN_SCORE:
                continue
            grouped[tp].append({"id": str(nid), "score": float(score or 1.0)})

        for t in grouped:
            grouped[t].sort(key=lambda x: x["score"], reverse=True)
            grouped[t] = grouped[t][:top_k]

        out.by_type[tok] = grouped

    return out

