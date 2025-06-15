# -*- coding: utf-8 -*-
"""
entity_resolver.py
------------------
调用 retriever 获取候选节点摘要，再交给 GPT-3.5-turbo 判定 11 类 node-type。

公开函数
--------
resolve_entities_llm(entity_tokens: List[str],
                     retriever,
                     top_k: int = 3,
                     model: str = "gpt-3.5-turbo") -> Dict[str, str]
"""
from typing import Dict, List, Any
import os, json, re, ast, openai


NODE_TYPES = [
    "Anatomy", "Biological Process", "Cellular Component", "Compound",
    "Disease", "Gene", "Molecular Function", "Pathway",
    "Pharmacologic Class", "Side Effect", "Symptom",
]

# 最低相似度阈值（可按需要微调）
MIN_SCORE = 0.30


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
        ntype = node.get("type") if isinstance(node, dict) else getattr(node, "type", "")
        lines.append(f"name={name} | type={ntype} | score={score:.2f}")
    return lines


# ---------- public API ---------------------------------------------
def resolve_entities_llm(entity_tokens: List[str],
                         retriever,
                         top_k: int = 3,
                         model: str = "gpt-3.5-turbo") -> Dict[str, str]:
    """
    让 LLM 在候选中为每个 token 选择 11 种 node-type 之一。
    返回 {'Paresis': 'Symptom', ...}
    """
    # 1) collect candidate summaries
    prompt_lines: List[str] = []
    for tok in entity_tokens:
        prompt_lines.append(f'Token: "{tok}"')
        cands = _gather(retriever, tok, k=top_k)
        prompt_lines += [f"  {i+1}. {c}" for i, c in enumerate(cands)] or ["  (no candidates)"]

    # 2) build prompt
    messages = [
        {"role": "system",
         "content": (
             "You are a biomedical KG assistant.\n"
             "\u26a0\ufe0f  DO NOT alter, split, or create new keys.\n"
             "\u26a0\ufe0f  Each key MUST be identical to the quoted token.\n"
             "Return ONLY a JSON object mapping each token to *one* node type. "
             "If no candidate is relevant, map it to \"UNKNOWN\"."
         )},
        {"role": "user",
         "content": ("Node-type list: " + ", ".join(NODE_TYPES)
                     + "\n\nBelow are candidate nodes:\n\n"
                     + "\n".join(prompt_lines))}
    ]

    # 3) call OpenAI
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))

    rsp = client.chat.completions.create(
          model=model,
          messages=messages,
          temperature=0,
          response_format={"type": "json_object"}  # 强制输出 JSON
    )
    raw = _safe_json(rsp.choices[0].message.content)
    # 过滤 & 对齐：只保留原 token
    return {tok: raw.get(tok, "UNKNOWN")
            for tok in entity_tokens
            if raw.get(tok, "UNKNOWN") != "UNKNOWN"}
