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
from typing import Dict, List
import os, json, re, ast, openai


NODE_TYPES = [
    "Anatomy", "Biological Process", "Cellular Component", "Compound",
    "Disease", "Gene", "Molecular Function", "Pathway",
    "Pharmacologic Class", "Side Effect", "Symptom",
]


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


def _gather(retriever, token: str, k: int = 3) -> List[str]:
    """Return up-to-k candidate lines 'name=... | type=...'"""
    pairs = []
    if hasattr(retriever, "search_many"):
        pairs = retriever.search_many(token, k=k)
    elif hasattr(retriever, "search_single"):
        try:
            pairs = [retriever.search_single(token, top_k=k)]
        except Exception:
            pairs = []

    lines = []
    for _idx, node in pairs:
        if not node:
            continue
        name = node.get("name") if isinstance(node, dict) else getattr(node, "name", "")
        ntype = node.get("type") if isinstance(node, dict) else getattr(node, "type", "")
        lines.append(f"name={name} | type={ntype}")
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
         "content": ("You are a biomedical KG assistant. "
                     "Return ONLY a JSON object mapping each token to one node type.")},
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
    return _safe_json(rsp.choices[0].message.content)
