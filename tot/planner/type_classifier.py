# -*- coding: utf-8 -*-
"""Classifies keyword tokens into NODE_TYPE vs ENTITY"""
# --------------------------------------------------
import json
from openai import OpenAI
import os
from typing import Dict, List

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "sk-..."))

NODE_TYPES = [
    "Anatomy", "Biological Process", "Cellular Component", "Compound",
    "Disease", "Gene", "Molecular Function", "Pathway",
    "Pharmacologic Class", "Side Effect", "Symptom",
]


def _get_model(llm_version: str | None) -> str:
    """Return model name from arg or OPENAI_MODEL env."""
    if llm_version:
        return llm_version
    return os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

def classify_keywords_simple(keywords: List[str], llm_version: str | None = None) -> Dict[str, List[str]]:
    """Return {"types": [...], "entities": [...]} picked by LLM."""
    sys_prompt = "You are a biomedical KG assistant."
    user_prompt = f"""
Node-types list (gold standard, 11 items):
{NODE_TYPES}

Keywords extracted from question:
{keywords}

Task:
Return a JSON object with two arrays:
  \"types\":    all keywords that match (case-insensitive) one of the node-types.
  \"entities\": the remaining keywords (they are concrete entities).
No explanation, just JSON.
"""
    rsp = client.chat.completions.create(
        model=_get_model(llm_version),
        temperature=0,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return json.loads(rsp.choices[0].message.content)


if __name__ == "__main__":
    print(classify_keywords_simple(["Gene", "TP53", "disease", "cancer"]))
