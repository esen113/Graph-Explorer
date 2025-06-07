# -*- coding: utf-8 -*-
"""Classifies keyword tokens into NODE_TYPE vs ENTITY"""
# --------------------------------------------------
import json
import openai
from typing import Dict, List

NODE_TYPES = [
    "Anatomy", "Biological Process", "Cellular Component", "Compound",
    "Disease", "Gene", "Molecular Function", "Pathway",
    "Pharmacologic Class", "Side Effect", "Symptom",
]

def classify_keywords_simple(keywords: List[str]) -> Dict[str, List[str]]:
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
    rsp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return json.loads(rsp.choices[0].message.content)


if __name__ == "__main__":
    print(classify_keywords_simple(["Gene", "TP53", "disease", "cancer"]))
