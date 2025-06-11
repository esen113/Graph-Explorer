# -*- coding: utf-8 -*-
"""Classifies keyword tokens into NODE_TYPE vs ENTITY"""
# --------------------------------------------------
import json
import os
import re
from typing import Dict, List

import inflect
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "sk-..."))
p = inflect.engine()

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

def _call_llm(keywords: List[str], llm_version: str | None = None) -> Dict[str, List[str]]:
    """Return the raw classification result from the LLM."""
    sys_prompt = "You are a biomedical KG assistant."
    user_prompt = f"""
Node-type list (11 canonical forms, treat their plural or lower-case variants as the SAME type):
{NODE_TYPES}

Keywords extracted:
{keywords}

Task:
Return a JSON object with two **non-overlapping** arrays:
  \"types\":    unique keywords whose lemma matches one of the node-types (case- and plural-insensitive).
  \"entities\": the remaining keywords only.
Do NOT place any keyword in both arrays.
Do NOT explain anything, output JSON only.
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


def _normalize(token: str) -> str:
    """Return lower-case singular form with collapsed whitespace."""
    token = token.lower()
    token = p.singular_noun(token) or token
    return re.sub(r"\s+", " ", token).strip()


def classify_keywords_simple(keywords: List[str], llm_version: str | None = None) -> Dict[str, List[str]]:
    """Return {"types": [...], "entities": [...]} with collisions removed."""
    raw = _call_llm(keywords, llm_version)
    types: Dict[str, str] = { _normalize(t): t for t in raw.get("types", []) }
    entities: List[str] = []
    for e in raw.get("entities", []):
        if _normalize(e) not in types:
            entities.append(e)
    return {"types": list(types.values()), "entities": entities}


