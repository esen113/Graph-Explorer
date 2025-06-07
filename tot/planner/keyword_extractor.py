# -*- coding: utf-8 -*-
"""Extracts raw keywords from HL question via LLM"""
# ------------------------------------------------
import json
from openai import OpenAI
import os
from typing import List

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "sk-..."))  # replace or export


def _get_model(llm_version: str | None) -> str:
    """Return the model name from arg or OPENAI_MODEL env."""
    if llm_version:
        return llm_version
    return os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

def extract_keywords_llm(question: str, llm_version: str | None = None) -> List[str]:
    """Return raw keyword list (no type/entity judgment)."""
    prompt = f"""
You are a concise extractor.
Given the question: \"{question}\"
list *all* standalone words or phrases related to a biomedical KG.
Return a Python list in JSON, no explanation.
"""
    rsp = client.chat.completions.create(
        model=_get_model(llm_version),
        temperature=0,
        messages=[{"role": "system", "content": prompt}],
    )
    return json.loads(rsp.choices[0].message.content)


if __name__ == "__main__":
    q = "What drugs treat fever?"
    print(extract_keywords_llm(q))
