# -*- coding: utf-8 -*-
"""Extracts raw keywords from HL question via LLM"""
# ------------------------------------------------
import json
import openai
import os
from typing import List

openai.api_key = os.getenv("OPENAI_API_KEY", "sk-...")  # replace or export

def extract_keywords_llm(question: str) -> List[str]:
    """Return raw keyword list (no type/entity judgment)."""
    prompt = f"""
You are a concise extractor.
Given the question: \"{question}\"
list *all* standalone words or phrases related to a biomedical KG.
Return a Python list in JSON, no explanation.
"""
    rsp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[{"role": "system", "content": prompt}],
    )
    return json.loads(rsp.choices[0].message.content)


if __name__ == "__main__":
    q = "What drugs treat fever?"
    print(extract_keywords_llm(q))
