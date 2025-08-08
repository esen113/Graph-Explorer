

# tot/planner/extract_relations.py
# --------------------------------
import json, logging
from typing import List, Dict

def extract_relations_ultra_simple(
        question: str,
        node_names: List[str],   # ← 仅词面字符串
        llm,
        temperature: float = 0.0,
        max_retry: int = 2
) -> Dict:
    """
    极简关系抽取：
        question    : 原始查询句
        node_names  : ['brand', 'category', 'Truper', ...] —— 不带类型
        llm         : 支持 llm.invoke(prompt, **kw) -> str
    返回:
        {"relations": [[subj, pred, obj_or_list], ...]}
    """
    system_prompt = (
    "You are an extraction agent.\n"
    "Only use the EXACT entity names below (case-insensitive ok).\n"
    "Return ONE JSON with key \"relations\" and nothing else.\n"
    "Each relation = [Subject, Predicate, ObjectOrList].\n"
    "Predicate must be a short verb or prepositional phrase copied from the question"
    "(or normalized to a common form). Keep it simple and generic.\n"
    "If the same Subject+Predicate applies to multiple Objects (e.g., \"both A and B\"),\n"
    "use a single relation with the Object as a JSON array in the mentioned order.\n"
    "Do NOT invent new entities."
     )


    user_prompt = (
        f"Query: {question}\n"
        "Tokens:\n" + "\n".join(f"- {t}" for t in node_names)
    )

    few_shots = """
    Example 1 >>
    Query: Which compound can treat both psoriasis and rheumatoid arthritis?
    Tokens:
    - Compound
    - psoriasis
    - rheumatoid arthritis
    assistant: {"relations": [["Compound","treats",["psoriasis","rheumatoid arthritis"]]]}

    Example 2 >>
    Query: What disease located in the hippocampus can be alleviated by Ibuprofen?
    Tokens:
    - Disease
    - Ibuprofen
    - hippocampus
    assistant: {"relations": [["hippocampus","in","Disease"], ["Ibuprofen","alleviates","Disease"]]}

    Example 3 >>
    Query: Which pathway is participated by most genes downregulated in disease with Vomiting?
    Tokens:
    - Disease
    - Gene
    - Pathway
    - Vomiting
    assistant: {"relations": [["Disease","with","Vomiting"], ["Gene","downregulated in","Disease"], ["Gene","participate in","Pathway"]]}
    """.strip()


        
    prompt = system_prompt + "\n\n" + few_shots + "\n\n" + user_prompt

    for attempt in range(max_retry + 1):
        resp = llm.invoke(prompt, temperature=temperature)
        try:
            data = json.loads(resp)
            if isinstance(data, dict) and "relations" in data:
                return data
        except Exception as e:
            logging.debug(f"[extract_relations_ultra_simple] JSON parse fail: {e}")

        if attempt < max_retry:
            prompt += (
                "\n\n⚠️ Output was invalid. Please respond with ONLY the JSON object required."
            )

    logging.warning("[extract_relations_ultra_simple] LLM failed after retries.")
    return {}
