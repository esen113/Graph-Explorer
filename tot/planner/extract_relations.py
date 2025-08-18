

# tot/planner/extract_relations.py
# --------------------------------
import json, logging
from typing import List, Dict, Optional

# 默认 few-shots（兜底）。真实运行优先用 graph_cfg.RELATION_FEWSHOTS
DEFAULT_RELATION_FEWSHOTS = """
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

def extract_relations_ultra_simple(
        question: str,
        node_names: List[str],   # ← 仅词面字符串
        llm,
        *,
        graph_cfg=None,
        few_shots: Optional[str] = None,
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
    "Only use the Tokens below and find they relations with each other.\n"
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

    # few-shots 优先级：参数 → graph_cfg.RELATION_FEWSHOTS → 默认兜底
    if few_shots is None:
        cfg_shots = getattr(graph_cfg, "RELATION_FEWSHOTS", None) if graph_cfg else None
        few_shots = cfg_shots or DEFAULT_RELATION_FEWSHOTS

    prompt = system_prompt + "\n\n" + few_shots.strip() + "\n\n" + user_prompt

    for attempt in range(max_retry + 1):
        resp = llm.invoke(prompt, temperature=temperature)
        try:
            if isinstance(resp, dict):
                data = resp
            else:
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
