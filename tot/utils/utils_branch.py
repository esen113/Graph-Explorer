import json, random
try:
    from tot.prompts.graph_prompts import graph_agent_prompt
except Exception:  # pragma: no cover - optional dep
    graph_agent_prompt = None

# ------- 从 ontology 同义词表或 WordNet 之类加载 ----------
_SYNONYM = {"cancer": ["tumour", "carcinoma"]}   # 示例，可替换
_REL_ALIASES = {"Compound-treats-Disease": ["Compound-cures-Disease"]}

def synonym_keyword(kw: str) -> str:
    return random.choice(_SYNONYM.get(kw.lower(), [kw]))

def sample_new_rel(pref_list):
    return random.choice(pref_list) if pref_list else "Gene-interacts-Gene"

# ---- pre-render workflow block ----
# (will be generated dynamically inside build_branch_gen_prompt)

def build_branch_gen_prompt(agent, stage, ctx_chars: int | None = None) -> str:
    """Build prompt for branch generation with optional context length."""
    if ctx_chars is None:
        ctx_chars = len(stage.static_backbone)
    if graph_agent_prompt:
        _full_tmpl = graph_agent_prompt.format_prompt(
            examples=agent.examples,
            question=agent.question,
            graph_definition=agent.graph_def,
            scratchpad="",
        ).to_messages()[-1].content
        workflow_block = _full_tmpl.split("### Workflow guideline", 1)[1].strip()
    else:
        workflow_block = ""
    # 二次截断与主裁剪保持一致
    backbone_ctx = stage.static_backbone[-ctx_chars:]
    past = [{"keyword": k, "rel": r, "reverse": rv}
            for (k, r, rv) in list(stage.past_fail_specs)[-10:]]
    rels = stage.milestone.get("rels", []) if isinstance(stage.milestone, dict) else []
    stage_hint = stage.stage_hint or "(none)"
    base_prompt = f"""
System: You are a *branch generator*.

===== Context (main chain) =====
main chain:
{backbone_ctx}

Stage-hint:
{stage_hint}

Past-failures: {json.dumps(past, ensure_ascii=False)}
Milestone: {stage.milestone}
Preferred-relations-this-stage: {rels}

Please output **EXACTLY 4 JSON objects** – one per branch.
Each object must contain **ONE executable Action JSON** (RetrieveNode / Hop / NodeFeature / Finish).
After that Action add a key "_latest_obs" with the Observation text you expect
to see right after executing the Action.

Strict format:
[
  {{"name":"...","args":{{...}}, "_latest_obs":"..."}},
  {{"name":"...","args":{{...}}, "_latest_obs":"..."}},
  {{"name":"...","args":{{...}}, "_latest_obs":"..."}},
  {{"name":"...","args":{{...}}, "_latest_obs":"..."}}
]
""".lstrip()
    if workflow_block:
        return "### Workflow guideline\n" + workflow_block + "\n\n" + base_prompt
    return base_prompt

def apply_spec(state: dict, spec: dict):
    """Apply legacy branch spec to state."""
    # 新格式已是 Action JSON，则兼容性跳过
    if "name" in spec:
        return
    # 1) 立即安排一次 Retrieve
    state["last_action"] = {
        "name": "RetrieveNode",
        "args": {"keyword": spec["keyword"]}
    }
    # 2) 把 Hop 线索写进 hint，供下一步 Thought 使用
    state["next_hop_hint"] = {
        "rel": spec["rel"],
        "reverse": spec["reverse"],
        "k": spec.get("k", 1)
    }
    # 记录，调试用
    state["branch_spec"] = spec
