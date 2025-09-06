# -*- coding: utf-8 -*-
"""
plan_selector_llm.py —— 基于 LLM 的计划甄选器

用途：
- 接收若干候选计划（来自 build_plans_multi），连同问题、子图与图定义一起，
  构造一个可复用的提示词，请 LLM 只返回 JSON：选中的 plan_id 及理由。
- 该模块不依赖具体数据集；若能从 prompts.graph_prompts.GRAPH_DEFINITION
  里拿到 domain 的 "definition of ..." 段落，会一并注入，提升判别质量。

依赖约定：
- agent.llm 提供通用调用接口；我们做了最小侵入的多路调用尝试：
  1) llm.chat([{"role":"system","content":...},{"role":"user","content":...}], temperature=?)
  2) llm.complete(prompt, temperature=?)
  3) 直接可调用 llm(prompt)
- 若无上述接口，抛出异常（外层可捕获并做降级策略）。
"""

from __future__ import annotations
import json
import logging
import re
from typing import Any, Dict, List, Optional

try:
    # 非强依赖：若 prompts 在工程中存在，就用它的自然语言“definition of ...”
    from tot.prompts.graph_prompts import GRAPH_DEFINITION
except Exception:
    GRAPH_DEFINITION = {}

log = logging.getLogger("tot.planner.plan_selector_llm")


# --------------------------- helpers ---------------------------

def _guess_domain_key(graph_cfg) -> Optional[str]:
    """
    从 graph_cfg 猜测 prompts 图定义的 key（如 'goodreads' / 'biomedical' / 'maple' 等）。
    兼容优先级：
      1) graph_cfg.PROMPT_DOMAIN
      2) graph_cfg.DATASET / graph_cfg.DATASET_NAME / graph_cfg.NAME
      3) 模块名后缀
    """
    for attr in ("PROMPT_DOMAIN", "DATASET", "DATASET_NAME", "NAME"):
        v = getattr(graph_cfg, attr, None)
        if isinstance(v, str) and v.strip():
            return v.strip().lower()
    mod = getattr(graph_cfg, "__name__", "") or ""
    for k in ("goodreads", "biomedical", "maple", "amazon", "legal", "dblp"):
        if k in mod.lower():
            return k
    return None


def _graph_definition_text(graph_cfg) -> str:
    key = _guess_domain_key(graph_cfg)
    if key and isinstance(GRAPH_DEFINITION, dict):
        d = GRAPH_DEFINITION.get(key)
        if isinstance(d, str) and d.strip():
            return d.strip()
    # 取不到定义文案：回退为简短占位文本
    return "The graph contains typed nodes and legal type-pairs; edges are validated predicate-agnostically."


def _summarize_subgraph(subgraph: Dict[str, Any], max_nodes: int = 40, max_edges: int = 60) -> str:
    try:
        nodes = subgraph.get("nodes", []) or []
        edges = subgraph.get("edges", []) or []
        anchors = subgraph.get("anchors", []) or []
    except Exception:
        return "Subgraph summary unavailable."

    def nline(n):
        t = n.get("type")
        nm = n.get("name") or n.get("id")
        flags = []
        if n.get("is_variable"):
            flags.append("VAR")
        if n.get("is_anchor"):
            flags.append("ANCHOR")
        suf = f" [{'|'.join(flags)}]" if flags else ""
        return f"- {n.get('id')} :: {t} :: {nm}{suf}"

    out = []
    out.append(f"Anchors({len(anchors)}): {', '.join(anchors[:8])}{' ...' if len(anchors)>8 else ''}")
    out.append(f"Nodes({len(nodes)}):")
    for n in nodes[:max_nodes]:
        out.append(nline(n))
    if len(nodes) > max_nodes:
        out.append(f"... ({len(nodes) - max_nodes} more)")
    out.append(f"Edges({len(edges)}):")
    for e in edges[:max_edges]:
        out.append(f"- {e[0]} -> {e[1]} :: pred='{e[2] if len(e)>2 else ''}'")
    if len(edges) > max_edges:
        out.append(f"... ({len(edges) - max_edges} more)")
    return "\n".join(out)


def _summarize_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """
    面向 LLM 的轻量摘要：每个 component 的 main_type / 步骤条数 / 主要 hop 链等。
    也返回一份“可展示文本”（plan_text）。
    """
    comps = plan.get("components", []) or []
    linear = plan.get("linear", []) or []
    summary = {"components": [], "total_steps": len(linear)}
    lines = []
    for comp in comps:
        cid = comp.get("component_id")
        mt  = comp.get("main_type")
        steps = comp.get("steps", []) or []
        hint = comp.get("hints", {}) or {}
        join_keys = hint.get("stitch_keys") or []
        dangle    = hint.get("dangling_tmids") or []
        hop_chains = []
        for st in steps:
            if "hop" in st:
                tc = st["hop"].get("type_chain", [])
                hop_chains.append("→".join(tc))
        summary["components"].append({
            "component_id": cid,
            "main_type": mt,
            "steps": len(steps),
            "stitch_keys": join_keys,
            "dangling": dangle,
            "hop_chains": hop_chains[:8]
        })
        lines.append(f"[C{cid}] main={mt}  steps={len(steps)}  stitch={join_keys}  hops={hop_chains[:4]}{' ...' if len(hop_chains)>4 else ''}")
    plan_text = "\n".join(lines) if lines else "(no components)"
    summary["plan_text"] = plan_text
    return summary


def _call_llm_json(llm, system_txt: str, user_txt: str, temperature: float = 0.0, max_retry: int = 2) -> Dict[str, Any]:
    """
    兼容多种 llm 接口，返回 JSON 解析结果（容错提取首个 {...} 块）。
    """
    last_err = None
    for _ in range(max_retry):
        try:
            resp = None
            # 优先 chat(messages=...)
            if hasattr(llm, "chat"):
                resp = llm.chat(
                    [{"role": "system", "content": system_txt},
                     {"role": "user", "content": user_txt}],
                    temperature=temperature
                )
            elif hasattr(llm, "complete"):
                resp = llm.complete(system_txt + "\n\n" + user_txt, temperature=temperature)
            elif hasattr(llm, "invoke"):
                # 许多本地 wrapper 暴露的是 .invoke(prompt, **kw)
                try:
                    resp = llm.invoke(system_txt + "\n\n" + user_txt, temperature=temperature, expect_json=True)
                except TypeError:
                    resp = llm.invoke(system_txt + "\n\n" + user_txt, temperature=temperature)
            elif callable(llm):
                resp = llm(system_txt + "\n\n" + user_txt)
            else:
                raise TypeError("Unsupported LLM interface for plan selection.")

            # 兼容多样响应结构，尽量拿到字符串
            if isinstance(resp, str):
                text = resp
            elif isinstance(resp, dict):
                text = resp.get("text") or resp.get("content") or ""
                if not text and isinstance(resp.get("choices"), list) and resp["choices"]:
                    text = resp["choices"][0].get("text") or ""
            else:
                text = str(resp)

            # 从文本中找第一个 JSON
            m = re.search(r"\{[\s\S]*\}", text)
            if not m:
                # 容错：允许 LLM 直接输出一个数字
                m2 = re.search(r"\b\d+\b", text)
                if m2:
                    return {"best_plan_id": int(m2.group()), "raw": text}
                raise ValueError("No JSON block found in LLM output.")
            js = json.loads(m.group(0))
            js["raw"] = text
            return js
        except Exception as e:
            last_err = e
    # 兜底：返回一个空结构 + error
    log.warning("LLM selection failed: %s", last_err)
    return {"best_plan_id": 1, "reason": "fallback", "error": str(last_err)}


# --------------------------- public API ---------------------------

def select_plan_with_llm(
    *,
    question: str,
    plans: List[Dict[str, Any]],
    agent,
    graph_cfg,
    subgraph: Optional[Dict[str, Any]] = None,
    temperature: float = 0.0
) -> Dict[str, Any]:
    """
    输入：
      - question: 原用户问题
      - plans: 由 build_plans_multi 返回的候选列表，每个元素至少含 {"plan":..., "rank_hints": {...}}
      - agent: 提供 llm
      - graph_cfg: 供提示中注入“definition of ...”
      - subgraph: 可选，仅用于给 LLM 一份压缩版上下文
    输出：
      {
        "selected_index": int (基于 1 的编号),
        "selected_plan": Dict,
        "llm_raw": str,
        "parsed": Dict,
      }
    """
    if not plans:
        raise ValueError("select_plan_with_llm: empty plan candidates.")

    definition = _graph_definition_text(graph_cfg)
    subg_txt   = _summarize_subgraph(subgraph or {}) if subgraph else "(subgraph omitted)"

    # 组装候选摘要
    cand_lines = []
    for i, item in enumerate(plans, 1):
        p  = item.get("plan", {})
        rh = item.get("rank_hints", {}) or {}
        summ = _summarize_plan(p)
        cand_lines.append(
            f"== Plan #{i} ==\n"
            f"{summ['plan_text']}\n"
            f"signals: {rh}\n"
        )
    cands_txt = "\n".join(cand_lines)

    system_txt = (
        "You are a rigorous query-plan ranker for a typed graph. "
        "Pick the **single** best candidate plan that will most likely retrieve correct results "
        "for the user's question. Prefer plans that:\n"
        "  - return entities of the type the question asks for,\n"
        "  - include all necessary joins/filters (e.g., 'same author' AND 'same genre'),\n"
        "  - avoid dead-ends (no path to the requested type),\n"
        "  - minimize unnecessary hops/expansions without losing constraints.\n"
        "Return a compact JSON only."
    )

    user_txt = (
        f"Graph domain definition:\n{definition}\n\n"
        f"Question:\n{question}\n\n"
        f"Context (compressed subgraph):\n{subg_txt}\n\n"
        f"Candidates ({len(plans)}):\n{cands_txt}\n\n"
        "Respond strictly in JSON with the following schema:\n"
        "{\n"
        '  "best_plan_id": <integer starting from 1>,\n'
        '  "reason": "<one concise sentence>",\n'
        '  "fallback": [<optional other ids in preference order>]\n'
        "}\n"
    )

    parsed = _call_llm_json(agent.llm, system_txt, user_txt, temperature=temperature)
    choose = int(parsed.get("best_plan_id", 1))
    choose = 1 if choose < 1 or choose > len(plans) else choose
    return {
        "selected_index": choose,
        "selected_plan": plans[choose - 1]["plan"],
        "llm_raw": parsed.get("raw", ""),
        "parsed": parsed,
    }
