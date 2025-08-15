# -*- coding: utf-8 -*-
"""
plan_driver_strong.py —— 强提示版 planner 驱动（严格）
流水线：关键词 → 类型 → 实体 → 关系抽取(hints=类型+实体) → 子图 → 计划 → linear
不再把 schema NODE_TYPES 当提示塞给关系抽取器。
"""

from __future__ import annotations
import logging
import re
from typing import Any, Dict, List, Optional

from tot.planner.planner_builder import build_plan
from tot.planner.subgraph_builder import build_subgraph
from tot.planner.extract_relations import extract_relations_ultra_simple
from tot.planner.type_classifier import set_node_types, classify_keywords
from tot.planner.entity_resolver import resolve_entities

log = logging.getLogger("tot.planner.driver.strong")


def _flatten_relations(relations_obj: Dict[str, Any]) -> List[List[str]]:
    out: List[List[str]] = []
    if not isinstance(relations_obj, dict):
        return out
    rels = relations_obj.get("relations", [])
    for rel in rels:
        if isinstance(rel, (list, tuple)) and len(rel) == 3:
            s, p, o = rel
        elif isinstance(rel, dict) and {"s", "p", "o"} <= rel.keys():
            s, p, o = rel["s"], rel["p"], rel["o"]
        else:
            continue
        subj_list = s if isinstance(s, (list, tuple)) else [s]
        obj_list  = o if isinstance(o, (list, tuple)) else [o]
        for ss in subj_list:
            for oo in obj_list:
                if isinstance(ss, str) and isinstance(p, str) and isinstance(oo, str):
                    out.append([ss, p, oo])
    return out


def _uniq(xs: List[str]) -> List[str]:
    seen, out = set(), []
    for x in xs:
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


# --- 最小化“紧贴消除”函数：输入(原问题、实体识别结果、type classifier的types) → 输出清理后的types ---
def _clean_types_by_adjacent(question: str, ents: Dict[str, Any], types: List[str]) -> List[str]:
    """
    ents: resolve_entities 的返回（dict）。值可以是 list[str] 或 list[dict] 或 dict，函数会尽量抽取候选类型。
    规则：若某 type 关键词与某实体在原句中“紧贴”（中间仅 \W*），
         且该实体的候选类型集合里包含此 type（忽略大小写），则删除该 type。
    不做硬编码；大小写不敏感；支持标点/破折号等作为间隔。
    """
    if not types or not ents:
        return types

    def _norm(s: str) -> str:
        return s.casefold().strip() if isinstance(s, str) else ""

    # 抽取：实体 -> 候选类型（规一化为 set）
    ent2types_norm: Dict[str, set] = {}
    try:
        items = ents.items()
    except Exception:
        items = []
    for k, v in items:
        et = _norm(k)
        cand: List[str] = []
        if isinstance(v, list):
            for r in v:
                if isinstance(r, str):
                    cand.append(r)
                elif isinstance(r, dict):
                    if r.get("candidate_types"):
                        cand += list(r["candidate_types"])
                    elif r.get("types"):
                        cand += list(r["types"])
                    elif r.get("type"):
                        cand.append(r["type"])
        elif isinstance(v, dict):
            if v.get("candidate_types"):
                cand += list(v["candidate_types"])
            if v.get("types"):
                cand += list(v["types"])
            if v.get("type"):
                cand.append(v["type"])
        ent2types_norm[et] = { _norm(t) for t in cand if isinstance(t, str) }

    q = question
    # \bTYPE\b\W*\bENTITY\b 或 \bENTITY\b\W*\bTYPE\b 视为“紧贴”
    def _adjacent(type_txt: str, ent_txt: str) -> bool:
        pat1 = re.compile(rf"\b{re.escape(type_txt)}\b\W*\b{re.escape(ent_txt)}\b", re.IGNORECASE)
        pat2 = re.compile(rf"\b{re.escape(ent_txt)}\b\W*\b{re.escape(type_txt)}\b", re.IGNORECASE)
        return bool(pat1.search(q) or pat2.search(q))

    keep: List[str] = []
    for t in types:
        tn = _norm(t)
        remove = False
        for e, cset in ent2types_norm.items():
            if not cset:  # 没有候选类型信息就不删（保守）
                continue
            if _adjacent(t, e) and (tn in cset):
                remove = True
                break
        if not remove:
            keep.append(t)
    return keep


def plan_strong_for_question(
    *,
    question: str,
    agent,                 # GraphAgent（用到 llm / retriever / gfunc / temperature）
    graph_cfg,             # 数据集 graph_config 模块（仅传给 build_subgraph / build_plan）
    max_combo: int = 4048,
    max_hops: int = 8,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    """严格强提示：只用『类型+实体』做关系抽取 hints，返回中间产物 bundle。"""
    # 0) 关键词 → 类型 → 实体
    from tot.planner.keyword_extractor import extract_keywords

    # Sync node types (real + feature/pseudo) for the classifier — do this per-question
    try:
        _real = list(getattr(graph_cfg, "NODE_TYPES", []))
        _feat = list(getattr(graph_cfg, "FEATURE_NODE_TYPES", set()))
        set_node_types(sorted(set(_real + _feat)))
    except Exception as e:
        log.warning("set_node_types failed: %s", e)

    try:
        kws = extract_keywords(
            question,
            agent.llm,
            graph_cfg=graph_cfg,
            temperature=agent.temperature if temperature is None else temperature,
            max_retry=3,
        )
        if isinstance(kws, dict):
            kws = kws.get("biomedical_keywords", [])
    except Exception as e:
        log.warning("extract_keywords failed: %s", e)
        kws = []

    kws = [k for k in (kws or []) if isinstance(k, str) and k.strip()]

    try:
        label = classify_keywords(kws or [])
    except Exception as e:
        log.warning("classify_keywords failed: %s", e)
        label = {"types": [], "entities": []}

    try:
        ents = resolve_entities(
            label.get("entities", []),
            agent.retriever,
            question,
            top_k=3,
        ) or {}
    except Exception as e:
        log.warning("resolve_entities failed: %s", e)
        ents = {}

    # —— 在形成 hints 之前：对 node type 做“紧贴消除”，并用原变量名承载
    types = list(label.get("types", []) or [])
    types_raw = types[:]  # 备份原始
    types = _clean_types_by_adjacent(question, ents, types)
    label["types_raw"] = types_raw
    label["types"] = types  # 对外统一就是清理后的

    # 1) 关系抽取提示：严格只用【清理后类型 + 实体名】（不拼 schema NODE_TYPES）
    hints = _uniq((types or []) + list(ents.keys()))

    # 2) 关系抽取（强提示）
    try:
        rels_obj = extract_relations_ultra_simple(
            question,
            hints,
            agent.llm,
            graph_cfg=graph_cfg,
            temperature=agent.temperature if temperature is None else temperature,
        )
        relations_raw  = rels_obj.get("relations", [])
        relations_flat = _flatten_relations(rels_obj)
        # 兜底：raw 里已是 [s,p,o]
        if (not relations_flat) and isinstance(relations_raw, list):
            if all(isinstance(r, (list, tuple)) and len(r) == 3 for r in relations_raw):
                relations_flat = [list(r) for r in relations_raw]
    except Exception as e:
        log.warning("extract_relations_ultra_simple failed: %s", e)
        relations_raw, relations_flat = [], []

    # 3) 子图
    subgraph = build_subgraph(
        relations         = relations_flat,
        graph_cfg         = graph_cfg,
        type_classifier   = classify_keywords,
        entity_resolver   = lambda ents_, retriever=None, question="": resolve_entities(
            ents_, agent.retriever, question, top_k=3
        ),
        retriever         = agent.retriever,
        original_question = question,
        max_combo         = max_combo,
    )

    # 4) 计划
    plan = build_plan(
        subgraph=subgraph,
        graph_cfg=graph_cfg,
        question=question,
        max_hops=max_hops,
    )
    linear = plan.get("linear") or []
    if not linear:
        for comp in plan.get("components", []) or []:
            linear.extend(comp.get("linear", []) or [])

    return {
        "keywords": kws,
        "label": label,                       # {"types": [...], "entities": [...]}
        "resolved_entities": ents,            # 解析到的实体映射
        "hints": hints,                       # 仅 类型+实体名
        "relations_raw": relations_raw,
        "relations_flat": relations_flat,
        "subgraph": subgraph,
        "plan": plan,
        "linear": linear,
        "uids": [s.get("uid") for s in linear],
    }


def inject_boot_log(
    *,
    agent,
    qid: str,
    question: str,
    bundle: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """把强提示快照注入到 agent.debug_log 顶部。"""
    subgraph = bundle["subgraph"]
    linear   = bundle["linear"]
    uids     = bundle["uids"]
    relations_raw  = bundle["relations_raw"]
    relations_flat = bundle["relations_flat"]
    hints          = bundle.get("hints", [])
    kws            = bundle.get("keywords", [])
    label          = bundle.get("label", {})
    ents          = bundle.get("resolved_entities", {})

    def _brief_plan(linear_steps):
        lines = []
        for s in linear_steps:
            kind = s.get("kind")
            uid  = s.get("uid")
            if kind == "retrieve":
                aid = (s.get("retrieve") or {}).get("anchor_id")
                try:
                    name = agent.gfunc.get_feature(aid, "name")
                except Exception:
                    name = None
                lines.append(f"{uid}: retrieve anchor={aid} ({name})")
            elif kind == "hop":
                tc = "→".join((s.get("hop") or {}).get("type_chain", []))
                bf = (s.get("hop") or {}).get("bind_from")
                bt = (s.get("hop") or {}).get("bind_to")
                lines.append(f"{uid}: hop {tc} from={bf} -> {bt}")
            elif kind == "postprocess":
                pp = s.get("postprocess") or {}
                op = pp.get("operation")
                sets = ", ".join(pp.get("sets", []))
                lines.append(f"{uid}: postprocess {op}({sets})")
            elif kind == "node_feature":
                nf = s.get("node_feature") or {}
                lines.append(f"{uid}: node_feature id={nf.get('id')} attr={nf.get('attr')}")
            elif kind == "node_feature_scan":
                nfs = s.get("node_feature_scan") or {}
                lines.append(f"{uid}: node_feature_scan from={nfs.get('from_set')} attr={nfs.get('attr')} topk={nfs.get('topk')}")
        return lines

    anchors = subgraph.get("anchors", [])
    try:
        anchors_show = list(anchors) if isinstance(anchors, (list, tuple, set)) else anchors
    except Exception:
        anchors_show = anchors

    def _safe_name(nid):
        try:
            return agent.gfunc.get_feature(nid, "name")
        except Exception:
            return None

    inject: List[str] = []
    inject.append("=== [BOOT/INJECT] Planner & Subgraph Snapshot (STRONG) ===")
    inject.append(f"[INJECT] qid={qid}")
    inject.append(f"[INJECT] question={question}")
    inject.append(f"[INJECT] keywords={kws}")
    inject.append(f"[INJECT] classified.types={label.get('types', [])}")
    inject.append(f"[INJECT] classified.entities={label.get('entities', [])}")
    inject.append(f"[INJECT] resolved_entities={list(ents.keys())}")
    inject.append(f"[INJECT] hints={hints}")  # 只有 类型+实体名
    inject.append(f"[INJECT] relations_raw={relations_raw}")
    inject.append(f"[INJECT] relations_flat={relations_flat}")
    inject.append(
        f"[INJECT] subgraph: anchors={anchors_show}  nodes={len(subgraph.get('nodes', []))}  edges={len(subgraph.get('edges', []))}"
    )
    inject.append(f"[INJECT] plan_linear.len={len(linear)}  uids={uids}")
    inject.append(f"[INJECT] anchors_readable={[f'{a}({_safe_name(a)})' for a in (anchors_show or [])]}")
    if extra:
        inject.append(f"[INJECT] args: {extra}")

    # 合理性检查
    expected_objs = len({o for (_, _, o) in relations_flat}) if relations_flat else 0
    kinds = [s.get("kind") for s in linear]
    if expected_objs >= 2 and "postprocess" not in kinds:
        inject.append("[INJECT][WARN] no postprocess (INTERSECT) despite multi-target relations")
    if isinstance(anchors_show, list) and len(anchors_show) < expected_objs:
        inject.append(f"[INJECT][WARN] fewer anchors ({len(anchors_show)}) than relation objects ({expected_objs})")

    for line in _brief_plan(linear):
        inject.append("[INJECT] " + line)

    agent.debug_log[:0] = inject
