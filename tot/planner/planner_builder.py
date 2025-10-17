# -*- coding: utf-8 -*-
# tot/planner/planner_builder.py
# -----------------------------------------------------------------------------
"""
Build an executable, predicate-agnostic plan from a schema‑validated subgraph.

New in this file:
- build_plans_multi(subgraph, graph_cfg, ...)  —— 生成多条候选计划（枚举 main_type）。
  * 完全不改变原 build_plan 行为；需要多计划时，显式调用 build_plans_multi。
"""

from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
import logging
import re
import itertools
from typing import Dict, List, Tuple, Set, Optional, Any

logger = logging.getLogger("tot.planner.plan_builder")

# ---------------------- feature-edge helpers (NEW) ---------------------------
def _is_feature_type(graph_cfg, t: str) -> bool:
    try:
        fset = getattr(graph_cfg, "FEATURE_NODE_TYPES", set()) or set()
        return _canon_type(t) in fset
    except Exception:
        return False


def _feature_edge_info(graph_cfg, t_from: str, t_to: str):
    """
    返回 {'attr': ..., 'rel': ..., 'direction': 'forward'|'reverse'} 或 None
    - forward: (t_from, t_to) 在 FEATURE_EDGE_MAP 中
    - reverse: (t_to, t_from) 在 FEATURE_EDGE_MAP 中
    """
    try:
        fmap = getattr(graph_cfg, "FEATURE_EDGE_MAP", {}) or {}
    except Exception:
        fmap = {}
    info = fmap.get((_canon_type(t_from), _canon_type(t_to)))
    if info:
        return {"attr": info.get("attr"), "rel": info.get("rel"), "direction": "forward"}
    info_r = fmap.get((_canon_type(t_to), _canon_type(t_from)))
    if info_r:
        return {"attr": info_r.get("attr"), "rel": info_r.get("rel"), "direction": "reverse"}
    return None


# ----------------------------- small utils ------------------------------------
def _canon_type(tp: str) -> str:
    """Strip trailing '*' if any."""
    return tp[:-1] if tp.endswith("*") else tp

def _is_var(node: Dict[str, Any]) -> bool:
    return bool(node.get("is_variable")) or str(node.get("type","")).endswith("*")

def _is_anchor(node: Dict[str, Any]) -> bool:
    return bool(node.get("is_anchor"))

def _node_type(node: Dict[str, Any]) -> str:
    return _canon_type(str(node.get("type","")))

def _is_anchor_id(x: Any, id2node: Dict[str, Any]) -> bool:
    """Return True iff *x* denotes an anchor entity id."""
    if not isinstance(x, str):
        return False
    n = id2node.get(x)
    if n is not None and bool(n.get("is_anchor")):
        return True
    if x.endswith(":*"):
        return False
    return ":" in x

def _infer_op_from_question(q: str) -> str:
    """Heuristic: decide INTERSECT / UNION / DIFF from question text."""
    if not q:
        return "INTERSECT"
    ql = q.lower()
    if re.search(r"\b(either|or|any of)\b", ql):
        return "UNION"
    if re.search(r"\b(except|without|other than|but not)\b", ql):
        return "DIFF"
    if re.search(r"\b(both|all|each)\b", ql):
        return "INTERSECT"
    return "INTERSECT"

def _pick_main_type(candidate_types: Set[str],
                    type_degree: Dict[str,int],
                    join_coverage: Dict[str,int],
                    question: str = "") -> Optional[str]:
    """
    旧逻辑（保持向后兼容）：基于文本命中/度数/覆盖度进行单点决策。
    注意：set 遍历无序问题已经通过后续 sorted(...) 规整。
    """
    if not candidate_types:
        return None
    ql = question.lower() if question else ""
    # 1) textual hint (exact type name presence)
    for t in sorted(candidate_types):  # 稳定顺序
        if t.lower() in ql:
            return t
    # 2) degree
    if type_degree:
        best = sorted(candidate_types, key=lambda t: (-type_degree.get(t,0), -join_coverage.get(t,0), t))
        return best[0]
    # 3) join coverage
    best = sorted(candidate_types, key=lambda t: (-join_coverage.get(t,0), t))
    return best[0] if best else None

@dataclass
class _Component:
    id2node: Dict[str, Dict[str, Any]]
    node_ids: List[str]
    edges: List[Tuple[str, str, str]]  # (u, v, pred_raw)
    anchors: List[str]


# ----------------------- connected components (undirected) --------------------
def _build_components(subgraph: Dict[str,Any]) -> List[_Component]:
    id2node = {n["id"]: n for n in subgraph.get("nodes", [])}
    edges_all = [(e[0], e[1], (e[2] if len(e) > 2 else "")) for e in subgraph.get("edges", [])]
    adj = defaultdict(list)
    for u, v, _ in edges_all:
        adj[u].append(v); adj[v].append(u)
    seen = set()
    comps: List[_Component] = []
    for nid in id2node.keys():
        if nid in seen:
            continue
        q = deque([nid]); seen.add(nid)
        cc_nodes = []
        while q:
            x = q.popleft()
            cc_nodes.append(x)
            for y in adj.get(x, []):
                if y not in seen:
                    seen.add(y); q.append(y)
        cc_set = set(cc_nodes)
        cc_edges = [(u,v,p) for (u,v,p) in edges_all if (u in cc_set and v in cc_set)]
        cc_anchors = [n for n in subgraph.get("anchors", []) if n in cc_set]
        id2node_cc = {i: id2node[i] for i in cc_nodes}
        comps.append(_Component(id2node=id2node_cc, node_ids=cc_nodes, edges=cc_edges, anchors=cc_anchors))
    return comps


# ------------------------- deduplication helpers ------------------------------
def _dedup_key_retrieve(step: Dict[str, Any]) -> Optional[Tuple[str, Any]]:
    prod = step.get("produces")
    if prod:
        return ("retrieve", prod)
    ret = step.get("retrieve", {})
    kw = ret.get("keyword")
    return ("retrieve", ("kw", kw)) if kw else None

def _hop_to_id_signature(hop: Dict[str, Any], id2node: Dict[str, Any]) -> Optional[Any]:
    if "to_anchor_ids" in hop:
        ids = hop.get("to_anchor_ids")
    else:
        bt = hop.get("bind_to")
        ids = None
        if isinstance(bt, str) and _is_anchor_id(bt, id2node):
            ids = [bt]
    if not ids:
        return None
    if isinstance(ids, (list, set, tuple)):
        return tuple(sorted(ids))
    return ids

def _norm_id_sig(x: Any) -> Any:
    if isinstance(x, (list, tuple, set)):
        return tuple(sorted(x))
    return x

def _dedup_key_hop(step: Dict[str, Any], id2node: Dict[str, Any]) -> Optional[Tuple[str, Any, Any]]:
    hop = step.get("hop", {})
    src_sig = _norm_id_sig(hop.get("bind_from"))
    if not src_sig:
        return None
    to_sig = _hop_to_id_signature(hop, id2node)
    if to_sig is None:
        return None
    return ("hop", src_sig, to_sig)

def _dedup_key_node_feature(step: Dict[str, Any]):
    nf = step.get("node_feature", {})
    i = nf.get("id")
    a = nf.get("attr")
    if i and a:
        return ("node_feature", i, a)
    return None

def _dedup_steps(steps: List[Dict[str, Any]], id2node: Dict[str, Any]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for st in steps:
        if "retrieve" in st:
            k = _dedup_key_retrieve(st)
        elif "hop" in st:
            k = _dedup_key_hop(st, id2node)
        elif "node_feature" in st:
            k = _dedup_key_node_feature(st)
        else:
            k = None
        if k is not None and k in seen:
            continue
        if k is not None:
            seen.add(k)
        out.append(st)
    return out


# ---------------------------- plan linearization ------------------------------
def make_linear(plan: Dict[str, Any],
                subgraph: Optional[Dict[str, Any]] = None,
                *,
                insert_retrieve: bool = True,
                flatten: bool = True,
                include_combine: bool = True,
                graph_cfg=None,
                feature_nf_limit: int = 5) -> Dict[str, Any]:
    """
    Convert plan.components[*].steps into linear, executable steps.
    （原实现保持不变，略）
    """
    id2node = {n["id"]: n for n in (subgraph or {}).get("nodes", [])}

    def _ensure_list(x: Any) -> List[Any]:
        if x is None: return []
        if isinstance(x, (list, tuple)): return list(x)
        return [x]

    def _anchor_keyword(aid: str) -> str:
        n = id2node.get(aid) or {}
        name = n.get("name")
        if isinstance(name, str) and name.strip():
            return name
        return (aid.split(":", 1)[-1] if ":" in aid else aid).replace("_", " ")

    produced_types: Dict[str, Optional[str]] = {}

    def _resolve_type(name: str) -> Optional[str]:
        if not isinstance(name, str):
            return None
        if name.startswith("ret:"):
            aid = name[4:]
            n = id2node.get(aid)
            if n: return _canon_type(n.get("type", ""))
            return None
        if name in id2node:
            n = id2node.get(name)
            if n: return _canon_type(n.get("type", ""))
        return produced_types.get(name)

    global_linear: List[Dict[str, Any]] = []

    for comp in sorted(plan.get("components", []), key=lambda c: c.get("component_id", 0)):
        cid = comp.get("component_id", 0)
        comp_linear: List[Dict[str, Any]] = []
        step_idx = 0
        ret_idx = 0

        for st in comp.get("steps", []) or []:
            if "hop" in st:
                hf = st["hop"]
                bind_from = hf.get("bind_from")
                requires: List[str] = []
                from_list = _ensure_list(bind_from)

                if insert_retrieve:
                    anchor_reqs: List[str] = []
                    non_anchor_reqs: List[str] = []
                    for frm in from_list:
                        if isinstance(frm, str) and _is_anchor_id(frm, id2node):
                            produces_name = f"ret:{frm}"
                            produces_type = _resolve_type(frm)
                            step = {
                                "uid": f"c{cid}_ret_{ret_idx}",
                                "kind": "retrieve",
                                "requires": [],
                                "produces": produces_name,
                                "produces_type": produces_type,
                                # NOTE: keyword 用“可检索的自然名字”；anchor_id 绑定真实图ID
                                "retrieve": {"anchor_id": frm, "keyword": _anchor_keyword(frm)},
                                "component_id": cid
                            }
                            node = id2node.get(frm) or {}
                            real_id = node.get("id")
                            if real_id:
                                # 仅把 anchor_id 固定为真实图ID，**不要**覆盖 keyword
                                step["retrieve"]["anchor_id"] = real_id
                                # 可选：留给日志/调试看的提示，不参与执行逻辑
                                step["retrieve"]["id_hint"] = real_id
                            comp_linear.append(step)
                            produced_types[produces_name] = produces_type
                            ret_idx += 1
                            anchor_reqs.append(f"ret:{frm}")
                        else:
                            if isinstance(frm, str):
                                non_anchor_reqs.append(frm)
                    requires = anchor_reqs + non_anchor_reqs
                else:
                    requires = [x for x in from_list if isinstance(x, str)]
                requires_typed = [{"id": r, "type": _resolve_type(r)} for r in requires]
                tc = _ensure_list(hf.get("type_chain"))
                produces_name = hf.get("bind_to")
                produces_type = _canon_type(tc[-1]) if tc else None

                # 特征边改写
                is_feat_edge = False
                feat_attr = None
                produces_type = _canon_type(tc[-1]) if tc else None
                if graph_cfg and len(tc) == 2:
                    finfo = _feature_edge_info(graph_cfg, tc[0], tc[1])
                    if finfo and finfo.get("attr"):
                        is_feat_edge = True
                        feat_attr = finfo["attr"]

                if is_feat_edge:
                    anchor_ids = []
                    for r in requires:
                        if isinstance(r, str) and r.startswith("ret:"):
                            anchor_ids.append(r[4:])
                        elif isinstance(r, str) and r in id2node and _is_anchor_id(r, id2node):
                            anchor_ids.append(r)

                    if anchor_ids:
                        for aid in anchor_ids:
                            real_id = (id2node.get(aid) or {}).get("id", aid)
                            comp_linear.append({
                                "uid": f"c{cid}_nf_{step_idx}",
                                "kind": "node_feature",
                                "requires": [f"ret:{aid}"],
                                "requires_typed": [{"id": f"ret:{aid}", "type": _resolve_type(aid)}],
                                "produces": f"feat:{feat_attr}@{real_id}",
                                "produces_type": produces_type,
                                "node_feature": {"id": real_id, "attr": feat_attr, "owner_type": _canon_type(tc[0])},
                                "component_id": cid
                            })
                            produced_types[f"feat:{feat_attr}@{real_id}"] = produces_type
                            step_idx += 1
                        continue
                    else:
                        scan_from = hf.get("bind_from")
                        comp_linear.append({
                            "uid": f"c{cid}_nfs_{step_idx}",
                            "kind": "node_feature_scan",
                            "requires": _ensure_list(scan_from),
                            "requires_typed": [{"id": r, "type": _resolve_type(r)} for r in _ensure_list(scan_from)],
                            "produces": f"scan:{feat_attr}@{hf.get('bind_to') or _ensure_list(scan_from)[0]}",
                            "produces_type": produces_type,
                            "node_feature_scan": {
                                "from_set": scan_from, "attr": feat_attr,
                                "owner_type": _canon_type(tc[0]), "topk": feature_nf_limit
                            },
                            "component_id": cid
                        })
                        produced_types[f"scan:{feat_attr}@{hf.get('bind_to') or _ensure_list(scan_from)[0]}"] = produces_type
                        step_idx += 1
                        continue

                comp_linear.append({
                    "uid": f"c{cid}_s{step_idx}",
                    "kind": "hop",
                    "requires": requires,
                    "requires_typed": requires_typed,
                    "produces": produces_name,
                    "produces_type": produces_type,
                    "hop": hf,
                    "component_id": cid
                })
                produced_types[produces_name] = produces_type
                step_idx += 1
                continue

            if "postprocess" in st:
                pp = st["postprocess"]
                reqs = list(pp.get("sets", []) or [])
                requires_typed = [{"id": r, "type": _resolve_type(r)} for r in reqs]
                produces_name = pp.get("bind_to")
                produces_type = _resolve_type(reqs[0]) if reqs else None
                comp_linear.append({
                    "uid": f"c{cid}_pp_{step_idx}",
                    "kind": "postprocess",
                    "requires": reqs,
                    "requires_typed": requires_typed,
                    "produces": produces_name,
                    "produces_type": produces_type,
                    "postprocess": pp,
                    "component_id": cid
                })
                produced_types[produces_name] = produces_type
                step_idx += 1
                continue

            kind = next((k for k in ("retrieve","hop","postprocess") if k in st), "noop")
            comp_linear.append({
                "uid": f"c{cid}_x_{step_idx}",
                "kind": kind,
                "requires": [],
                "requires_typed": [],
                "produces": None,
                "produces_type": None,
                **st,
                "component_id": cid
            })
            step_idx += 1

        comp_linear = _dedup_steps(comp_linear, id2node)
        comp["linear"] = comp_linear
        if flatten:
            global_linear.extend(comp_linear)

    # Top-level combine: only append if there are at least two component returns.
    if include_combine:
        cb = plan.get("combine") or None
        if cb and len(list(cb.get("component_returns") or [])) >= 2:
            reqs = list(cb.get("component_returns", []) or [])
            requires_typed = [{"id": r, "type": _resolve_type(r)} for r in reqs]
            produces_name = cb.get("bind_to")
            produces_type = _resolve_type(reqs[0]) if reqs else None
            global_linear.append({
                "uid": "combine_0",
            "kind": "postprocess",
            "requires": reqs,
            "requires_typed": requires_typed,
            "produces": produces_name,
            "produces_type": produces_type,
            "postprocess": cb,
            "component_id": None
        })
            produced_types[produces_name] = produces_type

    if flatten:
        global_linear = _dedup_steps(global_linear, id2node)
        plan["linear"] = global_linear
    else:
        plan["linear"] = []
    return plan


# ----------------------- shared component builder (NEW) -----------------------

def _build_component_variants(
    comp: _Component,
    *,
    graph_cfg,
    question: str = "",
    max_joins_per_mid: int = 512
) -> List[Dict[str, Any]]:
    """
    针对单个 component 生成“按不同 main_type 构建”的多个组件方案。
    返回列表中每个元素形如：
    {
      "component": {...},          # 可直接放进 plan.components
      "rank_hint": {...},          # 给 LLM 的评分信号
      "main_type": "...",
    }
    """
    id2node = comp.id2node
    var_ids: Set[str] = set(i for i in comp.node_ids if _is_var(id2node[i]))
    anchors_of_type = defaultdict(list)
    for aid in comp.anchors:
        t = _node_type(id2node[aid]); anchors_of_type[t].append(aid)

    feature_types: Set[str] = set(getattr(graph_cfg, "FEATURE_NODE_TYPES", set()) or set())
    var_types: Set[str] = set(_node_type(id2node[i]) for i in var_ids)
    var_types = {t for t in var_types if t not in feature_types}
    var_types_sorted = sorted(var_types)  # 稳定顺序

    # 统计度数
    type_degree = defaultdict(int)
    for u, v, _ in comp.edges:
        if u in var_ids: type_degree[_node_type(id2node[u])] += 1
        if v in var_ids: type_degree[_node_type(id2node[v])] += 1

    # 归档 A/B/C
    A_by_mid: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)   # NEW: 用 set 去重
    B_by_mid: Dict[str, Set[str]] = defaultdict(set)
    var_adj: Dict[str, Set[str]] = defaultdict(set)

    for u, v, _ in comp.edges:
        nu, nv = id2node[u], id2node[v]
        tu, tv = _node_type(nu), _node_type(nv)
        u_is_var, v_is_var = _is_var(nu), _is_var(nv)
        u_is_anc, v_is_anc = _is_anchor(nu), _is_anchor(nv)

        if u_is_anc and v_is_var:
            A_by_mid[tv].add((u, tu))    # NEW: add
        if v_is_anc and u_is_var:
            A_by_mid[tu].add((v, tv))    # NEW: add

        if u_is_var and v_is_var:
            B_by_mid[tv].add(tu)
            B_by_mid[tu].add(tv)
            var_adj[tu].add(tv); var_adj[tv].add(tu)

    #  stitching（与原实现一致）
    def new_set_factory(cid: int):
        counter = {"k": 0}
        def _new(prefix: str) -> str:
            counter["k"] += 1
            return f"{prefix}_{cid}_{counter['k']}"
        return _new

    def _shortest_var_type_path(src_t: str, dst_t: str) -> Optional[List[str]]:
        if src_t == dst_t:
            return [src_t]
        q = deque([src_t])
        prev = {src_t: None}
        while q:
            x = q.popleft()
            for y in var_adj.get(x, []):
                if y not in prev:
                    prev[y] = x; q.append(y)
                    if y == dst_t:
                        path = [y]
                        while path[-1] is not None:
                            p = prev[path[-1]]
                            if p is None: break
                            path.append(p)
                        path.reverse()
                        return [src_t] + [n for n in path if n != src_t]
        return None

    shared_tmids = sorted(set(A_by_mid.keys()) & set(B_by_mid.keys()))
    a_only_tmids  = sorted(set(A_by_mid.keys()) - set(B_by_mid.keys()))

    # 预计算 join_coverage（按变量类型统计 stitched 候选集合数量）
    def _join_coverage_for(var_type: str) -> int:
        # 为每个 var_type 简单估算：由 shared_tmids / a_only_tmids 产生的候选数量
        count = 0
        for tmid in shared_tmids:
            if var_type in B_by_mid[tmid]:
                # 每个 anchor 都能通过 mid 产生一个候选集合
                count += len(A_by_mid[tmid])
        if var_type in a_only_tmids:
            count += len(A_by_mid[var_type])
        return count

    join_coverage_map = {t: _join_coverage_for(t) for t in var_types_sorted}

    # 没有变量节点的情况：退化组件
    if not var_types_sorted:
        # Build a stable seed for this component.
        # dict.__hash__ is None (unhashable), so derive from immutable signatures.
        try:
            nodes_sig = tuple(sorted(comp.node_ids))
            # undirected edge signature for stability
            edges_sig = tuple(sorted((min(u, v), max(u, v)) for (u, v, _p) in comp.edges))
            seed = (hash(nodes_sig) ^ hash(edges_sig)) & 1023
        except Exception:
            seed = (id(comp) & 1023)  # fallback, still stable within a run
        set_new = new_set_factory(seed)
        plan_steps = []
        evidence_sets = []
        for tmid in sorted(A_by_mid.keys()):
            for (anchor_id, ta) in sorted(A_by_mid[tmid]):   # NEW: 稳定顺序
                ev = set_new(f"evidence_{tmid}")
                plan_steps.append({"hop": {"type_chain": [ta, tmid], "bind_from": anchor_id, "bind_to": ev}})
                evidence_sets.append(ev)
        component_return = evidence_sets[-1] if evidence_sets else None
        comp_plan = {
            "component_id": 0, "main_type": None, "steps": plan_steps,
            "return": component_return, "hints": {"stitch_keys": shared_tmids, "dangling_tmids": a_only_tmids}
        }
        return [{"component": comp_plan, "rank_hint": {"mode": "evidence", "steps": len(plan_steps)}, "main_type": None}]

    # 针对每一个 main_type 候选产出一个组件方案
    variants: List[Dict[str, Any]] = []
    for mt in var_types_sorted:
        set_new = new_set_factory(hash(mt) & 1023)
        plan_steps: List[Dict[str, Any]] = []
        candidates_by_vt: Dict[str, List[str]] = defaultdict(list)

        # shared mid: anchor->tmid -> tv
        for tmid in shared_tmids:
            anchors_for_mid = sorted(A_by_mid[tmid])   # NEW: 稳定顺序
            tv_types = sorted(B_by_mid[tmid])
            if tmid in feature_types:
                for (anchor_id, ta) in anchors_for_mid:
                    mid_set = set_new(f"feat_{tmid}")
                    plan_steps.append({"hop": {"type_chain": [ta, tmid], "bind_from": anchor_id, "bind_to": mid_set}})
                continue
            total_pairs = len(anchors_for_mid) * max(1, len(tv_types))
            if total_pairs > max_joins_per_mid:
                anchors_for_mid = anchors_for_mid[:max(1, max_joins_per_mid // max(1, len(tv_types)))]
            for (anchor_id, ta) in anchors_for_mid:
                mid_set = set_new(f"set_{tmid}")
                plan_steps.append({"hop": {"type_chain": [ta, tmid], "bind_from": anchor_id, "bind_to": mid_set}})
                for tvt in tv_types:
                    cand_set = set_new(f"cand_{tvt}")
                    plan_steps.append({"hop": {"type_chain": [tmid, tvt], "bind_from": mid_set, "bind_to": cand_set}})
                    candidates_by_vt[tvt].append(cand_set)

        # a-only mid: anchor->tmid (tmid 直接作为候选类型)
        for tmid in a_only_tmids:
            for (anchor_id, ta) in sorted(A_by_mid[tmid]):   # NEW: 稳定顺序
                mid_set = set_new(f"set_{tmid}")
                plan_steps.append({"hop": {"type_chain": [ta, tmid], "bind_from": anchor_id, "bind_to": mid_set}})
                if tmid not in feature_types:
                    candidates_by_vt[tmid].append(mid_set)

        # 把所有非 mt 的候选，尽量通过 var_adj BFS 管道到 mt
        def _pipe_sets_to_main(src_type: str, sets: List[str]) -> List[str]:
            if src_type == mt:
                return sets
            path = _shortest_var_type_path(src_type, mt)
            if not path:
                return []
            out_sets = []
            for s in sets:
                curr = s
                for i in range(len(path)-1):
                    t_from, t_to = path[i], path[i+1]
                    out_set = set_new(f"pipe_{t_from}_to_{t_to}")
                    plan_steps.append({"hop": {"type_chain": [t_from, t_to], "bind_from": curr, "bind_to": out_set}})
                    curr = out_set
                out_sets.append(curr)
            return out_sets

        # 汇聚到 main
        to_main: List[str] = []
        for src_t, sets in list(candidates_by_vt.items()):
            to_main.extend(_pipe_sets_to_main(src_t, sets))

        # 聚合
        component_return = None
        exclude_ids = anchors_of_type.get(mt, [])
        if to_main:
            if len(to_main) == 1 and not exclude_ids:
                component_return = to_main[0]
            else:
                bind_to = f"{mt}_final"
                pp = {"operation": _infer_op_from_question(question), "sets": to_main, "bind_to": bind_to}
                if exclude_ids:
                    pp["exclude"] = exclude_ids
                plan_steps.append({"postprocess": pp})
                component_return = bind_to

        comp_plan = {
            "component_id": 0,
            "main_type": mt,
            "steps": plan_steps,
            "return": component_return,
            "hints": {"stitch_keys": shared_tmids, "dangling_tmids": a_only_tmids}
        }
        variants.append({
            "component": comp_plan,
            "rank_hint": {
                "main_type": mt,
                "degree": int(type_degree.get(mt, 0)),
                "join_coverage": int(join_coverage_map.get(mt, 0)),
                "has_return": bool(component_return),
                "steps": len(plan_steps)
            },
            "main_type": mt
        })
    return variants


# ------------------------------ core planner ----------------------------------
def build_plan(subgraph: Dict[str, Any],
               graph_cfg,
               *,
               question: str = "",
               max_hops: int = 8,
               max_joins_per_mid: int = 512) -> Dict[str, Any]:
    """
    原单计划版本：行为保持与之前一致（用于向后兼容）。
    """
    components = _build_components(subgraph)
    op_hint = _infer_op_from_question(question)
    comp_plans: List[Dict[str, Any]] = []

    feature_types: Set[str] = set(getattr(graph_cfg, "FEATURE_NODE_TYPES", set()) or set())

    for comp_idx, comp in enumerate(components):
        # 使用新组件构建器，但只拿“首个”自动选择（旧逻辑）
        variants = _build_component_variants(comp, graph_cfg=graph_cfg, question=question,
                                             max_joins_per_mid=max_joins_per_mid)
        # 没有变量的退化场景
        if not variants:
            comp_plans.append({
                "component_id": comp_idx, "main_type": None, "steps": [], "return": None, "hints": {"query_op": op_hint}
            })
            continue

        # 旧选择器：使用 _pick_main_type 的结果来定位最佳 main（稳定）
        # 计算 coverage/degree，找与旧逻辑一致的那个
        cand_types = [v["main_type"] for v in variants if v["main_type"]]
        type_degree = {v["main_type"]: v["rank_hint"].get("degree", 0) for v in variants if v["main_type"]}
        join_coverage = {v["main_type"]: v["rank_hint"].get("join_coverage", 0) for v in variants if v["main_type"]}
        chosen = None
        if cand_types:
            auto_mt = _pick_main_type(set(cand_types), type_degree, join_coverage, question=question)
            for v in variants:
                if v["main_type"] == auto_mt:
                    chosen = v
                    break
        if chosen is None:
            chosen = variants[0]

        comp_plan = dict(chosen["component"])
        comp_plan["component_id"] = comp_idx
        comp_plan["hints"]["query_op"] = op_hint
        comp_plans.append(comp_plan)

    plan: Dict[str, Any] = {"components": comp_plans, "combine": None}

    if len(comp_plans) >= 2:
        returns = [(cp["return"], cp["main_type"]) for cp in comp_plans if cp.get("return")]
        unique_types = set(t for (_, t) in returns if t)
        if len(returns) == len(comp_plans) and len(unique_types) == 1:
            top_bind = f"{list(unique_types)[0]}_global_final"
            plan["combine"] = {
                "operation": _infer_op_from_question(question) or "INTERSECT",
                "component_returns": [r for (r, _) in returns],
                "bind_to": top_bind
            }

    plan = make_linear(plan, subgraph=subgraph, graph_cfg=graph_cfg)
    return plan


# ------------------------------ multi planner (NEW) ---------------------------
def build_plans_multi(subgraph: Dict[str, Any],
                      graph_cfg,
                      *,
                      question: str = "",
                      max_hops: int = 8,
                      max_joins_per_mid: int = 512,
                      max_variants: int = 8) -> List[Dict[str, Any]]:
    """
    生成多条候选计划（按 component 逐一枚举 main_type，并做笛卡儿组合），
    每条返回结构：
      {
        "plan": <plan dict with linear>,
        "rank_hints": {"coverage_sum":..., "degree_sum":..., "steps":..., "main_types":[...] }
      }

    - 去重：基于 linear 的“结构签名”。
    - 限流：超过 max_variants 时按 (coverage_sum, degree_sum 以及目标类型名) 稳定截断。
    """
    components = _build_components(subgraph)
    if not components:
        return [{"plan": {"components": [], "combine": None, "linear": []}, "rank_hints": {"steps": 0}}]

    all_variants_per_comp: List[List[Dict[str, Any]]] = []
    for comp in components:
        vs = _build_component_variants(comp, graph_cfg=graph_cfg, question=question,
                                       max_joins_per_mid=max_joins_per_mid)
        # 确保 component_id 连续
        for v in vs:
            v["component"]["component_id"] = len(all_variants_per_comp)
        if not vs:
            # 退化空方案
            vs = [{"component": {"component_id": len(all_variants_per_comp), "main_type": None,
                                 "steps": [], "return": None, "hints": {}},
                   "rank_hint": {"steps": 0}, "main_type": None}]
        all_variants_per_comp.append(vs)

    # 组合（可能指数增长）：做限流
    combos = list(itertools.product(*all_variants_per_comp))

    def score_combo(combo):
        cov = sum(x["rank_hint"].get("join_coverage", 0) for x in combo)
        deg = sum(x["rank_hint"].get("degree", 0) for x in combo)
        steps = sum(len(x["component"].get("steps", []) or []) for x in combo)
        main_types = [x.get("main_type") for x in combo]
        return (-cov, -deg, steps, "/".join([t or "-" for t in main_types]))

    combos_sorted = sorted(combos, key=score_combo)[:max_variants]

    out: List[Dict[str, Any]] = []
    seen_signatures = set()

    for combo in combos_sorted:
        comp_plans = [x["component"] for x in combo]
        plan = {"components": comp_plans, "combine": None}
        # 顶层 combine（与单计划一致）
        returns = [(cp.get("return"), cp.get("main_type")) for cp in comp_plans if cp.get("return")]
        unique_types = set(t for (_, t) in returns if t)
        if len(returns) == len(comp_plans) and len(unique_types) == 1:
            top_bind = f"{list(unique_types)[0]}_global_final"
            plan["combine"] = {
                "operation": _infer_op_from_question(question) or "INTERSECT",
                "component_returns": [r for (r, _) in returns],
                "bind_to": top_bind
            }

        plan = make_linear(plan, subgraph=subgraph, graph_cfg=graph_cfg)

        # 结构签名去重
        def step_sig(s: Dict[str, Any]) -> str:
            if s.get("kind") == "hop":
                chain = "->".join((s.get("hop") or {}).get("type_chain", []))
                return f"H:{chain}|from={s.get('requires')}|to={s.get('produces')}"
            if s.get("kind") == "postprocess":
                pp = s.get("postprocess") or {}
                return f"P:{pp.get('operation')}|sets={pp.get('sets')}"
            if s.get("kind") == "node_feature":
                nf = s.get("node_feature") or {}
                return f"F:{nf.get('id')}:{nf.get('attr')}"
            if s.get("kind") == "retrieve":
                return f"R:{(s.get('retrieve') or {}).get('anchor_id')}"
            return f"X:{s.get('kind')}"

        sig = tuple(step_sig(s) for s in plan.get("linear", []) or [])
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)

        rank_hints = {
            "coverage_sum": sum(x["rank_hint"].get("join_coverage", 0) for x in combo),
            "degree_sum": sum(x["rank_hint"].get("degree", 0) for x in combo),
            "steps": len(plan.get("linear", []) or []),
            "main_types": [x.get("main_type") for x in combo],
        }
        out.append({"plan": plan, "rank_hints": rank_hints})

    # 至少保证有一条
    if not out:
        out = [{"plan": build_plan(subgraph, graph_cfg, question=question, max_hops=max_hops,
                                   max_joins_per_mid=max_joins_per_mid),
                "rank_hints": {"fallback": True}}]
    return out
