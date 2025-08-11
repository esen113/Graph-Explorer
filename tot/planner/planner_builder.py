# -*- coding: utf-8 -*-
# tot/planner/planner_builder.py
# -----------------------------------------------------------------------------
"""
Build an executable, predicate-agnostic plan from a schema‑validated subgraph.

Input  (subgraph from subgraph_builder):
  {
    "nodes":   [ {id, name, type, is_variable?, is_anchor?, alias_type?}, ... ],
    "edges":   [ [src_id, dst_id, pred_raw], ... ],
    "anchors": [ node_id, ... ]
  }

Output (plan, per connected component + optional top-level combine):
  {
    "components": [
      {
        "component_id": 0,
        "main_type": "Product",
        "steps": [
          {"hop": {"type_chain": ["Product","Brand"],    "bind_from": "itm:anchor_123", "bind_to": "set_b_1"}},
          {"hop": {"type_chain": ["Brand","Product"],    "bind_from": "set_b_1",        "bind_to": "cand_Product_1"}},
          {"hop": {"type_chain": ["Product","Category"], "bind_from": "itm:anchor_123", "bind_to": "set_c_1"}},
          {"hop": {"type_chain": ["Category","Product"], "bind_from": "set_c_1",        "bind_to": "cand_Product_2"}},
          {"postprocess": {"operation":"INTERSECT",
                           "sets":["cand_Product_1","cand_Product_2"],
                           "bind_to":"Product_final",
                           "exclude":["itm:anchor_123"]}}
        ],
        "return": "Product_final",
        "hints": {"stitch_keys":["Brand","Category"], "query_op":"INTERSECT"}
      }
    ],
    "combine": null  # or {"operation":"INTERSECT","component_returns":[...],"bind_to":"global_final"}
  }

Design principles
-----------------
1) Predicate-agnostic. Only type pairs (from TYPE_CONSTRAINTS) are used.
2) Stitch first: pair Anchor→Tmid and Var→Tmid (shared Tmid) to make a JOIN (two hops).
3) Then intersect/union/diff candidate sets on the same variable type (default INTERSECT).
4) Variable↔Variable edges provide pipelines (type-to-type hops) to move sets between types.
5) Each connected component yields an independent plan.
"""

from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
import logging
import re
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
    """Return True iff *x* denotes an anchor entity id.

    Prefer the subgraph's explicit `is_anchor` flag; fall back to a
    structural heuristic (string with ':' but not ending with ':*').
    """
    if not isinstance(x, str):
        return False
    n = id2node.get(x)
    if n is not None and bool(n.get("is_anchor")):
        return True
    if x.endswith(":*"):
        return False
    return ":" in x

def _infer_op_from_question(q: str) -> str:
    """
    Heuristic: decide INTERSECT / UNION / DIFF from question text.
    Purely optional; default INTERSECT.
    """
    if not q:
        return "INTERSECT"
    ql = q.lower()
    # OR / either
    if re.search(r"\b(either|or|any of)\b", ql):
        return "UNION"
    # EXCEPT / without
    if re.search(r"\b(except|without|other than|but not)\b", ql):
        return "DIFF"
    # both / all / each → intersect
    if re.search(r"\b(both|all|each)\b", ql):
        return "INTERSECT"
    return "INTERSECT"

def _pick_main_type(candidate_types: Set[str],
                    type_degree: Dict[str,int],
                    join_coverage: Dict[str,int],
                    question: str = "") -> Optional[str]:
    """
    Choose a main variable type in a stable manner:
      1) If the question explicitly names a type (exact match, case-insensitive), prefer it.
      2) Max degree (most constraints).
      3) Max join coverage (most stitched candidates).
    """
    if not candidate_types:
        return None
    ql = question.lower() if question else ""
    # 1) textual hint (exact type name presence)
    for t in candidate_types:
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
    # build undirected adjacency
    adj = defaultdict(list)
    for u, v, _ in edges_all:
        adj[u].append(v)
        adj[v].append(u)
    seen = set()
    comps: List[_Component] = []
    for nid in id2node.keys():
        if nid in seen: 
            continue
        # BFS a component
        q = deque([nid]); seen.add(nid)
        cc_nodes = []
        while q:
            x = q.popleft()
            cc_nodes.append(x)
            for y in adj.get(x, []):
                if y not in seen:
                    seen.add(y); q.append(y)
        # collect edges within this component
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
    Convert plan.components[*].steps (hop/postprocess) into linear, executable steps.

    - For every hop whose bind_from 是锚点（anchor id），在其前面显式插入一个 retrieve 步。
    - 每个线性化后的 step 都带有:
        {
          "uid": "c{cid}_..._{idx}",     # 稳定可追踪
          "kind": "retrieve|hop|postprocess",
          "requires": [...],             # 依赖集合/检索产物
          "produces": "<set or ret:anchor_id>",
          "<payload>": { ... },          # 原始 hop/postprocess/retrieve 载荷
          "component_id": cid
        }
    - 生成：
        plan["components"][i]["linear"]  # 每组件线性序列
        plan["linear"]                   # 可选：全局拼接序列（按 component_id 升序）
        （若 plan["combine"] 存在，会在全局 linear 尾部追加一个顶层 postprocess）
    """
    id2node = {n["id"]: n for n in (subgraph or {}).get("nodes", [])}

    def _ensure_list(x: Any) -> List[Any]:
        if x is None:
            return []
        if isinstance(x, (list, tuple)):
            return list(x)
        return [x]

    def _anchor_keyword(aid: str) -> str:
        """用于 RetrieveNode 的可读 keyword。优先用节点 name；无则退回 id 尾部。"""
        n = id2node.get(aid) or {}
        name = n.get("name")
        if isinstance(name, str) and name.strip():
            return name
        # 通用回退：取冒号后的部分，替换下划线为空格
        return (aid.split(":", 1)[-1] if ":" in aid else aid).replace("_", " ")

    produced_types: Dict[str, Optional[str]] = {}

    def _resolve_type(name: str) -> Optional[str]:
        # ret:aid / anchor id / previous set name
        if not isinstance(name, str):
            return None
        if name.startswith("ret:"):
            aid = name[4:]
            n = id2node.get(aid)
            if n:
                return _canon_type(n.get("type", ""))
            return None
        if name in id2node:
            n = id2node.get(name)
            if n:
                return _canon_type(n.get("type", ""))
        return produced_types.get(name)

    global_linear: List[Dict[str, Any]] = []

    for comp in sorted(plan.get("components", []), key=lambda c: c.get("component_id", 0)):
        cid = comp.get("component_id", 0)
        comp_linear: List[Dict[str, Any]] = []
        step_idx = 0
        ret_idx = 0

        for st in comp.get("steps", []) or []:
            # ---------- hop ----------
            if "hop" in st:
                hf = st["hop"]
                bind_from = hf.get("bind_from")
                requires: List[str] = []
                # 支持 list / str 两种 bind_from（通用）
                from_list = _ensure_list(bind_from)

                if insert_retrieve:
                    anchor_reqs: List[str] = []
                    non_anchor_reqs: List[str] = []
                    for frm in from_list:
                        if isinstance(frm, str) and _is_anchor_id(frm, id2node):
                            step = {
                                "uid": f"c{cid}_ret_{ret_idx}",
                                "kind": "retrieve",
                                "requires": [],
                                "produces": f"ret:{frm}",
                                "retrieve": {
                                    "anchor_id": frm,
                                    "keyword": _anchor_keyword(frm)
                                },
                                "component_id": cid
                            }
                            node = id2node.get(frm) or {}
                            real_id = node.get("id")
                            if real_id:
                                step["retrieve"]["anchor_id"] = real_id
                                step["retrieve"]["keyword"] = real_id
                            comp_linear.append(step)
                            produced_types[f"ret:{frm}"] = _resolve_type(frm)
                            ret_idx += 1
                            anchor_reqs.append(f"ret:{frm}")
                        else:
                            # 非锚点（通常是上一步产物集合名）
                            if isinstance(frm, str):
                                non_anchor_reqs.append(frm)
                    requires = anchor_reqs + non_anchor_reqs
                else:
                    requires = [x for x in from_list if isinstance(x, str)]
                requires_typed = [{"id": r, "type": _resolve_type(r)} for r in requires]
                tc = _ensure_list(hf.get("type_chain"))
                produces_name = hf.get("bind_to")
                produces_type = _canon_type(tc[-1]) if tc else None

                # ===== (NEW) 特征边改写：把 Hop(实→伪) 改写为 NodeFeature / Scan =====
                is_feat_edge = False
                feat_attr = None
                if graph_cfg and len(tc) == 2:
                    finfo = _feature_edge_info(graph_cfg, tc[0], tc[1])
                    if finfo and finfo.get("attr"):
                        is_feat_edge = True
                        feat_attr = finfo["attr"]

                if is_feat_edge:
                    # 找到“已绑定的锚点 ID”（ret:<aid>）优先改写为 node_feature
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
                                "node_feature": {"id": real_id, "attr": feat_attr, "owner_type": _canon_type(tc[0])},
                                "component_id": cid
                            })
                            produced_types[f"feat:{feat_attr}@{real_id}"] = _canon_type(tc[-1])
                            step_idx += 1
                        # 特征边不再发 Hop
                        continue
                    else:
                        # 源是集合：不发无效 Hop，产出扫描提示步，运行期对前 K 个做 NodeFeature 以便过滤
                        scan_from = hf.get("bind_from")
                        comp_linear.append({
                            "uid": f"c{cid}_nfs_{step_idx}",
                            "kind": "node_feature_scan",
                            "requires": _ensure_list(scan_from),
                            "requires_typed": [{"id": r, "type": _resolve_type(r)} for r in _ensure_list(scan_from)],
                            "produces": f"scan:{feat_attr}@{hf.get('bind_to') or _ensure_list(scan_from)[0]}",
                            "node_feature_scan": {
                                "from_set": scan_from,
                                "attr": feat_attr,
                                "owner_type": _canon_type(tc[0]),
                                "topk": feature_nf_limit
                            },
                            "component_id": cid
                        })
                        produced_types[f"scan:{feat_attr}@{hf.get('bind_to') or _ensure_list(scan_from)[0]}"] = _canon_type(tc[-1])
                        step_idx += 1
                        continue
                # ===== (END NEW) =====

                comp_linear.append({
                    "uid": f"c{cid}_s{step_idx}",
                    "kind": "hop",
                    "requires": requires,
                    "requires_typed": requires_typed,
                    "produces": produces_name,
                    "hop": hf,
                    "component_id": cid
                })
                produced_types[produces_name] = produces_type
                step_idx += 1
                continue

            # ---------- postprocess ----------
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
                    "postprocess": pp,
                    "component_id": cid
                })
                produced_types[produces_name] = produces_type
                step_idx += 1
                continue

            # 其它类型（将来扩展）直接原样塞入，至少带上 kind/uid，保持线性不丢步
            kind = next((k for k in ("retrieve","hop","postprocess") if k in st), "noop")
            comp_linear.append({
                "uid": f"c{cid}_x_{step_idx}",
                "kind": kind,
                "requires": [],
                "requires_typed": [],
                "produces": None,
                **st,
                "component_id": cid
            })
            step_idx += 1

        # 组件内先做一次本地去重，保持组件可独立执行
        comp_linear = _dedup_steps(comp_linear, id2node)
        comp["linear"] = comp_linear
        if flatten:
            global_linear.extend(comp_linear)

    # 顶层 combine（若存在）：在全局 linear 末尾追加一个 postprocess
    if include_combine and plan.get("combine"):
        cb = plan["combine"]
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
            "postprocess": cb,
            "component_id": None
        })
        produced_types[produces_name] = produces_type

    if flatten:
        # 全局线性序列再做一次去重（不回写组件，保持组件内依赖闭合）
        global_linear = _dedup_steps(global_linear, id2node)
        plan["linear"] = global_linear
    else:
        plan["linear"] = []
    return plan


# ------------------------------ core planner ----------------------------------
def build_plan(subgraph: Dict[str, Any],
               graph_cfg,
               *,
               question: str = "",
               max_hops: int = 8,
               max_joins_per_mid: int = 512) -> Dict[str, Any]:
    """
    Turn a subgraph JSON (predicate-agnostic) into an executable Plan JSON.

    Args:
      subgraph: dict with nodes/edges/anchors from subgraph_builder
      graph_cfg: module/dict exposing TYPE_CONSTRAINTS (used only for safety if needed)
      question: raw question string (optional; only used to infer AND/OR/DIFF)
      max_hops: safety valve for long pipelines across variable types
      max_joins_per_mid: cap to avoid explosion when many anchors & variables share a Tmid

    Returns:
      plan: dict as documented in the module docstring.
    """
    components = _build_components(subgraph)
    op_hint = _infer_op_from_question(question)

    comp_plans: List[Dict[str, Any]] = []

    # feature 类型集合（没有则为空集）
    feature_types: Set[str] = set(getattr(graph_cfg, "FEATURE_NODE_TYPES", set()) or set())

    for comp_idx, comp in enumerate(components):
        plan_steps: List[Dict[str, Any]] = []
        hints: Dict[str, Any] = {"query_op": op_hint}

        # --- index by type / role ---
        id2node = comp.id2node
        var_ids: Set[str] = set(i for i in comp.node_ids if _is_var(id2node[i]))
        anchor_ids: Set[str] = set(i for i in comp.node_ids if _is_anchor(id2node[i]))
        anchors_of_type = defaultdict(list)
        for aid in comp.anchors:
            t = _node_type(id2node[aid]); anchors_of_type[t].append(aid)

        # Variable types present in this component (set of canonical names)
        var_types: Set[str] = set(_node_type(id2node[i]) for i in var_ids)
        # 伪类型不参与“主变量类型”竞争
        var_types = {t for t in var_types if t not in feature_types}

        # Degree per variable type (count of incident edges to nodes of that type)
        type_degree = defaultdict(int)
        for u, v, _ in comp.edges:
            if u in var_ids:
                type_degree[_node_type(id2node[u])] += 1
            if v in var_ids:
                type_degree[_node_type(id2node[v])] += 1

        # ---- classify edges into A / B / C (anchor→mid / var→mid / var↔var) ----
        # Buckets for stitching
        # A_by_mid[Tmid] -> list of (anchor_id, anchor_type)
        # B_by_mid[Tmid] -> set of variable types {Tv}
        A_by_mid: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        B_by_mid: Dict[str, Set[str]] = defaultdict(set)

        # Variable-type adjacency for pipelines (C edges)
        var_adj: Dict[str, Set[str]] = defaultdict(set)

        for u, v, _ in comp.edges:
            nu, nv = id2node[u], id2node[v]
            tu, tv = _node_type(nu), _node_type(nv)
            u_is_var, v_is_var = _is_var(nu), _is_var(nv)
            u_is_anc, v_is_anc = _is_anchor(nu), _is_anchor(nv)

            # A: anchor <-> variable ⇒ mid = variable type
            if u_is_anc and v_is_var:
                A_by_mid[tv].append((u, tu))
            if v_is_anc and u_is_var:
                A_by_mid[tu].append((v, tv))

            # B: variable <-> variable ⇒ each side can be Tv or Tmid for the other
            if u_is_var and v_is_var:
                B_by_mid[tv].add(tu)  # mid=v ⇒ Tv=u
                B_by_mid[tu].add(tv)  # mid=u ⇒ Tv=v
                var_adj[tu].add(tv); var_adj[tv].add(tu)

        # ---- stitching: for each shared Tmid, produce 2-hop JOINs ---------------
        set_counter = 0
        def new_set(prefix: str) -> str:
            nonlocal set_counter
            set_counter += 1
            return f"{prefix}_{comp_idx}_{set_counter}"

        candidates_by_vartype: Dict[str, List[str]] = defaultdict(list)
        stitch_keys: List[str] = []

        shared_tmids = sorted(set(A_by_mid.keys()) & set(B_by_mid.keys()))
        hints["stitch_keys"] = shared_tmids

        for tmid in shared_tmids:
            stitch_keys.append(tmid)
            anchors_for_mid = A_by_mid[tmid]
            tv_types = sorted(B_by_mid[tmid])
            # ★ 若 Tmid 是“伪类型”（feature），只保留 Anchor→Tmid 这跳（稍后线性化改写为 NodeFeature），
            #   不通过该 Tmid 向其它变量类型扩张
            if tmid in feature_types:
                for (anchor_id, ta) in anchors_for_mid:
                    mid_set = new_set(f"feat_{tmid}")
                    plan_steps.append({
                        "hop": {"type_chain": [ta, tmid], "bind_from": anchor_id, "bind_to": mid_set}
                    })
                continue
            # Cap to avoid explosion
            total_pairs = len(anchors_for_mid) * max(1, len(tv_types))
            if total_pairs > max_joins_per_mid:
                logger.warning("[plan_builder] shared Tmid='%s' combinations=%d > cap=%d; sampling anchors",
                               tmid, total_pairs, max_joins_per_mid)
                anchors_for_mid = anchors_for_mid[:max(1, max_joins_per_mid // max(1,len(tv_types)))]

            for (anchor_id, ta) in anchors_for_mid:
                # (1) Anchor(Ta) -> Tmid
                mid_set = new_set(f"set_{tmid}")
                plan_steps.append({
                    "hop": {"type_chain": [ta, tmid], "bind_from": anchor_id, "bind_to": mid_set}
                })
                # (2) Tmid -> Tv (each Tv on B side)
                for tvt in tv_types:
                    cand_set = new_set(f"cand_{tvt}")
                    plan_steps.append({
                        "hop": {"type_chain": [tmid, tvt], "bind_from": mid_set, "bind_to": cand_set}
                    })
                    candidates_by_vartype[tvt].append(cand_set)

        # ---- dangling A-only constraints (record as candidates on that mid) -----
        a_only_tmids = sorted(set(A_by_mid.keys()) - set(B_by_mid.keys()))
        hints["dangling_tmids"] = a_only_tmids
        for tmid in a_only_tmids:
            for (anchor_id, ta) in A_by_mid[tmid]:
                mid_set = new_set(f"set_{tmid}")
                plan_steps.append({
                    "hop": {"type_chain": [ta, tmid], "bind_from": anchor_id, "bind_to": mid_set}
                })
                # 伪类型不作为候选集合
                if tmid in feature_types:
                    continue
                # 否则：Treat as a candidate set on that type (Tmid behaves like Tv here)
                candidates_by_vartype[tmid].append(mid_set)

        # ---- pick main variable type -------------------------------------------
        # join coverage = how many stitched candidate sets exist for that type
        join_coverage = {t: len(candidates_by_vartype.get(t, [])) for t in var_types}
        main_type = _pick_main_type(var_types, type_degree, join_coverage, question=question)
        hints["main_type_candidates"] = sorted(var_types)
        hints["main_type"] = main_type

        # ---- if non-main candidates exist, pipeline them to main via var_adj ----
        def _shortest_var_type_path(src_t: str, dst_t: str) -> Optional[List[str]]:
            """BFS on variable-type graph. Returns list like [src, ..., dst]."""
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
                            # reconstruct
                            path = [y]
                            while path[-1] is not None:
                                p = prev[path[-1]]
                                if p is None: break
                                path.append(p)
                            path.reverse()
                            return [src_t] + [n for n in path if n != src_t]
            return None

        if main_type:
            to_add_for_main: List[str] = []
            for src_type, sets in list(candidates_by_vartype.items()):
                if src_type == main_type:
                    continue
                # try to pipeline src_type → main_type
                path = _shortest_var_type_path(src_type, main_type)
                if not path:
                    hints.setdefault("unmapped_candidates", {})[src_type] = len(sets)
                    continue
                # build hops along the path
                for s in sets:
                    curr = s
                    for i in range(len(path)-1):
                        t_from, t_to = path[i], path[i+1]
                        out_set = new_set(f"pipe_{t_from}_to_{t_to}")
                        plan_steps.append({
                            "hop": {"type_chain": [t_from, t_to], "bind_from": curr, "bind_to": out_set}
                        })
                        curr = out_set
                    to_add_for_main.append(curr)
            # register piped sets
            if to_add_for_main:
                candidates_by_vartype.setdefault(main_type, []).extend(to_add_for_main)

        # ---- aggregate on main type (default INTERSECT) ------------------------
        component_return: Optional[str] = None
        if main_type and candidates_by_vartype.get(main_type):
            op = op_hint or "INTERSECT"
            sets_main = candidates_by_vartype[main_type]
            # Exclude anchors that share the same type as main_type
            exclude_ids = anchors_of_type.get(main_type, [])
            if len(sets_main) == 1 and not exclude_ids:
                # single set, no exclusion → no postprocess needed
                component_return = sets_main[0]
            else:
                bind_to = f"{main_type}_final"
                pp = {"operation": op, "sets": sets_main, "bind_to": bind_to}
                if exclude_ids:
                    pp["exclude"] = exclude_ids
                plan_steps.append({"postprocess": pp})
                component_return = bind_to

        # ---- if no variable present or nothing to return → evidence/path mode ---
        if not component_return:
            # Best-effort: turn each anchor→variable edge into a 1-hop evidence set
            evidence_sets = []
            for tmid in sorted(A_by_mid.keys()):
                for (anchor_id, ta) in A_by_mid[tmid]:
                    ev = new_set(f"evidence_{tmid}")
                    plan_steps.append({
                        "hop": {"type_chain": [ta, tmid], "bind_from": anchor_id, "bind_to": ev}
                    })
                    evidence_sets.append(ev)
            # If nothing at all, just return empty
            if evidence_sets:
                component_return = evidence_sets[-1]  # last set as a placeholder
            else:
                component_return = None

        comp_plans.append({
            "component_id": comp_idx,
            "main_type": main_type,
            "steps": plan_steps,
            "return": component_return,
            "hints": hints
        })

    # ---------------- top-level combine across components -----------------------
    plan: Dict[str, Any] = {"components": comp_plans, "combine": None}

    if len(comp_plans) >= 2:
        # If all components return same-type sets, we can combine (default INTERSECT).
        returns = [(cp["return"], cp["main_type"]) for cp in comp_plans if cp.get("return")]
        unique_types = set(t for (_, t) in returns if t)
        if len(returns) == len(comp_plans) and len(unique_types) == 1:
            top_bind = f"{list(unique_types)[0]}_global_final"
            plan["combine"] = {
                "operation": _infer_op_from_question(question) or "INTERSECT",
                "component_returns": [r for (r, _) in returns],
                "bind_to": top_bind
            }

    # === 新增：生成 linear（含显式 retrieve + 特征边改写）===
    plan = make_linear(plan, subgraph=subgraph, graph_cfg=graph_cfg)

    return plan
