#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tot/planner/linear_plan_generator.py

CWQ → Linear Plan（最小原语）+ 结构化 steps（无损对齐）

最小原语（末尾允许 FINISH()）：
  - RETRIEVE("m.xxx")
  - HOP(pred, direction="fwd"|"rev")
  - FILTER(attr, op, value)                   # 时间窗：FILTER(overlap(from,to,[L,R]))
  - ORDER_BY(attr, dir) + TOPK(k)             # ARGMAX/ARGMIN 语法糖 = ORDER_BY + TOPK(1)
  - UNION(A, B) / INTERSECT(A, B)
  - NODE_FEATURE(attr, scope="to"|"mid"|"src")
  - FINISH()

注意：这里只做解析与落盘，不包含执行。
"""
import argparse
import copy
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Set

# ============================== 解析工具 ==============================

NS = "ns:"


REV_PROP_CANDIDATES = [
    Path(__file__).resolve().parent.parent / "ontology" / "reverse_properties.tsv",
    Path(__file__).resolve().parent.parent / "ontology" / "reverse_properties.txt",
    Path(__file__).resolve().parent.parent / "ontology" / "reverse_properties",
]

FB_ROLE_CANDIDATES = [
    Path(__file__).resolve().parent.parent / "ontology" / "fb_roles.tsv",
    Path(__file__).resolve().parent.parent / "ontology" / "fb_roles.txt",
    Path(__file__).resolve().parent.parent / "ontology" / "fb_roles",
]


@lru_cache(maxsize=1)
def _load_reverse_map() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for path in REV_PROP_CANDIDATES:
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    cols = line.split("\t") if "\t" in line else re.split(r"\s+", line)
                    if len(cols) >= 2:
                        a, b = cols[0].strip(), cols[1].strip()
                        if a and b:
                            mapping[a] = b
                            mapping[b] = a
        except OSError:
            continue
        if mapping:
            break
    return mapping


@lru_cache(maxsize=1)
def _projection_prefix_whitelist() -> List[str]:
    raw = os.getenv("PLAN_PROJECT_PREFIX_WHITELIST", "time.event.")
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return parts or ["time.event."]

@lru_cache(maxsize=1)
def _load_property_types() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for path in FB_ROLE_CANDIDATES:
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        mapping[parts[1]] = parts[2]
        except OSError:
            continue
        if mapping:
            break
    return mapping

def _is_literal_property_name(prop: str) -> bool:
    target = _load_property_types().get(prop)
    if not target:
        return False
    target = target.strip()
    if not target:
        return False
    if target == "type.object":
        return False
    return target.startswith("type.")

def unprefix(term: str) -> str:
    term = term.strip()
    return term[len(NS):] if term.startswith(NS) else term

def is_var(tok: str) -> bool:
    return tok.strip().startswith("?")

def is_const(tok: str) -> bool:
    return tok.strip().startswith(NS + "m.")

def is_literal(tok: str) -> bool:
    s = tok.strip()
    return s.startswith('"') and s.endswith('"') or "^^xsd:" in s

TRIPLE_RE = re.compile(
    r"(?P<s>(?:\?[A-Za-z0-9_]+|ns:m\.[A-Za-z0-9_]+))\s+"
    r"(?P<p>ns:[A-Za-z0-9_.]+)\s+"
    r"(?P<o>(?:\?[A-Za-z0-9_]+|ns:m\.[A-Za-z0-9_]+|\".*?\"(?:\^\^xsd:[A-Za-z:]+)?))\s*\."
)

ORDER_RE = re.compile(
    r"ORDER\s+BY\s+(?P<dir>DESC|ASC)?\s*\(?\s*(?:xsd:[A-Za-z_]+\()?(?P<var>\?[A-Za-z0-9_]+)\)?\s*\)?",
    re.I
)
ORDER_LIST_RE = re.compile(r"ORDER\s+BY\s+(?P<body>.+)$", re.I | re.S)
ORDER_KEY_RE = re.compile(
    r"""
    (?:
      (DESC|ASC)\s*\(\s*(?:xsd:[A-Za-z_]+\()?(\?[A-Za-z0-9_]+)\s*\)?
      |
      (\?[A-Za-z0-9_]+)
    )
    """,
    re.I | re.X
)
LIMIT_RE = re.compile(r"LIMIT\s+(?P<n>\d+)", re.I)

WINDOW_FROM_RE = re.compile(
    r"FILTER\s*\(\s*xsd:datetime\(\?(?P<varf>[A-Za-z0-9_]+)\)\s*<=\s*\"(?P<to>[0-9\-:T]+)\"",
    re.I
)
WINDOW_TO_RE = re.compile(
    r"FILTER\s*\(\s*xsd:datetime\(\?(?P<vart>[A-Za-z0-9_]+)\)\s*>=\s*\"(?P<from>[0-9\-:T]+)\"",
    re.I
)

STR_EQ_RE = re.compile(r"FILTER\s*\(\s*str\(\s*(?P<v>\?[A-Za-z0-9_]+)\s*\)\s*=\s*\"(?P<lit>.*?)\"\s*\)", re.I)
NUM_CMP_RE = re.compile(
    r"FILTER\s*\(\s*(?P<v>\?[A-Za-z0-9_]+)\s*(?P<op><=|>=|<|>|=)\s*\"(?P<lit>.*?)\"\^\^xsd:(?P<dtype>[A-Za-z:]+)\s*\)",
    re.I
)
VAR_EQ_RE = re.compile(r"FILTER\s*\(\s*(\?[A-Za-z0-9_]+)\s*=\s*(\?[A-Za-z0-9_]+)\s*\)", re.I)
VAR_NEQ_RE = re.compile(r"FILTER\s*\(\s*(\?[A-Za-z0-9_]+)\s*!=\s*(\?[A-Za-z0-9_]+)\s*\)", re.I)
EXISTS_RE = re.compile(r"FILTER\s*\(\s*EXISTS\s*\{", re.I)
NOT_EXISTS_RE = re.compile(r"FILTER\s*\(\s*NOT\s+EXISTS\s*\{", re.I)


def _split_union_groups(body: str) -> Optional[List[Tuple[str, int, int]]]:
    groups: List[Tuple[str, int, int]] = []
    depth = 0
    start = 0
    i = 0
    n = len(body)
    while i < n:
        c = body[i]
        if c == "{":
            depth += 1
            i += 1
            continue
        if c == "}":
            depth = max(depth - 1, 0)
            i += 1
            continue
        if depth == 0 and body[i:].upper().startswith("UNION"):
            segment = body[start:i]
            segment_stripped = segment.strip()
            if segment_stripped:
                offset = segment.find(segment_stripped)
                seg_start = start + (offset if offset >= 0 else 0)
                seg_end = seg_start + len(segment_stripped)
                groups.append((segment_stripped, seg_start, seg_end))
            i += len("UNION")
            while i < n and body[i].isspace():
                i += 1
            start = i
            continue
        i += 1
    tail = body[start:]
    tail_stripped = tail.strip()
    if tail_stripped:
        offset = tail.find(tail_stripped)
        seg_start = start + (offset if offset >= 0 else 0)
        seg_end = seg_start + len(tail_stripped)
        groups.append((tail_stripped, seg_start, seg_end))
    if len(groups) > 1:
        return groups
    return None


def _strip_braces(block: str) -> str:
    s = block.strip()
    if s.startswith("{") and s.endswith("}"):
        return s[1:-1].strip()
    return s


def parse_order_keys(sparql: str) -> List[Tuple[str, str]]:
    m = ORDER_LIST_RE.search(sparql)
    if not m:
        return []
    body = m.group("body")
    pairs: List[Tuple[str, str]] = []
    for km in ORDER_KEY_RE.finditer(body):
        dir_ = (km.group(1) or "ASC").upper()
        var = km.group(2) or km.group(3)
        if var:
            pairs.append((var, dir_))
    return pairs

def extract_where_block(sparql: str) -> str:
    m = re.search(r"\bWHERE\b", sparql, re.I)
    if not m:
        return ""
    j = sparql.find("{", m.end())
    if j < 0: return ""
    depth = 0
    out = []
    for k in range(j, len(sparql)):
        c = sparql[k]
        if c == "{":
            depth += 1
            if depth == 1:
                continue
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        if depth >= 1:
            out.append(c)
    return "".join(out)


def replace_where_body(sparql: str, new_body: str) -> str:
    m = re.search(r"\bWHERE\b", sparql, re.I)
    if not m:
        return sparql
    start = sparql.find("{", m.end())
    if start < 0:
        return sparql
    depth = 0
    end = None
    for k in range(start, len(sparql)):
        if sparql[k] == "{":
            depth += 1
        elif sparql[k] == "}":
            depth -= 1
            if depth == 0:
                end = k
                break
    if end is None:
        return sparql
    prefix = sparql[: start + 1]
    suffix = sparql[end:]
    body = "\n" + new_body.strip() + "\n"
    return prefix + body + suffix


def extract_filter_block(filter_expr: str) -> str:
    start = filter_expr.find("{")
    if start < 0:
        return ""
    depth = 1
    i = start + 1
    while i < len(filter_expr) and depth > 0:
        if filter_expr[i] == "{":
            depth += 1
        elif filter_expr[i] == "}":
            depth -= 1
        i += 1
    end = i - 1
    if end <= start:
        return ""
    return filter_expr[start + 1:end].strip()

def parse_sparql(sparql: str) -> Dict[str, Any]:
    body = extract_where_block(sparql)
    order_m = ORDER_RE.search(sparql)
    limit_m = LIMIT_RE.search(sparql)
    order_keys = parse_order_keys(sparql)
    union_groups_info = _split_union_groups(body)
    union_ranges = [(start, end) for _, start, end in union_groups_info] if union_groups_info else []
    union_prefix = ""
    union_suffix = ""
    union_group_bodies: Optional[List[str]] = None
    if union_groups_info:
        first_start = union_ranges[0][0]
        last_end = union_ranges[-1][1]
        union_prefix = body[:first_start].strip()
        union_suffix = body[last_end:].strip()
        union_group_bodies = []
        total_groups = len(union_groups_info)
        for idx, (segment, seg_start, seg_end) in enumerate(union_groups_info):
            core = segment
            if idx == 0 and union_prefix and core.startswith(union_prefix):
                core = core[len(union_prefix):].lstrip()
            if idx == total_groups - 1 and union_suffix and core.rstrip().endswith(union_suffix):
                core = core[: -len(union_suffix)].rstrip()
            branch_core = _strip_braces(core)
            pieces = []
            if union_prefix:
                pieces.append(union_prefix)
            pieces.append(branch_core)
            if union_suffix:
                pieces.append(union_suffix)
            branch_body = " ".join(pieces).strip()
            union_group_bodies.append(branch_body)

    triples_top: List[Tuple[str,str,str]] = []
    triples_nested: List[Tuple[str,str,str]] = []
    filters: List[str] = []

    # 标注 FILTER(EXISTS{...}) 内的三元组范围
    idx = 0
    n = len(body)
    nested_ranges: List[Tuple[int,int]] = []
    while True:
        m = re.search(r"FILTER\s*\(\s*(?:NOT\s+EXISTS|EXISTS)\s*\{", body[idx:], re.I)
        if not m: break
        start = idx + m.end()
        depth = 1
        k = start
        while k < n and depth > 0:
            if body[k] == "{": depth += 1
            elif body[k] == "}": depth -= 1
            k += 1
        nested_ranges.append((start, k-1))
        idx = k

    for tm in TRIPLE_RE.finditer(body):
        s, p, o = tm.group("s", "p", "o")
        span = tm.span()
        if union_ranges and any(a <= span[0] and span[1] <= b for a, b in union_ranges):
            continue
        in_nested = any(a <= span[0] and span[1] <= b for (a,b) in nested_ranges)
        if in_nested:
            triples_nested.append((s, unprefix(p), o))
        else:
            triples_top.append((s, unprefix(p), o))

    for fl in re.finditer(r"FILTER\s*\(.*?\)", body, re.S | re.I):
        span = fl.span()
        if union_ranges and any(a <= span[0] and span[1] <= b for a, b in union_ranges):
            continue
        filters.append(fl.group(0))

    order = None
    if order_m:
        order = {"var": order_m.group("var"), "dir": (order_m.group("dir") or "ASC").upper()}

    limit = int(limit_m.group("n")) if limit_m else None
    return {
        "triples_top": triples_top,
        "triples_nested": triples_nested,
        "filters": filters,
        "order": order,
        "order_keys": order_keys,
        "limit": limit,
        "union_groups": union_group_bodies
    }

# ============================== 计划构建（最小原语） ==============================

class PlanBuilder:
    """
    仅改“落盘层”的算子名称与语义；解析/推进规则保持启发式。
    文本 plan 与结构 plan 同步维护，确保无损对齐。
    """
    def __init__(self, item: Dict[str, Any], *, skip_dce: bool = False):
        self.item = item
        self.original_sparql = item.get("sparql", "")
        self.ast = parse_sparql(self.original_sparql)
        self.skip_dce = skip_dce
        self.struct_steps: List[Dict[str, Any]] = []
        self.var_alias: Dict[str, str] = {}    # ?x -> S#
        self.const_alias: Dict[str, str] = {}  # m.xxx -> S#
        self.sid = 0
        # 仅保存候选投影属性，最终从 SELECT 变量最新别名出发
        self.project_attr_override: Optional[str] = None
        # 值变量来源：?sk0 ← (?y, prop)
        self.prop_of_var: Dict[str, Tuple[str,str]] = {}
        for s,p,o in self.ast["triples_top"] + self.ast["triples_nested"]:
            if is_var(s) and is_var(o):
                self.prop_of_var[o] = (s, p)
        self.subject_vars: Set[str] = set()
        for s,_,_ in self.ast["triples_top"] + self.ast["triples_nested"]:
            if is_var(s):
                self.subject_vars.add(self._var_name(s))
        self.non_literal_vars: Set[str] = set()
        for fl in self.ast["filters"]:
            for m in re.finditer(r"isLiteral\s*\(\s*\?([A-Za-z0-9_]+)\s*\)", fl, re.I):
                self.non_literal_vars.add(m.group(1))
        self.literal_object_vars: Set[str] = set()
        for s,p,o in self.ast["triples_top"]:
            if is_var(s) and is_var(o):
                o_name = self._var_name(o)
                if _is_literal_property_name(p) or (
                    o_name not in self.subject_vars and o_name not in self.non_literal_vars
                ):
                    self.literal_object_vars.add(o_name)
        self.deferred_hops: Dict[str, Tuple[str, str, bool]] = {}
        self.order_keys: List[Tuple[str, str]] = list(self.ast.get("order_keys") or [])
        self.order_owner_var: Optional[str] = None
        for ok_var, _ in self.order_keys:
            if ok_var in self.prop_of_var:
                self.order_owner_var = self.prop_of_var[ok_var][0]
                break
        # 集合类型签名追踪（用于 Diff 相容性）
        self.alias_type: Dict[str, Optional[str]] = {}
        self.alias_type_chain: Dict[str, List[str]] = {}
        self.reverse_map = _load_reverse_map()

    # ---------- helpers ----------
    @staticmethod
    def _var_name(tok: Any) -> str:
        if not isinstance(tok, str):
            tok = "" if tok is None else str(tok)
        tok = tok.strip()
        return tok[1:] if tok.startswith("?") else tok

    def _new_set(self) -> str:
        alias = f"S{self.sid}"; self.sid += 1; return alias

    def _emit(
        self,
        op: str,
        args: Dict[str, Any],
        produces: Optional[str],
        requires: List[str],
        helpers: Optional[List[Dict[str, Any]]] = None,
    ):
        payload = {
            "uid": f"s{len(self.struct_steps)}",
            "op": op,
            "args": args,
            "produces": produces,
            "requires": list(requires or []),
        }
        if helpers:
            payload["helpers"] = copy.deepcopy(helpers)
        self.struct_steps.append(payload)

    def _render_plan_text(self) -> str:
        lines: List[str] = []
        for i, st in enumerate(self.struct_steps):
            op = st.get("op")
            args = dict(st.get("args") or {})
            produces = st.get("produces")
            display_op = op
            if op == "HOP":
                pred = args.get("pred")
                direction = (args.get("direction") or "fwd").lower()
                if direction == "rev" and pred in self.reverse_map:
                    pred = self.reverse_map[pred]
                    direction = "fwd"
                display_op = "ForwardHop" if direction == "fwd" else "ReverseHop"
                arg_str = f"{pred}"
            elif op == "FILTER" and args.get("attr") == "overlap":
                a, b, c, d = args["value"]
                arg_str = f"overlap(\"{a}\", \"{b}\", [\"{c}\", \"{d}\"])"
            elif op == "ORDER_BY":
                arg_str = f"\"{args['attr']}\", {args['dir']}"
            elif op == "TOPK":
                arg_str = f"{args['k']}"
            elif op == "RETRIEVE":
                arg_str = f"\"{args['mid']}\""
            elif op in ("UNION", "INTERSECT", "DIFF"):
                sets = args.get("sets") or [args.get("a"), args.get("b")]
                sets = [s for s in sets if s]
                arg_str = ", ".join(sets)
            elif op == "NODE_FEATURE":
                arg_str = f"\"{args['attr']}\", scope={args.get('scope', 'to')}"
            elif op == "FILTER":
                v = str(args["value"]).replace('"', '\\"')
                arg_str = f"\"{args['attr']}\", \"{args['op']}\", \"{v}\""
            else:
                arg_str = ", ".join([f"{k}={v}" for k, v in args.items()])
            line = f"{i}. {display_op}({arg_str})"
            if produces:
                line += f" → {produces}"
            lines.append(line)
        wid = self.item.get("webqsp_ID") or self.item.get("ID") or ""
        head = [f"{wid}：", f"Q: {self.item.get('question','').strip()}", "Plan"]
        return "\n".join(head + lines) + "\n"

    # ---------- emit 最小原语 ----------
    def _emit_retrieve(self, mid: str) -> str:
        if mid in self.const_alias:
            return self.const_alias[mid]
        out = self._new_set()
        self._emit("RETRIEVE", {"mid": mid}, out, [])
        self.const_alias[mid] = out
        self.alias_type.setdefault(out, None)
        self.alias_type_chain.setdefault(out, [])
        return out

    def _emit_hop(self, src_alias: str, pred: str, reverse: bool, bind_var: Optional[str]) -> str:
        if reverse and pred in self.reverse_map:
            pred = self.reverse_map[pred]
            reverse = False
        out = self._new_set()
        target_t = _load_property_types().get(pred)
        prev_chain = list(self.alias_type_chain.get(src_alias) or [])
        new_chain = list(prev_chain)
        if target_t:
            new_chain.append(target_t)
        self.alias_type[out] = target_t or self.alias_type.get(src_alias)
        self.alias_type_chain[out] = new_chain
        self._emit("HOP", {"pred": pred, "direction": ("rev" if reverse else "fwd"), "type_chain": list(new_chain)}, out, [src_alias])
        if bind_var:
            self.var_alias[bind_var] = out
        return out

    def _emit_filter_type(self, on_alias: str, type_mid: str) -> str:
        out = self._new_set()
        self._emit("FILTER", {"attr": "notable_types", "op": "==", "value": type_mid}, out, [on_alias])
        prev_chain = list(self.alias_type_chain.get(on_alias) or [])
        new_chain = prev_chain + [type_mid]
        self.alias_type[out] = type_mid
        self.alias_type_chain[out] = new_chain
        return out

    def _emit_filter_edge(self, on_alias: str, pred: str, mid: str) -> str:
        hop_alias = self._emit_hop(on_alias, pred, False, None)
        out = self._new_set()
        helper_value = mid if isinstance(mid, str) and mid.startswith("ns:") else f"ns:{mid}"
        helper_alias = f"{out}_helper"
        helpers = [{
            "op": "relation_filter",
            "relation": pred,
            "direction": "fwd",
            "value": helper_value,
            "helper_from": on_alias,
            "helper_to": helper_alias,
        }]
        self._emit("FILTER", {"attr": "id", "op": "==", "value": helper_value}, out, [hop_alias], helpers=helpers)
        self.alias_type[out] = self.alias_type.get(on_alias)
        self.alias_type_chain[out] = list(self.alias_type_chain.get(on_alias) or [])
        return out

    def _emit_filter_literal(self, on_alias: str, attr: str, op: str, lit: str) -> str:
        out = self._new_set()
        self._emit("FILTER", {"attr": attr, "op": op, "value": lit}, out, [on_alias])
        self.alias_type[out] = self.alias_type.get(on_alias)
        self.alias_type_chain[out] = list(self.alias_type_chain.get(on_alias) or [])
        return out

    def _emit_order(self, on_alias: str, attr: str, dir_: str) -> str:
        out = self._new_set()
        self._emit("ORDER_BY", {"attr": attr, "dir": dir_.upper()}, out, [on_alias])
        self.alias_type[out] = self.alias_type.get(on_alias)
        self.alias_type_chain[out] = list(self.alias_type_chain.get(on_alias) or [])
        return out

    def _emit_topk_only(self, on_alias: str, top_k: int) -> str:
        out = self._new_set()
        self._emit("TOPK", {"k": int(top_k)}, out, [on_alias])
        self.alias_type[out] = self.alias_type.get(on_alias)
        self.alias_type_chain[out] = list(self.alias_type_chain.get(on_alias) or [])
        return out

    def _emit_filter_overlap(self, on_alias: str, from_prop: str, to_prop: str, w_from: str, w_to: str) -> str:
        out = self._new_set()
        self._emit("FILTER", {"attr":"overlap", "op":"", "value": (from_prop, to_prop, w_from, w_to)}, out, [on_alias])
        self.alias_type[out] = self.alias_type.get(on_alias)
        self.alias_type_chain[out] = list(self.alias_type_chain.get(on_alias) or [])
        return out

    def _emit_union(self, a_alias: str, b_alias: str) -> str:
        out = self._new_set()
        self._emit("UNION", {"a": a_alias, "b": b_alias}, out, [a_alias, b_alias])
        return out

    def _emit_union_sets(self, set_aliases: List[str]) -> str:
        sets = [s for s in set_aliases if s]
        if not sets:
            return self._new_set()
        if len(sets) == 1:
            return sets[0]
        out = self._new_set()
        self._emit("UNION", {"sets": sets}, out, sets)
        types = {self.alias_type.get(s) for s in sets}
        # 多路并集：仅在所有来源类型一致时继承类型，否则保守置为未知
        self.alias_type[out] = list(types)[0] if len(types) == 1 else None
        chains = {tuple(self.alias_type_chain.get(s) or []) for s in sets}
        # 类型链同理：若完全一致则继承，否则记为空链（未知）
        self.alias_type_chain[out] = list(next(iter(chains))) if len(chains) == 1 else []
        return out

    def _emit_intersect_sets(self, set_aliases: List[str]) -> Optional[str]:
        sets = [s for s in set_aliases if s]
        if not sets:
            return None
        if len(sets) == 1:
            return sets[0]
        out = self._new_set()
        self._emit("INTERSECT", {"sets": sets}, out, sets)
        types = {self.alias_type.get(s) for s in sets}
        # 交集：若所有输入类型一致则继承，否则记为未知
        self.alias_type[out] = list(types)[0] if len(types) == 1 else None
        chains = {tuple(self.alias_type_chain.get(s) or []) for s in sets}
        self.alias_type_chain[out] = list(next(iter(chains))) if len(chains) == 1 else []
        return out

    def _emit_diff_sets(self, set_aliases: List[str]) -> Optional[str]:
        sets = [s for s in set_aliases if s]
        if not sets:
            return None
        if len(sets) == 1:
            return sets[0]
        out = self._new_set()
        self._emit("DIFF", {"sets": sets}, out, sets)
        # 差集：沿用被减集合的类型信息
        self.alias_type[out] = self.alias_type.get(sets[0])
        self.alias_type_chain[out] = list(self.alias_type_chain.get(sets[0]) or [])
        return out

    def _emit_node_feature(self, on_alias: str, attr: str, scope: str = "to"):
        self._emit("NODE_FEATURE", {"attr": attr, "scope": scope}, "Ans", [on_alias])
        self._emit("FINISH", {}, None, ["Ans"])

    def _should_defer_hop(self, subj: str, obj: str) -> bool:
        if not self.order_owner_var or self.ast.get("limit") is None:
            return False
        subj_name = self._var_name(subj)
        if subj_name != self._var_name(self.order_owner_var):
            return False
        obj_name = self._var_name(obj)
        if obj_name in self.literal_object_vars:
            return False
        return True

    def _resolve_deferred_hops(self, cur_alias_by_var: Dict[str, str]):
        if not self.deferred_hops:
            return
        progressed = True
        while progressed and self.deferred_hops:
            progressed = False
            for var, (subj, pred, rev) in list(self.deferred_hops.items()):
                subj_alias = cur_alias_by_var.get(subj) or self.var_alias.get(subj)
                if not subj_alias:
                    continue
                out = self._emit_hop(subj_alias, pred, rev, var)
                cur_alias_by_var[var] = out
                self.var_alias[var] = out
                del self.deferred_hops[var]
                progressed = True

    def _make_subquery_sparql(self, body: str) -> str:
        return replace_where_body(self.original_sparql, body)

    def _remap_aliases_in_value(self, val: Any, alias_map: Dict[str, str]):
        if isinstance(val, str):
            return alias_map.get(val, val)
        if isinstance(val, list):
            return [self._remap_aliases_in_value(v, alias_map) for v in val]
        if isinstance(val, dict):
            return {k: self._remap_aliases_in_value(v, alias_map) for k, v in val.items()}
        return val

    def _replay_subplan(self, sub_steps: List[Dict[str, Any]]) -> Tuple[Dict[str, str], Optional[str]]:
        alias_map: Dict[str, str] = {}
        last_alias: Optional[str] = None
        for st in sub_steps:
            op = st.get("op")
            if op in ("FINISH", "NODE_FEATURE"):
                continue
            produces = st.get("produces")
            new_alias = None
            if produces and produces not in ("Ans", None):
                new_alias = self._new_set()
                alias_map[produces] = new_alias
            args = dict(st.get("args") or {})
            args = {k: self._remap_aliases_in_value(v, alias_map) for k, v in args.items()}
            requires = [alias_map.get(r, r) for r in st.get("requires", [])]
            self._emit(op, args, new_alias, requires)
            if new_alias:
                last_alias = new_alias
        if last_alias:
            return alias_map, last_alias
        # 若未直接生产集合，尝试从 NODE_FEATURE 的输入找
        for st in reversed(sub_steps):
            if st.get("op") == "NODE_FEATURE":
                reqs = st.get("requires") or []
                for r in reversed(reqs):
                    mapped = alias_map.get(r)
                    if mapped:
                        return alias_map, mapped
        return alias_map, None

    def _infer_question_bias(self) -> Optional[str]:
        q = (self.item.get("question") or "").lower()
        if any(w in q for w in [" when ", " what year", " what date", "什么时候", "哪一年", "日期"]):
            return "date"
        if any(w in q for w in [" where ", " 哪里", " 哪座", " 哪个地方"]):
            return "place"
        if any(w in q for w in [" who ", " 谁"]):
            return "person"
        return None

    def _looks_like_date_prop(self, prop: str) -> bool:
        s = (prop or "").lower()
        return ("date" in s) or any(s.startswith(pref.lower()) for pref in _projection_prefix_whitelist())

    def _maybe_pick_projection_attr(self, sel_var: Optional[str], order_triplets: List[Tuple[str, str, str]]):
        if not sel_var or not order_triplets:
            return
        owner, first_prop, _ = order_triplets[0]
        if owner == sel_var and (_is_literal_property_name(first_prop) or self._looks_like_date_prop(first_prop)):
            self.project_attr_override = first_prop
            return
        bias = self._infer_question_bias()
        if bias == "date":
            for _, prop, _ in order_triplets:
                if self._looks_like_date_prop(prop):
                    self.project_attr_override = prop
                    return

    # ---------- 主流程 ----------
    def build(self, apply_dce: Optional[bool] = None) -> Tuple[str, List[Dict[str, Any]]]:
        if apply_dce is None:
            apply_dce = not self.skip_dce
        triples = list(self.ast["triples_top"])
        filters = list(self.ast["filters"])
        sel_var: Optional[str] = None
        msel = re.search(r"SELECT\s+DISTINCT\s+(?P<v>\?[A-Za-z0-9_]+)", self.item.get("sparql", ""), re.I)
        if msel:
            sel_var = msel.group("v")

        # 1) 首个常量 RETRIEVE
        consts: List[str] = []
        for s,p,o in triples:
            if is_const(s): consts.append(unprefix(s))
            if is_const(o): consts.append(unprefix(o))
        consts = [c for i,c in enumerate(consts) if c not in consts[:i]]

        cur_alias_by_var: Dict[str, str] = {}
        if consts:
            _ = self._emit_retrieve(consts[0])

        used_triples = set()
        progressed = True

        # 2) 主链推进（HOP/等值/类型过滤）
        while progressed:
            progressed = False
            for idx,(s,p,o) in enumerate(triples):
                if idx in used_triples:
                    continue
                if is_const(s) and is_var(o):
                    src = self._emit_retrieve(unprefix(s))
                    out = self._emit_hop(src, p, False, o)
                    cur_alias_by_var[o] = out
                    used_triples.add(idx); progressed = True; continue

                if is_var(s) and is_const(o):
                    s_alias = cur_alias_by_var.get(s) or self.var_alias.get(s)
                    const_mid = unprefix(o)
                    if s_alias:
                        out = self._emit_filter_edge(s_alias, p, const_mid)
                        cur_alias_by_var[s] = out
                        used_triples.add(idx); progressed = True; continue
                    if const_mid in self.const_alias:
                        src_alias = self.const_alias[const_mid]
                    else:
                        src_alias = self._emit_retrieve(const_mid)
                    out = self._emit_hop(src_alias, p, True, s)
                    cur_alias_by_var[s] = out
                    used_triples.add(idx); progressed = True; continue

                if is_var(s) and is_var(o):
                    if self._var_name(o) in self.literal_object_vars:
                        used_triples.add(idx); progressed = True; continue
                    sa = cur_alias_by_var.get(s) or self.var_alias.get(s)
                    oa = cur_alias_by_var.get(o) or self.var_alias.get(o)
                    if sa and not oa:
                        if self._should_defer_hop(s, o):
                            self.deferred_hops[o] = (s, p, False)
                            used_triples.add(idx); progressed = True; continue
                        out = self._emit_hop(sa, p, False, o)
                        cur_alias_by_var[o] = out
                        used_triples.add(idx); progressed = True; continue
                    if oa and not sa:
                        out = self._emit_hop(oa, p, True, s)
                        cur_alias_by_var[s] = out
                        used_triples.add(idx); progressed = True; continue

                if p == "common.topic.notable_types" and is_var(s) and is_const(o):
                    sa = cur_alias_by_var.get(s) or self.var_alias.get(s)
                    if sa:
                        out = self._emit_filter_type(sa, unprefix(o))
                        cur_alias_by_var[s] = out
                        used_triples.add(idx); progressed = True

        # 3) ORDER（支持多键）；LIMIT 延后应用
        limit = self.ast.get("limit")
        limit_applied = False
        resolved_order: List[Tuple[str, str, str]] = []
        for var, dir_ in self.order_keys:
            if var in self.prop_of_var:
                owner, prop = self.prop_of_var[var]
                resolved_order.append((owner, prop, dir_))
        if resolved_order:
            owner_var = resolved_order[0][0]
            owner_alias = cur_alias_by_var.get(owner_var) or self.var_alias.get(owner_var)
            if owner_alias:
                base_alias = owner_alias
                for _, prop, dir_ in reversed(resolved_order):
                    base_alias = self._emit_order(base_alias, prop, dir_)
                cur_alias_by_var[owner_var] = base_alias
                self.var_alias[owner_var] = base_alias
                self._maybe_pick_projection_attr(sel_var, resolved_order)

        # 排序后处理延迟 HOP
        self._resolve_deferred_hops(cur_alias_by_var)

        # 4) 变量-变量比较（= / ≠）
        for fl in filters:
            m = VAR_EQ_RE.search(fl)
            if not m:
                continue
            v1, v2 = m.group(1), m.group(2)
            a = cur_alias_by_var.get(v1) or self.var_alias.get(v1)
            b = cur_alias_by_var.get(v2) or self.var_alias.get(v2)
            if a and b:
                out = self._emit_intersect_sets([a, b])
                if out:
                    cur_alias_by_var[v1] = out
                    cur_alias_by_var[v2] = out
                    self.var_alias[v1] = out
                    self.var_alias[v2] = out
        for fl in filters:
            m = VAR_NEQ_RE.search(fl)
            if not m:
                continue
            v1, v2 = m.group(1), m.group(2)
            a = cur_alias_by_var.get(v1) or self.var_alias.get(v1)
            b = cur_alias_by_var.get(v2) or self.var_alias.get(v2)
            if a and b:
                ta, tb = self.alias_type.get(a), self.alias_type.get(b)
                ca = tuple(self.alias_type_chain.get(a) or [])
                cb = tuple(self.alias_type_chain.get(b) or [])
                compatible = True
                if ta is not None and tb is not None and ta != tb:
                    compatible = False
                if compatible and ca and cb and ca != cb and not (set(ca) & set(cb)):
                    # 类型链完全不相交时可判定集合不会重叠（即便尾类型缺失也跳过差集）
                    compatible = False
                if compatible:
                    out = self._emit_diff_sets([a, b])
                    if out:
                        cur_alias_by_var[v1] = out
                        self.var_alias[v1] = out

        # EXISTS / NOT EXISTS
        for fl in filters:
            block = ""
            is_not_exists = False
            if EXISTS_RE.search(fl):
                block = extract_filter_block(fl)
            elif NOT_EXISTS_RE.search(fl):
                block = extract_filter_block(fl)
                is_not_exists = True
            if not block:
                continue
            sub_query = self._make_subquery_sparql(block)
            sub_builder = PlanBuilder({"sparql": sub_query, "question": self.item.get("question", "")})
            _, sub_struct = sub_builder.build()
            alias_map, branch_alias = self._replay_subplan(sub_struct)
            if not alias_map and not branch_alias:
                continue
            join_candidates: List[Tuple[str, str, str]] = []
            for var, alias in sub_builder.var_alias.items():
                mapped = alias_map.get(alias)
                if not mapped:
                    continue
                host_alias = cur_alias_by_var.get(var) or self.var_alias.get(var)
                if host_alias:
                    join_candidates.append((var, host_alias, mapped))
            if not join_candidates and branch_alias:
                # fallback：若子 plan 仅产出 branch_alias，则尝试与 SELECT 变量对齐
                sel = re.search(r"SELECT\s+DISTINCT\s+(?P<v>\?[A-Za-z0-9_]+)", sub_query, re.I)
                if sel:
                    var = sel.group("v")
                    host_alias = cur_alias_by_var.get(var) or self.var_alias.get(var)
                    if host_alias and branch_alias:
                        join_candidates.append((var, host_alias, branch_alias))
            if not join_candidates:
                continue
            target_var, host_alias, mapped_alias = join_candidates[0]
            if is_not_exists:
                result_alias = self._emit_diff_sets([host_alias, mapped_alias])
            else:
                result_alias = self._emit_intersect_sets([host_alias, mapped_alias])
            if result_alias:
                cur_alias_by_var[target_var] = result_alias
                self.var_alias[target_var] = result_alias

        # 5) 字面量比较
        for fl in filters:
            m = STR_EQ_RE.search(fl)
            if m and m.group("v") in self.prop_of_var:
                subj, prop = self.prop_of_var[m.group("v")]
                sa = cur_alias_by_var.get(subj) or self.var_alias.get(subj)
                if sa:
                    out = self._emit_filter_literal(sa, prop, "==", m.group("lit"))
                    cur_alias_by_var[subj] = out
        for fl in filters:
            m = NUM_CMP_RE.search(fl)
            if m and m.group("v") in self.prop_of_var:
                subj, prop = self.prop_of_var[m.group("v")]
                sa = cur_alias_by_var.get(subj) or self.var_alias.get(subj)
                if sa:
                    out = self._emit_filter_literal(sa, prop, m.group("op"), m.group("lit"))
                    cur_alias_by_var[subj] = out

        # 6) 时间窗重叠
        from_prop = to_prop = from_owner = to_owner = None
        for s,p,o in self.ast["triples_nested"]:
            if is_var(s) and is_var(o):
                if p.endswith(".from"): from_prop, from_owner = p, s
                elif p.endswith(".to"): to_prop, to_owner = p, s
        w_from = w_to = None
        for fl in filters:
            fm = WINDOW_TO_RE.search(fl)
            if fm: w_from = fm.group("from")
            tm = WINDOW_FROM_RE.search(fl)
            if tm: w_to = tm.group("to")
        if from_prop and to_prop and from_owner and to_owner and (from_owner == to_owner) and w_from and w_to:
            owner_alias = cur_alias_by_var.get(from_owner) or self.var_alias.get(from_owner)
            if owner_alias:
                out = self._emit_filter_overlap(owner_alias, from_prop, to_prop, w_from, w_to)
                cur_alias_by_var[from_owner] = out

        union_result_alias: Optional[str] = None
        union_groups = self.ast.get("union_groups") or []
        if union_groups:
            branch_aliases: List[str] = []
            question = self.item.get("question", "")
            for group in union_groups:
                sub_query = self._make_subquery_sparql(group)
                sub_builder = PlanBuilder({"sparql": sub_query, "question": question}, skip_dce=True)
                _, sub_struct = sub_builder.build(apply_dce=False)
                alias_map, branch_alias = self._replay_subplan(sub_struct)
                if alias_map:
                    for var, alias in sub_builder.var_alias.items():
                        mapped = alias_map.get(alias)
                        if mapped:
                            self.var_alias[var] = mapped
                            cur_alias_by_var[var] = mapped
                if branch_alias:
                    branch_aliases.append(branch_alias)
            if branch_aliases:
                union_result_alias = self._emit_union_sets(branch_aliases)

        # 7) 合并/TopK 延后执行
        if union_result_alias and sel_var:
            cur_alias_by_var[sel_var] = union_result_alias
            self.var_alias[sel_var] = union_result_alias

        if limit and not limit_applied:
            owner_var = self.order_owner_var
            if owner_var:
                owner_alias = cur_alias_by_var.get(owner_var) or self.var_alias.get(owner_var)
                if owner_alias:
                    owner_alias = self._emit_topk_only(owner_alias, limit)
                    cur_alias_by_var[owner_var] = owner_alias
                    self.var_alias[owner_var] = owner_alias
                    limit_applied = True
        if limit and not limit_applied and sel_var:
            base_alias = cur_alias_by_var.get(sel_var) or self.var_alias.get(sel_var)
            if base_alias:
                base_alias = self._emit_topk_only(base_alias, limit)
                cur_alias_by_var[sel_var] = base_alias
                self.var_alias[sel_var] = base_alias
                limit_applied = True

        # 8) 末尾投影
        if sel_var and (sel_var in cur_alias_by_var or sel_var in self.var_alias):
            base = cur_alias_by_var.get(sel_var) or self.var_alias.get(sel_var)
            proj_attr = self.project_attr_override or "name"
            self._emit_node_feature(base, proj_attr, scope="to")
        else:
            base = cur_alias_by_var.get(sel_var) or self.var_alias.get(sel_var) or self._new_set()
            proj_attr = self.project_attr_override or "name"
            self._emit_node_feature(base, proj_attr, scope="to")

        # 9) DCE + 文本渲染
        if apply_dce:
            self._apply_dce()
        plan_text = self._render_plan_text()
        return plan_text, self.struct_steps

    def _apply_dce(self):
        if not self.struct_steps:
            return
        need: Set[str] = set()
        need.add("Ans")
        keep_flags = [False] * len(self.struct_steps)
        for i in range(len(self.struct_steps) - 1, -1, -1):
            st = self.struct_steps[i]
            produces = st.get("produces")
            requires = list(st.get("requires") or [])
            op = st.get("op") or ""
            if produces and produces in need:
                keep_flags[i] = True
                need.discard(produces)
                for r in requires:
                    if r:
                        need.add(r)
            elif op in ("NODE_FEATURE", "FINISH"):
                keep_flags[i] = True
                for r in requires:
                    if r:
                        need.add(r)
        new_steps: List[Dict[str, Any]] = []
        for k, st in enumerate([s for i, s in enumerate(self.struct_steps) if keep_flags[i]]):
            st = dict(st)
            st["uid"] = f"s{k}"
            new_steps.append(st)
        self.struct_steps = new_steps


def generate_minimal_steps_from_sparql(sparql: str, question: Optional[str]=None):
    """便捷函数：返回 (steps, plan_text)"""
    item = {"sparql": sparql, "question": question or ""}
    pb = PlanBuilder(item)
    text, steps = pb.build()
    return steps, text


def _extract_from_requires(step: Dict[str, Any]) -> Optional[str]:
    reqs = step.get("requires") or []
    if isinstance(reqs, list) and reqs:
        return reqs[-1]
    return None


def convert_minimal_to_stage_steps(min_steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    stage_steps: List[Dict[str, Any]] = []
    uid_to_produces: Dict[str, str] = {}
    for st in min_steps or []:
        uid = st.get("uid")
        produces = st.get("produces")
        if uid and produces:
            uid_to_produces[str(uid)] = produces

    def _resolve_ref(ref: Any) -> Any:
        if isinstance(ref, list):
            return [_resolve_ref(r) for r in ref]
        if isinstance(ref, tuple):
            return tuple(_resolve_ref(list(ref)))
        if not isinstance(ref, str):
            return ref
        if ref in uid_to_produces:
            resolved = uid_to_produces[ref]
            if resolved:
                return resolved
        if ref.startswith("ret:"):
            core = ref[4:]
            resolved = uid_to_produces.get(core)
            if resolved:
                return resolved
        if len(ref) >= 2 and ref[0] in {"s", "S"} and ref[1:].isdigit():
            alt = "S" + ref[1:]
            return uid_to_produces.get(ref, alt)
        return ref

    for st in min_steps or []:
        op = (st.get("op") or "").upper()
        uid = st.get("uid")
        produces = st.get("produces")
        requires = list(st.get("requires", []) or [])
        args = st.get("args", {}) or {}
        produces_type = st.get("produces_type")
        helpers = list(st.get("helpers") or [])
        if op == "RETRIEVE":
            stage_steps.append({
                "uid": uid,
                "kind": "retrieve",
                "produces": produces,
                "produces_type": produces_type,
                "requires": [],
                "retrieve": {"anchor_id": args.get("mid")},
            })
        elif op == "HOP":
            if not produces_type:
                tc = args.get("type_chain") or []
                if isinstance(tc, list) and tc:
                    produces_type = tc[-1]
            raw_bind = _extract_from_requires(st) or args.get("from_set")
            stage_steps.append({
                "uid": uid,
                "kind": "hop",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "hop": {
                    "bind_from": _resolve_ref(raw_bind),
                    "rel": args.get("pred"),
                    "reverse": (args.get("direction") or "fwd").lower() == "rev",
                    "k": int(args.get("k", 1)),
                    "type_chain": args.get("type_chain") or [],
                },
            })
        elif op == "FILTER":
            raw_from = args.get("from_set") or _extract_from_requires(st)
            stage_steps.append({
                "uid": uid,
                "kind": "filter",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "filter": {
                    "from_set": _resolve_ref(raw_from),
                    "attr": args.get("attr"),
                    "op": args.get("op"),
                    "value": args.get("value"),
                },
            })
            if helpers:
                stage_steps[-1]["helpers"] = copy.deepcopy(helpers)
        elif op == "ORDER_BY":
            raw_from = args.get("from_set") or _extract_from_requires(st)
            stage_steps.append({
                "uid": uid,
                "kind": "sort",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "sort": {
                    "from_set": _resolve_ref(raw_from),
                    "attr": args.get("attr"),
                    "dir": (args.get("dir") or "ASC").upper(),
                },
            })
        elif op == "TOPK":
            raw_from = args.get("from_set") or _extract_from_requires(st)
            stage_steps.append({
                "uid": uid,
                "kind": "topk",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "topk": {
                    "from_set": _resolve_ref(raw_from),
                    "k": int(args.get("k", 1)),
                },
            })
        elif op == "UNION":
            sets = args.get("sets") or [args.get("a"), args.get("b")]
            stage_steps.append({
                "uid": uid,
                "kind": "union",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "union": {"sets": [_resolve_ref(s) for s in sets if s]},
            })
        elif op == "INTERSECT":
            sets = args.get("sets") or [args.get("a"), args.get("b")]
            stage_steps.append({
                "uid": uid,
                "kind": "intersect",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "intersect": {"sets": [_resolve_ref(s) for s in sets if s]},
            })
        elif op == "DIFF":
            sets = args.get("sets") or [args.get("a"), args.get("b")]
            stage_steps.append({
                "uid": uid,
                "kind": "diff",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "diff": {"sets": [_resolve_ref(s) for s in sets if s]},
            })
        elif op == "NODE_FEATURE":
            raw_id = args.get("id") or args.get("from_set") or _extract_from_requires(st)
            stage_steps.append({
                "uid": uid,
                "kind": "node_feature",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "node_feature": {
                    "id": _resolve_ref(raw_id),
                    "attr": args.get("attr"),
                },
            })
        elif op == "FINISH":
            continue
        else:
            stage_steps.append({
                "uid": uid,
                "kind": op.lower() or "step",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
            })
        if helpers and op != "FILTER":
            stage_steps[-1]["helpers"] = copy.deepcopy(helpers)
    return stage_steps


def generate_linear_steps_from_sparql(sparql: str, question: Optional[str] = None):
    min_steps, plan_text = generate_minimal_steps_from_sparql(sparql, question)
    stage_steps = convert_minimal_to_stage_steps(min_steps)
    return stage_steps, plan_text


# ============================== CLI ==============================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="ComplexWebQuestions json")
    ap.add_argument("--ids", nargs="*", help="仅输出这些 webqsp_ID")
    ap.add_argument("--sample", type=int, default=0, help="随机抽样 N 条（当未提供 --ids 时）")
    ap.add_argument("--out", default="", help="文字 plan 输出文件（默认 stdout）")
    ap.add_argument("--out_json", default="", help="结构化 steps 输出为 JSON（可选）")
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = data
    if args.ids:
        wanted = set(args.ids)
        items = [it for it in data if (it.get("webqsp_ID") in wanted or it.get("webqsp_ID","").split("_")[0] in wanted)]
    elif args.sample and args.sample > 0:
        import random
        items = random.sample(data, min(args.sample, len(data)))

    text_blocks: List[str] = []
    all_struct: Dict[str, List[Dict[str,Any]]] = {}

    for it in items:
        pb = PlanBuilder(it)
        text, struct = pb.build()
        text_blocks.append(text)
        key = it.get("webqsp_ID") or it.get("ID") or f"item_{len(all_struct)}"
        all_struct[key] = struct

    out_text = "\n".join(text_blocks)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(out_text)
        print(f"[Saved] {args.out}")
    else:
        print(out_text)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(all_struct, f, ensure_ascii=False, indent=2)
        print(f"[Saved] {args.out_json}")

if __name__ == "__main__":
    main()
