# -*- coding: utf-8 -*-
"""
sql2linear_pipeline.py — SPARQL 原生线性 plan + “极简 Gate” 可见 plan（8 原语）

你会得到两套 plan：
  • L2_native_plan_text : 原生 SPARQL 线性 plan（无语义改写、保真核对）
  • plan_text           : “可见 8 函数”plan（可执行/可读）

特性/规则：
  - 支持 ns:m.* 与 ns:g.* 常量
  - Property Path 的 ^ 与 / 静态展开；顶层 UNION + 后缀约束反分配
  - EXISTS / NOT EXISTS → 半/反连接（不再 gate）
  - 识别 “NOT EXISTS || EXISTS” 时间窗 → FILTER("overlap", (from,to,L,R))
  - ORDER BY … LIMIT 支持跨跳键（BFS 到 owner 再回流）
  - FILTER (?x != ns:CONST) → 合流后全局一次 DIFF（常量池复用）
  - var!=var 默认不 gate（ignore_var_neq=True）；如需严格可置 False
  - 仅对 Path 的 | ? * + gate（^ 与 / 已展开）
  - 末尾带轻量 COUNT 标记（答案阶段渲染用；不引入新原语）

依赖：Python 3.9+（无需第三方包）
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple, Set
import copy
import os

from .linear_plan_generator import (
    convert_minimal_to_stage_steps,
    _load_property_types as _lp_load_property_types,
    _load_reverse_map,
)
import re
import collections

# ==============================
# 0) 目录/渲染辅助
# ==============================
def _default_reverse_map() -> Dict[str, str]:
    return dict(_load_reverse_map())


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


COLLAPSE_TYPE_FILTERS = _env_flag("TOT_PLAN_COLLAPSE_HELPERS", False)
_TYPE_RELATION_WHITELIST = {
    "common.topic.notable_types",
    "type.object.type",
}


def _step_uses_alias(step: Step, alias: str) -> bool:
    if not alias:
        return False
    if alias in (step.requires or []):
        return True
    for val in (step.args or {}).values():
        if val == alias:
            return True
        if isinstance(val, list) and alias in val:
            return True
    return False


def _fold_type_filter_steps(steps: List[Step]) -> List[Step]:
    if not COLLAPSE_TYPE_FILTERS:
        return steps

    folded: List[Step] = []
    i = 0
    n = len(steps)
    while i < n:
        step = steps[i]
        if (
            i + 3 < n
            and step.op == "HOP"
            and step.args.get("direction", "fwd").lower() == "fwd"
            and step.args.get("pred") in _TYPE_RELATION_WHITELIST
        ):
            hop_step = step
            filter_step = steps[i + 1]
            back_step = steps[i + 2]
            intersect_step = steps[i + 3]

            if not (
                filter_step.op == "FILTER"
                and back_step.op == "HOP"
                and back_step.args.get("direction", "fwd").lower() == "rev"
                and back_step.args.get("pred") == hop_step.args.get("pred")
                and intersect_step.op == "INTERSECT"
            ):
                folded.append(copy.deepcopy(step))
                i += 1
                continue

            base_alias = hop_step.requires[-1] if hop_step.requires else None
            if not base_alias:
                folded.append(copy.deepcopy(step))
                i += 1
                continue

            intersect_sets = intersect_step.args.get("sets") or []
            if base_alias not in intersect_sets or back_step.produces not in intersect_sets:
                folded.append(copy.deepcopy(step))
                i += 1
                continue

            filter_value = filter_step.args.get("value")
            if not isinstance(filter_value, str):
                folded.append(copy.deepcopy(step))
                i += 1
                continue

            # 确保后续步骤不再依赖中间集合，否则跳过折叠
            consumed_aliases = {
                hop_step.produces,
                filter_step.produces,
                back_step.produces,
            }
            future_steps = steps[i + 4 :]
            if any(
                alias
                and any(_step_uses_alias(s, alias) for s in future_steps)
                for alias in consumed_aliases
            ):
                folded.append(copy.deepcopy(step))
                i += 1
                continue

            hop_direction = hop_step.args.get("direction", "fwd").lower()
            helper = {
                "op": "relation_filter",
                "relation": hop_step.args.get("pred"),
                "direction": "rev" if hop_direction == "rev" else "fwd",
                "value": filter_value if filter_value.startswith("ns:") else f"ns:{filter_value}",
            }

            folded.append(copy.deepcopy(hop_step))

            new_filter = Step(
                op="FILTER",
                args={
                    "from_set": base_alias,
                    "attr": filter_step.args.get("attr"),
                    "op": filter_step.args.get("op"),
                    "value": filter_value,
                },
                produces=intersect_step.produces,
                requires=[base_alias],
                helpers=[helper],
            )
            folded.append(new_filter)
            i += 4
            continue

        folded.append(copy.deepcopy(step))
        i += 1

    for idx, step in enumerate(folded):
        step.uid = f"s{idx}"
    return folded


@dataclass
class GraphCatalog:
    reverse_map: Dict[str, str] = field(default_factory=_default_reverse_map)  # 渲染 ReverseHop → ForwardHop
    type_predicate: str = "common.topic.notable_types"
    name_predicate: str = "type.object.name"

# ==============================
# 1) 轻量 SPARQL AST（覆盖 WebQSP 常见结构 + 顶层 UNION）
# ==============================
SPARQL_VAR_RE = re.compile(r"\?[A-Za-z0-9_]+")
# 支持 ns:m.* 与 ns:g.*
TRIPLE_RE = re.compile(
    r"(?P<s>(?:\?[A-Za-z0-9_]+|ns:(?:m|g)\.[A-Za-z0-9_]+))\s+"
    r"(?P<p>ns:[A-Za-z0-9_.]+)\s+"
    r"(?P<o>(?:\?[A-Za-z0-9_]+|ns:(?:m|g)\.[A-Za-z0-9_]+|\".*?\"(?:@[A-Za-z\-]+|\^\^xsd:[A-Za-z:]+)?))\s*\."
)

@dataclass
class FilterAST:
    kind: str     # "exists" | "not_exists" | "raw"
    payload: Any  # SparqlAST | str

@dataclass
class SparqlAST:
    triples: List[Tuple[str,str,str]]
    optionals: List["SparqlAST"]
    minus: List["SparqlAST"]
    binds: List[Tuple[str,str]]
    values: Dict[str, List[str]]
    filters: List[FilterAST]
    order: List[Tuple[str,str]]        # [(expr_text, "ASC|DESC")]
    limit: Optional[int]
    select_vars: List[str]
    distinct: bool
    unions: List["SparqlAST"]          # 顶层 UNION 的各分支（若非 union，则为空）

def _extract_block(body: str, start_idx: int) -> Tuple[str, int]:
    assert body[start_idx] == "{"
    depth, i, n = 1, start_idx + 1, len(body)
    out = []
    while i < n and depth > 0:
        c = body[i]
        if c == "{": depth += 1
        elif c == "}": depth -= 1
        if depth > 0: out.append(c)
        i += 1
    return "".join(out), i

def _extract_where_body(sparql: str) -> str:
    m = re.search(r"\bWHERE\b", sparql, re.I)
    if not m: return ""
    j = sparql.find("{", m.end())
    if j < 0: return ""
    inside, _ = _extract_block(sparql, j)
    return inside

# ----- 顶层 UNION 切分 + 尾随约束分发 -----
def _split_union_sections(where_body: str) -> Tuple[List[str], str, str]:
    """
    检测顶层 {…} UNION {…} 模式，返回 (blocks, tail)。
    若无顶层 UNION，则返回 ([], 原始 where_body)。
    tail 表示最后一个分支后仍位于同一层级的约束，需要并入每个分支。
    """
    def _skip_ws_and_comments(pos: int) -> int:
        n_inner = len(where_body)
        i_inner = pos
        while i_inner < n_inner:
            ch = where_body[i_inner]
            if ch.isspace():
                i_inner += 1
                continue
            if ch == "#":
                while i_inner < n_inner and where_body[i_inner] not in {"\n", "\r"}:
                    i_inner += 1
                continue
            break
        return i_inner

    i, n = 0, len(where_body)
    blocks: List[str] = []
    saw_union = False
    prefix = ""
    first_block_seen = False

    while True:
        i = _skip_ws_and_comments(i)
        if i >= n:
            break
        if where_body[i] != "{":
            if not blocks:
                next_brace = where_body.find("{", i)
                if next_brace < 0:
                    break
                prefix = where_body[:next_brace].strip()
                i = next_brace
                continue
            tail = where_body[i:].strip()
            return (blocks, prefix, tail) if saw_union and len(blocks) >= 2 else ([], "", where_body)

        if not first_block_seen:
            prefix = where_body[:i].strip()
            first_block_seen = True
        blk, j = _extract_block(where_body, i)
        blocks.append(blk)
        i = j

        i = _skip_ws_and_comments(i)
        if i >= n:
            break

        if where_body[i:i+5].upper() == "UNION":
            saw_union = True
            i += 5
            continue

        tail = where_body[i:].strip()
        return (blocks, prefix, tail) if saw_union and len(blocks) >= 2 else ([], "", where_body)

    if saw_union and len(blocks) >= 2:
        tail = where_body[_skip_ws_and_comments(i):].strip() if i < n else ""
        return blocks, prefix, tail

    return [], "", where_body

# ----- Property Path（/^ 与 /）的最小静态展开 -----
_TP_WITH_PATH = re.compile(
    r"(?P<s>(?:\?[A-Za-z0-9_]+|ns:(?:m|g)\.[A-Za-z0-9_]+))\s+"
    r"(?P<p>(?:\^?ns:[A-Za-z0-9_.]+)(?:/(?:\^?ns:[A-Za-z0-9_.]+))*)\s+"
    r"(?P<o>(?:\?[A-Za-z0-9_]+|ns:(?:m|g)\.[A-Za-z0-9_]+|\".*?\"(?:@[A-Za-z\-]+|\^\^xsd:[A-Za-z:]+)?))\s*\."
)

def _expand_paths_basic(where_body: str) -> str:
    counter = 0
    out_lines = []
    i = 0
    n = len(where_body)
    while i < n:
        m = _TP_WITH_PATH.search(where_body, i)
        if not m:
            out_lines.append(where_body[i:])
            break
        out_lines.append(where_body[i:m.start()])
        s = m.group("s").strip()
        o = m.group("o").strip()
        p = m.group("p").strip()
        toks = p.split("/")
        has_hat = any(t.startswith("^") for t in toks)
        if len(toks) == 1 and not has_hat:
            out_lines.append(m.group(0))
            i = m.end()
            continue
        prev = s
        for j, t in enumerate(toks):
            is_last = (j == len(toks) - 1)
            if t.startswith("^"):
                pred = t[1:]
                obj = o if is_last else f"?_pp{counter}"; counter += (0 if is_last else 1)
                out_lines.append(f"{obj} {pred} {prev} . ")
                prev = obj
            else:
                pred = t
                obj = o if is_last else f"?_pp{counter}"; counter += (0 if is_last else 1)
                out_lines.append(f"{prev} {pred} {obj} . ")
                prev = obj
        i = m.end()
    return "".join(out_lines)

def parse_synthetic_where(inner: str) -> "SparqlAST":
    return parse_sparql(f"SELECT ?x WHERE {{{inner}}}")

def parse_sparql(s: str) -> SparqlAST:
    where = _extract_where_body(s)
    # 先把 /^ 与 / 做静态展开
    where = _expand_paths_basic(where)
    union_blocks, union_prefix, union_tail = _split_union_sections(where)

    if len(union_blocks) >= 2:
        order = []
        mo = re.search(r"ORDER\s+BY\s+(.*?)(?:\bLIMIT\b|$)", s, re.I | re.S)
        if mo:
            tail = mo.group(1)
            # 1) 括号形式 DESC(xxx) / ASC(xxx)
            for k in re.finditer(r"(DESC|ASC)?\s*\(\s*(?P<inner>.+?)\s*\)", tail, re.I):
                order.append((k.group("inner"), (k.group(1) or "ASC").upper()))
            # 2) 裸变量形式  ASC ?v / ?v / DESC ?v
            for k in re.finditer(r"(?:(DESC|ASC)\s+)?(?P<var>\?[A-Za-z0-9_]+)", tail, re.I):
                order.append((k.group("var"), (k.group(1) or "ASC").upper()))
        ml = re.search(r"LIMIT\s+(\d+)", s, re.I)
        limit = int(ml.group(1)) if ml else None
        msel = re.search(r"SELECT\s+(DISTINCT\s+)?(?P<vs>.+?)\s+WHERE", s, re.I | re.S)
        sel_vars = SPARQL_VAR_RE.findall(msel.group("vs") or "") if msel else []
        distinct = bool(msel and msel.group(1))
        branches = []
        for blk in union_blocks:
            pieces = []
            if union_prefix:
                pieces.append(union_prefix)
            pieces.append(blk)
            if union_tail:
                pieces.append(union_tail)
            branch_body = " ".join(pieces).strip()
            branches.append(parse_synthetic_where(branch_body))
        return SparqlAST(
            triples=[], optionals=[], minus=[], binds=[], values={}, filters=[],
            order=order, limit=limit, select_vars=sel_vars or ["?x"], distinct=distinct,
            unions=branches
        )

    triples: List[Tuple[str,str,str]] = []
    for m in TRIPLE_RE.finditer(where):
        triples.append((m.group("s"), m.group("p").replace("ns:",""), m.group("o")))

    optionals: List[SparqlAST] = []
    minus: List[SparqlAST] = []
    binds: List[Tuple[str,str]] = []
    values: Dict[str, List[str]] = {}
    filters: List[FilterAST] = []

    i, n = 0, len(where)
    while i < n:
        rest = where[i:]; U = rest.lstrip().upper()

        if U.startswith("OPTIONAL"):
            j = i + rest.upper().find("{")
            blk, k = _extract_block(where, j)
            optionals.append(parse_sparql(f"SELECT ?x WHERE {{{blk}}}"))
            i = k; continue

        if U.startswith("MINUS"):
            j = i + rest.upper().find("{")
            blk, k = _extract_block(where, j)
            minus.append(parse_sparql(f"SELECT ?x WHERE {{{blk}}}"))
            i = k; continue

        if U.startswith("FILTER"):
            open_p = where.find("(", i)
            depth, k = 1, open_p+1; expr=[]
            while k < n and depth > 0:
                c = where[k]
                if c == "(": depth += 1
                elif c == ")": depth -= 1
                if depth > 0: expr.append(c)
                k += 1
            expr_txt = "".join(expr).strip()
            if re.match(r"NOT\s+EXISTS\s*\{", expr_txt, re.I):
                j2 = expr_txt.upper().find("{")
                sub, _ = _extract_block(expr_txt, j2)
                filters.append(FilterAST("not_exists", parse_sparql(f"SELECT ?x WHERE {{{sub}}}")))
            elif re.match(r"EXISTS\s*\{", expr_txt, re.I):
                j2 = expr_txt.upper().find("{")
                sub, _ = _extract_block(expr_txt, j2)
                filters.append(FilterAST("exists", parse_sparql(f"SELECT ?x WHERE {{{sub}}}")))
            else:
                filters.append(FilterAST("raw", expr_txt))
            i = k; continue

        m_bind = re.search(r"BIND\s*\(\s*(.*?)\s+AS\s+(\?[A-Za-z0-9_]+)\s*\)", rest, re.I)
        if m_bind:
            binds.append((m_bind.group(1).strip(), m_bind.group(2)))
            i += rest.find(m_bind.group(0)) + len(m_bind.group(0)); continue

        m_vals = re.search(r"VALUES\s+(\?[A-Za-z0-9_]+)\s*\{(.*?)\}", rest, re.I | re.S)
        if m_vals:
            var = m_vals.group(1); vals = re.findall(r"\"(.*?)\"", m_vals.group(2))
            if vals: values[var] = vals
            i += rest.find(m_vals.group(0)) + len(m_vals.group(0)); continue

        i += 1

    order = []
    mo = re.search(r"ORDER\s+BY\s+(.*?)(?:\bLIMIT\b|$)", s, re.I | re.S)
    if mo:
        tail = mo.group(1)
        # 1) 括号形式 DESC(xxx) / ASC(xxx)
        for k in re.finditer(r"(DESC|ASC)?\s*\(\s*(?P<inner>.+?)\s*\)", tail, re.I):
            order.append((k.group("inner"), (k.group(1) or "ASC").upper()))
        # 2) 裸变量形式  ASC ?v / ?v / DESC ?v
        for k in re.finditer(r"(?:(DESC|ASC)\s+)?(?P<var>\?[A-Za-z0-9_]+)", tail, re.I):
            order.append((k.group("var"), (k.group(1) or "ASC").upper()))
    ml = re.search(r"LIMIT\s+(\d+)", s, re.I)
    limit = int(ml.group(1)) if ml else None
    msel = re.search(r"SELECT\s+(DISTINCT\s+)?(?P<vs>.+?)\s+WHERE", s, re.I | re.S)
    sel_vars = SPARQL_VAR_RE.findall(msel.group("vs") or "") if msel else []
    distinct = bool(msel and msel.group(1))

    return SparqlAST(
        triples=triples, optionals=optionals, minus=minus, binds=binds, values=values, filters=filters,
        order=order, limit=limit, select_vars=sel_vars or ["?x"], distinct=distinct, unions=[]
    )

# ==============================
# 2) L2：原生线性 plan（保真）
# ==============================
@dataclass
class NativeStep:
    op: str
    args: Dict[str, Any]
    children: List["NativeStep"] = field(default_factory=list)

def build_sparql_native_linear(sa: SparqlAST) -> List[NativeStep]:
    steps: List[NativeStep] = []
    if sa.unions:
        ch = [build_sparql_native_linear(x) for x in sa.unions]
        steps.append(NativeStep("UNION", {}, children=[NativeStep("BLOCK", {}, children=c) for c in ch]))
    else:
        for (s, p, o) in sa.triples:
            steps.append(NativeStep("TRIPLE", {"s": s, "p": p, "o": o}))
        for sub in sa.optionals:
            steps.append(NativeStep("OPTIONAL", {}, children=build_sparql_native_linear(sub)))
        for sub in sa.minus:
            steps.append(NativeStep("MINUS", {}, children=build_sparql_native_linear(sub)))
        for f in sa.filters:
            if f.kind == "exists":
                steps.append(NativeStep("EXISTS", {}, children=build_sparql_native_linear(f.payload)))
            elif f.kind == "not_exists":
                steps.append(NativeStep("NOT_EXISTS", {}, children=build_sparql_native_linear(f.payload)))
            else:
                steps.append(NativeStep("FILTER", {"expr": f.payload}))
        for (expr, var) in sa.binds:
            steps.append(NativeStep("BIND", {"expr": expr, "var": var}))
        if sa.values:
            steps.append(NativeStep("VALUES", {"values": sa.values}))
    if sa.distinct:
        steps.append(NativeStep("DISTINCT", {}))
    for (expr, dir_) in sa.order:
        steps.append(NativeStep("ORDER", {"key": expr, "dir": dir_}))
    if sa.limit is not None:
        steps.append(NativeStep("LIMIT", {"k": sa.limit}))
    steps.append(NativeStep("PROJECT", {"vars": sa.select_vars or ["?x"]}))
    return steps

def render_native_plan_text(steps: List[NativeStep], indent: int = 0) -> str:
    pad = "  " * indent
    out = []
    for st in steps:
        if st.op == "TRIPLE":
            out.append(f"{pad}- TRIPLE  {st.args['s']}  {st.args['p']}  {st.args['o']}")
        elif st.op in ("OPTIONAL","MINUS","EXISTS","NOT_EXISTS"):
            out.append(f"{pad}- {st.op}")
            out.append(render_native_plan_text(st.children, indent+1))
        elif st.op == "FILTER":
            out.append(f"{pad}- FILTER  ({st.args.get('expr')})")
        elif st.op == "BIND":
            out.append(f"{pad}- BIND    ({st.args.get('expr')}) AS {st.args.get('var')}")
        elif st.op == "VALUES":
            def _fmt_vals(d): return " ".join([f"{k} {{ {', '.join(v)} }}" for k,v in (d or {}).items()])
            out.append(f"{pad}- VALUES  { _fmt_vals(st.args.get('values')) }")
        elif st.op == "UNION":
            out.append(f"{pad}- UNION")
            for ch in st.children:
                out.append(render_native_plan_text(ch.children, indent+1))
        elif st.op == "DISTINCT":
            out.append(f"{pad}- DISTINCT")
        elif st.op == "ORDER":
            out.append(f"{pad}- ORDER   BY {st.args.get('key')} {st.args.get('dir')}")
        elif st.op == "LIMIT":
            out.append(f"{pad}- LIMIT   {st.args.get('k')}")
        elif st.op == "PROJECT":
            out.append(f"{pad}- PROJECT {', '.join(st.args.get('vars') or [])}")
        else:
            out.append(f"{pad}- {st.op} {st.args}")
    return "\n".join(out)

# ==============================
# 3) Gate 判定
# ==============================
@dataclass
class GateDecision:
    ok: bool
    reasons: List[str]

def _has_property_path(raw: str) -> bool:
    # 仅对 | ? * + 的 Path 形式 Gate；^ 与 / 已静态展开
    return bool(re.search(r"\sns:[^\s\)\}]+[\|\?\*\+]", raw))

def decide_gate(sparql_text: str, sa: SparqlAST, *, check_property_path: bool = True, ignore_var_neq: bool = True) -> GateDecision:
    reasons: List[str] = []
    # 不再因 EXISTS/NOT_EXISTS gate —— 可见层已支持
    if not ignore_var_neq:
        raw_filters = [f.payload for f in sa.filters if f.kind == "raw"]
        if any(re.search(r"\?[A-Za-z0-9_]+\s*!=\s*\?[A-Za-z0-9_]+", str(x)) for x in raw_filters):
            reasons.append("var!=var")
    if check_property_path and _has_property_path(sparql_text):
        reasons.append("property_path")
    return GateDecision(ok=(len(reasons)==0), reasons=reasons)

# ==============================
# 4) L3b：可见 8 原语 plan（常量池 + 全局 DIFF & 字面量半连接 & FILTER 解析）
# ==============================
@dataclass
class Step:
    op: str
    args: Dict[str, Any]
    produces: Optional[str]
    requires: List[str]
    uid: Optional[str] = None
    produces_type: Optional[str] = None
    type_chain: List[str] = field(default_factory=list)
    helpers: List[Dict[str, Any]] = field(default_factory=list)

    def to_minimal(self) -> Dict[str, Any]:
        payload = {
            "uid": self.uid,
            "op": self.op,
            "args": dict(self.args or {}),
            "produces": self.produces,
            "requires": list(self.requires or []),
            "produces_type": self.produces_type,
        }
        if self.helpers:
            payload["helpers"] = copy.deepcopy(self.helpers)
        return payload

def _new_sid(counter: Dict[str,int]) -> str:
    i = counter.get("i", 0); counter["i"] = i+1; return f"S{i}"

def _is_mid(x: str) -> bool: return isinstance(x,str) and (x.startswith("ns:m.") or x.startswith("ns:g."))
def _mid_val(x: str) -> str: return x.replace("ns:","") if x.startswith("ns:") else x
def _strip_ns_prefix(x: str) -> str: return x[3:] if x.startswith("ns:") else x
def _is_var(x: str) -> bool: return isinstance(x,str) and x.startswith("?")
def _first_var_in_expr(expr: str) -> Optional[str]:
    m = re.search(r"\?[A-Za-z0-9_]+", expr or ""); return m.group(0) if m else None

_LIT_RE = re.compile(r'^"(.*?)"(?:@[A-Za-z\-]+|\^\^xsd:[A-Za-z:]+)?$')
def _strip_literal(o: str) -> Optional[str]:
    m = _LIT_RE.match(o or ""); return m.group(1) if m else None

# —— 从 FILTER 中抽取 “变量 vs 字面量” 比较（含 xsd:*()）——
_VAR = r"\?[A-Za-z0-9_]+"
_LIT = r'"[^"]*"(?:\^\^xsd:[A-Za-z:]+|@[A-Za-z\-]+)?'
_NUM = r'-?\d+(?:\.\d+)?'
_CAST = r"xsd:[A-Za-z_]+\s*\(\s*(?P<var>%s)\s*\)" % _VAR

def _extract_var_lit_filters(filters: List[FilterAST]) -> List[Tuple[str,str,str]]:
    out: List[Tuple[str,str,str]] = []
    for f in filters:
        if getattr(f, "kind", "") != "raw": 
            continue
        expr = str(f.payload or "")
        m = re.search(rf"({_CAST})\s*(=|!=|<=|>=|<|>)\s*({_LIT})", expr, re.I)
        if m:
            out.append((m.group("var"), m.group(2), m.group(3))); continue
        m = re.search(rf"({_CAST})\s*(=|!=|<=|>=|<|>)\s*({_NUM})", expr, re.I)
        if m:
            groups = m.groups()
            op = groups[-2]
            lit = groups[-1]
            out.append((m.group("var"), op, lit)); continue
        m = re.search(rf"({_VAR})\s*(=|!=|<=|>=|<|>)\s*xsd:[A-Za-z_]+\(\s*({_LIT})\s*\)", expr, re.I)
        if m:
            out.append((m.group(1), m.group(2), m.group(3))); continue
        m = re.search(rf"({_VAR})\s*(=|!=|<=|>=|<|>)\s*xsd:[A-Za-z_]+\(\s*({_NUM})\s*\)", expr, re.I)
        if m:
            groups = m.groups()
            op = groups[-2]
            lit = groups[-1]
            out.append((m.group(1), op, lit)); continue
        m = re.search(rf"({_VAR})\s*(=|!=|<=|>=|<|>)\s*({_LIT})", expr, re.I)
        if m:
            out.append((m.group(1), m.group(2), m.group(3))); continue
        m = re.search(rf"({_VAR})\s*(=|!=|<=|>=|<|>)\s*({_NUM})", expr, re.I)
        if m:
            out.append((m.group(1), m.group(2), m.group(3))); continue
        m = re.search(rf"({_LIT})\s*(=|!=|<=|>=|<|>)\s*({_VAR})", expr, re.I)
        if m:
            op = m.group(2)
            if op == "<": op = ">"
            elif op == ">": op = "<"
            elif op == "<=": op = ">="
            elif op == ">=": op = "<="
            out.append((m.group(3), op, m.group(1))); continue
        m = re.search(rf"({_NUM})\s*(=|!=|<=|>=|<|>)\s*({_VAR})", expr, re.I)
        if m:
            op = m.group(2)
            if op == "<": op = ">"
            elif op == ">": op = "<"
            elif op == "<=": op = ">="
            elif op == ">=": op = "<="
            out.append((m.group(3), op, m.group(1))); continue
    return out

# ----- Freebase ontology 辅助：识别“类型谓词” -----
_ONTOLOGY_DIR = (Path(__file__).resolve().parent.parent / "ontology")
_FB_ROLES_PATH = _ONTOLOGY_DIR / "fb_roles.tsv"
_FB_TYPES_PATH = _ONTOLOGY_DIR / "fb_types.tsv"
_TYPE_KEYWORDS = ("type", "category", "classification", "degree", "kind", "genre", "status")
_TYPE_META_ROOTS = {"common.topic", "type.type"}

@lru_cache(maxsize=1)
def _load_property_range_map() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not _FB_ROLES_PATH.exists():
        return mapping
    with _FB_ROLES_PATH.open(encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split()
            if len(cols) != 3:
                continue
            _, prop, rng = cols
            mapping[prop] = rng
    return mapping

@lru_cache(maxsize=1)
def _load_type_parent_map() -> Dict[str, Set[str]]:
    parents: Dict[str, Set[str]] = collections.defaultdict(set)
    if not _FB_TYPES_PATH.exists():
        return parents
    with _FB_TYPES_PATH.open(encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split()
            if len(cols) >= 3 and cols[1] == "meta.subclassOf":
                parents[cols[0]].add(cols[2])
    return parents

@lru_cache(maxsize=None)
def _type_ancestors(type_id: str) -> Set[str]:
    parents = _load_type_parent_map()
    if not parents:
        return {type_id}
    res: Set[str] = set()
    stack: List[str] = [type_id]
    while stack:
        cur = stack.pop()
        if cur in res:
            continue
        res.add(cur)
        stack.extend(parents.get(cur, ()))
    return res

def _is_probable_type_predicate(predicate: str) -> bool:
    pred_clean = _strip_ns_prefix(predicate)
    range_map = _load_property_range_map()
    range_type = range_map.get(pred_clean)
    if not range_type:
        return False

    ancestors = _type_ancestors(range_type)
    non_meta = {a for a in ancestors if a not in _TYPE_META_ROOTS and a != range_type}
    if non_meta:
        return False

    last_token = pred_clean.split(".")[-1]
    range_token = range_type.split(".")[-1]
    has_keyword = any(kw in last_token for kw in _TYPE_KEYWORDS) or any(kw in range_token for kw in _TYPE_KEYWORDS)
    if not has_keyword and range_type not in {"type.type"}:
        return False

    return True

@dataclass
class BuildCtx:
    counter: Dict[str,int]
    steps: List[Step]
    const_pool: Dict[str,str] = field(default_factory=dict)   # mid -> alias
    post_diff_set: Set[str] = field(default_factory=set)      # mids（不带 ns:）
    used_var_edges: Set[Tuple[str,str,str]] = field(default_factory=set)  # 已使用的变量边（subject,predicate,object）

    def get_const_alias(self, mid: str) -> str:
        m = _mid_val(mid)
        if m not in self.const_pool:
            a = _new_sid(self.counter)
            self.steps.append(Step("RETRIEVE", {"mid": m}, a, []))
            self.const_pool[m] = a
        return self.const_pool[m]


def _property_target_type(pred: Optional[str]) -> Optional[str]:
    if not pred:
        return None
    try:
        mapping = _lp_load_property_types()
    except Exception:
        mapping = {}
    return mapping.get(pred)


def _inherit_chain(base: Optional[List[str]], extra: Optional[str]) -> List[str]:
    chain = list(base or [])
    if extra:
        chain.append(extra)
    return chain


def _normalize_visible_steps(steps: List[Step], catalog: GraphCatalog) -> List[Dict[str, Any]]:
    alias_type: Dict[str, Optional[str]] = {}
    alias_chain: Dict[str, List[str]] = {}
    minimal: List[Dict[str, Any]] = []

    for idx, st in enumerate(steps):
        st.uid = f"s{idx}"
        st.requires = list(st.requires or [])
        st.args = dict(st.args or {})
        op = (st.op or "").upper()
        produces = st.produces
        base_alias = st.requires[-1] if st.requires else None

        if op == "RETRIEVE":
            st.produces_type = None
            st.type_chain = []
        elif op == "HOP":
            pred = st.args.get("pred")
            direction = (st.args.get("direction") or "fwd").lower()
            lookup_key = pred
            if direction == "rev" and pred in catalog.reverse_map:
                lookup_key = catalog.reverse_map[pred]
            target_type = _property_target_type(lookup_key or pred)
            base_chain = alias_chain.get(base_alias, [])
            if target_type:
                st.produces_type = target_type
                st.type_chain = _inherit_chain(base_chain, target_type)
            else:
                st.produces_type = alias_type.get(base_alias)
                st.type_chain = list(base_chain or [])
            st.args["type_chain"] = list(st.type_chain)
        elif op == "FILTER":
            st.produces_type = alias_type.get(base_alias)
            st.type_chain = list(alias_chain.get(base_alias, []))
            if st.args.get("attr") == catalog.type_predicate:
                value = st.args.get("value")
                if isinstance(value, str) and value.startswith("ns:"):
                    st.produces_type = value.replace("ns:", "")
                    st.type_chain = _inherit_chain(alias_chain.get(base_alias, []), st.produces_type)
        elif op in ("INTERSECT", "UNION", "DIFF"):
            types = [alias_type.get(r) for r in st.requires if r in alias_type]
            types = [t for t in types if t is not None]
            st.produces_type = types[0] if types and len(set(types)) == 1 else None
            chains = [tuple(alias_chain.get(r) or []) for r in st.requires if r in alias_chain]
            if chains and all(ch == chains[0] for ch in chains):
                st.type_chain = list(chains[0])
            else:
                st.type_chain = []
        elif op in ("ORDER_BY", "TOPK", "NODE_FEATURE"):
            st.produces_type = alias_type.get(base_alias)
            st.type_chain = list(alias_chain.get(base_alias, []))
        else:
            st.produces_type = alias_type.get(base_alias)
            st.type_chain = list(alias_chain.get(base_alias, []))

        if produces is not None:
            alias_type[produces] = st.produces_type
            alias_chain[produces] = list(st.type_chain or [])

        minimal.append(st.to_minimal())

    return minimal

def _visible_from_branch(
    sa: SparqlAST,
    catalog: GraphCatalog,
    *,
    ctx: BuildCtx,
    time_windows: Optional[List[Tuple[str,str,str,str,str]]] = None,
    allow_anchor_intersect: bool = True,
) -> Tuple[Optional[str], Dict[str,str], List[Tuple[str,str,str]]]:

    target = (sa.select_vars[0] if sa.select_vars else "?x")
    triples = list(sa.triples)
    steps = ctx.steps; counter = ctx.counter

    anchors: List[Tuple[str,str,str,str]] = []      # (mid, pred, dir, bind_var)
    var_edges: List[Tuple[str,str,str]] = []        # (u, pred, v)
    var_from_pred: Dict[str,str] = {}               # ?x p ?v  ->  {?v: p}
    literal_triples: List[Tuple[str,str,str]] = []  # (s, pred, lit_str)
    enum_triples: List[Tuple[str,str,str]] = []     # (s, pred, mid)
    value_to_owner: Dict[str, Tuple[str,str]] = {}  # ?valVar -> (ownerVar, ownerPred)

    for (s,p,o) in triples:
        if _is_mid(s) and _is_var(o):
            anchors.append((s,p,"fwd",o))
            if s == target: var_from_pred[o] = p
        elif _is_var(s) and _is_mid(o):
            if _is_probable_type_predicate(p):
                enum_triples.append((s, p, o))
                continue
            anchors.append((o,p,"rev",s))
        elif _is_var(s) and _is_var(o):
            var_edges.append((s,p,o))
            if s == target: var_from_pred[o] = p
            value_to_owner[o] = (s,p)
        elif o.startswith('"'):
            literal_triples.append((s,p,o))

    def bfs_path(src: str, dst: str) -> Optional[List[Tuple[str,str,Tuple[str,str,str]]]]:
        adj = collections.defaultdict(list)
        for u,pp,v in var_edges:
            edge_key = (u, pp, v)
            adj[u].append((v,pp,"fwd",edge_key))
            adj[v].append((u,pp,"rev",edge_key))
        q = collections.deque([src]); prev={src:None}; pe={}
        while q:
            u=q.popleft()
            if u==dst: break
            neighbors = adj.get(u,[])
            neighbors = sorted(neighbors, key=lambda item: (item[3] in ctx.used_var_edges))
            for (w,pp,dd,edge_key) in neighbors:
                if w in prev: continue
                prev[w]=u; pe[(u,w)]=(pp,dd,edge_key); q.append(w)
        if dst not in prev: return None
        seq=[]; cur=dst
        while prev[cur] is not None:
            u=prev[cur]; pp,dd,edge_key=pe[(u,cur)]
            seq.append((pp,dd,edge_key)); cur=u
        seq.reverse(); return seq

    def relation_helper(pred: str, direction: str = "fwd", value: Optional[str] = None) -> Dict[str, Any]:
        helper: Dict[str, Any] = {
            "op": "relation_filter",
            "relation": pred,
            "direction": "rev" if (direction or "fwd").lower() == "rev" else "fwd",
        }
        if value:
            helper["value"] = value if value.startswith("ns:") else f"ns:{value}"
        return helper

    def apply_relation_filter(alias: str, pred: str, value: str) -> str:
        nf = _new_sid(counter)
        steps.append(
            Step(
                "FILTER",
                {"attr": pred, "op": "==", "value": value},
                nf,
                [alias],
                helpers=[relation_helper(pred, "fwd", value)],
            )
        )
        return nf

    # 常量互斥收集（全部放到尾部一次 DIFF）
    for f in sa.filters:
        if f.kind == "raw":
            m = re.search(r"\?x\s*!=\s*ns:(m\.[A-Za-z0-9_]+)", str(f.payload))
            if m: ctx.post_diff_set.add(m.group(1))

    # 生成锚分支（常量复用常量池）
    branch_out_aliases: List[str] = []
    for (mid,pred,dir_,bind_v) in anchors:
        a = ctx.get_const_alias(mid)
        b = _new_sid(counter)
        steps.append(Step("HOP", {"pred": pred, "direction": dir_}, b, [a]))
        cur_alias = b; cur_var = bind_v
        if cur_var != target:
            path = bfs_path(cur_var, target)
            if path:
                for (pp,dd,edge_key) in path:
                    nb = _new_sid(counter)
                    steps.append(Step("HOP", {"pred": pp, "direction": dd}, nb, [cur_alias]))
                    ctx.used_var_edges.add(edge_key)
                    cur_alias = nb
        branch_out_aliases.append(cur_alias)

    # 若无锚，尝试 (?x p mid) 反向作为足迹
    if not branch_out_aliases:
        for (s,p,o) in triples:
            if s==target and _is_mid(o):
                an = ctx.get_const_alias(o)
                bn = _new_sid(counter)
                steps.append(Step("HOP", {"pred": p, "direction": "rev"}, bn, [an]))
                branch_out_aliases.append(bn); break

    # 合流
    out_alias: Optional[str] = None
    if len(branch_out_aliases) >= 2:
        comb_op = "INTERSECT" if allow_anchor_intersect else "UNION"
        u = _new_sid(counter)
        steps.append(Step(comb_op, {"sets": branch_out_aliases}, u, branch_out_aliases))
        out_alias = u
    elif len(branch_out_aliases) == 1:
        out_alias = branch_out_aliases[0]

    # —— 类型常量约束：Hop → Filter(id) → ReverseHop —— 
    if out_alias:
        for (s, q_pred, mid) in enum_triples:
            if not q_pred:
                continue

            applied_local = False
            if s == target:
                out_alias = apply_relation_filter(out_alias, q_pred, mid)
                applied_local = True
            elif _is_var(s):
                path = bfs_path(target, s)
                if path:
                    cur = out_alias
                    for (pp, dd, _) in path:
                        nb = _new_sid(counter)
                        steps.append(Step("HOP", {"pred": pp, "direction": dd}, nb, [cur]))
                        cur = nb
                    filtered_alias = apply_relation_filter(cur, q_pred, mid)
                    back_alias = filtered_alias
                    for (pp, dd, _) in reversed(path):
                        nb = _new_sid(counter)
                        rev = "rev" if dd == "fwd" else "fwd"
                        steps.append(Step("HOP", {"pred": pp, "direction": rev}, nb, [back_alias]))
                        back_alias = nb
                    intersect_alias = _new_sid(counter)
                    steps.append(
                        Step(
                            "INTERSECT",
                            {"sets": [out_alias, back_alias]},
                            intersect_alias,
                            [out_alias, back_alias],
                        )
                    )
                    out_alias = intersect_alias
                    applied_local = True

            if applied_local:
                continue

            if s == target:
                hop_alias = _new_sid(counter)
                steps.append(Step("HOP", {"pred": q_pred, "direction": "fwd"}, hop_alias, [out_alias]))
                filtered_alias = _new_sid(counter)
                steps.append(
                    Step(
                        "FILTER",
                        {"attr": "id", "op": "==", "value": mid},
                        filtered_alias,
                        [hop_alias],
                        helpers=[relation_helper(q_pred, "fwd", mid)],
                    )
                )
                back_alias = _new_sid(counter)
                steps.append(
                    Step("HOP", {"pred": q_pred, "direction": "rev"}, back_alias, [filtered_alias])
                )
                intersect_alias = _new_sid(counter)
                steps.append(
                    Step("INTERSECT", {"sets": [out_alias, back_alias]}, intersect_alias, [out_alias, back_alias])
                )
                out_alias = intersect_alias
            elif _is_var(s):
                path = bfs_path(target, s)
                if not path:
                    continue
                cur = out_alias
                for (pp, dd, _) in path:
                    nb = _new_sid(counter)
                    steps.append(Step("HOP", {"pred": pp, "direction": dd}, nb, [cur]))
                    cur = nb
                hop_alias = _new_sid(counter)
                steps.append(Step("HOP", {"pred": q_pred, "direction": "fwd"}, hop_alias, [cur]))
                filtered_alias = _new_sid(counter)
                steps.append(
                    Step(
                        "FILTER",
                        {"attr": "id", "op": "==", "value": mid},
                        filtered_alias,
                        [hop_alias],
                        helpers=[relation_helper(q_pred, "fwd", mid)],
                    )
                )
                back_alias = _new_sid(counter)
                steps.append(
                    Step("HOP", {"pred": q_pred, "direction": "rev"}, back_alias, [filtered_alias])
                )
                for (pp, dd, _) in reversed(path):
                    nb = _new_sid(counter)
                    rev = "rev" if dd == "fwd" else "fwd"
                    steps.append(Step("HOP", {"pred": pp, "direction": rev}, nb, [back_alias]))
                    back_alias = nb
                intersect_alias = _new_sid(counter)
                steps.append(
                    Step("INTERSECT", {"sets": [out_alias, back_alias]}, intersect_alias, [out_alias, back_alias])
                )
                out_alias = intersect_alias

    # —— 三元组对象字面量：半连接模板 / 直接 FILTER —— 
    if out_alias:
        for (s,q_pred,lit) in literal_triples:
            lit_val = _strip_literal(lit)
            if lit_val is None: continue
            if s == target:
                nf=_new_sid(counter)
                steps.append(Step("FILTER", {"attr": q_pred, "op":"==", "value": lit_val}, nf, [out_alias]))
                out_alias = nf
            elif _is_var(s):
                path = bfs_path(target, s)
                if not path: continue
                cur = out_alias
                for (pp,dd,_) in path:
                    nb=_new_sid(counter); steps.append(Step("HOP", {"pred":pp,"direction":dd}, nb, [cur])); cur=nb
                nf=_new_sid(counter)
                steps.append(Step("FILTER", {"attr": q_pred, "op":"==", "value": lit_val}, nf, [cur]))
                back=nf
                for (pp,dd,_) in reversed(path):
                    nb=_new_sid(counter); rev="rev" if dd=="fwd" else "fwd"
                    steps.append(Step("HOP", {"pred":pp,"direction":rev}, nb, [back])); back=nb
                ni=_new_sid(counter); steps.append(Step("INTERSECT", {"sets":[out_alias, back]}, ni, [out_alias, back]))
                out_alias = ni

    # —— FILTER 中 “变量 vs 字面量” 比较（含 xsd:*()） → 半连接模板 —— 
    if out_alias:
        for (v,op,lit) in _extract_var_lit_filters(sa.filters):
            if v not in value_to_owner: continue
            owner, q_pred = value_to_owner[v]
            lit_val = _strip_literal(lit) or lit.strip('"')
            is_mid_lit = isinstance(lit_val, str) and _is_mid(lit_val)
            mid_core = _mid_val(lit_val) if is_mid_lit else lit_val
            if owner == target:
                if is_mid_lit and op == "==":
                    out_alias = apply_relation_filter(out_alias, q_pred, mid_core)
                else:
                    nf=_new_sid(counter)
                    steps.append(Step("FILTER", {"attr": q_pred, "op": op, "value": lit_val}, nf, [out_alias]))
                    out_alias = nf
            else:
                path = bfs_path(target, owner)
                if not path: continue
                cur = out_alias
                for (pp,dd,_) in path:
                    nb=_new_sid(counter); steps.append(Step("HOP", {"pred":pp,"direction":dd}, nb, [cur])); cur=nb
                if is_mid_lit and op == "==":
                    filtered = apply_relation_filter(cur, q_pred, mid_core)
                else:
                    filtered=_new_sid(counter); steps.append(Step("FILTER", {"attr": q_pred, "op": op, "value": lit_val}, filtered, [cur]))
                back=filtered
                for (pp,dd,_) in reversed(path):
                    nb=_new_sid(counter); rev="rev" if dd=="fwd" else "fwd"
                    steps.append(Step("HOP", {"pred":pp,"direction":rev}, nb, [back])); back=nb
                ni=_new_sid(counter); steps.append(Step("INTERSECT", {"sets":[out_alias, back]}, ni, [out_alias, back]))
                out_alias = ni

    # ------- 时间窗（NOT EXISTS || EXISTS）→ overlap 半连接模板 -------
    if out_alias and time_windows:
        for (owner, base, start_pred, end_pred, L, R) in (time_windows or []):
            if owner == target:
                nf = _new_sid(counter)
                steps.append(Step("FILTER", {"attr":"overlap", "op":"", "value": (start_pred, end_pred, L, R)}, nf, [out_alias]))
                out_alias = nf
            else:
                path = bfs_path(target, owner)
                if not path: continue
                cur = out_alias
                for (pp,dd,_) in path:
                    nb = _new_sid(counter); steps.append(Step("HOP", {"pred":pp,"direction":dd}, nb, [cur])); cur = nb
                nf = _new_sid(counter)
                steps.append(Step("FILTER", {"attr":"overlap", "op":"", "value": (start_pred, end_pred, L, R)}, nf, [cur]))
                back = nf
                for (pp,dd,_) in reversed(path):
                    nb = _new_sid(counter); rev = "rev" if dd=="fwd" else "fwd"
                    steps.append(Step("HOP", {"pred":pp,"direction":rev}, nb, [back])); back = nb
                ni = _new_sid(counter)
                steps.append(Step("INTERSECT", {"sets":[out_alias, back]}, ni, [out_alias, back]))
                out_alias = ni

    # —— ORDER BY + TOPK（支持跨跳：一跳失败则走 owner 路径） —— 
    if out_alias and sa.order and sa.limit:
        expr, dir_ = sa.order[0]
        var = _first_var_in_expr(expr or "")
        attr = var_from_pred.get(var or "", None)
        if attr:
            s_ord=_new_sid(counter); steps.append(Step("ORDER_BY", {"attr": attr, "dir": dir_}, s_ord, [out_alias])); out_alias=s_ord
            s_top=_new_sid(counter); steps.append(Step("TOPK", {"k": int(sa.limit)}, s_top, [out_alias])); out_alias=s_top
        else:
            if var and var in value_to_owner:
                owner, owner_pred = value_to_owner[var]
                path = bfs_path(target, owner)
                if path:
                    cur = out_alias
                    for (pp,dd,_) in path:
                        nb=_new_sid(counter); steps.append(Step("HOP", {"pred":pp,"direction":dd}, nb, [cur])); cur=nb
                    so=_new_sid(counter); steps.append(Step("ORDER_BY", {"attr": owner_pred, "dir": dir_}, so, [cur]))
                    back=so
                    for (pp,dd,_) in reversed(path):
                        nb=_new_sid(counter); rev="rev" if dd=="fwd" else "fwd"
                        steps.append(Step("HOP", {"pred":pp,"direction":rev}, nb, [back])); back=nb
                    si=_new_sid(counter); steps.append(Step("INTERSECT", {"sets":[out_alias, back]}, si, [out_alias, back])); out_alias=si
                    st=_new_sid(counter); steps.append(Step("TOPK", {"k": int(sa.limit)}, st, [out_alias])); out_alias=st

    return out_alias, var_from_pred, var_edges

def build_visible_plan(sa: SparqlAST, catalog: GraphCatalog, *,
                       time_windows: Optional[List[Tuple[str,str,str,str,str]]] = None) -> List[Step]:
    counter={"i":0}; steps: List[Step]=[]
    ctx = BuildCtx(counter=counter, steps=steps)

    if sa.unions:
        branch_aliases: List[str] = []
        for br in sa.unions:
            tail, _, _ = _visible_from_branch(
                br,
                catalog,
                ctx=ctx,
                time_windows=time_windows,
                allow_anchor_intersect=False,
            )
            if tail: branch_aliases.append(tail)
        if len(branch_aliases) >= 2:
            u=_new_sid(counter); steps.append(Step("UNION", {"sets": branch_aliases}, u, branch_aliases)); tail=u
        elif len(branch_aliases) == 1:
            tail = branch_aliases[0]
        else:
            tail = None
    else:
        tail, _, _ = _visible_from_branch(sa, catalog, ctx=ctx, time_windows=time_windows)

    # 处理 EXISTS / NOT EXISTS（半连接/反半连接）
    if tail:
        for f in getattr(sa, "filters", []):
            if f.kind in ("exists","not_exists"):
                sub_tail, _, _ = _visible_from_branch(f.payload, catalog, ctx=ctx, time_windows=time_windows)
                if sub_tail:
                    if f.kind == "exists":
                        si=_new_sid(counter); steps.append(Step("INTERSECT", {"sets":[tail, sub_tail]}, si, [tail, sub_tail])); tail=si
                    else:
                        sd=_new_sid(counter); steps.append(Step("DIFF", {"sets":[tail, sub_tail]}, sd, [tail, sub_tail])); tail=sd

    # 全局一次化：?x != ns:CONST
    if tail and ctx.post_diff_set:
        const_aliases = [ctx.get_const_alias(m) for m in sorted(ctx.post_diff_set)]
        if len(const_aliases) >= 2:
            u=_new_sid(counter); steps.append(Step("UNION", {"sets": const_aliases}, u, const_aliases)); s_const=u
        else:
            s_const = const_aliases[0]
        s_diff=_new_sid(counter); steps.append(Step("DIFF", {"sets":[tail, s_const]}, s_diff, [tail, s_const])); tail=s_diff

    steps.append(Step("NODE_FEATURE", {"attr":"name","scope":"to"}, "Ans", [tail or "S0"]))
    return steps

def render_visible_text(steps: List[Step], catalog: GraphCatalog, *,
                        question: str = "", qid: str = "") -> str:
    lines: List[str] = []
    for i, st in enumerate(steps):
        op = st.op
        args = dict(st.args or {})
        produces = st.produces
        display_op = op

        if op == "HOP":
            pred = args.get("pred")
            direction = (args.get("direction") or "fwd").lower()
            if direction == "rev" and pred in catalog.reverse_map:
                pred = catalog.reverse_map[pred]
                direction = "fwd"
            display_op = "ForwardHop" if direction == "fwd" else "ReverseHop"
            arg_str = f"{pred}"
        elif op == "FILTER" and args.get("attr") == "overlap":
            a, b, c, d = args.get("value", ("", "", "", ""))
            arg_str = f"overlap(\"{a}\", \"{b}\", [\"{c}\", \"{d}\"])"
        elif op == "ORDER_BY":
            arg_str = f"\"{args.get('attr')}\", {args.get('dir', 'ASC')}"
        elif op == "TOPK":
            arg_str = f"{args.get('k')}"
        elif op == "RETRIEVE":
            arg_str = f"\"{args.get('mid')}\""
        elif op in ("UNION", "INTERSECT", "DIFF"):
            sets = args.get("sets") or [args.get("a"), args.get("b")]
            sets = [s for s in sets if s]
            arg_str = ", ".join(sets)
        elif op == "NODE_FEATURE":
            arg_str = f"\"{args.get('attr')}\", scope={args.get('scope', 'to')}"
        elif op == "FILTER":
            raw_val = args.get("value")
            if isinstance(raw_val, str) and raw_val.startswith("ns:"):
                display_val = args.get("value_label") or _mid_val(raw_val)
            else:
                display_val = raw_val
            v = str(display_val).replace('"', '\\"')
            arg_str = f"\"{args.get('attr')}\", \"{args.get('op')}\", \"{v}\""
        else:
            kv = [f"{k}={v}" for k, v in args.items()]
            arg_str = ", ".join(kv)

        line = f"{i}. {display_op}({arg_str})"
        if produces:
            line += f" → {produces}"
        lines.append(line)

    head = [f"{qid}：", f"Q: {(question or '').strip()}", "Plan"]
    return "\n".join(head + lines) + "\n"

# ==============================
# 5) 入口
# ==============================
@dataclass
class PipelineOutput:
    L1_ast: Any
    L2_native_steps: List[NativeStep]
    L2_native_plan_text: str
    L3b_visible_steps: List[Step]
    plan_text: str
    gated_reasons: List[str]
    L3b_visible_struct_steps: List[Dict[str, Any]] = field(default_factory=list)
    stage_linear_steps: List[Dict[str, Any]] = field(default_factory=list)
    # 轻量聚合标记（答案阶段处理；不引入新原语）
    answer_agg: Optional[str] = None
    answer_agg_var: Optional[str] = None

def compile_query(*, sparql: str, catalog: Optional[GraphCatalog]=None,
                  gate_property_path: bool=True, ignore_var_neq: bool=True) -> PipelineOutput:
    catalog = catalog or GraphCatalog()
    sa = parse_sparql(sparql or "SELECT ?x WHERE {}")

    native = build_sparql_native_linear(sa)
    native_text = render_native_plan_text(native)

    gd = decide_gate(sparql, sa, check_property_path=gate_property_path, ignore_var_neq=ignore_var_neq)
    if not gd.ok:
        return PipelineOutput(
            L1_ast=sa,
            L2_native_steps=native,
            L2_native_plan_text=native_text,
            L3b_visible_steps=[],
            plan_text=f"(gated: {', '.join(gd.reasons)})",
            gated_reasons=list(gd.reasons),
            answer_agg=None, answer_agg_var=None,
        )

    # 时间窗提取（NOT EXISTS || EXISTS）
    wins = _extract_time_windows(sparql)
    vis = build_visible_plan(sa, catalog, time_windows=wins)
    vis = _fold_type_filter_steps(vis)
    vis_struct = _normalize_visible_steps(vis, catalog)
    stage_steps = convert_minimal_to_stage_steps(vis_struct)
    vis_text = render_visible_text(vis, catalog)

    # 识别 COUNT
    m_cnt = re.search(r"SELECT\s+.*COUNT\s*\(\s*(\?[A-Za-z0-9_]+|\*)\s*\)", sparql, re.I | re.S)
    ans_agg = "count" if m_cnt else None
    ans_var = (m_cnt.group(1) if m_cnt else None)

    return PipelineOutput(
        L1_ast=sa,
        L2_native_steps=native,
        L2_native_plan_text=native_text,
        L3b_visible_steps=vis,
        L3b_visible_struct_steps=vis_struct,
        stage_linear_steps=stage_steps,
        plan_text=vis_text,
        gated_reasons=[],
        answer_agg=ans_agg, answer_agg_var=ans_var,
    )

# ----- 识别 “NOT EXISTS … || EXISTS …” 时间窗：更鲁棒的两阶段抽取 -----
_RE_NE_FROM = re.compile(r"NOT\s+EXISTS\s*\{\s*(\?\w+)\s+ns:([A-Za-z0-9_.]+)\.from\s+\?\w+\s*\}", re.I | re.S)
_RE_NE_TO   = re.compile(r"NOT\s+EXISTS\s*\{\s*(\?\w+)\s+ns:([A-Za-z0-9_.]+)\.to\s+\?\w+\s*\}",   re.I | re.S)
_RE_EX_FROM = re.compile(r"EXISTS\s*\{\s*(\?\w+)\s+ns:([A-Za-z0-9_.]+)\.from\s+(\?\w+)\s*\.\s*FILTER\s*\(\s*xsd:(?:dateTime|datetime)\s*\(\s*\3\s*\)\s*<=\s*\"([0-9:T\-]+)\"", re.I | re.S)
_RE_EX_TO   = re.compile(r"EXISTS\s*\{\s*(\?\w+)\s+ns:([A-Za-z0-9_.]+)\.to\s+(\?\w+)\s*\.\s*FILTER\s*\(\s*xsd:(?:dateTime|datetime)\s*\(\s*\3\s*\)\s*>=\s*\"([0-9:T\-]+)\"",   re.I | re.S)
def _extract_time_windows(raw: str) -> List[Tuple[str,str,str,str,str]]:
    ne_from = {(m.group(1), m.group(2)) for m in _RE_NE_FROM.finditer(raw)}
    ne_to   = {(m.group(1), m.group(2)) for m in _RE_NE_TO.finditer(raw)}
    ex_from = {}
    for m in _RE_EX_FROM.finditer(raw):
        ex_from[(m.group(1), m.group(2))] = m.group(4)
    ex_to = {}
    for m in _RE_EX_TO.finditer(raw):
        ex_to[(m.group(1), m.group(2))] = m.group(4)
    out = []
    for k in (ne_from & set(ex_from.keys())) | (ne_to & set(ex_to.keys())):
        L = ex_to.get(k, None); R = ex_from.get(k, None)
        if L and R:
            owner, base = k
            out.append((owner, base, f"{base}.from", f"{base}.to", L, R))
    return out

# ==============================
# 6) 自测（可本地运行）
# ==============================
if __name__ == "__main__":
    s = '''
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x
    WHERE {
      FILTER (?x != ns:m.0f8l9c)
      ns:m.0f8l9c ns:location.location.adjoin_s ?y .
      ?y ns:location.adjoining_relationship.adjoins ?x .
      ?x ns:common.topic.notable_types ns:m.01mp .
      ?x ns:location.country.administrative_divisions ns:m.013v_g .
    }
    ORDER BY DESC(xsd:datetime(?sk0))
    LIMIT 1
    '''
    cat = GraphCatalog(reverse_map={"location.location.adjoin_s":"location.adjoining_relationship.adjoins"})
    po = compile_query(sparql=s, catalog=cat)
    print("# L2 — 原生 SPARQL 线性 plan")
    print(po.L2_native_plan_text)
    print("\n# L3b — 可见 8 函数 plan（若未 gated）")
    print(po.plan_text)
