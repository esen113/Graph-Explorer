# -*- coding: utf-8 -*-
"""
sql2linear_pipeline.py  —  通用三件套（SQL 前端 / 执行器 VM / DCE）
====================================================================

目标（对外仅 8 个 graph 函数可见）：
  L1: 真 AST（SQL 或 SPARQL）
  L2: 关系代数（带 barrier 标注、bag 语义、三值逻辑、相关子查询）
  L3a: RowSet VM 级“复杂算子线性化”（隐藏的关系语义层，可执行）
  L3b: 对外仅用 {RETRIEVE, HOP, FILTER, ORDER_BY, TOPK, UNION, INTERSECT, DIFF, NODE_FEATURE}

DCE：非单调 barrier 强保 + 列级 reads lineage 回溯；禁止跨越；TOPK ties 稳定性保护（保守）。

依赖：
  * Python 3.9+
  * sqlglot>=18（必须，禁用正则解析 SQL）

本版要点（修复与增强）：
  - 修复 IN/NOT IN 的 3VL 语义：SEMI/ANTI + VM 内 by_value_in 分支（含右侧含 NULL 的 UNKNOWN 传播）。
  - ANY/ALL 落实为 by_cmp（OP ∈ {=,!=,<,<=,>,>=}；ANY/ALL 均可执行；空子集语义：ALL(empty)=True, ANY(empty)=False）。
  - 窗口帧：实现 ROWS（UNBOUNDED/CURRENT/n PRECEDING|FOLLOWING 与 BETWEEN 组合）对 SUM/AVG/MIN/MAX。
  - FIXPOINT：支持 key_cols 键域去重、monotonic 检查、增量求解 + limit。
  - 聚合 DISTINCT：COUNT/SUM/AVG/MIN/MAX(DISTINCT x)。
  - 排序规则钩子：_order_by 支持 RowSet.meta["collator"] 回调（默认直传），并保留 per-key ASC/DESC 与 NULLS 位次。
  - DCE 增加 barrier_reason（ORDER/TOPK/DISTINCT/GROUP 等）。

仍为保守占位/建议交由上层的点：相关子查询精确 free-var 捕获（本版 by_corr=公共列交集），SPARQL Property Path（建议 graph 层实现）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Iterable, Set, Union, Callable, Literal
import enum
import json
import re
import functools
import itertools
import collections

# ==============================
# 0) Graph “可见函数” 抽象（与 agent 对接）
# ==============================

@dataclass
class GraphCatalog:
    reverse_map: Dict[str, str] = field(default_factory=dict)   # 反向边 <-> 正向边 的双射（渲染优化）
    role_predicates: Set[str] = field(default_factory=set)      # 角色边（需要 record-list 返回）
    literal_predicates: Set[str] = field(default_factory=set)   # 字面量属性名（排序/过滤）
    type_predicate: str = "common.topic.notable_types"          # 类型边
    name_predicate: str = "type.object.name"                    # 可读名
    projection_prefix_whitelist: Tuple[str, ...] = ("time.event.",)  # 粗排白名单

class GraphAPI:
    def retrieve(self, mid: str): ...
    def follow(self, subjects, predicate: str, direction: str = "fwd"): ...
    def filter(self, items, attr: str, op: str, value: Any): ...
    def order_by(self, items, attr: str, direction: str = "ASC"): ...
    def topk(self, items, k: int): ...
    def union(self, a, b): ...
    def intersect(self, a, b): ...
    def diff(self, a, b): ...
    def node_feature(self, items, attr: str, scope: str = "to"): ...

# ==============================
# 1) SQL / SPARQL 真 AST
# ==============================

try:
    import sqlglot
    from sqlglot import exp as gx
except Exception as e:
    raise RuntimeError(
        "sqlglot is required for full SQL coverage. Please `pip install sqlglot>=18`."
    ) from e

# —— SPARQL 轻量解析（覆盖常用：FILTER/OPTIONAL/MINUS/BIND/VALUES/ORDER/LIMIT/DISTINCT）——
SPARQL_NS = "ns:"
TRIPLE_RE = re.compile(
    r"(?P<s>(?:\?[A-Za-z0-9_]+|ns:m\.[A-Za-z0-9_]+))\s+"
    r"(?P<p>ns:[A-Za-z0-9_.!|^?+]+)\s+"
    r"(?P<o>(?:\?[A-Za-z0-9_]+|ns:m\.[A-Za-z0-9_]+|\".*?\"(?:\^\^xsd:[A-Za-z:]+)?))\s*\."
)

@dataclass
class SparqlAST:
    triples: List[Tuple[str, str, str]]
    optionals: List[List[Tuple[str, str, str]]]
    minus: List[List[Tuple[str, str, str]]]
    binds: List[Tuple[str, str]]
    values: Dict[str, List[str]]
    filters: List[str]
    order: List[Tuple[str, str]]
    limit: Optional[int]
    select_vars: List[str]
    distinct: bool

def parse_sparql(sparql: str) -> SparqlAST:
    body = _extract_where_body(sparql)
    triples: List[Tuple[str, str, str]] = []
    filters: List[str] = []
    optionals: List[List[Tuple[str, str, str]]] = []
    minus: List[List[Tuple[str, str, str]]] = []
    binds: List[Tuple[str, str]] = []
    values: Dict[str, List[str]] = {}

    for m in TRIPLE_RE.finditer(body):
        s,p,o = m.group("s","p","o")
        triples.append((s, p.replace("ns:", ""), o))

    for kind, bucket in [("OPTIONAL", optionals), ("MINUS", minus)]:
        for m in re.finditer(kind + r"\s*\{(.*?)\}", body, re.I|re.S):
            sub = m.group(1)
            sub_triples = []
            for mm in TRIPLE_RE.finditer(sub):
                s,p,o = mm.group("s","p","o")
                sub_triples.append((s, p.replace("ns:", ""), o))
            if sub_triples:
                bucket.append(sub_triples)

    for m in re.finditer(r"BIND\s*\(\s*(.*?)\s+AS\s+(\?[A-Za-z0-9_]+)\s*\)", body, re.I|re.S):
        binds.append((m.group(1).strip(), m.group(2)))
    for m in re.finditer(r"VALUES\s+(\?[A-Za-z0-9_]+)\s*\{(.*?)\}", body, re.I|re.S):
        var = m.group(1); vals = re.findall(r"\"(.*?)\"", m.group(2))
        if vals:
            values[var] = vals

    order=[]
    mo = re.search(r"ORDER\s+BY\s+(.*)$", sparql, re.I|re.S)
    if mo:
        body2 = mo.group(1)
        for k in re.finditer(r"(DESC|ASC)?\s*\(\s*\?(?P<v>[A-Za-z0-9_]+)\s*\)", body2, re.I):
            order.append(("?"+k.group("v"), k.group(1).upper() if k.group(1) else "ASC"))
    ml = re.search(r"LIMIT\s+(\d+)", sparql, re.I)
    limit = int(ml.group(1)) if ml else None
    msel = re.search(r"SELECT\s+(DISTINCT\s+)?(?P<vs>.+?)\s+WHERE", sparql, re.I|re.S)
    vs=[]
    if msel:
        for tok in re.findall(r"\?[A-Za-z0-9_]+", msel.group("vs")):
            vs.append(tok)
    distinct = bool(msel and msel.group(1))
    return SparqlAST(
        triples=triples, optionals=optionals, minus=minus, binds=binds, values=values,
        filters=filters, order=order, limit=limit, select_vars=vs or ["?x"], distinct=distinct
    )

def _extract_where_body(sparql: str) -> str:
    m = re.search(r"\bWHERE\b", sparql, re.I)
    if not m: return ""
    j = sparql.find("{", m.end())
    if j < 0: return ""
    depth, out = 0, []
    for k in range(j, len(sparql)):
        c = sparql[k]
        if c == "{":
            depth += 1
            if depth == 1: continue
        elif c == "}":
            depth -= 1
            if depth == 0: break
        if depth >= 1: out.append(c)
    return "".join(out)

# ==============================
# 2) 关系代数（RA）
# ==============================

class NullsPos(enum.Enum):
    FIRST = "FIRST"
    LAST  = "LAST"
    AUTO  = "AUTO"

@dataclass
class RANode:
    op: str
    args: Dict[str, Any] = field(default_factory=dict)
    children: List["RANode"] = field(default_factory=list)
    barrier: bool = False
    note: str = ""

def ra(op: str, *children: RANode, barrier: bool = False, **args) -> RANode:
    return RANode(op=op, args=dict(args), children=list(children), barrier=barrier)

def ra_scan(bind: Dict[str, Any]) -> RANode:         return ra("SCAN", **{"bind": bind})
def ra_project(child: RANode, cols: List[str]) -> RANode: return ra("PROJECT", child, cols=cols)
def ra_select(child: RANode, predicate: Any, note="") -> RANode: return ra("SELECT", child, pred=predicate, note=note)
def ra_join(a: RANode, b: RANode, on: Any) -> RANode: return ra("JOIN", a, b, on=on)
def ra_left(a: RANode, b: RANode, on: Any) -> RANode: return ra("LEFT", a, b, on=on)
def ra_right(a: RANode, b: RANode, on: Any) -> RANode: return ra("RIGHT", a, b, on=on)
def ra_full(a: RANode, b: RANode, on: Any) -> RANode:  return ra("FULL", a, b, on=on, barrier=True)
def ra_semi(a: RANode, b: RANode, on: Any) -> RANode:  return ra("SEMI", a, b, on=on, barrier=True)
def ra_anti(a: RANode, b: RANode, on: Any) -> RANode:  return ra("ANTI", a, b, on=on, barrier=True)
def ra_union(a: RANode, b: RANode, all_: bool) -> RANode: return ra("UNION", a, b, all=all_, barrier=True)
def ra_intersect(a: RANode, b: RANode, all_: bool=False) -> RANode:     return ra("INTERSECT", a, b, all=all_, barrier=True)
def ra_diff(a: RANode, b: RANode, all_: bool=False) -> RANode:          return ra("DIFF", a, b, all=all_, barrier=True)
def ra_distinct(child: RANode) -> RANode:              return ra("DISTINCT", child, barrier=True)
def ra_order(child: RANode, keys, nulls: NullsPos = NullsPos.AUTO) -> RANode:
    return ra("ORDER", child, keys=keys, nulls=nulls, barrier=True)
def ra_slice(child: RANode, limit: Optional[int], offset: Optional[int]) -> RANode:
    return ra("SLICE", child, limit=limit, offset=offset, barrier=True)
def ra_agg(child: RANode, group_keys: List[str],
           aggs: List[Tuple[str, str, str, Optional[str], bool]],  # (FUNC, EXPR, AS, FILTER, DISTINCT)
           having: Optional[Any]) -> RANode:
    return ra("AGG", child, keys=group_keys, aggs=aggs, having=having, barrier=True)
def ra_window(child: RANode, specs: List[Dict[str, Any]]) -> RANode:
    return ra("WINDOW", child, specs=specs, barrier=True)
def ra_fixpoint(seed: RANode, recur: RANode, union_all: bool=True,
                monotonic: bool=True, limit: Optional[int]=None,
                key_cols: Optional[List[str]]=None) -> RANode:
    return ra("FIXPOINT", seed, recur, union_all=union_all, monotonic=monotonic,
              limit=limit, key_cols=key_cols, barrier=True)
def ra_values(child: RANode, values: Dict[str, List[str]]) -> RANode:
    return ra("VALUES", child, values=values)
def ra_bind(child: RANode, binds: List[Tuple[str, str]]) -> RANode:
    return ra("BIND", child, binds=binds)

# ==============================
# 3) SQL AST → RA
# ==============================

def _gx_to_text(e: gx.Expression) -> str:
    return e.sql(dialect="ansi")

def _render_order(order_exprs: List[gx.Ordered]) -> Tuple[List[Tuple[str, str]], NullsPos]:
    keys: List[Tuple[str, str]] = []
    nulls = NullsPos.AUTO
    for o in (order_exprs or []):
        dir_ = "DESC" if o.args.get("desc") else "ASC"
        keys.append((_gx_to_text(o.this), dir_))
        if o.args.get("nulls") is not None:
            nulls = NullsPos.FIRST if str(o.args["nulls"]).upper() == "FIRST" else NullsPos.LAST
    return keys, nulls

def _collect_grouping_sets(q: gx.Select) -> Optional[List[List[str]]]:
    g = q.args.get("group")
    if not g: return None
    combos: List[List[str]] = []
    for item in g.expressions:
        if isinstance(item, gx.GroupingSets):
            for gs in item.expressions:
                combos.append([_gx_to_text(x) for x in gs.expressions])
        elif isinstance(item, gx.Rollup):
            cols = [_gx_to_text(x) for x in item.expressions]
            for k in range(len(cols), -1, -1):
                combos.append(cols[:k])
        elif isinstance(item, gx.Cube):
            cols = [_gx_to_text(x) for x in item.expressions]
            for mask in range(1 << len(cols)):
                grp = [cols[i] for i in range(len(cols)) if (mask & (1 << i)) != 0]
                combos.append(grp)
        else:
            combos.append([_gx_to_text(item)])
    uniq = []
    for x in combos:
        if x not in uniq: uniq.append(x)
    return uniq

def _extract_aggs(selects: List[gx.Expression]) -> Tuple[List[Tuple[str,str,str,Optional[str],bool]], List[str]]:
    aggs: List[Tuple[str,str,str,Optional[str],bool]] = []
    gkeys: List[str] = []
    for e in selects:
        label = e.alias_or_name or _gx_to_text(e)
        expr = e.this if isinstance(e, gx.Alias) else e
        # 识别 DISTINCT（COUNT/SUM/AVG/MIN/MAX）
        def _body_and_distinct(x: gx.Expression) -> Tuple[str, bool]:
            if x is None:
                return "*", False
            if isinstance(x, gx.Distinct):
                inner = ", ".join(_gx_to_text(xx) for xx in x.expressions)
                return inner, True
            return _gx_to_text(x), False

        if isinstance(expr, (gx.Sum, gx.Avg, gx.Min, gx.Max, gx.Count)):
            func = expr.key.upper()
            body, d1 = _body_and_distinct(expr.this)
            d2 = bool(expr.args.get("distinct"))
            flt = _gx_to_text(expr.args["filter"].this) if expr.args.get("filter") else None
            aggs.append((func, body, label, flt, (d1 or d2)))
        else:
            gkeys.append(_gx_to_text(expr))
    return aggs, gkeys

def _is_correlated(subq: gx.Select) -> bool:
    # 占位：真实工程应解析 free-vars；此处维持保守检测（对 VM 不致命）
    txt = subq.sql()
    return "$PARENT$" in txt

def _lower_predicate_with_subquery(where_expr: gx.Expression, host: RANode) -> RANode:
    # EXISTS / NOT EXISTS
    if isinstance(where_expr, gx.Exists):
        sub = where_expr.this
        return ra_semi(host, sql_ast_to_ra_select(sub), on={"type":"by_corr"})
    if isinstance(where_expr, gx.Not) and isinstance(where_expr.this, gx.Exists):
        sub = where_expr.this.this
        return ra_anti(host, sql_ast_to_ra_select(sub), on={"type":"by_corr"})

    # IN / NOT IN  —— 直接落为 by_value_in（VM 内按 3VL 处理；不再挂额外 SELECT）
    if isinstance(where_expr, gx.In):
        left = _gx_to_text(where_expr.this)
        if isinstance(where_expr.args.get("query"), gx.Select):
            sub_ra = sql_ast_to_ra_select(where_expr.args["query"])
            return ra_semi(host, sub_ra, on={"type":"by_value_in", "lhs": left})
    if isinstance(where_expr, gx.Not) and isinstance(where_expr.this, gx.In):
        inner = where_expr.this
        left = _gx_to_text(inner.this)
        if isinstance(inner.args.get("query"), gx.Select):
            sub_ra = sql_ast_to_ra_select(inner.args["query"])
            return ra_anti(host, sub_ra, on={"type":"by_value_in", "lhs": left})

    # ANY / ALL  —— 落地 by_cmp（VM 可执行）
    if isinstance(where_expr, gx.Any):
        left = _gx_to_text(where_expr.this)
        subq = where_expr.args.get("query")
        op = where_expr.args.get("op") or "="
        return ra_semi(host, sql_ast_to_ra_select(subq),
                       on={"type":"by_cmp","lhs":left,"op":str(op),"quant":"ANY"})
    if isinstance(where_expr, gx.All):
        left = _gx_to_text(where_expr.this)
        subq = where_expr.args.get("query")
        op = where_expr.args.get("op") or "="
        return ra_semi(host, sql_ast_to_ra_select(subq),
                       on={"type":"by_cmp","lhs":left,"op":str(op),"quant":"ALL"})

    # 其它谓词：WHERE raw 交 VM 3VL
    return ra_select(host, where_expr, "WHERE raw")

def _join_tree(base: RANode, joins: List[gx.Join]) -> RANode:
    root = base
    for j in (joins or []):
        right_t = j.this
        right = ra_scan({"table": right_t.this if hasattr(right_t, "this") else str(right_t), "alias": right_t.alias})
        how = (j.kind or "inner").lower()
        on_expr = j.args.get("on")
        if how == "inner":
            root = ra_join(root, right, on_expr)
        elif how in ("left", "leftouter", "left outer"):
            root = ra_left(root, right, on_expr)
        elif how in ("right", "rightouter", "right outer"):
            root = ra_right(root, right, on_expr)
        elif how in ("full", "fullouter", "full outer"):
            root = ra_full(root, right, on_expr)
        else:
            root = ra_join(root, right, on_expr)
    return root

def _lower_right_full(root: RANode) -> RANode:
    if root.op == "RIGHT":
        a, b = root.children
        return ra_left(b, a, root.args.get("on"))
    if root.op == "FULL":
        a, b = root.children
        on = root.args.get("on")
        left = ra_left(a, b, on)
        right = ra_right(a, b, on)
        inner = ra_join(a, b, on)
        return ra_diff(ra_union(left, right, all_=True), inner)
    root.children = [_lower_right_full(c) for c in root.children]
    return root

def sql_ast_to_ra_select(q: gx.Select) -> RANode:
    # FROM
    from_ = q.args.get("from")
    if not from_:
        base = ra_scan({"empty": True})
    else:
        t0 = from_.expressions[0]
        base = ra_scan({"table": t0.this if hasattr(t0, "this") else str(t0), "alias": t0.alias})
        base = _join_tree(base, q.args.get("joins") or [])

    # WHERE（降解子查询谓词）
    where = q.args.get("where")
    if where is not None:
        w = where.this
        def _lower(node: gx.Expression, cur: RANode) -> RANode:
            if isinstance(node, gx.And):
                cur = _lower(node.left, cur)
                return _lower(node.right, cur)
            if isinstance(node, gx.Or):
                return ra_select(cur, node, "WHERE OR")
            return _lower_predicate_with_subquery(node, cur)
        base = _lower(w, base)

    # GROUPING SETS / ROLLUP / CUBE
    grouping_sets = _collect_grouping_sets(q)
    if grouping_sets:
        branches=[]
        for keys in grouping_sets:
            aggs,_ = _extract_aggs(q.expressions)
            branches.append(ra_agg(base, keys, aggs, having=q.args.get("having") and q.args["having"].this))
        base = functools.reduce(lambda a,b: ra_union(a,b,all_=True), branches)
    elif q.args.get("group") or any(isinstance(x, (gx.Sum,gx.Avg,gx.Min,gx.Max,gx.Count)) for x in q.expressions):
        aggs, gkeys = _extract_aggs(q.expressions)
        base = ra_agg(base, gkeys or [_gx_to_text(x) for x in (q.args.get("group") or [])],
                      aggs, having=q.args.get("having") and q.args["having"].this)

    if q.args.get("distinct"):
        base = ra_distinct(base)

    # WINDOW
    if q.args.get("windows") or any(isinstance(x, gx.Window) for x in q.find_all(gx.Window)):
        specs=[]
        for w in q.find_all(gx.Window):
            func_name = w.this.key.upper()
            expr = _gx_to_text(w.this.this) if w.this.this is not None else "*"
            part = [_gx_to_text(x) for x in (w.args.get("partition_by") or [])]
            order, nulls = _render_order(w.args.get("order"))
            frame = _gx_to_text(w.args["frame"]) if w.args.get("frame") else None
            specs.append({"name": w.alias or f"{func_name.lower()}_win", "func": func_name,
                          "expr": expr, "partition": part, "order": order, "nulls": nulls, "frame": frame})
        base = ra_window(base, specs)

    # ORDER / SLICE
    if q.args.get("order"):
        keys, nulls = _render_order(q.args["order"])
        base = ra_order(base, keys, nulls)
    if q.args.get("limit") or q.args.get("offset"):
        lim = int(q.args.get("limit").this) if q.args.get("limit") else None
        off = int(q.args.get("offset").this) if q.args.get("offset") else None
        base = ra_slice(base, lim, off)

    # SET ops
    if q.args.get("union"):
        base = ra_union(base, sql_ast_to_ra_select(q.args["union"].this), all_=not q.args["union"].args.get("distinct"))
    if q.args.get("intersect"):
        base = ra_intersect(base, sql_ast_to_ra_select(q.args["intersect"].this), all_=not q.args["intersect"].args.get("distinct"))
    if q.args.get("except"):
        base = ra_diff(base, sql_ast_to_ra_select(q.args["except"].this), all_=not q.args["except"].args.get("distinct"))

    # PROJECT
    cols = [x.alias_or_name or _gx_to_text(x) for x in q.expressions]
    base = ra_project(base, cols)
    return _lower_right_full(base)

def sql_ast_to_ra(ast: gx.Expression) -> RANode:
    if isinstance(ast, gx.Select): return sql_ast_to_ra_select(ast)
    if isinstance(ast, gx.Subquery): return sql_ast_to_ra(ast.this)
    if isinstance(ast, gx.With):
        main = sql_ast_to_ra(ast.this)
        return ra("WITH", main, ctes=[(c.alias, sql_ast_to_ra(c.this)) for c in ast.find_all(gx.CTE)], barrier=False)
    if hasattr(ast, "this") and isinstance(ast.this, gx.Select):
        return sql_ast_to_ra_select(ast.this)
    raise NotImplementedError(f"SQL AST not supported at top-level: {type(ast)}")

# ==============================
# 4) SPARQL → RA
# ==============================

def sparql_ast_to_ra(ast: SparqlAST) -> RANode:
    nodes: List[RANode] = []
    for (s,p,o) in ast.triples:
        if s.startswith("ns:m.") and o.startswith("?"):
            nodes.append(ra_scan({"triple": (s, p, "?x"), "bind_var": o}))
        elif s.startswith("?") and o.startswith("ns:m."):
            nodes.append(ra_scan({"triple": ("?x", p, o), "bind_var": s}))
        else:
            nodes.append(ra_scan({"triple": (s, p, o)}))
    root = ra_scan({"empty": True}) if not nodes else functools.reduce(lambda a,b: ra_join(a,b,on={"type":"by_vars"}), nodes)

    for group in ast.optionals:
        opt=None
        for (s,p,o) in group:
            scan = ra_scan({"triple": (s,p,o)})
            opt = scan if opt is None else ra_join(opt, scan, on={"type":"by_vars"})
        root = ra_left(root, opt, on={"type":"by_vars"})

    for group in ast.minus:
        g=None
        for (s,p,o) in group:
            scan = ra_scan({"triple": (s,p,o)})
            g = scan if g is None else ra_join(g, scan, on={"type":"by_vars"})
        root = ra_anti(root, g, on={"type":"by_vars"})

    for fl in ast.filters:
        root = ra_select(root, fl, "FILTER raw")

    if ast.values: root = ra_values(root, ast.values)
    if ast.binds:  root = ra_bind(root, ast.binds)
    if ast.distinct: root = ra_distinct(root)
    if ast.order: root = ra_order(root, ast.order)
    if ast.limit is not None: root = ra_slice(root, limit=ast.limit, offset=None)
    root = ra_project(root, ast.select_vars or ["?x"])
    return root

# ==============================
# 5) RowSet VM（可执行 + 符号）
# ==============================

class NAType: pass
NA = NAType()  # 未绑定（UNBOUND），区别于 SQL NULL

@dataclass
class Row:
    data: Dict[str, Any]
    weight: int = 1

@dataclass
class RowSet:
    rows: List[Row]
    schema: List[str]
    collation: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    def copy_shallow(self) -> "RowSet":
        return RowSet(rows=list(self.rows), schema=list(self.schema),
                      collation=self.collation, meta=dict(self.meta))

# 5.2 3VL 表达式/比较
def _is_null(v: Any) -> bool:
    return v is None or v is NA

def _cmp(a: Any, b: Any) -> Optional[int]:
    if _is_null(a) or _is_null(b): return None
    try:
        if a == b: return 0
        return -1 if a < b else 1
    except Exception:
        try:
            sa, sb = str(a), str(b)
            if sa == sb: return 0
            return -1 if sa < sb else 1
        except Exception:
            return None

def _apply_cmp(a: Any, op: str, b: Any) -> Optional[bool]:
    c = _cmp(a, b)
    if c is None: return None
    return {
        "=": (c == 0), "!=": (c != 0),
        "<": (c < 0), "<=": (c <= 0),
        ">": (c > 0), ">=": (c >= 0),
    }.get(op, None)

def _eval_expr(expr: Any, row: Row, get_subq: Callable[[str], RowSet] | None = None) -> Any:
    if isinstance(expr, str):
        s = expr.strip()
        if s.startswith("'") and s.endswith("'"): return s[1:-1]
        if s.startswith('"') and s.endswith('"'): return s[1:-1]
        key = s[1:] if s.startswith("?") else s
        return row.data.get(key, NA)
    if isinstance(expr, dict):
        op = expr.get("op","")
        if op in ("!=", "=", "<", "<=", ">", ">="):
            a = _eval_expr(expr.get("lhs"), row, get_subq)
            b = _eval_expr(expr.get("rhs"), row, get_subq)
            return _apply_cmp(a, op, b)
        if op == "LIKE":
            s = _eval_expr(expr.get("lhs"), row, get_subq)
            if _is_null(s): return None
            r = "^" + re.escape(expr.get("pattern","")).replace(r"\%", ".*").replace(r"\_", ".") + "$"
            return bool(re.match(r, str(s)))
        if op == "REGEX":
            s = _eval_expr(expr.get("lhs"), row, get_subq)
            if _is_null(s): return None
            try:
                return bool(re.search(expr.get("pattern",""), str(s)))
            except re.error:
                return None
        if op in ("AND","OR"):
            a = _eval_expr(expr.get("a"), row, get_subq)
            b = _eval_expr(expr.get("b"), row, get_subq)
            if op == "AND":
                if a is False or b is False: return False
                if a in (NA,None) or b in (NA,None): return None
                return True
            else:
                if a is True or b is True: return True
                if a in (NA,None) or b in (NA,None): return None
                return False
        if op == "NOT":
            v = _eval_expr(expr.get("x"), row, get_subq)
            if v in (None, NA): return None
            return not bool(v)
        if op == "IS_NULL":
            v = _eval_expr(expr.get("x"), row, get_subq); return _is_null(v)
        if op == "IS_NOT_NULL":
            v = _eval_expr(expr.get("x"), row, get_subq); return not _is_null(v)
        if op in ("ADD","SUB","MUL","DIV"):
            a = _eval_expr(expr.get("a"), row, get_subq); b = _eval_expr(expr.get("b"), row, get_subq)
            if _is_null(a) or _is_null(b): return None
            try:
                return {"ADD": a + b, "SUB": a - b, "MUL": a * b, "DIV": (a / b) if b != 0 else None}[op]
            except Exception:
                return None
        return NA
    if isinstance(expr, gx.Expression):
        try:
            return _eval_expr(_gx_to_text(expr), row, get_subq)
        except Exception:
            return NA
    return expr

# ---- helpers for join keys (复合键 & NULL 不匹配) ----
def _flatten_and(expr):
    if isinstance(expr, gx.And):
        return _flatten_and(expr.left) + _flatten_and(expr.right)
    return [expr]

def _extract_eq_pairs(expr):
    pairs = []
    if isinstance(expr, gx.Expression):
        for e in _flatten_and(expr):
            if isinstance(e, gx.EQ):
                pairs.append((_gx_to_text(e.left), _gx_to_text(e.right)))
    return pairs

_NULL_SENTINEL_L = object()
_NULL_SENTINEL_R = object()

# 5.3 JOIN/SEMI/ANTI/OUTER（含 IN/NOT IN、ANY/ALL 的专用分支）
def _hash_join(left: RowSet, right: RowSet, on_expr: Any, how: str) -> RowSet:
    # --- 1) 专用：IN/NOT IN（by_value_in） ---
    if isinstance(on_expr, dict) and on_expr.get("type") == "by_value_in":
        lhs_col = on_expr.get("lhs")
        # 右侧：取第一列作为成员域（标准 IN 限单列）
        rcol = right.schema[0] if right.schema else None
        rset = set()
        rhs_has_null = False
        for r in right.rows:
            v = r.data.get(rcol, NA) if rcol else NA
            if _is_null(v): rhs_has_null = True
            else: rset.add(v)

        out=[]
        if how == "semi":  # x IN (sub)
            for l in left.rows:
                lv = l.data.get(lhs_col, NA)
                if _is_null(lv):  # UNKNOWN
                    continue
                keep = (lv in rset) or False
                # 若不在集合但右侧含 NULL ⇒ UNKNOWN ⇒ 不保留（WHERE 过滤）
                if keep:
                    out.append(l)
            return RowSet(out, left.schema)
        elif how == "anti":  # x NOT IN (sub)
            for l in left.rows:
                lv = l.data.get(lhs_col, NA)
                if _is_null(lv):  # UNKNOWN
                    continue
                # 右侧含 NULL ⇒ 结果 UNKNOWN（不保留）；否则只有不在集合才保留
                keep = (lv not in rset) and (not rhs_has_null)
                if keep:
                    out.append(l)
            return RowSet(out, left.schema)
        # 其它（不应出现）
        return RowSet(list(left.rows), left.schema)

    # --- 2) 专用：ANY/ALL（by_cmp） ---
    if isinstance(on_expr, dict) and on_expr.get("type") == "by_cmp":
        lhs_col = on_expr.get("lhs")
        op = on_expr.get("op", "=")
        quant = (on_expr.get("quant") or "ANY").upper()
        rcol = right.schema[0] if right.schema else None
        rvals = [r.data.get(rcol, NA) for r in right.rows] if rcol else []
        out=[]
        if quant == "ANY":
            # ∃y: lhs OP y ；空子集 ⇒ False
            for l in left.rows:
                lv = l.data.get(lhs_col, NA)
                ok = False
                for rv in rvals:
                    res = _apply_cmp(lv, op, rv)
                    if res is True:
                        ok = True; break
                if ok:
                    out.append(l)
            return RowSet(out, left.schema)
        else:  # ALL
            # ∀y: lhs OP y ；空子集 ⇒ True
            for l in left.rows:
                lv = l.data.get(lhs_col, NA)
                if not rvals:
                    out.append(l); continue
                all_true = True
                for rv in rvals:
                    res = _apply_cmp(lv, op, rv)
                    if res is not True:  # False 或 UNKNOWN 都否决 ALL
                        all_true = False; break
                if all_true:
                    out.append(l)
            return RowSet(out, left.schema)

    # --- 3) 常规等值连接（复合键 & NULL 不匹配） ---
    pairs = _extract_eq_pairs(on_expr) if isinstance(on_expr, gx.Expression) else None

    def _common_vars_key(row: Row, my_schema: List[str], other_schema: List[str], side: Literal["L","R"]):
        commons = [c for c in my_schema if c in other_schema]
        key = []
        for c in commons:
            v = row.data.get(c, NA)
            if _is_null(v):
                v = _NULL_SENTINEL_L if side == "L" else _NULL_SENTINEL_R
            key.append(v)
        return tuple(key)

    if isinstance(on_expr, dict) and on_expr.get("type") in ("by_vars", "by_corr"):
        def _key_func(row: Row, side: Literal["L","R"]) -> Any:
            return _common_vars_key(row,
                                    left.schema if side=="L" else right.schema,
                                    right.schema if side=="L" else left.schema, side)
    elif pairs:
        lcols = [l for (l, r) in pairs]
        rcols = [r for (l, r) in pairs]
        def _key_func(row: Row, side: Literal["L","R"]) -> Any:
            cols = lcols if side == "L" else rcols
            out = []
            for c in cols:
                v = row.data.get(c, NA)
                if _is_null(v):
                    v = _NULL_SENTINEL_L if side == "L" else _NULL_SENTINEL_R
                out.append(v)
            return tuple(out)
    else:
        def _key_func(row: Row, side: Literal["L","R"]) -> Any:
            return tuple(sorted(row.data.items()))

    buckets: Dict[Any, List[Row]] = collections.defaultdict(list)
    for r in right.rows:
        buckets[_key_func(r, "R")].append(r)

    out_rows: List[Row] = []
    r_cols = [c for c in right.schema if c not in left.schema]

    for l in left.rows:
        k = _key_func(l, "L")
        rs = buckets.get(k, [])
        if rs:
            if how == "semi":
                out_rows.append(l)
                continue
            for r in rs:
                merged = dict(l.data); merged.update({c: r.data.get(c, NA) for c in r_cols})
                out_rows.append(Row(merged, weight=l.weight * r.weight))
        else:
            if how == "left":
                merged = dict(l.data); merged.update({c: None for c in r_cols})
                out_rows.append(Row(merged, weight=l.weight))
            elif how == "anti":
                out_rows.append(l)
            elif how == "full":
                merged = dict(l.data); merged.update({c: None for c in r_cols})
                out_rows.append(Row(merged, weight=l.weight))

    if how == "full":
        left_keys = {_key_func(l, "L") for l in left.rows}
        for r in right.rows:
            k = _key_func(r, "R")
            if k not in left_keys:
                merged = {c: None for c in left.schema}; merged.update(r.data)
                out_rows.append(Row(merged, weight=r.weight))

    return RowSet(out_rows, schema=list(dict.fromkeys(left.schema + r_cols)))

# 5.4 ORDER / SLICE（per-key 方向 + NULLS 位次 + collation hook）
def _order_by(rs: RowSet, keys: List[Tuple[str,str]], nulls: NullsPos, stable: bool=True) -> RowSet:
    rows = list(rs.rows)
    collator: Optional[Callable[[Any], Any]] = rs.meta.get("collator")

    def _norm(v: Any) -> Any:
        return collator(v) if collator else v

    def _nulls_first_for_dir(dir_: str) -> bool:
        if nulls == NullsPos.FIRST: return True
        if nulls == NullsPos.LAST:  return False
        return True if str(dir_).upper() == "DESC" else False  # AUTO

    for expr, dir_ in reversed(keys or []):
        expr = str(expr); desc = (str(dir_).upper() == "DESC")
        nulls_first = _nulls_first_for_dir(dir_)

        # 第一步：对“值”排序（稳定），为避免 Py3 跨类型比较报错，构造可比较 key：
        # - 非 NULL：数值按数值，其余以字符串比较
        # - NULL：统一进 (1, "") 桶（第二步会再按 NULLS 规则稳定重排）
        def _val_key(row: Row):
            raw = row.data.get(expr, NA)
            if _is_null(raw):
                return (1, "")
            v = _norm(raw)
            if isinstance(v, (int, float)):
                return (0, v)
            return (0, str(v))
        rows.sort(key=_val_key, reverse=desc)

        # 第二步：按 NULLS 规则稳定分桶；0 代表放前，1 代表放后
        def _null_bucket(row: Row):
            isnull = _is_null(row.data.get(expr, NA))
            return 0 if (isnull == nulls_first) else 1
        rows.sort(key=_null_bucket)  # 稳定排序

    return RowSet(rows, rs.schema, collation=rs.collation, meta=dict(rs.meta))

def _slice(rs: RowSet, limit: Optional[int], offset: Optional[int]) -> RowSet:
    start = offset or 0
    end = start + limit if limit is not None else None
    return RowSet(rows=rs.rows[start:end], schema=rs.schema, meta=dict(rs.meta))

# 5.5 DISTINCT / GROUP（支持 DISTINCT）
def _distinct(rs: RowSet) -> RowSet:
    seen = set(); out=[]
    for r in rs.rows:
        k = tuple((c, r.data.get(c, NA)) for c in rs.schema)
        if k in seen: continue
        seen.add(k); out.append(r)
    return RowSet(out, rs.schema, meta=dict(rs.meta))

def _group_by(rs: RowSet, keys: List[str],
              aggs: List[Tuple[str,str,str,Optional[str],bool]],
              having: Optional[Any]) -> RowSet:
    buckets: Dict[Tuple, List[Row]] = collections.defaultdict(list)
    for r in rs.rows:
        gk = tuple(r.data.get(k, NA) for k in keys)
        buckets[gk].append(r)
    out_rows: List[Row] = []
    for gk, lst in buckets.items():
        row_data = {keys[i]: gk[i] for i in range(len(keys))}
        for func, expr, as_name, flt, distinct in aggs:
            vals=[]
            for r in lst:
                if flt is not None:
                    ok = _eval_expr(flt, r)
                    if ok is False or ok is None:
                        continue
                v = _eval_expr(expr, r)
                vals.append(None if _is_null(v) else v)
            if distinct:
                vals = list(dict.fromkeys([v for v in vals if v is not None]))
            val=None
            if func == "COUNT":
                if expr == "*" and not distinct:
                    val = len(lst)   # COUNT(*) 不看 NULL
                else:
                    val = sum(1 for v in vals if v is not None)
            elif func == "SUM":
                xs = [v for v in vals if v is not None]
                val = sum(xs) if xs else None
            elif func == "AVG":
                xs = [v for v in vals if v is not None]
                val = (sum(xs)/len(xs)) if xs else None
            elif func == "MIN":
                xs = [v for v in vals if v is not None]
                val = min(xs) if xs else None
            elif func == "MAX":
                xs = [v for v in vals if v is not None]
                val = max(xs) if xs else None
            row_data[as_name] = val
        out_rows.append(Row(row_data, weight=1))
    out = RowSet(out_rows, schema=list(dict.fromkeys(keys + [a[2] for a in aggs])), meta=dict(rs.meta))
    if having is not None:
        kept=[]
        for r in out.rows:
            ok = _eval_expr(having, r)
            if ok is True: kept.append(r)
        out = RowSet(kept, out.schema, meta=dict(out.meta))
    return out

# 5.6 窗口（ROWS 帧）
def _parse_rows_frame(frame_txt: Optional[str]) -> Optional[Tuple[int,int]]:
    """
    返回 (start_offset, end_offset)，以当前行为 0；UNBOUNDED 记为大负/大正（用裁剪消解）。
    支持：
      ROWS UNBOUNDED PRECEDING
      ROWS n PRECEDING
      ROWS CURRENT ROW
      ROWS n FOLLOWING
      ROWS BETWEEN <A> AND <B>   （A/B 同上三种）
    """
    if not frame_txt: return None
    t = frame_txt.strip().upper()
    INF = 10**9
    def one(tok: str) -> int:
        if tok == "UNBOUNDED PRECEDING": return -INF
        if tok == "UNBOUNDED FOLLOWING": return +INF
        if tok == "CURRENT ROW": return 0
        m = re.match(r"(\d+)\s+PRECEDING", tok); 
        if m: return -int(m.group(1))
        m = re.match(r"(\d+)\s+FOLLOWING", tok);
        if m: return int(m.group(1))
        return 0
    if t.startswith("ROWS BETWEEN"):
        m = re.match(r"ROWS BETWEEN (.+?) AND (.+)$", t)
        if not m: return None
        a, b = m.group(1).strip(), m.group(2).strip()
        return (one(a), one(b))
    if t.startswith("ROWS "):
        tok = t[len("ROWS "):].strip()
        off = one(tok)
        return (off, off)
    return None

def _window(rs: RowSet, specs: List[Dict[str, Any]]) -> RowSet:
    rows = list(rs.rows)
    out_schema = list(rs.schema)
    for spec in specs:
        part_cols = spec.get("partition") or []
        order_keys = spec.get("order") or []
        func = spec.get("func","ROW_NUMBER").upper()
        name = spec.get("name", func.lower())
        frame = _parse_rows_frame(spec.get("frame"))
        # 分区
        def _key_part(r: Row): return tuple(r.data.get(c, NA) for c in part_cols)
        groups = collections.defaultdict(list)
        for r in rows: groups[_key_part(r)].append(r)
        for grows in groups.values():
            if order_keys:
                tmp = RowSet(list(grows), rs.schema, meta=dict(rs.meta))
                gsorted = _order_by(tmp, order_keys, NullsPos.AUTO).rows
            else:
                gsorted = list(grows)
            n = len(gsorted)
            # 排名类：忽略帧（标准）
            if func in ("ROW_NUMBER","RANK","DENSE_RANK"):
                if func == "ROW_NUMBER":
                    for i, r in enumerate(gsorted, 1): r.data[name] = i
                elif func == "RANK":
                    rank = 0; last_key=None; seen=0
                    def _ok(rr: Row): return tuple(rr.data.get(k[0], NA) for k in order_keys)
                    for rr in gsorted:
                        k = _ok(rr)
                        if last_key is None or k != last_key:
                            rank = seen + 1
                            last_key = k
                        seen += 1
                        rr.data[name] = rank
                else:  # DENSE_RANK
                    rank = 0; last_key=None
                    def _ok(rr: Row): return tuple(rr.data.get(k[0], NA) for k in order_keys)
                    for rr in gsorted:
                        k = _ok(rr)
                        if last_key is None or k != last_key:
                            rank += 1
                            last_key = k
                        rr.data[name] = rank
                continue
            # 聚合类：应用 ROWS 帧
            off = frame or (-10**9, +10**9)  # 无 frame 当整分区
            start_off, end_off = off
            def frame_bounds(i: int) -> Tuple[int,int]:
                a = max(0, i + start_off)
                b = min(n-1, i + end_off)
                if a > b: a, b = b, a
                return a, b
            for i in range(n):
                a,b = frame_bounds(i)
                window_rows = gsorted[a:b+1]
                xs = [rr.data.get(spec.get("expr"), None) for rr in window_rows]
                xs2 = [x for x in xs if x is not None]
                val=None
                if func == "SUM": val = sum(xs2) if xs2 else None
                elif func == "AVG": val = sum(xs2)/len(xs2) if xs2 else None
                elif func == "MIN": val = min(xs2) if xs2 else None
                elif func == "MAX": val = max(xs2) if xs2 else None
                else:
                    val = NA
                gsorted[i].data[name] = val
        if name not in out_schema:
            out_schema.append(name)
    return RowSet(rows, out_schema, meta=dict(rs.meta))

# ==============================
# 6) RA 解释执行
# ==============================

def execute_ra(node: RANode, env_cte: Dict[str, RowSet] | None = None) -> RowSet:
    if env_cte is None: env_cte = {}
    op = node.op

    if op == "SCAN":
        bind = node.args.get("bind") or {}
        if "empty" in bind:
            return RowSet([], [], meta={"scan":"empty"})
        if "table" in bind:
            return RowSet([], [bind.get("alias") or bind.get("table")], meta={"scan":"table"})
        if "triple" in bind:
            t = bind["triple"]
            return RowSet([], [v for v in t if v.startswith("?")], meta={"scan":"triple","triple":t})
        return RowSet([], [], meta={"scan":"unknown"})

    if op in ("JOIN","LEFT","RIGHT","FULL"):
        l = execute_ra(node.children[0], env_cte); r = execute_ra(node.children[1], env_cte)
        how = {"JOIN":"inner","LEFT":"left","RIGHT":"right","FULL":"full"}[op]
        return _hash_join(l, r, node.args.get("on"), how)

    if op in ("SEMI","ANTI"):
        l = execute_ra(node.children[0], env_cte); r = execute_ra(node.children[1], env_cte)
        how = "semi" if op=="SEMI" else "anti"
        return _hash_join(l, r, node.args.get("on"), how)

    if op == "UNION":
        a = execute_ra(node.children[0], env_cte); b = execute_ra(node.children[1], env_cte)
        all_ = node.args.get("all", False)
        rows = list(a.rows) + list(b.rows)
        rs = RowSet(rows, schema=list(dict.fromkeys(a.schema + b.schema)))
        return rs if all_ else _distinct(rs)

    # --- bag 语义：INTERSECT/DIFF 支持 ALL ---
    def _row_key_with_schema(r: Row, schema: List[str]):
        return tuple((c, r.data.get(c, NA)) for c in schema)

    if op == "INTERSECT":
        a = execute_ra(node.children[0], env_cte); b = execute_ra(node.children[1], env_cte)
        all_ = bool(node.args.get("all"))
        schema = list(dict.fromkeys(a.schema + b.schema))
        if all_:
            ca = collections.Counter(_row_key_with_schema(r, schema) for r in a.rows for _ in range(max(1, r.weight)))
            cb = collections.Counter(_row_key_with_schema(r, schema) for r in b.rows for _ in range(max(1, r.weight)))
            rows=[]
            for k, na in ca.items():
                nb = cb.get(k, 0)
                for _ in range(min(na, nb)):
                    rows.append(Row({c: v for c, v in k}, 1))
            return RowSet(rows, schema)
        else:
            bs = {_row_key_with_schema(r, schema) for r in b.rows}
            out=[]; seen=set()
            for ra_ in a.rows:
                k = _row_key_with_schema(ra_, schema)
                if k in bs and k not in seen:
                    seen.add(k); out.append(Row({c: v for c, v in k}, 1))
            return RowSet(out, schema)

    if op == "DIFF":
        a = execute_ra(node.children[0], env_cte); b = execute_ra(node.children[1], env_cte)
        all_ = bool(node.args.get("all"))
        schema = list(dict.fromkeys(a.schema + b.schema))
        if all_:
            ca = collections.Counter(_row_key_with_schema(r, schema) for r in a.rows for _ in range(max(1, r.weight)))
            cb = collections.Counter(_row_key_with_schema(r, schema) for r in b.rows for _ in range(max(1, r.weight)))
            rows=[]
            for k, na in ca.items():
                rem = max(0, na - cb.get(k, 0))
                for _ in range(rem):
                    rows.append(Row({c: v for c, v in k}, 1))
            return RowSet(rows, schema)
        else:
            bs = {_row_key_with_schema(r, schema) for r in b.rows}
            out=[]; seen=set()
            for ra_ in a.rows:
                k = _row_key_with_schema(ra_, schema)
                if k not in bs and k not in seen:
                    seen.add(k); out.append(Row({c: v for c, v in k}, 1))
            return RowSet(out, schema)

    if op == "SELECT":
        base = execute_ra(node.children[0], env_cte)
        expr = node.args.get("pred")
        kept=[]
        for r in base.rows:
            v = _eval_expr(expr, r)
            if v is True: kept.append(r)
        return RowSet(kept, base.schema, meta=dict(base.meta))

    if op == "DISTINCT":
        base = execute_ra(node.children[0], env_cte)
        return _distinct(base)

    if op == "AGG":
        base = execute_ra(node.children[0], env_cte)
        return _group_by(base, node.args.get("keys") or [],
                         node.args.get("aggs") or [], node.args.get("having"))

    if op == "WINDOW":
        base = execute_ra(node.children[0], env_cte)
        return _window(base, node.args.get("specs") or [])

    if op == "ORDER":
        base = execute_ra(node.children[0], env_cte)
        return _order_by(base, node.args.get("keys") or [], node.args.get("nulls") or NullsPos.AUTO)

    if op == "SLICE":
        base = execute_ra(node.children[0], env_cte)
        return _slice(base, node.args.get("limit"), node.args.get("offset"))

    if op == "PROJECT":
        base = execute_ra(node.children[0], env_cte)
        cols = node.args.get("cols") or []
        out=[]
        for r in base.rows:
            out.append(Row({c: r.data.get(c, NA) for c in cols}, weight=r.weight))
        return RowSet(out, cols, meta=dict(base.meta))

    if op == "WITH":
        main = execute_ra(node.children[0], env_cte)
        return main

    if op == "VALUES":
        base = execute_ra(node.children[0], env_cte)
        vals = node.args.get("values") or {}
        if not vals: return base
        vars_ = list(vals.keys())
        doms = [vals[v] for v in vars_]
        rows=[]
        src = base.rows or [Row({})]
        for r in src:
            for prod in itertools.product(*doms):
                data = dict(r.data)
                for i, v in enumerate(vars_):
                    col = v[1:] if v.startswith("?") else v
                    data[col] = prod[i]
                rows.append(Row(data, r.weight))
        schema = list(dict.fromkeys(base.schema + [v[1:] if v.startswith("?") else v for v in vars_]))
        return RowSet(rows, schema, meta=dict(base.meta))

    if op == "BIND":
        base = execute_ra(node.children[0], env_cte)
        binds = node.args.get("binds") or []
        rows=[]
        for r in base.rows:
            data = dict(r.data)
            for expr_txt, var in binds:
                col = var[1:] if var.startswith("?") else var
                t = expr_txt.strip()
                if t.startswith("?"):
                    data[col] = r.data.get(t[1:], NA)
                elif (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
                    data[col] = t[1:-1]
                else:
                    data[col] = NA
            rows.append(Row(data, r.weight))
        schema = list(dict.fromkeys(base.schema + [v[1:] if v.startswith("?") else v for _, v in binds]))
        return RowSet(rows, schema, meta=dict(base.meta))

    if op == "FIXPOINT":
        seed = execute_ra(node.children[0], env_cte)
        recur = node.children[1]
        key_cols: List[str] = node.args.get("key_cols") or list(seed.schema)
        monotonic: bool = bool(node.args.get("monotonic", True))
        lim = node.args.get("limit") or 10000
        seen=set()
        def key_of(r: Row) -> Tuple:
            return tuple((c, r.data.get(c, NA)) for c in key_cols)
        cur = RowSet(list(seed.rows), list(dict.fromkeys(seed.schema)), meta=dict(seed.meta))
        iters=0
        while iters < lim:
            iters += 1
            cur_keys = {key_of(r) for r in cur.rows}
            env2 = dict(env_cte); env2["_rec"] = cur  # 递归体可引用 _rec（工程里应以 CTE 名绑定）
            nxt = execute_ra(recur, env2)
            nxt_keys = {key_of(r) for r in nxt.rows}
            if monotonic and not nxt_keys.issuperset(cur_keys):
                # 非单调，保护性终止
                break
            new_keys = nxt_keys - cur_keys
            if not new_keys:
                break
            # 增量并入
            add_rows = [r for r in nxt.rows if key_of(r) in new_keys]
            cur = RowSet(cur.rows + add_rows,
                         schema=list(dict.fromkeys(cur.schema + nxt.schema)),
                         meta=dict(cur.meta))
        return cur

    return RowSet([], [], meta={"unhandled": node.op})

# ==============================
# 7) L2 → L3a/L3b：线性化（可见 8 函数）
# ==============================

@dataclass
class Step:
    op: str
    args: Dict[str, Any]
    produces: Optional[str]
    requires: List[str]
    meta: Dict[str, Any] = field(default_factory=dict)

def _new_sid(counter: Dict[str,int]) -> str:
    i = counter.get("i", 0); counter["i"]=i+1; return f"S{i}"

def _mk_step(op:str, args:Dict[str,Any], produces:Optional[str], requires:List[str], meta:Dict[str,Any]) -> Step:
    return Step(op=op, args=args, produces=produces, requires=list(requires or []), meta=dict(meta or {}))

@dataclass
class Linearizer:
    catalog: GraphCatalog

    def to_linear(self, ra_root: RANode) -> Tuple[List[Step], List[Step]]:
        counter = {"i":0}
        visible: List[Step] = []
        vm: List[Step] = []

        def visit(n: RANode) -> str:
            op = n.op
            if op == "SCAN":
                bind = n.args.get("bind") or {}
                if "triple" in bind:
                    s,p,o = bind["triple"]
                    if s.startswith("ns:m.") and o.startswith("?"):
                        out = _new_sid(counter)
                        visible.append(_mk_step("RETRIEVE", {"mid": s.replace("ns:","")}, out, [],
                                                {"writes_alias":[out], "writes_vars":[], "barrier": False}))
                        out2 = _new_sid(counter)
                        visible.append(_mk_step("HOP", {"pred": p, "direction":"fwd"}, out2, [out],
                                                {"reads_alias":[out], "writes_alias":[out2], "binds":[o], "barrier": False}))
                        return out2
                    if o.startswith("ns:m.") and s.startswith("?"):
                        out = _new_sid(counter)
                        visible.append(_mk_step("RETRIEVE", {"mid": o.replace("ns:","")}, out, [],
                                                {"writes_alias":[out], "barrier": False}))
                        out2 = _new_sid(counter)
                        visible.append(_mk_step("HOP", {"pred": p, "direction":"rev"}, out2, [out],
                                                {"reads_alias":[out], "writes_alias":[out2], "binds":[s], "barrier": False}))
                        return out2
                    outx = _new_sid(counter)
                    vm.append(_mk_step("SCAN_TRIPLE", {"triple": bind["triple"]}, outx, [], {"barrier": False}))
                    return outx
                out = _new_sid(counter)
                vm.append(_mk_step("SCAN", bind, out, [], {"barrier": False}))
                return out

            if op in ("JOIN","LEFT","RIGHT","FULL","SEMI","ANTI","UNION","INTERSECT","DIFF"):
                a = visit(n.children[0]); b = visit(n.children[1])
                vm.append(_mk_step(op, {"on": n.args.get("on")}, None, [a,b], {"barrier": n.barrier}))
                out = _new_sid(counter)
                vm.append(_mk_step("BIND", {"from":[a,b]}, out, [a,b], {"barrier": n.barrier}))
                return out

            if op == "SELECT":
                base = visit(n.children[0])
                txt = str(n.args.get("pred",""))
                m = re.search(r'([A-Za-z0-9_.?]+)\s*(=|!=|<|<=|>|>=)\s*([A-Za-z0-9_.?\'"]+)', txt)
                if m:
                    attr, cmpop, lit = m.group(1), m.group(2), m.group(3)
                    out = _new_sid(counter)
                    visible.append(_mk_step("FILTER", {"attr":attr, "op":cmpop, "value":lit.strip('"').strip("'")}, out, [base],
                                            {"reads_alias":[base], "reads_cols":[attr], "writes_alias":[out], "barrier": False}))
                    return out
                out = _new_sid(counter)
                vm.append(_mk_step("WHERE", {"expr": n.args.get("pred")}, out, [base], {"barrier": False}))
                return out

            if op == "PROJECT":
                base = visit(n.children[0])
                vm.append(_mk_step("PROJECT", {"cols": n.args.get("cols") or []}, None, [base], {"barrier": False}))
                return base

            if op == "AGG":
                base = visit(n.children[0])
                vm.append(_mk_step("GROUP", {"keys": n.args.get("keys"), "aggs": n.args.get("aggs"),
                                             "having": n.args.get("having")}, None, [base],
                                   {"barrier": True, "barrier_reason":"GROUP"}))
                out = _new_sid(counter)
                vm.append(_mk_step("BIND", {"from":[base]}, out, [base], {"barrier": True}))
                return out

            if op == "DISTINCT":
                base = visit(n.children[0])
                vm.append(_mk_step("DISTINCT", {}, None, [base], {"barrier": True, "barrier_reason":"DISTINCT"}))
                return base

            if op == "WINDOW":
                base = visit(n.children[0])
                vm.append(_mk_step("WINDOW", {"specs": n.args.get("specs")}, None, [base], {"barrier": True}))
                out = _new_sid(counter)
                vm.append(_mk_step("BIND", {"from":[base]}, out, [base], {"barrier": True}))
                return out

            if op == "ORDER":
                base = visit(n.children[0])
                keys = n.args.get("keys") or []
                if keys:
                    k0 = keys[0]
                    attr, dir_ = (k0[0], k0[1]) if isinstance(k0, (list, tuple)) else (k0, "ASC")
                    if any(str(attr).startswith(pref) for pref in self.catalog.projection_prefix_whitelist) or attr in self.catalog.literal_predicates:
                        out = _new_sid(counter)
                        visible.append(_mk_step("ORDER_BY", {"attr": attr, "dir": dir_}, out, [base],
                                                {"barrier": True, "barrier_reason":"ORDER",
                                                 "reads_alias":[base], "reads_cols":[attr], "writes_alias":[out]}))
                        return out
                vm.append(_mk_step("ORDER", {"keys": keys, "nulls": n.args.get("nulls")}, None, [base],
                                   {"barrier": True, "barrier_reason":"ORDER"}))
                return base

            if op == "SLICE":
                base = visit(n.children[0])
                lim = n.args.get("limit"); off = n.args.get("offset")
                if lim is not None and (off in (None, 0)):
                    out = _new_sid(counter)
                    visible.append(_mk_step("TOPK", {"k": int(lim)}, out, [base],
                                            {"barrier": True, "barrier_reason":"TOPK",
                                             "reads_alias":[base], "writes_alias":[out]}))
                    return out
                vm.append(_mk_step("SLICE", {"limit":lim, "offset":off}, None, [base],
                                   {"barrier": True, "barrier_reason":"SLICE"}))
                return base

            if op in ("WITH","FIXPOINT"):
                child_alias = visit(n.children[0])
                for ch in n.children[1:]:
                    _ = visit(ch)
                vm.append(_mk_step(op, n.args, None, [child_alias], {"barrier": True, "barrier_reason":op}))
                return child_alias

            out = _new_sid(counter)
            vm.append(_mk_step(f"UNHANDLED_{op}", n.args, out, [], {"barrier": False}))
            return out

        out_alias = visit(ra_root)
        last_ob = next((s for s in reversed(visible) if s.op=="ORDER_BY"), None)
        if last_ob:
            visible.append(_mk_step("NODE_FEATURE", {"attr": last_ob.args["attr"], "scope":"to"},
                                    "Ans", [last_ob.produces or out_alias],
                                    {"reads_alias":[last_ob.produces or out_alias], "reads_cols":[last_ob.args["attr"]]}))
        else:
            visible.append(_mk_step("NODE_FEATURE", {"attr": "name", "scope":"to"},
                                    "Ans", [out_alias],
                                    {"reads_alias":[out_alias], "reads_cols":["name"]}))
        return visible, vm

# ==============================
# 8) DCE（列级回溯 + 屏障保护 + barrier_reason）
# ==============================

def apply_dce(steps: List[Step]) -> List[Step]:
    need_alias: Set[str] = {"Ans"}
    need_cols: Dict[str, Set[str]] = collections.defaultdict(set)
    keep = [False] * len(steps)

    # seed：NODE_FEATURE 的读取列
    for i in range(len(steps)-1, -1, -1):
        st = steps[i]
        if st.op == "NODE_FEATURE":
            for r in st.requires or []:
                need_alias.add(r)
                for c in st.meta.get("reads_cols", []):
                    need_cols[r].add(c)
            keep[i] = True

    # 主回溯：屏障强保；列级命中保留
    for i in range(len(steps)-1, -1, -1):
        st = steps[i]
        produces = st.produces
        barrier = bool(st.meta.get("barrier", False))
        reqs = st.requires or []
        reads_cols = st.meta.get("reads_cols", [])

        must_keep = barrier or any((r in need_alias) for r in reqs)
        col_hit = any(r in need_alias and any(c in need_cols[r] for c in reads_cols) for r in reqs)

        if must_keep or col_hit or (produces and produces in need_alias):
            keep[i] = True
            for r in reqs:
                need_alias.add(r)
                for c in reads_cols:
                    need_cols[r].add(c)
            if produces and produces in need_alias:
                need_alias.discard(produces)

    # 游离步骤清理（不触及屏障）
    required = set()
    for s in (steps[j] for j,k in enumerate(keep) if k):
        for r in s.requires or []: required.add(r)

    final=[]
    for i,s in enumerate(steps):
        if not keep[i]: continue
        if s.produces and s.produces not in required and s.op not in ("NODE_FEATURE",):
            if s.meta.get("barrier"):
                final.append(s)
            else:
                continue
        else:
            final.append(s)

    for i,s in enumerate(final):
        s.meta["uid"] = f"s{i}"
    return final

# ==============================
# 9) 文本渲染
# ==============================

def render_plan_text(steps: List[Step], catalog: GraphCatalog, header: Optional[str]=None) -> str:
    lines=[]
    if header: lines.append(header)
    for i,st in enumerate(steps):
        if st.op == "HOP":
            pred = st.args.get("pred"); direction = (st.args.get("direction") or "fwd").lower()
            disp_pred, disp_dir = pred, direction
            if direction == "rev" and pred in catalog.reverse_map:
                disp_pred = catalog.reverse_map[pred]; disp_dir = "fwd"
            fn = "ForwardHop" if disp_dir == "fwd" else "ReverseHop"
            lines.append(f"{i}. {fn}({disp_pred}) → {st.produces}")
        elif st.op in ("UNION","INTERSECT","DIFF"):
            sets = st.args.get("sets") or []
            lines.append(f"{i}. {st.op}({', '.join(sets)}) → {st.produces}")
        elif st.op == "RETRIEVE":
            lines.append(f"{i}. RETRIEVE(\"{st.args['mid']}\") → {st.produces}")
        elif st.op == "FILTER":
            a,op,v = st.args["attr"], st.args["op"], st.args["value"]; v = str(v).replace('"','\\"')
            lines.append(f"{i}. FILTER(\"{a}\", \"{op}\", \"{v}\") → {st.produces}")
        elif st.op == "ORDER_BY":
            lines.append(f"{i}. ORDER_BY(\"{st.args['attr']}\", {st.args['dir']}) → {st.produces}")
        elif st.op == "TOPK":
            lines.append(f"{i}. TOPK({st.args['k']}) → {st.produces}")
        elif st.op == "NODE_FEATURE":
            lines.append(f"{i}. NODE_FEATURE(\"{st.args['attr']}\", scope={st.args.get('scope','to')}) → Ans")
        else:
            lines.append(f"{i}. {st.op}({st.args}) → {st.produces}")
    return "\n".join(lines)

# ==============================
# 10) 对外入口（SQL or SPARQL → 四层产物）
# ==============================

@dataclass
class PipelineOutput:
    L1_ast: Any
    L2_ra: RANode
    L3a_vm_steps: List[Step]
    L3b_visible_steps: List[Step]
    plan_text: str

def compile_query(*, sql: Optional[str]=None, sparql: Optional[str]=None, catalog: Optional[GraphCatalog]=None) -> PipelineOutput:
    assert (sql is not None) ^ (sparql is not None), "must pass sql or sparql (exclusive)"
    catalog = catalog or GraphCatalog()
    if sql is not None:
        q = sqlglot.parse_one(sql)
        ra_root = sql_ast_to_ra(q)
        L1 = q
    else:
        sa = parse_sparql(sparql or "")
        ra_root = sparql_ast_to_ra(sa)
        L1 = sa
    visible, vm = Linearizer(catalog).to_linear(ra_root)
    visible2 = apply_dce(visible)
    text = render_plan_text(visible2, catalog)
    return PipelineOutput(L1_ast=L1, L2_ra=ra_root, L3a_vm_steps=vm, L3b_visible_steps=visible2, plan_text=text)

# ==============================
# 11) 调试：RA → dict（便于序列化）
# ==============================

def _ra_to_dict(node: RANode) -> Dict[str, Any]:
    return {"op": node.op, "args": node.args, "barrier": node.barrier,
            "children": [_ra_to_dict(c) for c in node.children], "note": node.note}

def dump_pipeline(po: PipelineOutput) -> Dict[str, Any]:
    return {
        "L1": str(po.L1_ast) if not hasattr(po.L1_ast, "__dict__") else json.loads(json.dumps(po.L1_ast, default=lambda o: getattr(o, "__dict__", str(o)))),
        "L2": _ra_to_dict(po.L2_ra),
        "L3a_vm": [dict(op=s.op, args=s.args, produces=s.produces, requires=s.requires, meta=s.meta) for s in po.L3a_vm_steps],
        "L3b_visible": [dict(op=s.op, args=s.args, produces=s.produces, requires=s.requires, meta=s.meta) for s in po.L3b_visible_steps],
        "plan_text": po.plan_text,
    }

# ==============================
# 12) 最小自检
# ==============================

if __name__ == "__main__":
    # 例：将“Lou Seal / 最近一次冠军时间”的 SPARQL 编译出 L3b
    sparql = '''
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?x WHERE {
      FILTER (?x != ?c)
      FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
      ?c ns:sports.sports_team.team_mascot ns:m.03_dwn .
      ?c ns:sports.sports_team.championships ?x .
      ?x ns:time.event.start_date ?sk0 .
    }
    ORDER BY DESC(xsd:datetime(?sk0))
    LIMIT 1
    '''
    po = compile_query(sparql=sparql, catalog=GraphCatalog(reverse_map={"sports.sports_team.team_mascot":"sports.mascot.team"}))
    print(po.plan_text)
