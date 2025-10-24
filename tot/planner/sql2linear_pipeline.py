# -*- coding: utf-8 -*-
"""
sql2linear_pipeline.py — SPARQL 原生线性 Plan 输出版（L2 = 原生 SPARQL 线性 plan）

你会得到两种 plan：
  L2_native_plan_text  —— “原生 SPARQL 线性 plan”（无语义改写，保真检查用）
  plan_text            —— “可见 8 函数”简化展示（RETRIEVE/HOP/FILTER/...）

依赖：Python 3.9+（无需额外安装）
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import re
import collections

# ==============================
# 0) 可选：图目录（只用于渲染友好）
# ==============================
@dataclass
class GraphCatalog:
    # 反向关系 → 正向关系 的可读性映射（渲染时把 ReverseHop 友好显示成 ForwardHop）
    reverse_map: Dict[str, str] = field(default_factory=dict)
    type_predicate: str = "common.topic.notable_types"  # 数据集中常见的类型谓词
    name_predicate: str = "type.object.name"

# ==============================
# 1) 轻量 SPARQL AST（覆盖 WebQSP 常见结构）
# ==============================
SPARQL_VAR_RE = re.compile(r"\?[A-Za-z0-9_]+")

# 三元组：支持（常量/变量）×（常量/变量）
TRIPLE_RE = re.compile(
    r"(?P<s>(?:\?[A-Za-z0-9_]+|ns:m\.[A-Za-z0-9_]+))\s+"
    r"(?P<p>ns:[A-Za-z0-9_.]+)\s+"
    r"(?P<o>(?:\?[A-Za-z0-9_]+|ns:m\.[A-Za-z0-9_]+|\".*?\"(?:\^\^xsd:[A-Za-z:]+)?))\s*\."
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
    order: List[Tuple[str,str]]   # [(" ?v ", "ASC|DESC")]
    limit: Optional[int]
    select_vars: List[str]
    distinct: bool

def _extract_block(body: str, start_idx: int) -> Tuple[str,int]:
    """提取从 body[start_idx]=='{' 开始的 { ... } 块（含嵌套），返回 (inside, end_pos)"""
    assert body[start_idx] == "{"
    depth, i, n = 1, start_idx+1, len(body)
    out=[]
    while i<n and depth>0:
        c=body[i]
        if c=="{": depth+=1
        elif c=="}": depth-=1
        if depth>0: out.append(c)
        i+=1
    return "".join(out), i

def _extract_where_body(sparql: str) -> str:
    m = re.search(r"\bWHERE\b", sparql, re.I)
    if not m: return ""
    j = sparql.find("{", m.end())
    if j<0: return ""
    inside, _ = _extract_block(sparql, j)
    return inside

def parse_sparql(s: str) -> SparqlAST:
    body = _extract_where_body(s)
    triples=[]
    for m in TRIPLE_RE.finditer(body):
        triples.append((m.group("s"), m.group("p").replace("ns:",""), m.group("o")))

    optionals=[]; minus=[]; binds=[]; values={}; filters=[]
    i=0; n=len(body)
    while i<n:
        rest=body[i:]
        U=rest.lstrip().upper()

        if U.startswith("OPTIONAL"):
            j = i + rest.upper().find("{")
            blk, k = _extract_block(body, j)
            optionals.append(parse_sparql(f"SELECT ?x WHERE {{{blk}}}"))
            i = k; continue

        if U.startswith("MINUS"):
            j = i + rest.upper().find("{")
            blk, k = _extract_block(body, j)
            minus.append(parse_sparql(f"SELECT ?x WHERE {{{blk}}}"))
            i = k; continue

        if U.startswith("FILTER"):
            open_p = body.find("(", i)
            depth, k = 1, open_p+1
            expr=[]
            while k<n and depth>0:
                c=body[k]
                if c=="(": depth+=1
                elif c==")": depth-=1
                if depth>0: expr.append(c)
                k+=1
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

        m_vals = re.search(r"VALUES\s+(\?[A-Za-z0-9_]+)\s*\{(.*?)\}", rest, re.I|re.S)
        if m_vals:
            var = m_vals.group(1); vals = re.findall(r"\"(.*?)\"", m_vals.group(2))
            if vals: values[var] = vals
            i += rest.find(m_vals.group(0)) + len(m_vals.group(0)); continue

        i += 1

    order=[]
    mo = re.search(r"ORDER\s+BY\s+(.*)$", s, re.I|re.S)
    if mo:
        tail = mo.group(1)
        for k in re.finditer(r"(DESC|ASC)?\s*\(\s*(\?[A-Za-z0-9_]+)\s*\)", tail, re.I):
            order.append((k.group(2), (k.group(1) or "ASC").upper()))
    ml = re.search(r"LIMIT\s+(\d+)", s, re.I)
    limit = int(ml.group(1)) if ml else None

    msel = re.search(r"SELECT\s+(DISTINCT\s+)?(?P<vs>.+?)\s+WHERE", s, re.I|re.S)
    sel_vars = SPARQL_VAR_RE.findall(msel.group("vs") or "") if msel else []
    distinct = bool(msel and msel.group(1))

    return SparqlAST(
        triples=triples, optionals=optionals, minus=minus,
        binds=binds, values=values, filters=filters,
        order=order, limit=limit, select_vars=sel_vars or ["?x"], distinct=distinct
    )

# ==============================
# 2) L2：SPARQL 原生线性 Plan（无改写）
# ==============================
@dataclass
class NativeStep:
    op: str                 # TRIPLE / OPTIONAL / MINUS / FILTER / EXISTS / NOT_EXISTS / BIND / VALUES / UNION / DISTINCT / ORDER / LIMIT / PROJECT
    args: Dict[str, Any]    # 参数（如 {s,p,o}、{expr}、{var,values}、{key,dir} 等）
    children: List["NativeStep"] = field(default_factory=list)

def build_sparql_native_linear(sa: SparqlAST) -> List[NativeStep]:
    steps: List[NativeStep] = []

    # 1) BGP：三元组逐条保留为 TRIPLE
    for (s,p,o) in sa.triples:
        steps.append(NativeStep("TRIPLE", {"s": s, "p": p, "o": o}))

    # 2) OPTIONAL / MINUS：递归拉直，保留子块
    for sub in sa.optionals:
        steps.append(NativeStep("OPTIONAL", {}, children=build_sparql_native_linear(sub)))
    for sub in sa.minus:
        steps.append(NativeStep("MINUS", {}, children=build_sparql_native_linear(sub)))

    # 3) FILTER（区分 exists/not_exists/raw）
    for f in sa.filters:
        if f.kind == "exists":
            steps.append(NativeStep("EXISTS", {}, children=build_sparql_native_linear(f.payload)))
        elif f.kind == "not_exists":
            steps.append(NativeStep("NOT_EXISTS", {}, children=build_sparql_native_linear(f.payload)))
        else:
            steps.append(NativeStep("FILTER", {"expr": f.payload}))

    # 4) BIND / VALUES
    for (expr, var) in sa.binds:
        steps.append(NativeStep("BIND", {"expr": expr, "var": var}))
    if sa.values:
        steps.append(NativeStep("VALUES", {"values": sa.values}))

    # 5) DISTINCT / ORDER / LIMIT / PROJECT（显示需求）
    if sa.distinct:
        steps.append(NativeStep("DISTINCT", {}))
    for (v, dir_) in sa.order:
        steps.append(NativeStep("ORDER", {"key": v, "dir": dir_}))
    if sa.limit is not None:
        steps.append(NativeStep("LIMIT", {"k": sa.limit}))

    # 6) PROJECT（保持 SELECT 变量）
    steps.append(NativeStep("PROJECT", {"vars": sa.select_vars or ["?x"]}))
    return steps

def render_native_plan_text(steps: List[NativeStep], indent: int = 0) -> str:
    pad = "  " * indent
    out = []
    for st in steps:
        if st.op == "TRIPLE":
            out.append(f"{pad}- TRIPLE  {st.args['s']}  {st.args['p']}  {st.args['o']}")
        elif st.op in ("OPTIONAL", "MINUS", "EXISTS", "NOT_EXISTS"):
            out.append(f"{pad}- {st.op}")
            out.append(render_native_plan_text(st.children, indent+1))
        elif st.op == "FILTER":
            out.append(f"{pad}- FILTER  ({st.args.get('expr')})")
        elif st.op == "BIND":
            out.append(f"{pad}- BIND    ({st.args.get('expr')}) AS {st.args.get('var')}")
        elif st.op == "VALUES":
            kv = " ".join([f"{k} {{ {', '.join(map(str,v))} }}" for k,v in st.args.get("values",{}).items()])
            out.append(f"{pad}- VALUES  {kv}")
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
# 3) L3b：可见 8 函数（演示；非强制）
# ==============================
@dataclass
class Step:
    op: str
    args: Dict[str, Any]
    produces: Optional[str]
    requires: List[str]

def _new_sid(counter: Dict[str,int]) -> str:
    i=counter.get("i",0); counter["i"]=i+1; return f"S{i}"

def _is_mid(x: str) -> bool: return isinstance(x,str) and x.startswith("ns:m.")
def _mid_value(x: str) -> str: return x.replace("ns:","") if x.startswith("ns:") else x
def _var(x: str) -> bool: return isinstance(x,str) and x.startswith("?")

def _bfs_path(var_edges: List[Tuple[str,str,str]], src: str, dst: str) -> Optional[List[Tuple[str,str]]]:
    # 变量图上 BFS（只用于展示 HOP 路径）
    adj=collections.defaultdict(list)
    for u,p,v in var_edges:
        adj[u].append((v,p,"fwd")); adj[v].append((u,p,"rev"))
    q=collections.deque([src]); prev={src:None}; pe={}
    while q:
        u=q.popleft()
        if u==dst: break
        for (w,p,d) in adj.get(u,[]):
            if w in prev: continue
            prev[w]=u; pe[(u,w)]=(p,d); q.append(w)
    if dst not in prev: return None
    seq=[]; cur=dst
    while prev[cur] is not None:
        u=prev[cur]; p,d = pe[(u,cur)]
        seq.append((p,d)); cur=u
    return list(reversed(seq))

def visible_plan_from_sparql(sa: SparqlAST, catalog: GraphCatalog) -> List[Step]:
    steps: List[Step] = []
    counter={"i":0}
    target = (sa.select_vars[0] if sa.select_vars else "?x")
    triples = list(sa.triples)

    anchors=[]   # (mid, pred, dir, bind_var)
    var_edges=[]
    for (s,p,o) in triples:
        if _is_mid(s) and _var(o): anchors.append((s,p,"fwd",o))
        elif _var(s) and _is_mid(o): anchors.append((o,p,"rev",s))
        elif _var(s) and _var(o): var_edges.append((s,p,o))

    branch=[]
    for (mid,pred,dir_,bind_v) in anchors:
        a = _new_sid(counter); steps.append(Step("RETRIEVE", {"mid": _mid_value(mid)}, a, []))
        b = _new_sid(counter); steps.append(Step("HOP", {"pred": pred, "direction": dir_}, b, [a]))
        cur, cur_var = b, bind_v
        if cur_var != target:
            path = _bfs_path(var_edges, cur_var, target)
            if path:
                for (pp,dd) in path:
                    nb=_new_sid(counter); steps.append(Step("HOP", {"pred": pp, "direction": dd}, nb, [cur]))
                    cur = nb
                cur_var = target
        branch.append(cur)

    # 多锚合流（INTERSECT）
    if len(branch) >= 2:
        nb=_new_sid(counter); steps.append(Step("INTERSECT", {"sets": branch}, nb, branch))
        out_alias = nb
    elif len(branch)==1:
        out_alias = branch[0]
    else:
        out_alias = None

    if out_alias is None:
        # 极端兜底：无常量锚，仅挂一个 NodeFeature
        out_alias = "S0"

    # 末尾展示
    steps.append(Step("NODE_FEATURE", {"attr":"name","scope":"to"}, "Ans", [out_alias]))
    return steps

def render_visible_text(steps: List[Step], catalog: GraphCatalog) -> str:
    lines=[]
    for i,s in enumerate(steps):
        if s.op=="RETRIEVE":
            lines.append(f"{i}. RETRIEVE(\"{s.args['mid']}\") → {s.produces}")
        elif s.op=="HOP":
            pred=s.args.get("pred"); direction=(s.args.get("direction") or "fwd").lower()
            if direction=="rev" and pred in catalog.reverse_map:
                pred=catalog.reverse_map[pred]; direction="fwd"
            fn="ForwardHop" if direction=="fwd" else "ReverseHop"
            lines.append(f"{i}. {fn}({pred}) → {s.produces}")
        elif s.op in ("INTERSECT","UNION","DIFF"):
            sets = ", ".join(s.args.get("sets") or [])
            lines.append(f"{i}. {s.op}({sets}) → {s.produces}")
        elif s.op=="NODE_FEATURE":
            lines.append(f"{i}. NODE_FEATURE(\"{s.args['attr']}\", scope={s.args.get('scope','to')}) → Ans")
        else:
            lines.append(f"{i}. {s.op} {s.args} → {s.produces}")
    return "\n".join(lines)

# ==============================
# 4) 入口与输出容器
# ==============================
@dataclass
class PipelineOutput:
    L1_ast: Any
    # 新增：L2 = 原生 SPARQL 线性 plan
    L2_native_steps: List[NativeStep]
    L2_native_plan_text: str
    # 保留：L3b = 可见 plan（演示用）
    L3b_visible_steps: List[Step]
    plan_text: str

def compile_query(*, sparql: str, catalog: Optional[GraphCatalog]=None) -> PipelineOutput:
    catalog = catalog or GraphCatalog()
    sa = parse_sparql(sparql or "SELECT ?x WHERE {}")

    # L2：原生 SPARQL 线性 plan
    native = build_sparql_native_linear(sa)
    native_text = render_native_plan_text(native)

    # L3b：可见 8 函数（便于对比；与 L2 独立）
    visible = visible_plan_from_sparql(sa, catalog)
    visible_text = render_visible_text(visible, catalog)

    return PipelineOutput(
        L1_ast = sa,
        L2_native_steps = native,
        L2_native_plan_text = native_text,
        L3b_visible_steps = visible,
        plan_text = visible_text,
    )

# ==============================
# 5) 自测（打印 L2 与 L3b）
# ==============================
if __name__ == "__main__":
    sparql = '''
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
    po = compile_query(sparql=sparql, catalog=GraphCatalog(
        reverse_map={"location.location.adjoin_s":"location.adjoining_relationship.adjoins"}
    ))
    print("# L2 — 原生 SPARQL 线性 plan")
    print(po.L2_native_plan_text)
    print("\n# L3b — 可见 8 函数 plan（演示）")
    print(po.plan_text)
