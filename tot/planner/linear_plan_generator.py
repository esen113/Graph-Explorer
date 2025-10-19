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
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Set

# ============================== 解析工具 ==============================

NS = "ns:"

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
    r"ORDER\s+BY\s+(?P<dir>DESC|ASC)?\s*\(?\s*(?:xsd:(?:dateTime|datetime|float)\()?(?P<var>\?[A-Za-z0-9_]+)\)?\s*\)?",
    re.I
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

def extract_where_block(sparql: str) -> str:
    i = sparql.find("WHERE")
    if i < 0: return ""
    j = sparql.find("{", i)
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

def parse_sparql(sparql: str) -> Dict[str, Any]:
    body = extract_where_block(sparql)
    order_m = ORDER_RE.search(sparql)
    limit_m = LIMIT_RE.search(sparql)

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
        in_nested = any(a <= span[0] and span[1] <= b for (a,b) in nested_ranges)
        if in_nested:
            triples_nested.append((s, unprefix(p), o))
        else:
            triples_top.append((s, unprefix(p), o))

    for fl in re.finditer(r"FILTER\s*\(.*?\)", body, re.S | re.I):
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
        "limit": limit
    }

# ============================== 计划构建（最小原语） ==============================

class PlanBuilder:
    """
    仅改“落盘层”的算子名称与语义；解析/推进规则保持启发式。
    文本 plan 与结构 plan 同步维护，确保无损对齐。
    """
    def __init__(self, item: Dict[str, Any]):
        self.item = item
        self.ast = parse_sparql(item.get("sparql",""))
        self.text_steps: List[str] = []
        self.struct_steps: List[Dict[str, Any]] = []
        self.var_alias: Dict[str, str] = {}    # ?x -> S#
        self.const_alias: Dict[str, str] = {}  # m.xxx -> S#
        self.sid = 0
        self.project_override = None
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

    # ---------- helpers ----------
    @staticmethod
    def _var_name(tok: Any) -> str:
        if not isinstance(tok, str):
            tok = "" if tok is None else str(tok)
        tok = tok.strip()
        return tok[1:] if tok.startswith("?") else tok

    def _new_set(self) -> str:
        alias = f"S{self.sid}"; self.sid += 1; return alias

    def _emit(self, op: str, args: Dict[str, Any], produces: Optional[str], requires: List[str]):
        idx = len(self.text_steps)
        # 文本格式化
        def fmt_args(op:str, args:Dict[str,Any]) -> str:
            if op == "HOP":
                return f"{args['pred']}, {args['direction']}"
            if op == "FILTER" and args.get("attr") == "overlap":
                a,b,c,d = args["value"]
                return f"overlap(\"{a}\", \"{b}\", [\"{c}\", \"{d}\"])"
            if op == "ORDER_BY":
                return f"\"{args['attr']}\", {args['dir']}"
            if op == "TOPK":
                return f"{args['k']}"
            if op == "RETRIEVE":
                return f"\"{args['mid']}\""
            if op in ("UNION","INTERSECT"):
                return f"{args['a']}, {args['b']}"
            if op == "NODE_FEATURE":
                return f"\"{args['attr']}\", scope={args['scope']}"
            if op == "FILTER":
                v = str(args["value"]).replace('"','\\"')
                return f"\"{args['attr']}\", \"{args['op']}\", \"{v}\""
            return ", ".join([f"{k}={v}" for k,v in args.items()])
        line = f"{idx}. {op}({fmt_args(op, args)})"
        if produces:
            line += f" → {produces}"
        self.text_steps.append(line)
        # 结构化
        self.struct_steps.append({
            "uid": f"s{idx}", "op": op, "args": args, "produces": produces, "requires": list(requires or [])
        })

    # ---------- emit 最小原语 ----------
    def _emit_retrieve(self, mid: str) -> str:
        if mid in self.const_alias:
            return self.const_alias[mid]
        out = self._new_set()
        self._emit("RETRIEVE", {"mid": mid}, out, [])
        self.const_alias[mid] = out
        return out

    def _emit_hop(self, src_alias: str, pred: str, reverse: bool, bind_var: Optional[str]) -> str:
        out = self._new_set()
        self._emit("HOP", {"pred": pred, "direction": ("rev" if reverse else "fwd")}, out, [src_alias])
        if bind_var:
            self.var_alias[bind_var] = out
        return out

    def _emit_filter_type(self, on_alias: str, type_mid: str) -> str:
        out = self._new_set()
        self._emit("FILTER", {"attr": "notable_types", "op": "==", "value": type_mid}, out, [on_alias])
        return out

    def _emit_filter_edge(self, on_alias: str, pred: str, mid: str) -> str:
        out = self._new_set()
        self._emit("FILTER", {"attr": pred, "op": "==", "value": mid}, out, [on_alias])
        return out

    def _emit_filter_literal(self, on_alias: str, attr: str, op: str, lit: str) -> str:
        out = self._new_set()
        self._emit("FILTER", {"attr": attr, "op": op, "value": lit}, out, [on_alias])
        return out

    def _emit_filter_overlap(self, on_alias: str, from_prop: str, to_prop: str, w_from: str, w_to: str) -> str:
        out = self._new_set()
        self._emit("FILTER", {"attr":"overlap", "op":"", "value": (from_prop, to_prop, w_from, w_to)}, out, [on_alias])
        return out

    def _emit_order_topk(self, on_alias: str, attr: str, dir_: str, top_k: int) -> str:
        s1 = self._new_set()
        self._emit("ORDER_BY", {"attr": attr, "dir": dir_.upper()}, s1, [on_alias])
        s2 = self._new_set()
        self._emit("TOPK", {"k": int(top_k)}, s2, [s1])
        return s2

    def _emit_union(self, a_alias: str, b_alias: str) -> str:
        out = self._new_set()
        self._emit("UNION", {"a": a_alias, "b": b_alias}, out, [a_alias, b_alias])
        return out

    def _emit_node_feature(self, on_alias: str, attr: str, scope: str = "to"):
        self._emit("NODE_FEATURE", {"attr": attr, "scope": scope}, "Ans", [on_alias])
        self._emit("FINISH", {}, None, ["Ans"])

    # ---------- 主流程 ----------
    def build(self) -> Tuple[str, List[Dict[str, Any]]]:
        triples = list(self.ast["triples_top"])
        filters = list(self.ast["filters"])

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
                    if s_alias:
                        out = self._emit_filter_edge(s_alias, p, unprefix(o))
                        cur_alias_by_var[s] = out
                        used_triples.add(idx); progressed = True; continue
                    elif unprefix(o) in self.const_alias:
                        src = self._emit_retrieve(unprefix(o))
                        out = self._emit_hop(src, p, True, s)
                        cur_alias_by_var[s] = out
                        used_triples.add(idx); progressed = True; continue

                if is_var(s) and is_var(o):
                    if self._var_name(o) in self.literal_object_vars:
                        used_triples.add(idx); progressed = True; continue
                    sa = cur_alias_by_var.get(s) or self.var_alias.get(s)
                    oa = cur_alias_by_var.get(o) or self.var_alias.get(o)
                    if sa and not oa:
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

        # 3) ORDER/LIMIT → ORDER_BY + TOPK
        if self.ast["order"] and self.ast["limit"] == 1:
            order_var = self.ast["order"]["var"]
            direction = self.ast["order"]["dir"]
            if order_var in self.prop_of_var:
                subj_var, prop = self.prop_of_var[order_var]
                subj_alias = cur_alias_by_var.get(subj_var) or self.var_alias.get(subj_var)
                if subj_alias:
                    out_alias = self._emit_order_topk(subj_alias, prop, direction, 1)
                    cur_alias_by_var[subj_var] = out_alias
                    if prop.startswith("time.event."):
                        self.project_override = ("prop", out_alias, prop)

        # 4) 字面量比较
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

        # 5) 时间窗重叠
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

        # 6) UNION/INTERSECT（如需：可在此添加专项启发式）
        # （CWQ 常见贸易伙伴 UNION，略）

        # 7) 末尾投影
        sel_var = None
        msel = re.search(r"SELECT\s+DISTINCT\s+(?P<v>\?[A-Za-z0-9_]+)", self.item.get("sparql",""), re.I)
        if msel: sel_var = msel.group("v")

        if self.project_override and self.project_override[0] == "prop":
            base_alias, prop = self.project_override[1], self.project_override[2]
            self._emit_node_feature(base_alias, prop, scope="to")
        elif sel_var and (sel_var in cur_alias_by_var or sel_var in self.var_alias):
            base = cur_alias_by_var.get(sel_var) or self.var_alias.get(sel_var)
            self._emit_node_feature(base, "name", scope="to")
        else:
            # 兜底：若做过排序，直接输出排序属性，否则 name
            if self.project_override and self.project_override[0] == "prop":
                base_alias, prop = self.project_override[1], self.project_override[2]
                self._emit_node_feature(base_alias, prop, scope="to")
            else:
                base = cur_alias_by_var.get(sel_var) or self.var_alias.get(sel_var) or self._new_set()
                self._emit_node_feature(base, "name", scope="to")

        # 汇总
        wid = self.item.get("webqsp_ID") or self.item.get("ID") or ""
        head = [f"{wid}：", f"Q: {self.item.get('question','').strip()}", "Plan"]
        plan_text = "\n".join(head + self.text_steps) + "\n"
        return plan_text, self.struct_steps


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
    for st in min_steps or []:
        op = (st.get("op") or "").upper()
        uid = st.get("uid")
        produces = st.get("produces")
        requires = list(st.get("requires", []) or [])
        args = st.get("args", {}) or {}
        produces_type = st.get("produces_type")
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
            stage_steps.append({
                "uid": uid,
                "kind": "hop",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "hop": {
                    "bind_from": _extract_from_requires(st) or args.get("from_set"),
                    "rel": args.get("pred"),
                    "reverse": (args.get("direction") or "fwd").lower() == "rev",
                    "k": int(args.get("k", 1)),
                    "type_chain": args.get("type_chain") or [],
                },
            })
        elif op == "FILTER":
            stage_steps.append({
                "uid": uid,
                "kind": "filter",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "filter": {
                    "from_set": args.get("from_set") or _extract_from_requires(st),
                    "attr": args.get("attr"),
                    "op": args.get("op"),
                    "value": args.get("value"),
                },
            })
        elif op == "ORDER_BY":
            stage_steps.append({
                "uid": uid,
                "kind": "sort",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "sort": {
                    "from_set": args.get("from_set") or _extract_from_requires(st),
                    "attr": args.get("attr"),
                    "dir": (args.get("dir") or "ASC").upper(),
                },
            })
        elif op == "TOPK":
            stage_steps.append({
                "uid": uid,
                "kind": "topk",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "topk": {
                    "from_set": args.get("from_set") or _extract_from_requires(st),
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
                "union": {"sets": [s for s in sets if s]},
            })
        elif op == "INTERSECT":
            sets = args.get("sets") or [args.get("a"), args.get("b")]
            stage_steps.append({
                "uid": uid,
                "kind": "intersect",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "intersect": {"sets": [s for s in sets if s]},
            })
        elif op == "NODE_FEATURE":
            stage_steps.append({
                "uid": uid,
                "kind": "node_feature",
                "produces": produces,
                "produces_type": produces_type,
                "requires": requires,
                "node_feature": {
                    "id": args.get("id") or args.get("from_set") or _extract_from_requires(st),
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
FB_ROLE_CANDIDATES = [
    Path(__file__).resolve().parent.parent / "ontology" / "fb_roles.tsv",
    Path(__file__).resolve().parent.parent / "ontology" / "fb_roles.txt",
    Path(__file__).resolve().parent.parent / "ontology" / "fb_roles",
]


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
