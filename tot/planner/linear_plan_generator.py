#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cwq_linear_plan_generator.py

将 ComplexWebQuestions (CWQ) 测试/训练集里的 SPARQL 规则性地翻译成“线性计划（Linear Plan）”伪代码，
输出风格尽量贴合示例（RETRIEVE / HOP / HOP_THROUGH / FILTER_* / RANK_TOP_BY / SET_OP / PROJECT_* 等）。

适用范围
--------
- 该脚本针对 CWQ 数据集中相对规整的 Freebase SPARQL 书写习惯做了启发式解析：
  - 解析 WHERE 主体中的三元组（含 ns: 前缀）
  - 识别常见“中介/role”模式（如 education.education.*、film.performance.*、government.government_position_held.* 等）
  - 识别 notable_types 类型过滤
  - 识别常见的“时间窗重叠”过滤（from/to + 两个 FILTER 条件）
  - 识别 ORDER BY + LIMIT 1 → RANK_TOP_BY，然后根据被排序的时间属性自动 PROJECT_PROPERTY
  - 识别 UNION（仅限常见的两支并集模式）并生成 SET_OP(UNION, ...)
  - 识别若干常见的字面量过滤（= 某字符串等）
- 解析是“最佳努力/启发式”的：并不保证覆盖所有极端写法，但可以批量把大多数题目转成稳定可读的线性步骤。

使用方法
--------
python cwq_linear_plan_generator.py \
  --input /path/to/ComplexWebQuestions_test.json \
  --ids WebQTest-832 WebQTrn-1259 WebQTest-1384 \
  --out plans.md

或：
python cwq_linear_plan_generator.py --input ComplexWebQuestions_test.json --sample 10

输出将写到 --out（默认 stdout），并在控制台同步打印。

作者：基于你给的示例抽象的轻量级转换器（2025）
"""

import argparse
import json
import os
import re
from typing import Dict, List, Tuple, Optional, Any

# ------------------ 工具函数 ------------------

NS = "ns:"

def unprefix(term: str) -> str:
    """去掉 ns: 前缀。"""
    term = term.strip()
    if term.startswith(NS):
        return term[len(NS):]
    return term

def is_var(tok: str) -> bool:
    return tok.strip().startswith("?")

def is_const(tok: str) -> bool:
    return tok.strip().startswith(NS + "m.")

def is_literal(tok: str) -> bool:
    s = tok.strip()
    return s.startswith('"') and s.endswith('"') or "^^xsd:" in s

def strip_literal_quotes(tok: str) -> str:
    s = tok.strip()
    if s.startswith('"'):
        # 处理 "text" 或 "2011-01-01"^^xsd:dateTime
        end = s.rfind('"')
        if end > 0:
            return s[1:end]
    return s

def last_seg(prop: str) -> str:
    """属性最后一段（如 film.performance.film → film）。"""
    return prop.split(".")[-1]

def guess_collection_name(pred: str, reverse: bool) -> str:
    """根据谓词名粗略生成集合名。"""
    tail = last_seg(pred)
    # 简单复数化/命名
    if tail.endswith("s"):
        name = tail.capitalize()
    else:
        name = tail.capitalize() + "s"
    # 加一点上下文暗示
    return name if not reverse else name

def var_alias(var: str) -> str:
    """统一变量别名（?x -> X, ?y -> Y, ?sk0 -> SK0）。"""
    return var.replace("?", "").upper()

# 常见 notable_types 到中文说明的映射（可按需扩展）
TYPE_HINTS = {
    "m.01mp": "Country",
    "m.01y2hnl": "Educational Institution",
    "m.09c7w0": "United States",
    "m.01tzh": "Central America",
}

# ------------------ SPARQL 解析 ------------------

TRIPLE_RE = re.compile(
    r"(?P<s>(?:\?[A-Za-z0-9_]+|ns:m\.[A-Za-z0-9_]+))\s+"
    r"(?P<p>ns:[A-Za-z0-9_.]+)\s+"
    r"(?P<o>(?:\?[A-Za-z0-9_]+|ns:m\.[A-Za-z0-9_]+|\".*?\"(?:\^\^xsd:[A-Za-z:]+)?))\s*\."
)

ORDER_RE = re.compile(r"ORDER\s+BY\s+(?P<dir>DESC|ASC)?\s*\(?\s*(?:xsd:(?:dateTime|datetime|float)\()?(?P<var>\?[A-Za-z0-9_]+)\)?\s*\)?", re.I)
LIMIT_RE = re.compile(r"LIMIT\s+(?P<n>\d+)", re.I)

# 用于抽出 FILTER ... from/to 窗口（CWQ 写法比较规整）
WINDOW_FROM_RE = re.compile(
    r"FILTER\s*\(\s*xsd:datetime\(\?(?P<varf>[A-Za-z0-9_]+)\)\s*<=\s*\"(?P<to>[0-9\-:T]+)\"",
    re.I
)
WINDOW_TO_RE = re.compile(
    r"FILTER\s*\(\s*xsd:datetime\(\?(?P<vart>[A-Za-z0-9_]+)\)\s*>=\s*\"(?P<from>[0-9\-:T]+)\"",
    re.I
)

# 形如 FILTER (str(?sk0) = "Young Forrest")
STR_EQ_RE = re.compile(r"FILTER\s*\(\s*str\(\s*(?P<v>\?[A-Za-z0-9_]+)\s*\)\s*=\s*\"(?P<lit>.*?)\"\s*\)", re.I)

# 形如 FILTER (?num < "1998-01-01"^^xsd:dateTime)
NUM_CMP_RE = re.compile(r"FILTER\s*\(\s*(?P<v>\?[A-Za-z0-9_]+)\s*(?P<op><=|>=|<|>|=)\s*\"(?P<lit>.*?)\"\^\^xsd:(?P<dtype>[A-Za-z:]+)\s*\)", re.I)

def extract_where_block(sparql: str) -> str:
    """抓取 WHERE 主体内容，保留内部的 UNION/子块等。"""
    # 找到 WHERE 的第一个 '{'，然后做括号计数直到匹配到对称的 '}'
    i = sparql.find("WHERE")
    if i < 0:
        return ""
    j = sparql.find("{", i)
    if j < 0:
        return ""
    depth = 0
    out = []
    for k in range(j, len(sparql)):
        c = sparql[k]
        if c == "{":
            depth += 1
            if depth == 1:
                continue  # 跳过最外层 '{'
        elif c == "}":
            depth -= 1
            if depth == 0:
                break  # 匹配到最外层 '}'
        if depth >= 1:
            out.append(c)
    return "".join(out)

def parse_sparql(sparql: str) -> Dict:
    body = extract_where_block(sparql)
    order_m = ORDER_RE.search(sparql)
    limit_m = LIMIT_RE.search(sparql)

    triples_top: List[Tuple[str,str,str]] = []
    triples_nested: List[Tuple[str,str,str]] = []
    filters: List[str] = []

    # 粗略分块：以是否出现在 FILTER(NOT EXISTS/EXISTS {...}) 的花括号中来区分 top / nested
    # 简化做法：逐字符扫描，记录在 "FILTER(" 与其后第一对花括号范围内的三元组记为 nested
    # 否则作为 top
    idx = 0
    n = len(body)
    nested_ranges: List[Tuple[int,int]] = []
    while True:
        m = re.search(r"FILTER\s*\(\s*(?:NOT\s+EXISTS|EXISTS)\s*\{", body[idx:], re.I)
        if not m:
            break
        start = idx + m.end()  # 指向 '{' 之后
        # 从 start-1 是 '{'，做括号计数直到匹配 '}'
        depth = 1
        k = start
        while k < n and depth > 0:
            if body[k] == "{":
                depth += 1
            elif body[k] == "}":
                depth -= 1
            k += 1
        nested_ranges.append((start, k-1))
        idx = k

    # 抽取所有三元组
    for tm in TRIPLE_RE.finditer(body):
        s, p, o = tm.group("s", "p", "o")
        # 判断是否在 nested 范围内
        span = tm.span()
        in_nested = any(a <= span[0] and span[1] <= b for (a,b) in nested_ranges)
        if in_nested:
            triples_nested.append((s, unprefix(p), o))
        else:
            triples_top.append((s, unprefix(p), o))

    # 收集 filters（原样保存，后续做若干专用解析）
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

# ------------------ 计划生成 ------------------

class PlanBuilder:
    def __init__(self, item):
        self.item = item
        self.steps: List[str] = []
        self.var_has_step: Dict[str, str] = {}  # ?x -> 显式集合名
        self.const_sets: Dict[str, str] = {}    # m.xxx -> {m.xxx}
        self.tmp_id = 0
        self.rank_target = None  # (var, prop, dir, top_k)
        self.project_override = None  # (kind, base, prop)

        # 解析 SPARQL
        self.ast = parse_sparql(item.get("sparql", ""))

        # 建立 var -> 被何属性引出的值变量（如 ?y ns:... ?sk0）
        self.prop_of_var: Dict[str, Tuple[str, str]] = {}  # objectVar -> (subjectVar, property)

        for s,p,o in self.ast["triples_top"] + self.ast["triples_nested"]:
            if is_var(s) and is_var(o):
                # o 是属性值变量
                self.prop_of_var[o] = (s, p)
            elif is_var(s) and is_literal(o):
                # 记录字面量属性（少见；一般是 ?v "xx"^^xsd:dateTime）
                pass

    def _new_alias(self, base: str) -> str:
        self.tmp_id += 1
        return f"{base}{self.tmp_id}"

    def _ensure_const_set(self, mid: str) -> str:
        """确保 RETRIEVE 了一次该常量，返回集合名。"""
        if mid not in self.const_sets:
            label = f"{{{mid}}}"
            # 第 0 步优先取第一个常量；其它常量也允许追加。
            step_index = len(self.steps)
            if step_index == 0:
                self.steps.append(f"0. RETRIEVE(\"{mid}\") → {label}")
            else:
                self.steps.append(f"{step_index}. RETRIEVE(\"{mid}\") → {label}")
            self.const_sets[mid] = label
        return self.const_sets[mid]

    def _add_hop(self, pred: str, src: str, reverse: bool, dst_var: str) -> None:
        step_index = len(self.steps)
        dst_alias = var_alias(dst_var)
        arrow = f" → {dst_alias}"
        self.steps.append(f"{step_index}. HOP({pred}, {src}, reverse={str(reverse)}){arrow}")
        self.var_has_step[dst_var] = dst_alias

    def _add_filter_type(self, var: str, type_mid: str) -> None:
        step_index = len(self.steps)
        alias = self.var_has_step.get(var, var_alias(var))
        hint = TYPE_HINTS.get(type_mid, None)
        if hint:
            self.steps.append(f"{step_index}. FILTER_HAS_TYPE({alias}, \"{type_mid}\")  （{hint}）")
        else:
            self.steps.append(f"{step_index}. FILTER_HAS_TYPE({alias}, \"{type_mid}\")")

    def _add_filter_edge(self, var: str, pred: str, mid: str) -> None:
        step_index = len(self.steps)
        alias = self.var_has_step.get(var, var_alias(var))
        self.steps.append(f"{step_index}. FILTER_HAS_EDGE({alias}, \"{pred}\", \"{mid}\")")

    def _add_filter_literal(self, var: str, pred: str, op: str, lit: str) -> None:
        step_index = len(self.steps)
        alias = self.var_has_step.get(var, var_alias(var))
        lit_show = lit.replace('"', '\\"')
        self.steps.append(f"{step_index}. FILTER_LITERAL({alias}, \"{pred}\", \"{op}\", \"{lit_show}\")")

    def _add_filter_interval_overlap(self, var: str, from_prop: str, to_prop: str, w_from: str, w_to: str) -> None:
        step_index = len(self.steps)
        alias = self.var_has_step.get(var, var_alias(var))
        self.steps.append(
            f"{step_index}. FILTER_INTERVAL_OVERLAP({alias}, "
            f"from=\"{from_prop}\", to=\"{to_prop}\", window=[\"{w_from}\",\"{w_to}\"])"
        )

    def _add_rank_top_by(self, var: str, prop: str, direction: str, top_k: int) -> None:
        step_index = len(self.steps)
        alias = self.var_has_step.get(var, var_alias(var))
        alias_star = alias + "*"
        self.steps.append(f"{step_index}. RANK_TOP_BY({alias}, \"{prop}\", {direction}, top_k={top_k}) → {alias_star}")
        # 记录排序目标，为 PROJECT 做准备
        self.rank_target = (alias_star, prop, direction, top_k)

    def _add_project_node(self, var: str) -> None:
        step_index = len(self.steps)
        alias = self.var_has_step.get(var, var_alias(var))
        self.steps.append(f"{step_index}. PROJECT_NODE({alias}) → 答案")

    def _add_project_property(self, base_alias: str, prop: str) -> None:
        step_index = len(self.steps)
        self.steps.append(f"{step_index}. PROJECT_PROPERTY({base_alias}, \"{prop}\") → 答案（属性值）")

    def _add_set_union(self, a_alias: str, b_alias: str, out_alias: str="Partners") -> str:
        step_index = len(self.steps)
        self.steps.append(f"{step_index}. SET_OP(UNION, {a_alias}, {b_alias}) → {out_alias}")
        return out_alias

    def build(self) -> str:
        triples = list(self.ast["triples_top"])  # 只对 top-level 三元组做主链
        filters = list(self.ast["filters"])

        # 1) 找“锚点”常量，从第一个常量开始 RETRIEVE
        consts = []
        for s,p,o in triples:
            if is_const(s):
                consts.append(unprefix(s))
            if is_const(o):
                consts.append(unprefix(o))
        consts = [c for i,c in enumerate(consts) if c not in consts[:i]]  # 去重保序

        if not consts:
            # 没有常量，退化处理：从 SELECT 变量入手（默认 ?x）
            pass
        else:
            # 取第一个作为起点（其余常量可能稍后也会 RETRIEVE）
            self._ensure_const_set(consts[0])

        # 2) 主链 HOP / FILTER：粗按“可从已知集合推进”的顺序
        known_sets = set(self.const_sets.keys())
        progressed = True
        used_triples = set()

        def resolve_var_alias(v: str) -> str:
            return self.var_has_step.get(v, var_alias(v))

        while progressed:
            progressed = False
            for idx, (s,p,o) in enumerate(triples):
                if idx in used_triples:
                    continue
                # 优先处理：常量 → 变量，或 变量 ← 常量（reverse）
                if is_const(s) and is_var(o):
                    src = self._ensure_const_set(unprefix(s))
                    self._add_hop(p, src, False, o)
                    used_triples.add(idx)
                    progressed = True
                elif is_var(s) and is_const(o):
                    # 已有 s 的集合 → 做过滤（若 s 已生成）；若尚未生成 s，且 o 是常量集合，可 reverse hop
                    s_alias = self.var_has_step.get(s)
                    if s_alias:
                        self._add_filter_edge(s, p, unprefix(o))
                        used_triples.add(idx)
                        progressed = True
                    else:
                        if unprefix(o) in known_sets:
                            src = self._ensure_const_set(unprefix(o))
                            self._add_hop(p, src, True, s)
                            used_triples.add(idx)
                            progressed = True
                elif is_var(s) and is_var(o):
                    # 若 s 已生成，则 hop 到 o
                    s_alias = self.var_has_step.get(s)
                    o_alias = self.var_has_step.get(o)
                    if s_alias and not o_alias:
                        src = s_alias
                        self._add_hop(p, src, False, o)
                        used_triples.add(idx)
                        progressed = True
                    elif o_alias and not s_alias:
                        src = o_alias
                        self._add_hop(p, src, True, s)
                        used_triples.add(idx)
                        progressed = True

            # 第二轮：类型过滤 notable_types
            for idx, (s,p,o) in enumerate(triples):
                if idx in used_triples:
                    continue
                if p == "common.topic.notable_types" and is_var(s) and is_const(o):
                    if self.var_has_step.get(s):
                        self._add_filter_type(s, unprefix(o))
                        used_triples.add(idx)
                        progressed = True

        # 3) 处理嵌套 filters → 时间窗 / 字面量 等
        # 3.1 ORDER/LIMIT → RANK_TOP_BY
        if self.ast["order"] and self.ast["limit"] == 1:
            order_var = self.ast["order"]["var"]
            direction = self.ast["order"]["dir"]
            # 尝试根据 ?sk 反查其来源（subjectVar, property）
            if order_var in self.prop_of_var:
                subj_var, prop = self.prop_of_var[order_var]
                if self.var_has_step.get(subj_var):
                    self._add_rank_top_by(subj_var, prop, direction, 1)
                    # 若是时间属性，默认投影该属性值
                    if prop.startswith("time.event."):
                        # 在最终 Project 时使用属性
                        self.project_override = ("property", self.rank_target[0], prop)

        # 3.2 字面量相等（str(?v) = "...") → 需要先定位 ?v 对应的属性
        for fl in filters:
            m = STR_EQ_RE.search(fl)
            if m:
                v = m.group("v")  # 如 ?sk0
                lit = m.group("lit")
                if v in self.prop_of_var:
                    subj_var, prop = self.prop_of_var[v]
                    if self.var_has_step.get(subj_var):
                        self._add_filter_literal(subj_var, prop, "==", lit)

        # 3.3 数值/日期比较 → 对应的属性过滤（?num < "1998-01-01"^^xsd:dateTime）
        for fl in filters:
            m = NUM_CMP_RE.search(fl)
            if m:
                v = m.group("v")
                op = m.group("op")
                lit = m.group("lit")
                if v in self.prop_of_var:
                    subj_var, prop = self.prop_of_var[v]
                    if self.var_has_step.get(subj_var):
                        self._add_filter_literal(subj_var, prop, op, lit)

        # 3.4 时间窗重叠：CWQ 里常见 from/to 两个 FILTER，取 <= 结束 && >= 开始
        # 先在 nested triples 中找 from/to 所属的 subject 变量及属性名
        from_prop = to_prop = None
        from_owner = to_owner = None
        for s,p,o in self.ast["triples_nested"]:
            if is_var(s) and is_var(o):  # 形如 ?y ns:...from ?sk1
                if p.endswith(".from"):
                    from_prop = p
                    from_owner = s
                elif p.endswith(".to"):
                    to_prop = p
                    to_owner = s
        w_from = w_to = None
        for fl in filters:
            fm = WINDOW_TO_RE.search(fl)
            if fm:
                w_from = fm.group("from")
            tm = WINDOW_FROM_RE.search(fl)
            if tm:
                w_to = tm.group("to")

        if from_prop and to_prop and from_owner and to_owner and w_from and w_to and (from_owner == to_owner):
            if self.var_has_step.get(from_owner):
                self._add_filter_interval_overlap(from_owner, from_prop, to_prop, w_from, w_to)

        # 4) UNION 简化处理：
        sparql_text = self.item.get("sparql", "")
        if "UNION" in sparql_text:
            # 针对“进出口合并找贸易伙伴”这类常见模式：
            # 组 A：...places_exported_to / exported_to
            # 组 B：...places_imported_from / imported_from
            # 尝试找出 A 集合和 B 集合，然后做一次合并。
            # 注意：这只是启发式，其他 UNON 结构可能不完全覆盖。
            alias_export = None
            alias_import = None
            for s,p,o in triples:
                # 以常量国家 c 为锚点
                if is_const(s) and p.endswith("places_exported_to") and is_var(o):
                    src = self._ensure_const_set(unprefix(s))
                    A = var_alias(o)
                    self.steps.append(f"{len(self.steps)}. HOP({p}, {src}) → {A}Rows")
                    self.var_has_step[o] = f"{A}Rows"
                    alias_export = f"{A}Partners"
                    # 继续接 exported_to
            # 第二跳
            for s,p,o in triples:
                if is_var(s) and p.endswith("imports_and_exports.exported_to") and is_var(o):
                    if self.var_has_step.get(s):
                        A2 = var_alias(o)
                        self.steps.append(f"{len(self.steps)}. HOP({p}, {self.var_has_step[s]}) → {A2}")
                        alias_export = A2

            # import 组
            for s,p,o in triples:
                if is_const(s) and p.endswith("places_imported_from") and is_var(o):
                    src = self._ensure_const_set(unprefix(s))
                    B = var_alias(o)
                    self.steps.append(f"{len(self.steps)}. HOP({p}, {src}) → {B}Rows")
                    self.var_has_step[o] = f"{B}Rows"
                    alias_import = f"{B}Partners"
            for s,p,o in triples:
                if is_var(s) and p.endswith("imports_and_exports.imported_from") and is_var(o):
                    if self.var_has_step.get(s):
                        B2 = var_alias(o)
                        self.steps.append(f"{len(self.steps)}. HOP({p}, {self.var_has_step[s]}) → {B2}")
                        alias_import = B2

            if alias_export and alias_import:
                union_alias = self._add_set_union(alias_export, alias_import, out_alias="Partners")
                # 若后续还有对 Partners 的类型/时区过滤，则最佳努力在已生成的 FILTER 段落中处理（见上文）

        # 5) 末尾 PROJECT：优先用 SELECT ?x；若触发了 rank+日期属性，使用 PROJECT_PROPERTY
        sel_var = None
        # 大多数 CWQ 用 SELECT DISTINCT ?x
        # 这里简单从原 SPARQL 文本提取第一个 SELECT ?var
        msel = re.search(r"SELECT\s+DISTINCT\s+(?P<v>\?[A-Za-z0-9_]+)", self.item.get("sparql", ""), re.I)
        if msel:
            sel_var = msel.group("v")

        if self.project_override and self.project_override[0] == "property":
            base_alias, prop = self.project_override[1], self.project_override[2]
            self._add_project_property(base_alias, prop)
        elif sel_var and self.var_has_step.get(sel_var):
            self._add_project_node(sel_var)
        else:
            # 兜底：若没有显式的 select var 集合，且做了 rank，则按照 rank 的集合投影属性
            if self.rank_target:
                alias_star, prop, _, _ = self.rank_target
                self._add_project_property(alias_star, prop)
            elif sel_var:
                self.steps.append(f"{len(self.steps)}. PROJECT_NODE({var_alias(sel_var)}) → 答案")

        # 标题 + Plan
        header = []
        webq_id = self.item.get("webqsp_ID") or self.item.get("ID")
        header.append(f"{webq_id}：")
        header.append(f"Q: {self.item.get('question','').strip()}")
        header.append("Plan")
        return "\n".join(header + self.steps) + "\n"

# === NEW: structured plan generator for Freebase SPARQL (CWQ style) ===
# 输出兼容 StageDetectorSteps 的 steps[]
_TRI_RE = re.compile(
    r"(?P<s>(?:\?[A-Za-z0-9_]+|ns:m\.[A-Za-z0-9_]+))\s+"
    r"(?P<p>ns:[A-Za-z0-9_.]+)\s+"
    r"(?P<o>(?:\?[A-Za-z0-9_]+|ns:m\.[A-Za-z0-9_]+|\".*?\"(?:\^\^xsd:[A-Za-z:]+)?))\s*\."
)


def _unprefix_simple(term: str) -> str:
    return term.strip().replace("ns:", "")


def _is_var(tok: str) -> bool:
    return tok.strip().startswith("?")


def _is_const(tok: str) -> bool:
    return tok.strip().startswith("ns:m.")


def _extract_where_block_simple(sparql: str) -> str:
    idx = sparql.find("WHERE")
    if idx < 0:
        return ""
    brace = sparql.find("{", idx)
    if brace < 0:
        return ""
    depth = 0
    chars: List[str] = []
    for pos in range(brace, len(sparql)):
        ch = sparql[pos]
        if ch == "{":
            depth += 1
            if depth == 1:
                continue
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        if depth >= 1:
            chars.append(ch)
    return "".join(chars)


def _first_const_entity(triples: List[Tuple[str, str, str]]) -> Optional[str]:
    for s, _, o in triples:
        if _is_const(s):
            return _unprefix_simple(s)
        if _is_const(o):
            return _unprefix_simple(o)
    return None


def _new_uid(idx: int) -> str:
    return f"s{idx}"


def generate_linear_steps_from_sparql(sparql: str, question: Optional[str] = None) -> Tuple[List[Dict[str, Any]], str]:
    """
    读取 Freebase SPARQL，返回 (steps, plan_text)。
    steps 为兼容 StageDetectorSteps 的字典列表，plan_text 为可显示的文本计划。
    该实现为启发式的最小版，覆盖常见 "常量 → hop → node_feature(name)" 模式。
    """

    body = _extract_where_block_simple(sparql)
    triples: List[Tuple[str, str, str]] = [
        (s, _unprefix_simple(p), o) for s, p, o in _TRI_RE.findall(body)
    ]

    steps: List[Dict[str, Any]] = []
    lines: List[str] = []
    uid_idx = 0

    anchor = _first_const_entity(triples)
    if anchor:
        steps.append(
            {
                "uid": _new_uid(uid_idx),
                "kind": "retrieve",
                "produces": f"{{{anchor}}}",
                "retrieve": {"anchor_id": anchor},
            }
        )
        lines.append(f"{uid_idx}. RETRIEVE(\"{anchor}\") → {{{anchor}}}")
        uid_idx += 1

    produced_sets: Dict[str, str] = {}
    if anchor:
        for s, p, o in triples:
            if _is_const(s) and _is_var(o):
                var_name = o.strip()[1:].upper()
                set_name = var_name
                steps.append(
                    {
                        "uid": _new_uid(uid_idx),
                        "kind": "hop",
                        "produces": set_name,
                        "hop": {
                            "bind_from": f"{{{anchor}}}",
                            "rel": p,
                            "reverse": False,
                            "type_chain": [],
                        },
                        "requires": [f"{{{anchor}}}"],
                    }
                )
                lines.append(f"{uid_idx}. HOP({p}, {{{anchor}}}, reverse=False) → {set_name}")
                produced_sets[o.strip()] = set_name
                uid_idx += 1

        last_set = None
        for _, set_name in produced_sets.items():
            last_set = set_name

        if last_set:
            steps.append(
                {
                    "uid": _new_uid(uid_idx),
                    "kind": "node_feature",
                    "produces": "Ans",
                    "node_feature": {"from_set": last_set, "attr": "name"},
                    "requires": [last_set],
                }
            )
            lines.append(f"{uid_idx}. PROJECT_PROPERTY({last_set}, \"name\") → 答案")
            uid_idx += 1

    plan_text_lines = [f"Q: {question or ''}", "Plan"]
    plan_text_lines.extend(lines)
    plan_text = "\n".join(plan_text_lines) + "\n"
    return steps, plan_text

# ------------------ 主程序 ------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="ComplexWebQuestions_test.json 路径")
    ap.add_argument("--ids", nargs="*", help="按 webqsp_ID 过滤（如 WebQTest-832 等）")
    ap.add_argument("--sample", type=int, default=0, help="随机抽样 N 条（当未提供 --ids 时）")
    ap.add_argument("--out", default="", help="输出到文件；默认仅打印到 stdout")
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

    outputs: List[str] = []
    for it in items:
        try:
            pb = PlanBuilder(it)
            outputs.append(pb.build())
        except Exception as e:
            outputs.append(f"# 解析失败：{it.get('webqsp_ID')}  —  {e}\n")

    out_text = "\n".join(outputs)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(out_text)
        print(f"[Saved] {args.out}")
    else:
        print(out_text)

if __name__ == "__main__":
    main()
