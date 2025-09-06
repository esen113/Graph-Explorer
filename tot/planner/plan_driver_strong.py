# -*- coding: utf-8 -*-
"""
plan_driver_strong.py —— 强提示版 planner 驱动（严格，带全量可追踪日志）
流水线：关键词 → 类型 → 实体 → 关系抽取(hints=类型+实体) → 子图 → 计划 → linear

新增：
  - _dlog / _DebugLogHandler / mirror_logs_to_agent：把 tot.planner 日志镜像进 agent.debug_log
  - LLMSpy：记录所有 LLM 调用的 prompt + 响应（关键词/关系/计划选择）
  - RetrieverSpy：记录每次 Sentence-Transformers/FAISS 检索的相似度与候选详情
  - [NEW] _log_type_similarity：记录 “关键词 ↔ 类型名(NODE_TYPES)” 的向量相似度矩阵 (基于 retriever 的嵌入)
  - plan_strong_for_question 流程自动写入 debug_log，并（一次性）注入 [BOOT/INJECT] 快照
"""

from __future__ import annotations
import logging
import re
import json
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple
import os  # NEW: env switches

import numpy as np  # NEW: 用于相似度计算

from tot.planner.planner_builder import build_plan, build_plans_multi
from tot.planner.subgraph_builder import build_subgraph
from tot.planner.extract_relations import extract_relations_ultra_simple
from tot.planner.type_classifier import (
    set_node_types, classify_keywords, set_feature_names  # <— NEW
)
from tot.planner.entity_resolver import resolve_entities
from tot.planner.plan_selector_llm import select_plan_with_llm  # NEW

# 用上层命名空间便于被 run.py 的 handler 捕获
log = logging.getLogger("tot.planner")


# ================= 工具：把日志灌进 agent.debug_log =================

def _dlog(agent, text: str) -> None:
    """安全追加到 agent.debug_log。"""
    if agent is None:
        return
    try:
        agent.debug_log.append(text)
    except Exception:
        pass


class _DebugLogHandler(logging.Handler):
    """把 logging 记录镜像写入 agent.debug_log。"""
    def __init__(self, agent, level=logging.DEBUG):
        super().__init__(level=level)
        self.agent = agent
        self.setFormatter(logging.Formatter("%(asctime)s  [planner]  %(message)s"))

    def emit(self, record):
        try:
            _dlog(self.agent, self.format(record))
        except Exception:
            self.handleError(record)


@contextmanager
def mirror_logs_to_agent(agent, logger_name: str = "tot.planner"):
    """上下文：把 logger 的输出镜像到 agent.debug_log。"""
    if agent is None:
        yield
        return
    lg = logging.getLogger(logger_name)
    h = _DebugLogHandler(agent, level=logging.DEBUG)
    lg.addHandler(h)
    try:
        yield
    finally:
        try:
            lg.removeHandler(h)
        except Exception:
            pass


# ================= Spy：LLM / Retriever =================

class LLMSpy:
    """
    透明包装 llm.invoke(...)：
      - 打印 label、温度/参数、prompt 全文、token 粗略估计
      - 打印响应（string 或 JSON）
      - 写入 agent.debug_log
    """
    def __init__(self, base_llm, *, agent, label: str):
        self.base = base_llm
        self.agent = agent
        self.label = label
        self.call_idx = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _tok_count(self, text: str) -> Optional[int]:
        try:
            enc = getattr(self.base, "enc", None)
            if enc:
                return len(enc.encode(text))
        except Exception:
            pass
        return None

    def invoke(self, prompt: str, temperature: Optional[float] = None,
               expect_json: bool = False, **kw):
        self.call_idx += 1
        t = temperature if temperature is not None else getattr(self.base, "temperature", None)
        tok_n = self._tok_count(prompt)
        _dlog(self.agent, f"\n[LLM:{self.label}#{self.call_idx}] temperature={t} expect_json={expect_json} extra={kw or {}}")
        _dlog(self.agent, f"[LLM:{self.label}#{self.call_idx}] PROMPT (len={len(prompt)} chars{', ~'+str(tok_n)+' tok' if tok_n is not None else ''}):\n{prompt}")

        resp = self.base.invoke(prompt, temperature=t, expect_json=expect_json, **kw)

        if isinstance(resp, (dict, list)):
            _dlog(self.agent, f"[LLM:{self.label}#{self.call_idx}] RESPONSE(JSON): {json.dumps(resp, ensure_ascii=False)}")
        else:
            _dlog(self.agent, f"[LLM:{self.label}#{self.call_idx}] RESPONSE(str): {str(resp)}")
        return resp


class RetrieverSpy:
    """
    透明包装 Retriever：
      - 打印每次查询、k、阈值、度量(metric)、模型名
      - 打印返回候选（id/type/name）与相似度
      - 写入 agent.debug_log
    """
    def __init__(self, base_retriever, *, agent, label: str):
        self.base = base_retriever
        self.agent = agent
        self.label = label
        self.call_idx = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _pick_name(self, node: Dict[str, Any]) -> str:
        nid = str(node.get("id", ""))
        ntype = str(node.get("type", ""))
        g = getattr(self.base, "graph", {}) or {}
        info = (g.get(f"{ntype}_nodes", {}) or {}).get(nid, {}) or {}
        feats = info.get("features", {}) or {}
        return (info.get("name") or feats.get("name") or info.get("title")
                or (feats.get("title") if isinstance(feats.get("title"), str) else "") or "")

    def _embed_info(self, query_text: str) -> Dict[str, Any]:
        out = {}
        try:
            if hasattr(self.base, "_embed_query"):
                vec = self.base._embed_query(query_text)
                if vec is not None:
                    arr = np.array(vec).reshape(-1)
                    out["dim"] = int(arr.shape[0])
                    try:
                        out["l2_norm"] = float(np.linalg.norm(arr))
                    except Exception:
                        pass
                    out["head"] = [float(x) for x in arr[:8]]
        except Exception:
            pass
        return out

    def _log_results(self, q: str, results: List[Tuple[float, Dict[str, Any]]], k: int, min_score: Optional[float]):
        self.call_idx += 1
        metric = getattr(self.base, "metric", None)
        model  = getattr(self.base, "query_model", None)
        model_name = getattr(model, "name_or_path", None) or getattr(model, "model_card", None) or str(model)
        emb = self._embed_info(q)

        _dlog(self.agent, f"\n[RET:{self.label}#{self.call_idx}] metric={metric} model={model_name} k={k} min_score={min_score}")
        if emb:
            _dlog(self.agent, f"[RET:{self.label}#{self.call_idx}] query_embed: dim={emb.get('dim')} l2_norm={emb.get('l2_norm')} head8={emb.get('head')}")
        _dlog(self.agent, f"[RET:{self.label}#{self.call_idx}] QUERY: {q!r}")

        table = []
        for i, (score, node) in enumerate(results, 1):
            nid, ntype = node.get("id"), node.get("type")
            name = node.get("name") or self._pick_name(node)
            table.append({"rank": i, "score": float(score), "id": nid, "type": ntype, "name": name})
        _dlog(self.agent, f"[RET:{self.label}#{self.call_idx}] RESULTS: {json.dumps(table, ensure_ascii=False)}")

    # 包装 3 个入口
    def search_many_score(self, query_text: str, k: int = 4):
        out = self.base.search_many_score(query_text, k)
        self._log_results(query_text, out, k, min_score=None)
        return out

    def search_and_filter(self, query_text: str, k: int = 4, min_score: float = 0.50):
        pairs = self.base.search_and_filter(query_text, k=k, min_score=min_score)
        self._log_results(query_text, pairs, k, min_score)
        return pairs

    def search_single_score(self, query_text: str, top_k: int = 1):
        score, node = self.base.search_single_score(query_text, top_k)
        pairs = [] if node is None else [(score, node)]
        self._log_results(query_text, pairs, top_k, min_score=None)
        return score, node

    # 兼容旧 API
    def search_many(self, query_text: str, k: int = 4):
        return self.base.search_many(query_text, k)

    def search_single(self, query_text: str, top_k: int = 1):
        return self.base.search_single(query_text, top_k)


# ================== 辅助 ==================

def _flatten_relations(relations_obj: Dict[str, Any]) -> List[List[str]]:
    """
    将各种『宽松』表示（dict/list/tuple，且 s/o 可为标量或序列）统一扁平化为
    严格的字符串三元组列表：List[List[str]]，每项恰好为 [subj, pred, obj] 三个 str。
    规则：
      - 容忍 relations_obj 是 dict({"relations": [...]}) 或直接是 list/tuple
      - 三元组支持 dict/list/tuple 两种写法；s/o 若为 list/tuple 做笛卡儿展开
      - s/p/o 最终都会转为去空白后的 str；为空则跳过
      - 遍历顺序与展开顺序稳定；不去重，不改变大小写
    """
    def _as_rel_list(x: Any) -> List[Any]:
        if isinstance(x, dict):
            return list(x.get("relations", []) or [])
        if isinstance(x, (list, tuple)):
            return list(x)
        return []

    def _pick_spo(tri: Any) -> Tuple[Any, Any, Any] | None:
        # dict 形式（含别名）
        if isinstance(tri, dict):
            s = tri.get("s", tri.get("subj", tri.get("subject")))
            p = tri.get("p", tri.get("r", tri.get("rel", tri.get("predicate"))))
            o = tri.get("o", tri.get("obj", tri.get("object")))
            return (s, p, o)
        # list/tuple 形式
        if isinstance(tri, (list, tuple)) and len(tri) == 3:
            return (tri[0], tri[1], tri[2])
        return None

    def _to_list(x: Any) -> List[Any]:
        if x is None:
            return []
        if isinstance(x, (list, tuple)):
            return list(x)
        return [x]

    def _as_text(x: Any) -> str | None:
        try:
            s = str(x).strip()
            return s if s else None
        except Exception:
            return None

    rels_raw = _as_rel_list(relations_obj)
    out: List[List[str]] = []

    for tri in rels_raw:
        spo = _pick_spo(tri)
        if spo is None:
            log.debug("[_flatten_relations] skip malformed triple: %r", tri)
            continue

        s_raw, p_raw, o_raw = spo

        # 谓词：强制转 str 并去空白；空则跳过
        p = _as_text(p_raw)
        if p is None:
            log.debug("[_flatten_relations] skip: empty predicate: %r", p_raw)
            continue

        # 主体/客体：允许序列，逐一展开；每个元素转 str 去空白；空则丢弃
        s_list = [t for t in _to_list(s_raw) if _as_text(t) is not None]
        o_list = [t for t in _to_list(o_raw) if _as_text(t) is not None]
        if not s_list or not o_list:
            log.debug("[_flatten_relations] skip: empty subject/object after filtering: s=%r o=%r", s_raw, o_raw)
            continue

        for s_item in s_list:
            s = _as_text(s_item)  # type: ignore
            for o_item in o_list:
                o = _as_text(o_item)  # type: ignore
                if s is None or o is None:
                    continue
                out.append([s, p, o])

    return out


def _uniq(xs: List[str]) -> List[str]:
    seen, out = set(), []
    for x in xs:
        if not x or x in seen:
            continue
        seen.add(x); out.append(x)
    return out


def _clean_types_by_adjacent(question: str, ents: Dict[str, Any], types: List[str]) -> List[str]:
    if not types or not ents:
        return types
    def _norm(s: str) -> str:
        return s.casefold().strip() if isinstance(s, str) else ""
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
        ent2types_norm[et] = {_norm(t) for t in cand if isinstance(t, str)}

    q = question
    def _adjacent(type_txt: str, ent_txt: str) -> bool:
        import re as _re
        pat1 = _re.compile(rf"\b{_re.escape(type_txt)}\b\W*\b{_re.escape(ent_txt)}\b", _re.IGNORECASE)
        pat2 = _re.compile(rf"\b{_re.escape(ent_txt)}\b\W*\b{_re.escape(type_txt)}\b", _re.IGNORECASE)
        return bool(pat1.search(q) or pat2.search(q))

    keep: List[str] = []
    for t in types:
        tn = _norm(t)
        remove = False
        for e, cset in ent2types_norm.items():
            if not cset:
                continue
            if _adjacent(t, e) and (tn in cset):
                remove = True
                break
        if not remove:
            keep.append(t)
    return keep


# ================== NEW：Type ↔ Keyword 相似度日志 ==================

def _log_type_similarity(
    *,
    agent,
    retriever,
    graph_cfg,
    keywords: List[str],
    topn: int = 5
) -> None:
    """
    使用 retriever 的嵌入模型，对每个 keyword 与每个 NODE_TYPES 类型名做相似度。
    将 TopN 结果写入 agent.debug_log，便于解释 type classifier 的判定依据。
    """
    try:
        if retriever is None or not hasattr(retriever, "_embed_query"):
            _dlog(agent, "[TYPE/SIM] disabled: retriever has no _embed_query")
            return

        types_all = list(getattr(graph_cfg, "NODE_TYPES", []) or [])
        if not types_all:
            _dlog(agent, "[TYPE/SIM] skipped: graph_cfg.NODE_TYPES is empty")
            return

        metric = getattr(retriever, "metric", "ip")
        model  = getattr(retriever, "query_model", None)
        model_name = getattr(model, "name_or_path", None) or getattr(model, "model_card", None) or str(model)

        _dlog(agent, f"[TYPE/SIM] using retriever embedding model={model_name} metric={metric}")
        # 预嵌入类型名
        type_vecs: Dict[str, np.ndarray] = {}
        for t in types_all:
            vec = retriever._embed_query(t)
            if vec is None:
                continue
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(arr)) + 1e-12
            type_vecs[t] = arr / n

        for kw in keywords or []:
            try:
                vkw = retriever._embed_query(kw)
                if vkw is None:
                    continue
                vkw = np.asarray(vkw, dtype=np.float32).reshape(-1)
                vkw = vkw / (float(np.linalg.norm(vkw)) + 1e-12)

                scores: List[Tuple[str, float]] = []
                for t, vt in type_vecs.items():
                    # Normalize 后内积即 Cosine，相容 "ip"/"cosine"
                    s = float(np.dot(vkw, vt))
                    scores.append((t, s))
                scores.sort(key=lambda x: x[1], reverse=True)
                tops = ", ".join(f"{t}:{s:.3f}" for t, s in scores[:topn])
                _dlog(agent, f"[TYPE/SIM] {kw!r}  →  {tops}")
            except Exception as _:
                pass
    except Exception as e:
        _dlog(agent, f"[TYPE/SIM] failed: {e}")


# ================== 主流程 ==================

def plan_strong_for_question(
    *,
    question: str,
    agent,                 # GraphAgent
    graph_cfg,
    max_combo: int = 4048,
    max_hops: int = 8,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    """严格强提示：只用『类型+实体』做关系抽取 hints，返回中间产物 bundle，并把关键日志写入 agent.debug_log。"""
    from tot.planner.keyword_extractor import extract_keywords

    qid = getattr(agent, "_qid", "NA")

    # 明确分段：Planner 日志开始
    _dlog(agent, "\n========== [PLANNER/BEGIN] ==========")

    # ---- 用 context manager 把 tot.planner 日志镜像进 agent.debug_log ----
    with mirror_logs_to_agent(agent):
        # ---- 同步“真实类型 & 特征词表”给 type classifier（关键改动） ----
        try:
            _real = list(getattr(graph_cfg, "NODE_TYPES", []))                 # 真实节点类型
            _feat = list(getattr(graph_cfg, "FEATURE_NODE_TYPES", set()))      # 特征词表
            set_node_types(sorted(set(_real)))          # 仅注册真实类型
            set_feature_names(sorted(set(_feat)))       # 单独注册特征
        except Exception as e:
            log.warning("set_node_types / set_feature_names failed: %s", e)

        # ---- Spies ----
        kws_llm = LLMSpy(agent.llm, agent=agent, label="extract_keywords") if getattr(agent, "llm", None) else None
        rel_llm = LLMSpy(agent.llm, agent=agent, label="extract_relations") if getattr(agent, "llm", None) else None
        sel_llm = LLMSpy(agent.llm, agent=agent, label="plan_selector")     if getattr(agent, "llm", None) else None
        retr    = RetrieverSpy(agent.retriever, agent=agent, label="resolver+subgraph") if getattr(agent, "retriever", None) else None

        # ---- 关键词抽取 ----
        _dlog(agent, f"[CFG] graph_cfg={'OK' if graph_cfg else 'None'} "
                     f"NODE_TYPES_n={len(getattr(graph_cfg,'NODE_TYPES',[])) if graph_cfg else 0} "
                     f"FEWSHOTS={'YES' if (graph_cfg and getattr(graph_cfg,'KEYWORD_FEWSHOTS',None)) else 'NO'}")
        try:
            kws = extract_keywords(
                question, kws_llm or agent.llm, graph_cfg=graph_cfg,
                temperature=agent.temperature if temperature is None else temperature, max_retry=3,
            )
            if isinstance(kws, dict):
                kws = kws.get("biomedical_keywords", [])
        except Exception as e:
            log.warning("extract_keywords failed: %s", e)
            kws = []
        kws = [k for k in (kws or []) if isinstance(k, str) and k.strip()]
        _dlog(agent, f"[KW] keywords: {kws}")

        # ---- NEW: 记录 “关键词 ↔ 类型名” 相似度证据 ----
        try:
            _log_type_similarity(agent=agent, retriever=retr or agent.retriever,
                                 graph_cfg=graph_cfg, keywords=kws)
        except Exception:
            pass

        # ---- 类型/特征/实体 判别（已 feature-aware）----
        try:
            label = classify_keywords(kws or [])
        except Exception as e:
            log.warning("classify_keywords failed: %s", e)
            label = {"types": [], "entities": []}
        _dlog(agent, f"[TYPE] classified: {json.dumps(label, ensure_ascii=False)}")

        # ---- 仅对“实体”做解析（类型+特征都不进 resolver）----
        try:
            ents = resolve_entities(label.get("entities", []), retr or agent.retriever, question, top_k=3) or {}
        except Exception as e:
            log.warning("resolve_entities failed: %s", e)
            ents = {}
        _dlog(agent, f"[ENT] resolved_entities: {list(ents.keys())}")

        types = list(label.get("types", []) or [])
        types_raw = types[:]
        # NEW: default DISABLED; enable only if env says so
        DISABLE_ADJ_FILTER = os.getenv("PLANNER_DISABLE_ADJACENT_TYPE_FILTER", "1").lower() in {"1","true","yes"}
        if DISABLE_ADJ_FILTER:
            _dlog(agent, "[TYPE] adjacent-type-filter DISABLED (default; set PLANNER_DISABLE_ADJACENT_TYPE_FILTER=0 to enable)")
        else:
            types = _clean_types_by_adjacent(question, ents, types)
        label["types_raw"] = types_raw
        label["types"] = types

        # NEW: optional env switch to keep duplicate hints (no de-dup)
        DEDUP_HINTS = os.getenv("PLANNER_DEDUP_HINTS", "1").lower() not in {"0","false","no"}
        hints_seq = (types or []) + list(ents.keys())
        hints = _uniq(hints_seq) if DEDUP_HINTS else hints_seq
        if not DEDUP_HINTS:
            _dlog(agent, "[HINTS] de-duplication DISABLED by env PLANNER_DEDUP_HINTS")
        _dlog(agent, f"[HINTS] tokens for relation extractor: {hints}")

        # ---- 关系抽取 ----
        try:
            rels_obj = extract_relations_ultra_simple(
                question, hints, rel_llm or agent.llm, graph_cfg=graph_cfg,
                temperature=agent.temperature if temperature is None else temperature,
            )
            relations_raw  = rels_obj.get("relations", [])
            relations_flat = _flatten_relations(rels_obj)
            # 回退：对 list 形式的 relations 做强力展平（宽容 s/o 为序列、允许空 predicate）
            if (not relations_flat) and isinstance(relations_raw, list) and relations_raw:
                tmp = []
                for r in relations_raw:
                    try:
                        if isinstance(r, dict):
                            s = r.get("s") or r.get("subj") or r.get("subject")
                            p = r.get("p") or r.get("r") or r.get("rel") or r.get("predicate")
                            o = r.get("o") or r.get("obj") or r.get("object")
                        elif isinstance(r, (list, tuple)) and len(r) >= 3:
                            s, p, o = r[0], r[1], r[2]
                        else:
                            continue
                        s_list = s if isinstance(s, (list, tuple, set)) else [s]
                        o_list = o if isinstance(o, (list, tuple, set)) else [o]
                        p_txt  = ("" if p is None else str(p)).strip()
                        for si in s_list:
                            for oi in o_list:
                                si_txt = ("" if si is None else str(si)).strip()
                                oi_txt = ("" if oi is None else str(oi)).strip()
                                if si_txt and oi_txt:
                                    tmp.append([si_txt, p_txt, oi_txt])
                    except Exception:
                        continue
                relations_flat = tmp
        except Exception as e:
            log.warning("extract_relations_ultra_simple failed: %s", e)
            relations_raw, relations_flat = [], []

        _dlog(agent, f"[REL] raw: {json.dumps(relations_raw, ensure_ascii=False)}")
        _dlog(agent, f"[REL] flat: {json.dumps(relations_flat, ensure_ascii=False)}")

        # ---- 子图/计划 ----
        subgraph = build_subgraph(
            relations         = relations_flat,
            graph_cfg         = graph_cfg,
            type_classifier   = classify_keywords,
            entity_resolver   = lambda ents_, retriever=None, question="": resolve_entities(
                ents_, retr or agent.retriever, question, top_k=3
            ),
            retriever         = retr or agent.retriever,
            original_question = question,
            max_combo         = max_combo,
        )
        _dlog(agent, f"[SUBGRAPH] anchors: {subgraph.get('anchors', [])}")
        _dlog(agent, f"[SUBGRAPH] size: {{'nodes': {len(subgraph.get('nodes', []))}, 'edges': {len(subgraph.get('edges', []))}}}")

        try:
            plan_candidates = build_plans_multi(
                subgraph=subgraph, graph_cfg=graph_cfg, question=question,
                max_hops=max_hops, max_joins_per_mid=512, max_variants=8
            )
        except Exception as e:
            log.error("build_plans_multi failed: %s", e)
            plan_candidates = []
        _dlog(agent, f"[PLAN] candidates_n: {len(plan_candidates)}")

        if not plan_candidates:
            bundle = {
                "keywords": kws, "label": label, "resolved_entities": ents, "hints": hints,
                "relations_raw": relations_raw, "relations_flat": relations_flat,
                "subgraph": subgraph, "plan": {"components": [], "combine": None, "linear": []},
                "linear": [], "uids": []
            }
        else:
            if len(plan_candidates) >= 2 and sel_llm is not None:
                try:
                    # 暂时切换 agent.llm 以便记录 plan 选择的 prompt/响应
                    orig_llm = agent.llm
                    agent.llm = sel_llm
                    sel = select_plan_with_llm(
                        question=question, plans=plan_candidates, agent=agent,
                        graph_cfg=graph_cfg, subgraph=subgraph, temperature=0.0
                    )
                    plan = sel["selected_plan"]
                    _dlog(agent, f"[PLAN] selected_index: {sel.get('selected_index')}")
                except Exception as e:
                    log.warning("select_plan_with_llm failed: %s", e)
                    plan = plan_candidates[0]["plan"]
                finally:
                    agent.llm = orig_llm
            else:
                plan = plan_candidates[0]["plan"]

            linear = plan.get("linear") or []
            if not linear:
                for comp in plan.get("components", []) or []:
                    linear.extend(comp.get("linear", []) or [])

            _dlog(agent, f"[PLAN] linear.len: {len(linear)}")
            _dlog(agent, f"[PLAN] uids: {[s.get('uid') for s in linear]}")

            bundle = {
                "keywords": kws,
                "label": label,
                "resolved_entities": ents,
                "hints": hints,
                "relations_raw": relations_raw,
                "relations_flat": relations_flat,
                "subgraph": subgraph,
                "plan": plan,
                "linear": linear,
                "uids": [s.get("uid") for s in linear],
                "plan_candidates_n": len(plan_candidates),
            }

        # 在 driver 内部也尝试注入一次 [BOOT/INJECT]（若 run.py 已注入，会跳过）
        try:
            if agent is not None and not getattr(agent, "_planner_injected", False):
                inject_boot_log(
                    agent=agent, qid=str(qid), question=question,
                    bundle=bundle, extra={"max_combo": max_combo, "max_hops": max_hops}
                )
                setattr(agent, "_planner_injected", True)
        except Exception:
            pass

        # 明确分段：Planner 日志结束
        _dlog(agent, "========== [PLANNER/END] ==========")

        return bundle


# ================== 注入 [BOOT/INJECT] ==================

def inject_boot_log(
    *,
    agent,
    qid: str,
    question: str,
    bundle: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """把快照注入 debug_log 顶部（原样保留）。"""
    subgraph = bundle["subgraph"]
    linear   = bundle["linear"]
    uids     = bundle.get("uids", [])
    relations_raw  = bundle.get("relations_raw", [])
    relations_flat = bundle.get("relations_flat", [])
    hints          = bundle.get("hints", [])
    kws            = bundle.get("keywords", [])
    label          = bundle.get("label", {})
    ents          = bundle.get("resolved_entities", {})

    def _brief_plan(linear_steps):
        lines = []
        for s in linear_steps or []:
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
    inject.append(f"[INJECT] hints={hints}")
    inject.append(f"[INJECT] relations_raw={relations_raw}")
    inject.append(f"[INJECT] relations_flat={relations_flat}")
    inject.append(
        f"[INJECT] subgraph: anchors={anchors_show}  nodes={len(subgraph.get('nodes', []))}  edges={len(subgraph.get('edges', []))}"
    )
    inject.append(f"[INJECT] plan_linear.len={len(linear or [])}  uids={uids}")
    inject.append(f"[INJECT] anchors_readable={[f'{a}({_safe_name(a)})' for a in (anchors_show or [])]}")
    if extra:
        inject.append(f"[INJECT] args: {extra}")
    # 安全统计：兼容 list/tuple/dict/长度不等/空 predicate 的关系项
    def _safe_expected_obj_count(rels):
        objs = set()
        if not rels:
            return 0
        for tri in rels:
            try:
                # 支持 dict 形式
                if isinstance(tri, dict):
                    o = tri.get("o") or tri.get("obj") or tri.get("object")
                # 支持 list/tuple
                elif isinstance(tri, (list, tuple)):
                    o = tri[2] if len(tri) >= 3 else None
                else:
                    o = None
                if o is None:
                    continue
                # 展开可迭代客体
                if isinstance(o, (list, tuple, set)):
                    for x in o:
                        if x is None:
                            continue
                        sx = str(x).strip()
                        if sx:
                            objs.add(sx)
                else:
                    sx = str(o).strip()
                    if sx:
                        objs.add(sx)
            except Exception:
                # 单条坏样本不影响整体
                continue
        return len(objs)

    expected_objs = _safe_expected_obj_count(relations_flat)
    kinds = [s.get("kind") for s in (linear or [])]
    if expected_objs >= 2 and "postprocess" not in kinds:
        inject.append("[INJECT][WARN] no postprocess (INTERSECT) despite multi-target relations")
    if isinstance(anchors_show, list) and len(anchors_show) < expected_objs:
        inject.append(f"[INJECT][WARN] fewer anchors ({len(anchors_show)}) than relation objects ({expected_objs})")

    for line in _brief_plan(linear or []):
        inject.append("[INJECT] " + line)

    # 头部注入；避免重复
    if not getattr(agent, "_planner_injected", False):
        agent.debug_log[:0] = inject




