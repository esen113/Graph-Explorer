# -*- coding: utf-8 -*-
"""
graph_funcs —— minimal helpers (flatten + safe get + Hop k + feature read)
with optional reverse-hop support
"""

import json
import os
import pickle
from typing import Dict, Set, Tuple, Optional

import networkx as nx  # noqa: F401 (保留以兼容你原环境)
import numpy as np     # noqa: F401
import pandas as pd    # noqa: F401


class graph_funcs:
    def __init__(
        self,
        graph: dict,
        *,
        type_vocabulary: Optional[Set[str]] = None,
        reverse_map: Optional[Dict[str, Tuple[str, str]]] = None,
        allow_id_prefix_fallback: bool = False,
    ):
        # 兼容两种格式并保留“分组键” -> 节点类型的线索
        self.graph_index: Dict[str, dict] = {}
        self._group_type_of: Dict[str, str] = {}  # nid -> 规范化后的组键
        vocab = list(type_vocabulary or [])
        self.type_vocabulary = set(vocab) or None
        self._type_vocab_norm = {
            self._normalize_type_key(x): x for x in vocab
        } or None
        self.reverse_map = dict(reverse_map or {})
        self._allow_id_prefix_fallback = bool(allow_id_prefix_fallback)

        for k, v in graph.items():
            if isinstance(v, dict) and "neighbors" in v:
                # 顶层为 {nid: {...}}
                self.graph_index[str(k)] = v
            else:
                # 顶层为 {type_key: {nid: {...}}}
                group_key = self._normalize_type_key(str(k))
                for nid, info in v.items():
                    nid = str(nid)
                    self.graph_index[nid] = info
                    self._group_type_of[nid] = group_key

        # 确保 features 存在
        for nid, info in self.graph_index.items():
            if "features" not in info or not isinstance(info["features"], dict):
                info["features"] = {}

        # ✨ 加载时做一次全量注入（使用已有组锚 + 词表对齐）
        self.autofill_node_types()

        # 计算全局关系枚举（供外部校验用）
        rel_set = set()
        for info in self.graph_index.values():
            rel_set.update(info.get("neighbors", {}).keys())
        self.rel_types = sorted(rel_set)

    # ---------- 单跳 (正向) ----------
    def hop_once(self, ids, rel):
        out = set()
        for nid in ids:
            nid = str(nid)  # 保证是 str
            if nid not in self.graph_index:    # 防止错误
                continue
            nbrs = self.graph_index[nid].get("neighbors", {}).get(rel, [])
            out.update(nbrs)
        return out

    # ---------- 单跳 (反向) ----------
    def hop_once_reverse(self, ids, rel):
        """
        反向遍历: 遍历全图中每个 node_id，
        若 node_id.neighbors[rel] 和 ids 有交集，
        则 node_id 是 ids 的“反向邻居”。
        """
        out = set()
        ids_str = set(map(str, ids))
        for node_id, info in self.graph_index.items():
            nbrs = info.get("neighbors", {})
            if not isinstance(nbrs, dict):
                continue
            targets = nbrs.get(rel, [])
            if set(map(str, targets)) & ids_str:
                out.add(node_id)
        return out

    # ---------- 多跳 (k) ----------
    def hop_k(self, ids, rel, k=1, reverse=False):
        """
        如果 reverse=True，则调用 hop_once_reverse; 否则 hop_once 正向。
        当某个节点在指定方向上没有邻居时，返回空集合，
        而不是把原节点自身回传，避免产生自环假象。
        """
        cur = set(map(str, ids))
        for _ in range(k):
            if not cur:
                break
            if reverse:
                nxt = self.hop_once_reverse(cur, rel)
            else:
                nxt = self.hop_once(cur, rel)
            if not nxt:
                cur = set()
                break
            cur = nxt
        return cur

    # ---------- Node feature ----------
    def get_feature(self, node_id: str, feat: str):
        return self.graph_index.get(str(node_id), {}).get("features", {}).get(feat)

    # ---------- list helpers (SAFE VERSIONS) ----------
    def list_relations(self, node_id):
        """
        Safe version: return [] if node_id is not in the graph
        or neighbors is malformed.
        """
        info = self.graph_index.get(str(node_id))
        if not info:
            return []
        nbrs = info.get("neighbors", {})
        return sorted(nbrs.keys()) if isinstance(nbrs, dict) else []

    def list_relations_with_counts(self, node_id: str) -> Dict[str, int]:
        """Return mapping of ``relation -> neighbor count`` for ``node_id``.

        Missing nodes or malformed neighbor structures yield an empty dict, and
        any ``None`` neighbor lists are treated as empty. The helper tolerates a
        few basic container types (list/tuple/set) and integer counts.
        """
        info = self.graph_index.get(str(node_id)) or {}
        nbrs = info.get("neighbors", {})
        if not isinstance(nbrs, dict):
            return {}

        def _count(v):
            if v is None:
                return 0
            if isinstance(v, (list, tuple, set)):
                return len(v)
            if isinstance(v, int):
                return v
            return 0

        return {r: _count(v) for r, v in nbrs.items()}

    def list_features(self, node_id):
        """
        Safe version: return [] if node_id is not in the graph.
        """
        info = self.graph_index.get(str(node_id))
        if not info:
            return []
        feats = info.get("features", {})
        keys = list(feats.keys()) if isinstance(feats, dict) else []
        keys.sort()
        return keys

    # ---------- 配置注入（可在 GraphAgent 读完 graph_config 后再喂一次） ----------
    def set_type_vocabulary(self, vocab: Optional[Set[str]]):
        vocab = list(vocab or [])
        self.type_vocabulary = set(vocab) or None
        self._type_vocab_norm = {
            self._normalize_type_key(x): x for x in vocab
        } or None

    def set_reverse_map(self, reverse_map: Optional[Dict[str, Tuple[str, str]]]):
        self.reverse_map = dict(reverse_map or {})

    def set_id_prefix_fallback(self, enabled: bool):
        self._allow_id_prefix_fallback = bool(enabled)

    # ---------- 公共API：获取/注入节点类型 ----------
    def ensure_node_type(self, node_id: str) -> str:
        """返回该节点的 canonical node_type；必要时就地注入到 features.node_type。"""
        nid = str(node_id)
        info = self.graph_index.get(nid, {})
        feats = info.setdefault("features", {})

        # 1) 已有字段直接规范化
        t = feats.get("node_type") or feats.get("type")
        t = self._norm_type(t)
        if t:
            feats["node_type"] = self._snap_to_vocab(t)
            return feats["node_type"]

        # 2) 用顶层分组键线索
        g = self._group_type_of.get(nid, "")
        if g:
            t = self._snap_to_vocab(g)
            feats["node_type"] = t
            return t

        # 3) 基于“出边关系” + reverse_map 推断（nid 是 src）
        t = self._infer_type_from_outgoing_relations(nid)
        if t:
            feats["node_type"] = self._snap_to_vocab(t)
            return feats["node_type"]

        # 4) （可选）用 ID 前缀兜底 —— 默认关闭；开启后也会做词表对齐
        if self._allow_id_prefix_fallback and "-" in nid:
            t = self._snap_to_vocab(self._normalize_type_key(nid.split("-", 1)[0]))
            feats["node_type"] = t
            return t

        # 5) 仍未知：保持为空字符串
        feats["node_type"] = ""
        return ""

    def get_type(self, node_id: str) -> str:
        """只读获取，必要时触发注入。"""
        return self.ensure_node_type(node_id)

    def autofill_node_types(self):
        """对全图做一次尽力注入（线性时间）。"""
        for nid in list(self.graph_index.keys()):
            self.ensure_node_type(nid)

    # ---------- 内部：类型规范化/对齐/推断 ----------
    def _normalize_type_key(self, k: str) -> str:
        """纯规则化：小写、去常见复数/后缀，不含任何数据集特例。"""
        if not isinstance(k, str):
            k = "" if k is None else str(k)
        s = k.strip().lower()
        # 去常见容器后缀
        for suf in ("_nodes", "_node", " nodes", " node"):
            if s.endswith(suf):
                s = s[: -len(suf)]
        # 粗暴去复数
        if len(s) > 1 and s.endswith("s"):
            s = s[:-1]
        return s

    def _norm_type(self, t) -> str:
        if t is None:
            return ""
        return self._normalize_type_key(str(t))

    def _snap_to_vocab(self, t_norm: str) -> str:
        """把规范化后的类型对齐到词表（若提供）；否则返回规范化值本身。"""
        if not t_norm:
            return ""
        if not self._type_vocab_norm:
            return t_norm
        return self._type_vocab_norm.get(
            self._normalize_type_key(t_norm), t_norm
        )

    def _infer_type_from_outgoing_relations(self, nid: str) -> str:
        """基于出边 relation 与 reverse_map 的 (src_type, dst_type) 推断 nid 的类型。"""
        info = self.graph_index.get(nid, {})
        neigh = info.get("neighbors", {}) or {}
        if not self.reverse_map:
            return ""
        candidates = []
        for rel in neigh.keys():
            pair = self.reverse_map.get(rel)
            if not pair:
                continue
            src_t, _ = pair
            candidates.append(self._norm_type(src_t))
        if not candidates:
            return ""
        # 众数作为类型（稳健、通用）
        from collections import Counter
        winner = Counter([c for c in candidates if c]).most_common(1)[0][0]
        return winner

