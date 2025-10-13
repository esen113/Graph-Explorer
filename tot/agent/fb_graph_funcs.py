# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import re
from typing import Dict, List, Set, Optional, Union

import pyodbc

try:
    import requests
except Exception:  # pragma: no cover - optional dependency
    requests = None  # HTTP 备选，不强依赖

NS = "http://rdf.freebase.com/ns/"
PREFIX = "PREFIX fb: <http://rdf.freebase.com/ns/>\n"


def _strip_ns(x: str) -> str:
    x = str(x)
    return x.replace(NS, "") if x.startswith(NS) else x


def _read_tsv_any(path_candidates: List[str]) -> List[List[str]]:
    for p in path_candidates:
        if p and os.path.isfile(p):
            rows: List[List[str]] = []
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    # 先按制表符切分；没有制表符时回退到多空白
                    parts = line.split("\t") if "\t" in line else re.split(r"\s+", line)
                    rows.append(parts)
            return rows
    return []


class _NodeIndexProxy:
    """让 FBGraphFuncs.graph_index 看起来像 dict：支持 .get / in / [key]"""

    def __init__(self, parent: "FBGraphFuncs"):
        self.parent = parent

    def get(self, node_id: str, default=None):
        data = self.parent._get_node_data(node_id)
        return data if data is not None else default

    def __contains__(self, node_id: object) -> bool:
        node_id = str(node_id)
        q = PREFIX + f"SELECT * WHERE {{ fb:{node_id} ?p ?o }} LIMIT 1"
        try:
            rows = self.parent._sparql_rows(q)
            return bool(rows)
        except Exception:
            return False

    def __getitem__(self, node_id: str):
        data = self.parent._get_node_data(node_id)
        if data is None:
            raise KeyError(node_id)
        return data


class FBGraphFuncs:
    """Freebase (Virtuoso) 图函数实现，与 tot/agent/graph_funcs.py API 对齐。"""

    def __init__(
        self,
        *,
        odbc_dsn: Optional[str] = None,
        odbc_host: Optional[str] = None,
        odbc_port: Optional[int] = None,
        odbc_user: str | None = None,
        odbc_pwd: str | None = None,
        sparql_url: Optional[str] = None,
        ontology_dir: str = "tot/ontology",
    ) -> None:
        # 1) 读环境或参数
        odbc_dsn = odbc_dsn or os.getenv("FREEBASE_ODBC_DSN")
        odbc_host = odbc_host or os.getenv("FREEBASE_SQL_HOST", "localhost")
        odbc_port = int(odbc_port or os.getenv("FREEBASE_SQL_PORT", "1111"))
        odbc_user = (odbc_user or os.getenv("FREEBASE_DBA_USER") or "dba")
        odbc_pwd = (odbc_pwd or os.getenv("FREEBASE_DBA_PASSWORD") or "dba")
        self.sparql_url = sparql_url or os.getenv("FREEBASE_SPARQL_URL")

        # 2) 连接 ODBC（单例化）
        if not hasattr(FBGraphFuncs, "_ODBC"):
            if odbc_dsn:
                conn = pyodbc.connect(
                    f"DSN={odbc_dsn};UID={odbc_user};PWD={odbc_pwd};CHARSET=UTF-8",
                    autocommit=True,
                )
            else:
                conn = pyodbc.connect(
                    f"DRIVER=Virtuoso;HOST={odbc_host}:{odbc_port};UID={odbc_user};PWD={odbc_pwd};CHARSET=UTF-8",
                    autocommit=True,
                )
            conn.setdecoding(pyodbc.SQL_CHAR, encoding="utf8")
            conn.setdecoding(pyodbc.SQL_WCHAR, encoding="utf8")
            conn.setencoding(encoding="utf8")
            FBGraphFuncs._ODBC = conn
        self._conn = FBGraphFuncs._ODBC
        self._cur = self._conn.cursor()

        # 3) 读本体/映射（可选）
        roles_rows = _read_tsv_any(
            [
                os.path.join(ontology_dir, "fb_roles.tsv"),
                os.path.join(ontology_dir, "fb_roles.txt"),
                os.path.join(ontology_dir, "fb_roles"),
            ]
        )
        self.roles: Set[str] = set()
        for cols in roles_rows:
            if len(cols) >= 2:
                self.roles.add(cols[1])

        rev_rows = _read_tsv_any(
            [
                os.path.join(ontology_dir, "reverse_properties.tsv"),
                os.path.join(ontology_dir, "reverse_properties.txt"),
                os.path.join(ontology_dir, "reverse_properties"),
            ]
        )
        self.reverse_map: Dict[str, Union[str, tuple, list]] = {}
        for cols in rev_rows:
            if len(cols) >= 2:
                a, b = cols[0].strip(), cols[1].strip()
                if a and b:
                    self.reverse_map[a] = b
                    self.reverse_map[b] = a

        # 4) 缓存与接口
        self._node_cache: Dict[str, Dict[str, Dict[str, List[str]] | Dict[str, str]]] = {}
        self.graph_index = _NodeIndexProxy(self)

        # 5) 关系全集
        self.rel_types: List[str] = []

        # 6) 兼容 GraphAgent 的可选 API
        self._type_vocab: Set[str] = set()

    # ---------- 兼容方法 ----------
    def _normalize_type_key(self, k: str) -> str:
        if not isinstance(k, str):
            k = "" if k is None else str(k)
        s = k.strip().lower()
        for suf in ("_nodes", "_node", " nodes", " node"):
            if s.endswith(suf):
                s = s[: -len(suf)]
        if len(s) > 1 and s.endswith("s"):
            s = s[:-1]
        return s

    def set_type_vocabulary(self, vocab: Optional[Set[str]]) -> None:
        self._type_vocab = set(vocab or [])

    def set_reverse_map(self, reverse_map: Optional[Dict[str, Union[str, tuple, list]]]) -> None:
        self.reverse_map = dict(reverse_map or {})

    def set_id_prefix_fallback(self, enabled: bool) -> None:  # pragma: no cover - interface only
        pass

    def ensure_node_type(self, node_id: str) -> str:
        info = self._get_node_data(node_id) or {}
        feats = info.get("features") or {}
        node_type = feats.get("node_type")
        if node_type:
            return node_type
        types = self.get_type(node_id)
        if types:
            node_type = types[0]
            feats["node_type"] = node_type
        else:
            node_type = ""
        return node_type

    def get_type(self, node_id: str) -> List[str]:
        q = PREFIX + f"SELECT DISTINCT ?t WHERE {{ fb:{node_id} fb:type.object.type ?t }}"
        rows = self._sparql_rows(q)
        return [_strip_ns(r[0]) for r in rows] if rows else []

    def autofill_node_types(self) -> None:
        for nid in list(self._node_cache.keys()):
            self.ensure_node_type(nid)

    # ---------- 通用 SPARQL 执行 ----------
    def _sparql_rows(self, query: str):  # noqa: D401 - internal helper
        try:
            self._cur.execute("SPARQL " + query)
            return self._cur.fetchall()
        except Exception:
            if not self.sparql_url or not requests:
                raise
            headers = {"Accept": "application/sparql-results+json"}
            response = requests.get(
                self.sparql_url,
                params={"query": query},
                headers=headers,
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()
            rows = []
            varnames = data.get("head", {}).get("vars", [])
            for b in data.get("results", {}).get("bindings", []):
                rows.append(tuple(b[v]["value"] for v in varnames))
            return rows

    # ---------- 节点全量三元组 ----------
    def _get_node_data(self, node_id: str) -> Optional[Dict[str, Dict]]:
        nid = str(node_id)
        if nid in self._node_cache:
            return self._node_cache[nid]

        limit = int(os.getenv("FB_MAX_TRIPLES_PER_NODE", "4000"))
        q = PREFIX + f"SELECT ?p ?o WHERE {{ fb:{nid} ?p ?o }} LIMIT {limit}"
        try:
            rows = self._sparql_rows(q)
        except Exception:
            rows = []

        neighbors: Dict[str, List[str]] = {}
        features: Dict[str, str] = {}

        for p, o in rows:
            rel = _strip_ns(p)
            if rel == "type.object.type":
                continue

            o_str = str(o)
            if o_str.startswith(NS):
                oid = _strip_ns(o_str)
                neighbors.setdefault(rel, []).append(oid)
            else:
                val = o_str
                if val.endswith("@en"):
                    val = val[:-3]
                val = re.sub(r"(-|\+)0\d:00$", "", val)
                features[rel] = val

        if "type.object.name" in features and "name" not in features:
            features["name"] = features["type.object.name"]

        seen = set(neighbors.keys())
        if seen:
            self.rel_types = sorted(set(self.rel_types + list(seen)))

        info = {"neighbors": neighbors, "features": features}
        self._node_cache[nid] = info
        return info

    # ---------- 对外 API ----------
    def list_relations(self, node_id: str) -> List[str]:
        info = self._get_node_data(node_id)
        return sorted((info or {}).get("neighbors", {}).keys())

    def list_relations_with_counts(self, node_id: str) -> Dict[str, int]:
        info = self._get_node_data(node_id) or {}
        nbrs = info.get("neighbors", {})
        return {r: len(v or []) for r, v in nbrs.items()}

    def list_features(self, node_id: str) -> List[str]:
        info = self._get_node_data(node_id) or {}
        feats = info.get("features", {})
        return sorted(list(feats.keys()))

    def get_feature(self, node_id: str, feat: str):
        info = self._get_node_data(node_id) or {}
        return (info.get("features") or {}).get(feat)

    def hop_k(self, ids: List[str], rel: str, k: int = 1, reverse: bool = False) -> Set[str]:
        cur: Set[str] = set(map(str, ids))
        rel = str(rel)
        for _ in range(int(k)):
            if not cur:
                break
            vals = " ".join(f"fb:{nid}" for nid in cur)
            if reverse:
                query = PREFIX + f"SELECT DISTINCT ?src WHERE {{ ?src fb:{rel} ?o . VALUES ?o {{ {vals} }} }}"
                var = 0
            else:
                query = PREFIX + f"SELECT DISTINCT ?tgt WHERE {{ VALUES ?s {{ {vals} }} . ?s fb:{rel} ?tgt }}"
                var = 0
            try:
                rows = self._sparql_rows(query)
            except Exception:
                rows = []

            nxt = {_strip_ns(r[var]) for r in rows}

            if rel in self.roles and nxt:
                expanded: Set[str] = set()
                for mid in nxt:
                    data = self._get_node_data(mid) or {}
                    nbrs = (data.get("neighbors") or {})
                    for rname, lst in nbrs.items():
                        if rname == rel:
                            continue
                        expanded.update(lst or [])
                nxt = expanded

            cur = nxt
        return cur


__all__ = ["FBGraphFuncs"]
