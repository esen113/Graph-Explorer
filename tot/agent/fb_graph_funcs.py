# -*- coding: utf-8 -*-
"""
tot/agent/fb_graph_funcs.py

Freebase 图函数（Virtuoso/HTTP SPARQL），对齐“最小原语”执行接口：
  - retrieve(mid) -> Set[str]
  - follow(subjects, predicate, direction="fwd"|"rev") -> Set[str] 或 record list
  - filter(items, attr, op, value)               # 包含 overlap 语义：attr="overlap", value=(from_prop,to_prop,L,R)
  - order_by(items, attr, direction="ASC"|"DESC")
  - topk(items, k)
  - union(a, b) / intersect(a, b) / diff(a, b)
  - node_feature(items, attr, scope="to"|"mid"|"src")

保留并复用你原有的内部实现：
  - _sparql_rows / _get_node_data（节点全量三元组缓存）
  - hop_k / filter_value / filter_interval_overlap / sort_topk / set_union / set_intersect / set_diff
  - project_node / project_property（若上层需要“人类可读答案”或属性值）

依赖（其一即可）：
  * ODBC: FREEBASE_ODBC_DSN 或 FREEBASE_SQL_HOST/FREEBASE_SQL_PORT/FREEBASE_DBA_USER/FREEBASE_DBA_PASSWORD
  * HTTP: FREEBASE_SPARQL_URL（需要安装 requests）
并确保本体文件可用：
  - ontology/fb_roles.tsv（角色边清单）
  - ontology/reverse_properties.tsv（反向谓词映射）
"""
from __future__ import annotations
import os
import re
from collections import defaultdict
from typing import Dict, List, Set, Optional, Union, Iterable, Tuple, Any
from datetime import datetime

import pyodbc
try:
    from requests import Timeout as _HTTPTimeout  # type: ignore
except Exception:  # 可选依赖
    _HTTPTimeout = Exception  # type: ignore

try:
    import requests
    _REQUESTS_CONN_ERROR = requests.ConnectionError
except Exception:  # 可选依赖
    requests = None
    _REQUESTS_CONN_ERROR = Exception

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


# ------------------ 比较/解析辅助 ------------------

_NUM_RE = re.compile(r"^-?\d+(\.\d+)?$")
_ISO_FMTS = [
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
    "%Y-%m",
    "%Y",
]


def _as_number(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    s = str(s).strip().rstrip("%")
    if _NUM_RE.match(s):
        try:
            return float(s)
        except Exception:
            return None
    return None


def _as_datetime(s: Optional[str]) -> Optional[datetime]:
    if s is None:
        return None
    s = str(s).strip()
    s = re.sub(r"(Z|[-+]\d\d:\d\d)$", "", s)
    for fmt in _ISO_FMTS:
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    # 兼容 2011-01-01T00:00:00.000
    try:
        s2 = s.split(".")[0]
        return datetime.fromisoformat(s2)
    except Exception:
        return None


def _cmp_key_for_value(v: Optional[str]) -> Tuple[int, Any]:
    if v is None:
        return (3, None)
    dt = _as_datetime(v)
    if dt is not None:
        return (0, dt)
    num = _as_number(v)
    if num is not None:
        return (1, num)
    return (2, str(v))


def _op_compare(lhs, op: str, rhs: str) -> bool:
    """支持 == != < <= > >= contains icontains regex 的通用比较。"""
    op = op.lower().strip()
    # 多值：任一值满足即真
    if isinstance(lhs, (list, tuple, set)):
        for x in lhs:
            if _op_compare(x, op, rhs):
                return True
        return False

    if op in ("contains", "icontains", "regex"):
        s = "" if lhs is None else str(lhs)
        if op == "contains":
            return str(rhs) in s
        if op == "icontains":
            try:
                return str(rhs).lower() in s.lower()
            except Exception:
                return False
        try:
            return re.search(rhs, s) is not None
        except re.error:
            return False

    lk = _cmp_key_for_value(lhs)
    rk = _cmp_key_for_value(rhs)

    if op == "==":
        return str(lhs) == str(rhs)
    if op == "!=":
        return str(lhs) != str(rhs)

    if lk[1] is None or rk[1] is None:
        lsv, rsv = ("" if lhs is None else str(lhs)), str(rhs)
        if op == "<":  return lsv <  rsv
        if op == "<=": return lsv <= rsv
        if op == ">":  return lsv >  rsv
        if op == ">=": return lsv >= rsv
        return False

    if op == "<":  return lk <  rk
    if op == "<=": return lk <= rk
    if op == ">":  return lk >  rk
    if op == ">=": return lk >= rk
    return False


def _get_from_record_or_node(
    g: "FBGraphFuncs", item: Union[str, Dict[str, Any]], predicate: str
):
    """
    从记录或节点上取某个字面量属性：
    - 记录：优先 mid_features[predicate]，其次 to_features[predicate]（必要时懒加载）。
    - 节点：读取该节点 features[predicate]。
    """
    pred_clean = str(predicate or "").strip()
    if pred_clean in ("id", "mid", "node_id"):
        if isinstance(item, dict):
            if "to" in item and item["to"] is not None:
                return str(item["to"])
            if "src" in item and item["src"] is not None:
                return str(item["src"])
            if "id" in item and item["id"] is not None:
                return str(item["id"])
            return None
        if item is None:
            return None
        return str(item)
    if isinstance(item, dict):
        if predicate in ("edge", "pred"):
            val = item.get(predicate)
            return None if val is None else str(val)
        mf = (item.get("mid_features") or {})
        if predicate in mf:
            return mf.get(predicate)
        tf = item.get("to_features")
        if tf is None and "to" in item:
            data = g._get_node_data(str(item["to"])) or {}
            tf = data.get("features") or {}
            item["to_features"] = tf
        if predicate in (tf or {}):
            return tf.get(predicate)
        # 懒加载：目标字段不在缓存时按需取值
        if "to" in item:
            g._ensure_feature(str(item["to"]), predicate)
            data = g._get_node_data(str(item["to"])) or {}
            tf2 = (data.get("features") or {})
            if predicate == "name" and "name" not in tf2:
                g._ensure_feature(str(item["to"]), "name")
                tf2 = (g._get_node_data(str(item["to"])) or {}).get("features", {}) or {}
            return tf2.get(predicate)
        if "src" in item:
            df = g._get_node_data(str(item["src"])) or {}
            if predicate not in (df.get("features") or {}):
                g._ensure_feature(str(item["src"]), predicate)
                df = g._get_node_data(str(item["src"])) or {}
            return (df.get("features") or {}).get(predicate)
        return None
    else:
        data = g._get_node_data(str(item)) or {}
        feats = (data.get("features") or {})
        if predicate not in feats:
            g._ensure_feature(str(item), predicate)
            feats = (g._get_node_data(str(item)) or {}).get("features", {}) or {}
        return feats.get(predicate)


# ------------------ 主类 ------------------

class FBGraphFuncs:
    """Freebase (Virtuoso) 图函数，与 Planner 的最小原语对齐。"""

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
        self._odbc_timeout_s = int(os.getenv("FREEBASE_ODBC_TIMEOUT", "10"))
        self._http_timeout = int(os.getenv("FREEBASE_HTTP_TIMEOUT", "12"))
        self._http_max_retry = int(os.getenv("FREEBASE_HTTP_MAX_RETRY", "1"))
        self._node_triple_limit = int(os.getenv("FB_MAX_TRIPLES_PER_NODE", "800"))
        self._hop_limit = int(os.getenv("FB_HOP_PER_STEP_LIMIT", "500"))
        self._role_penetration = bool(int(os.getenv("FB_ROLE_PENETRATION", "0")))
        self._role_penetration_max = int(os.getenv("FB_ROLE_PENETRATION_MAX", "100"))
        self._list_pred_limit = int(os.getenv("FB_LIST_PRED_LIMIT", "2000"))
        # Filter 空结果的“救命 fallback”（== -> icontains），默认开启；SFT rollout 会显式关闭。
        self.enable_filter_icontains_fallback = (os.getenv("TOT_FILTER_ICONTAINS_FALLBACK", "1") or "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

        odbc_dsn = odbc_dsn or os.getenv("FREEBASE_ODBC_DSN")
        odbc_host = odbc_host or os.getenv("FREEBASE_SQL_HOST", "localhost")
        odbc_port = int(odbc_port or os.getenv("FREEBASE_SQL_PORT", "1111"))
        odbc_user = (odbc_user or os.getenv("FREEBASE_DBA_USER") or "dba")
        odbc_pwd = (odbc_pwd or os.getenv("FREEBASE_DBA_PASSWORD") or "dba")

        # 2) 连接 ODBC（单例）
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
        try:
            self._cur.timeout = self._odbc_timeout_s
        except Exception:
            pass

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
        self._node_cache: Dict[str, Dict[str, Dict[str, List[str]] | Dict[str, Any]]] = {}
        self.graph_index = _NodeIndexProxy(self)
        self._label_to_mid: Dict[str, Set[str]] = defaultdict(set)
        self._mid_to_label: Dict[str, str] = {}

        # 5) 关系全集
        self.rel_types: List[str] = []

        # 6) 可选：类型对齐词表
        self._type_vocab: Set[str] = set()

        # 2) HTTP 会话（可选，存在 URL 且安装 requests 时启用）
        self.sparql_url = sparql_url or os.getenv("FREEBASE_SPARQL_URL")
        self._http = None
        if requests and self.sparql_url:
            sess = requests.Session()
            sess.headers.update({"Accept": "application/sparql-results+json"})
            self._http = sess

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

    def set_id_prefix_fallback(self, enabled: bool) -> None:  # 接口占位
        pass

    # ---------- 标签缓存 ----------
    def _normalize_label_value(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            s = value.strip()
            if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
                s = s[1:-1]
            return s
        if isinstance(value, (list, tuple, set)):
            for item in value:
                cand = self._normalize_label_value(item)
                if cand:
                    return cand
            return ""
        if isinstance(value, dict):
            for key in ("value", "name", "text", "label"):
                if key in value:
                    cand = self._normalize_label_value(value[key])
                    if cand:
                        return cand
            return ""
        return str(value).strip()

    def _remember_label(self, mid: str, label: Any) -> None:
        mid_clean = str(mid or "").strip()
        if mid_clean.startswith("ns:"):
            mid_clean = mid_clean[3:]
        if not mid_clean or not mid_clean.startswith(("m.", "g.")):
            return
        label_norm = self._normalize_label_value(label)
        if not label_norm:
            return
        prev = self._mid_to_label.get(mid_clean)
        if prev and prev.lower() != label_norm.lower():
            bucket = self._label_to_mid.get(prev.lower())
            if bucket:
                bucket.discard(mid_clean)
        self._mid_to_label[mid_clean] = label_norm
        self._label_to_mid[label_norm.lower()].add(mid_clean)

    def _lookup_mid_by_label(self, label: Any) -> Optional[str]:
        lab = self._normalize_label_value(label)
        if not lab:
            return None
        mids = self._label_to_mid.get(lab.lower())
        if not mids:
            return None
        for mid in mids:
            if mid:
                return mid
        return None

    def _canonical_filter_value(self, predicate: str, value: Any) -> str:
        raw = value
        if not isinstance(raw, str):
            raw = str(raw)
        cand = raw.strip()
        if cand.startswith("ns:"):
            cand = cand[3:]
        if cand.startswith(("m.", "g.")):
            return cand
        # Only canonicalise labels -> mids for id-like predicates.
        # For literal predicates like name/alias/date/number, this mapping can
        # incorrectly turn a string match into a mid and break filtering.
        if str(predicate).strip() in {"id", "mid", "node_id"}:
            mid = self._lookup_mid_by_label(cand)
            if mid:
                return mid
        return cand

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

    # ---------- 通用 SPARQL ----------
    def _sparql_rows(self, query: str):
        try:
            self._cur.execute("SPARQL " + query)
            return self._cur.fetchall()
        except Exception as _odbc_exc:
            # ODBC 失败才走 HTTP fallback
            if not self._http or not self.sparql_url:
                raise
            attempts = 1 + (1 if self._http_max_retry > 0 else 0)
            last_exc = None
            for i in range(attempts):
                try:
                    resp = self._http.get(
                        self.sparql_url,
                        params={"query": query},
                        timeout=self._http_timeout,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    rows = []
                    varnames = data.get("head", {}).get("vars", [])
                    for b in data.get("results", {}).get("bindings", []):
                        rows.append(tuple(b[v]["value"] for v in varnames))
                    return rows
                except (_REQUESTS_CONN_ERROR, _HTTPTimeout) as e:
                    last_exc = e
                    if i + 1 >= attempts:
                        raise
                    continue
                except Exception:
                    raise
            if last_exc:
                raise last_exc
            raise

    # ---------- 节点全量三元组 ----------
    def _get_node_data(self, node_id: str) -> Optional[Dict[str, Dict]]:
        nid = str(node_id)
        if nid in self._node_cache:
            return self._node_cache[nid]

        limit = self._node_triple_limit
        q = PREFIX + f"SELECT ?p ?o WHERE {{ fb:{nid} ?p ?o }} LIMIT {limit}"
        try:
            rows = self._sparql_rows(q)
        except Exception:
            rows = []

        neighbors: Dict[str, List[str]] = {}
        # 字面量多值容器：pred -> List[str]
        features: Dict[str, List[str]] = {}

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
                lang = None
                if "@" in val:
                    m = re.search(r"@([A-Za-z\-]+)$", val)
                    if m:
                        lang = m.group(1)
                        val = val[: -(len(lang) + 1)]
                val = re.sub(r"(-|\+)\d\d:\d\d$", "", val)
                features.setdefault(rel, []).append(val)
                if lang:
                    # 多值场景下语言标保留第一条（如需更细可改 list）
                    k = f"{rel}_lang"
                    if k not in features:
                        features[k] = [lang]

        if "type.object.name" in features and "name" not in features:
            features["name"] = features["type.object.name"][:1]

        seen = set(neighbors.keys())
        if seen:
            self.rel_types = sorted(set(self.rel_types + list(seen)))

        if "name" in features:
            self._remember_label(nid, features["name"])
        elif "type.object.name" in features:
            self._remember_label(nid, features["type.object.name"])

        info = {"neighbors": neighbors, "features": features}
        self._node_cache[nid] = info
        return info

    # ---------- 按需取值：仅取指定字面量谓词 ----------
    def _ensure_feature(self, node_id: str, pred: str) -> None:
        """
        若缓存里没有指定字面量谓词的值，则发一条轻量查询补齐：
          SELECT ?o WHERE { fb:<mid> fb:<pred> ?o . FILTER(isLiteral(?o)) } LIMIT {limit}
        多值写入（去重保序）；name 同步为首个。
        """
        nid = str(node_id)
        info = self._node_cache.get(nid)
        if info is None:
            info = self._get_node_data(nid) or {"neighbors": {}, "features": {}}
        feats: Dict[str, List[str]] = info.setdefault("features", {})  # type: ignore[assignment]
        actual_pred = "type.object.name" if pred == "name" else pred
        if actual_pred in feats:
            if pred == "name" and "name" not in feats:
                feats["name"] = feats.get(actual_pred, [])[:1]
            return
        limit = int(os.getenv("FB_FEATURE_VALUE_LIMIT", "200"))
        q = PREFIX + f"SELECT ?o WHERE {{ fb:{nid} fb:{actual_pred} ?o . FILTER(isLiteral(?o)) }} LIMIT {limit}"
        try:
            rows = self._sparql_rows(q) or []
        except Exception:
            rows = []
        vals = []
        for r in rows:
            v = re.sub(r"(-|\+)\d\d:\d\d$", "", str(r[0]))
            vals.append(v)
        if vals:
            feats[actual_pred] = list(dict.fromkeys(vals))  # 去重保序
            if actual_pred == "type.object.name" and "name" not in feats:
                feats["name"] = feats[actual_pred][:1]
        if actual_pred in {"name", "type.object.name"} and feats.get(actual_pred):
            self._remember_label(nid, feats[actual_pred])
        self._node_cache[nid] = info

    # ---------- 已有 API ----------
    def list_relations(self, node_id: str) -> List[str]:
        mid = str(node_id)
        q = (
            PREFIX
            + f"SELECT DISTINCT ?p WHERE {{ fb:{mid} ?p ?o . FILTER(isIRI(?o)) }} "
            + f"LIMIT {self._list_pred_limit}"
        )
        try:
            rows = self._sparql_rows(q) or []
        except Exception:
            rows = []
        return sorted(_strip_ns(r[0]) for r in rows)

    def list_relations_with_counts(self, node_id: str) -> Dict[str, int]:
        """
        Return mapping ``relation -> degree`` for a node.

        IMPORTANT: Do NOT rely on `_get_node_data()` sampling for completeness.
        This method is used to render the "Candidates: relations=[...]" prompt view,
        which drives offline evidence checks (hop_rel_not_visible).

        For Freebase we treat relations as *bidirectional* visibility:
        - outgoing: fb:<mid>  ?p ?x
        - incoming: ?x        ?p fb:<mid>
        Both sides are needed so ReverseHop relations become visible in prompt.
        """

        mid = str(node_id or "").strip()
        if mid.startswith("ns:"):
            mid = mid[3:]
        if mid.startswith(NS):
            mid = _strip_ns(mid)
        if not mid:
            return {}

        cache = getattr(self, "_rel_counts_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            setattr(self, "_rel_counts_cache", cache)
        cached = cache.get(mid)
        if isinstance(cached, dict):
            return cached

        limit = int(getattr(self, "_list_pred_limit", 2000) or 2000)

        def _parse_count(v: Any) -> int:
            if v is None:
                return 0
            if isinstance(v, bool):
                return int(v)
            if isinstance(v, int):
                return v
            try:
                return int(v)
            except Exception:
                pass
            s = str(v)
            # Virtuoso may return typed literals like "14"^^<...>
            s = s.split("^^", 1)[0].strip().strip('"')
            m = re.search(r"\d+", s)
            if not m:
                return 0
            try:
                return int(m.group(0))
            except Exception:
                return 0

        counts: Dict[str, int] = {}
        query = (
            PREFIX
            + "SELECT ?p (COUNT(?x) AS ?c) WHERE { "
            + f"{{ fb:{mid} ?p ?x . FILTER(isIRI(?x)) }} "
            + "UNION "
            + f"{{ ?x ?p fb:{mid} . FILTER(isIRI(?x)) }} "
            + f"}} GROUP BY ?p LIMIT {limit}"
        )
        try:
            rows = self._sparql_rows(query) or []
        except Exception:
            rows = []
        for p, c in rows:
            rel = _strip_ns(p)
            if rel == "type.object.type":
                continue
            counts[rel] = _parse_count(c)

        # Fallback for engines that fail GROUP BY / COUNT:
        # keep visibility correct even if counts are approximate.
        if not counts:
            rels: Set[str] = set()
            try:
                rels.update(self.list_relations(mid))
            except Exception:
                pass
            try:
                q_in = (
                    PREFIX
                    + f"SELECT DISTINCT ?p WHERE {{ ?s ?p fb:{mid} . FILTER(isIRI(?s)) }} "
                    + f"LIMIT {limit}"
                )
                rows_in = self._sparql_rows(q_in) or []
                rels.update(_strip_ns(r[0]) for r in rows_in)
            except Exception:
                pass
            rels.discard("type.object.type")
            counts = {r: 1 for r in rels if r}

        cache[mid] = counts
        try:
            self.rel_types = sorted(set(getattr(self, "rel_types", []) + list(counts.keys())))
        except Exception:
            pass
        return counts

    def list_features(self, node_id: str) -> List[str]:
        mid = str(node_id)
        q = (
            PREFIX
            + f"SELECT DISTINCT ?p WHERE {{ fb:{mid} ?p ?o . FILTER(isLiteral(?o)) }} "
            + f"LIMIT {self._list_pred_limit}"
        )
        try:
            rows = self._sparql_rows(q) or []
        except Exception:
            rows = []
        return sorted(_strip_ns(r[0]) for r in rows)

    def get_feature(self, node_id: str, feat: str):
        nid = str(node_id)
        info = self._get_node_data(nid) or {}
        feats = (info.get("features") or {})
        if feat not in feats:
            self._ensure_feature(nid, feat)
            feats = (self._node_cache.get(nid, {}) or {}).get("features", {}) or {}
        return feats.get(feat)

    def hop_k(self, ids: List[str], rel: str, k: int = 1, reverse: bool = False) -> Set[str]:
        """兼容早期 API 的纯节点 hop（role 边在开关允许时“穿透”到非中介节点）。"""
        cur: Set[str] = set(map(str, ids))
        rel = str(rel)
        for _ in range(int(k)):
            if not cur:
                break
            vals = " ".join(f"fb:{nid}" for nid in cur)
            if reverse:
                query = (
                    PREFIX
                    + f"SELECT DISTINCT ?src WHERE {{ ?src fb:{rel} ?o . VALUES ?o {{ {vals} }} }} "
                    + f"LIMIT {self._hop_limit}"
                )
            else:
                query = (
                    PREFIX
                    + f"SELECT DISTINCT ?tgt WHERE {{ VALUES ?s {{ {vals} }} . ?s fb:{rel} ?tgt }} "
                    + f"LIMIT {self._hop_limit}"
                )
            try:
                rows = self._sparql_rows(query)
            except Exception:
                rows = []
            nxt = {_strip_ns(r[0]) for r in rows}

            # 角色边“穿透”受开关与上限控制（默认关闭）
            if self._role_penetration and rel in self.roles and nxt:
                expanded: Set[str] = set()
                for mid in nxt:
                    data = self._get_node_data(mid) or {}
                    nbrs = (data.get("neighbors") or {})
                    for rname, lst in nbrs.items():
                        if rname == rel:
                            continue
                        for x in (lst or []):
                            if len(expanded) >= self._role_penetration_max:
                                break
                            expanded.add(x)
                        if len(expanded) >= self._role_penetration_max:
                            break
                nxt = expanded
            cur = nxt
        return cur

    # ---------- 最小原语（执行） ----------

    # 1) RETRIEVE
    def retrieve(self, mid: str) -> Set[str]:
        return {str(mid)}

    # 2) HOP / FOLLOW
    def follow(
        self,
        subjects: Iterable[str],
        predicate: str,
        direction: str = "fwd",
        return_records: Optional[bool] = None,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        """
        沿边跳转：
          - 非 role 边：返回节点集合
          - role 边：返回记录列表（src, mid, to, mid_features, to_features）
        direction: "fwd" 前向；"rev" 反向
        """
        subj_set: Set[str] = set(map(str, subjects))
        if not subj_set:
            return [] if (return_records or (predicate in self.roles and return_records is not False)) else set()

        pred = str(predicate)
        direction = (direction or "fwd").lower()
        if direction == "rev":
            inv = self.reverse_map.get(pred)
            if isinstance(inv, str) and inv:
                direction = "fwd"
                pred = inv
        vals = " ".join(f"fb:{nid}" for nid in subj_set)

        # 首跳：拿到对端节点（可能是中介）
        if direction == "rev":
            query = PREFIX + f"SELECT DISTINCT ?src WHERE {{ ?src fb:{pred} ?o . VALUES ?o {{ {vals} }} }}"
        else:
            query = PREFIX + f"SELECT DISTINCT ?tgt WHERE {{ VALUES ?s {{ {vals} }} . ?s fb:{pred} ?tgt }}"
        try:
            rows = self._sparql_rows(query)
        except Exception:
            rows = []
        first_hop: Set[str] = {_strip_ns(r[0]) for r in rows}

        # 非 role 边：直接返回节点集合
        if (pred not in self.roles) and (return_records is not True):
            return set(first_hop)

        # role 边：展开记录（src-mid-to）
        recs: List[Dict[str, Any]] = []
        for s in subj_set:
            if direction == "rev":
                q2 = PREFIX + f"SELECT DISTINCT ?mid WHERE {{ ?mid fb:{pred} fb:{s} }}"
            else:
                q2 = PREFIX + f"SELECT DISTINCT ?mid WHERE {{ fb:{s} fb:{pred} ?mid }}"
            try:
                rows2 = self._sparql_rows(q2)
            except Exception:
                rows2 = []
            mids = [_strip_ns(r[0]) for r in rows2 if _strip_ns(r[0]) in first_hop]

            for mid in mids:
                data = self._get_node_data(mid) or {}
                mid_feats = data.get("features") or {}
                nbrs = data.get("neighbors") or {}
                for rname, lst in (nbrs.items() if nbrs else []):
                    if rname == pred:
                        continue
                    for to in (lst or []):
                        recs.append(
                            {
                                "src": s,
                                "mid": mid,
                                "to": to,
                                "pred": pred,
                                "edge": rname,
                                "mid_features": dict(mid_feats),
                                "to_features": None,
                            }
                        )
        return recs

    # 3) 类型/边存在过滤（保留）
    def filter_has_type(self, nodes: Iterable[str], type_id: str) -> Set[str]:
        cand = set(map(str, nodes))
        if not cand:
            return set()
        t = str(type_id)
        vals = " ".join(f"fb:{nid}" for nid in cand)
        q = (
            PREFIX
            + "SELECT DISTINCT ?s WHERE { "
            + f"VALUES ?s {{ {vals} }} "
            + f"?s fb:type.object.type fb:{t} "
            + "}"
        )
        try:
            rows = self._sparql_rows(q) or []
        except Exception:
            rows = []
        return {_strip_ns(r[0]) for r in rows}

    def filter_has_edge(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        predicate: str,
        obj_mid: str,
        reverse: bool = False,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        pred = str(predicate or "").strip()
        target = str(obj_mid or "").strip()
        if target.startswith("ns:"):
            target = target[3:]
        if target.startswith(NS):
            target = _strip_ns(target)

        if not pred or not target:
            return [] if (isinstance(items, list) and items and isinstance(items[0], dict)) else set()

        def _normalize_mid(x: Any) -> str:
            s = str(x or "").strip()
            if s.startswith("ns:"):
                s = s[3:]
            if s.startswith(NS):
                s = _strip_ns(s)
            return s

        # Record-list branch: filter by "to"/"mid" IDs.
        if isinstance(items, list) and items and isinstance(items[0], dict):
            ids: List[str] = []
            picked: List[Tuple[str, Dict[str, Any]]] = []
            for rec in items:
                nid = rec.get("to") if rec.get("to") is not None else rec.get("mid")
                nid_norm = _normalize_mid(nid)
                if nid_norm:
                    ids.append(nid_norm)
                    picked.append((nid_norm, rec))
            if not ids:
                return []
            keep_ids = self.filter_has_edge(ids, pred, target, reverse=reverse)
            keep_set = set(map(str, keep_ids)) if not isinstance(keep_ids, list) else set()
            return [rec for nid, rec in picked if nid in keep_set]

        cand = {_normalize_mid(x) for x in items}
        cand.discard("")
        if not cand:
            return set()

        vals = " ".join(f"fb:{nid}" for nid in cand)
        if reverse:
            # keep nid if fb:target fb:pred fb:nid
            q = (
                PREFIX
                + f"SELECT DISTINCT ?o WHERE {{ fb:{target} fb:{pred} ?o . VALUES ?o {{ {vals} }} }}"
            )
        else:
            # keep nid if fb:nid fb:pred fb:target
            q = (
                PREFIX
                + f"SELECT DISTINCT ?s WHERE {{ VALUES ?s {{ {vals} }} . ?s fb:{pred} fb:{target} }}"
            )
        try:
            rows = self._sparql_rows(q) or []
        except Exception:
            rows = []
        return {_strip_ns(r[0]) for r in rows if r and r[0]}

    # 4) 通用 FILTER（含 overlap）
    def filter(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        attr: str,
        op: str,
        value: Any,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        if attr == "overlap" and isinstance(value, (tuple, list)) and len(value) == 4:
            a, b, l, r = value
            return self.filter_interval_overlap(items, a, b, l, r)
        return self.filter_value(items, attr, op, value)

    def filter_value(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        predicate: str,
        op: str,
        value: str,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        pred = str(predicate)
        op_norm = str(op or "").strip()
        raw_value = value
        value = self._canonical_filter_value(pred, raw_value)

        def _should_fallback_contains() -> bool:
            if not getattr(self, "enable_filter_icontains_fallback", True):
                return False
            if op_norm != "==":
                return False
            if pred in {"id", "mid", "node_id"}:
                return False
            s = "" if raw_value is None else str(raw_value).strip()
            if not s:
                return False
            if s.startswith(("m.", "g.", "ns:m.", "ns:g.")):
                return False
            if _as_number(s) is not None:
                return False
            if _as_datetime(s) is not None:
                return False
            # Avoid extremely broad matches on tiny tokens.
            alnum = re.sub(r"[^0-9A-Za-z]+", "", s)
            return len(alnum) >= 3

        def _keep(lhs) -> bool:
            return _op_compare(lhs, op_norm, value)

        def _keep_fallback(lhs) -> bool:
            return _op_compare(lhs, "icontains", "" if raw_value is None else str(raw_value))

        if isinstance(items, list) and items and isinstance(items[0], dict):
            kept: List[Dict[str, Any]] = []
            for rec in items:
                lhs = _get_from_record_or_node(self, rec, pred)
                if _keep(lhs):
                    kept.append(rec)
            if kept or not _should_fallback_contains():
                return kept
            kept2: List[Dict[str, Any]] = []
            for rec in items:
                lhs = _get_from_record_or_node(self, rec, pred)
                if _keep_fallback(lhs):
                    kept2.append(rec)
            return kept2

        out: Set[str] = set()
        id_like_keys = {"id", "mid", "node_id"}
        for nid in set(map(str, items)):
            if pred in id_like_keys:
                lhs = nid.replace("ns:", "") if nid.startswith("ns:") else nid
            else:
                nid_norm = nid.replace("ns:", "") if nid.startswith("ns:") else nid
                lhs = _get_from_record_or_node(self, nid_norm, pred)
            if _keep(lhs):
                out.add(nid)
        if out or not _should_fallback_contains():
            return out
        out2: Set[str] = set()
        for nid in set(map(str, items)):
            if pred in id_like_keys:
                lhs = nid.replace("ns:", "") if nid.startswith("ns:") else nid
            else:
                nid_norm = nid.replace("ns:", "") if nid.startswith("ns:") else nid
                lhs = _get_from_record_or_node(self, nid_norm, pred)
            if _keep_fallback(lhs):
                out2.add(nid)
        return out2

    def filter_interval_overlap(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        start_pred: str,
        end_pred: str,
        q_start: str,
        q_end: str,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        ql = _as_datetime(q_start) or _as_datetime(q_start + "-01-01") or _as_datetime(q_start + "-01")
        qr = _as_datetime(q_end) or _as_datetime(q_end + "-12-31") or _as_datetime(q_end + "-12")

        def _scalar(x: Any) -> Optional[str]:
            if x is None:
                return None
            if isinstance(x, (list, tuple, set)):
                for it in x:
                    if it is None:
                        continue
                    s = str(it).strip()
                    if s:
                        return s
                return None
            s = str(x).strip()
            return s or None

        def _ok(lhs_start: Any, lhs_end: Any) -> bool:
            ls = _as_datetime(_scalar(lhs_start))
            le = _as_datetime(_scalar(lhs_end))
            cond1 = True if ls is None or qr is None else ls <= qr
            cond2 = True if le is None or ql is None else le >= ql
            return cond1 and cond2

        if isinstance(items, list) and items and isinstance(items[0], dict):
            kept: List[Dict[str, Any]] = []
            for rec in items:
                s = _get_from_record_or_node(self, rec, start_pred)
                e = _get_from_record_or_node(self, rec, end_pred)
                if _ok(s, e):
                    kept.append(rec)
            return kept

        out: Set[str] = set()
        for nid in set(map(str, items)):
            nid_norm = nid.replace("ns:", "") if nid.startswith("ns:") else nid
            s = _get_from_record_or_node(self, nid_norm, start_pred)
            e = _get_from_record_or_node(self, nid_norm, end_pred)
            if _ok(s, e):
                out.add(nid)
        return out

    # 5) 排序 + TopK
    def order_by(self, items: Union[Iterable[str], List[Dict[str, Any]]], attr: str, direction: str = "ASC"):
        reverse = str(direction).upper().startswith("D")

        def _key(it):
            v = _get_from_record_or_node(self, it, attr)
            # 多值：ASC 取最小，DESC 取最大
            if isinstance(v, (list, tuple, set)):
                keys = [_cmp_key_for_value(x) for x in v]
                return (max(keys) if reverse else min(keys)) if keys else (3, None)
            return _cmp_key_for_value(v)

        arr = list(items)
        arr.sort(key=_key, reverse=reverse)
        return arr

    def topk(self, items: Union[Iterable[str], List[Dict[str, Any]]], k: int):
        return list(items)[: max(0, int(k))]

    # 向后兼容：等价于 order_by + topk
    def sort_topk(self, items, attr: str, k: int, direction: str = "DESC"):
        return self.topk(self.order_by(items, attr, direction=direction), k)

    # 6) 集合运算
    def union(self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]):
        return self.set_union(a, b)

    def intersect(self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]):
        return self.set_intersect(a, b)

    def diff(self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]):
        return self.set_diff(a, b)

    def set_union(
        self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        if isinstance(a, list) and a and isinstance(a[0], dict):
            idx: Dict[str, Dict[str, Any]] = {}
            def _add(lst: List[Dict[str, Any]]):
                for rec in lst:
                    key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                    if key and key not in idx:
                        idx[key] = rec
            _add(a)
            if isinstance(b, list):
                _add(b)
            return list(idx.values())
        return set(set(map(str, a)) | set(map(str, b)))

    def set_intersect(
        self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        if isinstance(a, list) and a and isinstance(a[0], dict):
            bs: Set[str] = set()
            if isinstance(b, list):
                for rec in b:
                    key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                    if key:
                        bs.add(key)
            kept: List[Dict[str, Any]] = []
            for rec in a:
                key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                if key and key in bs:
                    kept.append(rec)
            return kept
        if isinstance(a, list):
            bs: Set[str] = set()
            if isinstance(b, list) and b:
                if isinstance(b[0], dict):
                    for rec in b:
                        key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                        if key:
                            bs.add(key)
                else:
                    bs = set(map(str, b))
            else:
                bs = set(map(str, b))
            return [x for x in a if str(x) in bs]
        return set(set(map(str, a)) & set(map(str, b)))

    def set_diff(
        self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        if isinstance(a, list) and a and isinstance(a[0], dict):
            remove: Set[str] = set()
            if isinstance(b, list):
                for rec in b:
                    key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                    if key:
                        remove.add(key)
            kept: List[Dict[str, Any]] = []
            for rec in a:
                key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                if key and key not in remove:
                    kept.append(rec)
            return kept
        if isinstance(a, list):
            remove: Set[str] = set()
            if isinstance(b, list) and b:
                if isinstance(b[0], dict):
                    for rec in b:
                        key = str(rec.get("to") or rec.get("mid") or rec.get("src") or "")
                        if key:
                            remove.add(key)
                else:
                    remove = set(map(str, b))
            else:
                remove = set(map(str, b))
            return [x for x in a if str(x) not in remove]
        return set(set(map(str, a)) - set(map(str, b)))

    # 7) Node Feature（与最小原语同名）
    def node_feature(self, items: Union[Iterable[str], List[Dict[str, Any]]], attr: str, scope: str = "to") -> List[str]:
        out: List[str] = []
        items = list(items)
        if not items:
            return out
        if isinstance(items[0], dict):
            for rec in items:
                if scope == "mid":
                    v = (rec.get("mid_features") or {}).get(attr)
                    if v is None and rec.get("mid"):
                        self._ensure_feature(str(rec["mid"]), attr)
                        mf = (self._get_node_data(str(rec["mid"])) or {}).get("features", {}) or {}
                        v = mf.get(attr)
                    out.append(v)
                elif scope == "src":
                    data = self._get_node_data(str(rec.get("src",""))) or {}
                    feats = (data.get("features") or {})
                    v = feats.get(attr)
                    if v is None and rec.get("src"):
                        self._ensure_feature(str(rec["src"]), attr)
                        feats = (self._get_node_data(str(rec["src"])) or {}).get("features", {}) or {}
                        v = feats.get(attr)
                    out.append(v)
                else:
                    tf = rec.get("to_features")
                    if tf is None and rec.get("to"):
                        data = self._get_node_data(str(rec["to"])) or {}
                        tf = data.get("features") or {}
                        rec["to_features"] = tf
                    v = (tf or {}).get(attr)
                    if v is None and rec.get("to"):
                        self._ensure_feature(str(rec["to"]), attr)
                        data2 = self._get_node_data(str(rec["to"])) or {}
                        v = (data2.get("features") or {}).get(attr)
                    out.append(v)
            # 展示用途：若值为列表，取第一项，剔除空
            norm = []
            for x in out:
                if isinstance(x, (list, tuple)):
                    if x: norm.append(x[0])
                elif x is not None:
                    norm.append(x)
            return norm
        else:
            for nid in items:
                data = self._get_node_data(str(nid)) or {}
                feats = (data.get("features") or {})
                val = feats.get(attr)
                if val is None:
                    self._ensure_feature(str(nid), attr)
                    feats = (self._get_node_data(str(nid)) or {}).get("features", {}) or {}
                    val = feats.get(attr)
                if isinstance(val, (list, tuple)):
                    if val:
                        out.append(val[0])
                elif val is not None:
                    out.append(val)
            return out

    # 8) 额外保留（可用于答案输出）
    def project_node(self, items: Union[Iterable[str], List[Dict[str, Any]]], which: str = "auto") -> List[str]:
        out: List[str] = []
        if isinstance(items, list) and items and isinstance(items[0], dict):
            for rec in items:
                pick = which if which in ("to","mid","src") else "to"
                node_id = rec.get(pick)
                if not node_id:
                    continue
                data = self._get_node_data(str(node_id)) or {}
                name = (data.get("features") or {}).get("name") or str(node_id)
                if isinstance(name, list):
                    name = (name[0] if name else "")
                out.append(name or str(node_id))
            return out
        for nid in set(map(str, items)):
            data = self._get_node_data(nid) or {}
            name = (data.get("features") or {}).get("name")
            if isinstance(name, list):
                name = (name[0] if name else "")
            out.append(name or nid)
        return out

    def project_property(self, items: Union[Iterable[str], List[Dict[str, Any]]], predicate: str, prefer: str = "auto") -> List[str]:
        pred = str(predicate)
        out: List[str] = []
        if isinstance(items, list) and items and isinstance(items[0], dict):
            for rec in items:
                if prefer in ("auto","mid"):
                    v = (rec.get("mid_features") or {}).get(pred)
                    if isinstance(v, list): v = (v[0] if v else None)
                    if v is not None:
                        out.append(v); continue
                if prefer in ("auto","to"):
                    tf = rec.get("to_features")
                    if tf is None and "to" in rec:
                        data = self._get_node_data(str(rec["to"])) or {}
                        tf = data.get("features") or {}
                        rec["to_features"] = tf
                    v = (tf or {}).get(pred)
                    if isinstance(v, list): v = (v[0] if v else None)
                    if v is not None:
                        out.append(v); continue
                if "src" in rec:
                    df = self._get_node_data(str(rec["src"])) or {}
                    v = (df.get("features") or {}).get(pred)
                    if isinstance(v, list): v = (v[0] if v else None)
                    if v is not None:
                        out.append(v)
            return out
        for nid in set(map(str, items)):
            data = self._get_node_data(nid) or {}
            v = (data.get("features") or {}).get(pred)
            if isinstance(v, list): v = (v[0] if v else None)
            if v is not None:
                out.append(v)
        return out


    # ---- 首字母大写的别名（供上层动态分发）----
    Retrieve  = retrieve
    Follow    = follow

    # 关键：Filter 绑定到“含 overlap 的通用 filter()”
    Filter    = filter
    FilterValue = filter_value
    FilterIntervalOverlap = filter_interval_overlap

    OrderBy   = order_by
    TopK      = topk
    Union     = union
    Intersect = intersect
    Diff      = diff
    NodeFeature = node_feature


__all__ = ["FBGraphFuncs"]
