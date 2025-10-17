# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import re
from typing import Dict, List, Set, Optional, Union, Iterable, Tuple, Any
from datetime import datetime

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
    # 去掉一些可能残留的时区后缀（_get_node_data 中已做一次清洗）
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
    """
    将字符串 v 转成排序 key：
    - 优先解析为日期，其次数字，最后回退到原字符串。
    - 返回 (kind, key)：kind 越小，优先级越高（0=date,1=num,2=str）。
    """
    if v is None:
        return (3, None)
    dt = _as_datetime(v)
    if dt is not None:
        return (0, dt)
    num = _as_number(v)
    if num is not None:
        return (1, num)
    return (2, str(v))


def _op_compare(lhs: Optional[str], op: str, rhs: str) -> bool:
    """支持 == != < <= > >= contains regex 的通用比较。"""
    op = op.lower().strip()
    if op in ("contains", "regex"):
        s = "" if lhs is None else str(lhs)
        if op == "contains":
            return str(rhs) in s
        try:
            return re.search(rhs, s) is not None
        except re.error:
            return False

    # 其余比较尝试按日期/数字/字符串三段式
    lk = _cmp_key_for_value(lhs)
    rk = _cmp_key_for_value(rhs)
    # 若类型不同，用 (kind,key) 直接比；若同类，比较 key
    if op == "==":
        return str(lhs) == str(rhs)
    if op == "!=":
        return str(lhs) != str(rhs)

    # 不等比较
    # None 视为最小
    if lk[1] is None or rk[1] is None:
        # 退回到字符串比较
        lsv, rsv = ("" if lhs is None else str(lhs)), str(rhs)
        if op == "<":
            return lsv < rsv
        if op == "<=":
            return lsv <= rsv
        if op == ">":
            return lsv > rsv
        if op == ">=":
            return lsv >= rsv
        return False

    if op == "<":
        return lk < rk
    if op == "<=":
        return lk <= rk
    if op == ">":
        return lk > rk
    if op == ">=":
        return lk >= rk
    return False


def _get_from_record_or_node(
    g: "FBGraphFuncs", item: Union[str, Dict[str, Any]], predicate: str
) -> Optional[str]:
    """
    从记录或节点上取某个字面量属性：
    - 记录：优先 mid_features[predicate]，其次 to_features[predicate]（必要时懒加载）。
    - 节点：读取该节点 features[predicate]。
    """
    if isinstance(item, dict):
        # 记录：优先中介
        mf = (item.get("mid_features") or {})
        if predicate in mf:
            return mf.get(predicate)
        # 再看 to_features（懒加载）
        tf = item.get("to_features")
        if tf is None and "to" in item:
            data = g._get_node_data(str(item["to"])) or {}
            tf = data.get("features") or {}
            item["to_features"] = tf  # 缓存
        if predicate in (tf or {}):
            return tf.get(predicate)
        # 最后兜底看看 src
        if "src" in item:
            df = g._get_node_data(str(item["src"])) or {}
            return (df.get("features") or {}).get(predicate)
        return None
    else:
        data = g._get_node_data(str(item)) or {}
        return (data.get("features") or {}).get(predicate)


# ------------------ 主类 ------------------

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
                # 去掉形如 '+08:00' 的时区（简化比较）
                val = re.sub(r"(-|\+)\d\d:\d\d$", "", val)
                features[rel] = val

        if "type.object.name" in features and "name" not in features:
            features["name"] = features["type.object.name"]

        seen = set(neighbors.keys())
        if seen:
            self.rel_types = sorted(set(self.rel_types + list(seen)))

        info = {"neighbors": neighbors, "features": features}
        self._node_cache[nid] = info
        return info

    # ---------- 已有 API ----------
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
        """保留：兼容早期 API 的纯节点 hop（role 边自动“穿透”到非中介节点）。"""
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

            # 对 role 边做“穿透”，但不保留中介记录（仅供向后兼容）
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

    # ---------- 新增：Plan 对齐的图函数 ----------

    # 1) RETRIEVE
    def retrieve(self, mid: str) -> Set[str]:
        """RETRIEVE(\"m.xxx\"): 返回仅包含该常量的集合。"""
        return {str(mid)}

    # 2) FOLLOW / HOP（支持 role 记录）
    def follow(
        self,
        subjects: Iterable[str],
        predicate: str,
        direction: str = "out",
        return_records: Optional[bool] = None,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        """
        沿边跳转；当谓词是 role/中介边时，默认返回“记录列表”，否则返回节点集合。
        return_records=True/False 可强制指定返回形态。
        """
        subj_set: Set[str] = set(map(str, subjects))
        if not subj_set:
            return [] if (return_records or (predicate in self.roles and return_records is not False)) else set()

        pred = str(predicate)
        vals = " ".join(f"fb:{nid}" for nid in subj_set)

        # 首跳：拿到“对面”的节点（可能是中介节点）
        if direction == "in":
            query = PREFIX + f"SELECT DISTINCT ?src WHERE {{ ?src fb:{pred} ?o . VALUES ?o {{ {vals} }} }}"
            var = 0
        else:
            query = PREFIX + f"SELECT DISTINCT ?tgt WHERE {{ VALUES ?s {{ {vals} }} . ?s fb:{pred} ?tgt }}"
            var = 0

        try:
            rows = self._sparql_rows(query)
        except Exception:
            rows = []

        first_hop: Set[str] = {_strip_ns(r[var]) for r in rows}

        # 非 role 边：直接返回节点集合
        if (pred not in self.roles) and (return_records is not True):
            return set(first_hop)

        # role 边：展开中介，返回记录
        recs: List[Dict[str, Any]] = []
        for s in subj_set:
            # 找该 s 通过 pred 连到的中介节点（限于 first_hop 里的）
            if direction == "in":
                # ?mid pred s
                q2 = PREFIX + f"SELECT DISTINCT ?mid WHERE {{ ?mid fb:{pred} fb:{s} }}"
            else:
                # s pred ?mid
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
                                "mid_features": dict(mid_feats),  # 拷贝防后改
                                "to_features": None,              # 懒加载
                            }
                        )
        return recs

    # 3) FILTER_HAS_TYPE
    def filter_has_type(self, nodes: Iterable[str], type_id: str) -> Set[str]:
        """仅保留具备指定类型的节点。"""
        out: Set[str] = set()
        t = str(type_id)
        for nid in set(map(str, nodes)):
            types = self.get_type(nid)
            if t in types:
                out.add(nid)
        return out

    # 4) FILTER_HAS_EDGE
    def filter_has_edge(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        predicate: str,
        obj_mid: str,
        reverse: bool = False,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        """
        仅保留存在 items --predicate--> obj_mid 的元素。
        - items 为节点集合：检查邻接是否包含 obj_mid（或 reverse 时检查 obj_mid --pred--> item）。
        - items 为记录列表：尝试在 record['mid'] 与 record['to'] 上检查。
        """
        pred = str(predicate)
        target = str(obj_mid)

        if isinstance(items, list) and items and isinstance(items[0], dict):
            kept: List[Dict[str, Any]] = []
            for rec in items:
                ok = False
                # 检查 to 节点
                if "to" in rec:
                    d = self._get_node_data(str(rec["to"])) or {}
                    if not reverse:
                        ok = target in (d.get("neighbors", {}).get(pred) or [])
                    else:
                        # 反向：obj_mid --pred--> to ?
                        dd = self._get_node_data(target) or {}
                        ok = str(rec["to"]) in (dd.get("neighbors", {}).get(pred) or [])
                # 再检查 mid 节点（如题目约束发生在中介）
                if not ok and "mid" in rec:
                    d = self._get_node_data(str(rec["mid"])) or {}
                    if not reverse:
                        ok = target in (d.get("neighbors", {}).get(pred) or [])
                    else:
                        dd = self._get_node_data(target) or {}
                        ok = str(rec["mid"]) in (dd.get("neighbors", {}).get(pred) or [])
                if ok:
                    kept.append(rec)
            return kept

        # 节点集合
        out: Set[str] = set()
        for nid in set(map(str, items)):
            if not reverse:
                data = self._get_node_data(nid) or {}
                if target in (data.get("neighbors", {}).get(pred) or []):
                    out.add(nid)
            else:
                data = self._get_node_data(target) or {}
                if nid in (data.get("neighbors", {}).get(pred) or []):
                    out.add(nid)
        return out

    # 5) FILTER_LITERAL / 通用值过滤
    def filter_value(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        predicate: str,
        op: str,
        value: str,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        """
        对字面量/枚举做通用过滤：
        - items 为记录：优先用 mid_features[predicate]，其次 to_features[predicate]；
        - items 为节点集合：用该节点的 features[predicate]。
        支持 == != < <= > >= contains regex。
        """
        pred = str(predicate)

        if isinstance(items, list) and items and isinstance(items[0], dict):
            kept: List[Dict[str, Any]] = []
            for rec in items:
                lhs = _get_from_record_or_node(self, rec, pred)
                if _op_compare(lhs, op, value):
                    kept.append(rec)
            return kept

        out: Set[str] = set()
        for nid in set(map(str, items)):
            data = self._get_node_data(nid) or {}
            lhs = (data.get("features") or {}).get(pred)
            if _op_compare(lhs, op, value):
                out.add(nid)
        return out

    # 6) FILTER_INTERVAL_OVERLAP
    def filter_interval_overlap(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        start_pred: str,
        end_pred: str,
        q_start: str,
        q_end: str,
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        """
        语义：item.start <= q_end 且 item.end >= q_start；
        缺失端点视为开区间（即不过滤掉）。
        """
        ql = _as_datetime(q_start) or _as_datetime(q_start + "-01-01") or _as_datetime(q_start + "-01")
        qr = _as_datetime(q_end) or _as_datetime(q_end + "-12-31") or _as_datetime(q_end + "-12")

        def _ok(lhs_start: Optional[str], lhs_end: Optional[str]) -> bool:
            ls = _as_datetime(lhs_start)
            le = _as_datetime(lhs_end)
            # 开区间容忍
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
            data = self._get_node_data(nid) or {}
            feats = data.get("features") or {}
            if _ok(feats.get(start_pred), feats.get(end_pred)):
                out.add(nid)
        return out

    # 7) 排序/Top-k 与 argmax/argmin
    def sort_topk(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        key_pred: str,
        order: str = "desc",
        k: int = 1,
    ) -> Union[List[str], List[Dict[str, Any]]]:
        """
        按指定字面量属性排序并取前 k：
        - 记录：优先用 mid_features[key_pred]，再 to_features[key_pred]；
        - 节点：用该节点 features[key_pred]。
        """
        reverse = (order or "desc").lower().startswith("d")
        if isinstance(items, list) and items and isinstance(items[0], dict):
            keyed: List[Tuple[Tuple[int, Any], Dict[str, Any]]] = []
            for rec in items:
                v = _get_from_record_or_node(self, rec, key_pred)
                keyed.append((_cmp_key_for_value(v), rec))
            keyed.sort(key=lambda x: x[0], reverse=reverse)
            return [r for _, r in keyed[: max(0, int(k))]]

        arr = list(set(map(str, items)))
        keyed2: List[Tuple[Tuple[int, Any], str]] = []
        for nid in arr:
            data = self._get_node_data(nid) or {}
            v = (data.get("features") or {}).get(key_pred)
            keyed2.append((_cmp_key_for_value(v), nid))
        keyed2.sort(key=lambda x: x[0], reverse=reverse)
        return [nid for _, nid in keyed2[: max(0, int(k))]]

    def argmax(self, items: Union[Iterable[str], List[Dict[str, Any]]], key_pred: str):
        res = self.sort_topk(items, key_pred, order="desc", k=1)
        return res[0:1]

    def argmin(self, items: Union[Iterable[str], List[Dict[str, Any]]], key_pred: str):
        res = self.sort_topk(items, key_pred, order="asc", k=1)
        return res[0:1]

    # 8) PROJECT
    def project_node(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        which: str = "auto",
    ) -> List[str]:
        """
        将集合映射为可读答案（通常是 name）。which:
        - 'auto'：节点集合直接取其 name；记录集合取 record['to'] 的 name；
        - 'to' / 'mid' / 'src'：显式指定记录里哪一端的节点；
        - 'id'：返回 id（节点集合时）。
        """
        out: List[str] = []
        if isinstance(items, list) and items and isinstance(items[0], dict):
            for rec in items:
                pick = which
                if pick == "auto":
                    pick = "to"
                node_id = rec.get(pick) if pick in ("to", "mid", "src") else rec.get("to")
                if not node_id:
                    continue
                data = self._get_node_data(str(node_id)) or {}
                name = (data.get("features") or {}).get("name") or str(node_id)
                out.append(name)
            return out

        # 节点集合
        for nid in set(map(str, items)):
            if which == "id":
                out.append(nid)
            else:
                data = self._get_node_data(nid) or {}
                out.append((data.get("features") or {}).get("name") or nid)
        return out

    def project_property(
        self,
        items: Union[Iterable[str], List[Dict[str, Any]]],
        predicate: str,
        prefer: str = "auto",
    ) -> List[str]:
        """
        输出某个属性值（如 time.event.start_date）：
        - 记录：prefer='auto' 时优先中介(mid)，再 to；也可指定 'mid' 或 'to'；
        - 节点：直接读该节点的 features[predicate]。
        """
        pred = str(predicate)
        out: List[str] = []
        if isinstance(items, list) and items and isinstance(items[0], dict):
            for rec in items:
                if prefer == "mid" or (prefer == "auto"):
                    v = (rec.get("mid_features") or {}).get(pred)
                    if v is not None:
                        out.append(v)
                        continue
                if prefer == "to" or prefer == "auto":
                    tf = rec.get("to_features")
                    if tf is None and "to" in rec:
                        data = self._get_node_data(str(rec["to"])) or {}
                        tf = data.get("features") or {}
                        rec["to_features"] = tf
                    v = (tf or {}).get(pred)
                    if v is not None:
                        out.append(v)
                        continue
                # 兜底尝试 src
                if "src" in rec:
                    df = self._get_node_data(str(rec["src"])) or {}
                    v = (df.get("features") or {}).get(pred)
                    if v is not None:
                        out.append(v)
            return out

        # 节点集合
        for nid in set(map(str, items)):
            data = self._get_node_data(nid) or {}
            v = (data.get("features") or {}).get(pred)
            if v is not None:
                out.append(v)
        return out

    # 9) 集合运算：UNION/INTERSECT
    def set_union(
        self, a: Union[Iterable[str], List[Dict[str, Any]]], b: Union[Iterable[str], List[Dict[str, Any]]]
    ) -> Union[Set[str], List[Dict[str, Any]]]:
        """
        节点集合：标准并集；
        记录集合：按 record['to'] 去重并合并（保留第一条出现的记录）。
        """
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
        """
        节点集合：标准交集；
        记录集合：按 record['to'] 字段求交（返回 a 中那些也在 b 的 'to' 集合里的记录）。
        """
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
        return set(set(map(str, a)) & set(map(str, b)))


__all__ = ["FBGraphFuncs"]

