# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import re
from typing import List, Tuple, Dict, Optional


class FreebaseRetriever:
    """轻量实体检索器，按名称/MID 返回 Freebase 实体。"""

    def __init__(self, gfunc, alias_path: Optional[str] = None):
        self.gfunc = gfunc
        self.alias: Dict[str, List[str]] = {}
        self._meta_cache: Dict[str, Dict[str, str]] = {}
        if alias_path and os.path.isfile(alias_path):
            with open(alias_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or "\t" not in line:
                        continue
                    key, mids = line.split("\t", 1)
                    self.alias[key.lower()] = [m.strip() for m in mids.split(",") if m.strip()]

    @staticmethod
    def _norm_mid_or_none(s: str) -> Optional[str]:
        s = (s or "").strip()
        if s.startswith("/m/"):
            return "m." + s.split("/m/")[-1]
        if s.startswith("m."):
            return s
        return None

    def _query_by_name_exact(self, name: str) -> List[str]:
        safe = (name or "").replace('"', r'\"')
        query = (
            "PREFIX fb: <http://rdf.freebase.com/ns/>\n"
            f'SELECT DISTINCT ?e WHERE {{ '
            f'{{ ?e fb:type.object.name "{safe}"@en }} '
            f'UNION {{ ?e fb:common.topic.alias "{safe}"@en }} '
            f'}} LIMIT 50'
        )
        rows = self.gfunc._sparql_rows(query)
        mids: List[str] = []
        for row in rows or []:
            uri = str(row[0])
            if uri.startswith("http://rdf.freebase.com/ns/"):
                mids.append(uri.rsplit("/", 1)[-1])
        return mids

    def _query_by_name_regex(self, name: str) -> List[str]:
        low = (name or "").lower()
        pat = re.escape(low).replace('"', r'\"')
        pat = pat.replace("\\", r"\\")
        query = (
            "PREFIX fb: <http://rdf.freebase.com/ns/>\n"
            "SELECT DISTINCT ?e WHERE { "
            "?e fb:type.object.name ?n . "
            f'FILTER ( regex(lcase(str(?n)), "^{pat}$") ) '
            "} LIMIT 50"
        )
        rows = self.gfunc._sparql_rows(query)
        mids: List[str] = []
        for row in rows or []:
            uri = str(row[0])
            if uri.startswith("http://rdf.freebase.com/ns/"):
                mids.append(uri.rsplit("/", 1)[-1])
        return mids

    def _mid_meta(self, mid: str) -> Dict[str, str]:
        if mid in self._meta_cache:
            return dict(self._meta_cache[mid])
        types: List[str] = []
        name = ""
        get_type = getattr(self.gfunc, "get_type", None)
        if callable(get_type):
            try:
                types = list(get_type(mid) or [])
            except Exception:
                types = []
        get_feature = getattr(self.gfunc, "get_feature", None)
        if callable(get_feature):
            try:
                name = get_feature(mid, "name") or ""
            except Exception:
                name = ""
        meta = {
            "id": mid,
            "type": types[0] if types else "",
            "node_type": types[0] if types else "",
            "types": types,
            "name": name,
        }
        self._meta_cache[mid] = dict(meta)
        return meta

    def search_and_filter(self, keyword: str, k: int = 3, min_score: float = 0.5):
        kw = (keyword or "").strip()
        output: List[Tuple[float, Dict[str, str]]] = []
        seen = set()

        mid = self._norm_mid_or_none(kw)
        if mid:
            seen.add(mid)
            meta = self._mid_meta(mid)
            output.append((1.0, meta))
            return output[:k]

        if self.alias:
            for mid_candidate in self.alias.get(kw.lower(), []):
                if mid_candidate in seen:
                    continue
                seen.add(mid_candidate)
                meta = self._mid_meta(mid_candidate)
                output.append((1.0, meta))
                if len(output) >= k:
                    return output

        for mid_candidate in self._query_by_name_exact(kw):
            if mid_candidate in seen:
                continue
            seen.add(mid_candidate)
            meta = self._mid_meta(mid_candidate)
            output.append((1.0, meta))
            if len(output) >= k:
                return output

        for mid_candidate in self._query_by_name_regex(kw):
            if mid_candidate in seen:
                continue
            seen.add(mid_candidate)
            meta = self._mid_meta(mid_candidate)
            output.append((1.0, meta))
            if len(output) >= k:
                break

        return output[:k]


__all__ = ["FreebaseRetriever"]
