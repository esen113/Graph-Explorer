# -*- coding: utf-8 -*-
from __future__ import annotations
import os
from typing import List, Tuple, Dict, Optional


class FreebaseRetriever:
    """轻量实体检索器，按名称/MID 返回 Freebase 实体。"""

    def __init__(self, gfunc, alias_path: Optional[str] = None):
        self.gfunc = gfunc
        self.alias: Dict[str, List[str]] = {}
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
        low = name.lower().replace('"', r'\"')
        query = (
            "PREFIX fb: <http://rdf.freebase.com/ns/>\n"
            "SELECT DISTINCT ?e WHERE { "
            "?e fb:type.object.name ?n . "
            f'FILTER ( regex(lcase(str(?n)), "^{low}$") ) '
            "} LIMIT 50"
        )
        rows = self.gfunc._sparql_rows(query)
        mids: List[str] = []
        for row in rows or []:
            uri = str(row[0])
            if uri.startswith("http://rdf.freebase.com/ns/"):
                mids.append(uri.rsplit("/", 1)[-1])
        return mids

    def search_and_filter(self, keyword: str, k: int = 3, min_score: float = 0.5):
        kw = (keyword or "").strip()
        output: List[Tuple[float, Dict[str, str]]] = []
        seen = set()

        mid = self._norm_mid_or_none(kw)
        if mid:
            seen.add(mid)
            types = self.gfunc.get_type(mid)
            output.append((1.0, {"id": mid, "type": (types[0] if types else "")}))
            return output[:k]

        if self.alias:
            for mid_candidate in self.alias.get(kw.lower(), []):
                if mid_candidate in seen:
                    continue
                seen.add(mid_candidate)
                types = self.gfunc.get_type(mid_candidate)
                output.append((1.0, {"id": mid_candidate, "type": (types[0] if types else "")}))
                if len(output) >= k:
                    return output

        for mid_candidate in self._query_by_name_exact(kw):
            if mid_candidate in seen:
                continue
            seen.add(mid_candidate)
            types = self.gfunc.get_type(mid_candidate)
            output.append((1.0, {"id": mid_candidate, "type": (types[0] if types else "")}))
            if len(output) >= k:
                return output

        for mid_candidate in self._query_by_name_regex(kw):
            if mid_candidate in seen:
                continue
            seen.add(mid_candidate)
            types = self.gfunc.get_type(mid_candidate)
            output.append((1.0, {"id": mid_candidate, "type": (types[0] if types else "")}))
            if len(output) >= k:
                break

        return output[:k]


__all__ = ["FreebaseRetriever"]
