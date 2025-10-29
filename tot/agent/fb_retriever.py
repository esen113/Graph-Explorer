# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import re
from typing import List, Tuple, Dict, Optional
import math


class FreebaseRetriever:
    """轻量实体检索器，按名称/MID 返回 Freebase 实体。"""

    _STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "what",
        "which",
        "who",
        "when",
        "where",
        "why",
        "how",
        "with",
    }
    _BASE_SCORES = {
        "mid": 10.0,
        "alias": 8.0,
        "exact": 4.0,
        "regex": 2.0,
    }
    _W_NAME = 2.0
    _W_TYPE = 1.5
    _W_REL = 3.0
    _MAX_CANDIDATES = 30

    def __init__(self, gfunc, alias_path: Optional[str] = None):
        self.gfunc = gfunc
        self.alias: Dict[str, List[str]] = {}
        self._meta_cache: Dict[str, Dict[str, str]] = {}
        self._relation_cache: Dict[str, Dict[str, float]] = {}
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

    def search_and_filter(
        self,
        keyword: str,
        k: int = 3,
        min_score: float = 0.5,
        *,
        question: Optional[str] = None,
        max_candidates: Optional[int] = None,
    ):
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
            if output:
                return output[:k]

        candidates: List[Dict[str, object]] = []
        limit = max_candidates or self._MAX_CANDIDATES

        def _push(mid_candidate: str, source: str) -> bool:
            if mid_candidate in seen:
                return False
            seen.add(mid_candidate)
            meta = self._mid_meta(mid_candidate)
            candidates.append(
                {
                    "mid": mid_candidate,
                    "meta": meta,
                    "source": source,
                    "order": len(candidates),
                }
            )
            return len(candidates) >= limit

        for mid_candidate in self._query_by_name_exact(kw):
            if _push(mid_candidate, "exact"):
                break

        if len(candidates) < limit:
            for mid_candidate in self._query_by_name_regex(kw):
                if _push(mid_candidate, "regex"):
                    break

        if not candidates:
            return output[:k]

        question_tokens = set(self._tokenize(question or ""))
        scores: List[Tuple[float, Dict[str, object]]] = []
        for cand in candidates:
            source = str(cand["source"])  # type: ignore[index]
            base = self._BASE_SCORES.get(source, 1.0)
            meta = cand["meta"]  # type: ignore[index]
            mid_current = str(cand["mid"])  # type: ignore[index]

            name_tokens = set(self._tokenize(meta.get("name", "")))
            type_tokens: set = set()
            for t in meta.get("types", []) or []:
                type_tokens.update(self._tokenize(str(t)))
            rel_weights = self._relation_weights(mid_current)

            name_overlap = len(question_tokens & name_tokens)
            type_overlap = len(question_tokens & type_tokens)
            rel_overlap = sum(rel_weights.get(tok, 0.0) for tok in question_tokens)

            score = (
                base
                + self._W_NAME * name_overlap
                + self._W_TYPE * type_overlap
                + self._W_REL * rel_overlap
            )
            scores.append((score, cand))

        scores.sort(key=lambda pair: (-pair[0], pair[1]["order"]))  # type: ignore[index]

        ranked: List[Tuple[float, Dict[str, str]]] = []
        for score, cand in scores[:k]:
            ranked.append((score, cand["meta"]))  # type: ignore[index]

        return ranked

    # ----------------------------- helpers -----------------------------

    def _tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        if isinstance(text, (list, tuple, set)):
            text = " ".join(str(part) for part in text)
        else:
            text = str(text)
        raw = re.findall(r"[a-z0-9]+", text.lower())
        out: List[str] = []
        for tok in raw:
            if tok in self._STOPWORDS:
                continue
            if len(tok) > 4 and tok.endswith("ing"):
                tok = tok[:-3]
            elif len(tok) > 3 and tok.endswith("ed"):
                tok = tok[:-2]
            elif len(tok) > 3 and tok.endswith("es"):
                tok = tok[:-2]
            elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
                tok = tok[:-1]
            if tok:
                out.append(tok)
        return out

    def _relation_weights(self, mid: str) -> Dict[str, float]:
        if mid in self._relation_cache:
            return self._relation_cache[mid]
        weights: Dict[str, float] = {}
        rels: Dict[str, int] = {}
        try:
            rels = self.gfunc.list_relations_with_counts(mid) or {}
        except Exception:
            rels = {}
        for rel, count in rels.items():
            tokens = set(self._tokenize(rel.replace(".", " ").replace("_", " ")))
            if not tokens:
                continue
            weight = math.log1p(count or 0)
            if weight <= 0.0:
                weight = 1.0
            for tok in tokens:
                weights[tok] = weights.get(tok, 0.0) + weight
        self._relation_cache[mid] = weights
        return weights

__all__ = ["FreebaseRetriever"]
