from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore
except Exception:  # pragma: no cover - numpy optional
    _np = None

from .question_keywords import KeywordProfileBuilder
from .relation_embeddings import RelationEmbeddingStore


RelationEntry = Tuple[str, str]


class RelationFilter:
    """
    Runtime relation filtering helper. GraphAgent只负责触发/接收结果，
    具体的 NLP / embedding 逻辑都封装在这里。
    """

    def __init__(
        self,
        *,
        spacy_model: str = "en_core_web_sm",
        embed_model: str = "sentence-transformers/all-mpnet-base-v2",
        trigger_len: int = 25,
        threshold: float = 0.30,
        topk: int = 12,
        min_keep: int = 5,
        max_phrases: int = 8,
        logger: Optional[logging.Logger] = None,
        relation_store: Optional[RelationEmbeddingStore] = None,
        cover_threshold: float = 0.4,
        cover_decay: float = 0.6,
        usage_penalty: float = 0.1,
    ) -> None:
        self.cfg = {
            "spacy_model": spacy_model,
            "embed_model": embed_model,
            "trigger_len": trigger_len,
            "threshold": threshold,
            "topk": topk,
            "min_keep": min_keep,
            "max_phrases": max_phrases,
            "cover_threshold": cover_threshold,
            "cover_decay": cover_decay,
            "usage_penalty": usage_penalty,
        }
        self.logger = logger or logging.getLogger(__name__)
        self.enabled = True
        self.builder: Optional[KeywordProfileBuilder] = None
        self.profile: Optional[dict] = None
        self.rel_cache: dict[str, Any] = {}
        self.rel_store = relation_store

    # ---------- lifecycle ----------
    def reset(self) -> None:
        self.profile = None
        self.rel_cache.clear()

    def _ensure_builder(self) -> Optional[KeywordProfileBuilder]:
        if not self.enabled:
            return None
        if self.builder is not None:
            return self.builder
        try:
            self.builder = KeywordProfileBuilder(
                spacy_model=self.cfg["spacy_model"],
                embed_model=self.cfg["embed_model"],
                max_phrases=self.cfg["max_phrases"],
                logger=self.logger,
            )
        except Exception as exc:  # pragma: no cover - optional deps missing
            self.logger.warning("RelationFilter disabled (builder init failed): %s", exc)
            self.enabled = False
            self.builder = None
        return self.builder

    # ---------- question prep ----------
    def prepare(self, question: str) -> None:
        if not self.enabled or not question:
            self.profile = None
            return
        builder = self._ensure_builder()
        if not builder:
            self.profile = None
            return
        try:
            prof = builder.extract(question, include_embeddings=True, serialize=False)
        except Exception as exc:
            self.logger.warning("RelationFilter disabled (profile failed): %s", exc)
            self.enabled = False
            self.profile = None
            return
        emb = prof.get("phrase_embeddings")
        if emb is None or not len(emb):
            self.profile = None
            return
        if _np is not None and not isinstance(emb, _np.ndarray):
            emb = _np.asarray(emb)
        self.profile = {
            "phrases": prof.get("phrase_texts") or prof.get("noun_phrases") or [],
            "emb": emb,
            "weights": _np.ones(len(emb), dtype=_np.float32) if _np is not None else [1.0] * len(emb),
        }

    # ---------- relation embeddings ----------
    def _normalize_rel(self, rel: str) -> str:
        rel = (rel or "").strip()
        return rel.replace("/", " ").replace(".", " ").replace("_", " ")

    def _relation_vector(self, rel: str):
        if rel in self.rel_cache:
            return self.rel_cache[rel]
        if self.rel_store is not None:
            vec = self.rel_store.vector(rel)
            if vec is not None:
                self.rel_cache[rel] = vec
                return vec
        builder = self._ensure_builder()
        if not builder:
            self.rel_cache[rel] = None
            return None
        text = self._normalize_rel(rel)
        if not text:
            self.rel_cache[rel] = None
            return None
        try:
            vecs = builder.encode_texts([text], normalize=True, numpy_out=True)
        except Exception as exc:
            self.logger.warning("RelationFilter disabled (encode failed): %s", exc)
            self.enabled = False
            self.rel_cache[rel] = None
            return None
        if vecs is None or len(vecs) == 0:
            self.rel_cache[rel] = None
            return None
        vec = vecs[0]
        if _np is not None and not isinstance(vec, _np.ndarray):
            vec = _np.asarray(vec)
        self.rel_cache[rel] = vec
        return vec

    # ---------- filtering ----------
    def mark_relation_used(self, rel: str) -> None:
        """Update phrase weights based on a used relation (semantic coverage decay)."""
        if not self.enabled or not self.profile or not rel:
            return
        vec = self._relation_vector(rel)
        if vec is None:
            return
        emb = self.profile.get("emb")
        weights = self.profile.get("weights")
        if emb is None or weights is None:
            return
        try:
            sims = emb @ vec
        except Exception:
            return
        if _np is not None and not isinstance(sims, _np.ndarray):
            sims = _np.asarray(sims)
        th = float(self.cfg.get("cover_threshold", 0.4))
        decay = float(self.cfg.get("cover_decay", 0.6))
        try:
            for i, s in enumerate(sims):
                if s >= th:
                    weights[i] = weights[i] * decay
        except Exception:
            return
        self.profile["weights"] = weights

    def _semantic_score(self, rel_vec) -> float:
        if not self.profile:
            return 0.0
        emb = self.profile.get("emb")
        weights = self.profile.get("weights")
        if emb is None or weights is None:
            return 0.0
        try:
            if _np is not None:
                weighted = emb * weights[:, None]
                sims = weighted @ rel_vec
                return float(_np.max(sims))
            else:
                sims = []
                for row, w in zip(emb, weights):
                    sims.append(sum(a * b * w for a, b in zip(row, rel_vec)))
                return max(sims) if sims else 0.0
        except Exception:
            return 0.0

    def _apply_usage_penalty(self, rel: str, score: float, rel_usage: Optional[Dict[str, int]]) -> float:
        if not rel_usage:
            return score
        used = int(rel_usage.get(rel, 0))
        if used <= 0:
            return score
        penalty = float(self.cfg.get("usage_penalty", 0.1)) * used
        return score - penalty

    def filter_relations(
        self,
        entries: Sequence[RelationEntry],
        forced_keep: Optional[Sequence[str]] = None,
        rel_usage: Optional[Dict[str, int]] = None,
    ) -> List[RelationEntry]:
        if not entries:
            return []
        whitelist_tokens = ("notable_types", "node_type", "type.object")
        forced_set = set(forced_keep or [])
        always_keep = []
        remaining = []
        for item in entries:
            rel = item[0]
            if rel in forced_set or any(tok in rel for tok in whitelist_tokens):
                always_keep.append(item)
            else:
                remaining.append(item)
        if not remaining or not self.enabled or not self.profile:
            combined = always_keep + remaining
            return combined
        emb = self.profile.get("emb")
        if emb is None or not len(emb):
            combined = always_keep + remaining
            return combined

        # degree-aware thresholds
        deg = len(remaining)
        base_topk = int(self.cfg["topk"])
        if deg <= 5:
            threshold = 0.05
            min_keep = deg
            max_keep = deg
        elif deg <= 25:
            threshold = 0.15
            min_keep = min(5, deg)
            max_keep = deg
        else:
            threshold = 0.20
            min_keep = min(8, deg)
            max_keep = max(base_topk, deg // 3)

        sims: List[Tuple[int, float]] = []
        for idx, (rel, _) in enumerate(remaining):
            vec = self._relation_vector(rel)
            if vec is None:
                sims.append((idx, 0.0))
                continue
            score_sem = self._semantic_score(vec)
            score = self._apply_usage_penalty(rel, score_sem, rel_usage)
            sims.append((idx, score))

        sims_sorted = sorted(sims, key=lambda x: x[1], reverse=True)
        keep = [idx for idx, score in sims if score >= threshold]
        if len(keep) < min_keep:
            keep = [idx for idx, _ in sims_sorted[:min_keep]]
        if len(keep) > max_keep:
            keep = [idx for idx, _ in sims_sorted[:max_keep]]
        keep_set = {idx for idx in keep if 0 <= idx < len(remaining)}
        if not keep_set:
            combined = always_keep + remaining
            return combined
        filtered = [remaining[i] for i in range(len(remaining)) if i in keep_set]
        combined = always_keep + filtered
        deduped: List[RelationEntry] = []
        seen = set()
        for rel, display in combined:
            if rel not in seen:
                deduped.append((rel, display))
                seen.add(rel)
        return deduped
