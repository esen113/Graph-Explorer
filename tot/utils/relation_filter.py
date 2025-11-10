from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore
except Exception:  # pragma: no cover - numpy optional
    _np = None

from .question_keywords import KeywordProfileBuilder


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
    ) -> None:
        self.cfg = {
            "spacy_model": spacy_model,
            "embed_model": embed_model,
            "trigger_len": trigger_len,
            "threshold": threshold,
            "topk": topk,
            "min_keep": min_keep,
            "max_phrases": max_phrases,
        }
        self.logger = logger or logging.getLogger(__name__)
        self.enabled = True
        self.builder: Optional[KeywordProfileBuilder] = None
        self.profile: Optional[dict] = None
        self.rel_cache: dict[str, Any] = {}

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
        }

    # ---------- relation embeddings ----------
    def _normalize_rel(self, rel: str) -> str:
        rel = (rel or "").strip()
        return rel.replace("/", " ").replace(".", " ").replace("_", " ")

    def _relation_vector(self, rel: str):
        if rel in self.rel_cache:
            return self.rel_cache[rel]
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
    def filter_relations(self, entries: Sequence[RelationEntry]) -> List[RelationEntry]:
        if (
            not self.enabled
            or not self.profile
            or not entries
            or len(entries) <= int(self.cfg["trigger_len"])
        ):
            return list(entries)
        emb = self.profile.get("emb")
        if emb is None or not len(emb):
            return list(entries)
        sims: List[Tuple[int, float]] = []
        for idx, (rel, _) in enumerate(entries):
            vec = self._relation_vector(rel)
            if vec is None:
                sims.append((idx, 0.0))
                continue
            try:
                score_vec = emb @ vec
                score = float(_np.max(score_vec)) if _np is not None else float(max(score_vec))
            except Exception:
                score = 0.0
            sims.append((idx, score))

        threshold = float(self.cfg["threshold"])
        min_keep = max(1, int(self.cfg["min_keep"]))
        topk = int(self.cfg["topk"])

        keep = [idx for idx, score in sims if score >= threshold]
        sims_sorted = sorted(sims, key=lambda x: x[1], reverse=True)
        if len(keep) < min_keep:
            keep = [idx for idx, _ in sims_sorted[:min_keep]]
        if topk > 0 and len(keep) > topk:
            keep = [idx for idx, _ in sims_sorted[:topk]]
        keep_set = {idx for idx in keep if 0 <= idx < len(entries)}
        if not keep_set:
            return list(entries)
        return [entries[i] for i in range(len(entries)) if i in keep_set]
