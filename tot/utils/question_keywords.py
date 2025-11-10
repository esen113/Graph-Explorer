# -*- coding: utf-8 -*-
"""Keyword & noun-phrase extraction helper for relation filtering."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

try:  # optional dependency used when include_embeddings=True
    import numpy as _np  # type: ignore
except Exception:  # pragma: no cover - numpy not required unless encoding
    _np = None


class KeywordProfileBuilder:
    """Extract noun phrases / keywords (spaCy) and optional embeddings."""

    def __init__(
        self,
        *,
        spacy_model: str = "en_core_web_sm",
        embed_model: Optional[str] = None,
        max_phrases: int = 8,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.spacy_model = spacy_model
        self.embed_model = embed_model
        self.max_phrases = max(1, max_phrases)
        self.logger = logger or logging.getLogger(__name__)
        self._nlp = None
        self._encoder = None

    # ---------- lazy loaders ----------
    def _ensure_nlp(self):
        if self._nlp is not None:
            return self._nlp
        try:
            import spacy

            self._nlp = spacy.load(self.spacy_model)
        except Exception as exc:  # pragma: no cover
            self.logger.warning("KeywordProfileBuilder: failed to load spaCy model %s", exc)
            self._nlp = None
        return self._nlp

    def _ensure_encoder(self):
        if not self.embed_model:
            return None
        if self._encoder is not None:
            return self._encoder
        try:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.embed_model)
        except Exception as exc:  # pragma: no cover
            self.logger.warning("KeywordProfileBuilder: failed to load encoder %s", exc)
            self._encoder = None
        return self._encoder

    # ---------- public API ----------
    def extract(
        self,
        question: str,
        *,
        include_embeddings: bool = False,
        serialize: bool = False,
    ) -> Dict[str, Any]:
        nlp = self._ensure_nlp()
        if not nlp or not question:
            return {"noun_phrases": [], "keywords": []}
        doc = nlp(question)

        noun_phrases: List[str] = []
        seen_np = set()
        allow_stop = {"where", "when", "which"}
        for chunk in doc.noun_chunks:
            tokens = [tok for tok in chunk if (not tok.is_stop or tok.text.lower() in allow_stop) and not tok.is_punct and not tok.is_space]
            if not tokens:
                continue
            text = " ".join(tok.text for tok in tokens).strip()
            key = text.lower()
            if text and key not in seen_np:
                noun_phrases.append(text)
                seen_np.add(key)

        keywords: List[str] = []
        seen_kw = set()
        allowed_pos = {"NOUN", "PROPN", "ADJ"}
        for tok in doc:
            if tok.is_stop or tok.is_punct or tok.is_space:
                continue
            if tok.pos_ not in allowed_pos:
                continue
            val = tok.text.strip()
            key = val.lower()
            if val and key not in seen_kw:
                keywords.append(val)
                seen_kw.add(key)

        profile: Dict[str, Any] = {"noun_phrases": noun_phrases, "keywords": keywords}
        if include_embeddings and noun_phrases:
            enc = self._ensure_encoder()
            if enc is not None:
                phrases = noun_phrases[: self.max_phrases]
                try:
                    vectors = enc.encode(
                        phrases,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                    )
                    if isinstance(vectors, list) and _np is not None:
                        vectors = _np.asarray(vectors)
                    if vectors is not None:
                        profile["phrase_texts"] = phrases
                        profile["phrase_embeddings"] = vectors.tolist() if serialize else vectors
                except Exception as exc:  # pragma: no cover
                    self.logger.warning("KeywordProfileBuilder: encode failed %s", exc)
        return profile

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        normalize: bool = True,
        numpy_out: bool = True,
    ):
        if not texts:
            return None
        enc = self._ensure_encoder()
        if enc is None:
            return None
        try:
            vecs = enc.encode(
                list(texts),
                convert_to_numpy=True,
                normalize_embeddings=normalize,
            )
        except Exception as exc:  # pragma: no cover
            self.logger.warning("KeywordProfileBuilder: encode_texts failed %s", exc)
            return None
        if numpy_out or _np is None:
            return vecs
        return vecs.tolist()
