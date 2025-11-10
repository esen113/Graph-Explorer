#!/usr/bin/env python3
"""
Lightweight keyword extractor for relation filtering.

Reads a CWQ-style dataset (JSON/JSONL), runs spaCy to pull out
  • noun phrases (chunk text)
  • salient tokens (nouns, proper nouns, adjectives, no stop words)
and writes the results to JSONL for downstream matching.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import spacy

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None  # type: ignore


def load_spacy_model(name: str) -> "spacy.Language":
    """
    Load a spaCy language model, instructing the user to download it if missing.
    """
    try:
        return spacy.load(name)
    except OSError as exc:  # pragma: no cover - import-time guidance
        raise RuntimeError(
            f"spaCy model '{name}' is not installed. "
            f"Install it via: python -m spacy download {name}"
        ) from exc


def _coerce_rows(path: pathlib.Path) -> Iterable[Dict]:
    """
    Yield row dicts from CWQ JSON/JSONL files.
    """
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
        return

    data = json.loads(text)
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    if isinstance(data, Sequence):
        for row in data:
            if isinstance(row, dict):
                yield row
    else:
        raise ValueError(f"Unsupported JSON structure in {path}")


def extract_keywords(
    question: str,
    *,
    nlp: "spacy.Language",
    embedder: Optional["SentenceTransformer"] = None,
    max_phrases: int = 8,
) -> Dict[str, List[str]]:
    doc = nlp(question)
    noun_phrases: List[str] = []
    seen_phrase = set()
    for chunk in doc.noun_chunks:
        tokens = [tok for tok in chunk if not tok.is_stop and not tok.is_punct and not tok.is_space]
        if not tokens:
            continue
        text = " ".join(tok.text for tok in tokens).strip()
        key = text.lower()
        if text and key not in seen_phrase:
            noun_phrases.append(text)
            seen_phrase.add(key)

    keywords: List[str] = []
    seen_kw = set()
    allowed_pos = {"NOUN", "PROPN", "ADJ"}
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue
        if token.pos_ not in allowed_pos:
            continue
        text = token.text.strip()
        key = text.lower()
        if text and key not in seen_kw:
            keywords.append(text)
            seen_kw.add(key)
    profile: Dict[str, List[str]] = {"noun_phrases": noun_phrases, "keywords": keywords}
    if embedder and noun_phrases:
        phrases = noun_phrases[: max(1, max_phrases)]
        emb = embedder.encode(
            phrases,
            batch_size=len(phrases),
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        if isinstance(emb, np.ndarray):
            profile["phrase_embeddings"] = emb.tolist()
            profile["phrase_texts"] = phrases
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract noun phrases and keywords from CWQ questions.")
    parser.add_argument("--input", required=True, type=pathlib.Path, help="Path to CWQ JSON/JSONL file.")
    parser.add_argument("--output", required=True, type=pathlib.Path, help="Where to write JSONL results.")
    parser.add_argument(
        "--spacy-model",
        default="en_core_web_sm",
        help="spaCy model name (default: en_core_web_sm).",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of questions to process.")
    parser.add_argument(
        "--embed-model",
        default=None,
        help="Optional SentenceTransformer model (e.g., sentence-transformers/all-mpnet-base-v2) "
        "to encode noun phrases.",
    )
    parser.add_argument(
        "--max-phrases",
        type=int,
        default=8,
        help="Max noun phrases to embed per question when --embed-model is set.",
    )
    args = parser.parse_args()

    nlp = load_spacy_model(args.spacy_model)
    embedder = None
    if args.embed_model:
        if SentenceTransformer is None:
            raise RuntimeError(
                "sentence-transformers is required when --embed-model is provided. "
                "Install via: pip install sentence-transformers"
            )
        embedder = SentenceTransformer(args.embed_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    with args.output.open("w", encoding="utf-8") as fout:
        for row in _coerce_rows(args.input):
            question = row.get("question") or row.get("webqsp_question")
            if not question:
                continue
            qid = row.get("id") or row.get("qid") or row.get("ID") or f"sample_{processed}"
            features = extract_keywords(
                question,
                nlp=nlp,
                embedder=embedder,
                max_phrases=args.max_phrases,
            )
            payload = {
                "qid": qid,
                "question": question,
                **features,
            }
            fout.write(json.dumps(payload, ensure_ascii=False) + "\n")
            processed += 1
            if args.limit and processed >= args.limit:
                break

    print(f"Done. Processed {processed} questions -> {args.output}")


if __name__ == "__main__":
    main()
