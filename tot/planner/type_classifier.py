# -*- coding: utf-8 -*-
"""Classifies keyword tokens into NODE_TYPE vs ENTITY"""
# --------------------------------------------------
import json
import re
import unicodedata
from typing import Dict, List, Tuple
import logging
from functools import lru_cache
import numpy as np
try:
    import sentence_transformers  # heavy dependency; may be missing in tests
except ModuleNotFoundError:  # pragma: no cover - allow import without package
    sentence_transformers = None

logger = logging.getLogger("tot.planner")

import inflect
p = inflect.engine()

_APOST_RE = re.compile(r"[’`ʼ′＇]")
_ASCII_WORD_RE = re.compile(r"^[A-Za-z]+$")

# ``NODE_TYPES`` is populated from dataset-specific ``graph_config``.
# GraphAgent will call ``set_node_types`` during initialization.
NODE_TYPES: List[str] = []

# Mapping from normalized form to canonical node type
CANONICAL_NORM: Dict[str, str] = {}


def _normalize_for_keys(token: str) -> str | None:
    """Normalize token for dict keys: lowercase, NFKC, collapse spaces.

    Only pure ASCII alphabetic tokens are singularized; others are returned
    verbatim (apart from apostrophe and whitespace normalization).
    Returns ``None`` for empty or missing tokens.
    """
    if token is None:
        return None
    s = str(token)
    s = unicodedata.normalize("NFKC", s).strip()
    if not s:
        return None
    s = _APOST_RE.sub("'", s)
    s = re.sub(r"\s+", " ", s.casefold())
    if _ASCII_WORD_RE.fullmatch(s):
        sing = p.singular_noun(s)
        if isinstance(sing, str) and sing:
            s = sing
    return s


def set_node_types(node_types: List[str]):
    """Configure the global node-type list from dataset config."""
    global NODE_TYPES, CANONICAL_NORM
    NODE_TYPES = list(node_types)
    CANONICAL_NORM = {}
    for t in NODE_TYPES:
        key = _normalize_for_keys(t)
        if key:
            CANONICAL_NORM[key] = t
    try:  # _load_sim_model may not be defined yet during import
        _load_sim_model.cache_clear()
    except NameError:  # pragma: no cover - harmless during early import
        pass


# Default to biomedical dataset for backward compatibility in tests
try:  # pragma: no cover - best effort import
    from tot.data.biomedical.graph_config import NODE_TYPES as _DEFAULT_NODE_TYPES

    set_node_types(_DEFAULT_NODE_TYPES)
except Exception:  # pragma: no cover
    set_node_types([])

# ---- similarity-based type classifier (global model) ---------------------
_SIM_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
_SIM_THRESHOLD = 0.65  # >= 判为 type


@lru_cache(maxsize=1)
def _load_sim_model():
    """Load ST model once and encode the 11 node types.

    If ``sentence_transformers`` is unavailable (e.g. during lightweight test
    runs), a RuntimeError is raised when the model is actually required.
    """
    if sentence_transformers is None:
        raise RuntimeError(
            "sentence_transformers is required for type classification"
        )

    model = sentence_transformers.SentenceTransformer(_SIM_MODEL_NAME)
    vecs = model.encode(NODE_TYPES, normalize_embeddings=True)
    return model, np.asarray(vecs, dtype="float32")


def _normalize(token: str) -> str | None:
    """Deprecated wrapper for backward-compatibility.

    Uses :func:`_normalize_for_keys` internally.
    """
    return _normalize_for_keys(token)


# ------ canonical normalization ------

def as_canonical(word: str) -> str | None:
    """Normalize ``word`` and return its canonical node type if known."""
    n = _normalize_for_keys(word)
    return CANONICAL_NORM.get(n)




def _build_prompt(keywords: List[str], N: int) -> str:
    few_shot = """

Example >>
keywords: ["liver", "Anatomies", "TP53"]
assistant: {"types":["Anatomy"],"entities":["liver","TP53"]}
""".strip()

    user_prompt = f"""
Node-type list (11 canonical forms; plural / lower-case counts as SAME):
{NODE_TYPES}

**{N} keywords** extracted:
{keywords}

Task
  • Put each keyword either in "types" (if it IS or maps to one of the 11 node-types)
    or in "entities" (otherwise).
  • Arrays must be non-overlapping and cover all {N} keywords.
  • If a keyword is a simple plural/case variant or a near synonym
    (e.g. illness → Disease), convert it to the canonical node-type
    spelling and put it in "types".
Output JSON **only**, no extra commentary.

{few_shot}
""".strip()
    return "You are a biomedical KG assistant.\n" + user_prompt


def _classify_lowconf_with_llm(low_kw: List[str], llm, *, temperature: float, max_retry: int) -> Dict[str, List[str]]:
    """Fallback to LLM for low-confidence keywords."""

    norm_set = {_normalize_for_keys(k) for k in low_kw if _normalize_for_keys(k)}

    def _validate_v2(raw: dict, kw_orig: set[str]) -> Tuple[dict | None, str]:
        types = [t.strip() for t in raw.get("types", [])]
        entities = [e.strip() for e in raw.get("entities", [])]
        types_l = {_normalize_for_keys(t) for t in types if _normalize_for_keys(t)}
        ents_l = {_normalize_for_keys(e) for e in entities if _normalize_for_keys(e)}

        missing = kw_orig - types_l - ents_l
        extra = (types_l | ents_l) - kw_orig
        wrong = [e for e in entities if as_canonical(e)] + [t for t in types if not as_canonical(t)]
        dup = types_l & ents_l

        if not (missing or extra or wrong or dup):
            types_can = sorted({as_canonical(t) or t for t in types})
            return {"types": types_can, "entities": entities}, ""

        fb = []
        if missing:
            fb.append(f"Missing: {sorted(missing)}")
        if extra:
            fb.append(f"Extra: {sorted(extra)}")
        if wrong:
            fb.append(f"Wrong-bucket: {sorted(wrong)}")
        if dup:
            fb.append(f"Duplicated: {sorted(dup)}")
        return None, " | ".join(fb)

    base_prompt = _build_prompt(low_kw, len(low_kw))
    feedback_tail = ""
    last_raw = None

    for attempt in range(1, max_retry + 1):
        prompt = base_prompt + feedback_tail
        rsp = llm.invoke(prompt, temperature=temperature, expect_json=True)
        raw = json.loads(rsp)
        last_raw = raw

        result, fb_msg = _validate_v2(raw, norm_set)
        if result:
            if attempt > 1:
                logger.debug("[classify_keywords] fixed in retry #%d, fb=%s", attempt, fb_msg)
            return result

        feedback_tail = (
            "\n\nYour last JSON is invalid.\n"
            f"Keywords: {low_kw}\n"
            f"{fb_msg}\n"
            "Please output a *corrected* JSON object only. "
            "Do not add or remove keys other than 'types' / 'entities'."
        )

    logger.warning("[classify_keywords] fallback after max retries")
    if last_raw:
        types_f = sorted({as_canonical(t) or t for t in last_raw.get("types", [])})
        norm_types = {_normalize_for_keys(t) for t in types_f if _normalize_for_keys(t)}
        seen = set()
        entities_f = []
        for e in last_raw.get("entities", []):
            n = _normalize_for_keys(e)
            if not n or n in norm_types or n in seen:
                continue
            seen.add(n)
            entities_f.append(e)
        return {"types": types_f, "entities": entities_f}
    return {"types": [], "entities": low_kw}


def classify_keywords(
    keywords: List[str],
) -> Dict[str, List[str]]:
    """One-pass classification with similarity first and LLM fallback.

    Each keyword is put into exactly one bucket (types or entities) while
    preserving the order in ``keywords``. ``types`` remains a simple list of the
    11 canonical node types for compatibility with ``entity_resolver``.
    """

    model, type_vecs = _load_sim_model()

    # ``types_map`` records the canonical node-type for each keyword.  Using a
    # dict avoids duplications when different keywords map to the same type.
    types_map: Dict[str, str] = {}
    entities: List[str] = []

    # ---- step 1: process keywords sequentially --------------------------------
    for kw in keywords:
        kw_key = _normalize_for_keys(kw)
        if not kw_key:  # skip empty or invalid tokens
            continue

        # (a) direct literal match against the 11 node types
        can_t = CANONICAL_NORM.get(kw_key)
        if can_t:
            types_map[kw] = can_t
            continue

        # (b) similarity-based guess using original token for encoding
        v = model.encode(kw, normalize_embeddings=True)
        sims = type_vecs @ v
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        best_type = NODE_TYPES[best_idx]
        if best_sim >= _SIM_THRESHOLD:
            types_map[kw] = best_type
        else:
            entities.append(kw)



    # ---- step 3: collate results and remove duplicates -----------------------
    # ``types_map`` may map multiple keywords to the same canonical node type.
    # ``canon_type_set`` holds the normalized form of all mapped types so we can
    # drop exact node-type names from the entity list, preserving old behaviour.
    canon_type_set = {_normalize_for_keys(t) for t in types_map.values() if t}
    # keep track of keywords that have been classified as a type so they do not
    # appear in the entity output
    typed_kw_set = {k for k in types_map}

    out_types = sorted(set(types_map.values()))
    out_entities = sorted(
        {
            e
            for e in entities
            if (_normalize_for_keys(e) not in canon_type_set)
            and (e not in typed_kw_set)
        }
    )

    return {"types": out_types, "entities": out_entities}


