# -*- coding: utf-8 -*-
"""Classifies keyword tokens into NODE_TYPE vs ENTITY (with Feature-aware logic)"""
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

# -------------------- node-type registry --------------------
# Populated from dataset-specific graph_config via set_node_types()
NODE_TYPES: List[str] = []
CANONICAL_NORM: Dict[str, str] = {}  # normalized -> canonical node-type

# -------------------- feature-name registry (NEW) --------------------
# Populated from graph_config.FEATURE_NODE_TYPES via set_feature_names()
FEATURE_NAMES: List[str] = []
CANONICAL_FEATURE_NORM: Dict[str, str] = {}  # normalized -> canonical feature-name


def _normalize_for_keys(token: str) -> str | None:
    """Normalize token for dict keys: lowercase, NFKC, collapse spaces.
    Only pure ASCII alphabetic tokens are singularized.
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
    """Configure global node-type list from dataset config."""
    global NODE_TYPES, CANONICAL_NORM
    NODE_TYPES = list(node_types or [])
    CANONICAL_NORM = {}
    for t in NODE_TYPES:
        key = _normalize_for_keys(t)
        if key:
            CANONICAL_NORM[key] = t
    try:
        _load_sim_model.cache_clear()
    except NameError:
        pass


def set_feature_names(names: List[str]):
    """(NEW) Configure global feature-name list from dataset config."""
    global FEATURE_NAMES, CANONICAL_FEATURE_NORM
    FEATURE_NAMES = list(dict.fromkeys(names or []))
    CANONICAL_FEATURE_NORM = {}
    for n in FEATURE_NAMES:
        key = _normalize_for_keys(n)
        if key:
            CANONICAL_FEATURE_NORM[key] = n
    try:
        _load_feature_vecs.cache_clear()
    except Exception:
        pass


# Default to biomedical dataset for backward compatibility in tests.
try:  # pragma: no cover - best effort import
    from tot.data.biomedical.graph_config import NODE_TYPES as _DEFAULT_NODE_TYPES
    set_node_types(_DEFAULT_NODE_TYPES)
except Exception:  # pragma: no cover
    set_node_types([])

# ---- similarity-based encoders --------------------------------------
_SIM_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
_SIM_THRESHOLD = 0.65  # >= 判为真实“节点类型”


@lru_cache(maxsize=1)
def _load_sim_model():
    """Load ST model once and encode NODE_TYPES."""
    if sentence_transformers is None:
        raise RuntimeError("sentence_transformers is required for type classification")
    model = sentence_transformers.SentenceTransformer(_SIM_MODEL_NAME)
    vecs = model.encode(NODE_TYPES, normalize_embeddings=True) if NODE_TYPES else np.zeros((0, 768), dtype="float32")
    return model, np.asarray(vecs, dtype="float32")


@lru_cache(maxsize=1)
def _load_feature_vecs():
    """(NEW) Encode FEATURE_NAMES with the same model."""
    model, _ = _load_sim_model()
    vecs = model.encode(FEATURE_NAMES, normalize_embeddings=True) if FEATURE_NAMES else np.zeros((0, 768), dtype="float32")
    return model, np.asarray(vecs, dtype="float32")


def _normalize(token: str) -> str | None:
    """Deprecated wrapper for backward-compatibility."""
    return _normalize_for_keys(token)


# ------ canonical normalization ------

def as_canonical(word: str) -> str | None:
    """Normalize and return canonical node type if known."""
    n = _normalize_for_keys(word)
    return CANONICAL_NORM.get(n)


# -------------------- lexical matching (NEW) --------------------

_WORD_SPLIT_RE = re.compile(r"[_\-\s]+")

def _tokenize_words(s: str) -> List[str]:
    s = unicodedata.normalize("NFKC", s).casefold().strip().replace("’", "'")
    return [w for w in _WORD_SPLIT_RE.split(s) if w]

def _lexical_match_score(query: str, target: str) -> float:
    """General-purpose lexical score using token Jaccard / subset / edit similarity."""
    q = _tokenize_words(query)
    t = _tokenize_words(target)
    if not q or not t:
        return 0.0
    set_q, set_t = set(q), set(t)
    jacc = len(set_q & set_t) / len(set_q | set_t)
    contain = 1.0 if set_q <= set_t else 0.0
    from difflib import SequenceMatcher
    s = SequenceMatcher(a=" ".join(q), b=" ".join(t)).ratio()
    return max(jacc, contain, s)


# -------------------- LLM fallback (unchanged) --------------------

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
    """LLM fallback for legacy tests (kept as-is)."""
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


# -------------------- main classifier (Feature-aware) --------------------

def classify_keywords(keywords: List[str]) -> Dict[str, List[str]]:
    """One-pass classification with Type + Feature support.

    Output stays backward-compatible:
      - "types": includes both real node-types and feature-names
      - "entities": everything else
    """
    model, type_vecs = _load_sim_model()
    f_model, feat_vecs = _load_feature_vecs()

    types_map: Dict[str, str] = {}
    features_map: Dict[str, str] = {}
    entities: List[str] = []

    T_TYPE = 0.65  # 与旧阈值一致：更像“节点类型”才进 types
    T_FEAT = 0.52  # 特征相对宽松一些（配合词法匹配）
    MARGIN = 0.05  # 特征相比类型的额外优势

    n_types = int(type_vecs.shape[0]) if isinstance(type_vecs, np.ndarray) else 0
    n_feats = int(feat_vecs.shape[0]) if isinstance(feat_vecs, np.ndarray) else 0

    for kw in keywords:
        kw_key = _normalize_for_keys(kw)
        if not kw_key:
            continue

        # 1) 直接规范化匹配（类型 / 特征）
        if kw_key in CANONICAL_NORM:
            types_map[kw] = CANONICAL_NORM[kw_key]
            continue
        if kw_key in CANONICAL_FEATURE_NORM:
            features_map[kw] = CANONICAL_FEATURE_NORM[kw_key]
            continue

        # 2) 语义匹配（类型 & 特征）
        v = model.encode(kw, normalize_embeddings=True)
        t_sim, best_t = 0.0, None
        if n_types:
            sims = type_vecs @ v
            idx = int(np.argmax(sims))
            t_sim = float(sims[idx])
            best_t = NODE_TYPES[idx]

        # 对特征用同一模型；如同一实例，直接复用 v
        fv = v if (f_model is model) else f_model.encode(kw, normalize_embeddings=True)
        f_sim, best_f = 0.0, None
        if n_feats:
            fsims = feat_vecs @ fv
            fidx = int(np.argmax(fsims))
            f_sim = float(fsims[fidx])
            best_f = FEATURE_NAMES[fidx]

        # 3) 词法兜底（仅特征侧）
        f_lex, f_lex_best = 0.0, None
        if n_feats:
            scores = [(nm, _lexical_match_score(kw, nm)) for nm in FEATURE_NAMES]
            if scores:
                f_lex_best, f_lex = max(scores, key=lambda x: x[1])

        # 4) 判定：优先给“特征”一个通道（语义 or 词法）
        if ((f_sim >= T_FEAT and (f_sim >= t_sim + MARGIN)) or (f_lex >= 0.60)) and (best_f or f_lex_best):
            features_map[kw] = best_f if (f_sim >= T_FEAT and f_sim >= f_lex and best_f) else (f_lex_best or best_f)
            continue

        # 其次看是否像“节点类型”
        if t_sim >= T_TYPE and best_t:
            types_map[kw] = best_t
            continue

        # 否则落入实体
        entities.append(kw)

    # ---- collate outputs ----
    out_types = sorted(set(list(types_map.values()) + list(features_map.values())))
    canon_type_set = {_normalize_for_keys(t) for t in out_types if t}
    out_entities = [e for e in entities if _normalize_for_keys(e) not in canon_type_set]

    return {"types": out_types, "entities": out_entities}



