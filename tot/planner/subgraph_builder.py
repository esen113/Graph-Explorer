# subgraph_builder.py  (v2.3: predicate‑agnostic + multi-type disambiguation)
# ===========================================================================================
"""
Turn extracted relations into a minimal, schema-valid subgraph JSON (predicate-agnostic).

Enhancements in this version
----------------------------
1) Robust type-token detection:
   - Use graph_cfg.NODETYPE_KEYWORDS (case-insensitive) to recognize type tokens
     and normalize to canonical spelling in graph_cfg.NODE_TYPES.
2) Predicate-agnostic validation:
   - We ignore the predicate string entirely when validating edges.
   - An edge is accepted iff (src_type, dst_type) is a legal type pair
     induced from graph_cfg.TYPE_CONSTRAINTS. Direction is treated as undirected.
3) Multi-type entity disambiguation:
   - entity_resolver(token) may return multiple candidate node types for the same constant.
   - We try all type-combinations up to 'max_combo' (configurable), score each by
     how many relations become valid, pick the best. If combinations explode, fall back
     to a greedy local scoring that still prefers legal pairs with already-decided neighbors.
4) Illegal edges never crash the batch:
   - We log warnings and skip the specific edges.

Inputs (caller must provide)
----------------------------
relations        : List[List[str]]   # [["Compound","treats","malaria"], ...]
graph_cfg        : module/dict exposing NODE_TYPES, TYPE_CONSTRAINTS, NODETYPE_KEYWORDS (optional)
type_classifier  : callable(keywords:list[str]) -> {"types":[...], "entities":[...]}
entity_resolver  : callable(entity_tokens:list[str], retriever, question:str) -> {token:[node_type,...]}
retriever        : any   (forwarded to entity_resolver)
original_question: str   (optional, forwarded to entity_resolver)
max_combo        : int   (optional, cap for exhaustive disambiguation; default 2048)

Output
------
dict with keys:
  {
    "nodes":   [ {id, name, type, ...}, ... ],
    "edges":   [ [src_id, dst_id, raw_predicate], ... ],
    "anchors": [ node_id, ... ]
  }
"""

from __future__ import annotations
import re
import unicodedata
import logging
import itertools
from typing import Dict, List, Tuple, Set

logger = logging.getLogger("tot.planner.subgraph_builder")


# ---------------- util -----------------
def _slug(txt: str) -> str:
    """Lower‑case snake slug; dataset‑agnostic."""
    norm = unicodedata.normalize("NFKD", txt)
    norm = re.sub(r"[^\w\s\-]", "", norm, flags=re.A)
    return re.sub(r"\s+", "_", norm.strip().lower())


def _abbr(tp: str) -> str:
    """Short prefix from a canonical node type: 'Compound' -> 'cmp', 'Biological Process' -> 'bp'."""
    parts = tp.split()
    return (parts[0][:3] if len(parts) == 1 else "".join(p[0] for p in parts)).lower()


def _build_legal_pairs(type_constraints) -> Set[Tuple[str, str]]:
    """Induce an undirected set of legal type-pairs from TYPE_CONSTRAINTS (predicate-agnostic)."""
    legal_pairs: Set[Tuple[str, str]] = set()
    for _, triples in (type_constraints or {}).items():
        for triple in triples:  # e.g. "Compound-treats-Disease"
            try:
                a, _, b = triple.split("-", 2)
                legal_pairs.add((a, b))
                legal_pairs.add((b, a))
            except Exception:
                logger.warning("[subgraph_builder] Malformed constraint triple: %r", triple)
    return legal_pairs


def _canon_token(x):
    if x is None:
        return ""
    if isinstance(x, (list, tuple, set)):
        return " ".join(map(str, x))
    return str(x)


# ------------- main --------------------
def build_subgraph(relations: List[List[str]],
                   graph_cfg,
                   type_classifier,
                   entity_resolver,
                   *,
                   retriever=None,
                   original_question: str = "",
                   max_combo: int = 2048) -> Dict:
    """
    Build a subgraph with variable/anchor nodes and validated edges (predicate-agnostic),
    disambiguating multi-typed constants by trying type combinations up to 'max_combo'.
    """

    # --- normalize relation triples to (str, str, str)
    norm_relations = []
    for t in relations:
        if isinstance(t, dict):
            s = t.get("s") or t.get("subj") or t.get("subject")
            r = t.get("r") or t.get("rel") or t.get("predicate")
            o = t.get("o") or t.get("obj") or t.get("object")
        else:
            if not isinstance(t, (list, tuple)) or len(t) != 3:
                raise TypeError(f"Bad relation triple: {t!r}")
            s, r, o = t
        norm_relations.append((_canon_token(s), _canon_token(r), _canon_token(o)))
    relations = norm_relations

    # -- load config facets (module or dict-like) --------------------------------
    node_types = getattr(graph_cfg, "NODE_TYPES", [])
    type_constraints = getattr(graph_cfg, "TYPE_CONSTRAINTS", {})
    # allow NODETYPE_KEYWORDS to be absent; derive from NODE_TYPES if needed
    node_kw = getattr(graph_cfg, "NODETYPE_KEYWORDS", {t.lower() for t in node_types})
    # lower -> canonical type name
    canon_by_lower = {t.lower(): t for t in node_types}

    # Precompute legal undirected pairs, predicate-agnostic
    legal_pairs = _build_legal_pairs(type_constraints)

    # 1) collect raw tokens (subjects & objects only; caller should have flattened list objects)
    tokens: Set[str] = {w for s, _, o in relations for w in (s, o)}

    # 2) split into type tokens vs entity tokens (robust)
    #    (A) classifier reports canonical type names present
    kw_label = type_classifier(list(tokens)) or {}
    classifier_type_set = set(kw_label.get("types", []))

    #    (B) robust token->type mapping using NODETYPE_KEYWORDS (case-insensitive)
    tok2var_type: Dict[str, str] = {}   # token -> canonical type (for variable nodes)
    entity_tokens: Set[str] = set()     # tokens not recognized as node-type names

    for tok in tokens:
        low = tok.lower().strip()
        if low in node_kw:
            # normalize to canonical spelling from NODE_TYPES
            tp = canon_by_lower.get(low)
            if not tp:
                logger.warning("[subgraph_builder] Type keyword '%s' not in canonical map; keeping raw token", tok)
                tp = tok
            tok2var_type[tok] = tp
        elif tok in classifier_type_set:
            # token already equals a canonical type name reported by classifier
            tok2var_type[tok] = tok
        else:
            entity_tokens.add(tok)

    # 3) resolve entities → candidate types (constants will become anchors)
    ent_meta = {}
    if entity_tokens:
        try:
            ent_meta = entity_resolver(
                list(entity_tokens),
                retriever=retriever,
                question=original_question,
            ) or {}
        except Exception as e:
            logger.warning("[subgraph_builder] entity_resolver failed: %s; falling back to Unknown", e)
            ent_meta = {}

    def _pick_real_id(tok: str, chosen_type: str):
        try:
            cands = getattr(ent_meta, "by_type", {}).get(tok, {}).get(chosen_type, [])
            return cands[0]["id"] if cands else None
        except Exception:
            return None

    # Normalize resolver output; fallback to ["Unknown"] if empty/missing
    ent2types_all: Dict[str, List[str]] = {}
    for tok in entity_tokens:
        cands = ent_meta.get(tok) or ["Unknown"]
        # keep canonical casing when possible
        ent2types_all[tok] = [canon_by_lower.get(t.lower(), t) for t in cands]

    # ==== 3.5) multi-type disambiguation (constants) ============================
    # Split constants into fixed vs ambiguous
    fixed_types_map: Dict[str, str] = {}         # token -> chosen type (single)
    ambiguous_map: Dict[str, List[str]] = {}     # token -> list of candidate types

    for tok, cands in ent2types_all.items():
        uniq = list(dict.fromkeys(cands))  # de-dup, keep order
        if len(uniq) <= 1:
            fixed_types_map[tok] = uniq[0]
        else:
            ambiguous_map[tok] = uniq

    # Helper: score a full assignment (fixed + choices for ambiguous) by
    #         number of relations whose type-pair becomes legal.
    def _score_assignment(assign_const_type: Dict[str, str]) -> int:
        score = 0
        for subj, _pred, obj in relations:
            # decide src/dst types in this assignment
            if subj in tok2var_type:   # variable token
                s_tp = tok2var_type[subj]
            else:                      # constant token
                s_tp = assign_const_type.get(subj, fixed_types_map.get(subj, "Unknown"))

            if obj in tok2var_type:
                o_tp = tok2var_type[obj]
            else:
                o_tp = assign_const_type.get(obj, fixed_types_map.get(obj, "Unknown"))

            if (s_tp, o_tp) in legal_pairs:
                score += 1
        return score

    # Exhaustive search if feasible
    chosen_for_amb: Dict[str, str] = {}
    if ambiguous_map:
        amb_keys = list(ambiguous_map.keys())
        # precompute number of combinations
        total_combo = 1
        for k in amb_keys:
            total_combo *= max(1, len(ambiguous_map[k]))

        if total_combo <= max_combo:
            best_score = -1
            best_choice = None
            for combo in itertools.product(*[ambiguous_map[k] for k in amb_keys]):
                assign = dict(zip(amb_keys, combo))
                sc = _score_assignment(assign)
                if sc > best_score:
                    best_score, best_choice = sc, assign
            chosen_for_amb = best_choice or {}
            logger.debug("[subgraph_builder] exhaustive disambiguation: combos=%d best_score=%d",
                         total_combo, best_score)
        else:
            # Greedy fallback: decide one token at a time using local gain
            logger.warning("[subgraph_builder] combos=%d exceed max_combo=%d; using greedy fallback",
                           total_combo, max_combo)
            chosen_for_amb = {}
            decided = set()
            # simple order: by degree in relations (how many times token appears)
            deg = {tok: 0 for tok in ambiguous_map}
            for s, _, o in relations:
                if s in deg: deg[s] += 1
                if o in deg: deg[o] += 1
            for tok in sorted(ambiguous_map, key=lambda x: -deg[x]):
                best_c, best_c_score = None, -1
                for c in ambiguous_map[tok]:
                    # temporary assignment with what we have decided so far
                    tmp = dict(chosen_for_amb)
                    tmp[tok] = c
                    sc = _score_assignment(tmp)
                    if sc > best_c_score:
                        best_c, best_c_score = c, sc
                chosen_for_amb[tok] = best_c

    # Merge fixed + chosen ambiguous
    const_type_choice: Dict[str, str] = dict(fixed_types_map)
    const_type_choice.update(chosen_for_amb)

    chosen_ids: Dict[str, str] = {}
    for tok in entity_tokens:
        tp = const_type_choice.get(tok)
        if tp:
            rid = _pick_real_id(tok, tp)
            if rid:
                chosen_ids[tok] = rid

    # 4) create nodes (variables + constants-as-anchors with chosen types)
    nodes: Dict[str, Dict] = {}
    anchors: List[str] = []
    for tok in tokens:
        if tok in tok2var_type:  # variable (node-type token)
            tp = tok2var_type[tok]           # canonical type name
            nid = f"{_abbr(tp)}:*"
            nodes[tok] = dict(
                id=nid, name=tok, type=f"{tp}*", is_variable=True
            )
        else:                     # constant
            tp = const_type_choice.get(tok, "Unknown")
            nid = chosen_ids.get(tok)
            if not nid:
                nid = f"{_abbr(tp)}:{_slug(tok)}"
            name = tok
            gi = getattr(retriever, "graph_index", None)
            if gi and nid in gi:
                feats = gi[nid].get("features", {})
                name = feats.get("name") or gi[nid].get("name") or tok
            nodes[tok] = dict(
                id=nid, name=name, type=tp, alias_type=tp, is_anchor=tok in entity_tokens
            )
            if nid in chosen_ids.values():
                anchors.append(nid)

    # 5) validate edges ignoring predicate string; warn & skip if illegal
    edges: List[List[str]] = []
    for subj, pred, obj in relations:
        s_node, o_node = nodes.get(subj), nodes.get(obj)
        if s_node is None or o_node is None:
            logger.warning("[subgraph_builder] Missing node for edge (%r, %r, %r); skipping", subj, pred, obj)
            continue

        s_tp = s_node["type"].rstrip("*")
        o_tp = o_node["type"].rstrip("*")

        if (s_tp, o_tp) not in legal_pairs:
            logger.warning("[subgraph_builder] Illegal type pair (ignored): %s – %s  for edge (%r, %r, %r)",
                           s_tp, o_tp, subj, pred, obj)
            continue

        # keep raw predicate as-is; later components may normalize/flip it
        edges.append([s_node["id"], o_node["id"], pred])

    # 6) assemble output
    return {
        "nodes":   list(nodes.values()),
        "edges":   edges,
        "anchors": anchors
    }

