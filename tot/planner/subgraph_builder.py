# subgraph_builder.py  (v2.1: predicate‑agnostic, robust type token check, skip illegal edges)
# ===========================================================================================
"""
Turn extracted relations into a minimal subgraph JSON (predicate-agnostic).

Key behaviors
-------------
* Ignore the predicate string during validation.
  Accept an edge iff the (src_type, dst_type) pair exists in graph_cfg.TYPE_CONSTRAINTS
  (treated as undirected: either direction qualifies).
* Every constant becomes an anchor. Every node-type token becomes a variable ('*').
* If a type token's case differs (e.g. 'compound'), we normalize it via NODETYPE_KEYWORDS.

Inputs (caller must provide)
----------------------------
relations        : List[List[str]]   # e.g. [["Compound","treats","malaria"], ...]
graph_cfg        : module/dict exposing NODE_TYPES, TYPE_CONSTRAINTS, NODETYPE_KEYWORDS (optional)
type_classifier  : callable(keywords:list[str]) -> {"types":[...], "entities":[...]}
entity_resolver  : callable(entity_tokens:list[str], retriever, question:str) -> {token:[node_type,...]}
retriever        : any (forwarded to entity_resolver)
original_question: str  (optional, forwarded to entity_resolver)

Output
------
dict with keys:
  {
    "nodes":   [ {id, name, type, ...}, ... ],
    "edges":   [ [src_id, dst_id, raw_predicate], ... ],
    "anchors": [ node_id, ... ]
  }
"""

import re
import unicodedata
import logging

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


# ------------- main --------------------
def build_subgraph(relations,
                   graph_cfg,
                   type_classifier,
                   entity_resolver,
                   *,
                   retriever=None,
                   original_question=""):

    # -- load config facets (module or dict-like) --------------------------------
    node_types = getattr(graph_cfg, "NODE_TYPES", [])
    type_constraints = getattr(graph_cfg, "TYPE_CONSTRAINTS", {})
    # allow NODETYPE_KEYWORDS to be absent; derive from NODE_TYPES if needed
    node_kw = getattr(graph_cfg, "NODETYPE_KEYWORDS", {t.lower() for t in node_types})
    # lower -> canonical type name
    canon_by_lower = {t.lower(): t for t in node_types}

    # 1) collect raw tokens (subjects & objects only; caller should have flattened any list objects)
    tokens = {w for s, _, o in relations for w in (s, o)}

    # 2) split into type tokens vs entity tokens
    #    (A) classifier gives us what types are present (canonical names)
    kw_label = type_classifier(list(tokens))
    classifier_type_set = set(kw_label.get("types", []))

    #    (B) robust token->type mapping using NODETYPE_KEYWORDS (case-insensitive)
    tok2var_type = {}      # token -> canonical type (for variable nodes)
    entity_tokens = set()  # tokens that are not recognized as node-type names

    for tok in tokens:
        low = tok.lower().strip()
        if low in node_kw:
            # normalize to canonical spelling from NODE_TYPES
            tp = canon_by_lower.get(low)
            if not tp:
                # extremely defensive: shouldn't happen if node_kw derived from node_types
                logger.warning("[subgraph_builder] Type keyword '%s' not in canonical map; keeping raw token", tok)
                tp = tok
            tok2var_type[tok] = tp
        elif tok in classifier_type_set:
            # token already equals a canonical type name reported by classifier
            tok2var_type[tok] = tok
        else:
            entity_tokens.add(tok)

    # 3) resolve entities → candidate types (constants will become anchors)
    ent2types = {}
    if entity_tokens:
        try:
            ent2types = entity_resolver(
                list(entity_tokens),
                retriever=retriever,
                question=original_question,
            ) or {}
        except Exception as e:
            logger.warning("[subgraph_builder] entity_resolver failed: %s; falling back to Unknown", e)
            ent2types = {}

    # 4) create nodes
    nodes = {}
    anchors = []
    for tok in tokens:
        if tok in tok2var_type:  # variable (node-type token)
            tp = tok2var_type[tok]           # canonical type name
            nid = f"{_abbr(tp)}:*"
            nodes[tok] = dict(
                id=nid, name=tok, type=f"{tp}*", is_variable=True
            )
        else:                    # constant → anchor
            tp = (ent2types.get(tok) or ["Unknown"])[0]
            nid = f"{_abbr(tp)}:{_slug(tok)}"
            nodes[tok] = dict(
                id=nid, name=tok, type=tp, alias_type=tp, is_anchor=True
            )
            anchors.append(nid)

    # 5) build an undirected lookup of legal type pairs (predicate-agnostic)
    legal_pairs = set()
    for _, triples in type_constraints.items():
        for triple in triples:  # e.g. "Compound-treats-Disease"
            try:
                a, _, b = triple.split("-", 2)
                legal_pairs.add((a, b))
                legal_pairs.add((b, a))  # treat as undirected for validation
            except Exception:
                logger.warning("[subgraph_builder] Malformed constraint triple: %r", triple)

    # 6) validate edges ignoring predicate string; warn & skip if illegal
    edges = []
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

    # 7) assemble output
    return {
        "nodes":   list(nodes.values()),
        "edges":   edges,
        "anchors": anchors
    }
