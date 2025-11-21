"""Rule-based relation aliasing utilities for schema noising.

The helpers here are intentionally lightweight and reversible:
- Each mode is a deterministic function over the canonical relation string.
- Aliases are injected only when they remain single-valued (alias -> canonical).
- A small loader is provided to recover alias->canonical maps from saved JSON.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def alias_prop_only(rel: str) -> str:
    """Keep only the last segment, e.g., film.film.director -> director."""
    return str(rel).split(".")[-1]


def alias_shorten(rel: str) -> str:
    """
    Shorten into domain + prop, e.g., film.film.director -> film_director.
    Falls back to replacing '.' with '_' when domains are missing.
    """
    parts = str(rel).split(".")
    if len(parts) >= 3:
        return f"{parts[0]}_{parts[-1]}"
    if len(parts) == 2:
        return f"{parts[0]}_{parts[1]}"
    return str(rel).replace(".", "_")


def alias_nl_style(rel: str) -> str:
    """Prefix with a light verb stub, e.g., director -> has_director."""
    return f"has_{alias_prop_only(rel)}"


def alias_dbpedia_style(rel: str) -> str:
    """Add a dbo:-style namespace prefix."""
    return f"dbo:{alias_prop_only(rel)}"


_ALIAS_FUNCS = {
    "prop_only": alias_prop_only,
    "short": alias_shorten,
    "nl": alias_nl_style,
    "dbpedia": alias_dbpedia_style,
}


@dataclass
class RelationAliasMapper:
    """
    Deterministic, single-mode alias map.
    - rel2alias: canonical -> alias
    - alias2rel: alias -> canonical (injective)
    """

    mode: str = "canonical"
    rel2alias: Dict[str, str] = field(default_factory=dict)
    alias2rel: Dict[str, str] = field(default_factory=dict)
    collisions: Dict[str, List[str]] = field(default_factory=dict)

    @staticmethod
    def _alias_for(
        rel: str,
        mode: str,
        *,
        rel2id: Optional[Dict[str, str]] = None,
        order_index: Optional[int] = None,
        id_prefix: str = "r",
    ) -> str:
        clean = str(rel)
        if mode == "canonical":
            return clean
        if mode == "id":
            if rel2id and clean in rel2id:
                return str(rel2id[clean])
            if order_index is not None:
                return f"{id_prefix}{order_index + 1:05d}"
            return f"{id_prefix}{hash(clean) & 0xFFFFFFFF:08x}"
        func = _ALIAS_FUNCS.get(mode)
        if func is None:
            raise ValueError(f"Unknown alias mode: {mode}")
        return func(clean)

    @classmethod
    def build(
        cls,
        relations: Iterable[str],
        *,
        mode: str = "canonical",
        rel2id: Optional[Dict[str, str]] = None,
        id_prefix: str = "r",
    ) -> "RelationAliasMapper":
        uniq: List[str] = []
        seen = set()
        for rel in relations:
            s = str(rel or "").strip()
            if not s or s in seen:
                continue
            uniq.append(s)
            seen.add(s)

        rel2alias: Dict[str, str] = {}
        alias2rel: Dict[str, str] = {}
        collisions: Dict[str, List[str]] = {}

        for idx, rel in enumerate(sorted(uniq)):
            alias = cls._alias_for(rel, mode, rel2id=rel2id, order_index=idx, id_prefix=id_prefix)
            alias = str(alias or "").strip() or rel
            existing = alias2rel.get(alias)
            if existing is not None and existing != rel:
                collisions.setdefault(alias, []).append(rel)
                alias = rel  # fall back to canonical on collision
            rel2alias[rel] = alias
            alias2rel.setdefault(alias, rel)

        if not rel2alias:
            rel2alias = {r: r for r in uniq}
        if not alias2rel:
            alias2rel = {r: r for r in uniq}

        return cls(mode=mode, rel2alias=rel2alias, alias2rel=alias2rel, collisions=collisions)

    def alias_rel(self, rel: str) -> str:
        return self.rel2alias.get(str(rel), str(rel))

    def canonical_rel(self, alias: str) -> str:
        return self.alias2rel.get(str(alias), str(alias))

    def action_to_alias(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """Return a copy with args.rel rewritten to its alias (if present)."""
        if not isinstance(action, dict) or self.mode == "canonical":
            return action
        args = action.get("args")
        if not isinstance(args, dict) or "rel" not in args:
            return action
        out = copy.deepcopy(action)
        args_copy = dict(out.get("args") or {})
        args_copy["rel"] = self.alias_rel(args_copy.get("rel"))
        out["args"] = args_copy
        return out

    def text_to_alias(self, text: Any) -> Any:
        """Lightweight textual replacement of canonical relation tokens."""
        if not isinstance(text, str) or self.mode == "canonical":
            return text
        out = text
        # Replace longer relation names first to avoid partial shadowing.
        for canon, alias in sorted(self.rel2alias.items(), key=lambda kv: len(kv[0]), reverse=True):
            if canon == alias or not canon:
                continue
            pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(canon)}(?![A-Za-z0-9_])")
            out = pattern.sub(alias, out)
        return out


def build_alias_mappers(
    relations: Iterable[str],
    modes: Iterable[str],
    *,
    rel2id: Optional[Dict[str, str]] = None,
    id_prefix: str = "r",
) -> Dict[str, RelationAliasMapper]:
    """Build one mapper per mode (deduplicated, deterministic ordering)."""
    uniq_modes = []
    seen = set()
    for m in modes:
        key = str(m).strip()
        if not key or key in seen:
            continue
        uniq_modes.append(key)
        seen.add(key)
    return {
        mode: RelationAliasMapper.build(relations, mode=mode, rel2id=rel2id, id_prefix=id_prefix)
        for mode in uniq_modes
    }


def load_alias_inverse_map(path: str | Path, mode: Optional[str] = None) -> Dict[str, str]:
    """
    Load alias->canonical mapping from a saved JSON produced by the SFT generator.
    If `mode` is provided, only that sub-map is used; otherwise all are merged.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tables = data.get("tables") or {}
    alias2rel: Dict[str, str] = {}
    if mode and mode in tables:
        alias2rel.update(tables[mode].get("alias2rel", {}))
    else:
        for tbl in tables.values():
            alias2rel.update(tbl.get("alias2rel", {}))
    for rel in data.get("relations", []):
        rel_s = str(rel)
        alias2rel.setdefault(rel_s, rel_s)
    return {str(k): str(v) for k, v in alias2rel.items() if v}


__all__ = [
    "RelationAliasMapper",
    "alias_prop_only",
    "alias_shorten",
    "alias_nl_style",
    "alias_dbpedia_style",
    "build_alias_mappers",
    "load_alias_inverse_map",
]
