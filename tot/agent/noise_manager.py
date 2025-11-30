# -*- coding: utf-8 -*-
"""
NoiseManager
------------

Utility for injecting structured noise into GraphAgent executions. The manager
follows a three phase pipeline:

1. ``prepare_noise_material`` — collect contextual signals (current plan step,
   entity hints, graph neighbourhoods) and build a reusable noise element pool.
2. ``build_noise_actions``     — map the material into actionable specs that
   describe how a future action should be perturbed.
3. ``render_noise_observation`` / ``inject`` — materialise noisy observations,
   either by fabricating a full hallucinated response or by weaving noise into a
   genuine graph result.

The manager keeps a per-signature cache so GraphAgent can short‑circuit actual
execution when a noise spec wants to bypass the graph. All book‑keeping is
exposed via ``consume_step_info`` so environments can shape rewards purely from
``info["noise"]`` without touching agent internals.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _clamp_prob(val: float) -> float:
    try:
        return max(0.0, min(float(val), 1.0))
    except Exception:
        return 0.0


def _canon_action_name(name: Any) -> str:
    if not isinstance(name, str):
        return ""
    base = name.strip()
    if base in {"ForwardHop", "ReverseHop"}:
        return "Hop"
    return base


def _safe_lower(val: Any) -> str:
    return str(val).strip().lower()


@dataclass
class NoiseElement:
    node_id: str
    name: str = ""
    node_type: str = ""
    relations: List[str] = field(default_factory=list)
    features: List[str] = field(default_factory=list)
    feature_values: Dict[str, Any] = field(default_factory=dict)
    label: str = ""
    score: float = 0.0

    def to_preview(self) -> Dict[str, Any]:
        return {
            "id": self.node_id,
            "name": self.name,
            "node_type": self.node_type,
            "relations": self.relations[:8],
            "features": self.features[:8],
            "label": self.label,
        }


@dataclass
class NoiseActionSpec:
    action_name: str
    phase: str
    step_idx: Optional[int]
    step_uid: Optional[str]
    noise_type: str
    skip_graph: bool = False
    mask_real: bool = False
    reveal_step: Optional[int] = None
    cover_fields: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    element: Optional[NoiseElement] = None
    relation: Optional[str] = None
    feature: Optional[str] = None
    signature: Optional[str] = None
    triggered: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)

    def accept(self, action: Dict[str, Any]) -> bool:
        if not isinstance(action, dict):
            return False
        return _canon_action_name(action.get("name")) == self.action_name


@dataclass
class NoiseChainSpec:
    """Light-weight description of a single noisy branch over the GT plan.

    The chain is defined in terms of planner step indices (0-based).
    """

    start_step: int                 # index k in plan_linear
    length: int                     # L >= 1, number of hops in the noisy branch (including tail)
    expose_mode: str                # "hard" | "strip" | "real" | "soft"
    expose_hint: bool               # whether to append an explicit hint when exposing
    rel_noise_for_steps: Dict[int, str]  # logical step index -> noisy relation id
    expose_error_block: Optional[str] = None  # optional pre-formatted error scaffold


class NoiseManager:
    """Coordinator for noise injection."""

    _DEFAULT_BUCKET_WEIGHTS: Dict[str, Dict[str, float]] = {
        "default": {"semantic": 0.45, "structural": 0.35, "random": 0.20},
        "node_feature": {"semantic": 0.40, "structural": 0.30, "random": 0.30},
    }

    def __init__(
        self,
        profile: Optional[Dict[str, Any]] = None,
        *,
        gfunc: Any = None,
        retriever: Any = None,
        stage_detector: Any = None,
        log_fn: Optional[Any] = None,
    ) -> None:
        self.profile = dict(profile or {})
        self.log = log_fn if callable(log_fn) else (lambda *args, **kwargs: None)

        seed = self.profile.get("seed")
        self.random = random.Random(seed)

        base_prob = self.profile.get("prob")
        if base_prob is None:
            base_prob = self.profile.get("ratio")
        if base_prob is None and self.profile.get("enabled") is True:
            base_prob = 1.0
        self._base_prob = _clamp_prob(base_prob or 0.0)

        per_kind_raw = self.profile.get("per_kind") or self.profile.get("kinds") or {}
        self._per_kind_prob: Dict[str, float] = {
            _safe_lower(k): _clamp_prob(v) for k, v in per_kind_raw.items()
        }

        self._bucket_weights_raw = self.profile.get("bucket_weights") or {}
        self._skip_conf = self.profile.get("skip_graph") or {}
        reward_cfg = self.profile.get("reward") or {}
        self._chain_len = int(self.profile.get("chain_len", 0) or 0)
        self._expose_mode = str(self.profile.get("expose_mode", "soft")).strip().lower() or "soft"
        self._expose_hint = bool(self.profile.get("expose_hint", False))
        self._difficulty_dist = self.profile.get("difficulty_dist") or {}
        self._difficulty_presets = self.profile.get("difficulty_presets") or {
            "easy": {
                "chain_len": [1, 2],
                "expose_mode": "real",
                "expose_hint": True,
                "skip_graph_prob": 0.2,
            },
            "hard": {
                "chain_len": [3, 5],
                "expose_mode": "soft",
                "expose_hint": False,
                "skip_graph_prob": 0.5,
            },
        }
        self._skip_graph_prob = float(self.profile.get("skip_graph_prob", 0.0) or 0.0)

        self.enabled = bool(self.profile) and (
            self._base_prob > 0.0 or any(p > 0.0 for p in self._per_kind_prob.values())
        )
        if self.profile.get("enabled") is False:
            self.enabled = False

        self._episode_cap = int(self.profile.get("max_per_episode", 1_000_000))
        self._fired_count = 0

        self.gfunc = None
        self.retriever = None
        self.detector = None
        self._supports_index = False
        self._all_node_ids: List[str] = []
        self._refresh_handles(gfunc=gfunc, retriever=retriever, stage_detector=stage_detector)

        self.question: str = ""
        self.entity_hint: Dict[str, Any] = {}
        self._plan_linear: List[Dict[str, Any]] = []
        self._plan_by_uid: Dict[str, Dict[str, Any]] = {}
        self._resolved_entities: Dict[str, Any] = {}
        self.reward_cfg = reward_cfg

        self._material_cache: Dict[str, Dict[str, Any]] = {}
        self._specs_by_step: Dict[str, List[NoiseActionSpec]] = {}
        self._step_idx_map: Dict[str, Optional[int]] = {}
        self._latest_step_key: Optional[str] = None

        self._active_specs: Dict[str, NoiseActionSpec] = {}
        self._events: Dict[str, Dict[str, Any]] = {}
        self._event_sequence: List[str] = []
        self._obs_cache: Dict[str, str] = {}
        # chain noise state: {"remaining": int, "mode": str, "hint": bool}
        self._chain_state: Optional[Dict[str, Any]] = None
        self._difficulty: Optional[str] = None
        self._rel_synonyms_path = self.profile.get("rel_synonyms_file") or "tot/ontology/fb_synonyms.jsonl"
        self._rel_synonyms: Dict[str, List[str]] = self._load_rel_synonyms(self._rel_synonyms_path)

    # ------------------------------------------------------------------ #
    # Public wiring
    # ------------------------------------------------------------------ #
    def _refresh_handles(self, *, gfunc: Any = None, retriever: Any = None, stage_detector: Any = None) -> None:
        if gfunc is not None:
            self.gfunc = gfunc
        if retriever is not None:
            self.retriever = retriever
        if stage_detector is not None:
            self.detector = stage_detector
        graph_index = getattr(self.gfunc, "graph_index", None)
        if isinstance(graph_index, dict):
            self._supports_index = True
            self._all_node_ids = list(graph_index.keys())
        else:
            self._supports_index = False
            self._all_node_ids = []

    def set_retriever(self, retriever: Any) -> None:
        self._refresh_handles(retriever=retriever)

    def attach_detector(self, detector: Any) -> None:
        self._refresh_handles(stage_detector=detector)

    def set_entity_hint(self, hint: Dict[str, Any]) -> None:
        self.entity_hint = dict(hint or {})

    def start_episode(self, question: str = "", plan_bundle: Optional[Dict[str, Any]] = None) -> None:
        self.question = question or ""
        self._fired_count = 0
        self._material_cache.clear()
        self._specs_by_step.clear()
        self._active_specs.clear()
        self._events.clear()
        self._event_sequence.clear()
        self._obs_cache.clear()
        self._latest_step_key = None
        self._chain_state = None
        self._difficulty = self._sample_difficulty()
        self._apply_difficulty_defaults()
        if plan_bundle:
            self.prepare_plan(plan_bundle.get("linear"), plan_bundle.get("resolved_entities"))

    def prepare_plan(
        self,
        plan_linear: Optional[Iterable[Dict[str, Any]]],
        resolved_entities: Optional[Dict[str, Any]],
    ) -> None:
        self._plan_linear = list(plan_linear or [])
        self._plan_by_uid = {str(st.get("uid")): st for st in self._plan_linear if st.get("uid") is not None}
        self._resolved_entities = dict(resolved_entities or {})

    # ------------------------------------------------------------------ #
    # Material & spec generation
    # ------------------------------------------------------------------ #
    def ensure_step_material(
        self,
        phase: str,
        step_ctx: Optional[Dict[str, Any]],
        *,
        state: Optional[Dict[str, Any]] = None,
        step_idx: Optional[int] = None,
    ) -> List[NoiseActionSpec]:
        if not self.enabled:
            return []
        if phase not in {"action", "reflection_action"}:
            return []
        if not isinstance(step_ctx, dict):
            return []
        key = self._make_step_key(step_ctx)
        self._latest_step_key = key
        self._step_idx_map[key] = step_idx
        if key in self._specs_by_step:
            return self._specs_by_step[key]

        material = self.prepare_noise_material(step_ctx, state=state, step_idx=step_idx)
        if not material:
            self._specs_by_step[key] = []
            return []

        specs = self.build_noise_actions(material, phase=phase, step_idx=step_idx)
        self._specs_by_step[key] = specs
        return specs

    def prepare_noise_material(
        self,
        step_ctx: Dict[str, Any],
        *,
        state: Optional[Dict[str, Any]] = None,
        step_idx: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        kind = _safe_lower(step_ctx.get("kind") or "")
        if kind not in {"retrieve", "hop", "node_feature", "node_feature_scan"}:
            return None

        anchor_id = None
        keyword = None
        target_relation = ""
        target_feature = ""
        target_type = step_ctx.get("produces_type") or step_ctx.get("output_type")

        if kind == "retrieve":
            retrieve_spec = step_ctx.get("retrieve") or {}
            anchor_id = retrieve_spec.get("anchor_id")
            keyword = retrieve_spec.get("keyword")
        elif kind == "hop":
            hop_spec = step_ctx.get("hop") or {}
            anchor_id = hop_spec.get("bind_from") or hop_spec.get("from")
            target_relation = hop_spec.get("rel") or hop_spec.get("relation") or ""
        elif kind in {"node_feature", "node_feature_scan"}:
            nf_spec = step_ctx.get("node_feature") or step_ctx.get("node_feature_scan") or {}
            anchor_id = nf_spec.get("from_set") or nf_spec.get("ids")
            target_feature = nf_spec.get("attr") or nf_spec.get("feature") or ""

        context = {
            "kind": kind,
            "question": self.question,
            "keyword": keyword,
            "target_relation": target_relation,
            "target_attr": target_feature,
            "target_type": target_type,
            "anchor_id": anchor_id,
            "step_uid": step_ctx.get("uid"),
            "step_idx": step_idx,
            "produces": step_ctx.get("produces"),
            "entity_hint": copy.deepcopy(self.entity_hint),
            "resolved_entities": copy.deepcopy(self._resolved_entities),
        }

        material_key = json.dumps(
            {
                "kind": kind,
                "anchor": anchor_id,
                "relation": target_relation,
                "type": target_type,
                "step": step_ctx.get("uid"),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        cached = self._material_cache.get(material_key)
        if cached:
            cached["context"] = context
            cached["state_snapshot"] = self._snapshot_state(state)
            return cached

        nodes = self._collect_noise_nodes(
            anchor_id=anchor_id,
            target_type=target_type,
            state=state,
        )
        relations = self._collect_noise_relations(
            anchor_id=anchor_id,
            target_relation=target_relation,
        )
        features = self._collect_noise_features(
            anchor_id=anchor_id,
            state=state,
        )

        material = {
            "kind": kind,
            "context": context,
            "nodes": nodes,
            "relations": relations,
            "features": features,
            "state_snapshot": self._snapshot_state(state),
        }
        self._material_cache[material_key] = material
        return material

    def build_noise_actions(
        self,
        material: Dict[str, Any],
        *,
        phase: str,
        step_idx: Optional[int] = None,
    ) -> List[NoiseActionSpec]:
        kind = material.get("kind")
        if kind is None:
            return []
        action_name = self._map_kind_to_action(kind)
        if not action_name:
            return []

        if self._episode_cap and self._fired_count >= self._episode_cap:
            return []

        nodes: Dict[str, List[NoiseElement]] = material.get("nodes", {})
        available_buckets = [b for b, vals in nodes.items() if vals]
        if not available_buckets:
            return []

        # Prefer semantic bucket when we want GT-adjacent ambiguity.
        bucket = "semantic" if "semantic" in available_buckets else self._choose_bucket(kind, available_buckets)
        elements = nodes.get(bucket, [])
        if not elements:
            return []

        relations = material.get("relations", {})
        features = material.get("features", {})

        relation = None
        if action_name == "Hop":
            target_rel = material.get("context", {}).get("target_relation")
            rel_candidates: List[str] = []
            for key in ("semantic", bucket, "structural", "random"):
                rel_candidates.extend(relations.get(key) or [])
            rel_candidates = sorted(set(rel_candidates))
            if rel_candidates:
                relation = self._pick_synonym_rel(target_rel, rel_candidates)
            if relation is None and rel_candidates:
                relation = self._pick_similar_rel(target_rel, rel_candidates)
            # Avoid non-ambiguous/no-op noise
            if target_rel and (not relation or relation == target_rel):
                return []

        feature = None
        if action_name == "NodeFeature":
            target_feat = (material.get("context", {}) or {}).get("target_attr") or (material.get("context", {}) or {}).get("target_feature")
            feat_candidates: List[str] = []
            for key in ("semantic", bucket, "structural", "random"):
                feat_candidates.extend(features.get(key) or [])
            feat_candidates = sorted(set(feat_candidates))
            if feat_candidates:
                feature = self._pick_similar_feat(target_feat, feat_candidates)
            if target_feat and (not feature or feature == target_feat):
                return []

        # Pick an element, preferring one that is actually reachable via the alt relation/feature.
        element: Optional[NoiseElement] = None
        anchor_id = material.get("context", {}).get("anchor_id")
        if action_name == "Hop" and anchor_id and relation:
            alt_nodes = self._neighbors_for_relation(anchor_id, relation)
            if alt_nodes:
                nid = self.random.choice(alt_nodes)
                element = self._make_element_from_graph(str(nid), label=bucket)
        if element is None:
            element = self.random.choice(elements)

        skip_graph = self._should_skip(kind, bucket)
        reveal_step = self._compute_reveal_step(step_idx)

        spec = NoiseActionSpec(
            action_name=action_name,
            phase=phase,
            step_idx=step_idx,
            step_uid=material.get("context", {}).get("step_uid"),
            noise_type=bucket,
            skip_graph=skip_graph,
            reveal_step=reveal_step,
            cover_fields=(["relations"] if action_name == "Hop" else ["features"] if action_name == "NodeFeature" else ["nodes"]),
            context=material.get("context", {}),
            element=element,
            relation=relation,
            feature=feature,
            meta={
                "kind": kind,
                "prob": self._prob_for_kind(kind),
                "anchor_id": material.get("context", {}).get("anchor_id"),
                "target_relation": material.get("context", {}).get("target_relation"),
                "target_feature": (material.get("context", {}) or {}).get("target_attr"),
            },
        )
        return [spec]

    # ------------------------------------------------------------------ #
    # Matching & rendering
    # ------------------------------------------------------------------ #
    def match(
        self,
        action: Dict[str, Any],
        *,
        phase: str,
        signature: str,
        state: Optional[Dict[str, Any]] = None,
        val_extra: Optional[Dict[str, Any]] = None,
        step_idx: Optional[int] = None,
    ) -> Optional[NoiseActionSpec]:
        if not self.enabled:
            return None
        if not isinstance(action, dict):
            return None
        step_key = self._latest_step_key
        specs = self._specs_by_step.get(step_key) or []
        chain_active = bool(self._chain_state and self._chain_state.get("remaining", 0) > 0)
        for spec in specs:
            if spec.triggered:
                continue
            if not spec.accept(action):
                continue
            force_chain = chain_active
            if not (force_chain or self._should_fire(spec)):
                continue
            spec.triggered = True
            spec.signature = signature
            self._active_specs[signature] = spec
            self._fired_count += 1
            # chain handling
            expose_flag = False
            mode_now = self._expose_mode
            hint_now = self._expose_hint
            chain_pos = 0
            chain_total = self._chain_len if self._chain_len > 0 else 1
            if force_chain:
                chain_pos = int(self._chain_state.get("pos", 0)) + 1
                self._chain_state["remaining"] = max(
                    0, int(self._chain_state.get("remaining", 0) or 0) - 1
                )
                expose_flag = self._chain_state["remaining"] <= 0
                mode_now = self._chain_state.get("mode", mode_now)
                hint_now = self._chain_state.get("hint", hint_now)
                chain_total = int(self._chain_state.get("total", chain_total))
                self._chain_state["pos"] = chain_pos
            elif self._chain_len > 0:
                # start a new chain
                remaining = max(0, self._chain_len - 1)
                self._chain_state = {
                    "remaining": remaining,
                    "mode": self._expose_mode,
                    "hint": self._expose_hint,
                    "pos": 0,
                    "total": self._chain_len,
                }
                expose_flag = remaining <= 0
                mode_now = self._expose_mode
                hint_now = self._expose_hint
            if expose_flag:
                spec.meta["chain_expose"] = True
                spec.meta["expose_mode"] = mode_now
                spec.meta["expose_hint"] = hint_now
                spec.meta["chain_pos"] = chain_pos
                spec.meta["chain_total"] = chain_total
                self._chain_state = None
            else:
                spec.meta["chain_expose"] = False
                spec.meta["expose_mode"] = mode_now
                spec.meta["expose_hint"] = hint_now
                spec.meta["chain_pos"] = chain_pos
                spec.meta["chain_total"] = chain_total

            # skip_graph mixing
            if self._skip_graph_prob > 0:
                roll = self.random.random()
                if roll < _clamp_prob(self._skip_graph_prob):
                    spec.skip_graph = True
            # For observation-only hop noise, keep real execution
            if spec.action_name == "Hop":
                spec.skip_graph = False

            self._register_event(spec, state=state, val_extra=val_extra)
            if spec.skip_graph:
                obs = self.render_noise_observation(spec, real_obs=None)
                if obs:
                    self._obs_cache[signature] = obs
                    self._update_event_observation(signature, obs)
            return spec
        return None

    def render_noise_observation(
        self,
        spec: NoiseActionSpec,
        real_obs: Optional[str],
        *,
        raw_obs: Optional[str] = None,
    ) -> str:
        if spec is None:
            return real_obs or ""
        expose = bool(spec.meta.get("chain_expose"))
        mode = str(spec.meta.get("expose_mode") or "soft").lower()
        hint_flag = bool(spec.meta.get("expose_hint"))

        def _with_hint(text: str) -> str:
            if not hint_flag:
                return text
            suffix = "\n[noise-ended: consider alternate path]"
            return (text or "") + suffix

        if expose:
            if mode == "real":
                return _with_hint(real_obs or "")
            if mode == "hard":
                base = "ERROR: dead_end\nNo promising relations; try another path."
                return _with_hint(base)
            if mode == "strip":
                tokens = []
                if spec.relation:
                    tokens.append(str(spec.relation))
                if spec.feature:
                    tokens.append(str(spec.feature))
                try:
                    if spec.element and getattr(spec.element, "node_id", None):
                        tokens.append(str(spec.element.node_id))
                except Exception:
                    pass
                stripped = self._strip_tokens_from_obs(real_obs or "", tokens)
                if stripped:
                    return _with_hint(stripped)
                # fallback to soft if stripping produced nothing useful
            # soft: 空心/轻提示
            if real_obs:
                # 仅保留头几行，移除 samples/registry，提示无进展
                lines = []
                for ln in (real_obs.splitlines() if real_obs else []):
                    if ln.strip().startswith(("Samples:", "Set Registry:", "Hop results", "Members")):
                        continue
                    lines.append(ln)
                    if len(lines) >= 3:
                        break
                base = "\n".join(lines).strip() or "Observation: no promising results; try another path."
            else:
                base = "Observation: no promising results; try another path."
            return _with_hint(base)

        if real_obs is None:
            return self._render_fake_observation(spec)
        return self._render_injected_observation(real_obs, spec, raw_obs=raw_obs)

    def inject(
        self,
        real_obs: str,
        spec: NoiseActionSpec,
        *,
        action: Optional[Dict[str, Any]] = None,
        state: Optional[Dict[str, Any]] = None,
        raw_obs: Optional[str] = None,
    ) -> str:
        text = self.render_noise_observation(spec, real_obs, raw_obs=raw_obs)
        if spec.signature:
            self._obs_cache[spec.signature] = text
            self._update_event_observation(spec.signature, text)
        if action is not None:
            ev = self._events.get(spec.signature or "")
            if ev is not None and action:
                ev.setdefault("action_snapshot", action)
        return text

    def pop_obs(self, signature: str) -> Optional[str]:
        obs = self._obs_cache.pop(signature, None)
        if obs is not None:
            return obs
        spec = self._active_specs.get(signature)
        if spec is None:
            return None
        obs = self._render_fake_observation(spec)
        self._update_event_observation(signature, obs)
        return obs

    def mark_recovery(self, step_idx: Optional[int]) -> None:
        if step_idx is None:
            return
        step_idx = int(step_idx)
        updated = False
        for sig in self._event_sequence:
            ev = self._events.get(sig)
            if not ev:
                continue
            if ev.get("step_idx") == step_idx and not ev.get("recovered"):
                ev["recovered"] = True
                ev["pending"] = True
                updated = True
        if updated:
            self.log("noise", f"step {step_idx} marked recovered")

    def consume_step_info(self) -> Optional[Dict[str, Any]]:
        pending = [
            self._events[sig]
            for sig in self._event_sequence
            if self._events.get(sig, {}).get("pending")
        ]
        if not pending:
            return None
        summary = {
            "entered": any(ev.get("entered") for ev in pending),
            "recovered": all(ev.get("recovered") for ev in pending if ev.get("entered")),
            "events": [self._serialize_event(ev) for ev in pending],
        }
        for ev in pending:
            ev["pending"] = False
        return summary

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _serialize_event(self, ev: Dict[str, Any]) -> Dict[str, Any]:
        data = {
            "signature": ev.get("signature"),
            "step_idx": ev.get("step_idx"),
            "step_uid": ev.get("step_uid"),
            "noise_type": ev.get("noise_type"),
            "phase": ev.get("phase"),
            "skip_graph": ev.get("skip_graph"),
            "reveal_step": ev.get("reveal_step"),
            "entered": ev.get("entered"),
            "recovered": ev.get("recovered"),
        }
        if "observation" in ev:
            data["observation"] = ev.get("observation")
        if "meta" in ev:
            data["meta"] = copy.deepcopy(ev.get("meta"))
        return data

    def _strip_tokens_from_obs(self, obs: str, tokens: List[str]) -> str:
        if not obs:
            return ""
        tokens = [str(t).strip().lower() for t in tokens if t and str(t).strip()]
        if not tokens:
            return obs
        lines = []
        for ln in obs.splitlines():
            low = ln.lower()
            if any(tok in low for tok in tokens):
                continue
            lines.append(ln)
        return "\n".join(lines).strip()

    # ------------------------------------------------------------------ #
    # SFT-oriented helpers: plan-level noise chains & text rewrites
    # ------------------------------------------------------------------ #
    def plan_noise_chains(self, clean_records: Iterable[Any]) -> List[NoiseChainSpec]:
        """Plan at most one noisy branch over a clean GT trajectory.

        Parameters
        ----------
        clean_records:
            Iterable of per-step records produced by the SFT generator. Each
            record is expected to expose at least:
              - ``plan_step``: the original planner step (dict with ``"kind"``)
              - ``step_no`` (optional): index in the planner; if absent we use
                the enumerate index.

        Returns
        -------
        List[NoiseChainSpec]
            Either empty (no chain) or a single chain spec.
        """
        if not self.enabled:
            return []

        records = list(clean_records or [])
        if not records:
            return []

        # Decide desired chain length (in hops). We treat a value <=1 as
        # "depth-2" (one GT hop + one noisy hop) for robustness.
        max_chain_len = int(self._chain_len or 0)
        if max_chain_len <= 1:
            max_chain_len = 2

        n = len(records)

        def _get_step(i: int) -> Tuple[int, Dict[str, Any], Any]:
            rec = records[i]
            step_no = getattr(rec, "step_no", i)
            step_ctx = getattr(rec, "plan_step", None)
            if step_ctx is None and isinstance(rec, dict):
                step_ctx = rec.get("plan_step") or rec.get("step")
            if not isinstance(step_ctx, dict):
                step_ctx = {}
            return int(step_no), step_ctx, rec

        # Helper to check whether planner step at i is a Hop step.
        def _is_hop(i: int) -> bool:
            _, step_ctx, _ = _get_step(i)
            kind = str(step_ctx.get("kind") or "").lower()
            return kind == "hop"

        # Helper to pick a noisy relation for a given Hop step.
        def _pick_noise_rel(i: int) -> Optional[str]:
            step_no, step_ctx, _ = _get_step(i)
            try:
                material = self.prepare_noise_material(step_ctx, state=None, step_idx=step_no)
                if not material:
                    return None
                specs = self.build_noise_actions(material, phase="action", step_idx=step_no)
            except Exception:
                return None
            if not specs:
                return None
            # Prefer the first spec that actually proposes an alternative relation.
            for spec in specs:
                rel = getattr(spec, "relation", None)
                if rel:
                    return str(rel)
            return None

        # 1) pick the earliest Hop step that has at least one more Hop after it
        start_idx: Optional[int] = None
        for i in range(n):
            if not _is_hop(i):
                continue
            if i + 1 >= n:
                continue
            if not _is_hop(i + 1):
                continue
            start_idx = i
            break

        if start_idx is None:
            return []

        # 2) grow the chain forward from start_idx+1 while we can find alt rels.
        body_max = min(max_chain_len - 1, n - start_idx - 1)
        rel_noise_for_steps: Dict[int, str] = {}
        body_indices: List[int] = []

        for offset in range(1, body_max + 1):
            j = start_idx + offset
            if not _is_hop(j):
                break
            rel_noise = _pick_noise_rel(j)
            if not rel_noise:
                break
            step_no, _, _ = _get_step(j)
            rel_noise_for_steps[step_no] = rel_noise
            body_indices.append(step_no)

        # Require at least one noisy Hop beyond the GT entry hop.
        if not body_indices:
            return []

        # Anchor our chain in planner step indices.
        start_step_no, _, _ = _get_step(start_idx)
        length = 1 + len(body_indices)

        spec = NoiseChainSpec(
            start_step=start_step_no,
            length=length,
            expose_mode=self._expose_mode or "hard",
            expose_hint=bool(self._expose_hint),
            rel_noise_for_steps=rel_noise_for_steps,
        )
        return [spec]

    def rewrite_obs_with_noise_start(self, rec: Any, spec: NoiseChainSpec) -> str:
        """Rewrite the observation after the GT entry hop (step k).

        We keep the real observation content but append a lightweight hint that
        foregrounds the first noisy relation in the chain.
        """
        obs_after = getattr(rec, "obs_after", "") or ""
        step_no = getattr(rec, "step_no", None)
        if step_no is None:
            return obs_after

        next_step_no = step_no + 1
        noisy_rel = spec.rel_noise_for_steps.get(next_step_no)
        if not noisy_rel:
            return obs_after

        # Try to recover the GT relation for more natural phrasing.
        action = getattr(rec, "action_gt_json", None)
        rel_gt = None
        if isinstance(action, dict) and (action.get("name") or "").lower() == "hop":
            rel_gt = (action.get("args") or {}).get("rel")

        hint = f"[branch] There are multiple plausible relations here; I will first follow `{noisy_rel}`"
        if rel_gt and rel_gt != noisy_rel:
            hint += f" instead of the original `{rel_gt}`"
        hint += " and later Expand back if this path looks wrong."

        parts = [obs_after.rstrip(), "", hint]
        return "\n".join(p for p in parts if p).rstrip()

    def rewrite_obs_with_noise_body(self, rec: Any, spec: NoiseChainSpec, offset: int) -> str:
        """Rewrite observations along the noisy branch (steps k+1..k+L-1)."""
        obs_after = getattr(rec, "obs_after", "") or ""
        step_no = getattr(rec, "step_no", None)
        if step_no is None:
            return obs_after

        noisy_rel = spec.rel_noise_for_steps.get(step_no)
        if not noisy_rel:
            return obs_after

        action = getattr(rec, "action_gt_json", None)
        rel_gt = None
        if isinstance(action, dict) and (action.get("name") or "").lower() == "hop":
            rel_gt = (action.get("args") or {}).get("rel")

        base = obs_after
        # Lightly strip the GT relation mention so the text looks consistent
        # with the noisy branch.
        if rel_gt and rel_gt != noisy_rel:
            try:
                base = self._strip_tokens_from_obs(obs_after, [str(rel_gt)])
            except Exception:
                base = obs_after

        line = (
            f"[branch] Continue exploring relation `{noisy_rel}`; if this branch ends in an error or empty set, "
            f"I should Expand and try another relation."
        )
        parts = [base.rstrip(), "", line]
        return "\n".join(p for p in parts if p).rstrip()

    def build_error_observation(self, rec_last: Any, spec: NoiseChainSpec) -> str:
        """Construct a hard-error style exposure for the tail of the noisy chain."""
        obs_after = getattr(rec_last, "obs_after", "") or ""
        step_no = getattr(rec_last, "step_no", None)

        noisy_rel = None
        if step_no is not None:
            noisy_rel = spec.rel_noise_for_steps.get(step_no)

        action_gt = getattr(rec_last, "action_gt_json", None)
        failed_action = None
        if isinstance(action_gt, dict):
            failed_action = json.loads(json.dumps(action_gt))
            try:
                args = dict(failed_action.get("args") or {})
                if noisy_rel:
                    args["rel"] = noisy_rel
                failed_action["args"] = args
            except Exception:
                pass

        last_json_text = ""
        failed_json_text = ""
        try:
            if isinstance(action_gt, dict):
                last_json_text = json.dumps(action_gt, ensure_ascii=False)
        except Exception:
            last_json_text = ""
        try:
            if isinstance(failed_action, dict):
                failed_json_text = json.dumps(failed_action, ensure_ascii=False)
        except Exception:
            failed_json_text = ""

        lines = [obs_after.rstrip(), ""]
        lines.append("[noise-error] The branch I followed seems to lead to a dead end.")
        if last_json_text:
            lines.append(f"Last valid Action JSON (display only): {last_json_text}")
        if failed_json_text:
            lines.append(f"Failed Action JSON (display only): {failed_json_text}")
        if noisy_rel:
            lines.append(f"Error: got an empty or inconsistent result when following relation `{noisy_rel}`.")
        else:
            lines.append("Error: got an empty or inconsistent result when following this branch.")
        if spec.expose_hint:
            start_step = spec.start_step
            lines.append(f"Hint: Expand back to step {start_step} and try the alternative GT relation.")
        return "\n".join(l for l in lines if l).rstrip()

    def build_strip_observation(self, rec_last: Any, spec: NoiseChainSpec) -> str:
        """Strip noisy hints from the observation to make it look like a dead end."""
        obs_after = getattr(rec_last, "obs_after", "") or ""
        step_no = getattr(rec_last, "step_no", None)

        tokens: List[str] = []
        if step_no is not None:
            noisy_rel = spec.rel_noise_for_steps.get(step_no)
            if noisy_rel:
                tokens.append(str(noisy_rel))

        stripped = obs_after
        try:
            if tokens:
                stripped = self._strip_tokens_from_obs(obs_after, tokens)
        except Exception:
            stripped = obs_after

        if spec.expose_hint:
            stripped = (
                stripped.rstrip()
                + "\n\n[hint] This branch looks uninformative; consider going back and exploring a different relation."
            ).lstrip()
        return stripped

    def build_chain_start_thought(self, rec: Any, spec: NoiseChainSpec, base_thought: str) -> str:
        """Wrap the clean thought at step k with a hint about the upcoming branch."""
        text = (base_thought or "").strip()
        noisy_rel = spec.rel_noise_for_steps.get(spec.start_step + 1, "")

        if not noisy_rel:
            return text

        suffix = (
            f" I can see multiple plausible relations here; I'll first follow `{noisy_rel}` and if that leads to a dead end, "
            f"I will Expand back to this step and try an alternative."
        )
        return (text + " " + suffix).strip()

    def build_chain_body_thought(self, rec: Any, spec: NoiseChainSpec, offset: int, base_thought: str) -> str:
        """Describe continuing along the noisy branch."""
        text = (base_thought or "").strip()
        step_no = getattr(rec, "step_no", None)
        noisy_rel = spec.rel_noise_for_steps.get(step_no, "") if step_no is not None else ""

        if not noisy_rel:
            return text

        suffix = (
            f" I am continuing along the branch that uses relation `{noisy_rel}` to see whether it reaches entities "
            f"that help answer the question."
        )
        return (text + " " + suffix).strip()

    def build_reflection_thought(self, rec_last: Any, spec: NoiseChainSpec) -> str:
        """Explain why the noisy branch is being abandoned and an Expand is needed."""
        step_no = getattr(rec_last, "step_no", spec.start_step)
        chain_rels = [rel for _, rel in sorted(spec.rel_noise_for_steps.items())]
        rel_desc = ", ".join(f"`{r}`" for r in chain_rels) if chain_rels else "this alternative relation"
        return (
            f"Thought: After following the noisy branch using {rel_desc}, the candidates at step {step_no} look empty "
            f"or inconsistent. This suggests the branch is wrong; I should Expand back to step {spec.start_step} and "
            f"try the original GT relation instead."
        )

    def build_expand_action(self, spec: NoiseChainSpec) -> Dict[str, Any]:
        """Display-only Expand action JSON (no actual env step)."""
        return {
            "name": "Expand",
            "args": {
                "step_ids": [int(spec.start_step)],
            },
        }

    def build_expand_action_prompt(self, o_err: str) -> str:
        """Wrap ``o_err`` in an ACTION-style prompt for the SFT generator.

        We deliberately keep this generic; it does not need to be parsed by the
        live GraphAgent, only to serve as a realistic context for the SFT
        model.
        """
        base = (o_err or "").rstrip()
        trailer = (
            "\n\n[ACTION] Based on the above error analysis, call an `Expand` action that goes back to the earlier "
            "ambiguous step."
        )
        return (base + trailer).lstrip()

    def _should_fire(self, spec: NoiseActionSpec) -> bool:
        prob = spec.meta.get("prob")
        if prob is None:
            prob = self._prob_for_kind(spec.meta.get("kind"))
        prob = _clamp_prob(prob)
        if prob <= 0.0:
            return False
        roll = self.random.random()
        return roll < prob

    def _pick_similar_rel(self, target: Optional[str], candidates: List[str]) -> Optional[str]:
        if not candidates:
            return None
        cand_list = [str(r) for r in candidates if r]
        if not target:
            return self.random.choice(cand_list)
        tgt = str(target)
        prefix2 = ".".join(tgt.split(".")[:2])
        domain = tgt.split(".")[0] if "." in tgt else tgt
        same_prefix2 = [r for r in cand_list if r != tgt and r.startswith(prefix2)]
        same_domain = [r for r in cand_list if r != tgt and r.split(".")[0] == domain]
        others = [r for r in cand_list if r != tgt]
        for pool in (same_prefix2, same_domain, others):
            if pool:
                return self.random.choice(pool)
        return self.random.choice(cand_list)

    def _pick_similar_feat(self, target: Optional[str], candidates: List[str]) -> Optional[str]:
        if not candidates:
            return None
        cand_list = [str(f) for f in candidates if f]
        if not target:
            return self.random.choice(cand_list)
        tgt = str(target)
        prefix = tgt.split(".")[0] if "." in tgt else tgt
        same_prefix = [f for f in cand_list if f != tgt and f.startswith(prefix)]
        others = [f for f in cand_list if f != tgt]
        for pool in (same_prefix, others):
            if pool:
                return self.random.choice(pool)
        return self.random.choice(cand_list)

    def _map_kind_to_action(self, kind: Optional[str]) -> Optional[str]:
        """planner step.kind -> GraphAgent 动作名."""
        k = _safe_lower(kind or "")
        if k == "retrieve":
            return "RetrieveNode"
        if k == "hop":
            return "Hop"
        if k in {"node_feature", "node_feature_scan"}:
            return "NodeFeature"
        return None

    def _prob_for_kind(self, kind: Optional[str]) -> float:
        if kind is None:
            return self._base_prob
        return self._per_kind_prob.get(_safe_lower(kind), self._base_prob)

    def _sample_difficulty(self) -> Optional[str]:
        if not self._difficulty_dist:
            return None
        items = list(self._difficulty_dist.items())
        total = sum(max(float(v), 0.0) for _, v in items)
        if total <= 0:
            return None
        r = self.random.random() * total
        acc = 0.0
        for name, val in items:
            acc += max(float(val), 0.0)
            if r <= acc:
                return str(name)
        return items[-1][0] if items else None

    def _apply_difficulty_defaults(self) -> None:
        if not self._difficulty:
            return
        preset = self._difficulty_presets.get(self._difficulty)
        if not isinstance(preset, dict):
            return
        # chain_len as range
        cl = preset.get("chain_len")
        if isinstance(cl, (list, tuple)) and len(cl) == 2:
            lo, hi = cl
            try:
                lo = int(lo)
                hi = int(hi)
                if hi < lo:
                    lo, hi = hi, lo
                self._chain_len = self.random.randint(lo, hi)
            except Exception:
                pass
        elif isinstance(cl, (int, float)):
            self._chain_len = int(cl)
        # expose
        em = preset.get("expose_mode")
        if isinstance(em, str):
            self._expose_mode = em.strip().lower() or self._expose_mode
        eh = preset.get("expose_hint")
        if eh is not None:
            self._expose_hint = bool(eh)
        # skip_graph probability
        sgp = preset.get("skip_graph_prob")
        try:
            self._skip_graph_prob = float(sgp)
        except Exception:
            pass

    def _choose_bucket(self, kind: str, candidates: List[str]) -> str:
        kind_key = _safe_lower(kind)
        weights = self._bucket_weights_raw.get(kind_key) or self._bucket_weights_raw.get("default")
        if not weights:
            weights = self._DEFAULT_BUCKET_WEIGHTS.get(kind_key) or self._DEFAULT_BUCKET_WEIGHTS.get("default", {})
        pool: List[Tuple[str, float]] = []
        for bucket in candidates:
            weight = weights.get(bucket, 0.0)
            pool.append((bucket, max(0.0, float(weight))))
        total = sum(w for _, w in pool)
        if total <= 0:
            return self.random.choice(candidates)
        r = self.random.random() * total
        upto = 0.0
        for bucket, weight in pool:
            upto += weight
            if r <= upto:
                return bucket
        return candidates[-1]

    def _should_skip(self, kind: str, noise_type: str) -> bool:
        kind_key = _safe_lower(kind)
        conf = self._skip_conf.get(kind_key)
        if conf is None:
            conf = self._skip_conf.get("default", [])
        if isinstance(conf, (list, tuple, set)):
            return (noise_type in conf) or ("*" in conf)
        if isinstance(conf, dict):
            types = conf.get("types") or conf.get("noise_types") or []
            return (noise_type in types) or ("*" in types)
        return bool(conf) and str(conf).lower() not in {"0", "false", "no"}

    def _compute_reveal_step(self, step_idx: Optional[int]) -> Optional[int]:
        if step_idx is None:
            return None
        offset = self.profile.get("reveal_offset")
        if offset is None:
            return step_idx + 1
        try:
            return step_idx + int(offset)
        except Exception:
            return step_idx + 1

    def _make_step_key(self, step_ctx: Dict[str, Any]) -> str:
        uid = step_ctx.get("uid")
        if uid is not None:
            return f"uid:{uid}"
        produces = step_ctx.get("produces")
        kind = step_ctx.get("kind")
        return f"{kind}:{produces}"

    def _snapshot_state(self, state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(state, dict):
            return {}
        out = {}
        for key in ("retrieved", "last_relations", "last_features", "last_valid_obs"):
            if key in state:
                try:
                    out[key] = copy.deepcopy(state[key])
                except Exception:
                    out[key] = state[key]
        return out

    def _load_rel_synonyms(self, path: str) -> Dict[str, List[str]]:
        table: Dict[str, List[str]] = {}
        if not path:
            return table
        try:
            candidates = []
            if os.path.isabs(path):
                candidates.append(path)
            else:
                candidates.append(os.path.join(os.getcwd(), path))
                mod_dir = os.path.dirname(__file__)
                candidates.append(os.path.join(mod_dir, "..", "..", path))
            abspath = None
            for p in candidates:
                p_norm = os.path.abspath(p)
                if os.path.isfile(p_norm):
                    abspath = p_norm
                    break
            if abspath is None:
                logger.debug("rel_synonyms file not found at %s", path)
                return table
            with open(abspath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if obj.get("mode") != "relation":
                        continue
                    src = obj.get("source")
                    alt = obj.get("alt")
                    if not src or not alt:
                        continue
                    src_s = str(src).strip()
                    alt_s = str(alt).strip()
                    if not src_s or src_s == alt_s:
                        continue
                    table.setdefault(src_s, []).append(alt_s)
            logger.info("loaded %d rel synonyms from %s", sum(len(v) for v in table.values()), abspath)
        except Exception as e:
            logger.warning("failed to load rel_synonyms from %s: %s", path, e)
        return table

    def _pick_synonym_rel(self, target: Optional[str], candidates: List[str]) -> Optional[str]:
        if not target:
            return None
        tgt = str(target).strip()
        alts = self._rel_synonyms.get(tgt, [])
        if not alts:
            return None
        cand_set = set(candidates)
        for alt in alts:
            if not alt or alt == tgt:
                continue
            if alt not in cand_set:
                # Allow using synonym even if not in initial candidates
                cand_set.add(alt)
            return alt
        return None

    def _make_element_from_graph(self, node_id: str, label: str = "") -> Optional[NoiseElement]:
        graph_index = getattr(self.gfunc, "graph_index", None)
        if not isinstance(graph_index, dict) or node_id not in graph_index:
            return None
        info = graph_index.get(node_id, {}) or {}
        feats = info.get("features", {}) or {}
        name = ""
        try:
            raw_name = feats.get("name") or feats.get("label") or self.gfunc.get_feature(node_id, "name")
            if isinstance(raw_name, (list, tuple)):
                raw_name = raw_name[0] if raw_name else ""
            name = str(raw_name or "")
        except Exception:
            name = str(feats.get("name") or "")
        node_type = str(feats.get("node_type") or feats.get("type") or "")
        if hasattr(self.gfunc, "ensure_node_type"):
            try:
                node_type = self.gfunc.ensure_node_type(node_id)
            except Exception:
                pass
        relations = []
        try:
            relations = list(self.gfunc.list_relations(node_id))
        except Exception:
            if "neighbors" in info:
                relations = list((info.get("neighbors") or {}).keys())
        features = []
        try:
            features = list(self.gfunc.list_features(node_id))
        except Exception:
            features = list((feats or {}).keys())
        return NoiseElement(
            node_id=str(node_id),
            name=name,
            node_type=str(node_type or ""),
            relations=relations,
            features=features,
            feature_values={
                "name": name,
                "node_type": node_type,
            },
            label=label,
        )

    def _neighbors_for_relation(self, anchor_id: Optional[Any], relation: Optional[str]) -> List[str]:
        if not anchor_id or not relation:
            return []
        graph_index = getattr(self.gfunc, "graph_index", None)
        if not isinstance(graph_index, dict):
            return []
        anchor_id_str = str(anchor_id)
        rel_key = str(relation)
        nbrs = graph_index.get(anchor_id_str, {}).get("neighbors", {}) or {}
        vals = nbrs.get(rel_key) or []
        try:
            vals = list(vals)
        except Exception:
            vals = []
        return [str(v) for v in vals if v]

    def _collect_noise_nodes(
        self,
        *,
        anchor_id: Optional[Any],
        target_type: Optional[Any],
        state: Optional[Dict[str, Any]],
    ) -> Dict[str, List[NoiseElement]]:
        buckets: Dict[str, List[NoiseElement]] = {"semantic": [], "structural": [], "random": []}
        graph_index = getattr(self.gfunc, "graph_index", None)
        if not isinstance(graph_index, dict):
            return buckets

        target_type_norm = _safe_lower(target_type or "")

        def append(bucket: str, nid: Any) -> None:
            if len(buckets[bucket]) >= 8:
                return
            elem = self._make_element_from_graph(str(nid), bucket)
            if elem:
                buckets[bucket].append(elem)

        # Semantic: direct neighbours around anchor
        anchor_id_str = str(anchor_id) if anchor_id is not None else None
        if anchor_id_str and anchor_id_str in graph_index:
            neighbors = []
            try:
                nbrs_map = graph_index.get(anchor_id_str, {}).get("neighbors", {}) or {}
                for rel_vals in nbrs_map.values():
                    neighbors.extend(rel_vals or [])
            except Exception:
                neighbors = []
            if neighbors:
                self.random.shuffle(neighbors)
                for nid in neighbors[:8]:
                    append("semantic", nid)

        # Structural: nodes of different type (if type known)
        if target_type_norm:
            for nid, info in graph_index.items():
                feats = info.get("features", {}) or {}
                ntype = str(feats.get("node_type") or feats.get("type") or "")
                if _safe_lower(ntype) != target_type_norm:
                    append("structural", nid)
                if len(buckets["structural"]) >= 6:
                    break

        # Random fallback
        population = list(graph_index.keys())
        if population:
            self.random.shuffle(population)
            for nid in population[:6]:
                append("random", nid)

        # If semantic bucket empty but we have retrieved nodes in state, borrow last candidates
        if not buckets["semantic"] and state:
            retrieved_nodes = state.get("retrieved_nodes") or []
            for node in retrieved_nodes:
                nid = getattr(node, "id", None) or node.get("id") if isinstance(node, dict) else None
                if nid:
                    append("semantic", nid)

        # Deduplicate bucket entries by id
        for bucket in list(buckets.keys()):
            seen = set()
            unique: List[NoiseElement] = []
            for elem in buckets[bucket]:
                if elem.node_id in seen:
                    continue
                seen.add(elem.node_id)
                unique.append(elem)
            buckets[bucket] = unique
        return buckets

    def _collect_noise_relations(
        self,
        *,
        anchor_id: Optional[Any],
        target_relation: Optional[str],
    ) -> Dict[str, List[str]]:
        rels: Dict[str, List[str]] = {"semantic": [], "structural": [], "random": []}
        graph_index = getattr(self.gfunc, "graph_index", None)
        if not isinstance(graph_index, dict):
            return rels
        target_norm = _safe_lower(target_relation or "")
        anchor_id_str = str(anchor_id) if anchor_id is not None else None
        if anchor_id_str and anchor_id_str in graph_index:
            nbrs = graph_index.get(anchor_id_str, {}).get("neighbors", {}) or {}
            rels["semantic"] = sorted(set(map(str, nbrs.keys())))
        all_rel_types = []
        if hasattr(self.gfunc, "rel_types"):
            try:
                all_rel_types = list(self.gfunc.rel_types)
            except Exception:
                all_rel_types = []
        if not all_rel_types:
            for info in graph_index.values():
                nbrs = info.get("neighbors", {}) or {}
                for rel in nbrs.keys():
                    all_rel_types.append(str(rel))
        if all_rel_types:
            all_rel_types = sorted(set(all_rel_types))
            rels["random"] = all_rel_types[:12]
            rels["structural"] = [r for r in all_rel_types if _safe_lower(r) != target_norm][:12]
        return rels

    def _collect_noise_features(
        self,
        *,
        anchor_id: Optional[Any],
        state: Optional[Dict[str, Any]],
    ) -> Dict[str, List[str]]:
        buckets: Dict[str, List[str]] = {"semantic": [], "structural": [], "random": []}
        graph_index = getattr(self.gfunc, "graph_index", None)
        if not isinstance(graph_index, dict):
            return buckets
        candidate_ids: List[str] = []
        anchor_id_str = str(anchor_id) if anchor_id is not None else None
        if anchor_id_str and anchor_id_str in graph_index:
            candidate_ids.append(anchor_id_str)
        if state:
            last_ids = state.get("last_features_map", {}) or {}
            candidate_ids.extend(list(last_ids.keys()))
        seen_features = set()
        for nid in candidate_ids:
            info = graph_index.get(nid, {}) or {}
            feats = info.get("features", {}) or {}
            for key in feats.keys():
                clean = str(key)
                if clean not in seen_features:
                    buckets["semantic"].append(clean)
                    seen_features.add(clean)
        all_features = []
        for info in graph_index.values():
            feats = info.get("features", {}) or {}
            all_features.extend(str(k) for k in feats.keys())
        if all_features:
            all_features = sorted(set(all_features))
            buckets["random"] = all_features[:16]
        buckets["structural"] = [feat for feat in all_features if feat not in buckets["semantic"]][:12]
        return buckets

    def _render_fake_observation(self, spec: NoiseActionSpec) -> str:
        elem = spec.element
        if spec.action_name == "RetrieveNode":
            lines = ["Candidates:"]
            if elem:
                lines.append(self._format_candidate_line(elem))
                lines.append(self._format_feature_line(elem))
            else:
                lines.append("[noise] node_type=? relations=[]")
                lines.append("  features=[name:\"<hallucinated>\"]")
            return "\n".join(lines)

        if spec.action_name == "Hop":
            rel = spec.relation or "(noise)"
            lines = [
                f"Hop results via rel={rel} (reverse=False):",
                "✔ from noise_anchor → 1 hits ['noise:0']",
                "Union:",
            ]
            if elem:
                lines.append(self._format_candidate_line(elem))
                lines.append(self._format_feature_line(elem))
            else:
                lines.append("[noise:0] node_type=? relations=[]")
                lines.append("  features=[name:\"<hallucinated>\"]")
            return "\n".join(lines)

        if spec.action_name == "NodeFeature":
            feat = spec.feature or "name"
            nid = elem.node_id if elem else "noise:0"
            value = elem.feature_values.get(feat) if elem else "<hallucinated>"
            return f"NodeFeature results:\n[{nid}] {feat}: {value}"

        return "Observation corrupted by noise."

    def _render_injected_observation(
        self,
        real_obs: str,
        spec: NoiseActionSpec,
        *,
        raw_obs: Optional[str] = None,
    ) -> str:
        if spec.action_name == "RetrieveNode":
            return self._inject_candidate_block(real_obs, spec.element)
        if spec.action_name == "Hop":
            return self._inject_hop_union(real_obs, spec)
        if spec.action_name == "NodeFeature":
            return self._inject_node_feature(real_obs, spec)
        return real_obs

    def _format_candidate_line(self, elem: NoiseElement) -> str:
        rel_show = ", ".join(elem.relations[:6])
        return f"[{elem.node_id}] node_type={elem.node_type} relations=[{rel_show}]"

    def _format_feature_line(self, elem: NoiseElement) -> str:
        pieces = []
        if elem.name:
            pieces.append(f'name:"{elem.name}"')
        pieces.append(f'node_type:"{elem.node_type}"')
        for feat in elem.features[:6]:
            if feat in {"name", "node_type"}:
                continue
            pieces.append(feat)
        pad = " " * (len(elem.node_id) + 2)
        return f"{pad}features=[{', '.join(pieces)}]"

    def _inject_candidate_block(self, obs: str, elem: Optional[NoiseElement]) -> str:
        if elem is None:
            return obs
        lines = obs.splitlines()
        for idx, line in enumerate(lines):
            if line.startswith("[") and "]" in line:
                lines[idx] = self._format_candidate_line(elem)
                if idx + 1 < len(lines):
                    indent = lines[idx + 1][: len(lines[idx + 1]) - len(lines[idx + 1].lstrip())]
                    if lines[idx + 1].strip().startswith("features="):
                        lines[idx + 1] = indent + self._format_feature_line(elem).strip()
                break
        return "\n".join(lines)

    def _inject_hop_union(self, obs: str, spec: NoiseActionSpec) -> str:
        """
        Observation-only hop noise:
        - chain_pos == 0: keep GT candidates, append one noisy candidate, header shows noisy rel.
        - chain_pos > 0 and not expose: header shows noisy rel; keep GT candidates; optionally append noisy candidate.
        - expose handled upstream.
        """
        lines = obs.splitlines()
        chain_pos = int(spec.meta.get("chain_pos") or 0)
        elem = spec.element

        # Replace header rel for display
        header = f"Hop results via rel={spec.relation or '(noise)'}"
        for idx, line in enumerate(lines):
            if line.startswith("Hop results via rel="):
                lines[idx] = header + line.split(":", 1)[-1]
                break

        # Append/insert a noisy candidate to make difference visible, but keep GT candidates intact
        if elem is not None:
            insert_idx = None
            cand_idxs = [i for i, ln in enumerate(lines) if ln.startswith("[") and "]" in ln]
            if cand_idxs:
                # choose position among candidates (including end)
                pos = self.random.randint(0, len(cand_idxs))
                insert_idx = cand_idxs[pos] if pos < len(cand_idxs) else cand_idxs[-1] + 1
            if insert_idx is None or insert_idx > len(lines):
                lines.append(self._format_candidate_line(elem))
                lines.append(self._format_feature_line(elem))
            else:
                lines.insert(insert_idx, self._format_candidate_line(elem))
                lines.insert(insert_idx + 1, self._format_feature_line(elem))
        return "\n".join(lines)

    def _inject_node_feature(self, obs: str, spec: NoiseActionSpec) -> str:
        elem = spec.element
        if elem is None:
            return obs
        feat = spec.feature or "name"
        value = elem.feature_values.get(feat)
        if value is None:
            value = elem.feature_values.get("name") or elem.name or "<hallucinated>"
        lines = obs.splitlines()
        prefix = f"[{elem.node_id}]"
        replaced = False
        for idx, line in enumerate(lines):
            if line.startswith("[") and line.endswith(">") is False:
                parts = line.split("]", 1)
                if len(parts) == 2:
                    lines[idx] = f"{prefix} {feat}: {value}"
                    replaced = True
                    break
        if not replaced:
            lines.append(f"{prefix} {feat}: {value}")
        return "\n".join(lines)

    def _register_event(
        self,
        spec: NoiseActionSpec,
        *,
        state: Optional[Dict[str, Any]],
        val_extra: Optional[Dict[str, Any]],
    ) -> None:
        signature = spec.signature or f"{spec.step_uid}:{spec.noise_type}:{self.random.random():.6f}"
        event = {
            "signature": signature,
            "step_idx": spec.step_idx,
            "step_uid": spec.step_uid,
            "noise_type": spec.noise_type,
            "phase": spec.phase,
            "skip_graph": spec.skip_graph,
            "reveal_step": spec.reveal_step,
            "entered": True,
            "recovered": False,
            "meta": {
                "kind": spec.meta.get("kind"),
                "anchor_id": spec.meta.get("anchor_id"),
                "state_snapshot": self._snapshot_state(state),
                "val_extra": copy.deepcopy(val_extra),
                "element": spec.element.to_preview() if spec.element else None,
                "relation": spec.relation,
                "feature": spec.feature,
                "chain_expose": spec.meta.get("chain_expose"),
                "expose_mode": spec.meta.get("expose_mode"),
                "expose_hint": spec.meta.get("expose_hint"),
            },
            "pending": True,
        }
        self._events[signature] = event
        self._event_sequence.append(signature)

    def _update_event_observation(self, signature: str, obs_text: str) -> None:
        if not signature:
            return
        ev = self._events.get(signature)
        if not ev:
            return
        ev["observation"] = obs_text
        ev["pending"] = True


__all__ = ["NoiseManager", "NoiseActionSpec", "NoiseElement", "NoiseChainSpec"]
