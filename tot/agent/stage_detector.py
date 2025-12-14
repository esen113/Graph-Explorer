# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List, Tuple, Deque, Callable, Any, Dict, Optional, Set
from collections import defaultdict, deque
import re
import os
import json
import hashlib

Milestone = Tuple[str, int]      # ('Disease', 1) / ('Disease', 2)
HaveType = Deque[Milestone]


def _norm(s: Any) -> str:
    """Return lowercase string with collapsed whitespace."""
    if s is None:
        return ""
    if isinstance(s, (list, tuple)):
        s = " ".join(map(str, s))
    return re.sub(r"\s+", " ", str(s).lower().strip())


def _normalize_type(t: Any) -> str:
    """Normalize node type string (case, spaces, underscores)."""
    return _norm(t).replace("_", " ")


def _compress_triples(triples: List[Tuple[str, str, str]]) -> List[Tuple[str, str, List[str]]]:
    """Convert a list of triples into segments with relation buckets."""
    if not triples:
        return []
    segments: List[Tuple[str, str, List[str]]] = []
    cur = (triples[0][0], triples[0][2])
    bucket = [triples[0][1]]
    for s, r, t in triples[1:]:
        if (s, t) == cur:
            bucket.append(r)
        else:
            segments.append((*cur, bucket[:5]))
            cur = (s, t)
            bucket = [r]
    segments.append((*cur, bucket[:5]))
    return segments


def build_prompt(info: dict, past_str: str) -> str:
    """Render the stage hint for the current step."""
    if info["idx"] < 0:
        # \u4ecd\u5904\u5728\u865a\u62df\u5165\u53e3
        return (
            f"Completed path: {past_str}\n"
            f"You are on stage 0 (entry point)\n"
            f"Next stage: {info['nxt']}\n"
            f"Start by retrieving one '{info['nxt']}' node."
        )

    stage_num = info["idx"] + 1          # \u5bf9\u4eba\u7c7b\u53cb\u597d\uff0c\u4ece 1 \u5f00\u59cb
    rel_line  = ", ".join(info["rels"])
    return (
        f"Completed path: {past_str}\n"
        f"You are on stage {stage_num}: {info['cur']}\n"
        f"Next stage: {info['nxt']}\n"
        f"Try ONE hop using: {rel_line}"
    )


class StageDetector:
    """Track progress along a planner path and generate hints."""

    def __init__(self, segments: List[Tuple[str, str, Any]], log_fn: Callable[[str, str], None] | None = None):
        self.idx = -1
        self._log = log_fn if callable(log_fn) else (lambda phase, msg: None)
        if not segments:
            self.enabled = False
            return

        # Backward compatibility: input may be triples instead of segments
        if segments and segments and not isinstance(segments[0][2], list):
            segments = _compress_triples(segments)  # type: ignore[arg-type]

        self.segments: List[Tuple[str, str, List[str]]] = segments
        self.milestones_raw = [segments[0][0]] + [t for _, t, _ in segments]

        counter = defaultdict(int)
        self.milestones: List[Milestone] = []
        for tp in self.milestones_raw:
            nt = _normalize_type(tp)
            counter[nt] += 1
            self.milestones.append((nt, counter[nt]))

        self.rel_list = segments[0][2]
        self.rel = self.rel_list[0] if self.rel_list else ""
        self.enabled = True
        self._log("stage", f"init milestones={self.milestones_raw}")
        self.agent = None   # 由 GraphAgent 构造后手动注入

    def reset_runtime(self):
        # \u5165\u53e3\u89c6\u4e3a "-1"\u3002\u53ea\u6709\u771f\u6b63\u68c0\u6d4b\u5230\u7b2c\u4e00\u4e2a\u8282\u70b9\u7c7b\u578b\u65f6\u624d\u4e58\u5230 0\u3002
        self.idx = -1
        self.type_counter = defaultdict(int)
        self.have_type: HaveType = deque([("ENT", 0)], maxlen=32)

    def feed_types(self, new_types: List[str | Milestone]) -> None:
        """
        Accept type strings or (type, ordinal) tuples. StageManager only sends
        raw strings while internal milestone passing uses tuples.
        """
        for tp in new_types:
            if isinstance(tp, tuple):
                base = _normalize_type(tp[0])
                tup = (base, tp[1])
            else:
                base = _normalize_type(tp)
                self.type_counter[base] += 1
                tup = (base, self.type_counter[base])
            if tup not in self.have_type:
                self.have_type.append(tup)
        old = self.idx
        while self.enabled and self.idx + 1 < len(self.milestones):
            nxt = self.milestones[self.idx + 1]
            if nxt not in self.have_type:
                break
            self.idx += 1
            if 0 <= self.idx < len(self.segments):
                self.rel_list = self.segments[self.idx][2]
                self.rel = self.rel_list[0] if self.rel_list else ""
        if self.idx != old:
            self._log("stage", f"advance {old}→{self.idx}  have={list(self.have_type)}")

    def current(self) -> dict:
        idx = self.idx
        if idx < 0:
            s, t, rels = "ENT", self.segments[0][0], self.segments[0][2]
            return {"cur": s, "nxt": t, "rel": rels[0] if rels else "", "rels": rels, "idx": idx}
        if idx >= len(self.segments):
            idx = len(self.segments) - 1
        s, t, rels = self.segments[idx]
        return {"cur": s, "nxt": t, "rel": rels[0] if rels else "", "rels": rels, "idx": idx}

    def _past_path(self) -> str:
        if self.idx < 0:
            return ""
        nodes = [self.segments[0][0]]
        for i in range(self.idx):
            if i < len(self.segments):
                nodes.append(self.segments[i][1])
        return " ➜ ".join(nodes)

    def hint(self) -> str:
        if not self.enabled:
            return ""
        info = self.current()
        past_str = self._past_path()
        if self.idx >= len(self.segments):
            return (
                f"Completed path: {past_str}\n"
                "[Milestone reached]\n"
                "You now have all necessary information. try to give final answer, call Finish.\n"
            )
        return build_prompt(info, past_str) + "\n"

    # ---------- 对接 StageManager ----------
    def next_milestone(self):
        if self.idx + 1 < len(self.milestones):
            return self.milestones[self.idx + 1]
        return None

    def reached_milestone(self, state: dict) -> bool:
        nxt = self.next_milestone()
        if not nxt:
            return False

        target_type, target_ord = nxt
        target_type = _normalize_type(target_type)
        seen = 0
        for nid in state.get('retrieved', {}):
            tp = (
                self.agent.g_evidence.get(nid, {}).get('type')
                or self.agent.gfunc.graph_index[nid]['features'].get('node_type')
            )
            if _normalize_type(tp) == target_type:
                seen += 1
        return seen >= target_ord


def _norm_step(s: Any) -> str:
    if s is None:
        return ""
    if isinstance(s, (list, tuple)):
        s = " ".join(map(str, s))
    return " ".join(str(s).strip().split()).lower()


# ---- Action normalization helpers ----

def _normalize_actual_hop(actual: dict) -> dict:
    """Convert ForwardHop/ReverseHop metadata to canonical Hop form."""
    if not isinstance(actual, dict):
        return actual
    name = str(actual.get("name") or "").strip()
    if name == "ForwardHop":
        new_actual = dict(actual)
        new_actual["name"] = "Hop"
        new_actual["reverse"] = False
        return new_actual
    if name == "ReverseHop":
        new_actual = dict(actual)
        new_actual["name"] = "Hop"
        new_actual["reverse"] = True
        return new_actual
    return actual


# -------- Stage-key helpers ---------

def _norm_id_sig(x: Any) -> Any:
    """Normalize identifier into a hashable, order-insensitive signature."""
    if isinstance(x, (list, tuple, set)):
        return tuple(sorted(x))
    return x


def _stage_key_retrieve(step: Dict[str, Any]) -> Optional[Tuple[str, Any]]:
    prod = step.get("produces")
    return ("retrieve", prod) if prod else None


def _stage_key_hop(step: Dict[str, Any]) -> Optional[Tuple[str, Any, Any]]:
    hop = step.get("hop") or {}
    src_sig = _norm_id_sig(hop.get("bind_from"))
    if not src_sig:
        return None
    to_sig = None
    if "to_anchor_ids" in hop:
        ids = hop.get("to_anchor_ids")
        if isinstance(ids, (list, tuple, set)):
            to_sig = tuple(sorted(ids))
        elif isinstance(ids, str):
            to_sig = ids
    if to_sig is None:
        return None
    return ("hop", src_sig, to_sig)


def _stage_key_node_feature(step: Dict[str, Any]) -> Optional[Tuple[str, Any, Any]]:
    nf = step.get("node_feature", {}) or {}
    i = nf.get("id")
    a = nf.get("attr")
    if i and a:
        return ("node_feature", i, a)
    return None


def _make_stage_key(step: Dict[str, Any]) -> Optional[Tuple]:
    kind = step.get("kind")
    if kind == "retrieve":
        return _stage_key_retrieve(step)
    if kind == "hop":
        return _stage_key_hop(step)
    if kind == "node_feature":
        return _stage_key_node_feature(step)
    return None


STAGE_DEDUP_ON = os.getenv("TOT_STAGE_DEDUP", "1") != "0"


def _build_rel_canonical_map() -> Dict[Tuple[str, bool], Tuple[str, bool]]:
    """
    Load reverse_properties.tsv and build a canonical mapping so that
    semantically equivalent (relation, reverse_flag) pairs share the same
    representative. This lets the stage detector accept forward/reverse variants.
    """
    ontology_dir = os.path.join(os.path.dirname(__file__), "..", "ontology")
    path = os.path.join(ontology_dir, "reverse_properties.tsv")
    if not os.path.isfile(path):
        return {}

    adjacency: Dict[Tuple[str, bool], Set[Tuple[str, bool]]] = defaultdict(set)

    def _connect(a: Tuple[str, bool], b: Tuple[str, bool]) -> None:
        adjacency[a].add(b)
        adjacency[b].add(a)

    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            rel_a = parts[0].strip()
            rel_b = parts[1].strip()
            if not rel_a or not rel_b:
                continue
            # forward A equals reverse B
            _connect((rel_a, False), (rel_b, True))
            # forward B equals reverse A
            _connect((rel_b, False), (rel_a, True))

    visited: Set[Tuple[str, bool]] = set()
    canonical: Dict[Tuple[str, bool], Tuple[str, bool]] = {}

    for node in adjacency:
        if node in visited:
            continue
        stack = [node]
        component: Set[Tuple[str, bool]] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            component.add(cur)
            for nxt in adjacency.get(cur, ()):
                if nxt not in visited:
                    stack.append(nxt)
        if component:
            rep_candidates = sorted(component)
            rep = next((c for c in rep_candidates if not c[1]), rep_candidates[0])
            for item in component:
                canonical[item] = rep

    return canonical


class StageDetectorSteps:
    """
    基于『线性 step』的阶段检测器。
    - self.idx 表示『已完成的最后一步』的索引（初始为 -1）。
    - current_step() 返回下一步（idx+1）的 step 字典。
    - reached_milestone(state) 判断当前 step 是否已完成。
    - next_milestone()/feed_types(...) 与 StageManager 的自动切换流程兼容：
        * reached_milestone(state) == True 时，StageManager 调 next_milestone();
        * 紧接着调用 feed_types([...]) —— 在这里把 idx 推进 +1；
        * 然后 StageManager 用 current() 取『新的阶段描述』并 start_stage(...)。
    """

    def __init__(self, linear_steps: List[Dict[str, Any]], log_fn: Optional[Callable[[str,str], None]] = None):
        self.steps: List[Dict[str, Any]] = list(linear_steps or [])
        self.step_count = len(self.steps)
        self.idx = -1
        self.enabled = self.step_count > 0
        self._log = log_fn if callable(log_fn) else (lambda *_: None)
        self.agent = None  # 与旧版保持接口一致（StageManager/GraphAgent可注入）

        # Canonicalize hop relations so plan prefers forward directions when possible.
        for st in self.steps:
            if st.get("kind") == "hop" and "hop" in st:
                hop_spec = st["hop"] or {}
                rel = hop_spec.get("rel")
                rev = hop_spec.get("reverse", False)
                canon_rel, canon_rev = self._canonical_rel(rel, rev)
                hop_spec["rel"] = canon_rel
                hop_spec["reverse"] = canon_rev
                st["hop"] = hop_spec

        # ---- build stage buckets ----
        self._uid2key: Dict[Any, Tuple] = {}
        for st in self.steps:
            uid = st.get("uid")
            k = _make_stage_key(st) if STAGE_DEDUP_ON else None
            if k is None:
                k = ("uid", uid)
            self._uid2key[uid] = k

        self._bucket_all: Dict[Tuple, List[Any]] = defaultdict(list)
        for uid, k in self._uid2key.items():
            self._bucket_all[k].append(uid)

        # map produced set → metadata (uid, type)
        self._produces_meta: Dict[Any, Dict[str, Any]] = {}
        for st in self.steps:
            produces = st.get("produces")
            if produces is None:
                continue
            self._produces_meta[produces] = {
                "uid": st.get("uid"),
                "type": st.get("produces_type"),
            }

        # runtime containers
        self._bucket: Dict[Tuple, List[Any]] = {}
        self._done_uids: Set[Any] = set()
        self._done_keys: Set[Tuple] = set()
        self.reset_runtime()

    # relation canonicalization cache
    _REL_CANONICAL_MAP: Optional[Dict[Tuple[str, bool], Tuple[str, bool]]] = None

    @classmethod
    def _canonical_rel(cls, rel: Any, reverse: Any) -> Tuple[str, bool]:
        rel_str = str(rel or "")
        reverse_flag = bool(reverse)
        if not rel_str:
            return rel_str, reverse_flag
        if cls._REL_CANONICAL_MAP is None:
            cls._REL_CANONICAL_MAP = _build_rel_canonical_map()
        key = (rel_str, reverse_flag)
        return cls._REL_CANONICAL_MAP.get(key, key)

    # --- helper: choose a readable keyword for retrieve-step ---
    def _display_kw(self, step: Dict[str, Any]) -> str:
        try:
            r = (step or {}).get("retrieve", {}) or {}
            kw = r.get("keyword")
            if kw:
                return str(kw)
            aid = r.get("anchor_id")
            if not aid:
                return ""
            ag = getattr(self, "agent", None)
            if ag and getattr(ag, "gfunc", None):
                try:
                    name = ag.gfunc.get_feature(aid, "name")
                    if isinstance(name, str) and name.strip():
                        return name
                except Exception:
                    pass
            return ""
        except Exception:
            return ""

    def _fmt_set_id(self, identifier: Any, state: Optional[dict] = None) -> str:
        """
        Render a set identifier for display in prompts.
        - When agent.set_id_remap is ON, map internal set IDs -> display IDs (S0,S1,...).
        - If the mapping is not available yet (future step), return "<new set>" to avoid leaking internal IDs.
        """
        if identifier is None:
            return "?"
        s = str(identifier)
        if not s:
            return "?"
        if s.startswith("ret:") or s.startswith("m.") or s.startswith("g."):
            return s
        agent = getattr(self, "agent", None)
        if not agent or not getattr(agent, "set_id_remap", False) or state is None:
            return s
        is_set = False
        try:
            if s in (self._produces_meta or {}):
                is_set = True
            elif re.match(r"^S\\d+$", s):
                is_set = True
            elif isinstance(state, dict):
                if s in (state.get("sets_meta") or {}):
                    is_set = True
                elif s in (state.get("set_internal_to_display") or {}):
                    is_set = True
        except Exception:
            is_set = False
        if not is_set:
            return s
        try:
            disp = agent._to_display_set_id(state, s) if hasattr(agent, "_to_display_set_id") else None
        except Exception:
            disp = None
        if isinstance(disp, str) and disp and disp not in {"<unassigned>", "?", "<helper>"}:
            return disp
        return "<new set>"

    def _fmt_produces(self, step: Dict[str, Any], state: Optional[dict] = None) -> str:
        prod = step.get("produces")
        prod_str = self._fmt_set_id(prod, state) if prod is not None else "?"
        ptype = step.get("produces_type")
        if ptype:
            return f"{prod_str} [{ptype}]"
        return prod_str

    @staticmethod
    def _flatten_ids(ids: Any) -> List[Any]:
        if ids is None:
            return []
        if isinstance(ids, (list, tuple, set)):
            out: List[Any] = []
            for item in ids:
                out.extend(StageDetectorSteps._flatten_ids(item))
            return out
        return [ids]

    def _infer_type_from_requires(self, step: Dict[str, Any], identifier: Any) -> Optional[str]:
        req_typed = step.get("requires_typed") or []
        if not req_typed:
            return None
        for ident in self._flatten_ids(identifier):
            if ident is None:
                continue
            candidates = [ident]
            if isinstance(ident, str) and ident.startswith("ret:"):
                candidates.append(ident[4:])
            for cand in candidates:
                for item in req_typed:
                    if item.get("id") == cand:
                        typ = item.get("type")
                        if typ:
                            return typ
        return None

    def _meta_for_identifier(self, identifier: Any) -> Optional[Dict[str, Any]]:
        if identifier in self._produces_meta:
            return self._produces_meta[identifier]
        if isinstance(identifier, str) and identifier.startswith("ret:"):
            return self._produces_meta.get(identifier)
        return None

    def _fmt_sources_for_step(self, step: Dict[str, Any], bind_from: Any, state: Optional[dict] = None) -> str:
        vals = self._flatten_ids(bind_from)
        if not vals:
            return "?"
        parts: List[str] = []
        for val in vals:
            meta = self._meta_for_identifier(val)
            typ = None
            if meta:
                typ = meta.get("type")
            if not typ:
                typ = self._infer_type_from_requires(step, val)
            label = self._fmt_set_id(val, state)
            if typ:
                parts.append(f"{label} [{typ}]")
            else:
                parts.append(str(label))
        if len(parts) == 1:
            return parts[0]
        return "[" + ", ".join(parts) + "]"

    # ---------- 生命周期 ----------
    def reset_runtime(self):
        self.idx = -1
        self._done_uids.clear()
        self._done_keys.clear()
        self._bucket = {k: v[:] for k, v in self._bucket_all.items()}

    def mark_finished(self, uid: Any):
        if uid in self._done_uids:
            return
        self._done_uids.add(uid)
        k = self._uid2key.get(uid)
        if not k:
            return
        lst = self._bucket.get(k)
        if lst and uid in lst:
            try:
                lst.remove(uid)
            except ValueError:
                pass
            if not lst:
                self._done_keys.add(k)

    # ---------- 对 StageManager 的兼容 API ----------
    def next_milestone(self):
        """
        返回一个“标记”，StageManager 并不会解析它，只是把它喂回 feed_types()。
        我们返回当前 step 的 uid（若有），否则返回 idx+1 序号。
        """
        step = self.current_step()
        if not step:
            return None
        return step.get("uid") or (self.idx + 1)

    def feed_types(self, finished_uid):
        """Advance progress based on the UID of the finished step.

        ``finished_uid`` may be a single UID string/int or a list/tuple containing
        one element for backward compatibility with the old interface where
        StageManager passed ``[uid]``.  If a step UID is found in ``self.steps`` and
        lies ahead of or exactly at the current index, ``self.idx`` is updated to
        that position (no change when the same UID is fed twice or when an older
        UID is provided).
        """

        # ---- normalize input (support list/tuple for backward compatibility) ----
        self._log("stage", f"feed_types called, finished_uid={finished_uid}")
        if isinstance(finished_uid, (list, tuple)):
            if not finished_uid:
                nxt = self.current_step()
                self._log("stage", f"advance {self.idx}→{self.idx}")
                self._log("stage", f"next step: {nxt.get('uid') if nxt else None}")
                return
            finished_uid = finished_uid[0]

        pos: Optional[int]
        if isinstance(finished_uid, int):
            pos = finished_uid
        else:
            pos = next((i for i, st in enumerate(self.steps) if st.get("uid") == finished_uid), None)

        self.mark_finished(finished_uid)

        old_idx = self.idx
        if pos is not None and pos >= self.idx:
            if pos > self.idx:
                self.idx = pos

        nxt = self.current_step()
        self._log("stage", f"advance {old_idx}→{self.idx}")
        self._log("stage", f"next step: {nxt.get('uid') if nxt else None}")

    def reached_milestone(self, state: dict) -> bool:
        """
        当前 step 是否“已完成”。只有 True 时，StageManager 才会触发下一 stage。
        规则（无硬编码，全部基于 plan.linear 和 state）：
          - retrieve：state.retrieved_anchors 里含该 anchor_id；
          - hop：state.sets_meta 里存在 produces，且 by_step == 本 step.uid；
          - 其它集合类（filter/sort/topk/union/...）：依靠 sets_meta[produces] 里的后验写入 + proof 对齐。
        """
        step = self.current_step()
        if not step:
            return False
        return self._is_step_done(step, state)

    def current(self, state: Optional[dict] = None) -> dict:
        """
        返回“当前阶段”的显示信息（与旧版 current() 形态兼容：含 idx/cur/nxt/rel/rels）。
        注意：StageManager 在 start_stage(...) 时会把这个 dict 存入 StageInfo.milestone 供展示。
        """
        i = self.idx
        nxt = self.current_step()
        # 描述函数：把 step 压成简要说明
        def _desc(stp: Optional[Dict[str, Any]]) -> str:
            if not stp:
                return ""
            kd = stp.get("kind", "")
            uid = stp.get("uid", "")
            if kd == "hop":
                tc = stp.get("hop", {}).get("type_chain", [])
                tc_s = f"{tc[0]} → {tc[1]}" if len(tc) >= 2 else "type_chain"
                return f"[{uid}] hop: {tc_s} ⇒ {self._fmt_produces(stp, state)}"
            if kd == "retrieve":
                aid = stp.get("retrieve", {}).get("anchor_id", "")
                return f"[{uid}] retrieve: {aid}"
            if kd == "filter":
                flt = stp.get("filter", {}) or {}
                attr = flt.get("attr") or "?"
                op = flt.get("op") or "=="
                return f"[{uid}] filter attr={attr} op={op} ⇒ {self._fmt_produces(stp, state)}"
            if kd == "sort":
                sor = stp.get("sort", {}) or {}
                attr = sor.get("attr") or "?"
                direction = (sor.get("dir") or "ASC").upper()
                return f"[{uid}] order_by attr={attr} dir={direction} ⇒ {self._fmt_produces(stp, state)}"
            if kd == "topk":
                tk = stp.get("topk", {}) or {}
                k_val = tk.get("k")
                return f"[{uid}] topk k={k_val} ⇒ {self._fmt_produces(stp, state)}"
            if kd == "union":
                sets = stp.get("union", {}).get("sets", [])
                sets_disp = ", ".join(self._fmt_set_id(s, state) for s in (sets or []))
                return f"[{uid}] union({sets_disp}) ⇒ {self._fmt_produces(stp, state)}"
            if kd == "intersect":
                sets = stp.get("intersect", {}).get("sets", [])
                sets_disp = ", ".join(self._fmt_set_id(s, state) for s in (sets or []))
                return f"[{uid}] intersect({sets_disp}) ⇒ {self._fmt_produces(stp, state)}"
            if kd == "diff":
                sets = stp.get("diff", {}).get("sets", [])
                sets_disp = ", ".join(self._fmt_set_id(s, state) for s in (sets or []))
                return f"[{uid}] diff({sets_disp}) ⇒ {self._fmt_produces(stp, state)}"
            if kd == "node_feature":
                nf = stp.get("node_feature", {}) or {}
                nid = nf.get("id") or "?"
                attr = nf.get("attr") or "?"
                return f"[{uid}] node_feature id={nid} attr={attr} ⇒ {self._fmt_produces(stp, state)}"
            if kd == "node_feature_scan":
                nfs = stp.get("node_feature_scan", {}) or {}
                from_set = nfs.get("from_set") or "?"
                attr = nfs.get("attr") or "?"
                topk = nfs.get("topk")
                topk_str = f" topk={topk}" if topk is not None else ""
                return (
                    f"[{uid}] node_feature_scan from={self._fmt_set_id(from_set, state)} attr={attr}{topk_str} ⇒ {self._fmt_produces(stp, state)}"
                )
            return f"[{uid}] {kd} ⇒ {self._fmt_produces(stp, state)}"

        if nxt is None:
            # 所有步骤完成
            cur_desc = _desc(self.steps[i]) if 0 <= i < self.step_count else "ENTRY"
            return {"idx": self.step_count - 1, "cur": cur_desc, "nxt": "", "rel": "", "rels": []}

        cur_desc = "ENTRY" if i < 0 else _desc(self.steps[i])
        nxt_desc = _desc(nxt)
        # 兼容旧字段命名
        rel = ""
        if nxt.get("kind") == "hop":
            tc = nxt.get("hop", {}).get("type_chain", [])
            if len(tc) >= 2:
                rel = f"{tc[0]}→{tc[1]}"
        rels = list(nxt.get("requires", []) or [])
        if state is not None and getattr(getattr(self, "agent", None), "set_id_remap", False):
            try:
                rels = [self._fmt_set_id(x, state) for x in rels]
            except Exception:
                pass
        return {"idx": i, "cur": cur_desc, "nxt": nxt_desc, "rel": rel, "rels": rels}

    def _format_step_line(self, i: int, st: Dict[str, Any], state: Optional[dict] = None) -> str:
        """Format one linear step into a short, human-readable English line."""
        k = st.get("kind")
        uid = st.get("uid", f"step{i}")
        out = ""
        if k == "retrieve":
            kw = self._display_kw(st)
            type_tag = st.get("produces_type")
            type_str = f" [{type_tag}]" if type_tag else ""
            out = f"{i}. Retrieve {kw}{type_str}"
            if uid:
                out += f" | uid={uid}"
            return out
        elif k == "hop":
            hp = st.get("hop", {}) or {}
            frm = hp.get("bind_from")
            src_disp = self._fmt_sources_for_step(st, frm, state)
            rel = hp.get("rel") or "?"
            reverse = hp.get("reverse", False)
            hop_label = "ReverseHop" if reverse else "ForwardHop"
            out = (
                f"{i}. {hop_label}: {src_disp} --{rel}→ {self._fmt_produces(st, state)}"
            )
        elif k == "filter":
            flt = st.get("filter", {}) or {}
            frm = flt.get("from_set") or (st.get("requires") or ["?"])[-1]
            attr = flt.get("attr") or "?"
            op = flt.get("op") or "=="
            val = flt.get("value")
            val_str = str(val) if val is not None else "?"
            out = (
                f"{i}. Filter attr={attr} op={op} val={val_str} "
                f"from {self._fmt_sources_for_step(st, frm, state)} → {self._fmt_produces(st, state)}"
            )
        elif k == "sort":
            sor = st.get("sort", {}) or {}
            frm = sor.get("from_set") or (st.get("requires") or ["?"])[-1]
            attr = sor.get("attr") or "?"
            direction = (sor.get("dir") or "ASC").upper()
            out = (
                f"{i}. OrderBy attr={attr} dir={direction} "
                f"from {self._fmt_sources_for_step(st, frm, state)} → {self._fmt_produces(st, state)}"
            )
        elif k == "topk":
            tk = st.get("topk", {}) or {}
            frm = tk.get("from_set") or (st.get("requires") or ["?"])[-1]
            k_val = tk.get("k")
            out = f"{i}. TopK from={self._fmt_sources_for_step(st, frm, state)} k={k_val} → {self._fmt_produces(st, state)}"
        elif k == "union":
            sets = st.get("union", {}).get("sets") or st.get("requires") or []
            out = (
                f"{i}. Union({self._fmt_sources_for_step(st, sets, state)}) → {self._fmt_produces(st, state)}"
            )
        elif k == "intersect":
            sets = st.get("intersect", {}).get("sets") or st.get("requires") or []
            out = (
                f"{i}. Intersect({self._fmt_sources_for_step(st, sets, state)}) → {self._fmt_produces(st, state)}"
            )
        elif k == "diff":
            sets = st.get("diff", {}).get("sets") or st.get("requires") or []
            out = (
                f"{i}. Diff({self._fmt_sources_for_step(st, sets, state)}) → {self._fmt_produces(st, state)}"
            )
        elif k == "node_feature":
            nf = st.get("node_feature", {}) or {}
            nid = nf.get("id") or "?"
            attr = nf.get("attr") or "?"
            owner = nf.get("owner_type")
            owner_str = f" owner={owner}" if owner else ""
            out = (
                f"{i}. NodeFeature id={nid} attr={attr}{owner_str}  →  {self._fmt_produces(st, state)}"
            )
        elif k == "node_feature_scan":
            nfs = st.get("node_feature_scan", {}) or {}
            from_set = nfs.get("from_set") or "?"
            attr = nfs.get("attr") or "?"
            topk = nfs.get("topk")
            topk_str = f" topk={topk}" if topk is not None else ""
            out = (
                f"{i}. NodeFeatureScan from={self._fmt_set_id(from_set, state)} attr={attr}{topk_str}  →  {self._fmt_produces(st, state)}"
            )
        else:
            out = f"{i}. {k or 'step'} → {self._fmt_produces(st, state)}"
        if uid:
            out += f"  | uid={uid}"
        return out

    def hint(self, state: Optional[dict] = None) -> str:
        """把完整 Plan + 当前下一步合在一起，先全局后局部，避免模型误以为已完成。"""
        if not self.enabled:
            return ""
        plan_lines = ["[Plan]"]
        for i, st in enumerate(self.steps):
            plan_lines.append(self._format_step_line(i, st, state))

        nxt = self.current_step()
        if nxt is None:
            # 所有步骤都完成：明确要求给出最终答案，并调用 Finish
            tail = [
                "",
                "Completed plan.",
                "[Plan complete]",
                "You have completed all steps and have all necessary information. Now provide the final answer",
            ]
            return "\n".join(plan_lines + tail)

        next_idx = self.idx + 1
        kind = nxt.get("kind", "")
        requires = nxt.get("requires") or []
        produces = self._fmt_produces(nxt, state)
        requires_disp = self._fmt_sources_for_step(nxt, requires, state) if requires else "∅"
        uid = nxt.get("uid")
        if kind == "retrieve":
            now_line = f"You are on step {next_idx}: Next **{kind}** | requires: {requires_disp} | uid={uid}"
            kw_disp = self._display_kw(nxt)
            if kw_disp:
                now_line += f" | keyword: {kw_disp}"
            ptype = nxt.get("produces_type")
            if ptype:
                now_line += f" | type: {ptype}"
        elif kind == "hop":
            hp = nxt.get("hop", {}) or {}
            rel = hp.get("rel") or "?"
            reverse = hp.get("reverse", False)
            frm = hp.get("bind_from") or (requires or [None])[-1]
            direction = "reverse" if reverse else "forward"
            now_line = (
                f"You are on step {next_idx}: Next **Hop**"
                f" | path: {self._fmt_sources_for_step(nxt, frm, state)} --{rel}{(' (reverse)' if reverse else '')}→ {produces}"
                f" | rel: {rel} ({direction})"
                f" | from: {self._fmt_sources_for_step(nxt, frm, state)}"
                f" | produces: {produces}"
                f" | uid={uid}"
            )
        elif kind == "filter":
            flt = nxt.get("filter", {}) or {}
            frm = flt.get("from_set") or (requires or [None])[-1]
            attr = flt.get("attr") or "?"
            op = flt.get("op") or "=="
            now_line = (
                f"You are on step {next_idx}: Next **Filter**"
                f" | from: {self._fmt_sources_for_step(nxt, frm, state)} | attr: {attr} | op: {op} | produces: {produces} | uid={uid}"
            )
        elif kind == "sort":
            sor = nxt.get("sort", {}) or {}
            frm = sor.get("from_set") or (requires or [None])[-1]
            attr = sor.get("attr") or "?"
            direction = (sor.get("dir") or "ASC").upper()
            now_line = (
                f"You are on step {next_idx}: Next **OrderBy**"
                f" | from: {self._fmt_sources_for_step(nxt, frm, state)} | attr: {attr} | dir: {direction} | produces: {produces} | uid={uid}"
            )
        elif kind == "topk":
            tk = nxt.get("topk", {}) or {}
            frm = tk.get("from_set") or (requires or [None])[-1]
            k_val = tk.get("k")
            now_line = (
                f"You are on step {next_idx}: Next **TopK**"
                f" | from: {self._fmt_sources_for_step(nxt, frm, state)} | k: {k_val} | produces: {produces} | uid={uid}"
            )
        elif kind == "union":
            sets = nxt.get("union", {}).get("sets") or requires
            now_line = (
                f"You are on step {next_idx}: Next **Union**"
                f" | sets: {self._fmt_sources_for_step(nxt, sets, state)} | produces: {produces} | uid={uid}"
            )
        elif kind == "diff":
            sets = nxt.get("diff", {}).get("sets") or requires
            now_line = (
                f"You are on step {next_idx}: Next **Diff**"
                f" | sets: {self._fmt_sources_for_step(nxt, sets, state)} | produces: {produces} | uid={uid}"
            )
        elif kind == "intersect":
            sets = nxt.get("intersect", {}).get("sets") or requires
            now_line = (
                f"You are on step {next_idx}: Next **Intersect**"
                f" | sets: {self._fmt_sources_for_step(nxt, sets, state)} | produces: {produces} | uid={uid}"
            )
        else:
            now_line = (
                f"You are on step {next_idx}: Next **{kind}**"
                f" | requires: {requires_disp} | produces: {produces} | uid={uid}"
            )
        reminders: List[str] = [
            'Action JSON reminder: output {"name":"...","args":{...}} as a single line.'
        ]
        if kind == "hop":
            rel = (nxt.get("hop") or {}).get("rel", "")
            reminders.append(
                "Literal attributes (dates/numbers/strings) should be read with NodeFeature after the hop, not by hopping on the attribute itself."
            )
            if rel in {"sports.mascot.team", "sports.sports_team.team_mascot"}:
                reminders.append(
                    'Mascot ↔ Team pair: use sports.mascot.team with reverse=false when starting from the mascot, and sports.sports_team.team_mascot with reverse=false when starting from the team.'
                )
        return "\n".join(plan_lines + ["", now_line] + [""] + reminders)

    # ---------- 自用辅助 ----------
    def current_step(self) -> Optional[Dict[str, Any]]:
        j = self.idx + 1
        while j < self.step_count:
            st = self.steps[j]
            uid = st.get("uid")
            if uid not in self._done_uids:
                return st
            j += 1
        return None

    def is_complete(self) -> bool:
        try:
            return self.current_step() is None
        except Exception:
            return False

    def _is_step_done(self, step: Dict[str, Any], state: dict) -> bool:
        kind = str(step.get("kind") or "").lower()
        produces = step.get("produces")
        sets_meta: Dict[str, Any] = state.setdefault("sets_meta", {})
        retrieved_anchors: Dict[str, Any] = state.setdefault("retrieved_anchors", {})
        agent = getattr(self, "agent", None)
        strict_write = bool(getattr(agent, "strict_write", False))
        strict_map = {
            "hop": bool(getattr(agent, "strict_hop", False)),
            "node_feature": bool(getattr(agent, "strict_nf", False)),
            "node_feature_scan": bool(getattr(agent, "strict_nf", False)),
        }
        strict_kind = strict_map.get(kind, False)
        enforce = strict_write or strict_kind

        if kind == "retrieve":
            aid = (step.get("retrieve") or {}).get("anchor_id")
            ok = bool(aid) and (aid in retrieved_anchors)
            if ok and produces:
                meta = sets_meta.setdefault(produces, {})
                uid = step.get("uid")
                if uid is not None:
                    meta["by_step"] = uid
                # Preserve existing members if already written by GraphAgent, but ensure anchor_id is included.
                existing_members = meta.get("members")
                if existing_members is None:
                    existing_members = (meta.get("actual") or {}).get("members")
                if existing_members is None:
                    existing_members = []
                if isinstance(existing_members, tuple):
                    existing_members = list(existing_members)
                if not isinstance(existing_members, list):
                    existing_members = [existing_members]
                if aid not in {str(x) for x in existing_members}:
                    existing_members = [aid] + [x for x in existing_members if str(x) != str(aid)]
                meta["members"] = list(existing_members)
                if "requires" in step:
                    meta["requires"] = list(step.get("requires") or [])
                actual = meta.setdefault("actual", {})
                actual["kind"] = "retrieve"
                actual["members"] = list(meta["members"] or [])
                actual["ids"] = list(meta["members"] or [])
                attest_meta(step, meta, sets_meta, agent)
            return ok

        if not produces:
            return False
        meta = sets_meta.get(produces)
        if not meta:
            return False

        if enforce:
            ok, reason, proof, _ = _evaluate_meta(step, meta, sets_meta, agent)
            if not ok:
                self._log(
                    "strict_gate",
                    f"{kind or 'step'} denied: uid={step.get('uid')} reason={reason} produces={produces}",
                )
                return False
            if strict_write:
                if meta.get("by_step") != step.get("uid"):
                    self._log(
                        "strict_gate",
                        f"{kind or 'step'} denied: uid={step.get('uid')} reason=by_step_mismatch produces={produces}",
                    )
                    return False
                stored_proof = meta.get("proof")
                if not stored_proof:
                    self._log(
                        "strict_gate",
                        f"{kind or 'step'} denied: uid={step.get('uid')} reason=missing_proof produces={produces}",
                    )
                    return False
                if proof and stored_proof != proof:
                    self._log(
                        "proof_mismatch",
                        f"produces={produces} uid={step.get('uid')} old={stored_proof} new={proof}",
                    )
                    return False
            return True

        if kind == "hop":
            return bool(meta) and meta.get("by_step") == step.get("uid")

        if kind in {"node_feature", "node_feature_scan"}:
            return bool(meta)

        if produces:
            return produces in sets_meta
        return False


# ---- helpers for strict alignment ----
def _is_record_list(lst: Any) -> bool:
    return isinstance(lst, list) and len(lst) > 0 and isinstance(lst[0], dict)


def _sig(item: Any) -> str:
    if isinstance(item, dict):
        for key in ("to", "mid", "src", "id"):
            val = item.get(key)
            if val is not None:
                return str(val)
        return ""
    if item is None:
        return ""
    return str(item)


def _bind_from_aligned(expect_from: str, used_ids: List[Any], sets_meta: Dict[str, Any]) -> bool:
    if not expect_from:
        return True
    if expect_from.startswith("ret:"):
        target = expect_from.split(":", 1)[1]
        return bool(used_ids) and all(str(x) == target for x in (used_ids or []))
    meta = (sets_meta or {}).get(expect_from) or {}
    actual = meta.get("actual") or {}
    raw = (actual.get("members") or meta.get("members") or [])
    if not raw:
        return False
    if _is_record_list(raw):
        base = {sig for sig in (_sig(x) for x in raw) if sig}
        used = {sig for sig in (_sig(u) for u in (used_ids or [])) if sig}
        return bool(used) and used.issubset(base)
    base = {str(x) for x in raw}
    used = {str(u) for u in (used_ids or [])}
    return bool(used) and used.issubset(base)


def _type_chain_ok(type_chain: List[Any], src_ids: List[str], dst_ids: List[str], agent) -> bool:
    if not agent or not hasattr(agent, "_safe_node_type"):
        return True

    def _normt(val: Any) -> str:
        gf = getattr(agent, "gfunc", None)
        if gf is not None and hasattr(gf, "_normalize_type_key"):
            try:
                return gf._normalize_type_key(val)  # type: ignore[attr-defined]
            except Exception:
                pass
        return str(val).strip().lower()

    src_ok = any(_normt(agent._safe_node_type(nid)) == _normt(type_chain[0]) for nid in (src_ids or []))
    dst_ok = any(_normt(agent._safe_node_type(nid)) == _normt(type_chain[-1]) for nid in (dst_ids or []))
    return src_ok and dst_ok


def _json_default(val: Any):
    if isinstance(val, set):
        try:
            return sorted(val)
        except TypeError:
            return sorted(map(str, val))
    if isinstance(val, tuple):
        return list(val)
    return str(val)


def _stable_hash(obj: Any) -> str:
    payload = json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _members_from_meta(meta: Dict[str, Any]) -> List[Any]:
    if not isinstance(meta, dict):
        return []
    members = meta.get("members")
    if members is None:
        members = (meta.get("actual") or {}).get("members")
    if members is None:
        return []
    if isinstance(members, list):
        return members
    if isinstance(members, tuple):
        return list(members)
    return []


def _value_from_meta(meta: Dict[str, Any]) -> Any:
    if not isinstance(meta, dict):
        return None
    if "value" in meta:
        return meta.get("value")
    actual = meta.get("actual") or {}
    if isinstance(actual, dict) and "value" in actual:
        return actual.get("value")
    return None


def _recompute_set_operation(kind: str, requires: List[str], sets_meta: Dict[str, Any]) -> Optional[List[Any]]:
    if not kind or not requires:
        return None
    def _as_id_set(members: Any) -> Optional[Set[Any]]:
        if members is None:
            return set()
        if not isinstance(members, list):
            return None
        if any(isinstance(x, dict) for x in members):
            return None
        return set(members)

    pools: List[Set[Any]] = []
    for name in requires:
        src_meta = (sets_meta or {}).get(name) or {}
        members = _members_from_meta(src_meta)
        normalized = _as_id_set(members)
        if normalized is None:
            return None
        pools.append(normalized)
    if not pools:
        return None
    kind_norm = str(kind).lower()
    if kind_norm in {"union"}:
        res: Set[Any] = set().union(*pools)
    elif kind_norm in {"intersect", "intersection"}:
        res = set(pools[0])
        for pool in pools[1:]:
            res &= set(pool)
    elif kind_norm in {"diff", "difference"}:
        res = set(pools[0])
        for pool in pools[1:]:
            res -= set(pool)
    else:
        return None
    return sorted(res)


def _evaluate_meta(
    step: Dict[str, Any],
    meta: Dict[str, Any],
    sets_meta: Dict[str, Any],
    agent,
) -> Tuple[bool, str, Optional[str], str]:
    if not isinstance(meta, dict):
        return False, "meta_not_dict", None, str(step.get("kind") or "").lower()

    actual = meta.get("actual")
    if not isinstance(actual, dict):
        actual = {}
    else:
        actual = _normalize_actual_hop(actual)
    kind_raw = actual.get("kind") or step.get("kind") or ""
    kind = str(kind_raw).lower()
    members = meta.get("members")
    if members is None:
        members = actual.get("members")
    if isinstance(members, tuple):
        members = list(members)
    if members is not None and not isinstance(members, list):
        return False, "members_not_list", None, kind
    members_list: List[Any] = list(members or [])

    value_present = "value" in meta or ("value" in actual)
    value = meta.get("value")
    if value is None and isinstance(actual, dict) and "value" in actual:
        value = actual.get("value")

    uid = step.get("uid")
    produces = step.get("produces")
    sets_meta = sets_meta or {}

    def _fail(reason: str) -> Tuple[bool, str, Optional[str], str]:
        return False, reason, None, kind

    def _normalize_jsonish(val: Any) -> str:
        if isinstance(val, (dict, list, tuple, set)):
            try:
                return json.dumps(val, ensure_ascii=False, sort_keys=True)
            except Exception:
                return str(val)
        if isinstance(val, bool):
            return "true" if val else "false"
        return "" if val is None else str(val)

    if kind == "retrieve":
        if not members_list:
            return _fail("empty_members")
        anchor = (step.get("retrieve") or {}).get("anchor_id")
        if anchor and str(anchor) not in {str(x) for x in members_list}:
            return _fail("anchor_mismatch")

    elif kind == "hop":
        hop_spec = step.get("hop") or {}
        spec_rel, spec_rev = StageDetectorSteps._canonical_rel(
            hop_spec.get("rel"), hop_spec.get("reverse", False)
        )
        actual_rel, actual_rev = StageDetectorSteps._canonical_rel(
            actual.get("rel"), actual.get("reverse", False)
        )
        if (actual_rel, actual_rev) != (spec_rel, spec_rev):
            return _fail("rel_mismatch")
        if not members_list:
            return _fail("empty_members")
        src_ids = actual.get("src_ids") or []
        if hop_spec.get("bind_from") and not _bind_from_aligned(hop_spec["bind_from"], src_ids, sets_meta):
            return _fail("bind_from_mismatch")
        type_chain = hop_spec.get("type_chain") or []
        if len(type_chain) >= 2 and not _type_chain_ok(type_chain, src_ids, members_list, agent):
            return _fail("type_chain_mismatch")

    elif kind in {"node_feature", "node_feature_scan"}:
        spec = step.get("node_feature") or step.get("node_feature_scan") or {}
        if str(actual.get("attr", "")) != str(spec.get("attr", "")):
            return _fail("attr_mismatch")
        ids = actual.get("ids")
        if ids is None:
            ids = meta.get("ids")
        if isinstance(ids, tuple):
            ids = list(ids)
        if not isinstance(ids, list) or not ids:
            return _fail("ids_not_list")
        bind_key = spec.get("id") or spec.get("from_set")
        if bind_key and not _bind_from_aligned(bind_key, ids, sets_meta):
            return _fail("bind_from_mismatch")

    elif kind in {"union", "intersect", "diff"}:
        requires = list(step.get(kind, {}).get("sets") or step.get("requires", []) or [])
        if requires and not all(r in sets_meta for r in requires):
            return _fail("requires_missing")
        if not members_list and kind != "diff":
            return _fail("empty_members")
        actual_sets = actual.get("sets")
        if requires and actual_sets:
            if [str(x) for x in actual_sets] != [str(x) for x in requires]:
                return _fail("sets_mismatch")
        recomputed = _recompute_set_operation(kind, requires, sets_meta)
        if recomputed is not None and sorted(members_list) != recomputed:
            return _fail("setop_mismatch")

    elif kind in {"twohop", "path", "pathfilter"}:
        spec = (
            step.get("twohop")
            or step.get("path")
            or step.get("pathfilter")
            or step.get("hop")
            or {}
        )
        if not members_list:
            return _fail("empty_members")
        src_ids = actual.get("src_ids") or []
        bind_key = spec.get("bind_from") or spec.get("from_set")
        if bind_key and not _bind_from_aligned(bind_key, src_ids, sets_meta):
            return _fail("bind_from_mismatch")
        exp_rels = spec.get("rels") or spec.get("rel_chain") or spec.get("relations") or []
        act_rels = actual.get("rels") or actual.get("rel_chain") or actual.get("relations") or []
        if exp_rels:
            exp_norm = [str(x) for x in exp_rels]
            act_norm = [str(x) for x in act_rels]
            if act_norm != exp_norm:
                return _fail("rels_mismatch")

    elif kind in {"filter", "sort", "topk"}:
        spec = step.get(kind) or step.get("filter") or {}
        src_ids = actual.get("src_ids") or []
        from_key = spec.get("from_set") or spec.get("bind_from")
        if from_key and not _bind_from_aligned(from_key, src_ids, sets_meta):
            return _fail("bind_from_mismatch")
        helper_override = bool(actual.get("helper_override"))
        if from_key and not helper_override:
            base_meta = (sets_meta or {}).get(from_key) or {}
            base_raw = _members_from_meta(base_meta)
            if base_raw and _is_record_list(base_raw):
                base = {sig for sig in (_sig(x) for x in base_raw) if sig}
                cur = {sig for sig in (_sig(x) for x in (members_list or [])) if sig}
            else:
                base = {str(x) for x in base_raw}
                cur = {str(x) for x in (members_list or [])}
            if base and cur and not cur.issubset(base):
                return _fail("members_not_subset")
        if kind == "topk":
            k = spec.get("k")
            if k is None:
                k = actual.get("k")
            try:
                k_int = int(k) if k is not None else None
            except (ValueError, TypeError):
                k_int = None
            if k_int is not None and len(members_list) > k_int:
                return _fail("topk_overflow")
        if kind == "filter":
            exp_attr = spec.get("attr")
            if exp_attr is not None and str(actual.get("attr", "")) != str(exp_attr):
                return _fail("attr_mismatch")
            exp_op = spec.get("op")
            if exp_op is not None and str(actual.get("op", "")).lower() != str(exp_op).lower():
                return _fail("op_mismatch")
            if "value" in spec:
                if _normalize_jsonish(actual.get("value")) != _normalize_jsonish(spec.get("value")):
                    return _fail("value_mismatch")
        if kind == "sort":
            exp_attr = spec.get("attr")
            if exp_attr is not None and str(actual.get("attr", "")) != str(exp_attr):
                return _fail("attr_mismatch")
            exp_dir = str(spec.get("dir") or "ASC").upper()
            act_dir = str(actual.get("dir") or "").upper()
            if act_dir and act_dir != exp_dir:
                return _fail("dir_mismatch")
        if kind == "topk":
            exp_k = spec.get("k")
            act_k = actual.get("k")
            if exp_k is not None and act_k is not None:
                try:
                    if int(exp_k) != int(act_k):
                        return _fail("k_mismatch")
                except (ValueError, TypeError):
                    return _fail("k_mismatch")
        if not members_list:
            return _fail("empty_members")

    elif kind in {"count", "exists", "aggregate", "min", "max", "sum", "avg"}:
        if not value_present:
            return _fail("value_missing")
        if kind == "count":
            if not isinstance(value, int) or value < 0:
                return _fail("count_invalid")
        elif kind == "exists":
            if not isinstance(value, (bool, int)):
                return _fail("exists_invalid")
        else:
            if value is None:
                return _fail("value_missing")

    else:
        # Generic guard: ensure there is observable output.
        has_members = bool(members_list)
        has_value = value_present and value is not None
        if not has_members and not has_value:
            return _fail("no_effect")

    proof_fields: Dict[str, Any] = {}
    if members is not None:
        proof_fields["members"] = members_list
    if value_present:
        proof_fields["value"] = value
    proof_fields["actual"] = actual
    proof = _stable_hash(proof_fields)
    return True, "", proof, kind


def attest_meta(
    step: Dict[str, Any],
    meta: Dict[str, Any],
    sets_meta: Dict[str, Any],
    agent,
) -> Tuple[bool, str, Optional[str]]:
    if not isinstance(meta, dict):
        return False, "meta_not_dict", None
    actual = meta.setdefault("actual", {})
    if not isinstance(actual, dict):
        actual = {}
        meta["actual"] = actual
    if "kind" not in actual and step.get("kind"):
        actual["kind"] = step["kind"]
    ok, reason, proof, _ = _evaluate_meta(step, meta, sets_meta, agent)
    if ok and proof:
        meta["proof"] = proof
    return ok, reason, proof
