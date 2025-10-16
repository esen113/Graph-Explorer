# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List, Tuple, Deque, Callable, Any, Dict, Optional, Set
from collections import defaultdict, deque
import re
import os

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


def _stage_key_postprocess(step: Dict[str, Any]) -> Optional[Tuple[str, Any, Any]]:
    prod = step.get("produces")
    op = (step.get("postprocess") or {}).get("operation")
    return ("postprocess", op, prod) if prod else None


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
    if kind == "postprocess":
        return _stage_key_postprocess(step)
    if kind == "node_feature":
        return _stage_key_node_feature(step)
    return None


STAGE_DEDUP_ON = os.getenv("TOT_STAGE_DEDUP", "1") != "0"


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

        # runtime containers
        self._bucket: Dict[Tuple, List[Any]] = {}
        self._done_uids: Set[Any] = set()
        self._done_keys: Set[Tuple] = set()
        self.reset_runtime()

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
          - postprocess：其 requires 都已存在于 state.sets_meta；若 produces 不在 sets_meta，自动登记。
        """
        step = self.current_step()
        if not step:
            return False
        return self._is_step_done(step, state)

    def current(self) -> dict:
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
                return f"[{uid}] hop: {tc_s} ⇒ {stp.get('produces','')}"
            if kd == "retrieve":
                aid = stp.get("retrieve", {}).get("anchor_id", "")
                return f"[{uid}] retrieve: {aid}"
            if kd == "postprocess":
                op = stp.get("postprocess", {}).get("operation", "")
                sets = stp.get("postprocess", {}).get("sets", [])
                return f"[{uid}] {op}({', '.join(sets)}) ⇒ {stp.get('produces','')}"
            if kd == "node_feature":
                nf = stp.get("node_feature", {}) or {}
                nid = nf.get("id") or "?"
                attr = nf.get("attr") or "?"
                return f"[{uid}] node_feature id={nid} attr={attr} ⇒ {stp.get('produces','')}"
            if kd == "node_feature_scan":
                nfs = stp.get("node_feature_scan", {}) or {}
                from_set = nfs.get("from_set") or "?"
                attr = nfs.get("attr") or "?"
                topk = nfs.get("topk")
                topk_str = f" topk={topk}" if topk is not None else ""
                return (
                    f"[{uid}] node_feature_scan from={from_set} attr={attr}{topk_str} ⇒ {stp.get('produces','')}"
                )
            return f"[{uid}] {kd} ⇒ {stp.get('produces','')}"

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
        return {"idx": i, "cur": cur_desc, "nxt": nxt_desc, "rel": rel, "rels": rels}
    def _format_step_line(self, i: int, st: Dict[str, Any]) -> str:
        """Format one linear step into a short, human-readable English line."""
        k = st.get("kind")
        uid = st.get("uid", f"step{i}")
        out = ""
        if k == "retrieve":
            kw = self._display_kw(st)
            out = f"{i}. Retrieve {kw}"
            if uid:
                out += f" | uid={uid}"
            return out
        elif k == "hop":
            hp = st.get("hop", {}) or {}
            tc = " → ".join(hp.get("type_chain", []) or [])
            frm = hp.get("bind_from")
            out = f"{i}. Hop: {tc or '?'}  from {frm}  →  {st.get('produces')}"
        elif k == "postprocess":
            pp = st.get("postprocess", {}) or {}
            # Use natural language + lowercase to avoid looking like a callable action name
            op = (pp.get("operation") or "combine").lower()
            sets = ", ".join(pp.get("sets", []) or [])
            bind = st.get("produces") or ""
            # Make it explicit that this is internal / no Action is required or allowed
            out = (
                f"{i}. [postprocess] {op} of ({sets}) ⇒ {bind}  "
                "# internal step; no Action required/allowed"
            )
        elif k == "node_feature":
            nf = st.get("node_feature", {}) or {}
            nid = nf.get("id") or "?"
            attr = nf.get("attr") or "?"
            out = f"{i}. NodeFeature id={nid} attr={attr}  →  {st.get('produces')}"
        elif k == "node_feature_scan":
            nfs = st.get("node_feature_scan", {}) or {}
            from_set = nfs.get("from_set") or "?"
            attr = nfs.get("attr") or "?"
            topk = nfs.get("topk")
            topk_str = f" topk={topk}" if topk is not None else ""
            out = (
                f"{i}. NodeFeatureScan from={from_set} attr={attr}{topk_str}  →  {st.get('produces')}"
            )
        else:
            out = f"{i}. {k or 'step'} → {st.get('produces')}"
        if uid:
            out += f"  | uid={uid}"
        return out

    def hint(self) -> str:
        """把完整 Plan + 当前下一步合在一起，先全局后局部，避免模型误以为已完成。"""
        if not self.enabled:
            return ""
        plan_lines = ["[Plan]"]
        for i, st in enumerate(self.steps):
            plan_lines.append(self._format_step_line(i, st))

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
        produces = nxt.get("produces") or ""
        uid = nxt.get("uid")
        if kind == "retrieve":
            now_line = f"You are on step {next_idx}: Next **{kind}** | requires: {requires} | uid={uid}"
            kw_disp = self._display_kw(nxt)
            if kw_disp:
                now_line += f" | keyword: {kw_disp}"
        elif kind == "postprocess":
            now_line = (
                f"You are on step {next_idx}: Next **{kind}**"
                f" | requires: {requires} | produces: {produces} | uid={uid}"
            )
            pp = nxt.get("postprocess", {}) or {}
            op = (pp.get("operation") or "combine").lower()
            # requires / produces were already computed above
            now_line += (
                "\n[Instruction] This is an **internal postprocess** step handled automatically. "
                "Do **not** output any new Action (in particular, do not invent action names like "
                "`INTERSECT` / `UNION` / `JOIN`). "
                f"The system will apply **{op}** over {requires} and record the result as `{produces}`. "
                "Your **next Action must be `Finish`**: in your Thought, state that the merge is complete "
                "and you can give the final answer, then output **one and only one** Finish JSON."
            )
        else:
            now_line = (
                f"You are on step {next_idx}: Next **{kind}**"
                f" | requires: {requires} | produces: {produces} | uid={uid}"
            )
        return "\n".join(plan_lines + ["", now_line])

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
        kind = step.get("kind")
        produces = step.get("produces")
        # 确保状态字典存在键（GraphAgent 会在 __init__ 模板里建好；这里仍兜底）
        sets_meta: Dict[str, Any] = state.setdefault("sets_meta", {})
        retrieved_anchors: Dict[str, Any] = state.setdefault("retrieved_anchors", {})

        if kind == "retrieve":
            aid = step.get("retrieve", {}).get("anchor_id")
            ok = bool(aid) and (aid in retrieved_anchors)
            if ok and produces and produces not in sets_meta:
                sets_meta[produces] = {
                    "by_step": step.get("uid"),
                    "actual": {"kind": "retrieve", "members": [aid]},
                }
            return ok

        if kind == "hop":
            if not produces:
                return False
            meta = sets_meta.get(produces)
            agent = getattr(self, "agent", None)
            strict_on = bool(getattr(agent, "strict_hop", False))
            strict_write = bool(getattr(agent, "strict_write", False))
            if not strict_on:
                return bool(meta) and meta.get("by_step") == step.get("uid")
            if not meta:
                return False
            actual = meta.get("actual") or {}
            hop_spec = step.get("hop") or {}
            if strict_write and meta.get("by_step") != step.get("uid"):
                return False
            mem_src = meta if strict_write else actual
            if str(actual.get("rel", "")) != str(hop_spec.get("rel", "")):
                return False
            if bool(actual.get("reverse", False)) != bool(hop_spec.get("reverse", False)):
                return False
            members = mem_src.get("members") or []
            if not members:
                return False
            exp_from = hop_spec.get("bind_from")
            if exp_from and not _bind_from_aligned(exp_from, actual.get("src_ids") or [], sets_meta):
                return False
            type_chain = hop_spec.get("type_chain") or []
            if len(type_chain) >= 2:
                if not _type_chain_ok(type_chain, actual.get("src_ids") or [], members, agent):
                    return False
            return True

        if kind == "postprocess":
            reqs = list(step.get("requires", []) or [])
            ready = all(r in sets_meta for r in reqs)
            if ready:
                if produces and produces not in sets_meta:
                    sets_meta[produces] = {
                        "by_step": step.get("uid"),
                        "op": (step.get("postprocess") or {}).get("operation"),
                    }
                return True
            return False

        if kind in {"node_feature", "node_feature_scan"}:
            if not produces:
                return False
            meta = sets_meta.get(produces)
            agent = getattr(self, "agent", None)
            strict_on = bool(getattr(agent, "strict_nf", False))
            strict_write = bool(getattr(agent, "strict_write", False))
            if not strict_on:
                return bool(meta)
            if not meta:
                return False
            actual = meta.get("actual") or {}
            spec = step.get("node_feature") or step.get("node_feature_scan") or {}
            if strict_write and meta.get("by_step") != step.get("uid"):
                return False
            if str(actual.get("attr", "")) != str(spec.get("attr", "")):
                return False
            exp_from = spec.get("id") or spec.get("from_set")
            if exp_from and not _bind_from_aligned(exp_from, actual.get("ids") or [], sets_meta):
                return False
            return True

        # 未知种类：退化为“只要 produces 已存在即视作完成”
        if produces:
            return produces in sets_meta
        return False


# ---- helpers for strict alignment ----
def _bind_from_aligned(expect_from: str, used_ids: List[str], sets_meta: Dict[str, Any]) -> bool:
    if not expect_from:
        return True
    if expect_from.startswith("ret:"):
        target = expect_from.split(":", 1)[1]
        return bool(used_ids) and all(str(x) == target for x in (used_ids or []))
    meta = (sets_meta or {}).get(expect_from) or {}
    actual = meta.get("actual") or {}
    members = set(actual.get("members") or meta.get("members") or [])
    if not members:
        return False
    return bool(used_ids) and set(used_ids).issubset(members)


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
