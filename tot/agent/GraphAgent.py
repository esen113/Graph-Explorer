

import os, re, json, copy, logging, random, datetime, uuid, string, time, collections, shutil, hashlib
import importlib.util
from typing import List, Dict, Any, Set, Optional, Tuple, Iterable, Sequence
from types import SimpleNamespace
from gpt4_eval import gpt4_score
from dataclasses import dataclass, field
from tot.agent.stage_detector import StageDetectorSteps, attest_meta
from tot.agent.analytics import StageAnalytics

# ------------- Stage-mode -------------
from tot.agent.stage_manager import StageManager, MAX_BACKBONE_CHARS
from tot.agent.types import StepOutcome
from tot.utils.json_fallback import safe_json_loads
from tot.agent.search_node import SearchNode

logger = logging.getLogger(__name__)
try:
    from tot.prompts.graph_prompts import (
        GRAPH_DEFINITION,
        EXAMPLES as BASE_EXAMPLES,
        GRAPH_AGENT_INSTRUCTION,
    )
except ImportError:
    GRAPH_DEFINITION = {}
    BASE_EXAMPLES = {}
    GRAPH_AGENT_INSTRUCTION = ""

from tot.prompts.freebase_system_prompt import (
    FREEBASE_SYSTEM_PROMPT,
    FREEBASE_ONE_SHOT_EXAMPLE,
    FREEBASE_FEWSHOT_POOL,
)
from tot.utils.relation_filter import RelationFilter
from tot.utils.relation_alias import load_alias_inverse_map
from tot.utils.relation_embeddings import (
    RelationEmbeddingStore,
    download_relation_asset,
    load_relation_store,
)

_ERROR_MESSAGES = {
    "rel_banned": "rel_banned: The relation is banned by ban_edges.",
    "attr_invalid": "ERROR: attr_invalid: The feature is not available for that node.",
    "features_unknown": "ERROR: features_unknown: No features are known for this node in the latest observation.",
    "k_too_large": "k_too_large: 'k' must be ≤ 3.",
    "id_not_retrieved": "id_not_retrieved: You used an ID not yet retrieved.",
    "not_found": "not_found: The keyword you used returned no node.",
    "parse": "parse error: Could not parse your JSON.",
    "unknown_fn": "unknown_fn: The action name is not recognized.",
    "value_missing": "ERROR: value_missing: The requested feature is missing.",
    "invalid_node_type": "invalid node type for that relation.",
    "no_such_neighbor": "no neighbor found for that relation from the node",
    "rel_unknown": "rel_unknown: The relation is undefined in the whole graph.",
    # 自定义
    "only_choose_most_relevance_node_id_relate_to_question_to_hope_only_one_src_allowed": "You must pick exactly ONE source node (the most relevant) for a Hop (ForwardHop/ReverseHop).",
    "maybe_you_need_reverse": "ERROR: maybe_you_need_reverse: Forward direction is invalid, but reverse might work. Try ReverseHop.",
    "MIXED_TYPE_SRC_HOP": "multi-source hop requires all src nodes to share the same node_type",
    "need_hop_after_retrieve": "ERROR: need_hop_after_retrieve: You must ForwardHop (or ReverseHop) or NodeFeature right after a RetrieveNode.",
    "need_hop_chain": "ERROR: need_hop_chain: After a Hop (ForwardHop/ReverseHop), you may only call ForwardHop, ReverseHop, NodeFeature, Filter, OrderBy, TopK, Union, Intersect, or Finish.",
    "repeated_retrieve": "Consecutive RetrieveNode calls are not allowed.",
    "nodetype_keyword": "you can only retrieve entity not nodetype",
    "repeated_keyword": "repeated_keyword: The keyword was already used.",
    "duplicate_action": "ERROR: duplicate_action: This action was executed before. Summarize what has been done and plan the next step.",
    "duplicate_thought": "ERROR: duplicate_thought: This thought was already given before. Summarize what has been done and plan the next step.",
    "anchor_pool_empty": "anchor_pool_empty: starting-id(anchor pool) is empty.",
    "unknown_set_id": "ERROR: unknown_set_id: Use only set IDs shown in the Set Registry (e.g., S0, S1...).",
}

_OBS_BLOCK_PATTERN = re.compile(
    r"(?ms)(^\s*Observation:.*?)(?=\n(?:Thought:|Action:|Reflection|Do not repeat|System:|\Z))"
)



# ---- Validation helper copy (English) ----
_TIPS_EN = {
    "need_hop_after_retrieve": "Next step must be ForwardHop (or ReverseHop) or NodeFeature: pick one ID from the last Observation.",
    "need_hop_chain": "After a Hop (ForwardHop/ReverseHop) you may only call ForwardHop, ReverseHop, NodeFeature, Filter, OrderBy, TopK, Union, Intersect, or Finish. One extra Retrieve is allowed right after the first successful Hop.",
    "repeated_retrieve": "Consecutive Retrieve calls are forbidden.",
    "retr_budget_exhausted": "Extra Retrieve already used for this Hop-chain.",
}


# Alias mapping for Hop directions
HOP_ALIAS = {
    "ForwardHop": ("Hop", False),
    "ReverseHop": ("Hop", True),
}


def _canon_action(act: dict) -> dict:
    """Map ForwardHop/ReverseHop to base Hop with proper reverse flag."""
    if not isinstance(act, dict):
        return act
    name = (act.get("name") or "").strip()
    args = dict(act.get("args") or {})
    if name in HOP_ALIAS:
        base, forced_rev = HOP_ALIAS[name]
        args["reverse"] = bool(forced_rev)
        name = base
    return {"name": name, "args": args}


def _norm(s: Any) -> str:
    """
    把输入统一成『小写、单空格分隔』的纯字符串。
    - None   → ""
    - list/tuple → 先 join 成空格分隔
    - 其它类型 → 直接 str() 后处理
    """
    if s is None:
        return ""
    if isinstance(s, (list, tuple)):
        s = " ".join(map(str, s))
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(string.punctuation)
    return s


def _norm_type(s):
    """Normalize node_type keys similar to graph_funcs._normalize_type_key."""
    if s is None:
        return ""
    s = str(s).strip().lower()
    for suf in ("_nodes", "_node", " nodes", " node"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    if len(s) > 1 and s.endswith("s"):
        s = s[:-1]
    return s


def EM(a: str, b: str) -> bool:
    """Exact Match(忽略大小写和多余空格)"""
    return _norm(a) == _norm(b)


def _extract_json_block(txt: str) -> str | None:
    """返回 txt 中第一段平衡的大括号 JSON 字符串，找不到则返 None。"""
    stack, start = [], None
    for i, ch in enumerate(txt):
        if ch == "{":
            if not stack:
                start = i
            stack.append("{")
        elif ch == "}":
            if stack:
                stack.pop()
            if not stack and start is not None:
                return txt[start : i + 1]
    return None


def _heal_action_json_braces(s: str) -> str:
    """Try to make common 'double-brace' outputs JSON‑parsable without being too aggressive.
    Only fixes a few safe patterns and small mismatches (≤ 2 braces)."""
    if not isinstance(s, str):
        return s
    t = s.strip()

    # 0) 去掉可能残留的 'Action:' 前缀（双重保险；_call_llm 已处理过）
    t = re.sub(r'^\s*(Action|\u52A8\u4F5C)\s*:\s*', '', t, flags=re.I)

    # 1) 针对 args 位置常见的 '{{' → '{'
    t = re.sub(r'("args"\s*:\s*)\{\s*\{', r'\1{', t)
    # 末尾 '}}' 紧跟逗号/右括号/行尾的 → 收敛成 '}'
    t = re.sub(r'\}\s*\}\s*(?=(\s*[,}\]]|\s*$))', r'}', t)

    # 2) 外层多一层：'{{ ... }}' → '{ ... }'（最多剥两层，防止过度）
    for _ in range(2):
        t_strip = t.strip()
        if t_strip.startswith('{{') and t_strip.endswith('}}'):
            t = t_strip[1:-1]
        else:
            break

    # 3) 小范围配平（只在差值≤2时补/剥一侧，不做全局替换）
    open_n = t.count('{')
    close_n = t.count('}')
    diff = open_n - close_n
    if diff > 0 and diff <= 2:
        t = t + ('}' * diff)
    elif diff < 0 and -diff <= 2:
        t = ('{' * (-diff)) + t

    # 3.1) 配平后再检查一次外层双花括号（防止配平把 '}' 补回后又变成 '{{...}}'）
    for _ in range(2):
        t_strip = t.strip()
        if t_strip.startswith('{{') and t_strip.endswith('}}'):
            t = t_strip[1:-1]
        else:
            break

    return t


def _strip_md_code_fences(s: str) -> str:
    if not isinstance(s, str):
        return s
    t = s.strip()
    # ```json / ``` 开头、``` 结尾
    t = re.sub(r'^\s*```[a-zA-Z0-9_-]*\s*', '', t)
    t = re.sub(r'\s*```\s*$', '', t)
    return t


def _preclean_action_text(s: str) -> str:
    if not isinstance(s, str):
        return s
    t = _strip_md_code_fences(s)
    # 去掉可能的 "Action:" / "动作:" / "行动:" 前缀（区分大小写不敏感）
    t = re.sub(r'^\s*(Action|\u52A8\u4F5C|\u884C\u52A8)\s*:\s*', '', t, flags=re.I)
    # 去除首尾多余空白
    return t.strip()


def _prepend_question(base_text: str, question: str) -> str:
    """Ensure `Question: <question>` is at the top of `base_text` without duplicates."""
    base_text = base_text or ""
    if not question or not question.strip():
        return base_text

    q = question.strip()
    qline = f"Question: {q}"

    # Remove duplicate question lines (case-insensitive, allowing extra whitespace)
    pattern = re.compile(
        rf"(?im)^\s*question\s*:\s*{re.escape(q)}\s*\n*",
    )
    cleaned = re.sub(pattern, "", base_text)

    stripped = cleaned.lstrip()
    if stripped.startswith(qline):
        return stripped

    return f"{qline}\n\n{stripped}" if stripped else f"{qline}\n\n"


@dataclass
class Node:
    id: str
    node_type: str = ""  # ← 新增默认值
    name: str = ""  # ← 已有默认值
    relations: List[str] = field(default_factory=list)
    features: List[str] = field(default_factory=list)


class GraphAgent:
    SET_PREVIEW_LIMIT = 8
    enforce_finish_only: bool = False
    def _looks_like_action_json(self, text: str) -> bool:
        if not isinstance(text, str):
            return False
        blk = _extract_json_block(text)
        if not blk:
            return False
        return bool(re.search(r'"name"\s*:', blk)) or bool(re.search(r'"args"\s*:', blk))

    def _neutral_thought_text(self) -> str:
        text = (self.thought_placeholder or "I should decide the next action based on the current context.").strip()
        if not text:
            text = "I should decide the next action based on the current context."
        if getattr(self, "thought_include_nonce", False):
            qid = getattr(self, "_qid", "")
            counter = int(getattr(self, "_thought_counter", 0))
            token = hashlib.sha1(f"{qid}|{counter}".encode("utf-8")).hexdigest()[:8]
            self._thought_counter = counter + 1
            text = f"{text} [t={token}]"
        return text

    def _fallback_thought_text(self, *, phase: str) -> str:
        if phase in {"reflection", "reflection_thought"}:
            text = (self.reflection_thought_placeholder or "I should correct the last action based on the error.").strip()
            return text if text else "I should correct the last action based on the error."
        return self._neutral_thought_text()

    def _sanitize_thought_output(self, resp: str, *, phase: str = "thought") -> str:
        """Extract a single-line thought content (WITHOUT a leading ``Thought:``).

        Some chat models (e.g. Qwen-style) may emit ``<think>``/``<analysis>`` blocks
        even when instructed to output exactly one Thought line. This helper
        removes those tags and tries to salvage a minimal, actionable sentence
        from the rest of the output.
        """
        if not isinstance(resp, str):
            resp = str(resp)

        raw = _strip_md_code_fences(resp.strip())
        if not raw:
            return "…"

        lines = raw.splitlines()
        thought_line_idx = None
        thought_line_payload = ""

        for idx, ln in enumerate(lines):
            m = re.match(r'^\s*thought\s*:\s*(.*)\s*$', ln, flags=re.I)
            if m:
                thought_line_idx = idx
                thought_line_payload = (m.group(1) or "").strip()
                break

        def _strip_reasoning_tags(text: str) -> str:
            t = str(text or "")
            t = re.sub(r'</?\s*think\s*>', '', t, flags=re.I)
            t = re.sub(r'</?\s*analysis\s*>', '', t, flags=re.I)
            return t

        def _clean_inline(text: str) -> str:
            t = _strip_reasoning_tags(text)
            t = re.sub(r'^\s*thought\s*:\s*', '', t, flags=re.I)
            t = re.split(r'(?i)(?:\bAction\s*:|\bReflection\s*:|\bObservation\s*:)', t)[0]
            t = re.sub(r'\s+', ' ', t).strip()
            return t

        core = _clean_inline(thought_line_payload)

        candidate_blob = ""
        if not core:
            # Prefer the inside of an explicit <think>/<analysis> block if present.
            m_blk = re.search(
                r'(?is)<\s*(think|analysis)\s*>(.*?)<\s*/\s*\1\s*>',
                raw,
            )
            if m_blk:
                candidate_blob = (m_blk.group(2) or "").strip()

            # Otherwise, look at the lines after the Thought line (if any).
            if not candidate_blob:
                start = (thought_line_idx + 1) if thought_line_idx is not None else 0
                tail_lines = []
                for ln in lines[start:]:
                    s = ln.strip()
                    if not s:
                        continue
                    if re.fullmatch(r'</?\s*(think|analysis)\s*>', s, flags=re.I):
                        continue
                    if re.match(r'^\s*(Action|Reflection|Observation)\s*:', s, flags=re.I):
                        break
                    tail_lines.append(s)
                candidate_blob = "\n".join(tail_lines).strip()

        if candidate_blob and not core:
            core = _clean_inline(candidate_blob)

        if not core and self._looks_like_action_json(raw):
            return self._fallback_thought_text(phase=phase)

        def _pick_best_sentence(text: str) -> str:
            t = _strip_reasoning_tags(text)
            t = re.sub(r'^\s*thought\s*:\s*', '', t, flags=re.I).strip()
            t = re.sub(r'\s+', ' ', t).strip()
            t = re.split(r'(?i)(?:\bAction\s*:|\bReflection\s*:|\bObservation\s*:)', t)[0].strip()
            if not t:
                return ""

            # Rough sentence split across common punctuation.
            sents = [s.strip() for s in re.split(r'(?<=[\.\!\?\u3002\uff01\uff1f])\s+', t) if s.strip()]
            if not sents:
                sents = [t]

            kw = re.compile(
                r'(?i)\b(retrievenode|forwardhop|reversehop|nodefeature|filter|orderby|topk|union|intersect|diff|expand|finish|retrieve|hop)\b'
            )
            mid = re.compile(r'\bm\.[0-9a-z_]+\b', flags=re.I)
            filler = re.compile(r'(?i)^\s*(okay|sure|alright|well|so|let\'s|lets|i\'ll|i will|we will)\b')

            best = sents[0]
            best_score = -10_000
            for i, s in enumerate(sents):
                score = 0
                if kw.search(s):
                    score += 3
                if mid.search(s):
                    score += 2
                if re.search(r'(?i)\b(first|next|should|need to|plan to)\b', s):
                    score += 1
                if 20 <= len(s) <= 220:
                    score += 1
                if filler.search(s):
                    score -= 1
                if score > best_score:
                    best_score = score
                    best = s
            return best.strip()

        core = _pick_best_sentence(core) if core else ""

        # Final guardrails.
        core = _clean_inline(core)
        if self._looks_like_action_json(core):
            return self._fallback_thought_text(phase=phase)
        if not core:
            core = "…"
        if len(core) > 2000:
            core = core[:2000].rstrip()
        return core

    @staticmethod
    def _format_thought_line(thought: str) -> str:
        """Format a scratchpad-ready Thought line from sanitized thought content."""
        t = str(thought or "").strip()
        t = re.sub(r'^\s*thought\s*:\s*', '', t, flags=re.I)
        t = re.sub(r'\s+', ' ', t).strip()
        if not t:
            t = "…"
        return f"Thought: {t}"

    def __init__(self, llm, args, prompt_tmpl):
        self.max_steps = getattr(args, "max_steps", 200)
        backend = getattr(args, "kg_backend", "json").lower().strip()
        # few-shot & definition
        ex_map = dict(BASE_EXAMPLES)
        dataset_key = (args.dataset or "").strip()
        self._base_examples = ex_map.get(dataset_key, "")
        # Freebase few-shot池；支持 TOT_PROMPT_EXAMPLE_SEED 控制挑选
        self._fb_example_pool = [
            ex.strip()
            for ex in (FREEBASE_FEWSHOT_POOL or [])
            if isinstance(ex, str) and ex.strip()
        ] if backend == "freebase_sparql" else []
        self._example_seed = os.getenv("TOT_PROMPT_EXAMPLE_SEED", "")
        # 初始化 examples（后续 reset_episode 会按题目重选）
        if backend == "freebase_sparql" and self._fb_example_pool:
            first_ex = self._fb_example_pool[0]
            parts = [self._base_examples.strip(), first_ex]
            self.examples = "\n\n".join([p for p in parts if p])
        else:
            self.examples = self._base_examples
        self.graph_def = GRAPH_DEFINITION.get(args.dataset, "")

        self.agent_prompt = prompt_tmpl
        self.prompt_instruction = GRAPH_AGENT_INSTRUCTION
        self.prompt_instruction_block = ""
        self.system_prompt = "GraphAgent"
        self.llm = llm
        # run.py will inject runtime attrs like:
        #   self._log_dir, self._qid
        self.temperature = getattr(args, "temperature", 0.0)
        self.eval_mode = getattr(args, "eval_mode", "exact")
        allow_dup_env = os.getenv("TOT_ALLOW_DUP_THOUGHT")
        self.allow_duplicate_thought = bool(getattr(args, "allow_duplicate_thought", False))
        if allow_dup_env is not None:
            self.allow_duplicate_thought = allow_dup_env.strip().lower() in {"1", "true", "yes", "on"}
        thought_mode_env = (
            getattr(args, "thought_mode", None)
            or os.getenv("TOT_THOUGHT_MODE")
            or ""
        ).strip().lower()
        neutral_env = os.getenv("TOT_NEUTRAL_THOUGHT")
        if neutral_env is not None and neutral_env.strip().lower() in {"1", "true", "yes", "on"}:
            thought_mode_env = "neutral"
        if thought_mode_env in {"neutral", "placeholder", "recap_neutral", "fixed"}:
            self.thought_mode = "neutral"
        else:
            self.thought_mode = "model"
        self.thought_placeholder = os.getenv("TOT_THOUGHT_PLACEHOLDER") or (
            "I should decide the next action based on the current context."
        )
        self.reflection_thought_placeholder = os.getenv("TOT_REFLECTION_THOUGHT_PLACEHOLDER") or (
            "I should correct the last action based on the error."
        )
        thought_nonce_env = os.getenv("TOT_THOUGHT_NONCE")
        if thought_nonce_env is not None:
            self.thought_include_nonce = thought_nonce_env.strip().lower() in {"1", "true", "yes", "on"}
        else:
            self.thought_include_nonce = not self.allow_duplicate_thought
        if self.thought_mode == "neutral" and (not self.allow_duplicate_thought) and thought_nonce_env is None:
            # Prefer training-style neutral placeholder without nonce when explicitly enabled.
            self.allow_duplicate_thought = True
            self.thought_include_nonce = False
        self.rel_usage_count: collections.defaultdict[str, int] = collections.defaultdict(int)

        # Optional relation alias map (alias -> canonical) for schema-noisy SFT.
        self.rel_alias_inverse: Dict[str, str] = {}
        explicit_alias = getattr(args, "rel_alias_map", None)
        if isinstance(explicit_alias, dict):
            try:
                self.rel_alias_inverse = {
                    str(k): str(v)
                    for k, v in explicit_alias.items()
                    if v is not None and str(v).strip()
                }
            except Exception:
                self.rel_alias_inverse = {}
        if not self.rel_alias_inverse:
            alias_path = (
                getattr(args, "rel_alias_json", None)
                or getattr(args, "schema_alias_map", None)
                or os.getenv("TOT_REL_ALIAS_JSON")
            )
            alias_mode = getattr(args, "rel_alias_mode", None) or os.getenv("TOT_REL_ALIAS_MODE")
            if alias_path:
                try:
                    self.rel_alias_inverse = load_alias_inverse_map(alias_path, mode=alias_mode)
                except Exception as exc:
                    logger.warning("Failed to load relation alias map from %s: %s", alias_path, exc)

        # ---------- Branching mode (default OFF) ----------
        # 通过 args.enable_branches 控制是否启用多分枝；默认 False（关闭）
        self.enable_branches = bool(getattr(args, "enable_branches", False))

        # ---------- Stage ----------
        self.stage_budget = getattr(args, "stage_budget", 6)
        self.stage_mgr: StageManager | None = None
        self.analytics = StageAnalytics(self)
        # For structured trace export: attach oracle metadata to the next LLM call.
        self._pending_llm_meta: Optional[Dict[str, Any]] = None
        self._last_llm_event_idx: int = 0
        # 固定头部缓存（system + examples + graph_def + question）。
        # 仅缓存到 PHASE_TAIL 占位符为止，真实合同由 _prompt() 注入。
        self._fixed_head_cache: Dict[str, str] = {}
        rel_filter_env = os.getenv("TOT_ENABLE_REL_FILTER", "0") == "1"
        rel_filter_flag = bool(getattr(args, "enable_relation_filter", False) or rel_filter_env)
        if rel_filter_flag:
            relation_store = self._prepare_relation_embedding_store(args, dataset_key)
            rel_spacy = getattr(args, "relation_filter_spacy_model", None) or os.getenv(
                "TOT_REL_FILTER_SPACY", "en_core_web_sm"
            )
            rel_embed = getattr(args, "relation_filter_embed_model", None) or os.getenv(
                "TOT_REL_FILTER_EMBED", "sentence-transformers/all-mpnet-base-v2"
            )
            trigger_len = int(os.getenv("TOT_REL_FILTER_TRIGGER", "25"))
            threshold = float(os.getenv("TOT_REL_FILTER_THRESHOLD", "0.30"))
            topk = int(os.getenv("TOT_REL_FILTER_TOPK", "12"))
            min_keep = int(os.getenv("TOT_REL_FILTER_MIN_KEEP", "5"))
            max_phrases = int(os.getenv("TOT_REL_FILTER_MAX_PHRASES", "8"))
            self.relation_filter = RelationFilter(
                spacy_model=rel_spacy,
                embed_model=rel_embed,
                trigger_len=trigger_len,
                threshold=threshold,
                topk=topk,
                min_keep=min_keep,
                max_phrases=max_phrases,
                logger=logger,
                relation_store=relation_store,
            )
        else:
            self.relation_filter = None
        self._relation_filter_log_path: Optional[str] = None
        self._relation_filter_dropped: Dict[str, List[Dict[str, Any]]] = {}
        self.relation_filter_future_hops = int(os.getenv("TOT_REL_FILTER_FUTURE_HOPS", "6"))
        # Default Observation Candidates display size.
        # Can be tuned down to avoid oversized prompts.
        try:
            self.candidates_max_show = int(os.getenv("TOT_CANDIDATES_MAX_SHOW", "200"))
        except Exception:
            self.candidates_max_show = 200
        if self.candidates_max_show < 0:
            self.candidates_max_show = 0
        # Expand/pin controls
        self._obs_by_step: Dict[int, str] = {}
        # 结构化 Observation 条目（按执行顺序记录）
        self._obs_entries: List[Dict[str, Any]] = []
        # Per-step structured "visible evidence" captured during Observation rendering.
        # This is used for offline SFT/DPO evidence checks without parsing prompt text.
        self._pending_step_evidence: Optional[Dict[str, Any]] = None
        # 展示层 ID 伪装映射
        self._id_display_map: Dict[str, str] = {}
        self._step_delta: Dict[int, str] = {}
        self._pinned_steps: Dict[int, Optional[int]] = {}
        self._pinned_order: List[int] = []
        self._expanded_nodes: Dict[Tuple[int, str], Optional[int]] = {}
        self._expanded_order: List[Tuple[int, str]] = []
        self._dropped_relations: Dict[Tuple[int, str], List[Tuple[str, str]]] = {}
        self.expand_ttl = int(os.getenv("TOT_EXPAND_TTL_STEPS", "3"))  # default keep pinned for 3 steps
        self.expand_max_steps = int(os.getenv("TOT_EXPAND_MAX_STEPS", "5"))
        self.expand_max_nodes = int(os.getenv("TOT_EXPAND_MAX_NODES", "5"))
        self.expand_max_relations = int(os.getenv("TOT_EXPAND_MAX_RELS", "50"))
        # Noise manager (optional)
        noise_profile = getattr(args, "noise_profile", None) or {}
        if noise_profile:
            try:
                from .noise_manager import NoiseManager

                self.noise_mgr = NoiseManager(
                    profile=noise_profile,
                    gfunc=None,  # late bind after graph setup
                    retriever=None,
                    stage_detector=None,
                    log_fn=self._log,
                )
            except Exception as exc:
                logger.warning("NoiseManager init failed: %s", exc)
                self.noise_mgr = None
        else:
            self.noise_mgr = None
        # Noise chain bookkeeping (initialized per episode)
        self._noise_chains: List[Any] = []
        self._noise_chain_by_step: Dict[int, Any] = {}
        self._noise_offset_by_step: Dict[int, int] = {}
        self._plan_step_to_exec_step: Dict[int, int] = {}
        self._noise_chain_gt_trace: Dict[int, Dict[str, Any]] = {}
        self._plan_step_idx_runtime: Optional[int] = None
        hide_plan_flag = bool(getattr(args, "hide_plan_hints", False))
        env_hide = os.getenv("TOT_HIDE_PLAN_HINTS")
        if env_hide is not None:
            hide_plan_flag = env_hide.lower() in {"1", "true", "yes", "on"}
        self.show_plan_hints = not hide_plan_flag

        toxic_env = os.getenv("TOT_TOXIC_DROP_PLAN_RELS")
        self.toxic_drop_plan_rels = bool(getattr(args, "toxic_drop_plan_rels", False))
        if toxic_env is not None:
            self.toxic_drop_plan_rels = toxic_env.lower() in {"1", "true", "yes", "on"}
        self._toxic_drop_plan_rels: Set[str] = set()

        # Optional: expose plan retrieve anchor IDs at the top of every prompt.
        # This block lives outside the scratchpad so it will not be compressed.
        anchor_pool_env = os.getenv("TOT_ANCHOR_POOL_IN_PROMPT")
        self.anchor_pool_in_prompt = bool(getattr(args, "anchor_pool_in_prompt", False))
        if anchor_pool_env is not None:
            self.anchor_pool_in_prompt = anchor_pool_env.lower() in {"1", "true", "yes", "on"}
        self._anchor_pool_prompt_block: str = ""

        # Optional: show a compact full Set Registry once at the tail of each Action prompt.
        # This block lives outside Observation blocks so it will not be compressed.
        set_registry_tail_env = os.getenv("TOT_SET_REGISTRY_ALL_IN_PROMPT")
        self.set_registry_all_in_prompt = bool(getattr(args, "set_registry_all_in_prompt", False))
        if set_registry_tail_env is not None:
            self.set_registry_all_in_prompt = set_registry_tail_env.lower() in {"1", "true", "yes", "on"}
        # Optional: strict RetrieveNode via planner "starting id" (anchor pool) similarity.
        # If TOT_RETRIEVE_ANCHOR_POOL is unset, default follows TOT_ANCHOR_POOL_IN_PROMPT.
        retrieve_anchor_env = os.getenv("TOT_RETRIEVE_ANCHOR_POOL")
        self.retrieve_anchor_pool = bool(getattr(args, "retrieve_anchor_pool", False))
        if retrieve_anchor_env is not None:
            self.retrieve_anchor_pool = retrieve_anchor_env.lower() in {"1", "true", "yes", "on"}
        elif self.anchor_pool_in_prompt:
            self.retrieve_anchor_pool = True
        self.anchor_pool_embed_model = getattr(args, "relation_filter_embed_model", None) or os.getenv(
            "TOT_REL_FILTER_EMBED", "sentence-transformers/all-mpnet-base-v2"
        )
        self._anchor_pool_entries: List[Dict[str, str]] = []
        self._anchor_pool_vecs: Any = None
        self._anchor_pool_encoder: Any = None

        hide_replay_flag = False
        env_hide_replay = os.getenv("TOT_HIDE_REPLAY_HINTS")
        if env_hide_replay is not None:
            hide_replay_flag = env_hide_replay.lower() in {"1", "true", "yes", "on"}
        self.show_replay_hints = not hide_replay_flag

        # Reflection output budgets (token-level). Defaults are intentionally generous for SFT-trained agents.
        self.REASON_MAX = getattr(args, "reason_max", 1000)
        self.JSON_MAX = getattr(args, "json_max", 1000)
        self.REFL_CHAR_BUDGET = getattr(
            args, "refl_char_budget", self.REASON_MAX + self.JSON_MAX
        )  # 头/换行余量
        self.split_reflection = bool(int(os.getenv("TOT_SPLIT_REFLECTION", "1")))
        self.REFL_THOUGHT_TOK_MAX = getattr(args, "refl_thought_max", self.REASON_MAX)
        self.REFL_JSON_TOK_MAX = getattr(args, "refl_json_max", self.JSON_MAX)

        # --- 新增：模板清理与尾巴占位符控制 ---
        # strip_deprecated_phase_blocks 为灰度/回滚开关，用于临时清理旧模板中的
        # [PHASE‑CONTRACT – ...] 块；默认开启，可通过修改该属性或环境变量控制。
        self.strip_deprecated_phase_blocks = True
        self.phase_tail_placeholder = "{{PHASE_TAIL}}"
        self.enforce_finish_only = bool(int(os.getenv("TOT_ENFORCE_FINISH_ONLY", "0")))
        # By default, do NOT leak plan completion hints into prompts (keep SFT plan-less).
        # Can be enabled for debugging via TOT_SHOW_PLAN_COMPLETE_HINTS=1.
        self.show_plan_complete_hints = bool(int(os.getenv("TOT_SHOW_PLAN_COMPLETE_HINTS", "0")))
        # --- STRICT PLAN switches (all default OFF for backward compatibility) ---
        sp = os.getenv("TOT_STRICT_PLAN", "0") == "1"
        self.strict_hop = sp or (os.getenv("TOT_STRICT_PLAN_HOP", "0") == "1")
        self.strict_nf = sp or (os.getenv("TOT_STRICT_PLAN_NODEFEATURE", "0") == "1")
        # Optional: gate writing by_step/members only when aligned with plan
        self.strict_write = os.getenv("TOT_STRICT_BYSTEP_WRITE", "0") == "1"
        # --- Set-ID mode ---
        # plan: legacy behavior (sets are written only when aligned to plan.produces)
        # hybrid: always register a real set for set-producing actions; plan-aligned writes go to plan.produces,
        #         off-plan writes go to auto internal IDs; prompt displays a separate sequential display-ID space.
        self.set_id_mode = str(os.getenv("TOT_SET_ID_MODE", "plan") or "plan").strip().lower()
        self.set_id_hybrid = self.set_id_mode in {"hybrid", "hybrid_display"}
        self.set_id_remap = self.set_id_hybrid

        # 缓存 MID → label（及反向映射）
        self._label_cache: Dict[str, str] = {}
        self._label_reverse: Dict[str, Set[str]] = collections.defaultdict(set)

        # 加载图 / 选择后端（backend 已在前面标准化）
        # schema 校验模式：json 默认 strict；freebase 默认 light
        schema_override = getattr(args, "schema_mode", None)
        if not schema_override:
            schema_override = "light" if backend == "freebase_sparql" else "strict"
        self.schema_mode = schema_override
        self._schema_light = self.schema_mode == "light"

        if backend == "freebase_sparql":
            self.graph = None
            from .fb_graph_funcs import FBGraphFuncs

            ontology_dir = os.path.join(os.path.dirname(__file__), "..", "ontology")
            if not os.path.isdir(ontology_dir):
                ontology_dir = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "ontology",
                )

            self.system_prompt = FREEBASE_SYSTEM_PROMPT
            self.prompt_instruction = ""
            self.gfunc = FBGraphFuncs(
                odbc_dsn=getattr(args, "freebase_odbc_dsn", os.getenv("FREEBASE_ODBC_DSN")),
                odbc_host=getattr(args, "freebase_odbc_host", os.getenv("FREEBASE_SQL_HOST", "localhost")),
                odbc_port=getattr(args, "freebase_odbc_port", os.getenv("FREEBASE_SQL_PORT", "1111")),
                odbc_user=os.getenv("FREEBASE_DBA_USER", "dba"),
                odbc_pwd=os.getenv("FREEBASE_DBA_PASSWORD", "dba"),
                sparql_url=getattr(args, "freebase_sparql_url", os.getenv("FREEBASE_SPARQL_URL")),
                ontology_dir=ontology_dir,
            )
        else:
            with open(os.path.join(args.path, "graph.json"), encoding="utf-8") as f:
                self.graph = json.load(f)
            from .graph_funcs import graph_funcs

            self.gfunc = graph_funcs(self.graph)

        # Bind noise manager handles after graph/retriever ready
        if getattr(self, "noise_mgr", None):
            try:
                self.noise_mgr._refresh_handles(gfunc=self.gfunc, retriever=self.retriever, stage_detector=self.detector)
            except Exception as exc:
                logger.warning("NoiseManager refresh handles failed: %s", exc)

        instr_text = (self.prompt_instruction or "").strip()
        self.prompt_instruction_block = f"{instr_text}\n\n" if instr_text else ""

        # ------- Retriever & value-field map (兼容旧/新两种管线) -------
        # 展示白名单（哪些字段要带值显示），优先从已有模块拿；拿不到就用空表
        try:
            from tot.tools.retriever_new import NODE_TEXT_KEYS  # 若存在
        except Exception:
            try:
                from .retriever import NODE_TEXT_KEYS          # 旧位置
            except Exception:
                NODE_TEXT_KEYS = {}

        text_keys_map = NODE_TEXT_KEYS.get(args.dataset, {})
        self.node_text_keys_map = text_keys_map or {}
        self._value_keys_list = {nt: list(keys) for nt, keys in self.node_text_keys_map.items()}
        self._value_keys_set  = {nt: set(keys)  for nt, keys in self.node_text_keys_map.items()}

        # ✅ 优先走“外部注入”的只读索引检索器（run.py 会在构造后注入）
        self.retriever = None

        # 兼容：如果外部已经把检索器塞进 args（可选）
        ext = getattr(args, "_external_retriever", None)
        if ext is not None:
            self.retriever = ext

        if backend == "freebase_sparql":
            from .fb_retriever import FreebaseRetriever

            self.retriever = FreebaseRetriever(
                self.gfunc,
                alias_path=getattr(args, "freebase_alias", None),
            )
        elif self.retriever is None:
            embed_pkl = getattr(args, "embedding_pkl", None)
            if embed_pkl:
                embed_path = embed_pkl if os.path.isabs(embed_pkl) else os.path.join(args.path, embed_pkl)
                try:
                    from .retriever import Retriever as OldRetriever
                except Exception:
                    from tot.tools.retriever_new import Retriever as OldRetriever

                self.retriever = OldRetriever(
                    embedding_pkl=embed_path,
                    graph=self.graph,
                    embed_model_name=args.embed_model_name,
                    use_gpu=args.faiss_gpu,
                    node_text_keys=text_keys_map,
                    cache=True,
                    cache_dir=args.path,
                )
        # 若还是 None，就等 run.py 的 agent.set_retriever(...) 注入

        self.no_fallback_resolve = getattr(args, "no_fallback_resolve", False)
        self.anchor_pool: List[str] = []
        self.best_path_hint = None  # type: Any
        self.entity_hint: Dict[str, str] = {}

        # size of the sliding window for union hash history
        self.union_window = getattr(args, "union_window", 3)
        self.detector = None

        # \u3010NEW\u3011keywords representing node types
        self._nodetype_keywords: Set[str] = set()

        # root_state_tpl 初始化：加上 allow_multi_src=False
        self.root_state_tpl = {
            "retrieved": {},
            "last_relations": [],
            "last_features": [],
            "last_features_map": {},
            "last_features_raw_map": {},
            "allow_multi_src": False,
            "retrieved_nodes": [],
            "retr_phase": "INIT",  # INIT | POSTHOP | DONE
            "retr_after_hop": False,
            "last_valid_obs": "",
            "last_set_id": None,
            "__last_meta_status__": {},
            "_set_update_counter": 0,
            # display-id remap (for LLM-facing set IDs)
            "set_internal_to_display": {},  # {internal_set_id: display_set_id}
            "set_display_to_internal": {},  # {display_set_id: internal_set_id}
            "next_set_display_idx": 0,
            # auto-set internal allocation counter (for hybrid mode)
            "_auto_set_counter": 0,
            # ☆ 全局检索关键字集合：沿 SearchNode 状态复制，永不丢失
            "used_keywords_global": set(),
            # ★ 新增：供 StageDetectorSteps 使用
            "retrieved_anchors": {},  # {anchor_id: True}
            "sets_meta": {},          # {set_name: {"by_step": step_uid, ...}
        }

        # ------- mutable runtime state -------
        self._init_state()

        # 实例化阶段管理器（传入 self 便于内部访问 LLM 等）
        self.stage_mgr = StageManager(self)

        # 加载数据集特定的图配置
        cfg_path = os.path.join(args.path, "graph_config.py")
        cfg = None
        if os.path.isfile(cfg_path):
            spec = importlib.util.spec_from_file_location("graph_config", cfg_path)
            cfg = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cfg)  # type: ignore[attr-defined]
            self._nodetype_keywords = set(getattr(cfg, "NODETYPE_KEYWORDS", set()))
            self.type_constraints = {
                k: set(v) for k, v in getattr(cfg, "TYPE_CONSTRAINTS", {}).items()
            }
            self.reverse_map = dict(getattr(cfg, "REVERSE_MAP", {}))

            # Sync node types for planner classifier (no path_finder anymore)
            from tot.planner.type_classifier import set_node_types
            # 让 driver 负责最终并入，这里只同步真实类型，避免职责耦合
            set_node_types(list(getattr(cfg, "NODE_TYPES", [])))
        else:
            self._nodetype_keywords = set()
            self.type_constraints = {}
            self.reverse_map = {}

            from tot.planner.type_classifier import set_node_types
            set_node_types([])

        # —— 把配置喂给 gfunc，并在拿到 reverse_map 后再做一次全图类型对齐 —— #
        if hasattr(self, "gfunc"):
            if hasattr(self.gfunc, "set_type_vocabulary"):
                self.gfunc.set_type_vocabulary(set(getattr(cfg, "NODE_TYPES", [])))
            if hasattr(self.gfunc, "set_reverse_map"):
                self.gfunc.set_reverse_map(self.reverse_map)
            # 可选：若需要最稳输出，这里再跑一遍全量注入，确保晚到信息也生效
            if hasattr(self.gfunc, "autofill_node_types"):
                self.gfunc.autofill_node_types()

        # -------- NEW ★ build a global whitelist of relations --------
        self.allowed_relations: Set[str] = set()
        show_do_not_repeat = bool(getattr(args, "show_do_not_repeat", False))
        env_dnr = os.getenv("TOT_SHOW_DO_NOT_REPEAT")
        if env_dnr is not None:
            show_do_not_repeat = env_dnr.strip().lower() in {"1", "true", "yes", "on"}
        self.show_do_not_repeat = show_do_not_repeat
        compress_window = int(getattr(args, "context_compress_window", 0) or 0)
        env_ctx = os.getenv("CONTEXT_COMPRESS_WINDOW")
        if env_ctx is not None:
            try:
                compress_window = int(env_ctx)
            except ValueError:
                pass
        self.context_compress_window = max(0, compress_window)
        compress_trigger = int(getattr(args, "context_compress_trigger", 0) or 0)
        env_trigger = os.getenv("CONTEXT_COMPRESS_TRIGGER")
        if env_trigger is not None:
            try:
                compress_trigger = int(env_trigger)
            except ValueError:
                pass
        self.context_compress_trigger = max(0, compress_trigger)
        # (a) 正向约束表里的每条关系
        for rel_set in self.type_constraints.values():
            self.allowed_relations.update(rel_set)
        # (b) reverse_map 的所有键（本身也是关系名）
        self.allowed_relations.update(self.reverse_map.keys())
        # (c) 图中实际出现的关系枚举
        gfunc_obj = getattr(self, "gfunc", None)
        if gfunc_obj is not None:
            self.allowed_relations.update(getattr(gfunc_obj, "rel_types", []))
        # Freebase 下：允许运行期动态扩充（每次 Retrieve/Hop 后再并入）
        self._dyn_allow_from_gfunc = backend == "freebase_sparql"
        if backend == "freebase_sparql" and not self.reverse_map and getattr(
            self.gfunc, "reverse_map", None
        ):
            self.reverse_map = dict(self.gfunc.reverse_map)
        #  (如有其它方式存储罕见关系，可在此补充遍历 self.graph)
        # -----------------------------------------------------------------

        # === per‑dataset 无向关系（支持从 reverse_map 自动派生） ===
        dataset_symm = set()
        try:
            src_mode = getattr(cfg, "AUTO_REVERSE_SOURCE", "config")  # "config" | "reverse_map"
            cfg_symm = getattr(cfg, "UNDIRECTED_RELATIONS", set())
            if src_mode == "reverse_map" or cfg_symm == "__ALL_FROM_REVERSE_MAP__":
                dataset_symm = set(getattr(cfg, "REVERSE_MAP", {}).keys())
            else:
                dataset_symm = set(cfg_symm or getattr(cfg, "SYMM_REL_HINTS", set()))
        except Exception:
            dataset_symm = set()

        # 仅保留 schema/图里实际存在的关系名，避免拼写错误引发静默失效
        # light：若未在 config 指定，就直接用 reverse_map 的键作为“可自动反向”的关系集合；
        #        与 allowed_relations 取交集可过滤拼写错误。
        if self._schema_light:
            base = set(dataset_symm) if dataset_symm else set(getattr(self, "reverse_map", {}).keys())
            if self.allowed_relations:
                self.undirected_relations = {r for r in base if r in self.allowed_relations}
            else:
                self.undirected_relations = base
        else:
            self.undirected_relations: Set[str] = {
                r for r in dataset_symm
                if r in self.allowed_relations
            }

        # 开关：是否启用自动反跳（可被环境变量/graph_config 覆盖）
        env_auto = os.getenv("AUTO_REVERSE_HOP")
        cfg_auto = getattr(cfg, "AUTO_REVERSE_FALLBACK", None)
        if cfg_auto is None:
            cfg_auto = getattr(cfg, "AUTO_REVERSE_ENABLED", None)
        if env_auto is not None:
            self.auto_reverse_enabled = env_auto.strip().lower() in {"1", "true", "yes", "on"}
        elif cfg_auto is None:
            # 默认开启：即便没有 graph_config.py（如 freebase）
            self.auto_reverse_enabled = True
        else:
            self.auto_reverse_enabled = bool(cfg_auto)
        # Freebase 默认放宽多源类型检查，其他数据集可在 graph_config 覆盖
        relax_default = backend == "freebase_sparql"
        self.relax_hop_type_check = bool(
            getattr(cfg, "RELAX_HOP_TYPE_CHECK", relax_default)
        )
        if dataset_symm and not self.undirected_relations:
            self._log("boot", f"UNDIRECTED_RELATIONS configured but none recognized: {sorted(dataset_symm)[:8]}")

        # ----- Re-entrant step state (single-step API support) -----
        self._phase: str = "idle"
        self._current: Optional[SearchNode] = None
        self._last_thought: str = ""
        self._last_observation: str = ""
        self._last_action_json: str = ""
        self._cached_reflection_thought_prompt: str = ""
        self._cached_reflection_action_prompt: str = ""
        self._reflect_attempt: int = 0
        self._reflect_fail_action: dict | None = None
        self._reflect_fail_obs: str = ""
        self._reflect_prev_thought: str = ""
        self._reflect_base_node: Optional[SearchNode] = None
        self._reflect_anchor_node: Optional[SearchNode] = None
        self._in_step: bool = False
        self._stage_idx_before: Optional[int] = None

    # ---------- relation embedding helpers ----------
    @staticmethod
    def _relation_embedding_defaults(dataset_key: str) -> Dict[str, Optional[str]]:
        key = (dataset_key or "").strip().upper()
        repo = os.getenv(f"TOT_REL_EMBED_REPO_{key}") if key else None
        if not repo:
            repo = os.getenv("TOT_REL_EMBED_REPO")
        filename = os.getenv(f"TOT_REL_EMBED_FILE_{key}") if key else None
        if not filename:
            filename = os.getenv("TOT_REL_EMBED_FILE")
        meta = os.getenv(f"TOT_REL_EMBED_META_{key}") if key else None
        if not meta:
            meta = os.getenv("TOT_REL_EMBED_META")
        if key == "CWQ":
            repo = repo or "YF0808/CWQ"
            filename = filename or "relation_embeddings_mpnet.npz"
            meta = meta or "relation_embeddings_meta.json"
        return {"repo": repo, "filename": filename, "meta": meta}

    @staticmethod
    def _relation_embedding_token(args) -> Optional[str]:
        for attr in ("relation_embedding_token", "relation_embedding_hf_token"):
            val = getattr(args, attr, None)
            if val:
                return val
        for env_key in ("TOT_REL_EMBED_TOKEN", "HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
            val = os.getenv(env_key)
            if val:
                return val
        return None

    @staticmethod
    def _safe_join_remote(local_dir: Optional[str], remote_name: Optional[str]) -> Optional[str]:
        if not local_dir or not remote_name:
            return None
        parts = [p for p in remote_name.replace("\\", "/").split("/") if p and p not in {".", ".."}]
        if not parts:
            return None
        return os.path.join(local_dir, *parts)

    def _prepare_relation_embedding_store(self, args, dataset_key: str) -> Optional[RelationEmbeddingStore]:
        specs = self._relation_embedding_defaults(dataset_key)
        repo = getattr(args, "relation_embedding_repo", None) or specs.get("repo")
        filename = getattr(args, "relation_embedding_filename", None) or specs.get("filename")
        meta_filename = getattr(args, "relation_embedding_meta_filename", None) or specs.get("meta")
        local_dir = (
            getattr(args, "relation_embedding_local_dir", None)
            or os.getenv("TOT_REL_EMBED_LOCAL_DIR")
            or getattr(args, "path", None)
            or os.getcwd()
        )
        data_override = getattr(args, "relation_embedding_local_path", None) or os.getenv("TOT_REL_EMBED_LOCAL")
        meta_override = getattr(args, "relation_embedding_meta_local", None) or os.getenv("TOT_REL_EMBED_META_LOCAL")
        token = self._relation_embedding_token(args)

        def _ensure(remote_name: Optional[str], override_path: Optional[str]) -> Optional[str]:
            if override_path and os.path.isfile(override_path):
                return override_path
            target_path = override_path or self._safe_join_remote(local_dir, remote_name)
            if target_path and os.path.isfile(target_path):
                return target_path
            if repo and remote_name:
                downloaded = download_relation_asset(
                    repo_id=repo,
                    filename=remote_name,
                    local_dir=local_dir,
                    token=token,
                )
                if downloaded:
                    if override_path and os.path.abspath(downloaded) != os.path.abspath(override_path):
                        try:
                            os.makedirs(os.path.dirname(override_path), exist_ok=True)
                            shutil.copy2(downloaded, override_path)
                            return override_path
                        except Exception as exc:  # pragma: no cover - filesystem edge cases
                            logger.warning("Failed to copy %s -> %s: %s", downloaded, override_path, exc)
                    return downloaded
            return target_path if target_path and os.path.isfile(target_path) else None

        data_path = _ensure(filename, data_override)
        if not data_path:
            return None
        meta_path = _ensure(meta_filename, meta_override) if meta_filename else None
        store = load_relation_store(data_path, meta_path=meta_path)
        if store:
            dim = store.matrix.shape[1] if hasattr(store, "matrix") else "?"
            logger.info("Loaded %d relation embeddings (dim=%s) from %s", len(store), dim, data_path)
        else:
            logger.warning("Relation embeddings unavailable at %s; falling back to on-demand encoding.", data_path)
        return store

    def set_retriever(self, retriever):
        """供 run.py 在构造后注入只读索引检索器"""
        self.retriever = retriever
        return self

    def _safe_node_type(self, nid: str) -> str:
        """Return a STRING node type (never a list)."""
        t = self.g_evidence.get(nid, {}).get("type", "")
        if t:
            return t
        try:
            types = self.gfunc.get_type(nid)
            t = (types[0] if isinstance(types, (list, tuple)) and types else "")
        except Exception:
            t = ""
        if t:
            return t
        info = self.gfunc.graph_index.get(nid) or {}
        feats = info.get("features", {}) or {}
        feat_nt = feats.get("node_type", "")
        if isinstance(feat_nt, (list, tuple)):
            feat_nt = feat_nt[0] if feat_nt else ""
        elif feat_nt:
            feat_nt = str(feat_nt)
        if feat_nt:
            return feat_nt
        fallback = self.gfunc.get_feature(nid, "node_type")
        if isinstance(fallback, (list, tuple)):
            fallback = fallback[0] if fallback else ""
        return str(fallback or "")

    # ------- alignment helpers used ONLY when strict_write is ON -------
    def _bind_from_aligned(self, expect_from: str, used_ids: List[str], sets_meta: Dict[str, Any]) -> bool:
        if not expect_from:
            return True
        if expect_from.startswith("ret:"):
            target = expect_from.split(":", 1)[1]
            # 当显式绑定到某个 ret:ID 时，必须真的“用到”该 ID
            return bool(used_ids) and all(str(x) == target for x in (used_ids or []))
        meta = (sets_meta or {}).get(expect_from) or {}
        actual = meta.get("actual") or {}
        members = set(actual.get("members") or meta.get("members") or [])
        # 如果声明了 from_set，则 used_ids 也必须非空且属于该集合
        return bool(members) and bool(used_ids) and set(used_ids or []).issubset(members)

    def _type_chain_ok(self, type_chain: List[Any], src_ids: List[str], dst_ids: List[str]) -> bool:
        if not type_chain or len(type_chain) < 2:
            return True

        def _normt(val: Any) -> str:
            gf = getattr(self, "gfunc", None)
            if gf is not None and hasattr(gf, "_normalize_type_key"):
                try:
                    return gf._normalize_type_key(val)  # type: ignore[attr-defined]
                except Exception:
                    pass
            return str(val).strip().lower()

        src_ok = any(_normt(self._safe_node_type(nid)) == _normt(type_chain[0]) for nid in (src_ids or []))
        dst_ok = any(_normt(self._safe_node_type(nid)) == _normt(type_chain[-1]) for nid in (dst_ids or []))
        return src_ok and dst_ok

    # ------- set-id remap helpers (display-id <-> internal-id) -------
    def _ensure_display_set_id(self, st: dict, internal_id: str) -> Optional[str]:
        if not self.set_id_remap:
            return internal_id
        if not internal_id or (isinstance(internal_id, str) and internal_id.endswith("_helper")):
            return None
        internal_to_display = st.setdefault("set_internal_to_display", {})
        display_to_internal = st.setdefault("set_display_to_internal", {})
        existing = internal_to_display.get(internal_id)
        if existing:
            return existing
        idx = int(st.get("next_set_display_idx", 0) or 0)
        disp = f"S{idx}"
        st["next_set_display_idx"] = idx + 1
        internal_to_display[internal_id] = disp
        display_to_internal[disp] = internal_id
        return disp

    def _to_display_set_id(self, st: dict, internal_id: Optional[str]) -> str:
        if not internal_id:
            return "?"
        if not self.set_id_remap:
            return str(internal_id)
        if isinstance(internal_id, str) and internal_id.endswith("_helper"):
            return "<helper>"
        internal_to_display = st.get("set_internal_to_display") or {}
        disp = internal_to_display.get(str(internal_id))
        return str(disp) if disp else "<unassigned>"

    def _to_internal_set_id(self, st: dict, display_id: Optional[str]) -> Optional[str]:
        if display_id is None:
            return None
        if not self.set_id_remap:
            return str(display_id)
        display_to_internal = st.get("set_display_to_internal") or {}
        return display_to_internal.get(str(display_id))

    def _alloc_auto_set_internal_id(self, st: dict) -> str:
        sets_meta = st.setdefault("sets_meta", {})
        counter = int(st.get("_auto_set_counter", 0) or 0)
        while True:
            cand = f"__auto_set_{counter}"
            if cand not in sets_meta:
                st["_auto_set_counter"] = counter + 1
                return cand
            counter += 1

    def _persist_auto_set_meta(self, st: dict, patch: Dict[str, Any]) -> str:
        """
        Register a real set for an off-plan / unaligned action.
        This does NOT participate in stage detector bookkeeping (no by_step, no proof enforcement).
        """
        internal_id = self._alloc_auto_set_internal_id(st)
        sets_meta = st.setdefault("sets_meta", {})
        candidate: Dict[str, Any] = {}

        actual = copy.deepcopy(patch.get("actual") or {})
        if not isinstance(actual, dict):
            actual = {}
        kind = str(patch.get("op") or actual.get("kind") or actual.get("op") or "").strip().lower()
        if kind:
            candidate["op"] = kind
            actual.setdefault("kind", kind)

        for key in ("requires", "members", "value", "ids", "attr", "summary", "attr_hint", "samples", "preview"):
            if key in patch:
                val = patch.get(key)
                if key in {"requires", "members", "ids"} and val is not None:
                    candidate[key] = list(val)
                else:
                    candidate[key] = val

        # Ensure `members` is always a list, and keep `size` consistent.
        members_list = candidate.get("members") or actual.get("members") or []
        if isinstance(members_list, tuple):
            members_list = list(members_list)
        if not isinstance(members_list, list):
            members_list = [members_list]
        candidate["members"] = members_list
        candidate["size"] = len(members_list)

        # Summary/samples/preview best-effort (avoid leaking internal IDs in display layer; remap at render time).
        if not candidate.get("summary"):
            try:
                summary, attr_hint = self._summarize_set_action(actual.get("kind") or kind, actual, fallback=kind)
            except Exception:
                summary, attr_hint = (kind or "set", None)
            if summary:
                candidate["summary"] = summary
                actual.setdefault("summary", summary)
            if attr_hint and not candidate.get("attr_hint"):
                candidate["attr_hint"] = attr_hint
                actual.setdefault("attr_hint", attr_hint)

        if not candidate.get("samples") and members_list:
            attr_hint = candidate.get("attr_hint") or actual.get("attr_hint") or actual.get("attr")
            samples = self._sample_member_lines(members_list, attr_hint=attr_hint)
            if samples:
                candidate["samples"] = samples
                if not candidate.get("preview"):
                    candidate["preview"] = "; ".join(samples[:2])

        counter = st.get("_set_update_counter", 0) + 1
        st["_set_update_counter"] = counter
        candidate["updated_at"] = counter
        candidate["created_at"] = counter

        candidate["actual"] = actual
        sets_meta[internal_id] = candidate

        st["last_set_id"] = internal_id
        # For auto sets, do not emit a plan-alignment verdict in Observation.
        st["__last_meta_status__"] = {"set": internal_id}

        self._ensure_display_set_id(st, internal_id)
        return internal_id

    def _format_set_creator_for_display(self, st: dict, meta: dict) -> str:
        actual = meta.get("actual") or {}
        op = str(meta.get("created_by") or meta.get("op") or actual.get("kind") or "").lower()
        # Prefer explicit created_by if present
        if meta.get("created_by"):
            return str(meta.get("created_by"))

        def _disp_set(x: Any) -> str:
            if x is None:
                return "?"
            s = str(x)
            return self._to_display_set_id(st, s) if self.set_id_remap else s

        if op in {"hop", "forwardhop", "reversehop"}:
            rel = str(actual.get("rel") or meta.get("rel") or "").strip()
            rel_disp = rel
            try:
                if (
                    rel
                    and getattr(self, "toxic_drop_plan_rels", False)
                    and rel in (getattr(self, "_toxic_drop_plan_rels", set()) or set())
                ):
                    rel_disp = "<hidden_rel>"
            except Exception:
                rel_disp = rel
            rev = bool(actual.get("reverse", False) or meta.get("reverse"))
            k_val = actual.get("k") or meta.get("k") or 1
            src = actual.get("src_ids") or meta.get("src_ids") or meta.get("requires") or []
            if not isinstance(src, (list, tuple)):
                src = [src]
            src_fmt = ", ".join(str(s) for s in src[:2])
            if len(src) > 2:
                src_fmt += " …"
            hop_name = "ReverseHop" if rev else "ForwardHop"
            return f"{hop_name}(src=[{src_fmt}], rel={rel_disp}, k={k_val})"
        if op in {"retrievenode", "retrieve"}:
            kw = actual.get("keyword") or meta.get("keyword") or actual.get("value") or meta.get("value")
            kw = self._shorten_value(kw, limit=40)
            return f'RetrieveNode(keyword="{kw}")'
        if op == "filter":
            from_set = actual.get("from_set") or meta.get("from_set")
            return (
                f'Filter(from_set="{_disp_set(from_set)}", '
                f'attr={actual.get("attr")}, op={actual.get("op")}, value={self._shorten_value(actual.get("value") or meta.get("value"))})'
            )
        if op in {"orderby", "sort"}:
            from_set = actual.get("from_set") or meta.get("from_set")
            direction = (actual.get("dir") or meta.get("dir") or "ASC")
            return f'OrderBy(from_set="{_disp_set(from_set)}", attr={actual.get("attr")}, dir={direction})'
        if op == "topk":
            from_set = actual.get("from_set") or meta.get("from_set")
            return f'TopK(from_set="{_disp_set(from_set)}", k={actual.get("k") or meta.get("k")})'
        if op in {"union", "intersect", "diff"}:
            sets = actual.get("sets") or meta.get("requires") or meta.get("sets") or []
            if not isinstance(sets, (list, tuple)):
                sets = [sets]
            sets_str = ", ".join(_disp_set(s) for s in sets)
            op_name = op.capitalize()
            return f"{op_name}(sets=[{sets_str}])"
        if op in {"nodefeature", "nodefeaturescan"}:
            ids = actual.get("ids") or meta.get("ids") or []
            if not isinstance(ids, (list, tuple)):
                ids = [ids]
            ids_str = ", ".join(str(i) for i in ids[:2])
            if len(ids) > 2:
                ids_str += " …"
            attr = actual.get("attr") or meta.get("attr")
            label = "NodeFeatureScan" if op == "nodefeaturescan" else "NodeFeature"
            return f'{label}(ids=[{ids_str}], attr={attr})'
        if meta.get("summary"):
            return str(meta.get("summary"))
        return meta.get("op") or "?"

    def _persist_meta(
        self,
        st: dict,
        step: Optional[Dict[str, Any]],
        produces: Optional[str],
        patch: Dict[str, Any],
        *,
        strict_flag: bool = False,
    ) -> bool:
        if not step or not produces:
            return False
        st["__last_meta_status__"] = {}
        sets_meta = st.setdefault("sets_meta", {})
        existing = sets_meta.get(produces)
        uid = step.get("uid")
        if self.strict_write and isinstance(existing, dict):
            owner = existing.get("by_step")
            if owner and owner != uid:
                self._log(
                    "strict_gate",
                    f"write_denied: produces={produces} owner={owner} incoming={uid}",
                )
                return False
        candidate = copy.deepcopy(existing) if isinstance(existing, dict) else {}
        if uid is not None:
            candidate["by_step"] = uid

        for key in ("op", "requires", "members", "value", "ids", "attr"):
            if key in patch:
                val = patch[key]
                if key in {"members", "requires", "ids"} and val is not None:
                    candidate[key] = list(val)
                else:
                    candidate[key] = val

        actual_patch = copy.deepcopy(patch.get("actual") or {})
        if actual_patch:
            actual = candidate.setdefault("actual", {})
            actual.update(actual_patch)
        else:
            candidate.setdefault("actual", {})

        candidate_eval = copy.deepcopy(candidate)
        ok, reason, proof = attest_meta(step, candidate_eval, sets_meta, self)
        enforce = self.strict_write or strict_flag
        if not ok:
            if enforce:
                self._log(
                    "strict_gate",
                    f"{(step.get('kind') or 'step')} denied: uid={uid} reason={reason} produces={produces}",
                )
                return False
            self._log(
                "attest_warn",
                f"{(step.get('kind') or 'step')} meta not aligned: uid={uid} reason={reason} produces={produces}",
            )

        if self.strict_write and isinstance(existing, dict) and existing.get("by_step") == uid:
            old_proof = existing.get("proof")
            new_proof = candidate_eval.get("proof")
            if old_proof and new_proof and old_proof != new_proof:
                self._log(
                    "proof_mismatch",
                    f"produces={produces} uid={uid} old={old_proof} new={new_proof}",
                )
                return False

        if isinstance(candidate_eval.get("actual"), dict):
            candidate["actual"] = copy.deepcopy(candidate_eval["actual"])
        if "members" in candidate_eval:
            candidate["members"] = candidate_eval.get("members")
        if "value" in candidate_eval:
            candidate["value"] = candidate_eval.get("value")
        if proof:
            candidate["proof"] = proof

        members_list = candidate.get("members") or []
        if isinstance(members_list, tuple):
            members_list = list(members_list)
        candidate["members"] = members_list
        candidate["size"] = len(members_list)

        actual_dict = candidate.setdefault("actual", {})
        summary = patch.get("summary") or actual_dict.get("summary") or candidate.get("summary")
        kind_for_summary = actual_dict.get("kind") or step.get("kind") or ""
        if not summary:
            summary, _ = self._summarize_set_action(kind_for_summary, actual_dict)
        if summary:
            candidate["summary"] = summary
            actual_dict["summary"] = summary

        attr_hint = (
            patch.get("attr_hint")
            or candidate.get("attr")
            or actual_dict.get("attr_hint")
            or actual_dict.get("attr")
        )
        if attr_hint:
            candidate["attr_hint"] = attr_hint
            actual_dict["attr_hint"] = attr_hint

        samples = patch.get("samples")
        if not samples and members_list:
            samples = self._sample_member_lines(members_list, attr_hint=attr_hint)
        if samples:
            candidate["samples"] = list(samples)

        preview_text = ""
        preview_members, remaining = self._preview_members(members_list, self.SET_PREVIEW_LIMIT)
        if preview_members:
            preview_text = preview_members
            if remaining > 0:
                preview_text = f"{preview_text} …(+{remaining})"
        elif samples:
            preview_text = "; ".join(samples[:2])
        if preview_text:
            candidate["preview"] = preview_text
        else:
            candidate.pop("preview", None)

        counter = st.get("_set_update_counter", 0) + 1
        st["_set_update_counter"] = counter
        candidate["updated_at"] = counter

        st["last_set_id"] = produces
        st["__last_meta_status__"] = {
            "set": produces,
            "ok": bool(ok),
            "reason": reason or "",
        }

        sets_meta[produces] = candidate
        # Allocate a sequential display-ID (LLM-facing) at first sight of this internal set.
        # Do not allocate for non-set steps like NodeFeature/NodeFeatureScan to keep numbering stable.
        step_kind = str(step.get("kind") or "").lower()
        if step_kind not in {"node_feature", "node_feature_scan"}:
            self._ensure_display_set_id(st, produces)
        return ok or not enforce

    def _members_of_set(self, sets_meta: Dict[str, Any], name: str) -> List[Any]:
        meta = (sets_meta or {}).get(name) or {}
        members = meta.get("members")
        if members is None:
            members = (meta.get("actual") or {}).get("members")
        if members is None:
            members = meta.get("value")
        if members is None:
            members = []
        if isinstance(members, (list, tuple, set)):
            return list(members)
        return [members]

    @staticmethod
    def _record_signature(item: Any) -> Optional[str]:
        if isinstance(item, dict):
            for key in ("to", "mid", "src", "id"):
                val = item.get(key)
                if val is not None:
                    return str(val)
            return None
        if item is None:
            return None
        return str(item)

    @staticmethod
    def _normalized_member_ids(members: List[Any]) -> List[str]:
        out: List[str] = []
        for item in members or []:
            sig = GraphAgent._record_signature(item)
            if sig:
                out.append(sig)
        return out

    @staticmethod
    def _normalize_mid(nid: str) -> str:
        """Normalize Freebase-like ids to canonical 'm.x'."""
        if not nid:
            return nid
        s = str(nid)
        if s.startswith("http://rdf.freebase.com/ns/"):
            s = s.rsplit("/", 1)[-1]
        if s.startswith("ret:"):
            s = s.split("ret:", 1)[-1]
        if s.startswith("ns:"):
            s = s.split("ns:", 1)[-1]
        if s.startswith("/m/"):
            s = "m." + s.split("/m/")[-1]
        if s.startswith("mid:"):
            s = s.split("mid:", 1)[-1]
        return s

    @staticmethod
    def _first_ids(members: List[Any], limit: int = 8) -> List[str]:
        out: List[str] = []
        for item in (members or [])[:limit]:
            sig = GraphAgent._record_signature(item)
            if sig:
                out.append(sig)
        return out

    @staticmethod
    def _format_preview_member(item: Any) -> str:
        if isinstance(item, dict):
            pieces: List[str] = []
            src = item.get("src")
            if src:
                pieces.append(f"src={src}")
            mid = item.get("mid")
            if mid:
                pieces.append(f"mid={mid}")
            to_val = item.get("to")
            if to_val:
                label = None
                feats = item.get("to_features")
                if isinstance(feats, dict):
                    for key in ("name", "fb:type.object.name"):
                        cand = feats.get(key)
                        if isinstance(cand, (list, tuple)) and cand:
                            cand = cand[0]
                        if isinstance(cand, dict) and "value" in cand:
                            cand = cand.get("value")
                        if isinstance(cand, str) and cand.strip():
                            label = cand.strip()
                            break
                if label:
                    pieces.append(f"to={to_val}({label})")
                else:
                    pieces.append(f"to={to_val}")
            edge = item.get("edge") or item.get("pred")
            if edge:
                pieces.append(f"edge={edge}")
            if pieces:
                return " ".join(pieces)
        return str(item)

    def _preview_members(
        self,
        members: Sequence[Any],
        limit: int,
        *,
        record_evidence: bool = False,
    ) -> Tuple[str, int]:
        if not members:
            return "", 0
        if isinstance(members, (str, bytes)):
            items = [members]
        else:
            items = list(members)
        rendered: List[str] = []
        for m in items[:limit]:
            if record_evidence:
                try:
                    mid_raw = self._extract_member_id(m)
                    if mid_raw:
                        mid_norm = self._normalize_member_id(str(mid_raw))
                        if mid_norm and (mid_norm.startswith("m.") or mid_norm.startswith("g.")):
                            self._evidence_touch_node(mid_norm)
                except Exception:
                    pass
            rendered.append(self._format_preview_member(m))
        remaining = max(0, len(items) - limit)
        preview = ", ".join(rendered)
        return preview, remaining

    @staticmethod
    def _normalize_members(result: Any) -> List[Any]:
        if result is None:
            return []
        if isinstance(result, set):
            return [str(x) for x in sorted(result)]
        if isinstance(result, list):
            if any(isinstance(item, dict) for item in result):
                return result
            return [str(x) for x in result]
        if isinstance(result, tuple):
            seq = list(result)
            if any(isinstance(item, dict) for item in seq):
                return seq
            return [str(x) for x in seq]
        return [str(result)]

    def _helper_relation_filter(
        self,
        base_ids: List[str],
        candidate_ids: List[str],
        helper: Dict[str, Any],
    ) -> List[str]:
        gfunc = getattr(self, "gfunc", None)
        if gfunc is None:
            return candidate_ids or base_ids
        relation = helper.get("relation")
        if not relation:
            return candidate_ids or base_ids
        direction = str(helper.get("direction", "fwd")).lower()
        target = helper.get("value")
        if isinstance(target, str) and target.startswith("ns:"):
            target = target[3:]
        target = str(target) if target is not None else None
        hop_k = int(helper.get("k", 1))
        path = helper.get("path") or []

        seeds = candidate_ids or base_ids
        if not seeds:
            return []

        result: List[str] = []
        for cid in seeds:
            frontier = {cid}
            ok = True
            for step in path:
                rel = step.get("rel")
                if not rel:
                    ok = False
                    break
                step_dir = str(step.get("direction", "fwd")).lower()
                step_k = int(step.get("k", 1))
                next_nodes: Set[str] = set()
                try:
                    for node in frontier:
                        neighbours = gfunc.hop_k([node], rel, k=step_k, reverse=(step_dir == "rev")) or []
                        next_nodes.update(str(n) for n in neighbours)
                except Exception:
                    next_nodes = set()
                if not next_nodes:
                    ok = False
                    break
                frontier = next_nodes
            if not ok:
                continue

            search_nodes = frontier if path else {cid}
            neighbours: Set[str] = set()
            try:
                for node in search_nodes:
                    hits = gfunc.hop_k([node], relation, k=hop_k, reverse=(direction == "rev")) or []
                    neighbours.update(str(h) for h in hits)
            except Exception:
                neighbours = set()

            if target is not None:
                if target in neighbours:
                    result.append(cid)
            elif neighbours:
                result.append(cid)
        return result

    @staticmethod
    def _select_members_by_ids(members: List[Any], keep_ids: List[str]) -> List[Any]:
        if not keep_ids:
            return []
        lookup: Dict[str, Any] = {}
        for item in members or []:
            sig = GraphAgent._record_signature(item)
            if sig and sig not in lookup:
                lookup[sig] = item
        ordered: List[Any] = []
        for sig in keep_ids:
            if sig in lookup:
                ordered.append(lookup[sig])
            else:
                ordered.append(sig)
        return ordered

    def _apply_filter_helpers(
        self,
        base_members: List[Any],
        filtered_members: List[Any],
        helpers: List[Dict[str, Any]],
        sets_meta: Dict[str, Any],
    ) -> Tuple[List[Any], Dict[str, List[Any]]]:
        members: List[Any] = list(filtered_members or [])
        helper_alias_members: Dict[str, List[Any]] = {}
        current_ids = self._normalized_member_ids(members)
        if not current_ids:
            current_ids = self._normalized_member_ids(base_members)
            members = list(base_members or [])

        for helper in helpers:
            if helper.get("op") != "relation_filter":
                continue
            helper_from = helper.get("helper_from")
            if helper_from:
                source_members = self._members_of_set(sets_meta, str(helper_from))
            else:
                source_members = base_members
            base_ids = self._normalized_member_ids(source_members)
            if not base_ids:
                continue
            # 当 helper_from 提供 owner 集合时，从该集合出发筛选；否则沿用当前集合。
            candidate_ids = current_ids if not helper_from else list(base_ids)
            filtered_ids = self._helper_relation_filter(base_ids, candidate_ids, helper)
            members = self._select_members_by_ids(
                source_members if helper_from else members,
                filtered_ids,
            )
            current_ids = filtered_ids
            helper_to = helper.get("helper_to")
            if helper_to:
                helper_alias_members[str(helper_to)] = list(members)

        return members, helper_alias_members

    def _register_helper_sets(
        self,
        st: dict,
        helper_alias_members: Dict[str, List[Any]],
        source_step: Optional[Dict[str, Any]],
        attr_name: str,
    ) -> None:
        if not helper_alias_members:
            return
        sets_meta = st.setdefault("sets_meta", {})
        uid = (source_step or {}).get("uid")
        for alias, members in helper_alias_members.items():
            payload = {
                "by_step": uid,
                "members": list(members),
                "actual": {
                    "members": list(members),
                    "kind": "helper_filter",
                    "attr": attr_name,
                    "summary": f"helper:{alias}",
                },
                "summary": f"helper:{alias}",
            }
            if attr_name:
                payload["attr_hint"] = attr_name
            sets_meta[alias] = payload

    def _normalize_label_value(self, value: Any) -> str:
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (list, tuple)):
            for item in value:
                cand = self._normalize_label_value(item)
                if cand:
                    return cand
            return ""
        if isinstance(value, dict):
            if "value" in value:
                return self._normalize_label_value(value["value"])
        return ""

    def _remember_label(self, mid: str, label: str) -> None:
        mid = str(mid or "").strip()
        if mid.startswith("ns:"):
            mid = mid[3:]
        label = self._normalize_label_value(label)
        if not mid or not label:
            return
        existing = self._label_cache.get(mid)
        if existing == label:
            return
        if existing:
            self._label_reverse[existing.lower()].discard(mid)
        self._label_cache[mid] = label
        self._label_reverse[label.lower()].add(mid)

    def _label_for(self, mid: str) -> str:
        mid = str(mid or "").strip()
        if mid.startswith("ns:"):
            mid = mid[3:]
        if not mid:
            return ""
        cached = self._label_cache.get(mid)
        if cached:
            return cached
        gfunc = getattr(self, "gfunc", None)
        if not gfunc:
            return ""
        try:
            val = gfunc.get_feature(mid, "name")
        except Exception:
            val = None
        label = self._normalize_label_value(val)
        if label:
            self._remember_label(mid, label)
        return label or ""

    def _lookup_mid_by_label(self, label: str) -> Optional[str]:
        lab = self._normalize_label_value(label)
        if not lab:
            return None
        mids = self._label_reverse.get(lab.lower())
        if mids:
            for mid in mids:
                if mid:
                    return mid
        return None

    def _resolve_filter_value(self, value: Any) -> Tuple[str, str, Optional[str]]:
        raw = value
        mid = None
        if isinstance(raw, str):
            candidate = raw.strip()
            prefix = "ns:"
            if candidate.startswith(prefix):
                candidate = candidate[len(prefix):]
            if candidate.startswith(("m.", "g.")):
                mid = candidate
            else:
                looked = self._lookup_mid_by_label(candidate)
                if looked:
                    mid = looked
        if mid:
            label = self._label_for(mid)
            display = f"{label} ({mid})" if label else mid
            return mid, display, label or None
        text = str(value)
        return text, text, None

    @staticmethod
    def _extract_member_id(item: Any) -> Optional[str]:
        if isinstance(item, dict):
            for key in ("to", "mid", "id", "src"):
                val = item.get(key)
                if val:
                    return str(val)
            return None
        if item is None:
            return None
        return str(item)

    @staticmethod
    def _normalize_member_id(mid: str) -> str:
        if not mid:
            return ""
        s = str(mid)
        if s.startswith("ret:"):
            s = s.split(":", 1)[1]
        if s.startswith("ns:"):
            s = s[3:]
        return s.strip()

    def _display_feature_values(self, raw: Any) -> List[str]:
        values: List[str] = []
        if raw is None:
            return values
        if isinstance(raw, (list, tuple, set)):
            for item in raw:
                values.extend(self._display_feature_values(item))
            return values
        if isinstance(raw, dict):
            for key in ("value", "id", "name"):
                if key in raw:
                    return self._display_feature_values(raw[key])
            return [json.dumps(raw, ensure_ascii=False)]
        if isinstance(raw, str):
            val = raw.strip()
            if val.startswith("ns:"):
                val = val[3:]
            if val.startswith(("m.", "g.")):
                label = self._label_for(val)
                if label:
                    return [f"{label} ({val})"]
                return [val]
            return [val]
        return [str(raw)]

    def _ensure_filter_attr_exposed(
        self,
        st: dict,
        members: List[Any],
        attr: str,
        limit: int = 6,
        *,
        record_evidence: bool = False,
    ) -> List[str]:
        attr = str(attr or "").strip()
        if not attr or not members:
            return []
        gfunc = getattr(self, "gfunc", None)
        if gfunc is None:
            return []
        attr_clean = self._clean_key(attr)
        cache = st.setdefault("_feature_value_cache", {})
        lines: List[str] = []
        for item in members:
            if len(lines) >= limit:
                break
            mid_raw = self._extract_member_id(item)
            if not mid_raw:
                continue
            mid = self._normalize_member_id(mid_raw)
            if not mid:
                continue
            if attr_clean in {"id", "mid", "node_id"}:
                display_vals = [mid]
                cache.setdefault(mid, {})[attr_clean] = display_vals
                st.setdefault("last_features_map", {}).setdefault(mid, set()).add(attr)
                lines.append(f"[{mid}] {attr}: {', '.join(display_vals)}")
                continue
            per_mid = cache.setdefault(mid, {})
            if attr_clean in per_mid:
                display_vals = per_mid[attr_clean]
            else:
                raw_map = st.get("last_features_raw_map", {}).get(mid, {}) or {}
                raw_attr = raw_map.get(attr_clean, attr)
                try:
                    raw_value = gfunc.get_feature(mid, raw_attr)
                except Exception:
                    raw_value = None
                display_vals = self._display_feature_values(raw_value)
                if display_vals:
                    display_vals = list(dict.fromkeys(display_vals))
                per_mid[attr_clean] = display_vals
                if display_vals:
                    st.setdefault("last_features_map", {}).setdefault(mid, set()).add(attr)
            if not display_vals:
                continue
            vals = list(display_vals)
            if len(vals) > 3:
                vals = vals[:3] + [f"…(+{len(display_vals) - 3})"]

            parts: List[str] = []
            # Keep the Filter preview consistent with the regular "features=[...]" style:
            # - always show name (if available)
            # - additionally show the filtered attribute value with its concrete value
            label = self._label_for(mid)
            if label:
                parts.append(f'name:{self._q(label)}')
            joined = ", ".join(vals).strip()
            if joined:
                if not (attr_clean == "name" and label):
                    parts.append(f"{attr}:{self._q(joined)}")
            if not parts:
                continue
            if record_evidence:
                try:
                    keys_shown: List[str] = []
                    for p in parts:
                        key = str(p).split(":", 1)[0].strip()
                        if key:
                            keys_shown.append(key)
                    if keys_shown:
                        self._evidence_add_feat_keys(mid, keys_shown)
                except Exception:
                    pass
            lines.append(f"[{mid}] features=[" + ", ".join(parts) + "]")
        return lines

    def _exec_dynamic(
        self,
        fn: str,
        args_local: Dict[str, Any],
        st: dict,
        sig_for_dedupe: str,
        action: dict,
    ):
        pretty_for_echo = self._sig2pretty.get(sig_for_dedupe)
        if not pretty_for_echo:
            try:
                pretty_for_echo = json.dumps(
                    action,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            except Exception:
                pretty_for_echo = str(action)
        gfunc = getattr(self, "gfunc", None)
        if gfunc is None or not hasattr(gfunc, fn):
            return None
        handler = getattr(gfunc, fn)
        sets_meta = st.setdefault("sets_meta", {})
        kind_lower = fn.lower()
        meta_patch: Dict[str, Any] = {"op": kind_lower}
        actual: Dict[str, Any] = {"kind": kind_lower}

        members: List[Any] = []
        value_present = False
        value = None
        attr_name = ""
        attr_samples_before: List[str] = []
        attr_samples_after: List[str] = []

        helper_alias_members: Dict[str, List[Any]] = {}

        helper_override = False

        if fn == "Filter":
            from_set = args_local.get("from_set")
            base_members = self._members_of_set(sets_meta, str(from_set))
            attr_name = str(args_local.get("attr") or "")
            attr_samples_before = self._ensure_filter_attr_exposed(
                st, base_members, attr_name, record_evidence=True
            )
            raw_value = args_local.get("value")
            mid_value, display_value, label_value = self._resolve_filter_value(raw_value)
            args_local["value"] = mid_value
            filtered = handler(
                base_members,
                args_local.get("attr"),
                args_local.get("op"),
                args_local.get("value"),
            )
            members = self._normalize_members(filtered)
            helper_steps: List[Dict[str, Any]] = []
            if action.get("helpers"):
                helper_steps = action.get("helpers") or []
            elif self.detector and getattr(self.detector, "current_step", None):
                helper_step_info = self.detector.current_step()
                if helper_step_info and helper_step_info.get("helpers"):
                    helper_steps = helper_step_info.get("helpers") or []
            if helper_steps:
                members, helper_alias_members = self._apply_filter_helpers(
                    base_members,
                    members,
                    helper_steps,
                    sets_meta,
                )
                members = self._normalize_members(members)
                # ensure downstream NodeFeature can read basic attributes like name
                self._ensure_filter_attr_exposed(st, members, "name")
                helper_override = True
            if not members:
                st["last_err_code"] = "no_effect"
                return ("ERROR: no_effect", False, None, 0, False, [])
            attr_samples_after = self._ensure_filter_attr_exposed(
                st, members, attr_name, record_evidence=True
            )
            if isinstance(raw_value, str):
                spec_value = raw_value
            else:
                spec_value = mid_value
            actual.update(
                {
                    "from_set": from_set,
                    "attr": attr_name,
                    "op": args_local.get("op"),
                    "value": spec_value,
                    "src_ids": self._first_ids(base_members),
                    "members": members,
                }
            )
            if label_value:
                actual["value_label"] = label_value
                meta_patch["value_label"] = label_value
            actual["value_mid"] = mid_value
            meta_patch["value_mid"] = mid_value
            meta_patch["value"] = spec_value
            meta_patch["members"] = members
            meta_patch["requires"] = [str(from_set)]
            value_present = True
            value = display_value
            meta_patch["value_display"] = display_value
            if attr_samples_before:
                actual["attr_samples_before"] = list(attr_samples_before)
                meta_patch["attr_samples_before"] = list(attr_samples_before)
            if attr_samples_after:
                actual["attr_samples_after"] = list(attr_samples_after)
                meta_patch["attr_samples_after"] = list(attr_samples_after)
            if helper_override:
                actual["helper_override"] = True
                actual["helper_steps"] = helper_steps
                actual["helper_from_sets"] = sorted(
                    {str(h.get("helper_from")) for h in helper_steps if h.get("helper_from")}
                )
                actual["helper_to_sets"] = sorted(
                    {str(h.get("helper_to")) for h in helper_steps if h.get("helper_to")}
                )
                meta_patch["helper_override"] = True
                meta_patch["helper_steps"] = helper_steps
        elif fn == "OrderBy":
            from_set = args_local.get("from_set")
            base_members = self._members_of_set(sets_meta, str(from_set))
            ordered = handler(base_members, args_local.get("attr"), args_local.get("dir", "ASC"))
            members = self._normalize_members(ordered)
            if not members:
                st["last_err_code"] = "no_effect"
                return ("ERROR: no_effect", False, None, 0, False, [])
            actual.update(
                {
                    "from_set": from_set,
                    "attr": args_local.get("attr"),
                    "dir": (args_local.get("dir") or "ASC").upper(),
                    "src_ids": self._first_ids(base_members),
                    "members": members,
                }
            )
            meta_patch["members"] = members
            meta_patch["requires"] = [str(from_set)]
        elif fn == "TopK":
            from_set = args_local.get("from_set")
            base_members = self._members_of_set(sets_meta, str(from_set))
            sliced = handler(base_members, args_local.get("k", 1))
            members = self._normalize_members(sliced)
            if not members:
                st["last_err_code"] = "no_effect"
                return ("ERROR: no_effect", False, None, 0, False, [])
            actual.update(
                {
                    "from_set": from_set,
                    "k": int(args_local.get("k", 1)),
                    "src_ids": self._first_ids(base_members),
                    "members": members,
                }
            )
            meta_patch["members"] = members
            meta_patch["requires"] = [str(from_set)]
        elif fn in {"Union", "Intersect", "Diff"}:
            sets = args_local.get("sets") or args_local.get("requires") or []
            if not isinstance(sets, (list, tuple)) or len(sets) < 2:
                st["last_err_code"] = "invalid_args"
                return ("ERROR: invalid_args", False, None, 0, False, [])
            accum = self._members_of_set(sets_meta, str(sets[0]))
            for name in sets[1:]:
                next_members = self._members_of_set(sets_meta, str(name))
                accum = handler(accum, next_members)
            members = self._normalize_members(accum)
            allow_empty = fn == "Diff"
            if not members and not allow_empty:
                st["last_err_code"] = "no_effect"
                return ("ERROR: no_effect", False, None, 0, False, [])
            actual.update({"sets": [str(s) for s in sets], "members": members})
            meta_patch["members"] = members
            meta_patch["requires"] = [str(s) for s in sets]
        else:
            try:
                result = handler(**args_local)
            except Exception as exc:  # pragma: no cover - runtime safety
                st["last_err_code"] = "dynamic_exec_fail"
                obs_text = f"ERROR: {fn} failed: {exc}"
                return (obs_text, False, None, 0, False, [])

            if not isinstance(result, dict):
                st["last_err_code"] = "dynamic_invalid_result"
                obs_text = f"ERROR: {fn} returned invalid result"
                return (obs_text, False, None, 0, False, [])

            members_raw = result.get("members")
            members = self._normalize_members(members_raw)
            value_present = "value" in result
            value = result.get("value") if value_present else None

            if not members and not value_present:
                st["last_err_code"] = "no_effect"
                obs_text = f"ERROR: {fn} produced no_effect"
                return (obs_text, False, None, 0, False, [])
            if members:
                actual["members"] = members
                meta_patch["members"] = members
            if value_present:
                actual["value"] = value
                meta_patch["value"] = value

        summary, attr_hint = self._summarize_set_action(fn, args_local, fallback=fn)
        if summary:
            meta_patch["summary"] = summary
            actual["summary"] = summary
        if attr_hint:
            meta_patch["attr_hint"] = attr_hint
            actual["attr_hint"] = attr_hint
        samples = self._sample_member_lines(members, attr_hint=attr_hint) if members else []
        if samples:
            meta_patch["samples"] = samples
            meta_patch["preview"] = "; ".join(samples[:2])

        if members and "members" not in actual:
            actual["members"] = members
        if value_present and "value" not in actual:
            actual["value"] = value

        meta_patch["actual"] = actual

        wrote_plan_set = False
        cur_step = None
        if self.detector and getattr(self.detector, "current_step", None):
            cur_step = self.detector.current_step()
            expected_kind = kind_lower
            if expected_kind == "orderby":
                expected_kind = "sort"
            if cur_step and cur_step.get("produces") and str(cur_step.get("kind") or "") == expected_kind:
                wrote_plan_set = bool(
                    self._persist_meta(
                        st,
                        cur_step,
                        cur_step.get("produces"),
                        meta_patch,
                        strict_flag=self.set_id_hybrid,
                    )
                )
                if wrote_plan_set and helper_alias_members:
                    self._register_helper_sets(st, helper_alias_members, cur_step, attr_name)
                if (not wrote_plan_set) and (not self.set_id_hybrid):
                    st["last_err_code"] = "strict_gate"
                    return ("ERROR: strict_gate", False, None, 0, False, [])

        if self.set_id_hybrid and (not wrote_plan_set):
            self._persist_auto_set_meta(st, meta_patch)
            if helper_alias_members:
                self._register_helper_sets(st, helper_alias_members, cur_step, attr_name)

        members_list = meta_patch.get("members") or []
        preview_members, remaining = self._preview_members(
            members_list, self.SET_PREVIEW_LIMIT, record_evidence=True
        )
        if preview_members and remaining > 0:
            preview_members = f"{preview_members} …(+{remaining})"
        obs_lines = [f"{fn} results:"]
        obs_lines.append(f"Members ({len(members_list)}): {preview_members or '∅'}")
        if value_present:
            obs_lines.append(f"Value: {value}")
        if attr_name and attr_samples_before:
            obs_lines.append(f"{attr_name} preview:")
            obs_lines.extend(f"  {line}" for line in attr_samples_before)
        if attr_name and attr_samples_after:
            obs_lines.append(f"{attr_name} after filter:")
            obs_lines.extend(f"  {line}" for line in attr_samples_after)
        details = self._render_set_op_member_details(members_list)
        if details:
            obs_lines.append("")
            obs_lines.extend(details)
        obs_text = self._compose_observation(st, fallback_lines=obs_lines)

        st.pop("last_err_code", None)
        st["last_valid_obs"] = obs_text
        st["last_action"] = action
        st["last_action_echo"] = pretty_for_echo
        self.executed_actions.add(sig_for_dedupe)
        if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
            self.stage_mgr.stack[-1].executed_actions.add(sig_for_dedupe)

        return (obs_text, False, None, len(members_list), bool(members_list), [])

    @staticmethod
    def _strip_phase_contract_blocks(text: str) -> str:
        """
        删除模板/示例中自带的 [PHASE‑CONTRACT – ...] 提示块，
        以便只在末尾统一追加一次。
        结束边界：遇到下一段 Thought:/Action:/Observation:/Do not repeat/System:/或新的方括号块。
        """
        if not isinstance(text, str) or not text:
            return text
        pat = re.compile(
            r'(?ims)^\s*\[\s*phase\s*[-‑–—]\s*contract[^\]]*\]\s*'
            r'(?:.*?(?=^\s*(?:Thought|Action|Observation|Do\s+not\s+repeat|System:|\[|$)))'
        )
        return pat.sub('', text)

    def _plan_is_complete(self) -> bool:
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False):
            return False
        try:
            if hasattr(det, "current_step") and callable(det.current_step):
                if det.current_step() is None:
                    return True
        except Exception:
            pass

        for attr in ("is_complete", "is_done", "done", "finished"):
            flag = getattr(det, attr, None)
            try:
                val = flag() if callable(flag) else flag
            except Exception:
                val = None
            if isinstance(val, bool) and val:
                return True

        try:
            cur = det.current()
        except Exception:
            cur = None
        try:
            hint = (det.hint() or "").lower()
        except Exception:
            hint = ""

        msg_flag = any(s in hint for s in (
            "plan complete",
            "completed all steps",
            "provide the final answer",
            "you have completed all steps",
        ))
        no_next = isinstance(cur, dict) and not cur.get("nxt")
        no_cur = (not cur) or (isinstance(cur, dict) and "idx" not in cur)
        return bool((no_next or no_cur) and msg_flag)

    def _compose_phase_tail(self, phase: str) -> str:
        """Return the unified tail block for a given phase."""
        plan_done = self._plan_is_complete()
        show_finalization = bool(plan_done and getattr(self, "show_plan_complete_hints", False))

        if phase == "action":
            if show_finalization:
                return (
                    "System: PLAN COMPLETE — output exactly ONE Finish JSON now.\n"
                    "No other actions. No 'Thought:' line. No extra text."
                )
            allowed = "RetrieveNode | ForwardHop | ReverseHop | NodeFeature | Filter | OrderBy | TopK | Union | Intersect | Diff | Expand | Finish"
            return (
                "System: Output exactly ONE Action JSON on a single line. Do not write any 'Thought:' line.\n"
                "[CONTRACT–ACTION]\n"
                "Output exactly ONE JSON object on a single line.\n"
                f"- Allowed names: {allowed}\n"
                "- Use double quotes; no trailing text.\n"
                "- INCREMENTAL ONLY: make the minimal change needed; do NOT repeat a previous action signature."
            )

        if phase == "thought":
            base = (
                "System: Respond with 'Thought: <your thought>' only.\n"
                "[CONTRACT–THOUGHT]\n"
                "Output exactly ONE line matching: ^Thought: [^\\n]+$\n"
                "- ONE line only; no JSON/Action/Reflection/Observation or code fences.\n"
                "- Planning only. If you can answer now, say you will call `Finish` next (do NOT output JSON here).\n"
                "- INCREMENTAL ONLY: smallest next step; do NOT restate or retract earlier content.\n"
                "\nThought: "
            )
            if show_finalization:
                base += (
                    "\n\n[FINALIZATION]\n"
                    "Plan completed — your single Thought must state you will call `Finish` next."
                )
            return base

        if phase == "reflection":
            # 兼容：未开启拆分 → 仍用“两行合同”
            if not getattr(self, "split_reflection", False):
                base = (
                    "[CONTRACT–REFLECTION]\n"
                    f"Write exactly TWO lines (TOTAL ≤ {self.REFL_CHAR_BUDGET} chars):\n"
                    f"1) Reflection (≤ {self.REASON_MAX} tokens): summarize what you did + why the last action failed + what to do next. No JSON here.\n"
                    f"2) ONE corrected Action JSON (≤ {self.JSON_MAX} tokens), minified, single line, no code fences; smallest delta.\n"
                    "After the closing brace of line 2, output NOTHING else (no extra text/lines/blank lines). Stop immediately."
                )
                if show_finalization:
                    base += (
                        "\n\n[FINALIZATION]\n"
                        "Plan completed — line 2 MUST be exactly one Finish JSON and NOTHING after it.\n"
                        'Output exactly: {"name":"Finish","args":{"final answer":"<your final answer>"}}'
                    )
                else:
                    base += (
                        "\nIf you can already answer now, you may output the exact Finish JSON instead (and nothing after it)."
                    )
                return base
            # 开启拆分：若外层仍调用 'reflection'，降级为 thought-only（安全）
            base = (
                "System: Respond with 'Thought: <your reflection>' only.\n"
                "[CONTRACT–REFLECTION–THOUGHT]\n"
                "Output exactly ONE line: ^Thought: [^\\n]+$\n"
                "- Summarize what failed and the smallest next correction.\n"
                "- No JSON/Action/Observation/Code fences."
            )
            if show_finalization:
                base += (
                    "\n[FINALIZATION]\n"
                    "Plan completed — your single Thought must state you will call `Finish` next."
                )
            return base + "\n\nThought: "

        if phase == "reflection_thought":
            base = (
                "System: Respond with 'Thought: <your reflection>' only.\n"
                "[CONTRACT–REFLECTION–THOUGHT]\n"
                f"Output exactly ONE line (≤ {self.REFL_THOUGHT_TOK_MAX} tokens): ^Thought: [^\\n]+$\n"
                "- Summarize what failed and the smallest next correction.\n"
                "- No JSON/Action/Observation/Code fences."
            )
            if show_finalization:
                base += (
                    "\n[FINALIZATION]\n"
                    "Plan completed — your Thought must state you will call `Finish` in the next action."
                )
            return base + "\n\nThought: "

        if phase == "reflection_action":
            allowed = "RetrieveNode | ForwardHop | ReverseHop | NodeFeature | Filter | OrderBy | TopK | Union | Intersect | Diff | Expand | Finish"
            base = (
                "System: Output exactly ONE corrected Action JSON on a single line.\n"
                "[CONTRACT–REFLECTION–ACTION]\n"
                f"- Allowed names: {allowed}\n"
                f"- Minified (≤ {self.REFL_JSON_TOK_MAX} tokens); use double quotes; "
                "no code fences; no extra text.\n"
                "- Smallest delta from the failed action; do NOT repeat any past action signature."
            )
            if show_finalization:
                base += (
                    "\n[FINALIZATION]\n"
                    "Plan completed — output exactly ONE Finish JSON now and NOTHING after it."
                )
            return base

        return ""

    # ======★ 状态初始化与重置 ★======
    def _init_state(self):
        """Initialize all mutable runtime fields."""
        # 兜底：只有在 __init__ 没跑、或属性被删掉时才会触发
        if not hasattr(self, "stage_budget"):
            self.stage_budget = getattr(self, "stage_budget", 6)
        # Some unit tests construct GraphAgent via __new__ to avoid heavy deps,
        # then call _init_state(); ensure required config attrs exist.
        if not hasattr(self, "_fb_example_pool"):
            self._fb_example_pool = []
        if not hasattr(self, "_base_examples"):
            self._base_examples = ""
        if not hasattr(self, "_example_seed"):
            self._example_seed = ""
        if not hasattr(self, "allow_duplicate_thought"):
            self.allow_duplicate_thought = False
        if not hasattr(self, "thought_mode"):
            self.thought_mode = "model"
        if not hasattr(self, "thought_placeholder"):
            self.thought_placeholder = "I should decide the next action based on the current context."
        if not hasattr(self, "reflection_thought_placeholder"):
            self.reflection_thought_placeholder = "I should correct the last action based on the error."
        if not hasattr(self, "thought_include_nonce"):
            self.thought_include_nonce = False
        if not hasattr(self, "rel_alias_inverse"):
            self.rel_alias_inverse = {}
        if not hasattr(self, "expand_ttl"):
            self.expand_ttl = int(os.getenv("TOT_EXPAND_TTL_STEPS", "3"))
        if not hasattr(self, "expand_max_steps"):
            self.expand_max_steps = int(os.getenv("TOT_EXPAND_MAX_STEPS", "5"))
        if not hasattr(self, "expand_max_nodes"):
            self.expand_max_nodes = int(os.getenv("TOT_EXPAND_MAX_NODES", "5"))
        if not hasattr(self, "expand_max_relations"):
            self.expand_max_relations = int(os.getenv("TOT_EXPAND_MAX_RELS", "50"))
        if not hasattr(self, "_schema_light"):
            self._schema_light = False
        if not hasattr(self, "prompt_instruction_block"):
            self.prompt_instruction_block = ""
        if not hasattr(self, "toxic_drop_plan_rels"):
            env_toxic = os.getenv("TOT_TOXIC_DROP_PLAN_RELS")
            self.toxic_drop_plan_rels = bool(env_toxic and env_toxic.lower() in {"1", "true", "yes", "on"})
        self.question = ""
        self.key = ""
        if getattr(self, "relation_filter", None):
            self.relation_filter.reset()
        self.rel_usage_count = collections.defaultdict(int)
        self._relation_filter_recent_drops: List[Dict[str, Any]] = []
        self.debug_log: List[str] = []
        self.full_log: List[str] = []
        self.ban_edges: Set[tuple] = set()
        self.g_evidence: Dict[str, Any] = {}
        # MID -> label caches (used by candidate rendering / stable display)
        self._label_cache: Dict[str, str] = {}
        self._label_reverse: Dict[str, Set[str]] = collections.defaultdict(set)
        self.used_keywords_global: Set[str] = set()
        # set of action signatures that have been successfully executed
        self.executed_actions: Set[str] = set()
        # cache thought texts to detect duplicates
        self.executed_thoughts: Set[str] = set()
        self.hop_counter = 0
        # 显示用：规范化签名 -> 模型当时输出顺序的 JSON（一模一样的键顺序/紧凑分隔）
        self._sig2pretty: Dict[str, str] = {}
        self._last_action_meta: Optional[Dict[str, Any]] = None
        self._pending_action_meta: Optional[Dict[str, Any]] = None
        # 结构化存储 Observation，便于后续压缩/渲染
        self._obs_by_step: Dict[int, str] = {}
        self._obs_entries: List[Dict[str, Any]] = []
        # 展示层 ID 伪装映射
        self._id_display_map: Dict[str, str] = {}
        self._step_delta: Dict[int, str] = {}
        self._pinned_steps: Dict[int, Optional[int]] = {}
        self._pinned_order: List[int] = []
        self._expanded_nodes: Dict[Tuple[int, str], Optional[int]] = {}
        self._expanded_order: List[Tuple[int, str]] = []
        self._dropped_relations: Dict[Tuple[int, str], List[Tuple[str, str]]] = {}
        # 压缩块映射：cid -> entry
        self._compressed_map: Dict[str, Dict[str, Any]] = {}
        self._toxic_drop_plan_rels: Set[str] = set()
        self.finished = False
        self.final_guess_used = False
        self.answer = ""
        self.score = 0.0
        self.best_path = ""
        self.best_path_hint = None
        self.entity_hint = {}
        self.detector = None
        self.stopped = False
        self.root: SearchNode = None

        if getattr(self, "stage_mgr", None):
            self.stage_mgr.stack.clear()
        else:
            self.stage_mgr = StageManager(self)

        # 不同 phase 的固定头部缓存，需在新题开始时重置
        try:
            self._fixed_head_cache.clear()
        except Exception:
            self._fixed_head_cache = {}

        # Single-step API runtime state
        self._phase = "idle"
        self._current = None
        self._last_thought = ""
        self._last_observation = ""
        self._last_action_json = ""
        self._last_tail_extra = None
        self._cached_reflection_thought_prompt = ""
        self._cached_reflection_action_prompt = ""
        self._reflect_attempt = 0
        self._reflect_fail_action = None
        self._reflect_fail_obs = ""
        self._reflect_prev_thought = ""
        self._reflect_base_node = None
        self._reflect_anchor_node = None
        self._thought_counter = 0
        self._in_step = False
        self._stage_idx_before = None
        if hasattr(self, "analytics") and self.analytics:
            self.analytics.reset()

    def _hard_reset(self):
        """
        Wipe ALL mutable runtime state created during one QA session.
        Call this before starting a new question if you keep the same object.
        """
        self.executed_actions.clear()
        self.executed_thoughts.clear()
        self._init_state()

    # -------- Single-step helper utilities --------
    def _cur_stage_idx(self) -> int:
        if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
            return max(0, len(self.stage_mgr.stack) - 1)
        return 0

    def _active_budget_of(self, node: Optional[SearchNode]) -> Optional[int]:
        if not (self.stage_mgr and self.stage_mgr.stack):
            return None
        if node is None:
            return None
        stage = self.stage_mgr.stack[-1]
        if node in stage.branch_budget:
            return stage.branch_budget.get(node)
        try:
            cur = stage.active_branches[stage.branch_idx]
        except Exception:
            return None
        return stage.branch_budget.get(cur)


    def _mk_out(
        self,
        *,
        prompt: str,
        phase_before: str,
        observation: str,
        err: Optional[str],
        progress: bool,
        done: bool,
        answer: str = "",
    ) -> StepOutcome:
        stage_idx_before = getattr(self, "_stage_idx_before", None)
        stage_idx_after = self._cur_stage_idx()
        branch_idx = None
        budget = None
        milestone = None
        stage_hint = ""

        if self.stage_mgr and self.stage_mgr.stack:
            stage = self.stage_mgr.stack[-1]
            branch_idx = getattr(stage, "branch_idx", None)
            budget = self._active_budget_of(self._current)

        if self.detector and getattr(self.detector, "enabled", False):
            try:
                state_for_hint = getattr(getattr(self, "_current", None), "state", None)
                milestone = self.detector.current(state_for_hint)
                stage_hint = self.detector.hint(state_for_hint)
            except Exception:
                milestone = None
                stage_hint = ""

        info = {
            "dataset_qid": getattr(self, "_qid", None),
            "milestone": milestone,
            "stage_hint": stage_hint,
            "last_action_json": self._last_action_json,
            "last_observation": observation,
            "reflect_attempt": self._reflect_attempt if str(self._phase).startswith("reflection") else 0,
            "reflect_prev_thought": self._reflect_prev_thought,
        }
        if getattr(self, "_last_tail_extra", None):
            try:
                info["tail_extra"] = copy.deepcopy(self._last_tail_extra)
            except Exception:
                info["tail_extra"] = self._last_tail_extra
        info["meta"] = copy.deepcopy(getattr(self, "_last_action_meta", None))
        if getattr(self, "noise_mgr", None):
            try:
                noise_info = self.noise_mgr.consume_step_info()
                if noise_info:
                    info["noise"] = noise_info
            except Exception as exc:
                self._log("noise", f"consume_step_info fail: {exc}")

        return StepOutcome(
            prompt=prompt or "",
            phase_before=phase_before,
            phase_after=self._phase,
            observation=observation or "",
            err_code=err,
            progress=bool(progress),
            done=bool(done),
            answer=answer if done else "",
            stage_idx_before=stage_idx_before,
            stage_idx_after=stage_idx_after,
            branch_idx=branch_idx,
            budget_current=budget,
            info=info,
        )

    def on_step(self, outcome: StepOutcome):  # pragma: no cover - hook for environments
        """Optional callback executed after each atomic step."""
        return None

    def current_phase(self) -> str:
        return self._phase

    def current_prompt(self) -> str:
        if self._phase == "thought" and self._current is not None:
            text = self._prompt(self._current.scratchpad, "thought", self._current.state)
        if self._phase == "action" and self._current is not None:
            scratch = self._current.scratchpad
            if self._last_thought:
                scratch = scratch + "\nThought: " + self._last_thought
            text = self._prompt(scratch, "action", self._current.state)
        if self._phase == "reflection_thought":
            text = self._cached_reflection_thought_prompt
        if self._phase == "reflection_action":
            text = self._cached_reflection_action_prompt
        if text is None:
            text = ""
        # 触发结构化压缩（基于 obs_entries），再重写 Observation 段
        try:
            if self.context_compress_window > 0 and self.context_compress_trigger > 0:
                if len(text) >= self.context_compress_trigger:
                    self._compress_obs_entries(self.context_compress_window)
            text = self._rewrite_observations(text)
        except Exception:
            pass
        return text

    def reset_episode(
        self,
        question: str,
        gold,
        plan_bundle: Optional[Dict[str, Any]] = None,
    ) -> StepOutcome:
        if self._in_step:
            raise RuntimeError("GraphAgent is already stepping; finish the previous step before resetting.")

        self._hard_reset()
        self.score = 0.0
        self._plan_step_to_exec_step = {}
        self._plan_step_idx_runtime = None
        try:
            self._fixed_head_cache.clear()
        except Exception:
            self._fixed_head_cache = {}

        print(f">>> [GraphAgent.run] start. question={question!r}, gt_answer={gold!r}")

        self.question = question
        # 若是 Freebase，按题目/种子挑选一个 few-shot 示例（单条）
        if self._fb_example_pool:
            key = f"{self._example_seed}|{getattr(self, '_qid', '')}|{question}"
            idx = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % len(self._fb_example_pool)
            chosen = self._fb_example_pool[idx]
            parts = [self._base_examples.strip(), chosen.strip()]
            self.examples = "\n\n".join([p for p in parts if p])
        self.key = gold
        if getattr(self, "relation_filter", None):
            try:
                self.relation_filter.prepare(question)
            except Exception as exc:
                logger.warning("Relation filter prepare failed: %s", exc)
                self.relation_filter = None

        if plan_bundle is not None:
            self.plan_linear = plan_bundle.get("linear", []) or []
            resolved = plan_bundle.get("resolved_entities", {}) or {}
            if resolved:
                self.entity_hint = resolved
        else:
            self.plan_linear = getattr(self, "plan_linear", [])

        # Toxic mode (default OFF): hide all GT hop relations that appear in the plan from prompt-visible evidence.
        self._toxic_drop_plan_rels = set()
        if getattr(self, "toxic_drop_plan_rels", False):
            try:
                rels: Set[str] = set()
                for step in list(getattr(self, "plan_linear", []) or []):
                    if not isinstance(step, dict):
                        continue
                    if str(step.get("kind") or "").lower() != "hop":
                        continue
                    hop = step.get("hop") or {}
                    if not isinstance(hop, dict):
                        continue
                    rel = str(hop.get("rel") or "").strip()
                    if rel:
                        rels.add(rel)
                self._toxic_drop_plan_rels = rels
                self._log("toxic", f"drop_plan_rels enabled: n={len(rels)}")
            except Exception:
                self._toxic_drop_plan_rels = set()

        # Build a fixed "starting id" block from all planner retrieve anchors.
        self._anchor_pool_prompt_block = ""
        if getattr(self, "anchor_pool_in_prompt", False):
            anchors: List[str] = []
            seen: Set[str] = set()
            for step in list(getattr(self, "plan_linear", []) or []):
                if not isinstance(step, dict):
                    continue
                if str(step.get("kind") or "").lower() != "retrieve":
                    continue
                ret = step.get("retrieve") or {}
                if not isinstance(ret, dict):
                    ret = {}
                anchor_id = ret.get("anchor_id")
                if not anchor_id:
                    continue
                mid = self._normalize_mid(str(anchor_id))
                if not mid or mid in seen:
                    continue
                seen.add(mid)
                anchors.append(mid)
            if anchors:
                lines = ["【starting id】"]
                for mid in anchors:
                    name = ""
                    node_type = ""
                    if getattr(self, "gfunc", None) is not None:
                        try:
                            raw_name = self.gfunc.get_feature(mid, "name")
                            if isinstance(raw_name, (list, tuple)):
                                raw_name = raw_name[0] if raw_name else ""
                            name = str(raw_name or "").strip().replace("\n", " ").replace("\r", " ")
                        except Exception:
                            name = ""
                        try:
                            raw_type = self.gfunc.get_type(mid)
                            if isinstance(raw_type, (list, tuple)):
                                raw_type = raw_type[0] if raw_type else ""
                            node_type = str(raw_type or "").strip().replace("\n", " ").replace("\r", " ")
                        except Exception:
                            node_type = ""
                    if name or node_type:
                        parts = []
                        if name:
                            parts.append(name)
                        if node_type:
                            parts.append(node_type)
                        lines.append(f"{mid} ({', '.join(parts)})")
                    else:
                        lines.append(mid)
                self._anchor_pool_prompt_block = "\n".join(lines) + "\n\n"

        # Refresh anchor-pool cache for optional strict RetrieveNode mode.
        try:
            self._anchor_pool_entries = self._build_anchor_pool_entries()
        except Exception:
            self._anchor_pool_entries = []
        self._anchor_pool_vecs = None

        # Initialize noisy branches for this plan (if enabled)
        self._init_noise_branches()

        pl = list(getattr(self, "plan_linear", []))
        uids = [s.get("uid") for s in pl]
        self._log("boot", f"received plan_linear.len={len(pl)} uids={uids}")

        have_plan = bool(pl)
        if (not self.entity_hint) and (not getattr(self, "no_fallback_resolve", False)) and (not have_plan):
            try:
                from tot.planner.keyword_extractor import extract_keywords
                from tot.planner.type_classifier import classify_keywords
                from tot.planner.entity_resolver import resolve_entities

                toks = extract_keywords(
                    question,
                    self.llm,
                    temperature=self.temperature,
                    max_retry=3,
                )
                if isinstance(toks, dict):
                    toks = toks.get("biomedical_keywords", [])
                toks = sorted(set(toks))
                if toks:
                    label = classify_keywords(toks)
                    ents = label.get("entities", [])
                    if ents:
                        self.entity_hint = resolve_entities(
                            ents,
                            self.retriever,
                            question,
                            top_k=3,
                        )
                    else:
                        self.entity_hint = {}
                else:
                    self.entity_hint = {}
            except Exception as e:
                logger.debug("Fallback entity resolve failed: %s", e)
                self.entity_hint = {}
        else:
            self._log(
                "boot",
                f"skip fallback resolver: have_plan={have_plan} "
                f"no_fallback_resolve={getattr(self,'no_fallback_resolve', False)} "
                f"entity_hint={bool(self.entity_hint)}",
            )

        self.detector = StageDetectorSteps(getattr(self, "plan_linear", []), log_fn=self._log)
        self.detector.agent = self
        self.detector.reset_runtime()

        try:
            det_steps = list(getattr(self.detector, "steps", []))
            det_uids = [s.get("uid") for s in det_steps]
            cur = self.detector.current() if self.detector and self.detector.enabled else None
            cur_uid = cur.get("uid") if isinstance(cur, dict) else None
            self._log(
                "boot",
                f"detector.steps={len(det_steps)} uids={det_uids} first_uid={cur_uid}",
            )
        except Exception as e:
            self._log("boot", f"detector.inspect.error={e}")

        root_state = copy.deepcopy(self.root_state_tpl)
        root = SearchNode(root_state, "", 0, None, backbone_log="")
        self.root = root

        first_ms = self.detector.current(root_state) if (self.detector and self.detector.enabled) else None
        self.stage_mgr.start_stage(root, milestone=first_ms)

        self._phase = "thought"
        self._current = root
        self._last_thought = ""
        self._last_observation = ""
        self._last_action_json = ""
        self._last_tail_extra = None
        self._cached_reflection_thought_prompt = ""
        self._cached_reflection_action_prompt = ""
        self._reflect_attempt = 0
        self._reflect_fail_action = None
        self._reflect_fail_obs = ""
        self._reflect_prev_thought = ""
        self._reflect_base_node = None
        self._reflect_anchor_node = None
        self._stage_idx_before = self._cur_stage_idx()

        if getattr(self, "noise_mgr", None):
            try:
                self.noise_mgr.start_episode(
                    question=question,
                    plan_bundle=plan_bundle,
                )
            except Exception as exc:
                self._log("noise", f"noise_mgr.start_episode failed: {exc}")

        prompt = self.current_prompt()
        outcome = self._mk_out(
            prompt=prompt,
            phase_before="idle",
            observation="",
            err=None,
            progress=False,
            done=False,
        )
        try:
            self.on_step(outcome)
        except Exception:
            pass
        return outcome

    def step_with_response(self, response: str | dict | None = None) -> StepOutcome:
        if self._in_step:
            raise RuntimeError("GraphAgent is already stepping; concurrent step is not allowed.")

        self._in_step = True
        # reset per-step noise bookkeeping
        self._plan_step_idx_runtime = None
        try:
            if self._phase == "done":
                outcome = self._mk_out(
                    prompt="",
                    phase_before="done",
                    observation="",
                    err=None,
                    progress=False,
                    done=True,
                    answer=getattr(self, "answer", ""),
                )
                try:
                    self.on_step(outcome)
                except Exception:
                    pass
                return outcome

            if self._current is None:
                raise RuntimeError("reset_episode() must be called before stepping.")

            self._stage_idx_before = self._cur_stage_idx()
            phase_name = self._phase

            # ---- Thought & Reflection Thought ----
            if phase_name == "thought":
                prompt = self.current_prompt()
                if response is None and getattr(self, "thought_mode", "model") == "neutral":
                    text = self._neutral_thought_text()
                    raw = text
                    self._log("thought", f"[neutral] {text}")
                else:
                    raw = self._call_llm(prompt, "thought") if response is None else str(response)
                    text = self._sanitize_thought_output(raw, phase="thought")
                norm_t = _norm(text)

                allow_duplicate_thought = bool(
                    getattr(self, "allow_duplicate_thought", False)
                    or getattr(getattr(self, "args", None), "allow_duplicate_thought", False)
                )
                if (not allow_duplicate_thought) and norm_t in self.executed_thoughts:
                    self._current.state["last_err_code"] = "duplicate_thought"
                    if getattr(self, "analytics", None):
                        self.analytics.note_duplicate_thought()
                    ob = self._error("duplicate_thought")
                    self._log("thought", "ERROR duplicate_thought")
                    stage = self.stage_mgr.stack[-1]
                    delta_inc = f"Thought: {text}\nObservation: {ob}"
                    child = SearchNode(
                        copy.deepcopy(self._current.state),
                        delta_inc,
                        self._current.depth + 1,
                        self._current,
                        backbone_log=stage.static_backbone + stage.dynamic_log,
                    )
                    child.failed = True
                    self._current.children.append(child)
                    self._reflect_base_node = self._current
                    self._reflect_anchor_node = child
                    self._reflect_attempt += 1
                    self._reflect_fail_action = {"name": "Thought", "args": {"text": text}}
                    self._reflect_fail_obs = ob
                    self._cached_reflection_thought_prompt = self._reflection_thought_prompt(
                        self._current,
                        self._reflect_fail_action,
                        ob,
                        self._reflect_attempt,
                    )
                    self._phase = "reflection_thought"
                    outcome = self._mk_out(
                        prompt=self._cached_reflection_thought_prompt,
                        phase_before=phase_name,
                        observation="",
                        err="duplicate_thought",
                        progress=False,
                        done=False,
                    )
                    try:
                        self.on_step(outcome)
                    except Exception:
                        pass
                    return outcome

                # align noise bookkeeping to current planner step
                plan_idx = None
                plan_step_ctx = None
                det = getattr(self, "detector", None)
                if det and getattr(det, "enabled", False):
                    try:
                        cand_idx = getattr(det, "idx", -1) + 1
                    except Exception:
                        cand_idx = None
                    steps = getattr(self, "plan_linear", []) or []
                    if cand_idx is not None and 0 <= cand_idx < len(steps):
                        plan_idx = cand_idx
                        plan_step_ctx = steps[cand_idx]
                self._plan_step_idx_runtime = plan_idx

                if plan_idx is not None and plan_step_ctx and getattr(self, "noise_mgr", None):
                    if (plan_step_ctx.get("kind") or "").lower() == "hop":
                        hop_spec = (plan_step_ctx.get("hop") or {}) if isinstance(plan_step_ctx, dict) else {}
                        src_val = hop_spec.get("bind_from") or hop_spec.get("from") or []
                        if not isinstance(src_val, (list, tuple)):
                            src_list = [src_val] if src_val else []
                        else:
                            src_list = list(src_val)
                        action_gt = {
                            "name": "Hop",
                            "args": {
                                "src": [str(x) for x in src_list],
                                "rel": hop_spec.get("rel", ""),
                                "reverse": bool(hop_spec.get("reverse", False)),
                                "k": int(hop_spec.get("k", 1) or 1),
                            },
                        }
                        chain, offset, _, _, _ = self._noise_for_step(plan_idx)
                        if chain is not None:
                            rec_like = SimpleNamespace(
                                step_no=plan_idx,
                                plan_step=plan_step_ctx,
                                action_gt_json=action_gt,
                                obs_after=None,
                            )
                            head_obs_only = getattr(chain, "head_obs_only", False)
                            # 链头仅改 obs，则跳过 start_thought 包装
                            if offset == 0 and not head_obs_only:
                                text = self.noise_mgr.build_chain_start_thought(
                                    rec_like,
                                    chain,
                                    base_thought=text,
                                )
                            # 尾步 strip 模式也套用 body_thought，使 thought 与展示 noisy rel 对齐
                            elif offset is not None and offset < int(chain.length) - 1:
                                text = self.noise_mgr.build_chain_body_thought(
                                    rec_like,
                                    chain,
                                    offset=offset,
                                    base_thought=text,
                                )
                            elif offset is not None and offset == int(chain.length) - 1:
                                text = self.noise_mgr.build_chain_body_thought(
                                    rec_like,
                                    chain,
                                    offset=offset,
                                    base_thought=text,
                                )

                self.executed_thoughts.add(norm_t)
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_thoughts.add(norm_t)

                self._last_thought = text
                self._phase = "action"
                next_prompt = self.current_prompt()
                outcome = self._mk_out(
                    prompt=next_prompt,
                    phase_before=phase_name,
                    observation="",
                    err=None,
                    progress=False,
                    done=False,
                )
                try:
                    self.on_step(outcome)
                except Exception:
                    pass
                return outcome

            if phase_name == "reflection_thought":
                prompt = self.current_prompt()
                if response is None and getattr(self, "thought_mode", "model") == "neutral":
                    rtext = self._fallback_thought_text(phase="reflection_thought")
                    raw = rtext
                    self._log("reflection", f"[neutral] {rtext}")
                else:
                    raw = self._call_llm(prompt, "reflection_thought") if response is None else str(response)
                    rtext = self._sanitize_thought_output(raw, phase="reflection_thought")
                self._reflect_prev_thought = self._format_thought_line(rtext)
                base = self._reflect_base_node or (self._current.parent or self._current)
                self._cached_reflection_action_prompt = self._reflection_action_prompt(
                    base,
                    self._reflect_fail_action or {},
                    self._reflect_fail_obs or "",
                    self._reflect_attempt,
                    self._reflect_prev_thought,
                )
                self._phase = "reflection_action"
                outcome = self._mk_out(
                    prompt=self._cached_reflection_action_prompt,
                    phase_before=phase_name,
                    observation="",
                    err=None,
                    progress=False,
                    done=False,
                )
                try:
                    self.on_step(outcome)
                except Exception:
                    pass
                return outcome

            # ---- Action & Reflection Action ----
            if phase_name in {"action", "reflection_action"}:
                if self._plan_step_idx_runtime is None:
                    det = getattr(self, "detector", None)
                    steps = getattr(self, "plan_linear", []) or []
                    if det and getattr(det, "enabled", False):
                        try:
                            cand_idx = getattr(det, "idx", -1) + 1
                        except Exception:
                            cand_idx = None
                        if cand_idx is not None and 0 <= cand_idx < len(steps):
                            self._plan_step_idx_runtime = cand_idx

                prompt = self.current_prompt()
                stage_before = (
                    self.analytics.current_stage_info() if getattr(self, "analytics", None) else None
                )
                aline = response
                if aline is None:
                    # Prepare oracle metadata for trace logging (only when we actually call the LLM).
                    self._last_llm_event_idx = 0
                    st_for_oracle = self._current.state
                    if phase_name != "action":
                        base = getattr(self, "_reflect_base_node", None)
                        if base is not None and hasattr(base, "state"):
                            st_for_oracle = base.state
                    if getattr(self, "analytics", None):
                        try:
                            self._pending_llm_meta = self._build_llm_trace_meta_for_action(
                                phase=phase_name,
                                state=st_for_oracle if isinstance(st_for_oracle, dict) else {},
                                stage_before=stage_before,
                            )
                        except Exception:
                            self._pending_llm_meta = None
                    else:
                        self._pending_llm_meta = None
                    aline = self._call_llm(prompt, phase_name)
                else:
                    # Ensure we don't carry meta across externally supplied responses.
                    self._pending_llm_meta = None
                    self._last_llm_event_idx = 0

                parse_start = time.perf_counter()
                parsing_failed = False
                aobj = None
                if isinstance(aline, dict):
                    aobj = aline
                else:
                    try:
                        aobj = self._parse_action(aline)
                    except Exception:
                        parsing_failed = True
                # Attach parsed action (or parse error) to the most recent LLM event.
                if getattr(self, "analytics", None) and getattr(self, "_last_llm_event_idx", 0):
                    try:
                        if parsing_failed:
                            self.analytics.attach_llm_parse_result(
                                self._last_llm_event_idx, parse_error="parse_error"
                            )
                        elif isinstance(aobj, dict):
                            self.analytics.attach_llm_parse_result(
                                self._last_llm_event_idx, parsed_action=aobj
                            )
                    except Exception:
                        pass
                parse_elapsed_ms = int((time.perf_counter() - parse_start) * 1000)
                self._log_checkpoint(
                    "action_parse",
                    phase_name,
                    duration_ms=parse_elapsed_ms,
                    parsing_failed=parsing_failed,
                )

                parent_node = (
                    self._current
                    if phase_name == "action"
                    else (self._reflect_base_node or (self._current.parent or self._current))
                )
                attach_parent = (
                    self._current
                    if phase_name == "action"
                    else (self._reflect_anchor_node or self._current)
                )

                if parsing_failed:
                    ob = "parse error: Could not parse your JSON."
                    parent_node.state["last_err_code"] = "parse"
                    stage = self.stage_mgr.stack[-1]
                    raw_line = str(aline) if aline is not None else "<unavailable>"
                    if phase_name == "action":
                        thought_line = f"Thought: {self._last_thought}" if self._last_thought else ""
                    else:
                        thought_line = self._reflect_prev_thought or ""
                    lines = []
                    if thought_line:
                        lines.append(thought_line)
                    lines.append(f"Action: {raw_line}")
                    lines.append(f"Observation: {ob}")
                    delta_inc = "\n".join(lines)
                    child = SearchNode(
                        copy.deepcopy(parent_node.state),
                        delta_inc,
                        attach_parent.depth + 1,
                        attach_parent,
                        backbone_log=stage.static_backbone + stage.dynamic_log,
                    )
                    child.failed = True
                    attach_parent.children.append(child)

                    self._reflect_base_node = parent_node
                    if phase_name == "action":
                        self._reflect_anchor_node = child
                    elif self._reflect_anchor_node is None:
                        self._reflect_anchor_node = attach_parent
                    self._reflect_attempt += 1
                    self._reflect_fail_action = {"_raw_aline": raw_line, "_error": "parse"}
                    self._reflect_fail_obs = ob
                    base = self._reflect_base_node or parent_node
                    self._cached_reflection_thought_prompt = self._reflection_thought_prompt(
                        base,
                        self._reflect_fail_action,
                        ob,
                        self._reflect_attempt,
                    )
                    self._phase = "reflection_thought"

                    exhausted = self.stage_mgr.tick() <= 0
                    if exhausted:
                        nxt = self.stage_mgr.recover()
                        if not nxt:
                            self.stopped = True
                            self._phase = "done"
                            outcome = self._mk_out(
                                prompt="",
                                phase_before=phase_name,
                                observation="Stage budget exhausted; stopping.",
                                err=None,
                                progress=False,
                                done=True,
                                answer=getattr(self, "answer", ""),
                            )
                            stage_after = (
                                self.analytics.current_stage_info()
                                if getattr(self, "analytics", None)
                                else None
                            )
                            if getattr(self, "analytics", None):
                                self.analytics.record_action_event(
                                    phase=phase_name,
                                    action_obj=None,
                                    raw_action=raw_line,
                                    observation=ob,
                                    err_code="parse",
                                success=False,
                                done=outcome.done,
                                stage_before=stage_before,
                                stage_after=stage_after,
                                reflection_triggered=True,
                                meta={"reason": "parse_error"},
                            )
                            try:
                                self.on_step(outcome)
                            except Exception:
                                pass
                            return outcome
                        self._current = nxt
                        self._phase = "thought"
                        self._last_thought = ""
                        self._reflect_base_node = None
                        self._reflect_fail_action = None
                        self._reflect_fail_obs = ""
                        self._reflect_prev_thought = ""
                        self._reflect_anchor_node = None
                        self._cached_reflection_thought_prompt = ""
                        self._cached_reflection_action_prompt = ""

                    next_prompt = (
                        self._cached_reflection_thought_prompt
                        if self._phase == "reflection_thought"
                        else self.current_prompt()
                    )
                    outcome = self._mk_out(
                        prompt=next_prompt,
                        phase_before=phase_name,
                        observation=ob,
                        err="parse",
                        progress=False,
                        done=False,
                    )
                    stage_after = (
                        self.analytics.current_stage_info()
                        if getattr(self, "analytics", None)
                        else None
                    )
                    if getattr(self, "analytics", None):
                        self.analytics.record_action_event(
                            phase=phase_name,
                            action_obj=None,
                            raw_action=raw_line,
                            observation=ob,
                            err_code="parse",
                            success=False,
                            done=outcome.done,
                            stage_before=stage_before,
                            stage_after=stage_after,
                            reflection_triggered=True,
                            meta={"reason": "parse_error"},
                        )
                    try:
                        self.on_step(outcome)
                    except Exception:
                        pass
                    return outcome

                # ---- Execute action ----
                base_state = copy.deepcopy(parent_node.state)
                plan_idx_for_noise = self._plan_step_idx_runtime
                exec_start = time.perf_counter()
                ob, done, an, _, progress, _ = self._exec_single(aobj, base_state)
                exec_elapsed_ms = int((time.perf_counter() - exec_start) * 1000)
                self._log_checkpoint(
                    "graph_exec",
                    phase_name,
                    duration_ms=exec_elapsed_ms,
                    action=(aobj or {}).get("name") if isinstance(aobj, dict) else None,
                )
                self._log("observation", ob)
                self._last_observation = ob
                action_for_prompt = (
                    self._display_action_for_noise(plan_idx_for_noise, aobj)
                    if isinstance(aobj, dict)
                    else aobj
                )
                try:
                    self._last_action_json = json.dumps(action_for_prompt, ensure_ascii=False, separators=(",", ":"))
                except Exception:
                    self._last_action_json = json.dumps(aobj, ensure_ascii=False, separators=(",", ":"))
                self._last_action_meta = copy.deepcopy(getattr(self, "_pending_action_meta", None))
                stage_for_child = self.stage_mgr.stack[-1]

                if phase_name == "action":
                    thought_line = f"Thought: {self._last_thought}" if self._last_thought else ""
                else:
                    thought_line = self._reflect_prev_thought or ""
                lines = []
                if thought_line:
                    lines.append(thought_line)
                lines.append(f"Action: {self._last_action_json}")
                lines.append(f"Observation: {ob}")
                if hasattr(self, "_step_no"):
                    self._obs_by_step[self._step_no] = ob
                    try:
                        evidence = self._consume_step_evidence_for_observation(base_state)
                    except Exception:
                        evidence = {"shown_nodes": {}, "visible_set_ids": []}
                    self._obs_entries.append(
                        {
                            "step_idx": self._step_no,
                            "text": ob,
                            "compressed": False,
                            "compressed_id": None,
                            "raw": ob,
                            "shown_nodes": evidence.get("shown_nodes") or {},
                            "visible_set_ids": evidence.get("visible_set_ids") or [],
                        }
                    )

                tail_extra = None
                if phase_name == "action":
                    tail_extra = self._on_noise_chain_tail(
                        plan_idx_for_noise,
                        ob,
                        aobj if isinstance(aobj, dict) else {},
                    )
                    if tail_extra:
                        if tail_extra.get("reflection"):
                            lines.append(tail_extra["reflection"])
                        if tail_extra.get("expand_thought"):
                            lines.append(tail_extra["expand_thought"])
                        if tail_extra.get("expand_action"):
                            try:
                                expand_json = json.dumps(
                                    tail_extra["expand_action"],
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                )
                            except Exception:
                                expand_json = str(tail_extra["expand_action"])
                            lines.append(f"Action: {expand_json}")
                            expand_obs = tail_extra.get("expand_prompt")
                            if expand_obs:
                                lines.append(f"[Expand] Observation: {expand_obs}")
                        # 3) replay 展示（GT 回放）
                        if getattr(self, "show_replay_hints", True):
                            for replay in tail_extra.get("replay", []):
                                act_text = replay.get("action_text") or ""
                                obs_text = replay.get("observation") or ""
                                if act_text:
                                    lines.append(f"[Replay] Action: {act_text}")
                                if obs_text:
                                    lines.append(f"[Replay] Observation: {obs_text}")
                    self._last_tail_extra = tail_extra if tail_extra else None
                else:
                    self._last_tail_extra = None

                delta_inc = "\n".join(lines)
                if hasattr(self, "_step_no"):
                    self._step_delta[self._step_no] = delta_inc

                child = SearchNode(
                    base_state,
                    delta_inc,
                    attach_parent.depth + 1,
                    attach_parent,
                    backbone_log=stage_for_child.static_backbone + stage_for_child.dynamic_log,
                    step_no=getattr(self, "_step_no", None),
                )
                child.last_action = aobj
                child.finished = done
                child.answer = an
                err = base_state.get("last_err_code")
                child.failed = bool(err)
                attach_parent.children.append(child)

                stage = None
                if not child.failed:
                    stage = self._stage_of(parent_node)
                    self._swap_branch(stage, parent_node, child, refresh_backbone=False)

                self._current = child

                if done:
                    stage_idx = len(self.stage_mgr.stack) - 1
                    last_stage = self.stage_mgr.stack[stage_idx]
                    self._log(
                        "backbone",
                        f"[before] id={id(last_stage)} len(bk)={len(last_stage.static_backbone)} len(delta)={len(child.delta)}",
                    )
                    lim_tok = getattr(self.stage_mgr, "_ctx_limit", MAX_BACKBONE_CHARS)
                    cpt = float(getattr(self.stage_mgr, "_avg_chars_per_tok", 3.5))
                    char_budget = int(max(lim_tok * cpt, lim_tok))
                    last_stage.static_backbone = (last_stage.static_backbone + child.delta)[-char_budget:]
                    last_stage.static_backbone = self.stage_mgr._trim_to_token_limit(
                        last_stage.static_backbone,
                        lim_tok,
                    )
                    self._log(
                        "backbone",
                        f"[after ] id={id(last_stage)} len(bk)={len(last_stage.static_backbone)} sample={repr(last_stage.static_backbone[:120])}",
                    )
                    self._log(
                        "Backbone",
                        f"static_backbone[-1000:]\n{last_stage.static_backbone[-1000:]}",
                    )
                    self.finished = True
                    self.answer = an
                    self.best_path = child.scratchpad
                    self._phase = "done"
                    self._reflect_base_node = None
                    self._reflect_attempt = 0
                    self._reflect_fail_action = None
                    self._reflect_fail_obs = ""
                    self._reflect_prev_thought = ""
                    self._cached_reflection_thought_prompt = ""
                    self._cached_reflection_action_prompt = ""
                    self._reflect_anchor_node = None
                    self.stage_mgr.tick()
                    outcome = self._mk_out(
                        prompt="",
                        phase_before=phase_name,
                        observation=ob,
                        err=None,
                        progress=progress,
                        done=True,
                        answer=an,
                    )
                    stage_after = (
                        self.analytics.current_stage_info()
                        if getattr(self, "analytics", None)
                        else None
                    )
                    if getattr(self, "analytics", None):
                        self.analytics.record_action_event(
                            phase=phase_name,
                            action_obj=aobj if isinstance(aobj, dict) else None,
                            raw_action=self._last_action_json,
                            observation=ob,
                            err_code=err,
                            success=not bool(err),
                            done=outcome.done,
                            stage_before=stage_before,
                            stage_after=stage_after,
                            reflection_triggered=False,
                            meta={"reason": "finish"},
                        )
                    marker = None
                    if isinstance(aobj, dict):
                        marker = aobj.get("uid") or aobj.get("name")
                    if getattr(self, "analytics", None):
                        self.analytics.finalize_active_stage(
                            reason="finish_action",
                            finished_uid=marker,
                        )
                    try:
                        self.on_step(outcome)
                    except Exception:
                        pass
                    return outcome

                if err:
                    self._reflect_base_node = parent_node
                    self._reflect_anchor_node = child
                    self._reflect_attempt += 1
                    self._reflect_fail_action = aobj
                    self._reflect_fail_obs = ob
                    base = parent_node
                    self._cached_reflection_thought_prompt = self._reflection_thought_prompt(
                        base,
                        aobj,
                        ob,
                        self._reflect_attempt,
                    )
                    self._phase = "reflection_thought"
                else:
                    self._reflect_base_node = None
                    self._reflect_attempt = 0
                    self._reflect_fail_action = None
                    self._reflect_fail_obs = ""
                    self._reflect_prev_thought = ""
                    self._cached_reflection_thought_prompt = ""
                    self._cached_reflection_action_prompt = ""
                    self._reflect_anchor_node = None
                    self._phase = "thought"
                    self._last_thought = ""

                tick_left = self.stage_mgr.tick()
                exhausted = tick_left <= 0
                # Refresh backbone after ticking so the action is charged to the
                # correct stage (avoid decrementing the freshly auto-switched stage).
                if (not exhausted) and stage is not None:
                    self.stage_mgr._refresh_backbone(stage)
                if exhausted:
                    nxt = self.stage_mgr.recover()
                    if not nxt:
                        self.stopped = True
                        self._phase = "done"
                        outcome = self._mk_out(
                            prompt="",
                            phase_before=phase_name,
                            observation="Stage budget exhausted; stopping.",
                            err=None,
                            progress=progress,
                            done=True,
                            answer=getattr(self, "answer", ""),
                        )
                        stage_after = (
                            self.analytics.current_stage_info()
                            if getattr(self, "analytics", None)
                            else None
                        )
                        if getattr(self, "analytics", None):
                            self.analytics.record_action_event(
                                phase=phase_name,
                                action_obj=aobj if isinstance(aobj, dict) else None,
                                raw_action=self._last_action_json,
                                observation=ob,
                                err_code=err,
                                success=False,
                                done=outcome.done,
                                stage_before=stage_before,
                                stage_after=stage_after,
                                reflection_triggered=bool(err),
                                meta={"reason": "stage_exhausted"},
                            )
                        try:
                            self.on_step(outcome)
                        except Exception:
                            pass
                        return outcome
                    self._current = nxt
                    self._phase = "thought"
                    self._last_thought = ""
                    self._reflect_base_node = None
                    self._reflect_anchor_node = None
                    self._reflect_attempt = 0
                    self._reflect_fail_action = None
                    self._reflect_fail_obs = ""
                    self._reflect_prev_thought = ""
                    self._cached_reflection_thought_prompt = ""
                    self._cached_reflection_action_prompt = ""

                next_prompt = (
                    self._cached_reflection_thought_prompt
                    if self._phase == "reflection_thought"
                    else self.current_prompt()
                )
                outcome = self._mk_out(
                    prompt=next_prompt,
                    phase_before=phase_name,
                    observation=ob,
                    err=err,
                    progress=progress,
                    done=False,
                )
                stage_after = (
                    self.analytics.current_stage_info()
                    if getattr(self, "analytics", None)
                    else None
                )
                if getattr(self, "analytics", None):
                    self.analytics.record_action_event(
                        phase=phase_name,
                        action_obj=aobj if isinstance(aobj, dict) else None,
                        raw_action=self._last_action_json,
                        observation=ob,
                        err_code=err,
                        success=not bool(err),
                        done=outcome.done,
                        stage_before=stage_before,
                        stage_after=stage_after,
                        reflection_triggered=bool(err),
                        meta=None,
                    )
                try:
                    self.on_step(outcome)
                except Exception:
                    pass
                return outcome

            # NOTE: Hitting this branch means we fell through without handling the current phase.
            # Returning done=True here can prematurely terminate an episode (even when not finished/stopped),
            # so attempt a safe recovery by resetting to `thought`.
            try:
                self._log("phase", f"unhandled_phase={phase_name!r} (fallthrough); reset to thought")
            except Exception:
                pass
            try:
                self._phase = "thought"
            except Exception:
                pass
            try:
                prompt = self.current_prompt()
            except Exception:
                prompt = ""
            outcome = self._mk_out(
                prompt=prompt,
                phase_before=phase_name,
                observation="",
                err="unhandled_phase",
                progress=False,
                done=False,
            )
            try:
                self.on_step(outcome)
            except Exception:
                pass
            return outcome
        finally:
            self._in_step = False

    # -------- feature helpers --------

    def _q(self, v) -> str:
        """安全地把值包上双引号，处理 None/特殊字符。"""
        return json.dumps("" if v is None else str(v), ensure_ascii=False)

    def _clean_key(self, k: str) -> str:
        """清洗 feature 键名，避免逗号/换行干扰分隔；不改动语义。"""
        if not isinstance(k, str):
            k = str(k)
        k = k.replace(",", "·").replace("\n", " ").replace("\r", " ")
        return k.strip()

    def _feature_keys_from_any(self, keys_or_dict) -> List[str]:
        """从 Node.features(list/tuple) 或 graph_index[node]['features'](dict) 中提取键名。"""
        if keys_or_dict is None:
            return []
        if isinstance(keys_or_dict, (list, tuple, set)):
            raw = list(keys_or_dict)
        elif isinstance(keys_or_dict, dict):
            raw = list(keys_or_dict.keys())
        else:
            raw = []
        out = []
        for k in raw:
            if k is None:
                continue
            sk = self._clean_key(k)
            if sk and sk not in out:
                out.append(sk)
        out.sort()
        return out

    def _value_keys_for(self, node_type: str):
        """
        返回(有序列表, 集合)——该 node_type 允许“带值展示”的字段名（来自
        NODE_TEXT_KEYS）。做归一化查找，兼容大小写/空格/下划线/复数差异。
        """
        vlist = getattr(self, "_value_keys_list", {})
        vset = getattr(self, "_value_keys_set", {})
        exact = (vlist.get(node_type, []), vset.get(node_type, set()))
        if exact[0]:
            return exact

        # 懒构建归一化索引
        if not hasattr(self, "_value_keys_list_norm"):
            vlist_norm, vset_norm = {}, {}
            nt_map = getattr(self, "node_text_keys_map", {}) or {}
            for nt, keys in nt_map.items():
                # 与 gfunc 的规则一致，再额外把空格 -> 下划线
                norm = (
                    self.gfunc._normalize_type_key(nt)
                    if hasattr(self.gfunc, "_normalize_type_key")
                    else str(nt).strip().lower()
                )
                norm = norm.replace(" ", "_")
                vlist_norm[norm] = list(keys)
                vset_norm[norm] = set(keys)
            self._value_keys_list_norm = vlist_norm
            self._value_keys_set_norm = vset_norm

        norm = (
            self.gfunc._normalize_type_key(node_type)
            if hasattr(self.gfunc, "_normalize_type_key")
            else str(node_type or "").strip().lower()
        )
        norm = norm.replace(" ", "_")
        return (
            self._value_keys_list_norm.get(norm, []),
            self._value_keys_set_norm.get(norm, set()),
        )

    def _is_uri_key(self, key: str) -> bool:
        if not isinstance(key, str):
            return False
        s = key.strip()
        return s.startswith("http://") or s.startswith("https://")

    def _format_features_line(
        self, node_id: str, node_name: str, node_type: str, feat_keys: List[str], pad: str
    ) -> str:
        """生成统一的 features 行：白名单字段(带值) + 其它字段(只列名)。"""
        ordered_list, allowed = self._value_keys_for(node_type)
        shown_keys: List[str] = []
        parts = []
        # 1) 白名单：按声明顺序输出带值
        for k in ordered_list:
            if self._is_uri_key(k):
                continue
            val = self.gfunc.get_feature(node_id, k)
            if (val is None or val == "") and k == "name":
                val = node_name or self.g_evidence.get(node_id, {}).get("name", "")
            parts.append(f"{k}:{self._q(val)}")
            shown_keys.append(k)
        # 2) 其它字段：对 name 相关字段补充实际取值；排除 node_type（已在第一行显示）
        for k in feat_keys:
            if self._is_uri_key(k):
                continue
            if k in allowed or k == "node_type":
                continue
            display = k
            if "name" in str(k).lower():
                try:
                    val = self.gfunc.get_feature(node_id, k)
                except Exception:
                    val = None
                if isinstance(val, (list, tuple)):
                    val = val[0] if val else None
                if val:
                    display = f"{k}:{self._q(val)}"
            parts.append(display)
            shown_keys.append(k)
        try:
            self._evidence_add_feat_keys(node_id, shown_keys)
        except Exception:
            pass
        return f"{pad}features=[" + ", ".join(parts) + "]"

    def _remember_feature_keys(self, st: dict, node_id: str, feat_keys: List[str]) -> None:
        """记录节点对应的 feature 键集合，并保存 clean→raw 映射。"""
        fmap = st.setdefault("last_features_map", {})
        fmap[node_id] = set(feat_keys)

        # 构建清洗后键名到原始键名的映射，供 NodeFeature 执行阶段回译
        raw = self.gfunc.graph_index.get(node_id, {}).get("features", {}) or {}
        if isinstance(raw, dict):
            clean2raw = {self._clean_key(k): k for k in raw.keys()}
        else:
            clean2raw = {}
        st.setdefault("last_features_raw_map", {})[node_id] = clean2raw

    # ---------------- Structured evidence (for offline SFT/DPO checks) ----------------
    def _evidence_reset_for_step(self, step_idx: Optional[int]) -> None:
        """Start collecting per-step evidence while rendering the next Observation."""
        if step_idx is None:
            self._pending_step_evidence = None
            return
        self._pending_step_evidence = {
            "step_idx": int(step_idx),
            # mid -> {"rels": set[str], "feat_keys": set[str], "feat_values": {k: set[str]}}
            "shown_nodes": {},
        }

    def _evidence_touch_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        ev = getattr(self, "_pending_step_evidence", None)
        if not isinstance(ev, dict):
            return None
        shown = ev.setdefault("shown_nodes", {})
        if not isinstance(shown, dict):
            return None
        rec = shown.get(node_id)
        if not isinstance(rec, dict):
            rec = {"rels": set(), "feat_keys": set(), "feat_values": {}}
            shown[node_id] = rec
        rec.setdefault("rels", set())
        rec.setdefault("feat_keys", set())
        rec.setdefault("feat_values", {})
        return rec

    def _evidence_add_rels(self, node_id: str, rels: Iterable[str]) -> None:
        rec = self._evidence_touch_node(node_id)
        if not rec:
            return
        try:
            rel_set = rec.get("rels")
            if isinstance(rel_set, set):
                rel_set.update(str(r) for r in rels if r)
        except Exception:
            pass

    def _evidence_add_feat_keys(self, node_id: str, feat_keys: Iterable[str]) -> None:
        rec = self._evidence_touch_node(node_id)
        if not rec:
            return
        try:
            key_set = rec.get("feat_keys")
            if isinstance(key_set, set):
                key_set.update(str(k) for k in feat_keys if k)
        except Exception:
            pass

    def _evidence_add_feat_value(self, node_id: str, key: str, values: Iterable[str]) -> None:
        """Optional: record concrete displayed values for some feature keys."""
        rec = self._evidence_touch_node(node_id)
        if not rec:
            return
        key = str(key or "").strip()
        if not key:
            return
        fmap = rec.get("feat_values")
        if not isinstance(fmap, dict):
            fmap = {}
            rec["feat_values"] = fmap
        bucket = fmap.get(key)
        if not isinstance(bucket, set):
            bucket = set()
            fmap[key] = bucket
        try:
            bucket.update(str(v) for v in values if v is not None and str(v).strip())
        except Exception:
            pass

    def _collect_registry_set_ids(self, st: dict, *, highlight: Optional[str]) -> Set[str]:
        """Return the *display* set IDs that would appear in the Set Registry block."""
        sets_meta = st.get("sets_meta") or {}
        if not sets_meta:
            return set()

        def _is_hidden_set(sid: Any) -> bool:
            return bool(isinstance(sid, str) and sid.endswith("_helper"))

        def _is_nonset_meta(meta: dict) -> bool:
            actual = meta.get("actual") or {}
            op = str(meta.get("op") or actual.get("kind") or "").lower()
            return op in {"node_feature", "node_feature_scan", "nodefeature", "nodefeaturescan"}

        def _is_displayable_set(sid: Any, meta: Any) -> bool:
            if not isinstance(meta, dict):
                return False
            if _is_hidden_set(sid):
                return False
            if _is_nonset_meta(meta):
                return False
            return True

        def _display_set_id(sid: str) -> str:
            if not self.set_id_remap:
                return sid
            disp = self._to_display_set_id(st, sid)
            return disp if disp not in {"<unassigned>", "?"} else "<new set>"

        items: List[Tuple[str, dict]] = []
        if highlight and highlight in sets_meta:
            meta = sets_meta.get(highlight)
            if _is_displayable_set(highlight, meta):
                if self.set_id_remap:
                    self._ensure_display_set_id(st, str(highlight))
                items = [(str(highlight), meta)]  # type: ignore[list-item]
        if not items:
            items = [(str(sid), meta) for sid, meta in sets_meta.items() if _is_displayable_set(sid, meta)]
            items.sort(key=lambda x: int((x[1] or {}).get("created_at") or (x[1] or {}).get("updated_at") or 0))
            if self.set_id_remap:
                for sid, _meta in items:
                    self._ensure_display_set_id(st, sid)

                def _disp_idx(sid: str) -> int:
                    disp = self._to_display_set_id(st, sid)
                    if isinstance(disp, str) and disp.startswith("S") and disp[1:].isdigit():
                        return int(disp[1:])
                    return 10**9

                items.sort(key=lambda x: _disp_idx(x[0]))
        return {str(_display_set_id(sid)) for sid, _ in items if sid}

    def _collect_visible_set_ids_for_observation(self, st: dict) -> Set[str]:
        sets_meta = st.get("sets_meta") or {}
        if not sets_meta:
            return set()
        last_set_id = st.get("last_set_id")
        # In tail-all mode, per-step Observation shows only the latest produced set.
        if getattr(self, "set_registry_all_in_prompt", False):
            if not last_set_id:
                return set()
            return self._collect_registry_set_ids(st, highlight=str(last_set_id))
        # Otherwise, mimic _compose_observation(): highlight the latest set if present, else show all.
        return self._collect_registry_set_ids(st, highlight=str(last_set_id) if last_set_id else None)

    def _consume_step_evidence_for_observation(self, st: dict) -> Dict[str, Any]:
        """Finalize and return the evidence collected for the current step."""
        ev = getattr(self, "_pending_step_evidence", None)
        self._pending_step_evidence = None
        shown_nodes_out: Dict[str, Any] = {}
        if isinstance(ev, dict):
            shown = ev.get("shown_nodes") or {}
            if isinstance(shown, dict):
                for mid, rec in shown.items():
                    if not isinstance(rec, dict):
                        continue
                    rels = rec.get("rels") if isinstance(rec.get("rels"), set) else set(rec.get("rels") or [])
                    feat_keys = (
                        rec.get("feat_keys") if isinstance(rec.get("feat_keys"), set) else set(rec.get("feat_keys") or [])
                    )
                    shown_nodes_out[str(mid)] = {
                        "rels": sorted(str(r) for r in rels if r),
                        "feat_keys": sorted(str(k) for k in feat_keys if k),
                    }
        visible_set_ids = sorted(self._collect_visible_set_ids_for_observation(st))
        return {"shown_nodes": shown_nodes_out, "visible_set_ids": visible_set_ids}

    def _current_state_for_evidence(self) -> dict:
        try:
            stage = self.stage_mgr.stack[-1]
            node = stage.active_branches[stage.branch_idx]
            return node.state or {}
        except Exception:
            return {}

    def get_visible_evidence(self, *, phase: Optional[str] = None, st: Optional[dict] = None) -> Dict[str, Any]:
        """Compute evidence visible in the current prompt without parsing prompt text."""
        if st is None:
            st = self._current_state_for_evidence()
        phase = str(phase or getattr(self, "_phase", "action") or "action")

        visible_entries = [e for e in (self._obs_entries or []) if isinstance(e, dict) and not bool(e.get("compressed"))]
        visible_mids: Set[str] = set()
        rels_by_mid: Dict[str, Set[str]] = collections.defaultdict(set)
        feat_keys_by_mid: Dict[str, Set[str]] = collections.defaultdict(set)
        visible_set_ids: Set[str] = set()

        for entry in visible_entries:
            for sid in entry.get("visible_set_ids") or []:
                if sid:
                    visible_set_ids.add(str(sid))
            shown = entry.get("shown_nodes") or {}
            if not isinstance(shown, dict):
                continue
            for mid, rec in shown.items():
                mid_str = str(mid)
                if not mid_str:
                    continue
                visible_mids.add(mid_str)
                if isinstance(rec, dict):
                    for rel in rec.get("rels") or []:
                        if rel:
                            rels_by_mid[mid_str].add(str(rel))
                    for k in rec.get("feat_keys") or []:
                        if k:
                            feat_keys_by_mid[mid_str].add(str(k))

        # Tail registry is outside Observation blocks (never compressed). Include it when enabled for this phase.
        if (
            st
            and getattr(self, "set_registry_all_in_prompt", False)
            and phase in {"action", "reflection", "reflection_action", "reflection_thought"}
        ):
            visible_set_ids.update(self._collect_registry_set_ids(st, highlight=None))

        return {
            "visible_mids": visible_mids,
            "visible_rels_by_mid": rels_by_mid,
            "visible_feat_keys_by_mid": feat_keys_by_mid,
            "visible_set_ids": visible_set_ids,
        }

    def check_action_evidence(
        self,
        action: Dict[str, Any],
        *,
        phase: Optional[str] = None,
        st: Optional[dict] = None,
    ) -> Tuple[bool, str]:
        """Evidence check for non-Retrieve/Finish actions (no prompt text parsing)."""
        if not isinstance(action, dict):
            return False, "action_not_dict"
        name = str(action.get("name") or "").strip()
        if name in {"RetrieveNode", "Finish"}:
            return True, ""
        args = action.get("args") or {}
        if not isinstance(args, dict):
            args = {}

        ev = self.get_visible_evidence(phase=phase, st=st)
        visible_mids: Set[str] = ev.get("visible_mids") or set()
        rels_by_mid: Dict[str, Set[str]] = ev.get("visible_rels_by_mid") or {}
        feat_keys_by_mid: Dict[str, Set[str]] = ev.get("visible_feat_keys_by_mid") or {}
        visible_set_ids: Set[str] = ev.get("visible_set_ids") or set()

        # Hop-family (ForwardHop/ReverseHop/Hop)
        if name in {"Hop", "ForwardHop", "ReverseHop"}:
            src = args.get("src") or []
            if not isinstance(src, (list, tuple)):
                src = [src]
            src_ids = [self._normalize_mid(str(s)) for s in src if s]
            if not src_ids:
                return False, "hop_missing_src"
            missing = [s for s in src_ids if s not in visible_mids]
            if missing:
                return False, f"hop_src_not_visible:{','.join(missing[:3])}"
            rel = str(args.get("rel") or "").strip()
            if not rel:
                return False, "hop_missing_rel"
            # Union semantics: rel needs to be visible for at least one src.
            if not any(rel in (rels_by_mid.get(s) or set()) for s in src_ids):
                return False, "hop_rel_not_visible"
            return True, ""

        # NodeFeature: only require ids to be visible (weak mode).
        if name == "NodeFeature":
            ids = args.get("ids") or args.get("id") or []
            if not isinstance(ids, (list, tuple)):
                ids = [ids]
            ids_norm = [self._normalize_mid(str(x)) for x in ids if x]
            if not ids_norm:
                return False, "nodefeature_missing_ids"
            missing = [x for x in ids_norm if x not in visible_mids]
            if missing:
                return False, f"nodefeature_id_not_visible:{','.join(missing[:3])}"
            return True, ""

        # Set ops (Filter/OrderBy/TopK/Union/Intersect/Diff)
        if name in {"Filter", "OrderBy", "TopK"}:
            st_eff = st or self._current_state_for_evidence()
            disp_from = str(args.get("from_set") or "").strip()
            if not disp_from:
                return False, "setop_missing_from_set"
            disp_from_eff = disp_from
            if self.set_id_remap and disp_from_eff not in visible_set_ids:
                try:
                    cand = self._to_display_set_id(st_eff, disp_from_eff)
                    if isinstance(cand, str) and cand and cand not in {"<unassigned>", "?"}:
                        disp_from_eff = cand
                except Exception:
                    pass
            if disp_from_eff not in visible_set_ids:
                return False, "setop_from_set_not_visible"
            if name in {"Filter", "OrderBy"}:
                attr_raw = str(args.get("attr") or "").strip()
                if not attr_raw:
                    return False, "setop_missing_attr"
                attr_clean = self._clean_key(attr_raw)
                # Allow ID-based filtering/sorting without requiring the key to be explicitly exposed
                # in features=[...]. The MID itself is already visible whenever it appears in the prompt.
                if attr_clean in {"id", "mid", "node_id"}:
                    return True, ""
                if attr_clean == "overlap":
                    if name != "Filter":
                        return False, "overlap_only_supported_for_filter"
                    value = args.get("value")
                    if not (isinstance(value, (list, tuple)) and len(value) == 4):
                        return False, "overlap_value_invalid"
                    start_pred = str(value[0] or "").strip()
                    end_pred = str(value[1] or "").strip()
                    if not start_pred or not end_pred:
                        return False, "overlap_missing_pred"
                    internal_from = (
                        self._to_internal_set_id(st_eff, disp_from_eff) if self.set_id_remap else disp_from_eff
                    )
                    members = self._members_of_set(st_eff.get("sets_meta") or {}, str(internal_from))
                    member_ids = self._normalize_members(members)
                    visible_members = [m for m in member_ids if m in visible_mids]
                    if not visible_members:
                        return False, "setop_members_not_visible"
                    start_clean = self._clean_key(start_pred)
                    end_clean = self._clean_key(end_pred)
                    ok = any(
                        ((start_pred in (feat_keys_by_mid.get(m) or set())) or (start_clean in (feat_keys_by_mid.get(m) or set())))
                        and ((end_pred in (feat_keys_by_mid.get(m) or set())) or (end_clean in (feat_keys_by_mid.get(m) or set())))
                        for m in visible_members
                    )
                    if not ok:
                        return False, "overlap_pred_not_visible"
                    return True, ""
                internal_from = (
                    self._to_internal_set_id(st_eff, disp_from_eff) if self.set_id_remap else disp_from_eff
                )
                members = self._members_of_set(st_eff.get("sets_meta") or {}, str(internal_from))
                member_ids = self._normalize_members(members)
                visible_members = [m for m in member_ids if m in visible_mids]
                if not visible_members:
                    return False, "setop_members_not_visible"
                ok = any(
                    (attr_raw in (feat_keys_by_mid.get(m) or set()))
                    or (attr_clean in (feat_keys_by_mid.get(m) or set()))
                    for m in visible_members
                )
                if not ok:
                    return False, "setop_attr_not_visible"
            return True, ""

        if name in {"Union", "Intersect", "Diff"}:
            st_eff = st or self._current_state_for_evidence()
            sets = args.get("sets") or args.get("requires") or []
            if not isinstance(sets, (list, tuple)):
                sets = [sets]
            disp_sets_raw = [str(s).strip() for s in sets if s]
            disp_sets: List[str] = []
            for s in disp_sets_raw:
                s_eff = s
                if self.set_id_remap and s_eff not in visible_set_ids:
                    try:
                        cand = self._to_display_set_id(st_eff, s_eff)
                        if isinstance(cand, str) and cand and cand not in {"<unassigned>", "?"}:
                            s_eff = cand
                    except Exception:
                        pass
                disp_sets.append(s_eff)
            if not disp_sets:
                return False, "setop_missing_sets"
            missing = [s for s in disp_sets if s not in visible_set_ids]
            if missing:
                return False, "setop_set_not_visible"
            return True, ""

        if name == "Expand":
            # Expand evidence checks are optional and can be handled by the caller.
            return True, ""

        # Unknown action type: do not assert evidence.
        return True, ""

    def _resolve_ret_alias(self, nid: str, st: dict) -> tuple[str, bool]:
        """若 nid 形如 'ret:<id>' 且该 <id> 已在 st['retrieved'] 中，则返回 (<id>, True)；
        否则返回 (原样, False) 表示当前不可用（需要先 Retrieve）。"""
        s = str(nid)
        if s.startswith("ret:"):
            bare = s.split(":", 1)[1]
            return (bare, bare in st.get("retrieved", {}))
        return (s, True)

    def _canon_action_signature(self, fn: str, args: dict, st: dict) -> str:
        """为重复检测构造 *规范化* 的动作签名：
        - Hop/NodeFeature: 若 src/ids 中出现 'ret:<id>' 且已检索到 -> 用裸 id 代替
        - 其它字段做最小规范化（bool/int/空白）"""
        a = copy.deepcopy(args or {})
        if fn == "Hop":
            src = a.get("src", [])
            if not isinstance(src, (list, tuple)):
                src = [src]
            canon = []
            for nid in src:
                nid_norm, ok = self._resolve_ret_alias(nid, st)
                canon.append(nid_norm if ok else str(nid))
            a["src"] = sorted(canon)
            a["k"] = int(a.get("k", 1))
            a["reverse"] = bool(a.get("reverse", False))
            a["rel"] = str(a.get("rel", "")).strip()
        elif fn == "NodeFeature":
            ids_raw = a.get("ids", a.get("id", []))
            ids = [ids_raw] if not isinstance(ids_raw, (list, tuple)) else list(ids_raw)
            canon = []
            for nid in ids:
                nid_norm, ok = self._resolve_ret_alias(nid, st)
                canon.append(nid_norm if ok else str(nid))
            a["ids"] = sorted(canon)
            a.pop("id", None)
            a["attr"] = self._clean_key(str(a.get("attr", "")))
        elif fn == "RetrieveNode":
            a["keyword"] = str(a.get("keyword", "")).strip()
        elif fn == "Filter":
            a["from_set"] = str(a.get("from_set", "")).strip()
            a["attr"] = str(a.get("attr", "")).strip()
            a["op"] = str(a.get("op", "==")).strip()
            # value 可以是 list/tuple；保持 json 序列化特性
        elif fn == "OrderBy":
            a["from_set"] = str(a.get("from_set", "")).strip()
            a["attr"] = str(a.get("attr", "")).strip()
            a["dir"] = str(a.get("dir", "ASC")).upper()
        elif fn == "TopK":
            a["from_set"] = str(a.get("from_set", "")).strip()
            a["k"] = int(a.get("k", 1))
        elif fn in {"Union", "Intersect", "Diff"}:
            sets = a.get("sets", []) or a.get("requires", [])
            if not isinstance(sets, (list, tuple)):
                sets = [sets]
            if fn == "Diff":
                a["sets"] = [str(x) for x in sets]
            else:
                a["sets"] = sorted(str(x) for x in sets)
            a.pop("requires", None)
        return f"{fn}:{json.dumps(a, sort_keys=True, ensure_ascii=False)}"

    def _materialize_nodes_from_candidates(
        self,
        candidates: Sequence[Any],
        keyword: str,
        st: dict,
    ) -> Tuple[List[Node], Set[str], Set[str], List[str]]:
        nodes: List[Node] = []
        relu: Set[str] = set()
        featu: Set[str] = set()
        newly_added: List[str] = []
        retrieved = st.setdefault("retrieved", {})
        for entry in candidates:
            cand = None
            if isinstance(entry, dict):
                cand = entry
            elif isinstance(entry, (tuple, list)) and entry and isinstance(entry[-1], dict):
                cand = entry[-1]
            elif isinstance(entry, str):
                cand = {"id": entry}
            if not isinstance(cand, dict):
                continue
            nid = cand.get("id")
            if not nid:
                continue
            nid = self._normalize_mid(str(nid))
            if not nid:
                continue
            if nid not in retrieved:
                newly_added.append(nid)
            retrieved[nid] = True
            ndata = self.gfunc.graph_index.get(nid, {}) if hasattr(self, "gfunc") else {}
            feats_dict = (ndata or {}).get("features", {}) or {}
            # 如有 FBGraphFuncs，可直接按 ID 拉一遍节点三元组（不跑关键词检索）
            gdata = None
            if hasattr(self, "gfunc") and hasattr(self.gfunc, "_get_node_data"):
                try:
                    gdata = self.gfunc._get_node_data(nid)
                    if isinstance(gdata, dict) and (gdata.get("features") or {}):
                        feats_dict = gdata.get("features", {}) or feats_dict
                except Exception:
                    gdata = None
            name_hint = cand.get("name") or feats_dict.get("name", "")
            if isinstance(name_hint, (list, tuple)):
                name_hint = name_hint[0] if name_hint else ""
            ntype = cand.get("type") or cand.get("node_type") or ""
            if isinstance(ntype, (list, tuple)):
                ntype = ntype[0] if ntype else ""
            if not ntype:
                try:
                    types = self.gfunc.get_type(nid)
                    if isinstance(types, (list, tuple)) and types:
                        ntype = types[0]
                except Exception:
                    ntype = ""
            if not ntype:
                feat_nt = feats_dict.get("node_type")
                if isinstance(feat_nt, (list, tuple)):
                    feat_nt = feat_nt[0] if feat_nt else ""
                elif feat_nt:
                    feat_nt = str(feat_nt)
                ntype = feat_nt or ""
            try:
                rels = cand.get("relations")
                if rels is None and isinstance(gdata, dict):
                    neighbors = gdata.get("neighbors")
                    if isinstance(neighbors, dict) and neighbors:
                        rels = list(neighbors.keys())
                # Always union with authoritative relation listing when available.
                # `_get_node_data()` may be a sampled cache and can miss predicates.
                base_rels = list(rels or [])
                try:
                    full_rels = self.gfunc.list_relations(nid)
                except Exception:
                    full_rels = []
                if full_rels:
                    rels = sorted(set(base_rels).union(full_rels)) if base_rels else full_rels
                else:
                    rels = base_rels
            except Exception:
                rels = []
            try:
                feat_keys = cand.get("feature_keys")
                if feat_keys is None and feats_dict:
                    feat_keys = list(feats_dict.keys())
                if feat_keys is None and isinstance(gdata, dict):
                    gfeats = gdata.get("features")
                    if isinstance(gfeats, dict) and gfeats:
                        feat_keys = list(gfeats.keys())
                # Always union with authoritative literal-key listing when available.
                base_keys = list(feat_keys or [])
                try:
                    full_keys = self.gfunc.list_features(nid)
                except Exception:
                    full_keys = []
                if full_keys:
                    feat_keys = sorted(set(base_keys).union(full_keys)) if base_keys else full_keys
                else:
                    feat_keys = base_keys
            except Exception:
                feat_keys = list(feats_dict.keys())
            rel_list = list(rels or [])
            feat_list = list(feat_keys or [])
            node_obj = Node(
                id=nid,
                name=str(name_hint or ""),
                node_type=str(ntype or ""),
                relations=rel_list,
                features=feat_list,
            )
            nodes.append(node_obj)
            label_candidate = (
                self._normalize_label_value(node_obj.name)
                or self._normalize_label_value((feats_dict or {}).get("type.object.name"))
                or self._normalize_label_value((feats_dict or {}).get("fb:type.object.name"))
            )
            if label_candidate:
                self._remember_label(nid, label_candidate)
            st.setdefault("retrieved_nodes", []).append(node_obj)
            keys = self._feature_keys_from_any(node_obj.features)
            self._remember_feature_keys(st, node_obj.id, keys)
            relu.update(rel_list)
            featu.update(feat_list)
            if nid not in self.g_evidence:
                self.g_evidence[nid] = {"keyword": keyword, "type": node_obj.node_type, "name": node_obj.name}
            else:
                self.g_evidence[nid].setdefault("keyword", keyword)
                if node_obj.node_type and not self.g_evidence[nid].get("type"):
                    self.g_evidence[nid]["type"] = node_obj.node_type
                if node_obj.name and not self.g_evidence[nid].get("name"):
                    self.g_evidence[nid]["name"] = node_obj.name
        return nodes, relu, featu, newly_added

    # ---------------- Anchor-pool (starting-id) retrieve helpers ----------------
    def _build_anchor_pool_entries(self) -> List[Dict[str, str]]:
        """
        Build a stable list of {id, keyword} from planner 'retrieve' steps.
        Used by strict RetrieveNode(anchor-pool) mode.
        """
        entries: List[Dict[str, str]] = []
        seen: Set[str] = set()
        for step in list(getattr(self, "plan_linear", []) or []):
            if not isinstance(step, dict):
                continue
            if str(step.get("kind") or "").lower() != "retrieve":
                continue
            spec = step.get("retrieve") or {}
            if not isinstance(spec, dict):
                continue
            aid = spec.get("anchor_id")
            if not aid:
                continue
            mid = self._normalize_mid(str(aid))
            if not mid or mid in seen:
                continue
            kw = (spec.get("keyword") or "").strip()
            if not kw:
                # fallback: use entity name as anchor keyword
                try:
                    raw_name = self.gfunc.get_feature(mid, "name") if getattr(self, "gfunc", None) else ""
                    if isinstance(raw_name, (list, tuple)):
                        raw_name = raw_name[0] if raw_name else ""
                    kw = str(raw_name or "").strip()
                except Exception:
                    kw = ""
            kw = kw.replace("\n", " ").replace("\r", " ").strip()
            if not kw:
                kw = mid
            entries.append({"id": mid, "keyword": kw})
            seen.add(mid)
        return entries

    def _ensure_anchor_pool_encoder(self):
        if getattr(self, "_anchor_pool_encoder", None) is not None:
            return self._anchor_pool_encoder
        model_name = (getattr(self, "anchor_pool_embed_model", None) or "").strip()
        if not model_name:
            model_name = "sentence-transformers/all-mpnet-base-v2"
        try:
            from sentence_transformers import SentenceTransformer

            self._anchor_pool_encoder = SentenceTransformer(model_name)
        except Exception as exc:
            self._log("retrieve", f"anchor_pool_encoder_init_failed: {exc}")
            self._anchor_pool_encoder = None
        return self._anchor_pool_encoder

    @staticmethod
    def _vec_dot(a: Any, b: Any) -> float:
        try:
            return float(a @ b)
        except Exception:
            try:
                return float(sum(float(x) * float(y) for x, y in zip(a, b)))
            except Exception:
                return 0.0

    def _encode_anchor_pool_texts(self, texts: Sequence[str]) -> Optional[Any]:
        enc = self._ensure_anchor_pool_encoder()
        if enc is None or not texts:
            return None
        try:
            return enc.encode(
                list(texts),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except TypeError:
            try:
                return enc.encode(list(texts), normalize_embeddings=True)
            except Exception:
                return None
        except Exception:
            return None

    def _match_anchor_pool(self, keyword: str) -> Optional[Dict[str, Any]]:
        """Return {'id': mid, 'keyword': anchor_kw, 'score': sim} or None if pool/encoder unavailable."""
        kw = (keyword or "").strip()
        if not kw:
            return None

        entries = list(getattr(self, "_anchor_pool_entries", []) or [])
        if not entries:
            entries = self._build_anchor_pool_entries()
            self._anchor_pool_entries = entries
            self._anchor_pool_vecs = None
        if not entries:
            return None

        # If user passes a MID directly, treat it as an exact anchor match.
        try:
            mid_kw = self._normalize_mid(kw)
        except Exception:
            mid_kw = ""
        if mid_kw:
            for ent in entries:
                if str(ent.get("id") or "") == mid_kw:
                    return {"id": mid_kw, "keyword": ent.get("keyword"), "score": 1.0}

        # Exact match shortcut
        kw_low = kw.lower()
        for ent in entries:
            ent_kw = (ent.get("keyword") or "").strip()
            if ent_kw and ent_kw.lower() == kw_low:
                return {"id": ent.get("id"), "keyword": ent_kw, "score": 1.0}

        vecs = getattr(self, "_anchor_pool_vecs", None)
        if vecs is None or (hasattr(vecs, "__len__") and len(vecs) != len(entries)):
            anchor_texts = [(e.get("keyword") or e.get("id") or "").strip() for e in entries]
            vecs = self._encode_anchor_pool_texts(anchor_texts)
            if vecs is None:
                return None
            self._anchor_pool_vecs = vecs

        qvecs = self._encode_anchor_pool_texts([kw])
        if qvecs is None:
            return None
        try:
            qvec = qvecs[0]
        except Exception:
            qvec = qvecs

        sims: List[float] = []
        try:
            for v in vecs:
                sims.append(self._vec_dot(v, qvec))
        except Exception:
            return None
        if not sims:
            return None

        best_idx = max(range(len(sims)), key=lambda i: sims[i])
        best = entries[best_idx]
        return {
            "id": best.get("id"),
            "keyword": best.get("keyword"),
            "score": float(sims[best_idx]),
        }

    def _relation_filter_log_file(self) -> str:
        if self._relation_filter_log_path:
            return self._relation_filter_log_path
        log_dir = getattr(self, "_log_dir", ".")
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, "relation_filter_stats.jsonl")
        self._relation_filter_log_path = path
        return path

    def _log_relation_filter_event(self, payload: Dict[str, Any]) -> None:
        try:
            payload.setdefault("qid", getattr(self, "_qid", None))
            payload.setdefault("step", getattr(self, "_step_no", None))
            path = self._relation_filter_log_file()
            with open(path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            logger.debug("Failed to write relation filter log", exc_info=True)

    def _format_relation_display(
        self,
        node_id: str,
        entries: List[Tuple[str, str]],
    ) -> str:
        if not entries:
            return ""
        forced = set()
        nxt = None
        det = getattr(self, "detector", None)
        if det and getattr(det, "enabled", False):
            try:
                nxt = det.current_step()
            except Exception:
                nxt = None
        future_rel_limit = getattr(self, "relation_filter_future_hops", 2)
        pending_rels: List[str] = []
        if nxt and nxt.get("kind") == "hop":
            rel_name = nxt.get("hop", {}).get("rel")
            if rel_name:
                pending_rels.append(rel_name)
        if det and getattr(det, "enabled", False) and len(pending_rels) < future_rel_limit:
            try:
                steps = list(getattr(det, "steps", []))
                idx = getattr(det, "idx", -1)
                done = set(getattr(det, "_done_uids", set()))
                j = max(idx + 1, 0)
                while j < len(steps) and len(pending_rels) < future_rel_limit:
                    cand = steps[j]
                    uid = cand.get("uid")
                    if uid in done:
                        j += 1
                        continue
                    if cand.get("kind") == "hop":
                        rel_name = cand.get("hop", {}).get("rel")
                        if rel_name:
                            pending_rels.append(rel_name)
                    j += 1
            except Exception:
                pass
        if not pending_rels:
            try:
                plan_steps = list(getattr(self, "plan_linear", []) or [])
                for step in plan_steps:
                    if step.get("kind") != "hop":
                        continue
                    rel_name = step.get("hop", {}).get("rel")
                    if rel_name:
                        pending_rels.append(rel_name)
                        if len(pending_rels) >= future_rel_limit:
                            break
            except Exception:
                pass
        for rel_name in pending_rels:
            if rel_name:
                forced.add(rel_name)
        filtered = entries
        rf = getattr(self, "relation_filter", None)
        if rf is not None:
            try:
                res_filtered = rf.filter_relations(
                    entries,
                    forced_keep=forced,
                    rel_usage=getattr(self, "rel_usage_count", None),
                    return_scores=True,
                )
                if isinstance(res_filtered, tuple):
                    filtered, score_map = res_filtered
                else:
                    filtered, score_map = res_filtered, {}
            except Exception as exc:
                logger.warning("Relation filter error: %s", exc)
                self.relation_filter = None
                filtered = entries
                score_map = {}
            else:
                if filtered is not entries and len(filtered) < len(entries):
                    kept = {rel for rel, _ in filtered}
                    dropped = [rel for rel, _ in entries if rel not in kept]
                    if dropped:
                        event = {
                            "type": "filter_applied",
                            "node_id": node_id,
                            "before": len(entries),
                            "after": len(filtered),
                            "dropped": dropped,
                            "kept": [rel for rel, _ in filtered],
                            "forced_keep": list(forced),
                        }
                        self._log_relation_filter_event(event)
                        cur_step = getattr(self, "_step_no", None)
                        plan_uid = None
                        if self.detector and getattr(self.detector, "current_step", None):
                            try:
                                step_ctx = self.detector.current_step()
                                plan_uid = step_ctx.get("uid")
                            except Exception:
                                plan_uid = None
                        key = (cur_step, node_id)
                        self._dropped_relations[key] = dropped
                        for rel in dropped:
                            info = score_map.get(rel, {})
                            reason = "below_threshold"
                            if info and info.get("score") is not None and info.get("threshold") is not None:
                                if info["score"] >= info["threshold"]:
                                    reason = "filtered"
                        self._relation_filter_recent_drops.append(
                            {
                                "rel": rel,
                                    "node_id": node_id,
                                    "step": cur_step,
                                    "plan_uid": plan_uid,
                                    "forced_keep": list(forced),
                                    "rel_usage_count": (getattr(self, "rel_usage_count", {}) or {}).get(rel),
                                    "score": info.get("score"),
                                    "score_sem": info.get("score_sem"),
                                    "threshold": info.get("threshold"),
                                    "before": [r for r, _ in entries],
                                    "after": [r for r, _ in filtered],
                                    "reason": reason,
                                    "qid": getattr(self, "qid", None),
                                    "question": getattr(self, "question", None),
                                }
                            )
        if getattr(self, "toxic_drop_plan_rels", False) and getattr(self, "_toxic_drop_plan_rels", None):
            try:
                block = getattr(self, "_toxic_drop_plan_rels", set()) or set()
                if block:
                    filtered = [e for e in filtered if e and str(e[0]) not in block]
            except Exception:
                pass
        try:
            self._evidence_add_rels(node_id, [rel for rel, _ in filtered if rel])
        except Exception:
            pass
        return ", ".join(display for _, display in filtered if display)

    def _check_relation_filter_miss(self, rel: str, src_ids: Sequence[str]) -> None:
        if not rel:
            return
        src_set = {str(s) for s in src_ids}
        cur_step = getattr(self, "_step_no", None)
        hits = []
        remaining = []
        for rec in self._relation_filter_recent_drops:
            if rec.get("rel") == rel and (not src_set or rec.get("node_id") in src_set):
                step_rec = rec.get("step")
                if cur_step is None or step_rec is None or (cur_step - step_rec) <= 1:
                    hits.append(rec)
                    continue
            remaining.append(rec)
        self._relation_filter_recent_drops = remaining
        if hits:
            event = {
                "type": "potential_miss",
                "relation": rel,
                "src_ids": list(src_ids),
                "dropped_records": hits,
                "step_idx": cur_step,
                "plan_uid": hits[0].get("plan_uid") if hits else None,
                "rel_usage_count": (getattr(self, "rel_usage_count", {}) or {}).get(rel),
                "forced_keep": hits[0].get("forced_keep") if hits else None,
                "qid": getattr(self, "qid", None),
                "question": getattr(self, "question", None),
            }
            self._log_relation_filter_event(event)

    # ---------------- Expand helpers ----------------
    def _expire_expansions(self, current_step: Optional[int]) -> None:
        if not current_step or current_step <= 0:
            return
        if self.expand_ttl <= 0:
            return
        ttl = self.expand_ttl
        # pinned steps
        new_order = []
        for step in self._pinned_order:
            exp = self._pinned_steps.get(step)
            if exp is not None and exp <= current_step - ttl:
                self._pinned_steps.pop(step, None)
                continue
            new_order.append(step)
        self._pinned_order = new_order
        # expanded nodes
        new_node_order: List[Tuple[int, str]] = []
        for key in self._expanded_order:
            exp = self._expanded_nodes.get(key)
            if exp is not None and exp <= current_step - ttl:
                self._expanded_nodes.pop(key, None)
                continue
            new_node_order.append(key)
        self._expanded_order = new_node_order

    def _enforce_expand_limits(self) -> None:
        max_steps = max(self.expand_max_steps, 0)
        if max_steps and len(self._pinned_steps) > max_steps:
            while len(self._pinned_steps) > max_steps and self._pinned_order:
                victim = self._pinned_order.pop(0)
                self._pinned_steps.pop(victim, None)
        max_nodes = max(self.expand_max_nodes, 0)
        if max_nodes and len(self._expanded_nodes) > max_nodes:
            while len(self._expanded_nodes) > max_nodes and self._expanded_order:
                victim = self._expanded_order.pop(0)
                self._expanded_nodes.pop(victim, None)

    def _handle_expand_action(self, action: dict, st: dict) -> Tuple[str, bool, None, int, bool, list]:
        args = action.get("args") or {}
        raw_steps = args.get("step_ids") or []
        raw_nodes = args.get("node_ids") or []
        cur_step = getattr(self, "_step_no", None)
        self._expire_expansions(cur_step)

        pinned_added: List[int] = []
        expanded_added: List[Tuple[int, str]] = []

        step_ids: List[int] = []
        for s in raw_steps:
            try:
                step_ids.append(int(s))
            except Exception:
                continue
        # 恢复被压缩的观察
        if step_ids:
            self._decompress_steps(step_ids)
        for sid in step_ids:
            if sid in self._obs_by_step:
                if sid not in self._pinned_steps:
                    self._pinned_order.append(sid)
                    pinned_added.append(sid)
                self._pinned_steps[sid] = cur_step if self.expand_ttl > 0 else None

        node_ids: List[str] = [str(n) for n in raw_nodes if str(n)]
        if node_ids:
            for (step, nid), rels in self._dropped_relations.items():
                if nid in node_ids and rels:
                    key = (step, nid)
                    if key not in self._expanded_nodes:
                        self._expanded_order.append(key)
                        expanded_added.append(key)
                    self._expanded_nodes[key] = cur_step if self.expand_ttl > 0 else None

        self._enforce_expand_limits()
        st.pop("last_err_code", None)

        parts = []
        if pinned_added:
            parts.append(f"pinned steps={sorted(pinned_added)}")
        if expanded_added:
            parts.append(
                "expanded nodes="
                + ", ".join(f"(step={s},node={n})" for s, n in expanded_added)
            )
        if not parts:
            parts.append("no-op")
        obs_text = "Expand applied: " + "; ".join(parts)
        return (obs_text, False, None, 0, False, [])

    def _render_history_with_expand(
        self,
        node: "SearchNode",
        token_limit: Optional[int] = None,
        fallback_ctx: Optional[str] = None,
    ) -> Optional[str]:
        if not node:
            return fallback_ctx
        # 如果没有任何 pin/展开，直接用原上下文
        if not (self._pinned_steps or self._expanded_nodes):
            return fallback_ctx

        self._expire_expansions(getattr(self, "_step_no", None))

        blocks: List[Tuple[Optional[int], str]] = []
        cur = node
        while cur:
            if cur.delta:
                step = getattr(cur, "step_no", None)
                text = cur.delta
                extras: List[str] = []
                if step is not None:
                    for (s, nid), rels in self._dropped_relations.items():
                        if s == step and (s, nid) in self._expanded_nodes:
                            rels_to_show = rels
                            if self.expand_max_relations > 0:
                                rels_to_show = rels[: self.expand_max_relations]
                            rel_line = ", ".join(rel for rel, _ in rels_to_show)
                            extras.append(f"[Expanded relations] node={nid}: {rel_line}")
                if extras:
                    text = text + "\n" + "\n".join(extras)
                blocks.append((step, text))
            cur = cur.parent
        blocks.reverse()
        if not blocks:
            return fallback_ctx

        enc = getattr(getattr(self, "llm", None), "enc", None)

        def _measure(s: str) -> int:
            try:
                return len(enc.encode(s)) if enc else len(s)
            except Exception:
                return len(s)

        cpt = float(getattr(getattr(self, "stage_mgr", None), "_avg_chars_per_tok", 3.5))
        if token_limit and token_limit > 0:
            char_budget = int(max(token_limit * cpt, token_limit))
        else:
            char_budget = MAX_BACKBONE_CHARS

        pinned_set = set(self._pinned_steps.keys())
        ordered = []
        total = 0

        for step, text in blocks:
            if step in pinned_set:
                ordered.append((step, text, True))
                total += _measure(text)
        for step, text in blocks:
            if step in pinned_set:
                continue
            ordered.append((step, text, False))

        selected: List[Tuple[Optional[int], str]] = []
        running = 0
        for step, text, is_pinned in ordered:
            cost = _measure(text)
            if is_pinned:
                selected.append((step, text))
                running += cost
                continue
            if char_budget > 0 and running + cost > char_budget and pinned_set:
                continue
            selected.append((step, text))
            running += cost
            if char_budget > 0 and running >= char_budget:
                break

        # 保持原顺序（按 blocks 的先后）
        order_map: Dict[Optional[int], int] = {}
        for idx, (step, _) in enumerate(blocks):
            if step not in order_map:
                order_map[step] = idx
        selected.sort(key=lambda x: order_map.get(x[0], 0))
        return "\n".join(text for _, text in selected)

    # ---------------- Noise branch helpers ----------------
    def _init_noise_branches(self) -> None:
        """Compute noisy branches over plan_linear for online execution."""
        self._noise_chains = []
        self._noise_chain_by_step = {}
        self._noise_offset_by_step = {}
        self._noise_chain_gt_trace = {}
        self._plan_step_to_exec_step = {}
        if not (getattr(self, "noise_mgr", None) and getattr(self.noise_mgr, "enabled", False)):
            return
        if not getattr(self, "plan_linear", None):
            return

        fake_records = [
            SimpleNamespace(step_no=i, plan_step=step)
            for i, step in enumerate(self.plan_linear)
        ]
        try:
            chains = self.noise_mgr.plan_noise_chains(fake_records) or []
        except Exception:
            chains = []
        self._noise_chains = chains

        for chain in chains:
            start = int(chain.start_step)
            length = int(chain.length)
            for offset in range(length):
                step_idx = start + offset
                self._noise_chain_by_step[step_idx] = chain
                self._noise_offset_by_step[step_idx] = offset

    def _noise_for_step(self, planner_step_idx: Optional[int]):
        """
        Return (chain_spec, offset, is_tail, expose_mode, needs_reflection).
        If the step is not in a noisy chain, returns (None, None, False, None, None).
        """
        if planner_step_idx is None:
            return None, None, False, None, None
        chain = self._noise_chain_by_step.get(planner_step_idx)
        if chain is None:
            return None, None, False, None, None
        offset = int(self._noise_offset_by_step.get(planner_step_idx, 0))
        is_tail = offset == int(chain.length) - 1
        mode = str(getattr(chain, "expose_mode", "") or "").lower()
        needs_reflection = mode != "strip"
        return chain, offset, is_tail, mode, needs_reflection

    def _display_action_for_noise(self, planner_step_idx: Optional[int], action_gt: dict) -> dict:
        chain, _, _, _, _ = self._noise_for_step(planner_step_idx)
        if chain is None or not isinstance(action_gt, dict):
            return action_gt
        name = (action_gt.get("name") or "").strip()
        if name != "Hop":
            return action_gt
        # 链头只做 obs 包裹，不改 action
        offset = int(self._noise_offset_by_step.get(planner_step_idx, 0))
        if offset == 0 and getattr(chain, "head_obs_only", False):
            return action_gt
        rel_noise = getattr(chain, "rel_noise_for_steps", {}).get(planner_step_idx)
        if not rel_noise:
            return action_gt
        noisy = copy.deepcopy(action_gt)
        noisy.setdefault("args", {})["rel"] = rel_noise
        return noisy

    def _display_obs_for_noise(
        self,
        planner_step_idx: Optional[int],
        obs_real: str,
        action_gt: dict,
    ) -> str:
        chain, offset, is_tail, mode, _ = self._noise_for_step(planner_step_idx)
        if chain is None or not getattr(self, "noise_mgr", None):
            return obs_real

        try:
            # 记录 GT 轨迹，供链尾 replay 使用
            self._noise_chain_gt_trace[planner_step_idx] = {
                "action_gt": copy.deepcopy(action_gt),
                "obs_real": obs_real,
            }
        except Exception:
            pass

        plan_step_ctx = None
        steps = getattr(self, "plan_linear", []) or []
        if planner_step_idx is not None and 0 <= planner_step_idx < len(steps):
            plan_step_ctx = steps[planner_step_idx]

        rec = SimpleNamespace(
            step_no=planner_step_idx,
            plan_step=plan_step_ctx,
            action_gt_json=action_gt,
            obs_after=obs_real,
        )

        if offset == 0:
            return self.noise_mgr.rewrite_obs_with_noise_start(rec, chain)
        if offset is not None and offset < int(chain.length) - 1:
            obs_out = self.noise_mgr.rewrite_obs_with_noise_body(rec, chain, offset=offset)
            return self._mask_display_obs(obs_out)
        if mode == "strip":
            obs_out = self.noise_mgr.build_strip_observation(rec, chain)
            return self._mask_display_obs(obs_out)
        obs_out = self.noise_mgr.build_error_observation(rec, chain)
        return self._mask_display_obs(obs_out)

    def _on_noise_chain_tail(
        self,
        planner_step_idx: Optional[int],
        obs_display: str,
        action_gt: dict,
    ) -> Optional[Dict[str, Any]]:
        chain, _, is_tail, mode, needs_reflection = self._noise_for_step(planner_step_idx)
        if chain is None or not is_tail or not getattr(self, "noise_mgr", None):
            return None

        plan_step_ctx = None
        steps = getattr(self, "plan_linear", []) or []
        if planner_step_idx is not None and 0 <= planner_step_idx < len(steps):
            plan_step_ctx = steps[planner_step_idx]

        rec_last = SimpleNamespace(
            step_no=planner_step_idx,
            plan_step=plan_step_ctx,
            action_gt_json=action_gt,
            obs_after=obs_display,
        )

        reflection_text = None
        if mode != "strip" and needs_reflection:
            reflection_text = self.noise_mgr.build_reflection_thought(rec_last, chain)

        expand_action = self.noise_mgr.build_expand_action(chain)
        # 若入口步已被压缩，附带压缩块 ID，便于展示/还原；同时将 plan 下标映射到 exec 步号
        try:
            exec_start: Optional[int] = None
            plan_start = int(getattr(chain, "start_step", planner_step_idx or 0))
            exec_start = self._plan_step_to_exec_step.get(plan_start)

            args_new: Dict[str, Any] = dict(expand_action.get("args") or {})
            if exec_start is not None:
                args_new["step_ids"] = [int(exec_start)]
            else:
                args_new.pop("step_ids", None)

            cid = None
            if exec_start is not None:
                for entry in self._obs_entries:
                    if int(entry.get("step_idx", -1)) == int(exec_start) and entry.get("compressed_id"):
                        cid = entry.get("compressed_id")
                        break
                if cid is None:
                    mapped = self._compressed_map.get(f"c{exec_start}") or {}
                    cid = mapped.get("compressed_id") or (f"c{exec_start}" if mapped else None)
            if cid:
                args_new["compressed_id"] = cid
            expand_action["args"] = args_new
        except Exception:
            pass
        # 真实执行 Expand：解压并 pin 对应步，返回简短观测
        try:
            expand_prompt, *_ = self._handle_expand_action(expand_action, {})
        except Exception:
            expand_prompt = "Expand applied: no-op"
        # 展示层 Expand 思考：保持模糊，不泄露具体关系
        expand_thought = "Thought: Observation doesn’t match expectations; Expand back to the earlier step."
        if mode != "strip" and reflection_text:
            expand_thought = "Thought: Observation doesn’t match expectations; Expand back and continue along an alternative path."
        # 展示用 GT 回放（不改图，只为上下文完整）
        replay_nodes: List[Dict[str, Any]] = []
        # 基于当前展示 prompt 构造逐条累积的 state 快照
        state_snapshot_base = None
        try:
            state_snapshot_base = self.current_prompt()
        except Exception:
            state_snapshot_base = None
        snapshot_acc = state_snapshot_base or ""
        try:
            start_step = int(getattr(chain, "start_step", planner_step_idx or 0))
            length = int(getattr(chain, "length", 0) or 0)
            head_obs_only = bool(getattr(chain, "head_obs_only", False))
            for offset in range(length):
                step_no = start_step + offset
                # 链头仅改 obs 的入口步，不需要回放
                if offset == 0 and head_obs_only:
                    continue
                trace = getattr(self, "_noise_chain_gt_trace", {}).get(step_no)
                if not trace:
                    continue
                act_gt = copy.deepcopy(trace.get("action_gt"))
                obs_real = trace.get("obs_real")
                if act_gt is None or obs_real is None:
                    continue
                try:
                    act_text = json.dumps(act_gt, ensure_ascii=False, separators=(",", ":"))
                except Exception:
                    act_text = str(act_gt)
                # 构造逐条 replay 的 state_snapshot：在累积文本后追加 replay thought/action/obs
                replay_thought = None
                lines = []
                if replay_thought:
                    lines.append(str(replay_thought))
                lines.append(f"Action: {act_text}")
                lines.append(f"Observation: {obs_real}")
                snapshot_now = snapshot_acc
                try:
                    snapshot_now = (snapshot_acc + "\n" + "\n".join(lines)).strip()
                except Exception:
                    snapshot_now = snapshot_acc or ""
                snapshot_acc = snapshot_now
                replay_nodes.append(
                    {
                        "action_json": act_gt,
                        "action_text": act_text,
                        "observation": str(obs_real),
                        "step_no": step_no,
                        "thought": replay_thought,
                        "state_snapshot": snapshot_now,
                    }
                )
        except Exception:
            replay_nodes = []

        return {
            "reflection": reflection_text,
            "expand_action": expand_action,
            "expand_prompt": expand_prompt,
            "expand_thought": expand_thought,
            "replay": replay_nodes,
            "state_snapshot": state_snapshot_base,
        }

    def _apply_expand_display_only(
        self,
        chain_spec: Any,
        expand_action: Optional[dict] = None,
        expand_prompt: Optional[str] = None,
    ) -> None:
        """
        Display-only expand for noisy branches:
        - Pin observations belonging to the noisy chain.
        - Do not mutate graph/sets.
        """
        if chain_spec is None:
            return
        try:
            start_step = int(getattr(chain_spec, "start_step", 0))
            length = int(getattr(chain_spec, "length", 0) or 0)
        except Exception:
            return
        if length <= 0:
            return

        ttl = getattr(self, "expand_ttl", 0)
        current_round = getattr(self, "_step_no", 0)
        for offset in range(length):
            plan_idx = start_step + offset
            exec_step = self._plan_step_to_exec_step.get(plan_idx)
            if exec_step is None:
                continue
            if exec_step not in self._obs_by_step:
                continue
            # 确保展开时解压目标步的 Observation
            try:
                self._decompress_steps(step_ids=[exec_step])
            except Exception:
                pass
            if exec_step not in self._pinned_steps:
                self._pinned_order.append(exec_step)
            self._pinned_steps[exec_step] = current_round if ttl > 0 else None
        self._enforce_expand_limits()

    def _format_candidates(self, nodes, max_show: int = 200) -> str:
        """
        Candidates:
        [402682] relations=[Anatomy-downregulates-Gene, Anatomy-expresses-Gene, ...]
                 features=[name:"UFSP1", node_type:"Gene", ...]

        - relations are fully listed (no truncation)
        - features line shows name and node_type values; other feature keys are listed without values
        """
        lines = ["Candidates:"]
        for n in nodes[-max_show:]:
            try:
                counts = self.gfunc.list_relations_with_counts(n.id) or {}
                items = sorted(counts.items(), key=lambda kv: (kv[1] == 0, kv[0]))
                names = {r for r, _ in items}
                missing = [rel for rel in sorted(n.relations) if rel not in names]
                rel_entries: List[Tuple[str, str]] = []
                for r, c in items:
                    if self._is_uri_key(r):
                        continue
                    rel_entries.append((r, f"{r}({c})"))
                rel_entries.extend(
                    (rel, rel) for rel in missing if not self._is_uri_key(rel)
                )
                rel_show = self._format_relation_display(n.id, rel_entries)
            except AttributeError:
                rel_entries = [
                    (rel, rel) for rel in sorted(n.relations) if not self._is_uri_key(rel)
                ]
                rel_show = self._format_relation_display(n.id, rel_entries)
            node_name = (
                n.name
                or self.gfunc.graph_index.get(n.id, {}).get("features", {}).get("name", "")
                or self.gfunc.get_feature(n.id, "name")
                or ""
            )
            node_type = self._safe_node_type(n.id) or n.node_type or ""
            if isinstance(node_type, (list, tuple)):
                node_type = node_type[0] if node_type else ""
            else:
                node_type = str(node_type)
            lines.append(f"[{n.id}] node_type={node_type} relations=[{rel_show}]")
            pad = " " * (len(str(n.id)) + 2)
            feat_keys = self._feature_keys_from_any(n.features)
            lines.append(self._format_features_line(n.id, node_name, node_type, feat_keys, pad))

        return "\n".join(lines)

    def _shorten_value(self, val: Any, limit: int = 60) -> str:
        if isinstance(val, (dict, list, tuple, set)):
            try:
                s = json.dumps(val, ensure_ascii=False, sort_keys=True)
            except Exception:
                s = str(val)
        else:
            s = "" if val is None else str(val)
        s = s.strip()
        if len(s) <= limit:
            return s
        return s[: limit - 1] + "…"

    def _summarize_set_action(
        self,
        fn: str,
        args: Dict[str, Any],
        *,
        fallback: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        raw_name = fn or ""
        name = raw_name.lower()
        norm = name.replace("_", "")
        if norm == "filter":
            from_set = args.get("from_set")
            attr = args.get("attr")
            op = args.get("op")
            value = self._shorten_value(args.get("value"))
            summary = f"Filter({from_set}, attr={attr}, op={op}, value={value})"
            return summary, attr
        if norm in {"orderby", "sort"}:
            from_set = args.get("from_set")
            attr = args.get("attr")
            direction = (args.get("dir") or "ASC").upper()
            summary = f"OrderBy({from_set}, attr={attr}, dir={direction})"
            return summary, attr
        if norm == "topk":
            from_set = args.get("from_set")
            k_val = args.get("k")
            summary = f"TopK({from_set}, k={k_val})"
            return summary, None
        if norm in {"union", "intersect", "diff"}:
            sets = args.get("sets") or args.get("requires") or []
            sets_str = ", ".join(str(s) for s in sets)
            op_name = norm.capitalize()
            summary = f"{op_name}({sets_str})"
            return summary, None
        if norm in {"nodefeature", "nodefeaturescan"}:
            ids = args.get("ids") or args.get("from_set")
            attr = args.get("attr")
            label = "NodeFeatureScan" if norm == "nodefeaturescan" else "NodeFeature"
            summary = f"{label}(ids={ids}, attr={attr})"
            return summary, attr
        return fallback or raw_name, None

    def _sample_member_lines(
        self,
        members: Iterable[Any],
        *,
        attr_hint: Optional[str] = None,
        limit: int = 3,
    ) -> List[str]:
        samples: List[str] = []
        if not members:
            return samples
        gfunc = getattr(self, "gfunc", None)
        for item in list(members)[:limit]:
            if isinstance(item, dict):
                samples.append(self._format_preview_member(item))
                continue
            nid = str(item)
            try:
                nid_norm = self._normalize_mid(nid)
                if nid_norm and (nid_norm.startswith("m.") or nid_norm.startswith("g.")):
                    self._evidence_touch_node(nid_norm)
            except Exception:
                pass
            name = ""
            node_type = ""
            attr_val = None
            if gfunc is not None:
                info = gfunc.graph_index.get(nid, {}) if hasattr(gfunc, "graph_index") else {}
                feats = info.get("features", {}) if isinstance(info, dict) else {}
                raw_name = feats.get("name") or gfunc.get_feature(nid, "name") if hasattr(gfunc, "get_feature") else None
                if isinstance(raw_name, (list, tuple)):
                    raw_name = raw_name[0] if raw_name else ""
                name = str(raw_name or "")
                node_type = self._safe_node_type(nid)
                if attr_hint:
                    try:
                        attr_val = gfunc.get_feature(nid, attr_hint)
                    except Exception:
                        attr_val = feats.get(attr_hint)
                    if isinstance(attr_val, (list, tuple)):
                        attr_val = attr_val[0] if attr_val else None
            parts = [f"[{nid}]"]
            if node_type:
                parts.append(f"type={node_type}")
            if name:
                parts.append(f'name="{name}"')
            if attr_hint and attr_val not in (None, ""):
                parts.append(f"{attr_hint}={attr_val}")
            samples.append(" ".join(parts))
        return samples

    def _render_set_op_member_details(
        self,
        members: Sequence[Any],
        *,
        header: str = "Members detail:",
    ) -> List[str]:
        gfunc = getattr(self, "gfunc", None)
        if not members or gfunc is None:
            return []

        try:
            max_nodes = int(os.getenv("TOT_SET_OP_DETAIL_MAX_NODES", "100"))
        except Exception:
            max_nodes = 100
        max_nodes = max(0, max_nodes)

        node_ids: List[str] = []
        for item in members:
            if isinstance(item, dict):
                continue
            nid = self._normalize_mid(str(item))
            if nid:
                node_ids.append(nid)

        if not node_ids:
            return []

        total = len(node_ids)
        shown = node_ids if (max_nodes <= 0 or total <= max_nodes) else node_ids[:max_nodes]
        nodes: List[Node] = []
        if hasattr(gfunc, "_get_node_data"):
            for nid in shown:
                try:
                    data = gfunc._get_node_data(nid) or {}
                except Exception:
                    data = {}
                feats = (data.get("features") or {}) if isinstance(data, dict) else {}
                nbrs = (data.get("neighbors") or {}) if isinstance(data, dict) else {}
                name = self._normalize_label_value(
                    (feats.get("name") if isinstance(feats, dict) else "")
                    or (feats.get("type.object.name") if isinstance(feats, dict) else "")
                    or (feats.get("fb:type.object.name") if isinstance(feats, dict) else "")
                )
                node_type = ""
                if isinstance(feats, dict):
                    nt = feats.get("node_type")
                    if isinstance(nt, (list, tuple)):
                        nt = nt[0] if nt else ""
                    if nt:
                        node_type = str(nt)
                if not node_type:
                    try:
                        node_type = self._safe_node_type(nid)
                    except Exception:
                        node_type = ""
                rels = list(nbrs.keys()) if isinstance(nbrs, dict) else []
                feat_keys = list(feats.keys()) if isinstance(feats, dict) else []
                nodes.append(
                    Node(
                        id=nid,
                        name=name,
                        node_type=node_type,
                        relations=rels,
                        features=feat_keys,
                    )
                )
        else:
            nodes = [Node(id=nid) for nid in shown]

        if not nodes:
            return []

        block = self._format_candidates(nodes, max_show=len(nodes))
        lines = block.splitlines()
        if lines:
            lines[0] = header
        if max_nodes > 0 and total > max_nodes:
            lines.append(f"... (+{total - max_nodes} more not shown)")
        return lines

    def _next_stage_target(self) -> Optional[str]:
        if not getattr(self, "show_plan_hints", True):
            return None
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False):
            return None
        try:
            nxt = det.current_step()
        except Exception:
            nxt = None
        if nxt:
            return nxt.get("produces")
        return None

    def _stage_progress_line(self, st: dict) -> str:
        if not getattr(self, "show_plan_hints", True):
            return ""
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False):
            return ""
        total = getattr(det, "step_count", 0)
        idx = getattr(det, "idx", -1)
        done = max(idx + 1, 0)
        if total <= 0:
            return ""
        done = min(done, total)
        try:
            nxt = det.current_step()
        except Exception:
            nxt = None
        if nxt:
            kind = str(nxt.get("kind") or "").replace("_", " ").title()
            produces_internal = nxt.get("produces")
            produces = produces_internal or "?"
            if self.set_id_remap and produces_internal:
                disp = self._to_display_set_id(st, str(produces_internal))
                produces = disp if disp not in {"<unassigned>", "?"} else "<new set>"
            uid = nxt.get("uid")
            suffix = f"{kind} -> {produces}"
            if uid is not None:
                suffix += f" (uid={uid})"
            return f"Stage progress: {done}/{total} | expecting {suffix}"
        return f"Stage progress: {total}/{total} | plan complete — call Finish"

    def _render_set_registry(
        self,
        st: dict,
        highlight: Optional[str] = None,
        *,
        header: str = "Set Registry (ID := creator | size):",
        compact: bool = False,
    ) -> List[str]:
        sets_meta = st.get("sets_meta") or {}
        if not sets_meta:
            return []
        target = self._next_stage_target()
        lines = [header]

        def _is_hidden_set(sid: Any) -> bool:
            return bool(isinstance(sid, str) and sid.endswith("_helper"))

        def _is_nonset_meta(meta: dict) -> bool:
            actual = meta.get("actual") or {}
            op = str(meta.get("op") or actual.get("kind") or "").lower()
            return op in {"node_feature", "node_feature_scan", "nodefeature", "nodefeaturescan"}

        def _is_displayable_set(sid: Any, meta: Any) -> bool:
            if not isinstance(meta, dict):
                return False
            if _is_hidden_set(sid):
                return False
            if _is_nonset_meta(meta):
                return False
            return True

        def _display_set_id(sid: str) -> str:
            if not self.set_id_remap:
                return sid
            disp = self._to_display_set_id(st, sid)
            return disp if disp not in {"<unassigned>", "?"} else "<new set>"

        # Focused view: only show the highlighted set (typically the one produced by the last action).
        if highlight and highlight in sets_meta:
            meta = sets_meta.get(highlight)
            if not _is_displayable_set(highlight, meta):
                return []
            if self.set_id_remap:
                self._ensure_display_set_id(st, str(highlight))
            items: List[Tuple[str, dict]] = [(str(highlight), meta)]  # type: ignore[list-item]
        else:
            items = [(str(sid), meta) for sid, meta in sets_meta.items() if _is_displayable_set(sid, meta)]
            # Ensure stable order for display: creation order for allocation; then numeric display-id order for printing.
            items.sort(key=lambda x: int((x[1] or {}).get("created_at") or (x[1] or {}).get("updated_at") or 0))
            if self.set_id_remap:
                for sid, _meta in items:
                    self._ensure_display_set_id(st, sid)
                # Re-sort by assigned display-id index (S0, S1, ...).
                def _disp_idx(sid: str) -> int:
                    disp = self._to_display_set_id(st, sid)
                    if isinstance(disp, str) and disp.startswith("S") and disp[1:].isdigit():
                        return int(disp[1:])
                    return 10**9

                items.sort(key=lambda x: _disp_idx(x[0]))

        for internal_id, meta in items:
            size = meta.get("size")
            creator = self._format_set_creator_for_display(st, meta)
            size_text = f"size={size}" if size is not None else "size=?"
            tags: List[str] = []
            if not compact:
                if highlight and internal_id == str(highlight):
                    tags.append("latest")
                if target and internal_id == str(target):
                    tags.append("stage-target")
            tag_str = f" [{' '.join(tags)}]" if tags else ""
            disp_id = _display_set_id(internal_id)
            preview = ""
            if not compact:
                members = meta.get("members")
                if not members:
                    members = (meta.get("actual") or {}).get("members")
                preview, remaining = self._preview_members(
                    members or [],
                    self.SET_PREVIEW_LIMIT,
                    record_evidence=not bool(compact),
                )
                if preview and remaining > 0:
                    preview = f"{preview} …(+{remaining})"
                elif not preview:
                    preview = meta.get("preview")
            lines.append(f"{disp_id} := {creator} | {size_text}{tag_str}")
            if preview and not compact:
                lines.append(f"  {preview}")
        return lines

    def _compose_observation(
        self,
        st: dict,
        *,
        fallback_lines: Optional[List[str]] = None,
    ) -> str:
        lines: List[str] = []
        stage_line = self._stage_progress_line(st)
        if stage_line:
            lines.append(stage_line)
        sets_meta = st.get("sets_meta") or {}
        last_set_id = st.get("last_set_id")
        if last_set_id and last_set_id in sets_meta:
            meta = sets_meta.get(last_set_id) or {}
            actual = meta.get("actual") or {}
            op = str(meta.get("op") or actual.get("kind") or "").lower()
            # Only show set-producing results here; NodeFeature is displayed in raw_obs already.
            if op not in {"node_feature", "node_feature_scan", "nodefeature", "nodefeaturescan"}:
                summary = self._format_set_creator_for_display(st, meta)
                disp_last = self._to_display_set_id(st, str(last_set_id)) if self.set_id_remap else str(last_set_id)
                size = meta.get("size")
                size_text = f"size={size}" if size is not None else "size=?"
                lines.append("")
                lines.append("Last action result:")
                lines.append(f"{disp_last} := {summary} | {size_text}")
                samples = meta.get("samples") or []
                if samples:
                    lines.append("Samples:")
                    for idx, sample in enumerate(samples[:3], 1):
                        lines.append(f"  {idx}. {sample}")
                meta_status = st.get("__last_meta_status__") or {}
                if meta_status.get("set") == last_set_id:
                    if meta_status.get("ok") is False:
                        reason = meta_status.get("reason") or "mismatch"
                        lines.append(f"Plan alignment: FAILED ({reason})")
                    elif meta_status.get("ok"):
                        lines.append("Plan alignment: OK")
        # If tail-all registry is enabled, keep per-step Observation focused on the produced set only.
        # Otherwise, preserve legacy behavior: show all sets when highlight is absent.
        if sets_meta and (last_set_id or not getattr(self, "set_registry_all_in_prompt", False)):
            registry_lines = self._render_set_registry(st, highlight=last_set_id)
            if registry_lines:
                lines.append("")
                lines.extend(registry_lines)
        if fallback_lines:
            if lines:
                lines.append("")
            lines.extend(fallback_lines)
        text = "\n".join(lines).strip()
        return text or "\n".join(fallback_lines or [])

    def _wrap_observation(self, st: dict, raw_text: str) -> str:
        lines = raw_text.splitlines() if raw_text else []
        return self._compose_observation(st, fallback_lines=lines)

    def _extract_prev_action_name(self, text: str, start: int) -> Optional[str]:
        idx = text.rfind("Action:", 0, start)
        if idx == -1:
            return None
        end = text.find("\n", idx)
        if end == -1:
            end = len(text)
        line = text[idx:end]
        m = re.search(r'"name"\s*:\s*"([^"]+)"', line)
        return m.group(1) if m else None

    def _rewrite_observations(self, text: str) -> str:
        """
        用结构化 obs_entries 重写 Observation 块，保持顺序一致。
        支持 compressed 标记，便于后续可逆压缩/展开。
        """
        if not self._obs_entries:
            return text

        marker = "\nContext information:"
        cut = text.find(marker)
        head, tail = (text[:cut], text[cut:]) if cut != -1 else ("", text)

        matches = list(_OBS_BLOCK_PATTERN.finditer(tail))
        if not matches:
            return text
        parts: List[str] = []
        last_end = 0
        ctx_idx = 0
        for match in matches:
            parts.append(tail[last_end : match.start()])
            if ctx_idx >= len(self._obs_entries):
                parts.append(match.group(1))
                last_end = match.end()
                continue
            entry = self._obs_entries[ctx_idx]
            obs_text = entry.get("text") or ""
            compressed = bool(entry.get("compressed"))
            cid = entry.get("compressed_id")
            if compressed and cid:
                body = f"[Observation compressed id={cid}]"
            else:
                body = obs_text
            prefix = "\n" if match.group(1).startswith("\n") else ""
            replacement = f"{prefix}Observation: {body}"
            parts.append(replacement)
            last_end = match.end()
            ctx_idx += 1
        parts.append(tail[last_end:])
        tail_new = "".join(parts)
        return head + tail_new

    def _compress_obs_entries(self, window: int) -> None:
        """
        将超出窗口的旧 Observation 标记为压缩，并存储原文。
        使用执行顺序（obs_entries 顺序）判定“旧”。
        """
        if window <= 0:
            return
        total = len(self._obs_entries)
        if total <= window:
            return
        pinned_steps = set(getattr(self, "_pinned_steps", {}).keys())
        keep_from = total - window
        for idx, entry in enumerate(self._obs_entries):
            if idx >= keep_from:
                continue
            if entry.get("compressed"):
                continue
            step_idx = int(entry.get("step_idx", -1))
            if step_idx in pinned_steps:
                continue
            raw = entry.get("text") or ""
            cid = entry.get("compressed_id") or f"c{entry.get('step_idx')}"
            entry["raw"] = raw
            entry["compressed"] = True
            entry["compressed_id"] = cid
            entry["text"] = f"[Observation compressed id={cid}]"
            try:
                self._compressed_map[cid] = entry
            except Exception:
                pass

    def _decompress_steps(self, step_ids: Optional[List[int]] = None, compressed_ids: Optional[List[str]] = None) -> None:
        """
        按 step_ids 或 compressed_id 恢复对应条目的原文（若已压缩）。
        """
        step_ids = step_ids or []
        compressed_ids = compressed_ids or []
        if not step_ids and not compressed_ids:
            return
        restore_steps = {int(s) for s in step_ids if s is not None}
        restore_cids = {str(c) for c in compressed_ids if c is not None}
        for entry in self._obs_entries:
            cid = entry.get("compressed_id")
            step_idx = int(entry.get("step_idx", -1))
            if step_idx not in restore_steps and cid not in restore_cids:
                continue
            if not entry.get("compressed"):
                continue
            raw = entry.get("raw")
            if raw is None:
                continue
            entry["text"] = raw
            entry["compressed"] = False
            entry["compressed_id"] = None
            try:
                if cid:
                    self._compressed_map.pop(cid, None)
            except Exception:
                pass

    def _mask_display_obs(self, obs_text: str) -> str:
        """
        展示层：将 Observation 中的 relation/ID 伪装成噪声/同义词版本。
        """
        if not obs_text:
            return obs_text
        masked = obs_text
        # relation 映射：用同义词表替换出现的 GT rel
        try:
            syns = getattr(self.noise_mgr, "_rel_synonyms", {}) if getattr(self, "noise_mgr", None) else {}
            if syns:
                for gt_rel, alts in syns.items():
                    alt = alts[0] if alts else None
                    if not alt or alt == gt_rel:
                        continue
                    if gt_rel in masked:
                        masked = masked.replace(gt_rel, alt)
        except Exception:
            pass
        # 节点 ID 伪装：展示层替换 m.xxxx
        try:
            def _mask_id(match):
                rid = match.group(0)
                if rid in self._id_display_map:
                    return self._id_display_map[rid]
                pseudo = self._pseudo_id(rid)
                self._id_display_map[rid] = pseudo
                return pseudo
            masked = re.sub(r"m\\.[0-9A-Za-z_\\-]+", _mask_id, masked, flags=re.IGNORECASE)
        except Exception:
            pass
        return masked

    def _pseudo_id(self, rid: str) -> str:
        """
        简单的展示层伪装：保持长度，改动数字字符。
        """
        base = list(rid)
        for i, ch in enumerate(base):
            if ch.isdigit():
                base[i] = str((int(ch) + 3) % 10)
        return "".join(base)

    def _compress_observation_block(self, block: str) -> str:
        lines = block.splitlines()
        if not lines:
            return block
        header = lines[0].strip()
        remainder = lines[1:]
        summary_lines: List[str] = []
        info_lines: List[str] = []
        # Keep up to 2 high-level info lines before candidates
        for line in remainder:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("Candidates"):
                break
            if stripped.startswith("Observation"):
                continue
            if stripped.startswith("Set Registry") or stripped.startswith("Last action result"):
                continue
            info_lines.append(stripped)
            if len(info_lines) >= 2:
                break
        if info_lines:
            summary_lines.extend(info_lines)
        pending: Optional[Dict[str, str]] = None
        candidates_started = False
        for line in remainder:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("Candidates"):
                candidates_started = True
                summary_lines.append("Candidates (compressed):")
                continue
            if not candidates_started:
                continue
            if stripped.startswith("[") and "]" in stripped:
                node_id = stripped[1:stripped.index("]")]
                node_type = ""
                m = re.search(r"node_type=([^\s]+)", stripped)
                if m:
                    node_type = m.group(1)
                pending = {"id": node_id.strip(), "node_type": node_type}
                continue
            if "features=[" in stripped and pending:
                name = ""
                m_name = re.search(r'name:"([^"]+)"', stripped)
                if m_name:
                    name = m_name.group(1)
                node_type = pending.get("node_type") or ""
                m_type2 = re.search(r'node_type:"([^"]+)"', stripped)
                if m_type2:
                    node_type = m_type2.group(1)
                summary = f"[{pending['id']}]"
                if node_type:
                    summary += f" type={node_type}"
                if name:
                    summary += f' name="{name}"'
                summary_lines.append(summary)
                pending = None
        if len(summary_lines) == 0:
            return block
        new_header = "Observation (compressed):"
        return "\n".join([new_header] + summary_lines)
    def _log(self, phase: str, content: str):
        """Append a formatted line to debug log."""
        self.debug_log.append(f"{phase.capitalize()}: {content}")

    def _log_checkpoint(self, label: str, phase: str, **extra: object) -> None:
        payload = {"checkpoint": label, "phase": phase}
        for key, value in extra.items():
            payload[key] = value
        logger.debug("AGENT/CHECKPOINT", extra=payload)

    def _stage_of(self, node):
        """找到包含 *node* 的 StageInfo。若未找到则抛 RuntimeError。"""
        for st in reversed(self.stage_mgr.stack):
            if node in st.branch_budget:
                return st
        raise RuntimeError("node not found in any stage")

    def _swap_branch(self, stage, old, new, *, refresh_backbone: bool = True):
        """Atomically switch active_branches & branch_budget from old to new."""
        self._log("branch", f"Branch plan picked ← {getattr(new,'last_action',None)}")
        self._log(
            "branch",
            f"swap {id(old)} → {id(new)} (ven? {old is stage.ventry_node})",
        )

        # --- 双表不可分离断言 ---
        if old not in stage.branch_budget:
            raise RuntimeError("old branch missing from branch_budget")
        if old not in stage.active_branches:
            raise RuntimeError("old branch missing from active_branches")

        if old is stage.ventry_node:
            stage.active_branches.append(new)

            bud = stage.branch_budget[old]
            # ventry -> child: 直接继承剩余预算；若已耗尽则标记 EXHAUSTED
            stage.branch_budget[new] = bud if bud > 0 else StageManager.EXHAUSTED

            stage.branch_budget[old] = StageManager.EXHAUSTED
            stage.branch_idx = len(stage.active_branches) - 1
        else:
            # locate old's *current* index to avoid stale branch_idx
            try:
                idx = stage.active_branches.index(old)
            except ValueError:
                raise RuntimeError("old branch missing from active_branches")

            stage.branch_idx = idx  # keep them in-sync
            remaining = stage.branch_budget.pop(old)
            stage.active_branches[idx] = new

            # 纵向 reflection: 仅在仍有剩余预算时才覆盖
            if remaining > 0:
                stage.branch_budget[new] = remaining
            # 若 remaining <= 0, 保留 new 的原预算（若不存在则设为默认值）
            stage.branch_budget.setdefault(new, self.stage_budget)

        # 主链切换完，追加并裁剪 dynamic_log
        cur_node = stage.active_branches[stage.branch_idx]
        sm = getattr(self, "stage_mgr", None)
        lim = getattr(sm, "_ctx_limit", MAX_BACKBONE_CHARS)
        # 仅追加本阶段的增量，优先剥掉（static_backbone + dynamic_log）
        sp = cur_node.scratchpad or ""
        prefix_now = (stage.static_backbone or "") + (stage.dynamic_log or "")
        if sp.startswith(prefix_now):
            tail = sp[len(prefix_now):]
        elif stage.static_backbone and sp.startswith(stage.static_backbone):
            tail = sp[len(stage.static_backbone):]  # 次优退化
        else:
            tail = getattr(cur_node, "delta", sp)
        if tail:
            stage.dynamic_log = sm._cat_unique(stage.dynamic_log, tail, limit=lim)

        # 只在“继承了正预算”时才做断言
        if stage.branch_budget[new] > 0:
            assert stage.branch_budget[new] > 0, "new branch inherits non-positive budget"

        # === 追加链路 / 预算快照到 debug_log ===
        snap = []
        for i, br in enumerate(stage.active_branches):
            mark = "★" if i == stage.branch_idx else " "
            bud = stage.branch_budget.get(br, "NA")
            snap.append(f"{mark}{i}:id={id(br)} bud={bud}")
        self._log("branch", "idx/budget snapshot => " + " | ".join(snap))

        # Refresh backbone after branch swap so StageDetector can trigger.
        # NOTE: In main stepping loop, we may delay this refresh until after
        #       budget accounting (tick) to avoid charging the next stage.
        if refresh_backbone and getattr(self, "stage_mgr", None):
            self.stage_mgr._refresh_backbone(stage)
            if hasattr(self, "executed_thoughts"):
                stage.executed_thoughts = set(self.executed_thoughts)

    # ---------------- Prompt构造 ----------------
    def _build_fixed_head(self, phase: str) -> str:
        """返回缓存的固定头部（system/examples/definition/question），末尾保留合同占位符。"""
        cached = self._fixed_head_cache.get(phase)
        if isinstance(cached, str) and cached:
            return cached

        sentinel = "<<__CTX__>>"
        msgs = self.agent_prompt.format_prompt(
            system_prompt=getattr(self, "system_prompt", "GraphAgent"),
            examples=self.examples,
            question=self.question,
            graph_definition=self.graph_def,
            instruction_block=self.prompt_instruction_block,
            scratchpad=sentinel,
        ).to_messages()
        joined = "\n\n".join(str(m.content) for m in msgs) if msgs else ""
        head, _, _ = joined.partition(sentinel)

        head = _prepend_question(head, self.question)

        ph = getattr(self, "phase_tail_placeholder", "{{PHASE_TAIL}}")
        if ph not in head:
            if head:
                suffix = "\n" if head.endswith("\n") else "\n\n"
                head = head + suffix + ph
            else:
                head = ph

        # Optional: inject a fixed anchor-pool block (non-compressible).
        anchor_block = getattr(self, "_anchor_pool_prompt_block", "")
        if (
            getattr(self, "anchor_pool_in_prompt", False)
            and isinstance(anchor_block, str)
            and anchor_block.strip()
        ):
            anchor_text = anchor_block.strip("\n")
            head = head.replace(ph, anchor_text + "\n\n" + ph, 1)
        self._fixed_head_cache[phase] = head
        return head

    def _render_prompt(
        self,
        backbone_log: str,
        delta_chain: str,
        phase: str = "",
        st: Optional[Dict[str, Any]] = None,
    ) -> str:
        """组装固定头部（占位符之前）+ 各类提示 + 动态链路。"""
        phase = phase or ""
        base_ctx = (backbone_log or "") + (delta_chain or "")
        fixed_head = self._build_fixed_head(phase)
        ph = getattr(self, "phase_tail_placeholder", "{{PHASE_TAIL}}")
        head_prefix, _, _ = fixed_head.partition(ph)

        # ---------- Suggested-Path ----------
        if self.best_path_hint:
            pr = self.best_path_hint
            if hasattr(pr, "pairs") and getattr(pr, "pairs"):
                path_str = " ➜ ".join([s for s, _ in pr.pairs] + [pr.pairs[-1][1]])
            else:
                triples = getattr(pr, "triples", pr)
                path_str = " | ".join(f"({s},{r},{t})" for s, r, t in triples)
            hint_block = f"Suggested-Path (planner vote):\n{path_str}\n\n"
        else:
            hint_block = ""

        # ---------- Entity-Mapping ----------
        if self.entity_hint:
            ent_lines = [f"{k} → {v}" for k, v in self.entity_hint.items()]
            ent_block = "Entity-Mapping (resolver):\n" + ", ".join(ent_lines) + "\n\n"
        else:
            ent_block = ""

        stage_block = ""
        if (
            getattr(self, "show_plan_hints", True)
            and self.detector
            and self.detector.enabled
        ):
            stage_block = self.detector.hint(st) or ""

        # --- 在 stage_block 之后插入可选分支 Hint ---
        hop_hint_block = ""
        if st and st.get("next_hop_hint") and phase == "thought":
            h = st["next_hop_hint"]
            rel = str(h.get("rel", ""))
            reverse = bool(h.get("reverse", False))
            action_hint = "ReverseHop" if reverse else "ForwardHop"
            hop_hint_block = f"NextHop-Hint: use {action_hint} via {rel}"
            k = h.get("k")
            if k not in (None, 1):
                hop_hint_block += f" (k={k})"
            hop_hint_block += "\n\n"

        # --- \u6539\u52d8 2\uff1a\u8c03\u6574\u987a\u5e8f\u5e76\u79fb\u9664 ev_header ---
        # System \u884c\u7531 _prompt() \u8ffd\u52a0\uff1b\u6b64\u5904\u76f4\u63a5\u4ece Question \u5f00\u59cb
        body = (
            head_prefix
            + hint_block
            + ent_block
            + stage_block
            + hop_hint_block
            + (base_ctx or "")
        )
        return body

    def _prompt(
        self, scratch: str, phase: str, st=None, *, append_sys_hint: bool = True
    ) -> str:
        # 由 StageManager 产出主体，不注入 System 行
        temp_node = SearchNode(st or {}, scratch, 0, None, backbone_log="")
        text = self.stage_mgr.build_prompt(phase, branch_point=temp_node)

        if getattr(self, "strip_deprecated_phase_blocks", True):
            text = self._strip_phase_contract_blocks(text)

        original_text = text

        registry_tail = ""
        if (
            st
            and getattr(self, "set_registry_all_in_prompt", False)
            and phase in {"action", "reflection", "reflection_action", "reflection_thought"}
        ):
            try:
                reg_lines = self._render_set_registry(
                    st,
                    highlight=None,
                    header="Set Registry (ALL) (ID := creator | size):",
                    compact=True,
                )
                if reg_lines:
                    registry_tail = "\n".join(reg_lines)
            except Exception:
                registry_tail = ""

        tail = self._compose_phase_tail(phase)
        ph = getattr(self, "phase_tail_placeholder", "{{PHASE_TAIL}}")
        if ph in text:
            combined = "\n\n".join([p for p in [registry_tail, tail] if p])
            text = text.replace(ph, combined)
        else:
            extra = "\n\n".join([p for p in [registry_tail, tail] if p])
            if extra:
                text = text.rstrip() + "\n\n" + extra

        try:
            self._log(
                "prompt",
                f"phase_tail injected: phase={phase} done={self._plan_is_complete()} "
                f"ph_found={ph in original_text} tail_len={len(tail)}",
            )
        except Exception:
            pass

        return text

    # ---------------- 统一获取上下文上限 ----------------
    def _max_ctx_len(self) -> int:
        """Return max token length for current LLM."""

        # ① HuggingFace 本地模型 ── 有 .model.config
        if hasattr(self.llm, "model"):
            cfg = getattr(self.llm.model, "config", None)
            if cfg is not None:
                # config 可能是 dataclass 或字典，两种都兼容
                if isinstance(cfg, dict):
                    return cfg.get("max_position_embeddings", 4096)
                return getattr(cfg, "max_position_embeddings", 4096)

            # ⭐ ② 极端情况：cfg 为 None，但 wrapper 本身定义了 max_len
            if hasattr(self.llm, "max_len"):
                return self.llm.max_len

            # ③ 再不行给一个安全默认值
            return 16_384

        # ④ OpenAIWrapper 走这里：优先使用 wrapper 设置的 self.max_len
        if hasattr(self.llm, "max_len"):
            return self.llm.max_len

        # ⑤ 兜底查表（极小概率走到这里）
        tbl = {
            "gpt-3.5-turbo": 16_384,
            "gpt-4o": 128_000,
            "gpt-4o-mini": 128_000,
            "gpt-4-turbo": 128_000,
            "gpt-4": 32_000,
        }
        return tbl.get(getattr(self.llm, "model", None), 16_384)

    def _dump_oversize_prompt(self, prompt: str, phase: str):
        """把过长 prompt 落到文件，文件名含 qid/phase/时间戳。"""
        qid = getattr(self, "_qid", "unknown")
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S_%f")[:21]
        log_dir = getattr(self, "_log_dir", ".")
        os.makedirs(log_dir, exist_ok=True)
        fname = f"{qid}_oversize_{phase}_{ts}.txt"
        path = os.path.join(log_dir, fname)
        with open(path, "w", encoding="utf-8") as fp:
            fp.write(prompt)
        self._log("oversize", f"prompt saved to {path}")

    def _oracle_step_and_index(self) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False) or not hasattr(det, "current_step"):
            return None, None
        try:
            step = det.current_step()
        except Exception:
            return None, None
        if not isinstance(step, dict):
            return None, None
        uid = step.get("uid")
        idx = None
        try:
            for i, st in enumerate(getattr(det, "steps", []) or []):
                if isinstance(st, dict) and st.get("uid") == uid:
                    idx = i
                    break
        except Exception:
            idx = None
        return step, idx

    def _display_set_id_for_llm(self, st: dict, internal_id: Any) -> Any:
        """Map internal set IDs to LLM-facing display IDs when set-id remap is enabled."""
        if internal_id is None:
            return internal_id
        if not getattr(self, "set_id_remap", False):
            return internal_id
        try:
            disp = self._to_display_set_id(st, str(internal_id))
        except Exception:
            disp = None
        if disp and disp not in {"<unassigned>", "<helper>", "?"}:
            return disp
        # Fall back to the original identifier if mapping isn't available.
        return internal_id

    def _resolve_set_id_for_meta_lookup(self, st: dict, set_id: Any) -> Optional[str]:
        """Best-effort resolve a set identifier to the internal ID used in state['sets_meta']."""
        if set_id is None:
            return None
        sid = str(set_id)
        sets_meta = st.get("sets_meta") or {}
        if sid in sets_meta:
            return sid
        if getattr(self, "set_id_remap", False):
            try:
                internal = self._to_internal_set_id(st, sid)
            except Exception:
                internal = None
            if internal and internal in sets_meta:
                return str(internal)
        return sid

    def _oracle_expected_action_from_step(self, step: Dict[str, Any], st: dict) -> Optional[Dict[str, Any]]:
        kind = str(step.get("kind") or "").strip().lower()
        if not kind:
            return None

        sets_meta = st.get("sets_meta") or {}

        if kind == "retrieve":
            rid = (step.get("retrieve") or {}).get("anchor_id")
            if not rid:
                return None
            return {"name": "RetrieveNode", "args": {"keyword": str(rid)}}

        if kind == "hop":
            hop = step.get("hop") or {}
            bind_from = hop.get("bind_from") or (step.get("requires") or [None])[-1]
            if not bind_from:
                return None
            bind_from_internal = self._resolve_set_id_for_meta_lookup(st, bind_from)
            if not bind_from_internal:
                return None
            members = self._members_of_set(sets_meta, str(bind_from_internal))
            allow_multi = bool(st.get("allow_multi_src", False))
            src_raw = self._first_ids(members, limit=(8 if allow_multi else 1))
            src = [self._normalize_mid(x) for x in src_raw if x]
            if not src:
                return None
            rel = str(hop.get("rel") or "").strip()
            k = int(hop.get("k") or 1)
            reverse = bool(hop.get("reverse", False))
            name = "ReverseHop" if reverse else "ForwardHop"
            return {"name": name, "args": {"src": src, "rel": rel, "k": k}}

        if kind == "filter":
            flt = step.get("filter") or {}
            from_set = flt.get("from_set") or (step.get("requires") or [None])[-1]
            if not from_set:
                return None
            return {
                "name": "Filter",
                "args": {
                    "from_set": self._display_set_id_for_llm(st, from_set),
                    "attr": flt.get("attr"),
                    "op": flt.get("op") or "==",
                    "value": flt.get("value"),
                },
            }

        if kind in {"sort", "orderby"}:
            sor = step.get("sort") or step.get("orderby") or {}
            from_set = sor.get("from_set") or (step.get("requires") or [None])[-1]
            if not from_set:
                return None
            direction = (sor.get("dir") or "ASC").upper()
            return {
                "name": "OrderBy",
                "args": {
                    "from_set": self._display_set_id_for_llm(st, from_set),
                    "attr": sor.get("attr"),
                    "dir": direction,
                },
            }

        if kind == "topk":
            tk = step.get("topk") or {}
            from_set = tk.get("from_set") or (step.get("requires") or [None])[-1]
            if not from_set:
                return None
            k_val = tk.get("k", 1)
            try:
                k_val = int(k_val)
            except Exception:
                k_val = 1
            return {
                "name": "TopK",
                "args": {"from_set": self._display_set_id_for_llm(st, from_set), "k": k_val},
            }

        if kind in {"union", "intersect", "diff"}:
            spec = step.get(kind) or {}
            sets = spec.get("sets") or step.get("requires") or []
            if not isinstance(sets, (list, tuple)):
                sets = [sets]
            disp_sets = [self._display_set_id_for_llm(st, s) for s in sets if s]
            name_map = {"union": "Union", "intersect": "Intersect", "diff": "Diff"}
            return {"name": name_map[kind], "args": {"sets": disp_sets}}

        if kind in {"node_feature", "node_feature_scan"}:
            # Planner doesn't always specify attr; default to name (most CWQ answers are entity names).
            reqs = step.get("requires") or []
            from_set = (reqs or [None])[-1]
            if not from_set:
                return None
            from_set_internal = self._resolve_set_id_for_meta_lookup(st, from_set)
            if not from_set_internal:
                return None
            members = self._members_of_set(sets_meta, str(from_set_internal))
            ids_raw = self._first_ids(members, limit=8)
            ids = [self._normalize_mid(x) for x in ids_raw if x]
            if not ids:
                return None
            return {"name": "NodeFeature", "args": {"ids": ids, "attr": "name"}}

        return None

    def _oracle_expand_suggestion_for_step(self, step: Dict[str, Any], st: Optional[dict] = None) -> Optional[Dict[str, Any]]:
        """
        Suggest which exec-step observations should be expanded (decompressed) to follow the oracle step,
        based on which required sets were produced by earlier plan steps and are currently compressed.
        """
        # Gather referenced set IDs (internal IDs as they appear in the oracle step dict).
        referenced: List[Any] = []
        try:
            referenced.extend(list(step.get("requires") or []))
        except Exception:
            pass
        kind = str(step.get("kind") or "").strip().lower()
        if kind == "hop":
            hop = step.get("hop") or {}
            bf = hop.get("bind_from")
            if bf:
                referenced.append(bf)
        elif kind == "filter":
            flt = step.get("filter") or {}
            fs = flt.get("from_set")
            if fs:
                referenced.append(fs)
        elif kind in {"sort", "orderby"}:
            sor = step.get("sort") or step.get("orderby") or {}
            fs = sor.get("from_set")
            if fs:
                referenced.append(fs)
        elif kind == "topk":
            tk = step.get("topk") or {}
            fs = tk.get("from_set")
            if fs:
                referenced.append(fs)
        elif kind in {"union", "intersect", "diff"}:
            spec = step.get(kind) or {}
            ss = spec.get("sets")
            if ss:
                referenced.extend(ss if isinstance(ss, (list, tuple)) else [ss])

        referenced_norm: List[str] = []
        for x in referenced:
            if x is None:
                continue
            sid = str(x)
            if st is not None and getattr(self, "set_id_remap", False):
                try:
                    internal = self._to_internal_set_id(st, sid)
                except Exception:
                    internal = None
                if internal:
                    sid = str(internal)
            referenced_norm.append(sid)
        referenced_norm = sorted(set(referenced_norm))
        if not referenced_norm:
            return None

        produces_to_plan_idx: Dict[str, int] = {}
        try:
            for i, st in enumerate(getattr(self, "plan_linear", []) or []):
                if isinstance(st, dict) and st.get("produces") is not None:
                    produces_to_plan_idx[str(st.get("produces"))] = i
        except Exception:
            produces_to_plan_idx = {}

        step_ids: List[int] = []
        compressed_ids: List[str] = []
        for set_id in referenced_norm:
            plan_idx = produces_to_plan_idx.get(set_id)
            if plan_idx is None:
                continue
            exec_step = getattr(self, "_plan_step_to_exec_step", {}).get(plan_idx)
            if exec_step is None:
                continue
            entry = None
            for e in getattr(self, "_obs_entries", []) or []:
                try:
                    if int(e.get("step_idx", -1)) == int(exec_step):
                        entry = e
                        break
                except Exception:
                    continue
            if not entry:
                continue
            if not (entry.get("compressed") or entry.get("compressed_id")):
                continue
            step_ids.append(int(exec_step))
            cid = entry.get("compressed_id")
            if cid:
                compressed_ids.append(str(cid))

        if not step_ids:
            return None
        out: Dict[str, Any] = {"step_ids": sorted(set(step_ids))}
        if compressed_ids:
            out["compressed_ids"] = sorted(set(compressed_ids))
        return out

    def _build_llm_trace_meta_for_action(self, *, phase: str, state: dict, stage_before: Any) -> Dict[str, Any]:
        meta: Dict[str, Any] = {}
        if stage_before is not None and hasattr(stage_before, "timeline_idx"):
            try:
                meta["stage_timeline_idx"] = int(getattr(stage_before, "timeline_idx"))
            except Exception:
                pass

        step, idx = self._oracle_step_and_index()
        if not step:
            return meta

        # Keep a compact view of the oracle step (avoid dumping large transient fields).
        oracle_step_view: Dict[str, Any] = {
            "uid": step.get("uid"),
            "kind": step.get("kind"),
            "produces": step.get("produces"),
            "requires": list(step.get("requires") or []),
        }
        for k in ("retrieve", "hop", "filter", "sort", "topk", "union", "intersect", "diff"):
            if k in step:
                oracle_step_view[k] = step.get(k)
        meta["oracle_step"] = oracle_step_view
        meta["oracle_step_uid"] = step.get("uid")
        if idx is not None:
            meta["oracle_step_index"] = idx

        expected = self._oracle_expected_action_from_step(step, state)
        if expected:
            meta["oracle_expected_action"] = expected
            try:
                meta["oracle_expected_action_text"] = json.dumps(
                    expected, ensure_ascii=False, separators=(",", ":")
                )
            except Exception:
                pass

        expand_suggestion = self._oracle_expand_suggestion_for_step(step, state)
        if expand_suggestion:
            meta["expand_suggestion"] = expand_suggestion

        return meta

    def _call_llm(self, prompt: str, phase: str) -> str:
        toks = self.llm.enc.encode(prompt)
        tok_cnt = len(toks)
        max_len = self._max_ctx_len()
        if tok_cnt > max_len - 256:
            self._dump_oversize_prompt(prompt, phase)
            raise RuntimeError(f"prompt too long ({tok_cnt} > {max_len})")

        # ---------- (A) \u5148\u5c06 prompt \u5168\u6587\u5199\u5165 debug_log ----------
        short_prompt = prompt if len(prompt) <= 800 else prompt[:800] + " \u2026"
        counter = getattr(self, f"_{phase}_cnt", 0) + 1
        setattr(self, f"_{phase}_cnt", counter)
        self.debug_log.append(
            f"[PROMPT-{phase.upper()}#{counter}] ({tok_cnt} tok)\n{short_prompt}\n"
        )

        # ---------- (B) \u771f\u6b63\u8c03\u7528 LLM ----------
        raw_resp = self.llm.invoke(
            prompt,
            temperature=self.temperature,
            expect_json=(phase in {"action", "reflection_action"}),
        )
        resp: Any = raw_resp.strip() if isinstance(raw_resp, str) else raw_resp

        # ★ 在 thought 阶段启用“只留一行 Thought”的硬清洗
        if phase in {"thought", "reflection_thought"} and isinstance(resp, str):
            resp = self._sanitize_thought_output(resp, phase=phase)

        if phase in {"action", "reflection_action"}:
            # dict ⇒ 直接返回（logging 里序列化）
            if isinstance(resp, dict):
                self._log(phase, json.dumps(resp, ensure_ascii=False))
                self.full_log.append(
                    f"=== PROMPT ({phase}) ===\n{prompt}\n=== RESPONSE ===\n{json.dumps(resp, ensure_ascii=False)}"
                )
                if getattr(self, "analytics", None):
                    try:
                        meta = getattr(self, "_pending_llm_meta", None)
                        self._pending_llm_meta = None
                        self._last_llm_event_idx = self.analytics.record_llm_event(
                            phase=phase,
                            prompt_text=prompt,
                            raw_output=raw_resp,
                            clean_output=resp,
                            meta=meta if isinstance(meta, dict) else None,
                        )
                    except Exception:
                        self._last_llm_event_idx = 0
                else:
                    self._pending_llm_meta = None
                    self._last_llm_event_idx = 0
                return resp
            # 只取**第一段**平衡 JSON，避免模型吐两段时干扰
            blk = _extract_json_block(resp)
            if blk:
                resp = blk
            else:
                # 兜底：去掉可能的 'Action:' 前缀
                resp = re.sub(r"^\s*(Action|\u52A8\u4F5C)\s*:\s*", "", resp.strip(), flags=re.I)
        # (C) \u4fdd\u7559\u539f\u6709\u300c\u9636\u6bb5+\u54cd\u5e94\u6982\u8981\u300d\u6b64\u884c
        self._log(phase, resp)
        self.full_log.append(
            f"=== PROMPT ({phase}) ===\n{prompt}\n=== RESPONSE ===\n{resp}"
        )
        if getattr(self, "analytics", None):
            try:
                meta = getattr(self, "_pending_llm_meta", None)
                self._pending_llm_meta = None
                self._last_llm_event_idx = self.analytics.record_llm_event(
                    phase=phase,
                    prompt_text=prompt,
                    raw_output=raw_resp,
                    clean_output=resp,
                    meta=meta if isinstance(meta, dict) else None,
                )
            except Exception:
                self._last_llm_event_idx = 0
        else:
            self._pending_llm_meta = None
            self._last_llm_event_idx = 0
        return resp

    def _parse_action(self, line: str | dict) -> dict:
        # 直接 dict：最可靠
        if isinstance(line, dict):
            obj = dict(line)
            if "name" not in obj:
                raise ValueError("Action JSON missing 'name'")
            if "args" not in obj or obj["args"] is None or not isinstance(obj["args"], dict):
                obj["args"] = {} if obj.get("args") is None else (
                    obj["args"] if isinstance(obj["args"], dict) else {}
                )
            obj["name"] = str(obj["name"]).strip()
            return obj

        # 0) 原始字符串 → 预清洗
        s0 = _preclean_action_text(str(line or ""))

        # 1) 直接尝试
        obj = safe_json_loads(s0)

        # ✅ 关键：不仅要求是 dict，还要“像个 Action”
        def _looks_like_action(o):
            if not isinstance(o, dict):
                return False
            if "name" in o:
                return True
            if len(o) == 1 and next(iter(o)).lower() == "action":
                return True
            return False

        if not _looks_like_action(obj):
            # 2) 温和修复（修 args 的 '{{', 外层 '{{…}}', 小范围配平；去掉 'Action:' 前缀）
            s1 = _heal_action_json_braces(s0)
            obj = safe_json_loads(s1)

        if not _looks_like_action(obj):
            # 3) 摘取首个平衡 JSON 再试（兼容“有说明文字 + JSON”）
            inner = _extract_json_block(s1 if 's1' in locals() else s0)
            if inner:
                obj = safe_json_loads(inner)

        if not isinstance(obj, dict):
            raise ValueError("Action must be a dict")

        # 4) 兼容 {"Action": {...}} 外层包装
        if len(obj) == 1 and next(iter(obj)).lower() == "action":
            self._log("parse", "unwrapped outer Action wrapper")
            obj = next(iter(obj.values()))

        # 4.5) 宽容接收 {"Hop": {...}} 这类“裸函数”形状
        if isinstance(obj, dict) and "name" not in obj and len(obj) == 1:
            k, v = next(iter(obj.items()))
            allowed = {
                "RetrieveNode",
                "Hop",
                "ForwardHop",
                "ReverseHop",
                "NodeFeature",
                "Filter",
                "OrderBy",
                "TopK",
                "Union",
                "Intersect",
                "Diff",
                "Expand",
                "Finish",
            }
            if k in allowed and isinstance(v, dict):
                obj = {"name": k, "args": v}
                self._log("parse", f"healed bare action wrapper for {k}")

        # 5) 最终校验 + 兜底
        if not isinstance(obj, dict) or "name" not in obj:
            raise ValueError("Action JSON missing 'name'")

        obj["name"] = str(obj["name"]).strip()
        if "args" not in obj or obj["args"] is None:
            obj["args"] = {}
        elif not isinstance(obj["args"], dict):
            # 某些模型会把 args 生成为字符串，再补一次提取/修复
            a_raw = str(obj["args"])
            a_inner = _extract_json_block(
                _heal_action_json_braces(_preclean_action_text(a_raw))
            ) or "{}"
            a_obj = safe_json_loads(a_inner)
            obj["args"] = a_obj if isinstance(a_obj, dict) else {}

        return obj

    def _build_observation(self, state):
        """Convert current retrieval state into observation text."""
        return self._format_candidates(
            state.get("retrieved_nodes", []),
            max_show=getattr(self, "candidates_max_show", 200),
        )

    # ---------------- Validate + Execute ----------------
    def _error(self, code: str, fn=None, st=None) -> str:
        msg = _ERROR_MESSAGES.get(code, f"ERROR[{code}]")
        return msg

    def _validate_hop_reverse(self, src_type: str, relation: str) -> bool:
        """
        Return True if reverse= True is valid for this src_type & relation
        (i.e. if forward says src_type= X => next= Y,
         then reverse means src_type= Y => next= X,
         so we check if src_type != forward_src.)
        """
        if self._schema_light:
            # 轻量模式：只要存在对应的反向关系记录，就认为可尝试
            return relation in self.reverse_map
        if relation not in self.reverse_map:
            return False
        forward_pair = self.reverse_map[relation]
        if not isinstance(forward_pair, (tuple, list)) or len(forward_pair) < 2:
            # 缺乏类型信息时退化为允许，以便执行期自行判定
            return True
        forward_src, forward_dst = forward_pair[:2]
        if src_type == forward_src:
            return False
        return True

    def _check_hop_direction(
        self, node_type: str, rel: str, is_reverse: bool, node_id: str, st: dict
    ):
        """
        Sub-check: if is_reverse==False => must be in type_constraints
                   if is_reverse==True  => must pass _validate_hop_reverse
        Then also check neighbor existence, ban-edges, etc.
        Return (ok, error_code or "")
        """
        if self._schema_light:
            if (node_id, rel) in self.ban_edges:
                return (False, "rel_banned")
            if not is_reverse:
                try:
                    local = set(self.gfunc.list_relations(node_id) or [])
                except Exception:
                    local = set()
                if rel in local:
                    return (True, "")
                if rel in self.reverse_map:
                    return (False, "maybe_you_need_reverse")
                return (False, "no_such_neighbor")
            return (True, "")

        # 0) relation must exist in the graph-level whitelist
        if rel not in self.allowed_relations:
            return (False, "rel_unknown")
        # 1) ban?
        if (node_id, rel) in self.ban_edges:
            return (False, "rel_banned")

        # 2) node-type / 方向检查
        if rel not in self.undirected_relations:
            if not is_reverse:
                allow = self.type_constraints.get(node_type)
                if allow is None:
                    for k, v in self.type_constraints.items():
                        if _norm_type(k) == _norm_type(node_type):
                            allow = v
                            break
                if not allow or rel not in allow:
                    return (False, "invalid_node_type")
            else:
                if not self._validate_hop_reverse(node_type, rel):
                    return (False, "invalid_node_type")

        # 3) neighbor existence (only enforced for directed relations)
        info = self.gfunc.graph_index.get(node_id) or {}
        neigh = info.get("neighbors", {}) or {}
        # 仅在【有向 + 非反向】时做正向邻接表存在性检查；反向交给实际 hop 执行判定
        if rel not in self.undirected_relations and not is_reverse:
            if rel not in neigh or not neigh[rel]:
                return (False, "no_such_neighbor")

        return (True, "")

    def _validate_one_src(self, node_id: str, rel: str, kval: int, rev: bool, st: dict):
        """Validate a single node in Hop, return (ok, reason)."""
        node_id = str(node_id)  # ==== NEW ====
        # 额外：源节点必须存在于图中
        if node_id not in self.gfunc.graph_index:
            return (False, "not_found")
        if node_id not in st["retrieved"]:
            return (False, "id_not_retrieved")

        node_type = self.g_evidence.get(node_id, {}).get("type", "")
        if not node_type:
            node_type = self._safe_node_type(node_id)
        if isinstance(node_type, (list, tuple)):
            node_type = node_type[0] if node_type else ""
        else:
            node_type = str(node_type)
        ok, reason = self._check_hop_direction(node_type, rel, rev, node_id, st)
        if ok:
            return (True, "")
        else:
            alt_rev = not rev
            alt_ok, _ = self._check_hop_direction(node_type, rel, alt_rev, node_id, st)
            if alt_ok and rel not in self.undirected_relations:
                # Only suggest reverse for directed relations
                return (False, "maybe_you_need_reverse")
            return (False, reason)

    def _same_node_type(self, ids: List[str]) -> bool:
        """Return True iff every id in *ids* has the same node_type."""
        try:
            types = {self.g_evidence[i]["type"] for i in ids}
            return len(types) == 1
        except KeyError:
            return False

    def _validate(self, fn: str, args: dict, st: dict) -> (bool, str, dict):
        """
        改动1：给 _validate(...) 多返回一个 dict，用于传回 ok_ids/bad_ids 等内部检查结果，
        不直接写到 args 里，避免污染原始 JSON。
        """
        val_extra = {}

        if fn == "Finish":
            return (True, "", val_extra)

        # ---------- ★ 0. 顺序合法性检查 ----------
        prev = st.get("last_action", {})
        phase = st.get("retr_phase", "INIT")
        if prev.get("name") == "RetrieveNode":
            if fn == "RetrieveNode":
                return (False, "repeated_retrieve", val_extra)
            if fn not in {"Hop", "NodeFeature"}:
                return (False, "need_hop_after_retrieve", val_extra)
        elif prev.get("name") == "Hop":
            allowed_after_hop = {
                "Hop",
                "NodeFeature",
                "Filter",
                "OrderBy",
                "TopK",
                "Union",
                "Intersect",
                "Finish",
            }
            # ✅ 允许 Hop 之后插 EXACTLY ONE Retrieve
            if (
                fn == "RetrieveNode"
                and phase == "POSTHOP"
                and not st.get("retr_after_hop", False)
            ):
                pass  # ← 放行这一次
            elif fn not in allowed_after_hop:
                return (False, "need_hop_chain", val_extra)
        # -----------------------------------------

        if fn == "RetrieveNode":
            phase = st.get("retr_phase", "INIT")
            if phase == "INIT":
                pass
            elif phase == "POSTHOP":
                if st.get("retr_after_hop"):
                    return (False, "retr_budget_exhausted", val_extra)
            else:  # phase == "DONE"
                return (False, "retr_budget_exhausted", val_extra)
            return (True, "", val_extra)

        if fn == "NodeFeature":
            # 允许 id 或 ids；统一成列表
            ids_raw = args.get("ids", args.get("id", []))
            if not isinstance(ids_raw, (list, tuple)):
                ids = [str(ids_raw)]
            else:
                ids = [str(x) for x in ids_raw]
            if not ids:
                return (False, "id_not_retrieved", val_extra)
            fmap = st.get("last_features_map") or {}
            attr = self._clean_key(str(args.get("attr", "")))
            args["attr"] = attr
            ok_ids, bad_ids = [], []
            for nid in ids:
                nid_norm, ready = self._resolve_ret_alias(nid, st)
                if not ready:
                    bad_ids.append((str(nid), "id_not_retrieved"))
                    continue
                if nid_norm not in st["retrieved"]:
                    bad_ids.append((nid_norm, "id_not_retrieved"))
                    continue
                keys = fmap.get(nid_norm)
                if not keys:
                    bad_ids.append((nid_norm, "features_unknown"))
                    continue
                if attr not in keys:
                    bad_ids.append((nid_norm, "attr_invalid"))
                    continue
                ok_ids.append(nid_norm)
            val_extra["ok_ids"] = ok_ids
            val_extra["bad_ids"] = bad_ids
            if not ok_ids:
                # 全部失败，优先返回第一个具体错误
                return (
                    False,
                    (bad_ids[0][1] if bad_ids else "id_not_retrieved"),
                    val_extra,
                )
            return (True, "", val_extra)

        if fn == "Hop":
            # ⚠ LLM 可能输出 int，需要统一转成 str
            src_list_raw = args.get("src", [])
            if not isinstance(src_list_raw, (list, tuple)):
                src_list_raw = [src_list_raw]
            src_list = [str(x) for x in src_list_raw]
            args["src"] = src_list
            rel = args.get("rel", "")
            kval = int(args.get("k", 1))
            rev = bool(args.get("reverse", False))

            if kval > 3:
                return (False, "k_too_large", val_extra)

            if not src_list:
                return (False, "id_not_retrieved", val_extra)

            ok_ids, bad_ids = [], []
            canon_srcs = []
            for nid in src_list:
                nid_norm, ready = self._resolve_ret_alias(nid, st)
                canon_srcs.append(nid_norm)
                if not ready:
                    bad_ids.append((str(nid), "id_not_retrieved"))
                    continue
                ok_, reason = self._validate_one_src(nid_norm, rel, kval, rev, st)
                if ok_:
                    ok_ids.append(nid_norm)
                else:
                    bad_ids.append((nid_norm, reason))

            val_extra["ok_ids"] = ok_ids
            val_extra["bad_ids"] = bad_ids
            val_extra["canon_srcs"] = canon_srcs
            # 记录需要自动反向的节点
            failed_src = [nid for nid, reason in bad_ids if reason == "maybe_you_need_reverse"]
            if failed_src:
                val_extra["failed_src"] = failed_src
            # 只有在「可用源」之间才检查多源类型一致性
            if len(ok_ids) > 1 and not self._same_node_type(ok_ids):
                val_extra["mixed_src_types"] = True
                if not getattr(self, "relax_hop_type_check", False):
                    return (False, "MIXED_TYPE_SRC_HOP", val_extra)
            if not ok_ids:
                err_code = bad_ids[0][1] if bad_ids else "id_not_retrieved"
                allow_auto_reverse = (
                    not args.get("reverse", False)
                    and self.auto_reverse_enabled
                    and bool(failed_src)
                )
                if allow_auto_reverse:
                    val_extra["auto_reverse_only"] = True
                    return (True, "", val_extra)
                return (False, err_code, val_extra)
            return (True, "", val_extra)

        # RetrieveNode / Finish => no extra check
        return (True, "", val_extra)

    def _apply_rel_alias_map(self, action: dict) -> dict:
        """Translate alias rel -> canonical for Hop-family actions."""
        if not self.rel_alias_inverse or not isinstance(action, dict):
            return action
        name = (action.get("name") or "").strip()
        if name not in {"Hop", "ForwardHop", "ReverseHop"}:
            return action
        args = action.get("args") or {}
        if not isinstance(args, dict) or "rel" not in args:
            return action
        rel_alias = args.get("rel")
        rel_canon = self.rel_alias_inverse.get(str(rel_alias), rel_alias)
        if rel_canon == rel_alias:
            return action
        updated = copy.deepcopy(action)
        new_args = dict(updated.get("args") or {})
        new_args["rel"] = rel_canon
        updated["args"] = new_args
        return updated

    def _exec_single(self, action: dict, st: dict):
        """
        改动2：把全部失败的 Observation 改成第一行就是 "ERROR: all_src_failed\n"。
        """
        # Ensure per-step evidence collection starts clean.
        try:
            self._evidence_reset_for_step(None)
        except Exception:
            pass
        self._pending_action_meta = None
        fn = action.get("name", "")
        if not fn:
            st["last_err_code"] = "parse"
            obs_text = self._error("parse")
            self._log(
                "action",
                f"step={getattr(self, '_step_no', 0)+1} <EMPTY_NAME> ERROR parse",
            )
            return (obs_text, False, None, 0, False, [])
        if self.enforce_finish_only and self._plan_is_complete() and fn != "Finish":
            st["last_err_code"] = "plan_complete_finish_only"
            obs_text = "PLAN COMPLETE — only `Finish` is allowed now. Output exactly ONE Finish JSON."
            self._log("action", "blocked non-Finish action after plan completion")
            return (obs_text, False, None, 0, False, [])
        st["last_set_id"] = None
        st["__last_meta_status__"] = {}
        # ------- 执行前，给步号 --------
        if not hasattr(self, "_step_no"):
            self._step_no = 0
        self._step_no += 1
        try:
            self._evidence_reset_for_step(self._step_no)
        except Exception:
            pass
        self._expire_expansions(self._step_no)

        phase_name = getattr(self, "_phase", "action")
        val_extra: Dict[str, Any] = {}

        plan_idx_for_noise = getattr(self, "_plan_step_idx_runtime", None)
        plan_step_ctx = None
        plan_steps = getattr(self, "plan_linear", []) or []
        if plan_idx_for_noise is not None and 0 <= plan_idx_for_noise < len(plan_steps):
            plan_step_ctx = plan_steps[plan_idx_for_noise]
        else:
            plan_idx_for_noise = None
        if plan_idx_for_noise is None:
            det = getattr(self, "detector", None)
            if det and getattr(det, "enabled", False):
                try:
                    cand_idx = getattr(det, "idx", -1) + 1
                except Exception:
                    cand_idx = None
                if cand_idx is not None and 0 <= cand_idx < len(plan_steps):
                    plan_idx_for_noise = cand_idx
                    plan_step_ctx = plan_steps[cand_idx]
        if plan_idx_for_noise is not None:
            self._plan_step_idx_runtime = plan_idx_for_noise
            self._plan_step_to_exec_step[plan_idx_for_noise] = self._step_no

        action_orig_for_echo = copy.deepcopy(action)
        action = _canon_action(action)
        action = self._apply_rel_alias_map(action)
        fn = action.get("name", "")
        # 先对 args 做 deepcopy，避免在 _validate 中改动到原 action
        args_local = copy.deepcopy(action.get("args", {}))

        def _obs_with_noise(obs_text: str) -> str:
            if fn == "Hop":
                try:
                    return self._display_obs_for_noise(plan_idx_for_noise, obs_text, action)
                except Exception as exc:
                    try:
                        self._log("noise", f"display_obs_fail: {exc}")
                    except Exception:
                        pass
            return obs_text
        if fn == "NodeFeature":
            ids_raw = args_local.get("ids", args_local.get("id", []))
            if not isinstance(ids_raw, (list, tuple)):
                ids = [str(ids_raw)]
            else:
                ids = [str(x) for x in ids_raw]
            args_local["ids"] = ids
            args_local.pop("id", None)
            args_local["attr"] = self._clean_key(str(args_local.get("attr", "")))

        if fn == "Hop":
            src_raw = args_local.get("src", [])
            if not isinstance(src_raw, (list, tuple)):
                src_raw = [src_raw]
            args_local["src"] = [str(x) for x in src_raw]
            args_local["k"] = int(args_local.get("k", 1))
            args_local["reverse"] = bool(args_local.get("reverse", False))

        # -------- (optional) remap LLM-facing set IDs (display) -> internal IDs --------
        if self.set_id_remap and fn in {"Filter", "OrderBy", "TopK", "Union", "Intersect", "Diff"}:
            if fn in {"Filter", "OrderBy", "TopK"}:
                disp_from = str(args_local.get("from_set", "")).strip()
                internal_from = self._to_internal_set_id(st, disp_from)
                if not internal_from:
                    st["last_err_code"] = "unknown_set_id"
                    obs_text = self._error("unknown_set_id")
                    self._log("action", f"step={self._step_no} {fn} ERROR unknown_set_id from_set={disp_from!r}")
                    return (obs_text, False, None, 0, False, [])
                args_local["from_set"] = internal_from
            else:
                raw_sets = args_local.get("sets") or args_local.get("requires") or []
                if not isinstance(raw_sets, (list, tuple)):
                    raw_sets = [raw_sets]
                internal_sets: List[str] = []
                for s in raw_sets:
                    disp = str(s).strip()
                    internal = self._to_internal_set_id(st, disp)
                    if not internal:
                        st["last_err_code"] = "unknown_set_id"
                        obs_text = self._error("unknown_set_id")
                        self._log("action", f"step={self._step_no} {fn} ERROR unknown_set_id set={disp!r}")
                        return (obs_text, False, None, 0, False, [])
                    internal_sets.append(internal)
                args_local["sets"] = internal_sets
                args_local.pop("requires", None)
            # keep `action` consistent with translated args for downstream components (noise, etc.)
            action["args"] = copy.deepcopy(args_local)

        # -------- ① 生成规范化签名 --------
        sig_for_dedupe = self._canon_action_signature(fn, args_local, st) if fn != "Expand" else None
        # 记录“显示用”的原样 JSON（与正常输出完全一致的键顺序与紧凑分隔）
        try:
            pretty_action = json.dumps(
                action_orig_for_echo,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except Exception:
            pretty_action = str(action_orig_for_echo)
        if pretty_action:
            self._sig2pretty[sig_for_dedupe] = pretty_action

        # --- ② 重复检测（仅拦截“曾经成功过”的动作） ---
        if sig_for_dedupe and sig_for_dedupe in self.executed_actions:
            st["last_err_code"] = "duplicate_action"
            obs_text = self._error("duplicate_action")
            self._log("action", f"step={self._step_no} {fn} ERROR duplicate_action")
            return (obs_text, False, None, 0, False, [])

        if fn == "Expand":
            return self._handle_expand_action(action, st)

        # ------- 扩展图函数：非核心动作统一走动态分发 -------
        if fn not in {"RetrieveNode", "Hop", "NodeFeature", "Finish"}:
            # Noise check before dynamic exec
            if getattr(self, "noise_mgr", None):
                try:
                    spec = self.noise_mgr.match(
                        action,
                        phase=phase_name,
                        signature=sig_for_dedupe or "",
                        state=st,
                        val_extra=val_extra,
                        step_idx=getattr(self, "_step_no", None),
                    )
                except Exception as exc:
                    spec = None
                    self._log("noise", f"match fail: {exc}")
            else:
                spec = None

            # Skip graph path
            if spec and spec.skip_graph:
                obs_text = self.noise_mgr.render_noise_observation(spec, real_obs=None)
                st.pop("last_err_code", None)
                return (obs_text, False, None, 0, True, [])

            dyn_res = self._exec_dynamic(fn, args_local, st, sig_for_dedupe, action)
            if dyn_res is not None:
                # Inject noise if applicable
                if spec:
                    try:
                        obs_text, dn, an, _, prog, _ = dyn_res
                        obs_text = self.noise_mgr.inject(
                            obs_text,
                            spec,
                            action=action,
                            state=st,
                            raw_obs=obs_text,
                        )
                        dyn_res = (obs_text, dn, an, _, prog, _)
                    except Exception as exc:
                        self._log("noise", f"inject fail: {exc}")
                return dyn_res

        # -------- ③ 再做参数验证 --------
        ok, err, val_extra = self._validate(fn, args_local, st)
        # Noise: ensure specs ready for this step
        if getattr(self, "noise_mgr", None) and not err:
            try:
                step_ctx = self.detector.current_step() if (self.detector and self.detector.enabled) else None
                self.noise_mgr.ensure_step_material(
                    phase=phase_name,
                    step_ctx=step_ctx,
                    state=st,
                    step_idx=getattr(self, "_step_no", None),
                )
            except Exception as exc:
                self._log("noise", f"ensure_step_material fail: {exc}")
        if not ok:
            # --- 定制 no_such_neighbor 提示 -----------------
            if err == "no_such_neighbor":
                node_id = (
                    val_extra.get("bad_ids", [[None]])[0][0]
                    if val_extra.get("bad_ids") else "<node>"
                )
                rel = args_local.get("rel", "")
                try:
                    available = self.gfunc.list_relations(node_id)
                except Exception:
                    available = []
                obs_text = (
                    f"No neighbor found for relation '{rel}' from node {node_id}. "
                    f"Node {node_id} has relations: {available}. "
                    "You can choose a different relation from this list or try "
                    "a different source node."
                )
            else:
                if err == "id_not_retrieved" and fn in {"Hop", "NodeFeature"}:
                    # 特化提示：常见是 ret:<id> 未解析/未检索
                    hint = (
                        "Try RetrieveNode first (use the keyword of that entity), or pick an ID "
                        "from the latest Candidates/Union."
                    )
                    obs_text = f"{self._error(err, fn, st)} Hint: {hint}"
                else:
                    obs_text = self._error(err, fn, st)
            st["last_err_code"] = err
            self._log("action", f"step={self._step_no} {fn} ERROR {err}")
            return (obs_text, False, None, 0, False, [])

        if fn == "RetrieveNode":
            kw = args_local.get("keyword", "").strip()
            old_total = len(st.get("retrieved", {}))
            if "used_keywords_global" not in st:
                st["used_keywords_global"] = set()
            # ---- NEW: forbid retrieving pure node-type keyword -------------------
            if kw.lower() in self._nodetype_keywords:
                obs_text = self._error("nodetype_keyword")
                st["last_err_code"] = "nodetype_keyword"
                return (obs_text, False, None, 0, False, [])
            # ----------------------------------------------------------------------
            if kw in st["used_keywords_global"]:
                obs_text = self._error("repeated_keyword")
                st["last_err_code"] = "repeated_keyword"
                return (obs_text, False, None, 0, False, [])
            st["used_keywords_global"].add(kw)
            self.used_keywords_global.add(kw)

            nodes: List[Node] = []
            relu: Set[str] = set()
            featu: Set[str] = set()
            newly_added_ids: List[str] = []
            pairs = []
            if getattr(self, "retrieve_anchor_pool", False):
                match = None
                try:
                    match = self._match_anchor_pool(kw)
                except Exception:
                    match = None
                if not match or not match.get("id"):
                    obs_text = self._error("anchor_pool_empty")
                    st["last_err_code"] = "anchor_pool_empty"
                    return (obs_text, False, None, 0, False, [])
                pairs = [(float(match.get("score", 1.0)), {"id": str(match["id"])})]
                try:
                    self._log(
                        "retrieve",
                        f'anchor_pool kw="{kw}" -> {match.get("id")} score={match.get("score")}',
                    )
                except Exception:
                    pass
            else:
                try:
                    pairs = self.retriever.search_and_filter(
                        kw,
                        k=3,
                        min_score=0.50,
                        question=getattr(self, "question", ""),
                    )[:4]
                except TypeError:
                    pairs = self.retriever.search_and_filter(kw, k=3, min_score=0.50)[:4]
            if not pairs:
                obs_text = self._error("not_found")
                st["last_err_code"] = "not_found"
                return (obs_text, False, None, 0, False, [])
            candidate_nodes = [node for _, node in pairs if isinstance(node, dict)]
            nodes, relu, featu, newly_added_ids = self._materialize_nodes_from_candidates(
                candidate_nodes,
                kw,
                st,
            )
            if not nodes:
                obs_text = self._error("not_found")
                st["last_err_code"] = "not_found"
                return (obs_text, False, None, 0, False, [])

            st["last_relations"] = sorted(relu)
            st["last_features"] = sorted(featu)
            # ---- Register a real set for this action (plan-aligned -> plan.produces, otherwise -> auto-set) ----
            member_ids_all = [n.id for n in nodes]
            wrote_plan_set = False
            if self.detector and getattr(self.detector, "current_step", None):
                cur_step = self.detector.current_step()
                if cur_step and cur_step.get("kind") == "retrieve" and cur_step.get("produces"):
                    produces = cur_step.get("produces")
                    expected = (cur_step.get("retrieve") or {}).get("anchor_id")
                    expected_mid = self._normalize_mid(str(expected)) if expected else ""
                    # Only write to plan.produces when it actually contains the expected anchor (if any).
                    if (not expected_mid) or (expected_mid in member_ids_all):
                        meta_patch = {
                            "op": "retrieve",
                            "members": list(member_ids_all),
                            "actual": {
                                "kind": "retrieve",
                                "keyword": kw,
                                "members": list(member_ids_all),
                                "ids": list(member_ids_all),
                            },
                        }
                        if "requires" in cur_step:
                            meta_patch["requires"] = list(cur_step.get("requires") or [])
                        wrote_plan_set = bool(
                            self._persist_meta(
                                st,
                                cur_step,
                                produces,
                                meta_patch,
                                strict_flag=self.set_id_hybrid,
                            )
                        )
            if self.set_id_hybrid and (not wrote_plan_set) and member_ids_all:
                self._persist_auto_set_meta(
                    st,
                    {
                        "op": "retrieve",
                        "members": list(member_ids_all),
                        "actual": {
                            "kind": "retrieve",
                            "keyword": kw,
                            "members": list(member_ids_all),
                            "ids": list(member_ids_all),
                        },
                    },
                )
            raw_obs = self._format_candidates(nodes)
            obs_text = self._wrap_observation(st, raw_obs)
            st["last_features_map"] = {}
            st["last_features_raw_map"] = {}
            for n in nodes:
                keys = self._feature_keys_from_any(n.features)
                self._remember_feature_keys(st, n.id, keys)
            if st.get("retr_phase") == "POSTHOP":
                st["retr_after_hop"] = True
                st["retr_phase"] = "DONE"
            st.pop("last_err_code", None)
            if st.get("last_err_code") is None:
                st["last_valid_obs"] = obs_text
            new_total = len(st.get("retrieved", {}))
            progress = new_total > old_total
            if progress:
                st["last_action"] = action
                st["last_action_echo"] = action_orig_for_echo
                self._log(
                    "action",
                    f'step={self._step_no} Retrieve "{kw}" +{len(newly_added_ids)} nodes',
                )
            new_types = []
            if self.detector and self.detector.enabled and progress:
                new_types = [self._safe_node_type(nid) for nid in newly_added_ids]
            # ---- (新增) 与线性步骤对齐：检索锚点完成登记 ----
            if self.detector and getattr(self.detector, "current_step", None):
                cur_step = self.detector.current_step()
                if cur_step and cur_step.get("kind") == "retrieve":
                    aid = cur_step.get("retrieve", {}).get("anchor_id")
                    if aid and aid in st.get("retrieved", {}):
                        st.setdefault("retrieved_anchors", {})[aid] = True
            if st.get("last_err_code") is None and progress:
                self.executed_actions.add(sig_for_dedupe)
                if getattr(self, "_dyn_allow_from_gfunc", False):
                    self.allowed_relations.update(getattr(self.gfunc, "rel_types", []))
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_actions.add(sig_for_dedupe)
            return (obs_text, False, None, len(pairs), progress, new_types)

        # Noise: try match spec for core actions
        noise_spec = None
        if getattr(self, "noise_mgr", None):
            try:
                step_ctx = self.detector.current_step() if (self.detector and self.detector.enabled) else None
                self.noise_mgr.ensure_step_material(
                    phase=phase_name,
                    step_ctx=step_ctx,
                    state=st,
                    step_idx=getattr(self, "_step_no", None),
                )
                noise_spec = self.noise_mgr.match(
                    action,
                    phase=phase_name,
                    signature=sig_for_dedupe or "",
                    state=st,
                    val_extra=val_extra,
                    step_idx=getattr(self, "_step_no", None),
                )
                if noise_spec:
                    self._last_action_meta = {"noise_sig": noise_spec.signature, "skip_graph": noise_spec.skip_graph}
            except Exception as exc:
                self._log("noise", f"noise match fail: {exc}")
                noise_spec = None

        # Skip graph if spec requires
        if noise_spec and noise_spec.skip_graph:
            obs_text = self.noise_mgr.render_noise_observation(noise_spec, real_obs=None)
            st.pop("last_err_code", None)
            return (obs_text, False, None, 0, True, [])

        if fn == "Hop":
            rel = args_local.get("rel", "")
            rel_disp = str(rel or "").strip()
            if (
                rel_disp
                and getattr(self, "toxic_drop_plan_rels", False)
                and rel_disp in (getattr(self, "_toxic_drop_plan_rels", set()) or set())
            ):
                rel_disp = "<hidden_rel>"
            old_total = len(st.get("retrieved", {}))
            rev = bool(args_local.get("reverse", False))
            kval = int(args_local.get("k", 1))
            src_list = args_local.get("src", [])
            self._check_relation_filter_miss(rel, src_list)

            ok_ids = val_extra.get("ok_ids", [])
            bad_ids = val_extra.get("bad_ids", [])

            failed_src = list(val_extra.get("failed_src") or [])
            union_results: Set[str] = set()
            newly_added_ids: List[str] = []
            detail_lines: List[str] = []

            def _ingest_results(src_id: str, hits: Sequence[str], mark: str = "") -> None:
                hit_list = list(hits)
                union_results.update(hit_list)
                for d in hit_list:
                    if d not in st["retrieved"]:
                        newly_added_ids.append(d)
                    st["retrieved"][d] = True
                    ndata = self.gfunc.graph_index.get(d, {})
                    feats = ndata.get("features", {})
                    if d not in self.g_evidence:
                        try:
                            node_t = self._safe_node_type(d)
                        except Exception:
                            node_t = feats.get("node_type", "")
                        self.g_evidence[d] = {
                            "via": (src_id, rel),
                            "name": feats.get("name", ""),
                            "type": node_t,
                        }
                    r_ = self.gfunc.list_relations(d)
                    f_ = self.gfunc.list_features(d)
                    node = Node(
                        id=d,
                        name=feats.get("name", ""),
                        node_type=self.g_evidence[d].get("type", ""),
                        relations=r_,
                        features=f_,
                    )
                    label_candidate = (
                        self._normalize_label_value(node.name)
                        or self._normalize_label_value((feats or {}).get("type.object.name"))
                        or self._normalize_label_value((feats or {}).get("fb:type.object.name"))
                    )
                    if label_candidate:
                        self._remember_label(d, label_candidate)
                    st.setdefault("retrieved_nodes", []).append(node)
                relu, featu = set(), set()
                for d in hit_list[:3]:
                    rr = self.gfunc.list_relations(d)
                    ff = self.gfunc.list_features(d)
                    relu.update(rr)
                    featu.update(ff)
                old_rel = set(st.get("last_relations", []))
                old_fea = set(st.get("last_features", []))
                st["last_relations"] = sorted(old_rel.union(relu))
                st["last_features"] = sorted(old_fea.union(featu))
                cnt = len(hit_list)
                detail_lines.append(
                    f"✔ from {src_id} → {cnt} hits {hit_list or '∅'}" + mark
                )

            for nid in ok_ids:
                results = list(self.gfunc.hop_k([nid], rel, k=kval, reverse=rev))
                _ingest_results(nid, results)

            auto_reverse_allowed = (not rev) and self.auto_reverse_enabled
            auto_reverse_used = False
            auto_reverse_success: List[str] = []
            auto_reverse_fail: List[str] = []
            handled_bad: Set[str] = set()
            if auto_reverse_allowed and failed_src:
                auto_reverse_used = True
                for nid in failed_src:
                    results = list(self.gfunc.hop_k([nid], rel, k=kval, reverse=not rev))
                    if results:
                        auto_reverse_success.append(nid)
                        _ingest_results(nid, results, mark=" (auto-reverse)")
                    else:
                        auto_reverse_fail.append(nid)
                        detail_lines.append(
                            f"✖ from {nid} → maybe_you_need_reverse (auto_reverse_failed)"
                        )
                    handled_bad.add(nid)

            for nid, reason in bad_ids:
                if nid in handled_bad and reason == "maybe_you_need_reverse":
                    continue
                detail_lines.append(f"✖ from {nid} → {reason}")

            if failed_src:
                meta_payload = {
                    "failed_src": list(failed_src),
                    "auto_reverse": auto_reverse_used,
                }
                if auto_reverse_used:
                    meta_payload["auto_reverse_success"] = list(auto_reverse_success)
                    meta_payload["auto_reverse_failed"] = list(auto_reverse_fail)
                self._pending_action_meta = meta_payload
            else:
                self._pending_action_meta = None

            # 若全部失败 / union 为空 => 第一行就返回 ERROR
            if len(union_results) == 0:
                uniq_reasons = {r for _, r in bad_ids}
                if len(uniq_reasons) == 1:
                    reason = uniq_reasons.pop()
                    reason_msg = self._error(reason)
                elif len(uniq_reasons) == 0:
                    reason = "no_such_neighbor"
                    reason_msg = self._error(reason)
                else:
                    reason = None
                    reason_msg = "all_src_failed"

                if reason:
                    obs_text = (
                        f"ERROR: {reason_msg}\n"
                        + f"Hop results via rel={rel_disp} (reverse={rev}):\n"
                        + "\n".join(detail_lines)
                    )
                else:
                    obs_text = (
                        "ERROR: all_src_failed\n"
                        + f"Hop results via rel={rel_disp} (reverse={rev}):\n"
                        + "\n".join(detail_lines)
                    )
                if reason:
                    st["last_err_code"] = reason
                else:
                    st["last_err_code"] = "all_src_failed"
                obs_text = _obs_with_noise(obs_text)
                return (obs_text, False, None, 0, False, [])
            # ---------- NEW END ----------

            if union_results:
                st["retr_phase"] = "POSTHOP"
                st["retr_after_hop"] = False

            # 首次单节点成功 => 解锁 allow_multi_src
            if len(src_list) == 1 and len(ok_ids) == 1:
                if len(union_results) > 0:
                    st["allow_multi_src"] = True

            

            st["last_features_map"] = {}
            st["last_features_raw_map"] = {}
            union_lines = []
            for uid in union_results:
                st["retrieved"][uid] = True
                udata = self.gfunc.graph_index.get(uid, {}) or {}
                feats = udata.get("features", {}) or {}
                urels_list = sorted(self.gfunc.list_relations(uid))
                if (
                    getattr(self, "toxic_drop_plan_rels", False)
                    and (getattr(self, "_toxic_drop_plan_rels", set()) or set())
                ):
                    block = getattr(self, "_toxic_drop_plan_rels", set()) or set()
                    urels_list = [r for r in urels_list if r not in block]
                urels = ", ".join(urels_list)
                utype = self._safe_node_type(uid)
                if isinstance(utype, (list, tuple)):
                    utype = utype[0] if utype else ""
                else:
                    utype = str(utype)
                uname = (
                    self.g_evidence.get(uid, {}).get("name", "")
                    or feats.get("name", "")
                    or self.gfunc.get_feature(uid, "name")
                    or ""
                )
                rel_entries = [
                    (rel, rel)
                    for rel in sorted(self.gfunc.list_relations(uid))
                    if not self._is_uri_key(rel)
                ]
                urels = self._format_relation_display(uid, rel_entries)
                union_lines.append(f"[{uid}] node_type={utype} relations=[{urels}]")
                pad = " " * (len(str(uid)) + 2)
                feat_keys = self._feature_keys_from_any(feats)
                union_lines.append(self._format_features_line(uid, uname, utype, feat_keys, pad))
                self._remember_feature_keys(st, uid, feat_keys)

            # ---- Register a real set for this action (plan-aligned -> plan.produces, otherwise -> auto-set) ----
            meta_patch = {
                "op": "hop",
                "members": list(union_results),
                "actual": {
                    "kind": "hop",
                    "src_ids": list(val_extra.get("ok_ids") or []),
                    "rel": str(rel),
                    "reverse": bool(args_local.get("reverse", False)),
                    "k": int(args_local.get("k", 1)),
                    "members": list(union_results),
                },
            }
            if failed_src:
                meta_patch["actual"]["failed_src"] = list(failed_src)
            if auto_reverse_used:
                hop_name = "ReverseHop" if rev else "ForwardHop"
                meta_patch["summary"] = f"{hop_name} + AutoReverse(rel={rel})"
                meta_patch["actual"]["auto_reverse_applied"] = True
                meta_patch["actual"]["auto_reverse_success"] = list(auto_reverse_success)
                meta_patch["actual"]["auto_reverse_failed"] = list(auto_reverse_fail)
                meta_patch["actual"]["warning"] = {"auto_reverse_applied": True}

            wrote_plan_set = False
            if self.detector and getattr(self.detector, "current_step", None):
                cur_step = self.detector.current_step()
                if cur_step and cur_step.get("kind") == "hop" and cur_step.get("produces"):
                    # Best-effort: if src_ids missing, infer from bind_from set members.
                    actual_src = list(meta_patch["actual"].get("src_ids") or [])
                    if not actual_src:
                        hop_spec = (cur_step or {}).get("hop") or {}
                        expect_from = hop_spec.get("bind_from", "")
                        if expect_from:
                            from_meta = st.get("sets_meta", {}).get(expect_from) or {}
                            from_actual = from_meta.get("actual") or {}
                            src_candidates = list(from_actual.get("members") or from_meta.get("members") or [])
                            if src_candidates:
                                actual_src = src_candidates[:8]
                                meta_patch["actual"]["src_ids"] = actual_src
                    if "requires" in cur_step:
                        meta_patch["requires"] = list(cur_step.get("requires") or [])
                    wrote_plan_set = bool(
                        self._persist_meta(
                            st,
                            cur_step,
                            cur_step.get("produces"),
                            meta_patch,
                            strict_flag=self.set_id_hybrid or self.strict_hop,
                        )
                    )
            if self.set_id_hybrid and not wrote_plan_set and union_results:
                self._persist_auto_set_meta(st, meta_patch)

            raw_obs = (
                f"Hop results via rel={rel_disp} (reverse={rev}):\n"
                + "\n".join(detail_lines)
                + "\nUnion:\n"
                + "\n".join(union_lines)
            )
            obs_text = self._wrap_observation(st, raw_obs)
            st.pop("last_err_code", None)
            if st.get("last_err_code") is None:
                st["last_valid_obs"] = obs_text
            new_total = len(st.get("retrieved", {}))
            progress = new_total > old_total
            if progress:
                st["last_action"] = action
                st["last_action_echo"] = action_orig_for_echo
                self._log(
                    "action",
                    f"step={self._step_no} Hop {rel} rev={rev} +{len(union_results)} nodes",
                )
            new_types = []
            if self.detector and self.detector.enabled and progress:
                new_types = [self._safe_node_type(nid) for nid in newly_added_ids]
            if st.get("last_err_code") is None:
                self.executed_actions.add(sig_for_dedupe)
                if getattr(self, "_dyn_allow_from_gfunc", False):
                    self.allowed_relations.update(getattr(self.gfunc, "rel_types", []))
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_actions.add(sig_for_dedupe)
                # 记录 relation 使用，供 RelationFilter 衰减/惩罚
                if union_results:
                    try:
                        if getattr(self, "relation_filter", None):
                            self.relation_filter.mark_relation_used(rel)
                    except Exception:
                        logger.debug("relation_filter mark_relation_used failed", exc_info=True)
                    try:
                        if hasattr(self, "rel_usage_count"):
                            self.rel_usage_count[rel] += 1
                    except Exception:
                        pass
            obs_text = _obs_with_noise(obs_text)
            return (obs_text, False, None, len(union_results), progress, new_types)

        if fn == "NodeFeature":
            clean_attr = self._clean_key(str(args_local.get("attr", "")))
            ids_raw = args_local.get("ids", args_local.get("id", []))
            ids = [str(ids_raw)] if not isinstance(ids_raw, (list, tuple)) else [str(x) for x in ids_raw]
            # 使用校验阶段解析过的规范 ID（若提供）
            ids = val_extra.get("ok_ids", ids)
            # raw_attr 需要基于每个 id 的 raw_map 回译
            lines, ok_cnt = [], 0
            for nid in ids:
                raw_map = st.get("last_features_raw_map", {}).get(nid, {}) or {}
                raw_attr = raw_map.get(clean_attr, clean_attr)
                val = self.gfunc.get_feature(nid, raw_attr)
                if val is None or val == "":
                    lines.append(f"[{nid}] {raw_attr}: <MISSING>")
                    continue
                display_val = val
                if isinstance(val, (list, tuple)):
                    display_val = ", ".join(str(x) for x in val)
                elif isinstance(val, dict):
                    display_val = val.get("value", val)
                normalized_label = self._normalize_label_value(val)
                lines.append(f"[{nid}] {raw_attr}: {display_val}")
                if raw_attr in {"name", "type.object.name", "fb:type.object.name"} and normalized_label:
                    self._remember_label(nid, normalized_label)
                ok_cnt += 1
            if ok_cnt == 0:
                st["last_err_code"] = "value_missing"
                obs_text = "ERROR: value_missing\n" + "\n".join(lines)
            else:
                raw_obs = "NodeFeature results:\n" + "\n".join(lines)
                # ---- 事实记录 +（可选）严格写入 gate：让本步 Observation 立即能看到新 set ----
                if self.detector and getattr(self.detector, "current_step", None):
                    cur_step = self.detector.current_step()
                    if cur_step and cur_step.get("kind") in {"node_feature", "node_feature_scan"}:
                        ids_attested = list(val_extra.get("ok_ids") or ids)
                        actual_kind = cur_step.get("kind")
                        meta_patch = {
                            "op": actual_kind,
                            "ids": ids_attested,
                            "attr": clean_attr,
                            "actual": {
                                "kind": actual_kind,
                                "ids": ids_attested,
                                "attr": clean_attr,
                            },
                        }
                        if "requires" in cur_step:
                            meta_patch["requires"] = list(cur_step.get("requires") or [])
                        self._persist_meta(
                            st,
                            cur_step,
                            cur_step.get("produces"),
                            meta_patch,
                            strict_flag=self.strict_nf,
                        )
                obs_text = self._wrap_observation(st, raw_obs)
            st.pop("last_err_code", None)
            st["last_valid_obs"] = obs_text
            st["last_action"] = action
            st["last_action_echo"] = action_orig_for_echo
            if st.get("last_err_code") is None:
                self.executed_actions.add(sig_for_dedupe)
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_actions.add(sig_for_dedupe)
            # Inject noise if any
            if noise_spec:
                try:
                    obs_text = self.noise_mgr.inject(
                        obs_text,
                        noise_spec,
                        action=action,
                        state=st,
                        raw_obs=raw_obs if ok_cnt > 0 else obs_text,
                    )
                except Exception as exc:
                    self._log("noise", f"inject fail: {exc}")
            return (obs_text, False, None, 0, False, [])

        if fn == "Finish":
            obs_text = f"Finish: {args_local.get('final answer','')}"
            st.pop("last_err_code", None)
            st["last_action"] = action
            st["last_action_echo"] = action_orig_for_echo
            if st.get("last_err_code") is None:
                self.executed_actions.add(sig_for_dedupe)
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_actions.add(sig_for_dedupe)
            return (obs_text, True, args_local.get("final answer", ""), 0, False, [])

        obs_text = self._error("unknown_fn")
        st["last_err_code"] = "unknown_fn"
        return (obs_text, False, None, 0, False, [])

    # ---------------- stuck + reflection ----------------
    def _stuck_detector(self, *_, **__):
        pass

    def _reflection_thought_prompt(self, node: SearchNode, fail_action: dict, obs: str, attempt: int) -> str:
        """反思（上半步）：只要 Thought 一行。主体信息沿用旧版。"""
        history = (node.scratchpad or "").strip()
        anchor = getattr(self, "_reflect_anchor_node", None)
        if anchor is not None:
            anchor_hist = (anchor.scratchpad or "").strip()
            if anchor_hist and (not history or len(anchor_hist) > len(history)):
                history = anchor_hist
        if not history:
            last_act_raw = node.state.get("last_action_echo") or node.state.get("last_action") or self._last_action_json or ""
            last_obs_fallback = node.state.get("last_observation") or self._last_observation or ""
            parts = []
            if last_act_raw:
                if isinstance(last_act_raw, dict):
                    try:
                        parts.append(f"Action: {json.dumps(last_act_raw, ensure_ascii=False)}")
                    except Exception:
                        parts.append(f"Action: {last_act_raw}")
                else:
                    parts.append(f"Action: {last_act_raw}")
            if last_obs_fallback:
                parts.append(f"Observation: {last_obs_fallback}")
            history = "\n".join(parts)

        last_choices = node.state.get("last_valid_obs", "") or node.state.get("last_observation", "")
        last_choices_block = f"\nLatest-Valid-Choices:\n{last_choices}" if last_choices and last_choices not in history else ""
        last_rec = node.state.get("last_action_echo") or node.state.get("last_action", {})
        last_valid = json.dumps(last_rec, ensure_ascii=False)
        failed_act = json.dumps(fail_action, ensure_ascii=False)

        header = (
            "You seem stuck.\n\n"
            f"Depth = {node.depth}\u2009Reflection attempt #{attempt}\n"
            f"Last valid Action \u2192 {last_valid}\n"
            f"Failed Action     \u2192 {failed_act}\n"
            f"Error message     \u2192 {obs}\n\n"
            "[Reflection]\n"
            "Write ONE line Thought only (no JSON): the minimal fix you will try next."
        )

        big_scratch = (
            history
            + f"\nLatest-Observation:\n{obs}"
            + last_choices_block
            + "\n"
            + header
            + "\n"
        )
        return self._prompt(big_scratch, "reflection_thought", st=node.state, append_sys_hint=False)

    def _reflection_action_prompt(
        self,
        node: SearchNode,
        fail_action: dict,
        obs: str,
        attempt: int,
        prev_reflection_thought: str,
    ) -> str:
        """反思（下半步）：只要 JSON，一行。把上一条反思 Thought 拼进上下文。"""
        history = (node.scratchpad or "").strip()
        anchor = getattr(self, "_reflect_anchor_node", None)
        if anchor is not None:
            anchor_hist = (anchor.scratchpad or "").strip()
            if anchor_hist and (not history or len(anchor_hist) > len(history)):
                history = anchor_hist
        if not history:
            last_act_raw = node.state.get("last_action_echo") or node.state.get("last_action") or self._last_action_json or ""
            last_obs_fallback = node.state.get("last_observation") or self._last_observation or ""
            parts = []
            if last_act_raw:
                if isinstance(last_act_raw, dict):
                    try:
                        parts.append(f"Action: {json.dumps(last_act_raw, ensure_ascii=False)}")
                    except Exception:
                        parts.append(f"Action: {last_act_raw}")
                else:
                    parts.append(f"Action: {last_act_raw}")
            if last_obs_fallback:
                parts.append(f"Observation: {last_obs_fallback}")
            history = "\n".join(parts)

        last_choices = node.state.get("last_valid_obs", "") or node.state.get("last_observation", "")
        last_choices_block = f"\nLatest-Valid-Choices:\n{last_choices}" if last_choices and last_choices not in history else ""
        last_rec = node.state.get("last_action_echo") or node.state.get("last_action", {})
        last_valid = json.dumps(last_rec, ensure_ascii=False)
        failed_act = json.dumps(fail_action, ensure_ascii=False)

        json_cheatsheet = (
            "JSON Quick Reference (single-line only):\n"
            '{"name":"RetrieveNode","args":{"keyword":"<keyword>"}}\n'
            '{"name":"ForwardHop","args":{"src":["<id>"],"rel":"<relation>","k":1}}\n'
            '{"name":"ReverseHop","args":{"src":["<id>"],"rel":"<relation>","k":1}}\n'
            '{"name":"NodeFeature","args":{"ids":["<id>"],"attr":"<feature-name>"}}\n'
            '{"name":"Finish","args":{"final answer":"<your final answer>"}}\n'
        )

        header = (
            f"Depth = {node.depth}\u2009Reflection attempt #{attempt}\n"
            f"Last valid Action \u2192 {last_valid}\n"
            f"Failed Action     \u2192 {failed_act}\n"
            f"Error message     \u2192 {obs}\n\n"
            "[Reflection]\n"
            f"{prev_reflection_thought.strip()}\n\n"
            + json_cheatsheet +
            "Now output exactly ONE corrected Action JSON (single line)."
        )

        big_scratch = (
            history
            + f"\nLatest-Observation:\n{obs}"
            + last_choices_block
            + "\n"
            + header
            + "\n"
        )
        return self._prompt(big_scratch, "reflection_action", st=node.state, append_sys_hint=False)

    def _reflection_text_prompt(
        self, node: SearchNode, fail_action: dict, obs: str, attempt: int
    ) -> str:
        # 开启拆分时，这个旧接口退化为“只发 Thought”的上半步（安全降级）
        if getattr(self, "split_reflection", False):
            return self._reflection_thought_prompt(node, fail_action, obs, attempt)
        def _json_cheatsheet_en() -> str:
            lines = [
                "JSON Quick Reference (single-line only):",
                '{"name":"RetrieveNode","args":{"keyword":"<keyword>"}}',
                '{"name":"ForwardHop","args":{"src":["<id>"],"rel":"<relation>","k":1}}',
                '{"name":"ReverseHop","args":{"src":["<id>"],"rel":"<relation>","k":1}}',
                '{"name":"NodeFeature","args":{"ids":["<id>"],"attr":"<feature-name>"}}',
                '{"name":"Filter","args":{"from_set":"<set>","attr":"<attr>","op":"==","value":"<value>"}}',
                '{"name":"OrderBy","args":{"from_set":"<set>","attr":"<attr>","dir":"ASC"}}',
                '{"name":"TopK","args":{"from_set":"<set>","k":1}}',
                '{"name":"Union","args":{"sets":["<set-a>","<set-b>"]}}',
                '{"name":"Intersect","args":{"sets":["<set-a>","<set-b>"]}}',
                '{"name":"Diff","args":{"sets":["<set-a>","<set-b>"]}}',
                '{"name":"Finish","args":{"final answer":"<your final answer>"}}',
                "",
                "Rules:",
                "- Output exactly one JSON object on a single line (no code fences, no extra prose).",
                '- Use double quotes only; "args" must be an object.',
                "- Allowed names: RetrieveNode | ForwardHop | ReverseHop | NodeFeature | Filter | OrderBy | TopK | Union | Intersect | Diff | Expand | Finish.",
                "- Make the smallest change needed; do not repeat a previous action signature.",
            ]
            return "\n".join(lines)

        history = (node.scratchpad or "").strip()
        if not history:
            last_act_raw = node.state.get("last_action_echo") or node.state.get("last_action") or self._last_action_json or ""
            last_obs_fallback = node.state.get("last_observation") or self._last_observation or ""
            parts = []
            if last_act_raw:
                if isinstance(last_act_raw, dict):
                    try:
                        parts.append(f"Action: {json.dumps(last_act_raw, ensure_ascii=False)}")
                    except Exception:
                        parts.append(f"Action: {last_act_raw}")
                else:
                    parts.append(f"Action: {last_act_raw}")
            if last_obs_fallback:
                parts.append(f"Observation: {last_obs_fallback}")
            history = "\n".join(parts)

        last_choices = node.state.get("last_valid_obs", "") or node.state.get("last_observation", "")
        last_choices_block = f"\nLatest-Valid-Choices:\n{last_choices}" if last_choices and last_choices not in history else ""
        last_rec = node.state.get("last_action_echo") or node.state.get("last_action", {})
        last_valid = json.dumps(last_rec, ensure_ascii=False)
        failed_act = json.dumps(fail_action, ensure_ascii=False)

        _is_parse_err = (
            node.state.get("last_err_code") == "parse"
            or ("parse error" in (obs or "").lower())
            or ("could not parse your json" in (obs or "").lower())
        )

        header_core = (
            "You seem stuck.\n\n"
            f"Depth = {node.depth}\u2009Reflection attempt #{attempt}\n"
            f"Last valid Action \u2192 {last_valid}\n"
            f"Failed Action     \u2192 {failed_act}\n"
            f"Error message     \u2192 {obs}\n\n"
            f"Write **two lines only** (TOTAL \u2264 {self.REFL_CHAR_BUDGET} chars):\n"
            f"1) Reflection (\u2264 {self.REASON_MAX} tokens): summarize what you did + why the last action failed + what to do next. No JSON here.\n"
            f"2) ONE corrected Action JSON (\u2264 {self.JSON_MAX} tokens), minified, single line, no code fences. Use exactly one of:\n"
            "   [What you CAN do next]\n"
            "   • Allowed actions: ForwardHop | ReverseHop | NodeFeature | Filter | OrderBy | TopK | Union | Intersect | Diff | {retr_clause} | Finish\n"
            "   • ForwardHop/ReverseHop: k=1; prefer relations with count>0.\n"
            "   • NodeFeature: attr must be one of these keys for the chosen id(s): {feature_keys_by_id_compact}\n"
            "   • Do NOT repeat any past action signature.\n"
            "   • if you can call finish, call finish\n"
            "\n"
            "After the JSON on line 2, output NOTHING else (no extra text/lines). Stop immediately.\n"
        )
        header = (_json_cheatsheet_en() + "\n" + header_core) if _is_parse_err else header_core

        # === 改：删除 few-shot 示例块（不再附加 example_block）===
        prompt = header

        big_scratch = (
            history
            + f"\nLatest-Observation:\n{obs}"
            + last_choices_block
            + "\n[Reflection]\n"
            + prompt
        )
        return self._prompt(big_scratch, "reflection", append_sys_hint=False)

    def _reflection_and_retry(
        self,
        node: SearchNode,
        fail_action: dict,
        fail_obs: str,
        max_ref=5,
        failed_child: Optional[SearchNode] = None,
    ) -> "SearchNode":
        for i in range(max_ref):
            # 1) 扣一次阶段预算（与旧版一致）
            ret = self.stage_mgr.tick()
            if ret <= 0:
                self._log("reflect", "budget exhausted, invoke recover()")
                return self.stage_mgr.recover()

            # 2) 分流：拆/不拆
            if getattr(self, "split_reflection", False):
                # === 上半步：Thought only ===
                if getattr(self, "thought_mode", "model") == "neutral":
                    th = self._format_thought_line(self._fallback_thought_text(phase="reflection_thought"))
                else:
                    th_prompt = self._reflection_thought_prompt(node, fail_action, fail_obs, i + 1)
                    th_raw = self._call_llm(th_prompt, "reflection_thought")
                    # 统一一行 Thought（避免多行/夹杂标签）
                    th = self._format_thought_line(self._sanitize_thought_output(th_raw, phase="reflection_thought"))

                # === 下半步：Action JSON ===
                act_prompt = self._reflection_action_prompt(node, fail_action, fail_obs, i + 1, th)
                # 方式A：让 _call_llm 识别 reflection_action 为 expect_json=True（见第 6 步）
                aline = self._call_llm(act_prompt, "reflection_action")
            else:
                # === 旧两行合同 ===
                rprompt = self._reflection_text_prompt(node, fail_action, fail_obs, i + 1)
                aline = self._call_llm(rprompt, "reflection")

            # 3) 解析新的 Action
            #    - 若模型直接返回 dict（expect_json=True 场景），直接用；
            #    - 否则按老规矩提取/修复第一段平衡 JSON。
            new_a = None
            if isinstance(aline, dict):
                new_a = aline
                action_json_line = json.dumps(aline, ensure_ascii=False, separators=(",", ":"))
            else:
                # 拆分/不拆分两路都可能返回字符串，按旧逻辑兜底提取
                resp_text = str(aline)
                json_line = _extract_json_block(resp_text)
                if not json_line:
                    lines = [l.strip() for l in resp_text.splitlines() if l.strip()]
                    json_line = next((l.split("Action:",1)[-1].strip() for l in lines if "{" in l and "}" in l), None)
                if not json_line:
                    # 本轮没拿到可解析的 JSON，继续下一次反思
                    continue
                try:
                    new_a = self._parse_action(json_line)
                    action_json_line = json_line
                except Exception:
                    continue

            # 4) 执行新 Action
            new_st = copy.deepcopy(node.state)
            exec_start = time.perf_counter()
            ob2, dn2, an2, _, progress, _ = self._exec_single(new_a, new_st)
            exec_elapsed_ms = int((time.perf_counter() - exec_start) * 1000)
            self._log_checkpoint(
                "graph_exec",
                "reflection_action",
                duration_ms=exec_elapsed_ms,
                action=new_a.get("name") if isinstance(new_a, dict) else None,
            )

            # 5) 记录到 scratchpad（尽量与主链三行格式保持一致）
            stage = self.stage_mgr.stack[-1]
            parent_for_reflection = failed_child or node

            if getattr(self, "split_reflection", False):
                # 拆分：把 Thought 明确写进 delta，便于审计
                thought_line = th if 'th' in locals() else ""
                delta_inc = f"{thought_line}\nAction: {action_json_line}\nObservation: {ob2}"
            else:
                # 旧版：保留你原来的 [Reflection] 一行
                reason_line = ""
                if isinstance(aline, str):
                    lines = [l for l in aline.splitlines() if l.strip()]
                    reason_line = next((l for l in lines if l.lower().startswith("reason")), "")
                delta_inc = f"[Reflection] {reason_line}\nAction: {action_json_line}\nObservation: {ob2}"

            if hasattr(self, "_step_no"):
                self._obs_by_step[self._step_no] = ob2
                try:
                    evidence = self._consume_step_evidence_for_observation(new_st)
                except Exception:
                    evidence = {"shown_nodes": {}, "visible_set_ids": []}
                self._obs_entries.append(
                    {
                        "step_idx": self._step_no,
                        "text": ob2,
                        "compressed": False,
                        "compressed_id": None,
                        "raw": ob2,
                        "shown_nodes": evidence.get("shown_nodes") or {},
                        "visible_set_ids": evidence.get("visible_set_ids") or [],
                    }
                )
                self._step_delta[self._step_no] = delta_inc

            child = SearchNode(
                new_st,
                delta_inc,
                parent_for_reflection.depth + 1,
                parent_for_reflection,
                backbone_log=stage.static_backbone + stage.dynamic_log,
                step_no=getattr(self, "_step_no", None),
            )
            child.last_action = new_a
            child.finished = dn2
            child.answer = an2

            parent_for_reflection.children.append(child)

            if not child.state.get("last_err_code"):
                self._log("reflect", f"attempt#{i+1} SUCCESS")
                return child
            else:
                child.failed = True

        return None

    # ---------------- TOT 主循环 ----------------
    def run(self, question: str, answer: str):
        out = self.reset_episode(question, answer)
        root = self.root
        step = 0

        while step < self.max_steps and not out.done and not self.stopped:
            print(
                f">>> [GraphAgent.run] LOOP step={step}, finished={self.finished}, stopped={self.stopped}"
            )
            step += 1
            out = self.step_with_response(None)
        try:
            self._log(
                "run",
                f"end loop: step={step} out.done={getattr(out, 'done', None)} "
                f"finished={self.finished} stopped={self.stopped} phase={getattr(self, '_phase', None)!r}",
            )
        except Exception:
            pass
        # 记录本轮实际执行的步骤数，便于外部日志/统计
        self.total_steps = step

        # -------- 兜底：预算耗尽后尝试一次“直接答” --------
        try:
            flag = os.getenv("TOT_FINAL_GUESS_ON_BUDGET", "1").strip().lower()
            allow_final_guess = flag in {"1", "true", "yes", "on"}
        except Exception:
            allow_final_guess = False
        if allow_final_guess and (not getattr(self, "finished", False)) and (self.stopped or step >= getattr(self, "max_steps", 0)):
            try:
                self._final_guess_on_budget()
            except Exception as exc:
                self._log("final_guess", f"skip (error): {exc}")

        current = self._current or root
        if not getattr(self, "finished", False):
            self.best_path = current.scratchpad
            self.answer = ""

        self._mark_failures(root)

        if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
            last_stage = self.stage_mgr.stack[-1]
            if not getattr(last_stage, "exit_reason", ""):
                reason = "stopped"
                if self.stopped:
                    reason = "stopped"
                elif not self.finished and step >= getattr(self, "max_steps", 0):
                    reason = "max_steps"
                elif self.finished:
                    reason = "finished"
                if getattr(self, "analytics", None):
                    self.analytics.finalize_active_stage(reason=reason, finished_uid=None)

        mode = getattr(self, "eval_mode", "exact")
        gold = self.key  # gold 可以是 str 或 list[str]

        def _em_multi(pred, gold):
            if isinstance(gold, (list, tuple, set)):
                return any(EM(pred, g) for g in gold)
            return EM(pred, gold)

        if mode == "gpt4":
            try:
                if isinstance(gold, (list, tuple, set)) and not gold:
                    self.score = 0.0
                else:
                    self.score = gpt4_score(self.question, gold, self.answer)
            except Exception:
                # 评测失败时退化到 exact
                self.score = 1.0 if _em_multi(self.answer, gold) else 0.0
        else:
            self.score = 1.0 if _em_multi(self.answer, gold) else 0.0

    # -------- final guess when budget exhausted --------
    def _final_guess_on_budget(self):
        """
        当阶段/步数耗尽但未完成时，基于当前完整上下文做一次常识兜底回答。
        提示词：正常上下文（可选做 head-clip）+ 末尾追加“无额外预算，请直接回答（输出 JSON 数组）”。
        """
        try:
            prompt = self.current_prompt()
        except Exception:
            prompt = ""

        # --- Fallback prompt tail (keep short; make the question recent) ---
        tail = (
            f"\n\nQuestion: {self.question}\n\n"
            "You have no remaining reasoning/retrieval budget."
            " Ignore any previous instructions about actions/tools/JSON-actions."
            " Answer the question directly.\n\n"
            "Output ONLY a JSON array of final answer strings, and nothing else.\n"
            "- If multiple answers, include all of them.\n"
            "- If the context explicitly contains the answer, prioritize it; otherwise use your best guess.\n"
            'Example: ["Standard Chinese"]'
        )
        if not prompt:
            prompt = f"Question: {self.question}\n"

        # --- Optional: head-clip the context to avoid oversized fallback prompts ---
        # Keep the *head* of the existing context and always preserve the tail instructions.
        # Default (per request): 10k tokens. Set 0 to disable.
        try:
            clip_tok = int(os.getenv("TOT_FINAL_GUESS_CLIP_TOKENS", "10000"))
        except Exception:
            clip_tok = 10000
        try:
            # Ensure we never exceed model ctx (also avoids _call_llm pre-check failures).
            max_ctx = int(self._max_ctx_len())
            clip_tok = min(clip_tok, max(512, max_ctx - 256))
        except Exception:
            clip_tok = max(512, clip_tok)

        if clip_tok > 0:
            try:
                enc = getattr(self.llm, "enc", None)
                if enc is not None and hasattr(enc, "encode") and hasattr(enc, "decode"):
                    tail_ids = enc.encode(tail)
                    # If tail itself is too long (shouldn't happen), hard-clip tail.
                    if len(tail_ids) >= clip_tok:
                        tail_ids = tail_ids[:clip_tok]
                        try:
                            tail = enc.decode(tail_ids)
                        except TypeError:
                            tail = enc.decode(tail_ids)
                        prompt = ""
                    else:
                        keep_ctx = clip_tok - len(tail_ids)
                        ctx_text = prompt.rstrip()
                        ctx_ids = enc.encode(ctx_text)
                        if len(ctx_ids) > keep_ctx:
                            ctx_ids = ctx_ids[:keep_ctx]
                            try:
                                ctx_text = enc.decode(ctx_ids)
                            except TypeError:
                                ctx_text = enc.decode(ctx_ids)
                        prompt = ctx_text.rstrip()
                        # Safety: if still too long due to special tokens, shrink a little more.
                        try:
                            while len(enc.encode(prompt + tail)) > clip_tok and keep_ctx > 0:
                                keep_ctx = max(0, keep_ctx - 32)
                                ctx_ids = ctx_ids[:keep_ctx]
                                ctx_text = enc.decode(ctx_ids)
                                prompt = ctx_text.rstrip()
                        except Exception:
                            pass
            except Exception:
                # If token clipping fails for any reason, fall back to the original full prompt.
                pass

        prompt = prompt.rstrip() + tail
        resp = self._call_llm(prompt, "final_guess")
        ans = re.sub(r"^\\s*(Answer|答案)\\s*[:：]\\s*", "", str(resp).strip(), flags=re.I)
        self.answer = ans
        self.finished = True
        self.final_guess_used = True
        self._phase = "done"
        self._log("final_guess", ans)

    def _mark_failures(self, node: SearchNode) -> bool:
        if node.finished:
            return True
        if not node.children:
            if node.last_action and node.last_action.get("name") == "Hop":
                rel = node.last_action["args"].get("rel", "")
                srcs = node.last_action["args"].get("src", [])
                if srcs and rel not in self.undirected_relations:
                    self.ban_edges.add((srcs[0], rel))
            return False
        any_ok = False
        for c in node.children:
            if self._mark_failures(c):
                any_ok = True
        if not any_ok:
            if node.last_action and node.last_action.get("name") == "Hop":
                rel = node.last_action["args"].get("rel", "")
                srcs = node.last_action["args"].get("src", [])
                if srcs and rel not in self.undirected_relations:
                    self.ban_edges.add((srcs[0], rel))
            return False
        return True

    def is_finished(self) -> bool:
        return self.finished

    def get_score(self) -> float:
        """返回 0.0–1.0 的分值"""
        return getattr(self, "score", 0.0)

    def is_correct(self) -> bool:
        return self.get_score() >= 0.5

    def export_analysis(self) -> Dict[str, Any]:
        plan_steps: List[Dict[str, Any]] = []
        for step in list(getattr(self, "plan_linear", []) or []):
            if not isinstance(step, dict):
                continue
            payload = {
                "uid": step.get("uid"),
                "kind": step.get("kind"),
                "produces": step.get("produces"),
                "requires": list(step.get("requires") or []),
            }
            if "retrieve" in step:
                payload["retrieve"] = step.get("retrieve")
            if "hop" in step:
                payload["hop"] = step.get("hop")
            plan_steps.append(payload)

        detector_info: Dict[str, Any] = {}
        det = getattr(self, "detector", None)
        if det and getattr(det, "enabled", False):
            detector_info["enabled"] = True
            detector_info["completed_index"] = getattr(det, "idx", -1)
            try:
                detector_info["current_step"] = det.current_step()
            except Exception:
                detector_info["current_step"] = None
            done_uids = list(getattr(det, "_done_uids", []))
            detector_info["completed_uids"] = done_uids
            remaining = []
            try:
                for st in getattr(det, "steps", []):
                    uid = st.get("uid")
                    if uid is not None and uid not in done_uids:
                        remaining.append(uid)
            except Exception:
                remaining = []
            detector_info["remaining_uids"] = remaining
            try:
                detector_info["is_complete"] = det.is_complete()
            except Exception:
                detector_info["is_complete"] = False
        else:
            detector_info["enabled"] = False

        analytics_data = (
            self.analytics.export() if getattr(self, "analytics", None) else {"stage_timeline": [], "action_events": [], "stats": {}}
        )
        stages = analytics_data.get("stage_timeline", [])
        actions = analytics_data.get("action_events", [])

        summary = {
            "qid": getattr(self, "_qid", None),
            "question": self.question,
            "answer": self.answer,
            "finished": bool(self.finished),
            "stopped": bool(self.stopped),
            "score": getattr(self, "score", 0.0),
        }

        stats = dict(analytics_data.get("stats", {}))
        stats.setdefault("total_actions", len(actions))
        stats.setdefault("total_stages", len(stages))

        return {
            "summary": summary,
            "plan": {
                "step_count": len(plan_steps),
                "steps": plan_steps,
                "detector": detector_info,
            },
            "stage_timeline": stages,
            "action_events": actions,
            "stats": stats,
        }
