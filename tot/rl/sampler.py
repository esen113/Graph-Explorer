# -*- coding: utf-8 -*-
"""
Phase 1 sampler: Env <-> generation loop with mirrored rewards + unified buffer items.

提供三个对外主类/函数：
  - EnvCursor：驱动同一个 TotEnv，负责 reset/step 与相位管理（thought/action/reflection）
  - PromptProvider：批量拿 PromptItem（只编码，不推进 env）
  - RewardComputer：把响应文本喂回 env.step()、做“只罚出错步”的奖励整形，并生成 Experience；
                    若当前为 action，则把同一份 final_reward 镜像给上一条 thought（队列记账）。
此外还提供：
  - encode_query()：显式返回 (input_ids, attention_mask)
  - generate_for_batch()：统一使用 actor_pretrained.generate(..., attention_mask=...) 逐条生成

注意：
  - 本模块 **不做任何优化更新**，仅产出 Experience 以供后续 Phase 使用。
  - ★ 已按需求增强：step_logs 中包含 prompt_full / response_text（完整）/ next_state_full /
    奖励细分（raw/penalty/final）与 token 计数，用于“一步一个文件”的训练日志落盘。
"""

from __future__ import annotations
import os
import hashlib

from dataclasses import dataclass
import re
from typing import List, Tuple, Optional, Dict, Any, Callable

import torch
from transformers import PreTrainedTokenizerBase

# 统一样本结构
from tot.rl.buffer import Experience, pack_experience


# ========================= Small data carriers ========================= #

@dataclass
class PromptItem:
    """一个待生成的提示项（来自当前 env 的 obs），已编码为 1D ids 与 1D attention。"""
    qid: int
    phase: str
    prompt_ids: torch.Tensor      # [L], long, 1D
    prompt_attn: torch.Tensor     # [L], long, 1D


@dataclass
class ResponseItem:
    """（可选）记录生成结果（Phase 1 不强制使用）。"""
    qid: int
    phase: str
    resp_ids: torch.Tensor        # [R], long, 1D (newly generated)
    resp_text: str
    info_before: Dict[str, Any]
    info_after: Dict[str, Any]


# ========================= Encoding / Generation ========================= #

def _ensure_pad_id(tok: PreTrainedTokenizerBase) -> int:
    if tok.pad_token_id is not None:
        return int(tok.pad_token_id)
    if tok.eos_token_id is not None:
        return int(tok.eos_token_id)
    return 0


def _collect_eos_ids(tok: PreTrainedTokenizerBase) -> list[int]:
    ids: list[int] = []
    if getattr(tok, "eos_token_id", None) is not None:
        ids.append(int(tok.eos_token_id))
    # Llama-3/3.1 chat 终止符
    try:
        eot = tok.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot, int) and eot >= 0:
            if eot not in ids:
                ids.append(eot)
    except Exception:
        pass
    return [i for i in ids if i is not None]


_PRE_CHAT_MARKERS = (
    "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|begin_of_text|>",  # Llama-3/3.1 常见
    "<|im_start|>", "<|im_end|>",                              # 一些老模板系
)


def _looks_pre_templated_chat(text: str) -> bool:
    if not isinstance(text, str):
        return False
    for m in _PRE_CHAT_MARKERS:
        if m in text:
            return True
    return False


def encode_query(
    obs: str,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    *,
    chat_mode: str = "auto",                  # "auto"（有模板就用）|"on"|"off"
    chat_helper: Optional[Any] = None,        # 若给出且含 build_query_ids，则优先使用
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    把环境给的 obs 编码为 (input_ids_1D, attention_mask_1D)，显式计算 attention_mask。
    - 当 chat_mode in {"auto","on"} 时，优先套 chat 模板（chat_helper > tokenizer）。
    - 返回均为 1D 张量；不做任何裁剪/截断（ChatHFWrapper 内部可做滑窗）。
    """
    def has_template(tk: PreTrainedTokenizerBase) -> bool:
        return hasattr(tk, "apply_chat_template")

    pre_chat = _looks_pre_templated_chat(obs)
    use_chat = ((chat_mode == "on") or (chat_mode == "auto" and has_template(tokenizer))) and (not pre_chat)

    # === 调试：看到到底走没走 chat 分支 ===
    if os.getenv("TOT_DEBUG_CHAT", "0") == "1":
        try:
            has_helper = bool(chat_helper is not None and hasattr(chat_helper, "build_query_ids"))
        except Exception:
            has_helper = False
        print(
            "[encode_query] chat_mode=%s has_helper=%s has_template=%s pre_chat=%s -> use_chat=%s"
            % (str(chat_mode), has_helper, bool(has_template(tokenizer)), bool(pre_chat), bool(use_chat))
        )

    if use_chat:
        msgs = [{"role": "user", "content": obs}]
        if chat_helper is not None and hasattr(chat_helper, "build_query_ids"):
            ids = chat_helper.build_query_ids(msgs, device=device, add_generation_prompt=True)  # [1, L]
        else:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    else:
        # ★ 分流：预模板化 → 直转；纯文本 → 加特殊符
        if pre_chat:
            ids = tokenizer(obs, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        else:
            ids = tokenizer(obs, return_tensors="pt", add_special_tokens=True).input_ids.to(device)

    ids = ids[0]  # 1D
    # ★ 关键：统一全 1，避免 pad==eos 把 prompt 中的 eot/eos 位置屏蔽掉
    attn = torch.ones_like(ids, dtype=torch.long)
    return ids, attn


def generate_for_batch(
    actor_pretrained,                              # 建议传 actor.pretrained_model（底座）
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    prompts: List[PromptItem],
    *,
    max_new_thought: int = 64,
    max_new_action: int = 128,
    max_new_reflection: int = 192,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> List[Tuple[torch.Tensor, str]]:
    """
    逐条生成，每条返回 (resp_ids_1D, resp_text)。
    - **显式传入 attention_mask**，规避 pad==eos 引发的不稳定。
    - 生成长度按 phase 选择。
    """
    outs: List[Tuple[torch.Tensor, str]] = []
    # NEW: generation must run in eval() to disable dropout
    was_training = bool(getattr(actor_pretrained, "training", False))
    actor_pretrained.eval()

    def _phase_len(ph: str) -> int:
        if ph == "thought":
            return max_new_thought
        if ph == "reflection_thought":
            return max_new_reflection
        if ph == "reflection_action":
            return max_new_action
        return max_new_action  # 默认视作 action

    eos_ids = _collect_eos_ids(tokenizer)
    try:
        for it in prompts:
            with torch.no_grad():
                try:
                    out = actor_pretrained.generate(
                        input_ids=it.prompt_ids.unsqueeze(0).to(device),
                        attention_mask=it.prompt_attn.unsqueeze(0).to(device),
                        max_new_tokens=_phase_len(it.phase),
                        do_sample=True,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        pad_token_id=_ensure_pad_id(tokenizer),
                        eos_token_id=(eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else tokenizer.eos_token_id)),
                        use_cache=True,
                    )
                except TypeError:
                    # 兼容老版 transformers 不接受 list 的情况
                    out = actor_pretrained.generate(
                        input_ids=it.prompt_ids.unsqueeze(0).to(device),
                        attention_mask=it.prompt_attn.unsqueeze(0).to(device),
                        max_new_tokens=_phase_len(it.phase),
                        do_sample=True,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        pad_token_id=_ensure_pad_id(tokenizer),
                        eos_token_id=(eos_ids[0] if eos_ids else tokenizer.eos_token_id),
                        use_cache=True,
                    )
            resp_ids = out[0, it.prompt_ids.size(0):].detach()  # 1D
            resp_text = tokenizer.decode(resp_ids, skip_special_tokens=True)
            outs.append((resp_ids, resp_text))
    finally:
        if was_training:
            actor_pretrained.train()
    return outs


# ========================= Environment cursor & sampler ========================= #

class EnvCursor:
    """
    驱动单个 TotEnv 实例，维护“上一条 thought”的镜像奖励队列。
    用法：
      cursor = EnvCursor(env, tokenizer, chat_helper, chat_mode="auto", device=device)
      item = cursor.next_prompt()         # 只编码，不推进 env
      cursor.step_with_response_text(txt) # 把响应回灌 env
    """
    def __init__(
        self,
        env: Any,  # TotEnv
        tokenizer: PreTrainedTokenizerBase,
        chat_helper: Optional[Any],
        *,
        chat_mode: str = "auto",
        device: Optional[torch.device] = None,
        sample_mode: str = "epoch",   # NEW: "epoch" | "sequence" | "random"
        next_qa_fn: Optional[Callable[[], Tuple[str, str, Optional[str]]]] = None,
    ):
        self.env = env
        self.tok = tokenizer
        self.chat_helper = chat_helper
        self.chat_mode = chat_mode
        self.sample_mode = str(sample_mode)
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.next_qa_fn = next_qa_fn if callable(next_qa_fn) else None

        # 初始化一个 episode
        if self.next_qa_fn is not None:
            q_init, a_init, qid_init = self.next_qa_fn()
            self.obs, _, self.done, self.info = self.env.reset(
                question=q_init, answer=a_init, qid=qid_init
            )
        else:
            self.obs, _, self.done, self.info = self.env.reset(sample=self.sample_mode)
        self.qid_counter = 0

        # thought → action 镜像奖励队列：[(qid, prompt_ids, resp_ids)]
        self.prev_thought_queue: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        # NEW: reflection_thought → reflection_action 镜像队列
        self.prev_reflection_queue: List[Tuple[int, torch.Tensor, torch.Tensor]] = []

    # ---- internal helpers ----
    def _encode_current_obs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return encode_query(
            self.obs, self.tok, self.device, chat_mode=self.chat_mode, chat_helper=self.chat_helper
        )

    # ---- public API ----
    def next_prompt(self) -> PromptItem:
        """取当前 obs 的编码，形成 PromptItem（不推进 env）。"""
        phase = self.info.get("phase", "action")
        prompt_ids, prompt_attn = self._encode_current_obs()
        self.qid_counter += 1
        return PromptItem(
            qid=self.qid_counter,
            phase=phase,
            prompt_ids=prompt_ids,
            prompt_attn=prompt_attn,
        )

    def step_with_response_text(self, resp_text: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        """把响应文本喂回 env.step，返回下一轮状态（并更新内部游标）。"""
        next_obs, r, done, info = self.env.step(resp_text)
        self.obs, self.done, self.info = next_obs, done, info
        return next_obs, float(r), bool(done), dict(info)

    def on_episode_end_if_any(self):
        """若已终局，自动 reset 并清空镜像奖励队列。"""
        if self.done:
            if self.next_qa_fn is not None:
                q_next, a_next, qid_next = self.next_qa_fn()
                self.obs, _, self.done, self.info = self.env.reset(
                    question=q_next, answer=a_next, qid=qid_next
                )
            else:
                self.obs, _, self.done, self.info = self.env.reset(sample=self.sample_mode)
            self.prev_thought_queue.clear()
            self.prev_reflection_queue.clear()


class PromptProvider:
    """
    批量拿 B 个 PromptItem（**只编码**；不推进 env），串行滚动一个 env。
    典型用法：
        items = provider.next_batch(B)
        # 然后用 generate_for_batch 生成，再交给 RewardComputer.score_and_advance
    """
    def __init__(self, cursor: EnvCursor):
        self.cursor = cursor

    def next_batch(self, batch_size: int) -> List[PromptItem]:
        items: List[PromptItem] = []
        for _ in range(int(batch_size)):
            items.append(self.cursor.next_prompt())
        return items


# ---------- 小工具（日志可读性） ----------
def _maybe_trunc(s: str, max_chars: int, mark: str = " …[truncated]") -> str:
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    if not max_chars or max_chars <= 0:
        return s
    return s if len(s) <= max_chars else (s[:max_chars] + mark)

def _one_line(s: str) -> str:
    try:
        return " ".join((s or "").split())
    except Exception:
        return str(s)


# ---------- Thought sanitizer (RewardComputer‑local) ----------
_THOUGHT_START_RE = re.compile(r'(?im)^\s*thought\s*[:：]\s*(.*)$')
_THOUGHT_CUT_RE   = re.compile(
    r'(?:\n'
    r'|Action\s*[:：]'
    r'|Reflection\s*[:：]'
    r'|Observation\s*[:：]'
    r'|System\s*[:：]'
    r'|Finish\s*[:：]?'
    r'|```)',
    re.I,
)

def _sanitize_thought_only(text: str):
    """
    只保留“一行 Thought”，裁掉任何其它标签/JSON/围栏。
    返回 (sanitized_text, applied, raw_len, kept_len)
    """
    raw = "" if text is None else str(text)
    body = raw.strip()
    kept = ""
    m = _THOUGHT_START_RE.search(body)
    if m:
        kept = m.group(1).strip()
    else:
        for ln in body.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            ln = re.sub(r'^(Thought|Action|Reflection|Observation)\s*[:：]\s*', '', ln, flags=re.I)
            kept = ln.strip()
            break
    kept = _THOUGHT_CUT_RE.split(kept)[0].strip()
    if len(kept) > 2000:
        kept = kept[:2000].rstrip()
    out = "Thought: " + (kept if kept else "…")
    return out, (out != raw), len(raw), len(out)


class RewardComputer:
    """
    奖励计算与推进（Phase 1，镜像优先/以镜为准）：
      - Thought 步：不立刻写入样本，先暂存为 pending（保存已整形后的 final_reward 与完整张量）
      - Action 步：把同一份 final_reward 镜像给“上一条 thought”，写入 thought_mirror 并丢弃对应 pending；
                   同时照常写入本步 action 样本
      - Reflection_thought 步：暂存 pending_reflection，等待后续 reflection_action 镜像
      - Reflection_action 步：写入本步 action，并镜像上一条 reflection_thought
      - Episode 结束：若有 pending 尚未被配对，补写原始 thought/reflection_thought 样本（避免漏样本）
    结果：
      - experiences: List[Experience]   （以镜为主，只有在无镜可配时才回退为原始 thought）
      - stats_list : List[dict]
      - step_logs  : List[dict]         （含完整 prompt/output/reward 等）
    """
    def __init__(
        self,
        cursor: EnvCursor,
        *,
        penalty_parse: float = 0.1,
        penalty_dup_thought: float = 0.1,
        penalty_tool: float = 0.1,
        penalty_default: float = 0.1,
        penalty_reflection_mul: float = 0.4,
        penalty_enter_reflection_base: float = 0.0,
        only_if_error_for_reflection: bool = False,
        penalty_thought_contam: float = 0.08,
        terminal_fail_penalty: float = 0.3,
        terminal_success_threshold: float = 0.999,
        terminal_penalty_mode: str = "subtract",
        punish_terminal_wrong: bool = True,
        episode_recorder: Optional[Callable[[str, bool, int, int, int], None]] = None,
    ):
        self.cursor = cursor
        # 基础惩罚表
        self.penalty_default = float(penalty_default)
        self.penalty_reflection_mul = float(penalty_reflection_mul)
        self.penalty_enter_reflection_base = float(penalty_enter_reflection_base)
        self.only_if_error_for_reflection = bool(only_if_error_for_reflection)
        self.terminal_fail_penalty = float(terminal_fail_penalty)
        self.terminal_success_threshold = float(terminal_success_threshold)
        self.terminal_penalty_mode = str(terminal_penalty_mode)
        self.punish_terminal_wrong = bool(punish_terminal_wrong)
        self.penalty_map = {
            # 解析/契约类
            "parse": float(penalty_parse),
            "unknown_fn": 0.1,
            "k_too_large": 0.1,
            # 思考/重复
            "duplicate_thought": float(penalty_dup_thought),
            "duplicate_action": 0.1,
            # 流程约束
            "need_hop_after_retrieve": 0.1,
            "need_hop_chain": 0.1,
            "repeated_retrieve": 0.1,
            "repeated_keyword": 0.1,
            "retr_budget_exhausted": 0.1,
            # 图/检索类
            "not_found": 0.1,
            "id_not_retrieved": 0.1,
            "rel_unknown": 0.1,
            "invalid_node_type": 0.1,
            "no_such_neighbor": 0.1,
            "maybe_you_need_reverse": 0.1,
            "features_unknown": 0.1,
            "attr_invalid": 0.1,
            "value_missing": 0.1,
            "nodetype_keyword": 0.1,
            # 执行错误
            "tool_error": float(penalty_tool),
            # 兜底型（你新增）
            "all_src_failed": 0.04,
        }
        self.penalty_map.update({
            "thought_contamination": float(penalty_thought_contam),
        })
        # 步序号（仅用于 pretty）
        self._t_counter = 0
        # === NEW: pending thoughts/reflections（qid -> Experience），未被镜像前不写入 exps ===
        self._pending: Dict[int, Experience] = {}
        self._pending_reflection: Dict[int, Experience] = {}
        # Episode recorder callback & accumulators
        self._episode_recorder = episode_recorder
        self._ep_steps = 0
        self._ep_errs = 0
        self._ep_toks = 0
        self._ep_qid: Optional[str] = None

    # ---------------- 内部工具 ----------------

    def _apply_error_shaping(
        self, base_reward: float, info: Dict[str, Any]
    ) -> Tuple[float, float, Optional[str]]:
        """只罚当前步错误；若该步导致进入 reflection，可按规则放大/基线罚。"""
        phase_now  = str(info.get("phase") or "")
        phase_next = str(info.get("phase_after") or "")
        def _is_refl(ph: str) -> bool: return str(ph or "").startswith("reflection")
        entering_reflection = (not _is_refl(phase_now)) and _is_refl(phase_next)

        err = (info.get("last_err_code") or info.get("err_code") or None)
        p = float(self.penalty_map.get(err, self.penalty_default)) if err else 0.0

        if entering_reflection:
            if err:
                p *= float(self.penalty_reflection_mul)
            else:
                if not self.only_if_error_for_reflection:
                    p += float(self.penalty_enter_reflection_base)
        final = float(base_reward) - p
        final_err = (str(err) if err else None)

        done_after = bool(info.get("done_after", False) or info.get("finished", False))
        if self.punish_terminal_wrong and done_after:
            sc = info.get("score", None)
            try:
                sc = float(sc)
            except Exception:
                sc = None
            if sc is not None and sc < self.terminal_success_threshold:
                if self.terminal_penalty_mode == "override":
                    final = -self.terminal_fail_penalty
                else:
                    final = float(base_reward) - self.terminal_fail_penalty
                if final_err is None:
                    final_err = "final_wrong"

        return final, p, final_err

    def _flush_all_pending(self, exps_out: List[Experience], *, also_prune_queue: bool = False) -> int:
        """
        把尚未被 action 配对的 pending-thought 全部写出为“原始 thought”样本。
        如 also_prune_queue=True，则同时从 EnvCursor.prev_thought_queue 中移除这些 qid，
        避免后续 Action 仍然对同一 thought 再次镜像，造成重复样本。
        """
        if not self._pending:
            return 0
        # 先确定要刷新的 qid 集
        qids = list(self._pending.keys())
        for qid in qids:
            exps_out.append(self._pending.pop(qid))
        if also_prune_queue and getattr(self.cursor, "prev_thought_queue", None):
            qset = set(qids)
            self.cursor.prev_thought_queue = [
                (qid, p_ids, r_ids)
                for (qid, p_ids, r_ids) in self.cursor.prev_thought_queue
                if qid not in qset
            ]
        return len(qids)

    # ---------------- 主流程 ----------------

    def score_and_advance(
        self,
        prompts: List[PromptItem],
        responses: List[Tuple[torch.Tensor, str]],
        *,
        want_logs: bool = False,
        prompt_max_chars: int = 2000,
    ) -> Tuple[List[Experience], List[Dict[str, Any]], List[Dict[str, Any]]]:
        exps: List[Experience] = []
        stats_list: List[Dict[str, Any]] = []
        step_logs: List[Dict[str, Any]] = []

        tok = self.cursor.tok

        for item, (resp_ids, resp_text) in zip(prompts, responses):
            # --- 记录 chat 后端与是否使用 chat 模板（用于日志/排错） ---
            chat_backend = (
                "helper" if (self.cursor.chat_helper is not None and hasattr(self.cursor.chat_helper, "build_query_ids"))
                else ("tokenizer" if hasattr(self.cursor.tok, "apply_chat_template") else "none")
            )
            used_chat = (self.cursor.chat_mode in ("on", "auto")) and (chat_backend in ("helper", "tokenizer"))

            # 0) 步前信息（以环境相位为准）
            info_before = dict(self.cursor.info) if isinstance(self.cursor.info, dict) else {}
            stage_before = info_before.get("stage_index")
            phase_before = info_before.get("phase", item.phase)
            # 兼容老环境：若仍用 "reflection"，把它视作 "reflection_thought"
            if phase_before == "reflection":
                phase_before = "reflection_thought"

            # ★ 若进入 reflection_thought，说明可能仍有普通 thought 未被 action 配对；
            #   在进入本步逻辑前，把所有 pending-thought 作为“原始 thought”补写出来。
            if phase_before == "reflection_thought" and self._pending:
                n_flushed = self._flush_all_pending(exps, also_prune_queue=True)
                if n_flushed > 0:
                    # 控制台可读日志里不必专门打印；写在 JSONL 里更好（此处只注释）
                    pass

            try:
                prompt_text_full = tok.decode(item.prompt_ids, skip_special_tokens=True)
            except Exception:
                prompt_text_full = tok.decode(item.prompt_ids, skip_special_tokens=False)
            prompt_view = prompt_text_full if (not prompt_max_chars or len(prompt_text_full) <= prompt_max_chars) \
                          else (prompt_text_full[:prompt_max_chars] + " …[truncated]")
            prompt_text_raw = tok.decode(item.prompt_ids, skip_special_tokens=False)
            pre_chat_step = _looks_pre_templated_chat(prompt_text_raw)

            # 1) 推进环境（Thought 先清洗，阻断“顺手生成的 Action/JSON”）
            resp_text_raw = resp_text
            thought_sanitized = False
            kept_len = raw_len = 0
            if phase_before in ("thought", "reflection_thought"):
                resp_text_clean, thought_sanitized, raw_len, kept_len = _sanitize_thought_only(resp_text)
            else:
                resp_text_clean = resp_text
            next_obs, base_r, done, info_after = self.cursor.step_with_response_text(resp_text_clean)

            # 对 Thought 污染做软错误，进入 shaping
            if (phase_before in ("thought", "reflection_thought")) and thought_sanitized and kept_len < raw_len:
                info_after = dict(info_after)
                info_after.setdefault("last_err_code", "thought_contamination")

            # 2) 奖励整形
            info4shape = dict(info_after)
            info4shape["phase"] = phase_before
            info4shape["phase_after"] = info_after.get("phase")
            info4shape["done_after"] = bool(done)
            final_r, penalty, err_code = self._apply_error_shaping(base_r, info4shape)

            # Episode-level bookkeeping
            self._ep_steps += 1
            resp_tok = int(resp_ids.numel())
            self._ep_toks += resp_tok
            if err_code:
                self._ep_errs += 1
            if self._ep_qid is None:
                qid_from_info = info_after.get("dataset_qid") or info_before.get("dataset_qid")
                if qid_from_info:
                    self._ep_qid = str(qid_from_info)
                else:
                    try:
                        env = getattr(self.cursor, "env", None)
                        raw = (getattr(env, "cur_question", "") + "\n" + getattr(env, "cur_answer", "")).encode("utf-8")
                        self._ep_qid = hashlib.sha1(raw).hexdigest()[:12]
                    except Exception:
                        self._ep_qid = "unknown"

            # --- 日志标记（默认未镜像；在 action 分支里再改成 True） ---
            mirror_applied = False
            mirror_qid: Optional[int] = None
            mirror_reward = 0.0

            # 3) 打包“当前步样本”（phase 以 phase_before 为准；注意：Thought 步只构造，不立刻写）
            exp_main = pack_experience(
                qid=item.qid,
                phase=phase_before,
                prompt_ids=item.prompt_ids,
                resp_ids=resp_ids,
                tokenizer=tok,
                reward=final_r,
                extra_meta={
                    "err_code": err_code,
                    "stage": info_after.get("stage_index"),
                    "phase_after": info_after.get("phase"),
                    "done_after": bool(done),
                },
            )

            # 4) 镜像/入队/写出逻辑（以镜为准）
            if phase_before == "thought":
                # 4.1 Thought 步：只 pending + 入 thought 队列
                self._pending[item.qid] = exp_main
                self.cursor.prev_thought_queue.append((item.qid, item.prompt_ids, resp_ids))

            elif phase_before == "action":
                # 4.2 Action 步：先写 action，再镜像上一条 thought
                exps.append(exp_main)
                if self.cursor.prev_thought_queue:
                    tqid, t_prompt, t_resp = self.cursor.prev_thought_queue.pop(0)
                    exp_mirror = pack_experience(
                        qid=tqid,
                        phase="thought_mirror",
                        prompt_ids=t_prompt,
                        resp_ids=t_resp,
                        tokenizer=tok,
                        reward=final_r,
                        extra_meta={
                            "mirrored_from": item.qid,
                            "stage": info_after.get("stage_index"),
                            "done_after": bool(done),
                        },
                    )
                    exps.append(exp_mirror)
                    mirror_applied = True
                    mirror_qid = tqid
                    mirror_reward = float(final_r)
                    if tqid in self._pending:
                        del self._pending[tqid]

            elif phase_before == "reflection_thought":
                # 4.3 反思 Thought：只 pending + 入 reflection 队列
                self._pending_reflection[item.qid] = exp_main
                self.cursor.prev_reflection_queue.append((item.qid, item.prompt_ids, resp_ids))

            elif phase_before == "reflection_action":
                # 4.4 反思 Action：先写 action，再镜像上一条 reflection_thought
                exps.append(exp_main)
                if self.cursor.prev_reflection_queue:
                    tqid, t_prompt, t_resp = self.cursor.prev_reflection_queue.pop(0)
                    exp_mirror = pack_experience(
                        qid=tqid,
                        phase="reflection_thought_mirror",
                        prompt_ids=t_prompt,
                        resp_ids=t_resp,
                        tokenizer=tok,
                        reward=final_r,
                        extra_meta={
                            "mirrored_from": item.qid,
                            "stage": info_after.get("stage_index"),
                            "done_after": bool(done),
                        },
                    )
                    exps.append(exp_mirror)
                    mirror_applied = True
                    mirror_qid = tqid
                    mirror_reward = float(final_r)
                    if tqid in self._pending_reflection:
                        del self._pending_reflection[tqid]

            else:
                # 未知相位：保底写出，避免丢样本
                exps.append(exp_main)

            # 5) 记录统计
            stats_list.append(dict(
                qid=item.qid,
                phase_before=phase_before,
                phase_after=info_after.get("phase"),
                r_raw=float(base_r),
                penalty=float(penalty),
                r_final=float(final_r),
                err_code=err_code,
                stage=info_after.get("stage_index"),
                done=bool(done),
            ))

            # 6) 步级可读日志（与原版一致；仅 mirror 标记在 action 成功时为 True）
            if want_logs:
                self._t_counter = (self._t_counter + 1) if self._t_counter >= 0 else 1
                tno = int(self._t_counter)
                phase_after = info_after.get("phase")
                stage_after = info_after.get("stage_index")
                prompt_tok = int(item.prompt_ids.numel())
                hdr = (
                    f"### t={tno} | reward={float(final_r):.6f} "
                    f"| done={bool(done)} "
                    f"| phase={phase_before}→{phase_after} "
                    f"| stage={stage_before}→{stage_after} "
                    f"| err={err_code}"
                )
                pretty = "\n".join([
                    hdr,
                    "STATE:",
                    prompt_text_full,
                    "CHAT: mode=%s backend=%s used=%s" % (str(self.cursor.chat_mode), chat_backend, str(bool(used_chat))),
                    "ACTION_KIND: " + _one_line(phase_before or ""),
                    "ACTION: " + _one_line(resp_text_clean or ""),
                    *( ["THOUGHT_SANITIZE: applied=True raw_len=%d kept_len=%d" % (raw_len, kept_len)]
                       if (phase_before in ("thought", "reflection_thought") and thought_sanitized) else [] ),
                    "NEXT_STATE: " + _one_line(next_obs or ""),
                    "REWARD: raw=" + f"{float(base_r):.6f}"
                    + " penalty=" + f"{float(penalty):.6f}"
                    + " final=" + f"{float(final_r):.6f}",
                    "TOKENS: prompt=" + str(prompt_tok) + " resp=" + str(resp_tok),
                    f"MIRROR: applied={mirror_applied} thought_qid={mirror_qid} reward={mirror_reward:.6f}",
                    "-" * 80,
                ])
                chat_decision = (
                    "direct_ids" if pre_chat_step else (
                        "helper" if chat_backend == "helper" else (
                            "tokenizer" if used_chat else "none"
                        )
                    )
                )
                step_logs.append({
                    "t": tno,
                    "qid": item.qid,
                    "phase_before": phase_before,
                    "phase_after": phase_after,
                    "stage_before": stage_before,
                    "stage_after": stage_after,
                    "prompt_full": prompt_text_full,
                    "prompt_in": prompt_view,
                    "prompt_in_len": len(prompt_text_full),
                    "prompt_tokens": prompt_tok,
                    "chat_mode": str(self.cursor.chat_mode),
                    "chat_backend": chat_backend,
                    "chat_used": bool(used_chat),
                    "chat_pre_templated": bool(pre_chat_step),
                    "chat_decision": chat_decision,
                    "prompt_decoded_raw": prompt_text_raw,
                    "response_text": (resp_text_clean or "").strip(),
                    "response_text_raw": (resp_text_raw or "").strip(),
                    "response_tokens": resp_tok,
                    "next_state_full": next_obs or "",
                    "r_raw": float(base_r),
                    "penalty": float(penalty),
                    "r_final": float(final_r),
                    "err_code": err_code,
                    "done": bool(done),
                    "mirror_applied": bool(mirror_applied),
                    "mirror_qid": (int(mirror_qid) if mirror_qid is not None else None),
                    "mirror_reward": float(mirror_reward),
                    "thought_sanitized": bool(thought_sanitized) if phase_before in ("thought", "reflection_thought") else False,
                    "thought_sanitized_raw_len": (int(raw_len) if phase_before in ("thought", "reflection_thought") else None),
                    "thought_sanitized_kept_len": (int(kept_len) if phase_before in ("thought", "reflection_thought") else None),
                    # 兼容旧字段
                    "last_action_reward": float(info_after.get("last_action_reward", mirror_reward if mirror_applied else 0.0)),
                    "mirrored_reward_for_last_thought": float(info_after.get("mirrored_reward_for_last_thought", mirror_reward if mirror_applied else 0.0)),
                    "pretty": pretty,
                })

            # 7) 终局：reset 前，把所有未被 action 配对的 pending（两类）补写出来并清理队列
            if done:
                if self._episode_recorder is not None:
                    qid_for_cb = self._ep_qid or "unknown"
                    try:
                        score_val = float(info_after.get("score", 0.0))
                    except Exception:
                        score_val = 0.0
                    passed = bool(score_val >= float(self.terminal_success_threshold))
                    self._episode_recorder(qid_for_cb, passed, int(self._ep_steps), int(self._ep_errs), int(self._ep_toks))
                self._ep_steps = 0
                self._ep_errs = 0
                self._ep_toks = 0
                self._ep_qid = None
                if self._pending:
                    self._flush_all_pending(exps, also_prune_queue=True)
                if self._pending_reflection:
                    for qid, exp in list(self._pending_reflection.items()):
                        exps.append(self._pending_reflection.pop(qid))
                    self.cursor.prev_reflection_queue.clear()
                self.cursor.on_episode_end_if_any()
                self._t_counter = 0

        return exps, stats_list, step_logs
__all__ = [
    "PromptItem",
    "ResponseItem",
    "EnvCursor",
    "PromptProvider",
    "RewardComputer",
    "encode_query",
    "generate_for_batch",
]

