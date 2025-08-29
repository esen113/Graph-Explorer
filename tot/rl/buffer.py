# -*- coding: utf-8 -*-
"""
Unified buffer items for ToT online sampling (Phase 1).
- A single Experience = one bandit step (prompt -> response -> sample-level reward).
- Shapes are 1D for all sequence tensors to make later per-token operations simple.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional

import torch
from transformers import PreTrainedTokenizerBase


@dataclass
class Experience:
    """
    一个最小训练单元（Phase 1：仅采样，不做更新）：
      - input_ids       : [L] = concat(prompt_ids, response_ids)
      - attention_mask  : [L] 与 input_ids 对齐（非 pad 处为 1）
      - response_mask   : [L] 响应段为 1，其余 0（== 仅标注“新生成”的 token 段）
      - resp_len        : int，response 段长度（response_mask.sum()）
      - final_reward    : float，本条样本的“最终奖励”（经只罚错误的整形后）
      - meta            : dict（qid/phase/err_code/stage 等信息）
    额外暴露：
      - qid / phase     : 提升可读性（同时也写进 meta）
    """
    # 基本信息
    qid: int
    phase: str

    # 张量字段（均为 1D）
    input_ids: torch.Tensor         # dtype: long, shape: [L]
    attention_mask: torch.Tensor    # dtype: long, shape: [L]
    response_mask: torch.Tensor     # dtype: long, shape: [L]

    # 统计与奖励
    resp_len: int
    final_reward: float

    # 额外元信息
    meta: Dict[str, Any]

    def to(self, device: torch.device) -> "Experience":
        """移动张量字段到指定 device（不改变 final_reward/meta/qid/phase）。"""
        return Experience(
            qid=self.qid,
            phase=self.phase,
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            response_mask=self.response_mask.to(device),
            resp_len=self.resp_len,
            final_reward=self.final_reward,
            meta=dict(self.meta),
        )


def _ensure_pad_id(tok: PreTrainedTokenizerBase) -> int:
    """
    确保 tokenizer 有有效的 pad_token_id。若没有，回退到 eos（再不行回退 0）。
    返回选择后的 pad id（不会写回 tokenizer，仅用于本次构造）。
    """
    if tok.pad_token_id is not None:
        return int(tok.pad_token_id)
    if tok.eos_token_id is not None:
        return int(tok.eos_token_id)
    return 0


def pack_experience(
    *,
    qid: int,
    phase: str,
    prompt_ids: torch.Tensor,            # [LP], long, 1D
    resp_ids: torch.Tensor,              # [LR], long, 1D (newly generated segment only)
    tokenizer: PreTrainedTokenizerBase,
    reward: float,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Experience:
    """
    把一条 (prompt, response, reward) 打包成 Experience。
    - 会显式构造 attention_mask 与 response_mask（严格 1D）。
    - 保证 resp_len == response_mask.sum().item()。
    - meta 中永远包含：qid, phase, resp_len。
    """
    if prompt_ids.dim() != 1 or resp_ids.dim() != 1:
        raise ValueError("pack_experience expects 1D prompt_ids and resp_ids.")

    # concat(prompt, response)
    input_ids = torch.cat([prompt_ids, resp_ids], dim=0)

    # attention mask：非 pad 位置为 1（这里按“拼接后完全非 pad”的默认假设，
    # 如果上游 prompt_ids/resp_ids 含 pad（极少见），仍能正确处理）
    pad_id = _ensure_pad_id(tokenizer)
    attention_mask = (input_ids != pad_id).long()

    # response mask：只覆盖“新生成”的段
    response_mask = torch.zeros_like(input_ids, dtype=torch.long)
    resp_len = int(resp_ids.size(0))
    if resp_len > 0:
        response_mask[-resp_len:] = 1

    meta = dict(extra_meta or {})
    meta.update({
        "qid": int(qid),
        "phase": str(phase),
        "resp_len": resp_len,
    })

    return Experience(
        qid=int(qid),
        phase=str(phase),
        input_ids=input_ids,
        attention_mask=attention_mask,
        response_mask=response_mask,
        resp_len=resp_len,
        final_reward=float(reward),
        meta=meta,
    )
