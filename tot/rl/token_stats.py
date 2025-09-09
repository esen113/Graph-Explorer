# -*- coding: utf-8 -*-
"""
Phase 2: token-level stats for ToT Phase-1 samples (no training).
Compute per-response-token:
  - old_logp  : log prob under current policy
  - ref_logp  : log prob under frozen reference model
  - value     : scalar value from the value head (if present)

Inputs:
  - A batch dict with right-padded tensors:
      input_ids      : [B, L]
      attention_mask : [B, L]   (0/1)
      response_mask  : [B, L]   (0/1; marks "newly generated" segment)
      lens           : Optional[List[int]] each response length. If omitted, will be computed from response_mask.

Conventions:
  - Next-token prediction: align logits[:, :-1, :] with targets=input_ids[:, 1:].
  - Mask is also shifted: resp_mask = response_mask[:, 1:].
  - Only positions with resp_mask==1 are kept and flattened to 1D.

This module does NOT depend on any trainer/engine. It only needs:
  - torch
  - transformers
  - tot.rl.buffer.Experience (for collate utilities if you batch from Experience list)

Author: Phase-2 minimal, faithful implementation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import os
import torch
import torch.nn.functional as F

from .buffer import Experience


# ------------------------------- Collate -------------------------------

def collate_experiences(
    exps: List[Experience],
    pad_id: int,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """
    Right-pad a list of Experience into a batch dict suitable for compute_old().

    Args:
      exps   : list of Experience (each with 1D tensors: input_ids, attention_mask, response_mask)
      pad_id : pad token id to use for input_ids padding (attention/response masks will pad with 0)
      device : torch.device to place tensors on (defaults to policy device later if None)

    Returns:
      {
        "input_ids":       LongTensor [B, Lmax],
        "attention_mask":  LongTensor [B, Lmax] (0/1),
        "response_mask":   LongTensor [B, Lmax] (0/1),
        "lens":            LongTensor [B]       (response lengths),
        "thought_mask":    LongTensor [B, Lmax] (0/1, optional),
        "action_mask":     LongTensor [B, Lmax] (0/1, optional),
        "reflection_mask": LongTensor [B, Lmax] (0/1, optional),
      }
    """
    if not exps:
        raise ValueError("collate_experiences: empty exps.")

    B = len(exps)
    Lmax = max(int(e.input_ids.numel()) for e in exps)

    # Allocate
    input_ids      = torch.full((B, Lmax), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((B, Lmax), dtype=torch.long)
    response_mask  = torch.zeros((B, Lmax), dtype=torch.long)
    lens           = torch.zeros((B,), dtype=torch.long)

    # Optional phase masks
    thought_mask    = torch.zeros((B, Lmax), dtype=torch.long)
    action_mask     = torch.zeros((B, Lmax), dtype=torch.long)
    reflection_mask = torch.zeros((B, Lmax), dtype=torch.long)

    # Copy per row
    for i, e in enumerate(exps):
        L = int(e.input_ids.numel())
        input_ids[i, :L]      = e.input_ids.long()
        attention_mask[i, :L] = e.attention_mask.long()
        response_mask[i, :L]  = e.response_mask.long()
        lens[i]               = int(e.resp_len)

        # Optional masks: if provided on Experience, copy; else default to 0
        if hasattr(e, "thought_mask") and getattr(e, "thought_mask") is not None:
            tl = int(e.thought_mask.numel())
            thought_mask[i, :tl] = e.thought_mask.long()
        if hasattr(e, "action_mask") and getattr(e, "action_mask") is not None:
            al = int(e.action_mask.numel())
            action_mask[i, :al] = e.action_mask.long()
        if hasattr(e, "reflection_mask") and getattr(e, "reflection_mask") is not None:
            rl = int(e.reflection_mask.numel())
            reflection_mask[i, :rl] = e.reflection_mask.long()


    if device is not None:
        input_ids       = input_ids.to(device)
        attention_mask  = attention_mask.to(device)
        response_mask   = response_mask.to(device)
        lens            = lens.to(device)
        thought_mask    = thought_mask.to(device)
        action_mask     = action_mask.to(device)
        reflection_mask = reflection_mask.to(device)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "response_mask": response_mask,
        "lens": lens,
        "thought_mask": thought_mask,
        "action_mask": action_mask,
        "reflection_mask": reflection_mask,
    }


# ------------------------------ Compute -------------------------------

def _base_model(m):
    """Return the underlying CausalLM backbone if model is a TRL wrapper; else itself."""
    return getattr(m, "pretrained_model", m)


def _has_v_head(m) -> bool:
    """Best-effort check for TRL value head."""
    return hasattr(m, "v_head") and getattr(m, "v_head") is not None


def _logp_from_hidden_timechunked_via_forward(
    base_clm,
    hidden_all: torch.Tensor,   # [B,L-1,H] 或 [N,H]
    targets: torch.Tensor,      # [B,L-1]   或 [N]
    pos_chunk: int | None = None,
    acc_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    # 整形到 [N,H] / [N]
    if hidden_all.dim() == 3:
        B, Lm1, H = hidden_all.shape
        reshape_back = True
        h2 = hidden_all.reshape(-1, H)
        t2 = targets.reshape(-1)
    else:
        reshape_back = False
        h2 = hidden_all
        t2 = targets.view(-1)

    N = int(h2.size(0))
    if N == 0:
        return (
            torch.zeros((0,), dtype=acc_dtype, device=h2.device)
            if not reshape_back
            else torch.zeros((hidden_all.size(0), hidden_all.size(1)), dtype=acc_dtype, device=h2.device)
        )

    # 每次处理多少“位置”（而不是词表）：默认 TOT_LSE_TCHUNK=512
    pc = max(1, int(pos_chunk or int(os.getenv("TOT_LSE_TCHUNK", "512"))))
    outs = []
    ldev = base_clm.lm_head.weight.device  # 量化层所在设备

    for i0 in range(0, N, pc):
        i1 = min(N, i0 + pc)
        hs = h2[i0:i1].to(ldev, non_blocking=True)
        logits = base_clm.lm_head(hs)                 # [pc, V]（量化层前向）
        ids = t2[i0:i1].to(logits.device)
        tgt = logits.gather(1, ids.unsqueeze(-1)).squeeze(-1).to(acc_dtype)   # [pc]
        lse = torch.logsumexp(logits.to(acc_dtype), dim=-1)                   # [pc]
        outs.append(tgt - lse)

    logp_vec = torch.cat(outs, dim=0)
    return logp_vec.reshape(B, Lm1) if reshape_back else logp_vec


def _logp_from_hidden_chunked(
    base_clm,                      # CausalLM（可能是 Peft 包装），需暴露 .model 和 .lm_head
    hidden_all: torch.Tensor,      # [B, L-1, H]（已经对齐到 next-token）或 [N, H]
    targets: torch.Tensor,         # [B, L-1] 或 [N]（long）
    chunk_size: int = None,        # 词表分块（默认从环境变量 TOT_LSE_CHUNK 取，缺省 16384）
    acc_dtype: torch.dtype = torch.float32,   # 累加/exp 的精度（建议 float32）
) -> torch.Tensor:                 # 返回 [B, L-1] 或 [N] 的 log p(target)
    """
    计算 log p(target) = <h, W[target]> (+bias[target]) - logsumexp_v <h, W[v]> (+bias[v])
    - 目标词：一次点乘（embedding 取行 + 按位相乘求和）
    - logsumexp：词表按 chunk 扫描，在线 LSE（数值稳定）

    约定：
      * 若 base_clm.model.norm 存在，则先做 final norm
      * 若 base_clm.lm_head 有 bias，则在目标与分块里都考虑（Llama 一般无 bias）
    """
    # 1) final norm
    if hasattr(base_clm, "model") and hasattr(base_clm.model, "norm"):
        h = base_clm.model.norm(hidden_all)      # [B, L-1, H]
    else:
        h = hidden_all

    # 2) 拿 lm_head 权重（和可选 bias）
    W: torch.Tensor = base_clm.lm_head.weight   # [V, H]
    if not torch.is_floating_point(W):
        # 回退：时间维分块 + 直接前向（兼容 4/8bit 量化 lm_head）
        return _logp_from_hidden_timechunked_via_forward(
            base_clm, h, targets, pos_chunk=None, acc_dtype=acc_dtype
        )
    b: torch.Tensor | None = getattr(base_clm.lm_head, "bias", None)
    V = int(W.size(0))
    # 确保索引与权重/hidden 在同一设备（多卡 device_map=balanced 时很关键）
    targets = targets.to(h.device)
    dev = h.device

    if h.dim() == 3:
        B, Lm1, H = h.shape
        reshape_back = True
        N = B * Lm1
        # 3) 目标词 logit：<h, W[target]> (+bias[target])
        #    用 embedding 取行，比 one-hot 高效；内存是 O(B·(L-1)·H)
        tgt_W = F.embedding(targets, W)             # [B, L-1, H]
        tgt_logits = (h * tgt_W).sum(dim=-1)        # [B, L-1]
        if b is not None:
            # bias 是 1D，不能用 embedding；直接索引并对齐 dtype/设备
            tgt_logits = tgt_logits + b.to(device=tgt_logits.device, dtype=tgt_logits.dtype)[targets]
        h2 = h.reshape(N, H)
    else:
        # 兼容 [N, H]（已按mask裁过）
        N, H = h.shape
        reshape_back = False
        tgt_W = F.embedding(targets, W)             # [N, H]
        tgt_logits = (h * tgt_W).sum(dim=-1)        # [N]
        if b is not None:
            tgt_logits = tgt_logits + b.to(device=tgt_logits.device, dtype=tgt_logits.dtype)[targets]
        h2 = h

    if N == 0:
        return tgt_logits.to(acc_dtype)

    # 函数参数优先，环境变量兜底；默认 16384
    chunk = max(1, int(chunk_size or int(os.getenv("TOT_LSE_CHUNK", "16384"))))

    # 在线 LSE 的 (m, s)；用 acc_dtype（建议 float32）更稳
    m = torch.full((N,), float("-inf"), device=dev, dtype=acc_dtype)
    s = torch.zeros((N,), device=dev, dtype=acc_dtype)

    # matmul 用 hidden 的计算 dtype 与 W 的 dtype 对齐，减少 cast 开销
    h2_mm = h2 if h2.dtype == W.dtype else h2.to(W.dtype)

    for j0 in range(0, V, chunk):
        j1 = min(V, j0 + chunk)
        # [H, chunk]
        Wc = W[j0:j1]
        if Wc.device != h2_mm.device:
            Wc = Wc.to(h2_mm.device)
        WcT = Wc.t().contiguous()
        # [N, chunk]（在 W.dtype），随后切到 acc_dtype 做 exp/累加
        lc = (h2_mm @ WcT).to(acc_dtype)
        if b is not None:
            # 给候选词 logits 加上对应 bias
            lc = lc + b[j0:j1].to(device=h2_mm.device, dtype=acc_dtype).unsqueeze(0)  # [N,chunk] += [1,chunk]

        # 在线 LSE：更新全局 m 与 s
        mc = lc.max(dim=-1).values          # [N]
        m_new = torch.maximum(m, mc)
        s = s * torch.exp(m - m_new) + torch.exp(lc - m_new.unsqueeze(-1)).sum(dim=-1)
        m = m_new

    lse_vec = (m + torch.log(s + 1e-20))       # [N]
    if reshape_back:
        lse = lse_vec.reshape(B, Lm1)          # [B, L-1]
        return tgt_logits.to(acc_dtype) - lse
    else:
        # tgt_logits 此时是 [N]
        return tgt_logits.view(-1).to(acc_dtype) - lse_vec


def _forward_backbone_hidden_only(clm, input_ids, attention_mask):
    """
    只调用 backbone（.model）拿 last_hidden_state，避免 CausalLM 头部构造 [B,L,V]。
    若无 .model（极少数模型），回退到 clm(..., output_hidden_states=True) 取 hidden_states[-1]。
    """
    if hasattr(clm, "model") and callable(getattr(clm.model, "forward", None)):
        out = clm.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        )
        h = out.last_hidden_state            # [B, L, H]
    else:
        # 罕见回退（会构造 logits；但 Llama/大多数模型都有 .model，不会走到这里）
        out = clm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        h = out.hidden_states[-1]            # [B, L, H]
    return h


@torch.no_grad()
def compute_old(
    policy,  # AutoModelForCausalLM (可能是 TRL/PEFT wrapper，需有 .v_head)
    ref,     # 冻结的参考模型（同架构）
    batch: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor | List[int] | float]:
    """
    计算 response tokens 的 {old_logp, ref_logp, value}（不再 materialize [B,L-1,V]）。
    - 目标词：一次点乘
    - logsumexp：词表分块扫描
    - policy 做完后清理缓存再跑 ref，降低显存峰值
    返回：
      {
        "flat_old_logp": FloatTensor [sum(lens)],
        "flat_ref_logp": FloatTensor [sum(lens)],
        "flat_value":    FloatTensor [sum(lens)] 或 None,
        "lens":          List[int],
        "kl_mean":       float,
        "kl_abs_mean":   float,
      }
    """
    req = {"input_ids", "attention_mask", "response_mask"}
    if not req.issubset(batch.keys()):
        miss = ", ".join(sorted(req - set(batch.keys())))
        raise KeyError(f"compute_old: batch 缺少字段：{miss}")

    input_ids      = batch["input_ids"].long()
    attention_mask = batch["attention_mask"].long()
    response_mask  = batch["response_mask"].long()
    lens_tensor    = batch.get("lens", response_mask.sum(dim=1).long())

    # 设备对齐到 policy
    dev = next(policy.parameters()).device
    input_ids      = input_ids.to(dev)
    attention_mask = attention_mask.to(dev)
    response_mask  = response_mask.to(dev)
    lens_tensor    = lens_tensor.to(dev)

    # next-token 对齐
    targets = input_ids[:, 1:]               # [B, L-1]
    mask    = response_mask[:, 1:].bool()    # [B, L-1]

    if int(os.getenv("TOT_VERBOSE_LSE", "0")) == 1:
        chunk = max(1, int(os.getenv("TOT_LSE_CHUNK", "16384")))
        pc = max(1, int(os.getenv("TOT_LSE_TCHUNK", "512")))
        print(f"[token_stats] LSE chunk={chunk}, T-chunk={pc}, acc_dtype={torch.float32}")

    # ---------- policy 分支：backbone -> chunked logp ----------
    policy.eval()
    base_p = getattr(policy, "pretrained_model", policy)
    hidden_p_full = _forward_backbone_hidden_only(base_p, input_ids, attention_mask)[:, :-1, :]
    mask_p = mask.to(hidden_p_full.device)
    h_mask = hidden_p_full[mask_p]                            # [N, H]
    t_mask_p = targets.to(hidden_p_full.device)[mask_p]       # [N]
    flat_old = _logp_from_hidden_chunked(
        base_clm=base_p,
        hidden_all=h_mask,
        targets=t_mask_p,
        chunk_size=None,
        acc_dtype=torch.float32,
    ).contiguous()

    # value（若有 v_head）
    flat_val = None
    if hasattr(policy, "v_head") and (policy.v_head is not None):
        # 确保 v_head 与 hidden 在同一设备（多卡 balanced 时必需）
        try:
            vdev = next(policy.v_head.parameters()).device
        except Exception:
            vdev = getattr(policy.v_head, "weight", hidden_p_full).device
        if vdev != hidden_p_full.device:
            policy.v_head.to(hidden_p_full.device)

        v_all = policy.v_head(hidden_p_full).squeeze(-1).float()  # [B, L-1]
        flat_val = v_all[mask_p].contiguous()                     # [N]

    # 立刻释放 policy 的中间量，缩峰值显存
    del hidden_p_full, h_mask
    torch.cuda.empty_cache()

    # ---------- ref 分支：同样逻辑 ----------
    ref.eval()
    base_r = getattr(ref, "pretrained_model", ref)
    hidden_r_full = _forward_backbone_hidden_only(base_r, input_ids, attention_mask)[:, :-1, :]
    mask_r = mask.to(hidden_r_full.device)
    h_mask = hidden_r_full[mask_r]                            # [N, H]
    t_mask_r = targets.to(hidden_r_full.device)[mask_r]
    flat_ref = _logp_from_hidden_chunked(
        base_clm=base_r,
        hidden_all=h_mask,
        targets=t_mask_r,
        chunk_size=None,
        acc_dtype=torch.float32,
    ).contiguous()

    del hidden_r_full, h_mask
    torch.cuda.empty_cache()

    # lens 以 batch 中的为准；不一致则从 mask 重算
    lens: List[int] = lens_tensor.tolist()
    if flat_old.numel() != int(torch.as_tensor(lens).sum()):
        lens = mask.sum(dim=1).tolist()

    kl = (flat_old - flat_ref)
    kl_mean = kl.mean().item() if kl.numel() > 0 else 0.0
    kl_abs_mean = kl.abs().mean().item() if kl.numel() > 0 else 0.0

    return {
        "flat_old_logp": flat_old.detach(),                      # float32
        "flat_ref_logp": flat_ref.detach(),
        "flat_value": (None if flat_val is None else flat_val.detach()),
        "lens": lens,
        "kl_mean": float(kl_mean),
        "kl_abs_mean": float(kl_abs_mean),
    }


__all__ = [
    "collate_experiences",
    "compute_old",
]
