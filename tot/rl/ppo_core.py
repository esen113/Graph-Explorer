# -*- coding: utf-8 -*-
"""
Phase 5: 最小 PPO 单次 mini-batch 更新（ratio-clip）。

更新要点（已修复 .last_hidden_state 报错）：
  - 优先走 base.model 的“快路径”；若拿不到 last_hidden_state（例如返回 CausalLMOutputWithPast），
    自动回退到 base(..., output_hidden_states=True)，从 hidden_states[-1] 取最后一层隐状态。
  - logits = lm_head(norm(last_hidden_state))（若 backbone 暴露了最终 norm）。
  - 仅训练 LoRA + v_head；v_head 的设备与 hidden_all 对齐（避免 device mismatch）。
  - 使用 torch.amp.autocast('cuda', dtype=...)（替换旧的 cuda.amp.autocast）。
"""

from __future__ import annotations
from typing import Dict, List, Optional
from contextlib import nullcontext

import torch
import torch.nn.functional as F


def _base_model(m):
    """若是 TRL/PEFT 包装器，取 .pretrained_model；否则用自身。"""
    return getattr(m, "pretrained_model", m)


def _has_v_head(m) -> bool:
    """尽力检查是否有 TRL 风格的 value head。"""
    return hasattr(m, "v_head") and getattr(m, "v_head") is not None


def _as_1d_float(x: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.dim() != 1:
        raise ValueError(f"{name} must be 1D, got shape={tuple(x.shape)}")
    return x.float()


def update_minibatch(
    model,
    optimizer: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    old_logp: torch.Tensor,              # [N] 仅 response-token
    values: Optional[torch.Tensor],      # [N] 或 None（old values，用于 value clip）
    adv: torch.Tensor,                   # [N] 仅 response-token（已标准化）
    ret: torch.Tensor,                   # [N] 仅 response-token
    lens: List[int],                     # [B] 响应段长度（仅用于 sanity）
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    grad_clip: float = 1.0,
    autocast_dtype: Optional[torch.dtype] = torch.bfloat16,
) -> Dict[str, float]:
    """
    对一个 mini-batch（已右对齐 pad，带 response_mask）执行一次 PPO 更新。
    返回一组标量统计（float），便于记录到 JSONL。
    """
    if not {"input_ids", "attention_mask", "response_mask"}.issubset(batch.keys()):
        raise KeyError("batch 必须包含：input_ids, attention_mask, response_mask")

    # ---- 拉取与对齐张量 ----
    device = next(model.parameters()).device
    input_ids      = batch["input_ids"].to(device=device, dtype=torch.long)
    attention_mask = batch["attention_mask"].to(device=device, dtype=torch.long)
    response_mask  = batch["response_mask"].to(device=device, dtype=torch.long)

    # Phase-2 约定：next-token 对齐后再应用 response_mask[:, 1:]
    targets = input_ids[:, 1:]       # [B, L-1]
    m = response_mask[:, 1:].bool()  # [B, L-1]

    # 展平长度（期望与 old_logp/adv/ret 一致）
    N_mask = int(m.sum().item())
    old_logp = _as_1d_float(old_logp.to(device), "old_logp")
    adv      = _as_1d_float(adv.to(device), "adv")
    ret      = _as_1d_float(ret.to(device), "ret")
    if values is not None:
        values = _as_1d_float(values.to(device), "values")

    if not (old_logp.numel() == adv.numel() == ret.numel() == N_mask):
        raise ValueError(
            f"长度不匹配：sum(mask)={N_mask}, old_logp={old_logp.numel()}, adv={adv.numel()}, ret={ret.numel()}"
            + ("" if values is None else f", values={values.numel()}")
        )

    # ---- 前向（支持 bf16 autocast）----
    base = _base_model(model)
    model.train()

    use_amp = (device.type == "cuda" and autocast_dtype is not None)
    amp_ctx = torch.amp.autocast("cuda", dtype=autocast_dtype) if use_amp else nullcontext()

    optimizer.zero_grad(set_to_none=True)

    with amp_ctx:
        hidden_all = None   # [B, L-1, H]
        logits_all = None   # [B, L-1, V]

        # ① 首选：尝试用 backbone（base.model）快路径
        try:
            if hasattr(base, "model") and callable(getattr(base.model, "forward", None)):
                core = base.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                # 某些实现会返回带 last_hidden_state 的 backbone 输出（理想情况）
                if hasattr(core, "last_hidden_state"):
                    hidden_seq = core.last_hidden_state                     # [B, L, H]
                    hidden_all = hidden_seq[:, :-1, :]                      # [B, L-1, H]
                    # LLaMA/Mistral 等有最终 norm
                    hidden_for_lm = base.model.norm(hidden_all) if hasattr(base.model, "norm") else hidden_all
                    if hasattr(base, "lm_head"):
                        logits_all = base.lm_head(hidden_for_lm)            # [B, L-1, V]
        except Exception:
            # 快路径失败则继续回退
            hidden_all = None
            logits_all = None

        # ② 通用回退：完整 CausalLM 前向，并显式要到 hidden_states
        if hidden_all is None or logits_all is None:
            out = base(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            # logits 总能拿到
            logits_all = out.logits[:, :-1, :]                               # [B, L-1, V]

            # 尝试从 hidden_states 拿到最后一层隐状态；若拿不到，后续将跳过 value head
            if hasattr(out, "hidden_states") and out.hidden_states:
                hidden_seq = out.hidden_states[-1]                           # [B, L, H]
                hidden_all = hidden_seq[:, :-1, :]                           # [B, L-1, H]
            elif hasattr(out, "last_hidden_state"):
                hidden_seq = out.last_hidden_state
                hidden_all = hidden_seq[:, :-1, :]

        # new_logp（仅 response-token）
        logp_all = F.log_softmax(logits_all.float(), dim=-1)                 # float32 确保稳定
        tok_logp = logp_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)    # [B, L-1]
        new_logp = tok_logp[m]                                               # [N]

        # 熵正则（仅 response-token）
        probs_all = F.softmax(logits_all.float(), dim=-1)
        ent_all = (-(probs_all * logp_all).sum(dim=-1))                      # [B, L-1]
        ent = ent_all[m]                                                     # [N]
        ent_mean = ent.mean() if ent.numel() > 0 else torch.tensor(0.0, device=device)

        # value head（若存在且拿到了 hidden_all 才计算）
        new_v = None
        if _has_v_head(model) and (hidden_all is not None):
            if model.v_head.weight.device != hidden_all.device:
                model.v_head.to(hidden_all.device)
            v_all = model.v_head(hidden_all).squeeze(-1)                     # [B, L-1]
            new_v = v_all[m].float()                                         # [N]

    # ---- PPO 损失（float32）----
    ratio = torch.exp(new_logp - old_logp)                                   # [N]
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
    loss_pg = -torch.min(surr1, surr2).mean()

    if new_v is None:
        loss_v = torch.tensor(0.0, device=device)
    else:
        if values is not None and values.numel() == new_v.numel():
            v_pred = values + (new_v - values).clamp(-clip, clip)
        else:
            v_pred = new_v
        loss_v = F.mse_loss(v_pred, ret)

    loss_ent = -ent_mean
    loss = loss_pg + vf_coef * loss_v + ent_coef * loss_ent

    # ---- 反传 & 裁剪 & step ----
    loss.backward()
    train_params = [p for g in optimizer.param_groups for p in g.get("params", []) if p.grad is not None]
    grad_norm = torch.nn.utils.clip_grad_norm_(train_params, max_norm=float(grad_clip))
    optimizer.step()

    # ---- 统计信息 ----
    with torch.no_grad():
        approx_kl = 0.5 * torch.mean((new_logp - old_logp) ** 2).item()
        clipfrac = torch.mean((torch.abs(ratio - 1.0) > clip).float()).item()
        approx_kl_linear = torch.mean((old_logp - new_logp)).item()

    return {
        "loss": float(loss.item()),
        "loss_policy": float(loss_pg.item()),
        "loss_value": float(loss_v.item()),
        "loss_entropy": float(loss_ent.item()),
        "entropy": float(ent_mean.item()),
        "approx_kl": float(approx_kl),
        "approx_kl_linear": float(approx_kl_linear),
        "clipfrac": float(clipfrac),
        "ratio_mean": float(ratio.mean().item()),
        "grad_norm": float(grad_norm if isinstance(grad_norm, float) else grad_norm.item()),
        "sum_mask": float(N_mask),
        "sum_lens": float(sum(int(x) for x in lens)),
    }

