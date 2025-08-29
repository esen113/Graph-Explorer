# -*- coding: utf-8 -*-
"""
Phase 5: 最小 PPO 单次 mini-batch 更新（ratio-clip）。
要点：
  - 重新前向 policy（与 Phase 2 完全一致的对齐/掩码）得到：
        new_logp（仅 response token）
        new_v   （若存在 v_head；同样只保留 response token）
        entropy （仅 response token 的平均熵）
  - 损失：
        L_pg  = - mean( min(ratio*A, clip(ratio, 1-ε, 1+ε)*A) )
        L_v   = MSE(v_pred, ret)             # v_pred 可 value clip（相对 old values）
        L_ent = - mean(entropy)
        loss  = L_pg + vf_coef*L_v + ent_coef*L_ent
  - 反传 + grad clip + optimizer.step()
  - 数值与 dtype：
        * 前向支持 torch.cuda.amp.autocast(dtype=bf16)（bf16 无需 GradScaler）
        * log-softmax/softmax 在 float32 以保证稳定（在 autocast 里也可）
  - 健壮性：
        * mask 使用 Phase 2 的约定：next-token 对齐 + response_mask[:, 1:]
        * 若无 v_head：L_v=0
        * 传入的 old_logp/adv/ret/values 会做 1D/长度校验（尽量给出明确报错）
"""

from __future__ import annotations
from typing import Dict, List, Optional
from contextlib import nullcontext

import torch
import torch.nn.functional as F


def _base_model(m):
    """若是 TRL 包装器，取 .pretrained_model；否则用自身。"""
    return getattr(m, "pretrained_model", m)


def _has_v_head(m) -> bool:
    """尽力检查是否有 TRL 的 value head。"""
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

    device = next(model.parameters()).device

    # ---- 拉取与对齐张量 ----
    input_ids      = batch["input_ids"].to(device=device, dtype=torch.long)
    attention_mask = batch["attention_mask"].to(device=device, dtype=torch.long)
    response_mask  = batch["response_mask"].to(device=device, dtype=torch.long)

    # Phase-2 约定：next-token 对齐后再应用 response_mask[:, 1:]
    targets = input_ids[:, 1:]             # [B, L-1]
    m = response_mask[:, 1:].bool()        # [B, L-1]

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
    amp_ctx = torch.cuda.amp.autocast(dtype=autocast_dtype) if use_amp else nullcontext()

    optimizer.zero_grad(set_to_none=True)

    with amp_ctx:
        out = base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        # 对齐：去掉最后一个位置，做 next-token 预测
        logits_all = out.logits[:, :-1, :]                  # [B, L-1, V]
        hidden_all = out.hidden_states[-1][:, :-1, :]       # [B, L-1, H]

        # new_logp（仅 response-token）
        logp_all = F.log_softmax(logits_all.float(), dim=-1)                   # float32 for stability
        tok_logp = logp_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)      # [B, L-1]
        new_logp = tok_logp[m]                                                 # [N]

        # entropy（仅 response-token）
        probs_all = F.softmax(logits_all.float(), dim=-1)
        ent_all = (-(probs_all * logp_all).sum(dim=-1))                         # [B, L-1]
        ent = ent_all[m]                                                        # [N]
        ent_mean = ent.mean() if ent.numel() > 0 else torch.tensor(0.0, device=device)

        # value head（若存在）
        new_v = None
        if _has_v_head(model):
            # 与 Phase-2 一致：对齐到 hidden[:, :-1, :] 再取 mask
            v_all = model.v_head(hidden_all).squeeze(-1)                        # [B, L-1]
            new_v = v_all[m].float()                                            # [N] float32

    # ---- PPO 损失（float32）----
    # 策略：ratio-clip
    ratio = torch.exp(new_logp - old_logp)                                      # [N]
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
    loss_pg = -torch.min(surr1, surr2).mean()

    # 价值：MSE（可选 value-clip，相对 old values，使用同一个 ε）
    if new_v is None:
        loss_v = torch.tensor(0.0, device=device)
    else:
        if values is not None and values.numel() == new_v.numel():
            v_pred = values + (new_v - values).clamp(-clip, clip)
        else:
            v_pred = new_v
        loss_v = F.mse_loss(v_pred, ret)

    # 熵正则（最大化熵 → 在 loss 里加负号）
    loss_ent = -ent_mean

    loss = loss_pg + vf_coef * loss_v + ent_coef * loss_ent

    # ---- 反传 & 梯度裁剪 & step ----
    loss.backward()
    # 仅裁剪优化器中注册的参数
    train_params = [p for g in optimizer.param_groups for p in g.get("params", []) if p.grad is not None]
    grad_norm = torch.nn.utils.clip_grad_norm_(train_params, max_norm=float(grad_clip))
    optimizer.step()

    # ---- 统计信息（便于 JSONL 记录）----
    with torch.no_grad():
        # 经典 approx_kl 两种常见写法之一：0.5 * E[(new - old)^2]
        approx_kl = 0.5 * torch.mean((new_logp - old_logp) ** 2).item()
        # ratio 被剪切的比例
        clipfrac = torch.mean((torch.abs(ratio - 1.0) > clip).float()).item()
        # 另一种 KL 近似（可能为负，仅作参考）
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
