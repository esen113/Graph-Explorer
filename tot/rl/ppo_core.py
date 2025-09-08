# -*- coding: utf-8 -*-
"""
Phase 5: 最小 PPO 单次 mini-batch 更新（ratio-clip），显存友好版本。

关键点 & 本版更新
- 仅在 response tokens 上计算 log p(y|x)：
    先 log_softmax 再 gather（等价于 cross_entropy，更易调试）
  避免对 [B, L-1, V] 全时序/全词表做 log_softmax。
- 熵正则可选分块计算，默认关闭 (ent_coef=0.0) 以进一步压峰值。
- 优先走 base.model（backbone）拿 last_hidden_state；拿不到时回退到
  base(..., output_hidden_states=True) 使用 hidden_states[-1]。
- logits = lm_head(norm(last_hidden_state))（若 backbone 暴露了 final norm）。
- v_head 与 hidden_all 的 device 自动对齐，避免多卡时 device mismatch。
- ★ 新增：支持梯度累积的两个开关参数：
    pre_zero_grad: 是否在本次调用前先 zero_grad（默认 True，与旧行为一致）
    do_step      : 是否在本次调用后执行 clip_grad_norm_ 与 optimizer.step()
"""

from __future__ import annotations
from typing import Dict, List, Optional
from contextlib import nullcontext
import math
import os

import torch
import torch.nn.functional as F


# ==== DEBUG GUARDS (add once near the top) ====
def _debug_check_logits_targets(
    logits_masked: torch.Tensor,
    targets_masked: torch.Tensor,
    where: str = "ppo_core.update_minibatch",
):
    """Strong sanity checks. Raise early with helpful context."""
    if int(os.getenv("TOT_DEBUG_ASSERTS", "1")) != 1:
        return  # allow disabling via env

    if targets_masked.numel() == 0:
        raise RuntimeError(
            f"[{where}] targets_masked is empty (sum(response_mask[:,1:])==0)"
        )

    V = int(logits_masked.size(-1))
    tmin = int(targets_masked.min().item())
    tmax = int(targets_masked.max().item())
    if not (tmin >= 0 and tmax < V):
        raise AssertionError(
            f"[{where}] target id out of range: min={tmin}, max={tmax}, V={V}; "
            f"N={targets_masked.numel()}, logits_masked.shape={tuple(logits_masked.shape)}"
        )
    if not torch.isfinite(logits_masked).all():
        raise RuntimeError(
            f"[{where}] logits_masked contains non-finite values (NaN/Inf)"
        )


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
    lens: List[int],                     # [B] 响应段长度（仅用于统计）
    ref_logp: Optional[torch.Tensor] = None,  # [N] 对齐的参考 logp(new-ref 用于 KL loss)
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0,               # 默认关闭熵正则，先保守跑通
    grad_clip: float = 1.0,
    autocast_dtype: Optional[torch.dtype] = torch.bfloat16,
    # ★ 新增：梯度累积相关
    pre_zero_grad: bool = True,
    do_step: bool = True,
    # ★ 新增：value loss 配置
    value_weights: Optional[torch.Tensor] = None,   # [N] 逐 token 权重
    value_loss_type: str = "huber",                 # "huber" | "mse"
    value_huber_delta: float = 1.0,
    fit_value_only: bool = False,                   # 仅训练 value head
    kl_loss_coef: float = 0.0,                      # KL(new,ref) 的 loss 系数
) -> Dict[str, float]:
    """
    对一个 mini-batch（已右对齐 pad，带 response_mask）执行一次 PPO 更新。
    - 支持梯度累积：外部可多次调用本函数累计梯度，在最后一次调用时 do_step=True 再 step。
    返回一组标量统计（float），便于记录到 JSONL。
    """
    # ---- 检查输入 ----
    required = {"input_ids", "attention_mask", "response_mask"}
    if not required.issubset(batch.keys()):
        miss = ", ".join(sorted(required - set(batch.keys())))
        raise KeyError(f"batch 缺少必要字段：{miss}")

    # ---- 拉取与对齐张量 ----
    device = next(model.parameters()).device
    input_ids      = batch["input_ids"].to(device=device, dtype=torch.long)
    attention_mask = batch["attention_mask"].to(device=device, dtype=torch.long)
    response_mask  = batch["response_mask"].to(device=device, dtype=torch.long)

    # next-token 对齐后再应用 response_mask[:, 1:]
    targets = input_ids[:, 1:]                 # [B, L-1]
    m = response_mask[:, 1:].bool()            # [B, L-1]

    # 展平长度（期望与 old_logp/adv/ret 一致）
    N_mask = int(m.sum().item())
    old_logp = _as_1d_float(old_logp.to(device), "old_logp")
    adv      = _as_1d_float(adv.to(device), "adv")
    ret      = _as_1d_float(ret.to(device), "ret")
    if values is not None:
        values = _as_1d_float(values.to(device), "values")
    if value_weights is not None:
        value_weights = _as_1d_float(value_weights.to(device), "value_weights")

    if not (old_logp.numel() == adv.numel() == ret.numel() == N_mask):
        raise ValueError(
            f"长度不匹配：sum(mask)={N_mask}, old_logp={old_logp.numel()}, adv={adv.numel()}, ret={ret.numel()}"
            + ("" if values is None else f", values={values.numel()}")
        )
    if value_weights is not None and value_weights.numel() != N_mask:
        raise ValueError(
            f"value_weights 长度不匹配：sum(mask)={N_mask}, value_weights={value_weights.numel()}"
        )

    # ---- 模式 & autocast ----
    base = _base_model(model)
    model.train()

    use_amp = (device.type == "cuda" and autocast_dtype is not None)
    amp_ctx = torch.amp.autocast("cuda", dtype=autocast_dtype) if use_amp else nullcontext()

    # ★ 仅当需要时清零梯度（便于外部做累积）
    if pre_zero_grad:
        optimizer.zero_grad(set_to_none=True)

    # ---- 前向 ----
    with amp_ctx:
        hidden_all = None   # [B, L-1, H]
        logits_all = None   # [B, L-1, V]

        # ① 首选：backbone 快路径（不少实现会返回 last_hidden_state）
        try:
            if hasattr(base, "model") and callable(getattr(base.model, "forward", None)):
                core = base.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                if hasattr(core, "last_hidden_state"):
                    hidden_seq = core.last_hidden_state      # [B, L, H]
                    hidden_all = hidden_seq[:, :-1, :]       # [B, L-1, H]
                    hidden_for_lm = base.model.norm(hidden_all) if hasattr(base.model, "norm") else hidden_all
                    if hasattr(base, "lm_head"):
                        logits_all = base.lm_head(hidden_for_lm)  # [B, L-1, V]
        except Exception:
            hidden_all = None
            logits_all = None

        # ② 回退：完整 CausalLM 前向，显式拿 hidden_states
        if hidden_all is None or logits_all is None:
            out = base(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            logits_all = out.logits[:, :-1, :]                 # [B, L-1, V]
            if hasattr(out, "hidden_states") and out.hidden_states:
                hidden_seq = out.hidden_states[-1]
                hidden_all = hidden_seq[:, :-1, :]
            elif hasattr(out, "last_hidden_state"):
                hidden_seq = out.last_hidden_state
                hidden_all = hidden_seq[:, :-1, :]

        # ===== 只在 response tokens 上计算 logp/entropy =====
        logits_masked  = logits_all[m].contiguous()            # [N, V]
        targets_masked = targets[m].contiguous()               # [N]

        # --- debug guards ---
        _debug_check_logits_targets(logits_masked, targets_masked)

        # 内存友好的 new_logp：target 对数几率 − logsumexp
        tgt_logits = logits_masked.gather(-1, targets_masked.view(-1, 1)).squeeze(-1)  # [N]
        lse        = torch.logsumexp(logits_masked, dim=-1)                             # [N]
        new_logp   = tgt_logits - lse                                                   # [N]

        # ----- KL(new, ref) penalty on log-probs -----
        if ref_logp is not None and float(kl_loss_coef) > 0.0:
            ref_logp = _as_1d_float(ref_logp.to(device), "ref_logp")
            if ref_logp.numel() != new_logp.numel():
                raise ValueError(f"ref_logp mismatch: {ref_logp.numel()} vs {new_logp.numel()}")
            kl_new_ref = 0.5 * (new_logp - ref_logp).pow(2).mean()   # L2 on logp ≈ KL
        else:
            kl_new_ref = torch.tensor(0.0, device=device)

        # 熵正则：仅当 ent_coef>0 再算，并分块控制峰值显存
        if float(ent_coef) > 0.0 and logits_masked.numel() > 0:
            chunk = 1024
            ents = []
            for i in range(0, logits_masked.size(0), chunk):
                sl = logits_masked[i:i + chunk]
                lp = F.log_softmax(sl, dim=-1)
                p = lp.exp()
                ents.append((-(p * lp).sum(dim=-1)))
            ent_mean = torch.cat(ents, dim=0).mean()
        else:
            ent_mean = torch.tensor(0.0, device=device)

        # value head（若存在且拿到了 hidden_all）
        new_v = None
        if _has_v_head(model) and (hidden_all is not None):
            if model.v_head.weight.device != hidden_all.device:
                model.v_head.to(hidden_all.device)
            v_all = model.v_head(hidden_all).squeeze(-1)       # [B, L-1]
            new_v = v_all[m].float()                           # [N]

    # ---- PPO 损失（float32）----
    ratio = torch.exp(new_logp - old_logp)                     # [N]
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
    loss_pg = -torch.min(surr1, surr2).mean()

    if new_v is None:
        loss_v = torch.tensor(0.0, device=device)
        v_unred = None
        v_elems = 0.0
    else:
        if values is not None and values.numel() == new_v.numel():
            v_pred = values + (new_v - values).clamp(-clip, clip)
        else:
            v_pred = new_v
        _fp32 = (torch.amp.autocast("cuda", enabled=False) if device.type == "cuda" else nullcontext())
        with _fp32:
            err = (v_pred.float() - ret.float())
            if value_loss_type == "huber":
                delta = float(value_huber_delta)
                abs_err = err.abs()
                v_unred = torch.where(abs_err <= delta, 0.5 * err * err,
                                      delta * (abs_err - 0.5 * delta))
            else:
                v_unred = err * err
            if value_weights is not None:
                w = value_weights.to(err.device).float()
                v_elems = float(w.sum().clamp_min(1.0).item())
                loss_v = (v_unred * w).sum() / (w.sum().clamp_min(1.0))
            else:
                v_elems = float(v_unred.numel())
                loss_v = v_unred.mean()

    loss_ent = -ent_mean
    if fit_value_only:
        loss_pg_eff = torch.tensor(0.0, device=device)
        loss = vf_coef * loss_v + ent_coef * loss_ent + kl_loss_coef * kl_new_ref
    else:
        loss_pg_eff = loss_pg
        loss = loss_pg + vf_coef * loss_v + ent_coef * loss_ent + kl_loss_coef * kl_new_ref

    # ---- 反传 ----
    loss.backward()

    # ---- （新增）按 param_group 统计梯度，发生在 clip/step 之前 ----
    grad_groups = None
    if do_step:
        grad_groups = []
        for g in optimizer.param_groups:
            n_tensors = 0
            n_elems = 0
            sum_abs = 0.0
            l2_sum = 0.0
            finite = True
            for p in g.get("params", []):
                if p.grad is None:
                    continue
                gp = p.grad.detach()
                n_tensors += 1
                n_elems += gp.numel()
                sum_abs += gp.abs().sum().item()
                l2_sum += gp.float().pow(2).sum().item()
                if not torch.isfinite(gp).all():
                    finite = False
            grad_groups.append({
                "tag": str(g.get("tag", "")),
                "kind": str(g.get("kind", "")),
                "decay": bool(g.get("decay", False)),
                "lr": float(g.get("lr", 0.0)),
                "n_tensors": int(n_tensors),
                "n_elems": int(n_elems),
                "grad_abs_mean": (float(sum_abs) / float(max(1, n_elems))),
                "grad_l2": math.sqrt(max(0.0, float(l2_sum))),
                "finite": bool(finite),
            })

    # ---- 可选：裁剪 & step（仅在 do_step=True 时执行）----
    train_params = [p for g in optimizer.param_groups for p in g.get("params", []) if p.grad is not None]
    if do_step:
        total_norm = torch.nn.utils.clip_grad_norm_(
            train_params, max_norm=float(grad_clip), error_if_nonfinite=False
        )
        if not torch.isfinite(total_norm):
            optimizer.zero_grad(set_to_none=True)
            for g in optimizer.param_groups:
                if isinstance(g.get("lr", None), float):
                    g["lr"] *= 0.5  # backoff
            return {
                "loss": float("nan"),
                "loss_policy": float("nan"),
                "loss_value": float("nan"),
                "loss_entropy": float("nan"),
                "entropy": float(ent_mean.item()) if isinstance(ent_mean, torch.Tensor) else 0.0,
                "approx_kl": 0.0,
                "approx_kl_linear": 0.0,
                "clipfrac": 0.0,
                "ratio_mean": 1.0,
                "grad_norm": float(total_norm if isinstance(total_norm, float) else total_norm.item()),
                "sum_mask": float(N_mask),
                "sum_lens": float(sum(int(x) for x in lens)),
                "nan_skip": True,               # ★ 总是返回（真 NaN）
                "did_step": True,               # ★ 这次意图做 step
                "grad_groups": grad_groups or []  # ★ 预裁剪时的按组梯度体检
            }
        optimizer.step()
        grad_norm = float(total_norm if isinstance(total_norm, float) else total_norm.item())
    else:
        grad_norm = float("nan")

    # ---- 统计信息 ----
    with torch.no_grad():
        approx_kl = 0.5 * torch.mean((new_logp - old_logp) ** 2).item()
        clipfrac = torch.mean((torch.abs(ratio - 1.0) > clip).float()).item()
        approx_kl_linear = torch.mean((old_logp - new_logp)).item()
        kl_new_ref_abs = float((new_logp - ref_logp).abs().mean().item()) if ref_logp is not None else 0.0

    return {
        "loss": float(loss.item()),
        "loss_policy": float(loss_pg_eff.item()),
        "loss_value": float(loss_v.item()),
        "loss_entropy": float(loss_ent.item()),
        "entropy": float(ent_mean.item()),
        "approx_kl": float(approx_kl),
        "approx_kl_linear": float(approx_kl_linear),
        "kl_new_ref_abs": kl_new_ref_abs,
        "clipfrac": float(clipfrac),
        "ratio_mean": float(ratio.mean().item()),
        "grad_norm": float(grad_norm if isinstance(grad_norm, float) else grad_norm.item()),
        "sum_mask": float(N_mask),
        "sum_lens": float(sum(int(x) for x in lens)),
        "value_elems": float(v_elems),
        "value_loss_type": value_loss_type,
        "value_masked_frac": float(v_elems / float(max(1, N_mask))),
        "nan_skip": False,             # ★ 正常返回也带上（假 NaN 占位之外，便于统计）
        "did_step": bool(do_step),     # ★ 是否执行了 step
        "grad_groups": grad_groups or []
    }



