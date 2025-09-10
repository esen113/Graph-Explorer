# -*- coding: utf-8 -*-
"""
Phase 5: 最小 PPO 单次 mini-batch 更新（ratio-clip），显存友好版本。

关键点 & 本版更新
- 仅在 response tokens 上计算 log p(y|x)：
    只算目标词 + 词表分块 logsumexp（流式 LSE）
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

# 直接复用 token_stats 里的显存友好实现
from .token_stats import (
    _base_model,
    _has_v_head,
    _forward_backbone_hidden_only,
    _logp_from_hidden_chunked,
)


# ==== DEBUG GUARDS (add once near the top) ====
def _debug_check_logits_targets(
    something_like_logits: torch.Tensor,
    targets_masked: torch.Tensor,
    vocab_size: Optional[int] = None,
    where: str = "ppo_core.update_minibatch",
):
    """Strong sanity checks. Raise early with helpful context."""
    if int(os.getenv("TOT_DEBUG_ASSERTS", "1")) != 1:
        return  # allow disabling via env

    N = int(targets_masked.numel())
    V = int(vocab_size) if vocab_size is not None else -1

    if N == 0:
        raise RuntimeError(
            f"[{where}] targets_masked is empty (sum(response_mask[:,1:])==0); N={N}, V={V}"
        )
    if something_like_logits.numel() == 0:
        raise RuntimeError(
            f"[{where}] new_logp empty; mask sum=0? N={N}, V={V}"
        )

    if V >= 0:
        tmin = int(targets_masked.min().item())
        tmax = int(targets_masked.max().item())
        if not (tmin >= 0 and tmax < V):
            raise AssertionError(
                f"[{where}] target id out of range: min={tmin}, max={tmax}, V={V}, N={N}"
            )

    if not torch.isfinite(something_like_logits).all():
        raise RuntimeError(
            f"[{where}] tensor contains non-finite values (NaN/Inf); N={N}, V={V}"
        )


def _as_1d_float(x: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.dim() != 1:
        raise ValueError(f"{name} must be 1D, got shape={tuple(x.shape)}")
    return x.float()


def _chunk_size_from_env(default: int = 16384) -> int:
    try:
        return max(1, int(os.getenv("TOT_LSE_CHUNK", str(default))))
    except Exception:
        return default


@torch.enable_grad()
def _entropy_from_hidden_chunked(
    base_clm,
    h_mask: torch.Tensor,            # [N,H]
    chunk_size: Optional[int] = None,
    acc_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    分块计算熵 H = logZ - E[logit]，避免构造 [N,V]。
    返回标量均值（与旧版 ent_mean 语义一致）。
    """
    # final norm（若有）
    if hasattr(base_clm, "model") and hasattr(base_clm.model, "norm"):
        h = base_clm.model.norm(h_mask)
    else:
        h = h_mask

    W: torch.Tensor = base_clm.lm_head.weight  # [V,H]
    b: torch.Tensor | None = getattr(base_clm.lm_head, "bias", None)
    if not torch.is_floating_point(W):
        # 量化 lm_head：回退到时间分块前向，再从 logits 计算熵（按位置拼接，这里直接求平均）
        pc = int(os.getenv("TOT_LSE_TCHUNK", "512"))
        N = int(h.size(0))
        ldev = base_clm.lm_head.weight.device
        ents = []
        for i0 in range(0, N, pc):
            i1 = min(N, i0 + pc)
            # 先转为 float32 再 softmax，增强数值稳定性
            logits = base_clm.lm_head(h[i0:i1].to(ldev)).float()
            lp = torch.log_softmax(logits, dim=-1)
            p  = lp.exp()
            ents.append((-(p * lp).sum(dim=-1)))
        return torch.cat(ents, dim=0).mean()

    # 流式累加：维护 (m, s, t) 对应 logsumexp 与 E[logit]
    dev = h.device
    N, H = h.shape
    V = int(W.size(0))
    chunk = _chunk_size_from_env(default=16384) if chunk_size is None else int(chunk_size)

    m = torch.full((N,), float("-inf"), device=dev, dtype=acc_dtype)
    s = torch.zeros((N,), device=dev, dtype=acc_dtype)
    t = torch.zeros((N,), device=dev, dtype=acc_dtype)

    h2 = h if h.dtype == W.dtype else h.to(W.dtype)
    for j0 in range(0, V, chunk):
        j1 = min(V, j0 + chunk)
        Wc = W[j0:j1]
        if Wc.device != h2.device:
            Wc = Wc.to(h2.device)
        lc = (h2 @ Wc.t().contiguous()).to(acc_dtype)
        if b is not None:
            lc = lc + b[j0:j1].to(device=h2.device, dtype=acc_dtype).unsqueeze(0)

        mc = lc.max(dim=-1).values
        m_new = torch.maximum(m, mc)
        coeff = torch.exp(m - m_new)
        s = s * coeff + torch.exp(lc - m_new.unsqueeze(-1)).sum(dim=-1)
        t = t * coeff + (torch.exp(lc - m_new.unsqueeze(-1)) * lc).sum(dim=-1)
        m = m_new

    eps = torch.finfo(acc_dtype).tiny
    logZ = m + torch.log(s + eps)
    Elogit = t / (s + eps)
    H = (logZ - Elogit).mean()
    return H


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
    loss_divisor: float = 1.0,                      # ★ Patch B: 梯度累积下等效大 batch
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
    m = (response_mask[:, 1:] & attention_mask[:, 1:]).bool()  # [B, L-1]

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

    # ★ 若本 micro-batch 没有有效 token，直接早退（不做反向/不 step）
    if N_mask == 0:
        return {
            "loss": 0.0,
            "loss_policy": 0.0,
            "loss_value": 0.0,
            "loss_entropy": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "approx_kl_linear": 0.0,
            # ref_logp 可能非空但形状不匹配；此处直接置 0 最稳
            "kl_new_ref_abs": 0.0,
            "clipfrac": 0.0,
            "ratio_mean": 1.0,
            "grad_norm": float("nan"),
            "sum_mask": 0.0,
            "sum_lens": float(sum(int(x) for x in lens)),
            "value_elems": 0.0,
            "value_loss_type": value_loss_type,
            "value_masked_frac": 0.0,
            "nan_skip": True,    # 作为“跳过”标记（训练脚本已有统计）
            "did_step": False,
            "grad_groups": [],
        }

    # ---- 模式 & autocast ----
    model.train()

    use_amp = (device.type == "cuda" and autocast_dtype is not None)
    amp_ctx = torch.amp.autocast("cuda", dtype=autocast_dtype) if use_amp else nullcontext()

    # ★ 仅当需要时清零梯度（便于外部做累积）
    if pre_zero_grad:
        optimizer.zero_grad(set_to_none=True)

    compute_v_only = bool(fit_value_only)
    # ---- 前向 ----
    with amp_ctx:
        # 仅取 backbone hidden，避免构造 [B,L-1,V]
        if bool(fit_value_only):
            # ★ value-only：不需要对 backbone 反向，no_grad + detach 以省显存
            with torch.no_grad():
                hidden_all = _forward_backbone_hidden_only(model, input_ids, attention_mask)[:, :-1, :]
            hidden_all = hidden_all.detach()
        else:
            hidden_all = _forward_backbone_hidden_only(model, input_ids, attention_mask)[:, :-1, :]  # [B,L-1,H]
        work_dev = hidden_all.device  # ★ 统一工作设备
        mask_dev = m.to(work_dev, non_blocking=True)
        # value head（若存在）
        new_v = None
        if _has_v_head(model) and (hidden_all is not None):
            if model.v_head.weight.device != hidden_all.device:
                model.v_head.to(hidden_all.device)
            # ★ Patch A: 对齐 v_head 输入 dtype 到权重 dtype，AMP/多卡下更稳
            _v_dtype = model.v_head.weight.dtype
            h_v = hidden_all.to(dtype=_v_dtype)
            v_all = model.v_head(h_v).squeeze(-1)              # [B, L-1]
            new_v = v_all[mask_dev].to(torch.float32)          # [N]

        # --- policy 分支：仅在非 value-only 时计算 ---
        base = _base_model(model)
        if not compute_v_only:
            h_mask = hidden_all[mask_dev]                            # [N,H]
            t_mask = targets.to(hidden_all.device, non_blocking=True)[mask_dev]         # [N]

            # 用分块 logsumexp 计算 new_logp
            new_logp = _logp_from_hidden_chunked(
                base_clm=base,
                hidden_all=h_mask,
                targets=t_mask,
                chunk_size=_chunk_size_from_env(),
                acc_dtype=torch.float32,
            ).contiguous()                                           # [N]

            # --- debug guard：检查 N/V、范围与有限性
            vocab_size = base.lm_head.weight.size(0)
            _debug_check_logits_targets(new_logp, t_mask.view(-1), vocab_size)

            # ----- KL(new, ref) penalty on log-probs -----
            if ref_logp is not None and float(kl_loss_coef) > 0.0:
                ref_logp = _as_1d_float(ref_logp.to(work_dev), "ref_logp")
                if ref_logp.numel() != new_logp.numel():
                    raise ValueError(f"ref_logp mismatch: {ref_logp.numel()} vs {new_logp.numel()}")
                kl_new_ref = 0.5 * (new_logp - ref_logp).pow(2).mean()
            else:
                kl_new_ref = torch.tensor(0.0, device=work_dev)

            # 熵正则：仅当 ent_coef>0 再算
            if float(ent_coef) > 0.0 and h_mask.numel() > 0:
                ent_mean = _entropy_from_hidden_chunked(
                    base_clm=base, h_mask=h_mask, chunk_size=_chunk_size_from_env(), acc_dtype=torch.float32
                )
            else:
                ent_mean = torch.tensor(0.0, device=work_dev)
        else:
            # ★ value-only：不算 policy，避免额外显存/算力；ratio=1，loss_pg=0，ent_mean=0
            new_logp   = old_logp.detach().to(work_dev)   # ratio=1，approx_kl=0
            kl_new_ref = torch.tensor(0.0, device=work_dev)
            ent_mean   = torch.tensor(0.0, device=work_dev)

    # --- 及时释放中间张量以压峰值显存 ---
    if not compute_v_only:
        del h_mask
    del hidden_all
    # torch.cuda.empty_cache()  # 调试 OOM 时再打开

    # ★★★ 统一所有标量/向量设备到 work_dev
    old_logp = old_logp.to(work_dev)
    adv      = adv.to(work_dev)
    ret      = ret.to(work_dev)
    if values is not None:
        values = values.to(work_dev)
    if value_weights is not None:
        value_weights = value_weights.to(work_dev)

    # ---- PPO 损失（float32）----
    ratio = torch.ones_like(old_logp)
    if not compute_v_only:
        # 避免 torch.exp 溢出：先对差值做 clamp 再求指数
        ratio_delta = (new_logp - old_logp).clamp(-20, 20)         # [N]
        ratio = torch.exp(ratio_delta)                             # [N]
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
        loss_pg = -torch.min(surr1, surr2).mean()
    else:
        loss_pg = torch.tensor(0.0, device=work_dev)

    if new_v is None:
        loss_v = torch.tensor(0.0, device=work_dev)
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
        loss_pg_eff = torch.tensor(0.0, device=work_dev)
        loss = vf_coef * loss_v + ent_coef * loss_ent + kl_loss_coef * kl_new_ref
    else:
        loss_pg_eff = loss_pg
        loss = loss_pg + vf_coef * loss_v + ent_coef * loss_ent + kl_loss_coef * kl_new_ref

    # ---- 反传 ----
    # ★ Patch B: 累积时除以 acc_steps，保持等效学习率不变
    _ld = float(loss_divisor) if loss_divisor is not None else 1.0
    if _ld != 1.0:
        loss = loss / _ld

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
        if ref_logp is not None and ref_logp.numel() == new_logp.numel():
            kl_new_ref_abs = float((new_logp - ref_logp.to(new_logp.device)).abs().mean().item())
        else:
            kl_new_ref_abs = 0.0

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



