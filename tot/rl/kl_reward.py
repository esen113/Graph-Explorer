# -*- coding: utf-8 -*-
"""
Phase 3: KL 奖励塑形 + 构造 r_t（token 级，★奖励均摊★）
- 输入：扁平的 old_logp / ref_logp（仅 response-token）、每条样本的 lens 和 final_reward
- 输出：r_t（逐 token），kl_t（逐 token），以及一些诊断统计

用法：
    from tot.rl.kl_reward import build_kl_rewards
    out = build_kl_rewards(flat_old, flat_ref, lens, final_rewards, kl_coef=0.02)
    r_t = out["r_t"]; kl_t = out["kl_t"]

约定：
- KL 定义： kl_t = (old_logp - ref_logp)
- KL 惩罚： r_kl = - kl_coef * kl_t
  - 样本级 final_reward **按该样本 response 段长度均分**到每个 token（量纲对齐）

健壮性：
- 校验维度与类型；允许 lens 求和与 flat 长度不一致（不中断，给尽可能多的信息）
- 对 resp_len=0 的样本自动忽略其终局奖励注入（不会写入 r_t）
"""

from __future__ import annotations
from typing import Dict, List
import torch


def _as_1d_float(x: torch.Tensor) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError("expect torch.Tensor")
    if x.dim() != 1:
        raise ValueError(f"expect 1D tensor, got {tuple(x.shape)}")
    return x.float()


def _check_lens(lens: List[int]) -> List[int]:
    if not isinstance(lens, (list, tuple)):
        raise TypeError("lens must be a list/tuple of int")
    if any((not isinstance(L, int)) for L in lens):
        raise TypeError("lens must be int list")
    if any(L < 0 for L in lens):
        raise ValueError("lens must be non-negative")
    return list(lens)


def _check_rewards(final_rewards: List[float]) -> List[float]:
    if not isinstance(final_rewards, (list, tuple)):
        raise TypeError("final_rewards must be a list/tuple of float")
    if any((not isinstance(r, (int, float))) for r in final_rewards):
        raise TypeError("final_rewards must be numeric list")
    return [float(r) for r in final_rewards]


def _tail_indices_from_lens(lens: List[int], device: torch.device) -> torch.Tensor:
    """
    由每条样本的 response 长度 lens 计算其“最后一个 token 在 flat 序列中的索引”。
    仅返回 resp_len>0 样本的索引；resp_len==0 的不返回。
    """
    if len(lens) == 0:
        return torch.empty(0, dtype=torch.long, device=device)

    lens_tensor = torch.as_tensor(lens, dtype=torch.long, device=device)
    nonzero = (lens_tensor > 0)
    if not nonzero.any():
        return torch.empty(0, dtype=torch.long, device=device)

    ends = torch.cumsum(lens_tensor, dim=0) - 1
    return ends[nonzero]


def build_kl_rewards(
    flat_old_logp: torch.Tensor,     # [N] 仅 response-token
    flat_ref_logp: torch.Tensor,     # [N]
    lens: List[int],                 # [B] 每条样本 response 长度
    final_rewards: List[float],      # [B] 每条样本样本级最终奖励（含阶段/终局整形后）
    kl_coef: float,                  # KL 系数（>=0）
) -> Dict[str, torch.Tensor | float | List[int]]:
    """
    计算 KL 逐 token 负奖励，并把样本级 final_reward 均分到各自 response 段的每个 token。

    返回：
      {
        "r_t"     : FloatTensor [N]  逐 token 奖励
        "kl_t"    : FloatTensor [N]  逐 token KL = old - ref
        "kl_mean" : float            KL 均值
        "lens"    : List[int]        归一化后的 lens
      }
    """
    # ---- 校验与对齐 ----
    flat_old = _as_1d_float(flat_old_logp)
    flat_ref = _as_1d_float(flat_ref_logp)
    if flat_old.shape != flat_ref.shape:
        raise ValueError(f"Shape mismatch: old {tuple(flat_old.shape)} vs ref {tuple(flat_ref.shape)}")

    lens = _check_lens(lens)
    final_rewards = _check_rewards(final_rewards)

    if len(lens) != len(final_rewards):
        raise ValueError("len(lens) must equal len(final_rewards)")
    if kl_coef < 0:
        raise ValueError("kl_coef must be non-negative")

    device = flat_old.device
    dtype = flat_old.dtype

    N = flat_old.numel()
    lens_sum = int(torch.as_tensor(lens).sum().item()) if len(lens) > 0 else 0

    if N == 0 or lens_sum == 0:
        return {
            "r_t": torch.zeros(0, dtype=dtype, device=device),
            "kl_t": torch.zeros(0, dtype=dtype, device=device),
            "kl_mean": 0.0,
            "lens": lens,
        }
    # 不强制 lens_sum == N；若不一致，仍继续构造（方便上游排查）

    # ---- KL 与 r_t 初始（逐 token）----
    kl_t = (flat_old - flat_ref)               # [N]
    r_t = (-float(kl_coef)) * kl_t             # [N]

    # ---- 样本级 final_reward ★均摊★ 到各自 response 段 ----
    # 说明：相较于“末位注入一次”，均摊能把每 token 的“正向奖励”与 KL（逐 token）处于同一量纲，
    #       避免长回复被 KL 惩罚成比例放大而奖励只打一枪的失衡。
    if len(lens) > 0:
        lens_t = torch.as_tensor(lens, dtype=torch.long, device=device)
        nz = (lens_t > 0)
        if nz.any():
            fr = torch.as_tensor(final_rewards, dtype=r_t.dtype, device=device)
            lens_nz = lens_t[nz]
            fr_nz = fr[nz].to(r_t.dtype)

            # 逐样本均值：fr_i / lens_i
            per_tok_vals = fr_nz / lens_nz.clamp_min(1).to(r_t.dtype)
            # 计算每个样本在扁平序列中的起止（右开区间）
            offsets = torch.cumsum(lens_t, dim=0) - lens_t  # [B]
            # 按段落填充（对齐 N，安全裁剪）
            for i in range(lens_t.numel()):
                Li = int(lens_t[i].item())
                if Li <= 0:
                    continue
                s = int(offsets[i].item())
                e = min(N, s + Li)
                if e <= s:
                    continue
                # 如果该样本在 nz（len>0），发均摊奖励
                if nz[i].item():
                    r_t[s:e] += per_tok_vals[int((nz[:i]).sum().item())]

    kl_mean = float(kl_t.mean().item())

    return {
        "r_t": r_t,
        "kl_t": kl_t,
        "kl_mean": kl_mean,
        "lens": lens,
    }


__all__ = ["build_kl_rewards"]
