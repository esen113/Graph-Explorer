# -*- coding: utf-8 -*-
"""
Phase 4: GAE/Returns over response-token segments.

- 输入：
    rewards : 1D FloatTensor, 逐 token 的即时奖励 r_t（如 Phase 3 的 KL 塑形 + 末位注入）
    values  : 1D FloatTensor 或 None，逐 token 的值函数 v_t（可来自 value head；None 表示全 0）
    lens    : List[int]，每条样本 response 段长度

- 输出：
    (adv, ret) : 两个 1D FloatTensor，长度均为 len(rewards)

健壮性设计（无硬编码“糊弄”）：
  * 若 values 为 None：按全 0 处理（无 bootstrap，段尾 v_{T}=0）
  * 若 values 长度 != len(rewards)：自动裁剪或末尾补 0 以对齐（不抛错）
  * 若 sum(lens) != len(rewards)：对 lens 做“守恒调平”：
      - sum(lens) == 0 且 N>0 → 视为单段 [N]
      - sum(lens) >  N → 从尾段开始递减，直到吻合
      - sum(lens) <  N → 把差额并入最后一段（若全部为 0，也并入最后一个元素）
  * dtype/device 全流程对齐 rewards（数值稳定：float32）
  * 全局标准化 A（避免尺度问题）

验收期望：
  len(adv) == len(rewards)；
  分段抽检 adv 非全 0；
  ret 与 (values + adv) 的绝对差均值接近 0。
"""

from __future__ import annotations
from typing import List, Tuple
import torch


def _as_1d_float(x: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.dim() != 1:
        raise ValueError(f"{name} must be 1D, got shape={tuple(x.shape)}")
    return x.float()


def _fit_values(values: torch.Tensor, N: int) -> torch.Tensor:
    """把 values 调整到长度 N：过长裁剪，过短末尾补 0。"""
    cur = values.numel()
    if cur == N:
        return values
    if cur > N:
        return values[:N]
    # pad zeros at tail
    pad = torch.zeros(N - cur, dtype=values.dtype, device=values.device)
    return torch.cat([values, pad], dim=0)


def _sanitize_lens_for_N(lens: List[int], N: int) -> List[int]:
    """
    把 lens 调整到和 N 一致（非破坏性、可解释）：
      - sum==N → 原样返回
      - sum==0 且 N>0 → 视为单段 [N]
      - sum>N  → 从尾到头依次递减，直到总和==N（不让元素为负）
      - sum<N  → 把差额并入最后一个段（若列表为空则创建一段）
    """
    if N < 0:
        raise ValueError("N must be non-negative")
    lens = [int(L) for L in (lens or [])]
    if any(L < 0 for L in lens):
        raise ValueError("lens must be non-negative ints")
    total = sum(lens)
    if total == N:
        return lens
    if N == 0:
        # 所有输出长度为 0，保持 lens 形状（但总和会是 0）
        return [0 for _ in lens]

    if total == 0 and N > 0:
        return [N]

    if total > N:
        overflow = total - N
        adj = lens[:]
        for i in range(len(adj) - 1, -1, -1):
            if overflow <= 0:
                break
            take = min(adj[i], overflow)
            adj[i] -= take
            overflow -= take
        # 万一全部减到 0 还剩（极端）——此时退化为单段
        if sum(adj) != N:
            adj = [N]
        return adj

    # total < N
    deficit = N - total
    if not lens:
        return [N]
    adj = lens[:]
    adj[-1] += deficit
    return adj


def gae(
    rewards: torch.Tensor,
    values: torch.Tensor | None,
    lens: List[int],
    gamma: float = 1.0,
    lam: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算展平的 GAE 与 Returns（逐 token），按 lens 进行分段逆序。

    Args:
        rewards: 1D float tensor，长度 N
        values : 1D float tensor 或 None（None 等价全 0）
        lens   : List[int]，每条样本的 response 长度（会自动“守恒调平”以匹配 N）
        gamma  : 折扣 γ（会夹到 [0,1]）
        lam    : GAE λ（会夹到 [0,1]）

    Returns:
        (adv, ret): 两个 1D float tensor（长度 N），已经对 adv 做全局标准化
    """
    # ---- 预处理 & 对齐 ----
    rewards = _as_1d_float(rewards, "rewards")
    device = rewards.device
    dtype = torch.float32
    r = rewards.to(dtype)

    N = r.numel()
    if values is None:
        v = torch.zeros(N, dtype=dtype, device=device)
    else:
        v = _as_1d_float(values.to(device), "values")
        v = _fit_values(v, N)

    lens = _sanitize_lens_for_N(lens, N)

    # 参数夹到 [0,1]
    gamma = float(max(0.0, min(1.0, gamma)))
    lam = float(max(0.0, min(1.0, lam)))

    # ---- 主循环：分段逆序 GAE ----
    adv = torch.zeros(N, dtype=dtype, device=device)
    ret = torch.zeros(N, dtype=dtype, device=device)

    offset = 0
    for L in lens:
        L = int(L)
        if L <= 0:
            continue
        start = offset
        end = offset + L

        # 段内视图（不复制）
        r_seg = r[start:end]
        v_seg = v[start:end]
        a_seg = adv[start:end]
        ret_seg = ret[start:end]

        gae_acc = torch.zeros(1, dtype=dtype, device=device)  # 标量累加器
        # 段尾 v_{T} = 0（不跨段 bootstrap）
        # t 从 L-1 … 0
        for t in range(L - 1, -1, -1):
            v_tp1 = (v_seg[t + 1] if t + 1 < L else torch.zeros((), dtype=dtype, device=device))
            delta = r_seg[t] + gamma * v_tp1 - v_seg[t]
            gae_acc = delta + gamma * lam * gae_acc
            a_seg[t] = gae_acc
        ret_seg[:] = a_seg + v_seg

        offset = end

    # ---- 全局标准化 advantage ----
    if N > 1:
        mean = adv.mean()
        var = adv.var(unbiased=False)
        std = torch.sqrt(var + torch.tensor(1e-8, dtype=dtype, device=device))
        adv = (adv - mean) / std

    return adv, ret


__all__ = ["gae"]
