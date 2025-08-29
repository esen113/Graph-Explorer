# -*- coding: utf-8 -*-
"""
Optim 构建工具：只挑 LoRA 与 v_head 参数。
- LoRA：参数名常见 'lora_A', 'lora_B', 以及包含 'lora' 的权重
- v_head：TRL 风格 value head（参数路径中包含 'v_head'）
- 为 LoRA 与 v_head 分别设定学习率（lora_lr / vhead_lr）
- weight decay：对权重参数启用，对 bias / norm 关闭
- 返回 torch.optim.AdamW（必要时可在外面切换 fused=True）
"""

from __future__ import annotations
from typing import List, Tuple, Dict

import torch


def _split_decay(params_named) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    """把一组 (name, param) 按是否做 weight decay 拆分（bias/norm 不做 decay）。"""
    decay, no_decay = [], []
    for n, p in params_named:
        if not p.requires_grad:
            continue
        lname = n.lower()
        if lname.endswith("bias") or "layernorm" in lname or lname.endswith("norm.weight") or ".ln_" in lname or lname.endswith(".ln_f.weight") or lname.endswith(".norm.weight"):
            no_decay.append(p)
        else:
            decay.append(p)
    return decay, no_decay


def build_optimizer(
    model,
    lora_lr: float = 1e-4,
    vhead_lr: float = 1e-4,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    """
    只从模型中挑选 LoRA 与 v_head 参数构建 AdamW。
    返回的 optimizer 仅包含这些可训练参数（不会动到底座权重）。
    """
    lora_named = []
    vhead_named = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if "v_head" in name:
            vhead_named.append((name, p))
        elif "lora" in lname or "adapter" in lname:  # 适配常见 LoRA 命名
            lora_named.append((name, p))
        # 其它权重一律忽略（保持“最小 PPO”只更新 LoRA/v_head）

    param_groups = []

    if lora_named:
        decay, no_decay = _split_decay(lora_named)
        if decay:
            param_groups.append({"params": decay, "lr": float(lora_lr), "weight_decay": float(weight_decay)})
        if no_decay:
            param_groups.append({"params": no_decay, "lr": float(lora_lr), "weight_decay": 0.0})

    if vhead_named:
        decay, no_decay = _split_decay(vhead_named)
        if decay:
            param_groups.append({"params": decay, "lr": float(vhead_lr), "weight_decay": float(weight_decay)})
        if no_decay:
            param_groups.append({"params": no_decay, "lr": float(vhead_lr), "weight_decay": 0.0})

    if not param_groups:
        raise RuntimeError("未找到可训练的 LoRA 或 v_head 参数：请确认已正确注入 LoRA 或添加 v_head。")

    # AdamW（若需要 fused，可在 PyTorch 2.0+ CUDA 下自行改成 fused=True）
    opt = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    return opt
