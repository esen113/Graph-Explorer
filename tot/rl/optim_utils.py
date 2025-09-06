# -*- coding: utf-8 -*-
"""
Optim 构建工具：只挑 LoRA 与 v_head 参数。
"""
from __future__ import annotations
from typing import List, Tuple, Dict
import torch


def _split_decay(params_named) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    decay, no_decay = [], []
    for n, p in params_named:
        if not p.requires_grad:
            continue
        lname = n.lower()
        if lname.endswith("bias") or "layernorm" in lname or lname.endswith("norm.weight") or ".ln_" in lname or lname.endswith(
".ln_f.weight") or lname.endswith(".norm.weight"):
            no_decay.append(p)
        else:
            decay.append(p)
    return decay, no_decay


def build_optimizer(
    model,
    lora_lr: float = 1e-4,
    vhead_lr: float = 5e-4,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    lora_named, vhead_named = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if "v_head" in name:
            vhead_named.append((name, p))
        elif "lora" in lname or "adapter" in lname:
            lora_named.append((name, p))

    param_groups: List[Dict] = []
    if lora_named:
        decay, no_decay = _split_decay(lora_named)
        if decay:
            param_groups.append({
                "params": decay, "lr": float(lora_lr), "weight_decay": float(weight_decay),
                "kind": "lora", "decay": True, "tag": "lora_decay"
            })
        if no_decay:
            param_groups.append({
                "params": no_decay, "lr": float(lora_lr), "weight_decay": 0.0,
                "kind": "lora", "decay": False, "tag": "lora_nodecay"
            })
    if vhead_named:
        decay, no_decay = _split_decay(vhead_named)
        if decay:
            param_groups.append({
                "params": decay, "lr": float(vhead_lr), "weight_decay": float(weight_decay),
                "kind": "v_head", "decay": True, "tag": "vhead_decay"
            })
        if no_decay:
            param_groups.append({
                "params": no_decay, "lr": float(vhead_lr), "weight_decay": 0.0,
                "kind": "v_head", "decay": False, "tag": "vhead_nodecay"
            })

    if not param_groups:
        raise RuntimeError("未找到可训练的 LoRA 或 v_head 参数：请确认已正确注入 LoRA 或添加 v_head。")

    return torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

