# -*- coding: utf-8 -*-
"""
Train ToT with minimal PPO (Phase 1~5 loop) + Phase 7/8 refinements:
- Adaptive KL (optional)
- Save/Resume (LoRA + v_head + optim/sched + kl_coef/global_step)
- JSONL monitoring (lr, kl_coef, mem, kl)
- Optional LR scheduler (linear/cosine with warmup)
- Optional gradient accumulation (see update_minibatch signature)
- ★ Step-level logging: 一步一个文件（JSON + 可读 TXT，STATE 用完整 prompt）
"""

from __future__ import annotations
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256,garbage_collection_threshold:0.8")

import json
import math
import time
import random
import argparse
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

# Hub 辅助：仅在需要远程恢复 v_head 或 LoRA 时使用
try:
    from huggingface_hub import hf_hub_download
except Exception:
    hf_hub_download = None

# PPO core
from tot.rl.ppo_core import update_minibatch
from tot.rl.optim_utils import build_optimizer

# Project modules
from types import SimpleNamespace

from tot.env.graph_agent_env import GraphAgentEnv
from tot.chat_hf_wrapper import ChatHFWrapper
from tot.rl.sampler import EnvCursor, PromptProvider, RewardComputer, generate_for_batch
from tot.rl.token_stats import collate_experiences, compute_old
from tot.rl.kl_reward import build_kl_rewards
from tot.rl.advantages import gae
from tot.rl.hardness_book import HardnessBook, WeightedPlanner
from tot.agent.GraphAgent import GraphAgent
from tot.prompts.graph_prompts import graph_agent_prompt

import inspect

# ---------------------------- helpers ---------------------------- #

def _ensure_pad_id(tok) -> int:
    return int(tok.pad_token_id or tok.eos_token_id or 0)

def _bf16_ok() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()

def _guess_max_memory(reserve_gib: int = 4) -> Dict:
    mm = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            cap_gib = int(torch.cuda.get_device_properties(i).total_memory / (1024**3))
            mm[i] = f"{max(1, cap_gib - reserve_gib)}GiB"
    # 不返回 CPU 键，避免任何形式的 CPU offload
    return mm

def _chunks(xs: List, n: int):
    if n and n > 0:
        for i in range(0, len(xs), n):
            yield xs[i:i+n]
    else:
        yield xs

def _cuda_mem_snapshot() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"alloc_gb": 0.0, "reserved_gb": 0.0}
    return {
        "alloc_gb": float(torch.cuda.memory_allocated() / (1024**3)),
        "reserved_gb": float(torch.cuda.memory_reserved() / (1024**3)),
    }

def _safe_load_weights(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        # 旧版 PyTorch 不支持 weights_only
        return torch.load(path, map_location=map_location)

# --- 加载兜底：优先放到 CUDA，失败再回退到 CPU ---
def _load_any(path: str):
    try:
        return torch.load(path, map_location="cuda")
    except Exception:
        return torch.load(path, map_location="cpu")

def _attach_v_head_if_missing(model) -> None:
    if getattr(model, "v_head", None) is not None:
        return
    hid = getattr(model.config, "hidden_size", None) \
          or getattr(model.config, "n_embd", None) \
          or model.get_input_embeddings().embedding_dim
    # v_head should follow the device of the output embeddings to avoid cross-device copies
    try:
        dev_out = model.get_output_embeddings().weight.device
    except Exception:
        dev_out = getattr(getattr(model, "lm_head", None), "weight", next(model.parameters())).device
    model.v_head = nn.Linear(int(hid), 1, bias=False).to(dev_out)
    for p in model.v_head.parameters():
        p.requires_grad = True

# 纯 GPU 保存优化器；提供开关以便需要时转存 CPU 版
SAVE_OPTIM_ON_CPU = False  # 可由 CLI: --save-optim-on-cpu 覆盖
def _optim_state_to_cpu(optimizer):
    """返回 optimizer.state_dict()；默认不把张量搬到 CPU。
       如果 SAVE_OPTIM_ON_CPU=True，则把状态张量转到 CPU，便于跨机器/单卡恢复。"""
    sd = optimizer.state_dict()
    if not SAVE_OPTIM_ON_CPU:
        return sd
    for st in sd.get("state", {}).values():
        if not isinstance(st, dict):
            continue
        for k, v in list(st.items()):
            if torch.is_tensor(v):
                st[k] = v.detach().cpu()
    return sd

def _align_optim_state_to_params(optimizer) -> int:
    """
    Align loaded optimizer state tensors to each param's device & dtype.
    Keep 'step' on CPU (int64). Return number of tensors realigned.
    """
    moved = 0
    for p, st in optimizer.state.items():
        if not isinstance(st, dict):
            continue
        for k, v in list(st.items()):
            if torch.is_tensor(v):
                # 注：大多数优化器的 'step' 是 Python int，无需搬设备；
                # 仅当它是张量时，强制到 CPU int64，避免潜在 pickling/设备错误。
                if k == "step":
                    # 用 Python int，避免产生任何 CPU/CUDA 张量
                    st[k] = int(v.item() if torch.is_tensor(v) else int(v))
                    continue
                new_v = v.to(device=p.device, dtype=p.dtype, non_blocking=True)
                if (new_v.device != v.device) or (new_v.dtype != v.dtype):
                    moved += 1
                st[k] = new_v
    return moved

# ---------------- helpers: optimizer device-split ---------------- #
def _optimizer_has_mixed_devices(optimizer) -> bool:
    for g in optimizer.param_groups:
        devs = {str(p.device) for p in g.get("params", []) if p is not None}
        if len(devs) > 1:
            return True
    return False

def _build_adamw_by_device(policy,
                           lora_lr: float, vhead_lr: float,
                           lora_wd: float, vhead_wd: float):
    """将 lora / v_head 按设备各自分桶，重建 AdamW；确保每组只含同一设备的张量。"""
    buckets = {"lora": {}, "v_head": {}}
    for n, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        lname = n.lower()
        key = "v_head" if ("v_head" in n) else ("lora" if (("lora" in lname) or ("adapter" in lname)) else None)
        if key is None:
            continue
        buckets[key].setdefault(str(p.device), []).append(p)

    groups = []
    for dev, params in buckets["lora"].items():
        groups.append({
            "params": params, "lr": float(lora_lr), "weight_decay": float(lora_wd),
            "kind": "lora", "tag": f"lora@{dev}"
        })
    for dev, params in buckets["v_head"].items():
        groups.append({
            "params": params, "lr": float(vhead_lr), "weight_decay": float(vhead_wd),
            "kind": "v_head", "tag": f"v_head@{dev}"
        })

    # 关键：禁用 foreach，以免将来 PyTorch 又把跨设备 list 打包（更保险）
    try:
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    except TypeError:
        # 旧版 torch 没有 foreach 参数
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    return opt


def _ensure_kind_tags_or_rebuild(policy, optimizer, args):
    kinds = [str(g.get("kind", "")) for g in optimizer.param_groups]
    if not any(k in ("lora", "v_head") for k in kinds):
        print("[optim][fix] missing 'kind' tags; rebuilding AdamW by device with explicit kinds.")
        return _build_adamw_by_device(
            policy,
            args.lora_lr, args.vhead_lr,
            args.lora_weight_decay, args.vhead_weight_decay,
        )
    return optimizer


def _apply_wd_by_kind(optimizer, lora_wd: float, vhead_wd: float):
    """强制把各 param_group 的 weight_decay 改成我们期望的值（按 kind）。"""
    changed = 0
    for g in optimizer.param_groups:
        label = str(g.get("kind", "") or g.get("tag", ""))
        if "lora" in label:
            if float(g.get("weight_decay", 0.0)) != float(lora_wd):
                g["weight_decay"] = float(lora_wd)
                changed += 1
        elif "v_head" in label:
            if float(g.get("weight_decay", 0.0)) != float(vhead_wd):
                g["weight_decay"] = float(vhead_wd)
                changed += 1
    if changed:
        print(f"[optim] override weight_decay by kind (changed_groups={changed})")

def _save_checkpoint(model, optimizer, scheduler, save_dir: str, step: int, train_state: Dict):
    os.makedirs(save_dir, exist_ok=True)
    # LoRA adapters (peft)
    try:
        model.save_pretrained(save_dir)
    except Exception as e:
        print(f"[ckpt][warn] save_pretrained failed: {e}")
    # value head
    try:
        torch.save(model.v_head.state_dict(), os.path.join(save_dir, "v_head.pt"))
    except Exception as e:
        print(f"[ckpt][warn] save v_head failed: {e}")
    # optimizer / scheduler
    try:
        opt_sd = _optim_state_to_cpu(optimizer)  # 受 SAVE_OPTIM_ON_CPU 控制
        torch.save(opt_sd, os.path.join(save_dir, "optim.pt"), pickle_protocol=5)
    except Exception as e:
        print(f"[ckpt][warn] save optim failed: {e}")
    try:
        if scheduler is not None:
            torch.save(scheduler.state_dict(), os.path.join(save_dir, "sched.pt"))
    except Exception as e:
        print(f"[ckpt][warn] save scheduler failed: {e}")
    # train state
    try:
        with open(os.path.join(save_dir, "train_state.json"), "w", encoding="utf-8") as f:
            json.dump({"step": step, **train_state}, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[ckpt][warn] save train_state failed: {e}")
    print(f"[ckpt] saved => {save_dir}")

def _load_resume(policy_base, resume_dir: str):
    """Load LoRA adapter into base model; return peft model or None if failed."""
    try:
        model = PeftModel.from_pretrained(policy_base, resume_dir)
        print(f"[resume] loaded LoRA adapter from {resume_dir}")
        return model
    except Exception as e:
        print(f"[resume][warn] failed to load LoRA from {resume_dir}: {e}")
        return None

def _open_jsonl(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return open(path, "a", encoding="utf-8")

def _build_scheduler(optimizer, sched_type: str, warmup_steps: int, total_steps: int):
    if sched_type == "none":
        return None
    warmup = max(0, int(warmup_steps))
    total = max(warmup + 1, int(total_steps))

    def lr_lambda(step):
        if step < warmup:
            return float(step) / float(max(1, warmup))
        progress = (step - warmup) / float(max(1, total - warmup))
        progress = min(max(progress, 0.0), 1.0)
        if sched_type == "linear":
            return 1.0 - progress
        if sched_type == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0

    return LambdaLR(optimizer, lr_lambda=lr_lambda)

def _one_line(s: str) -> str:
    try:
        return " ".join((s or "").split())
    except Exception:
        return str(s)


# ---------------------------- args ---------------------------- #

def build_argparser():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Models
    ap.add_argument("--model-id", default=os.environ.get("MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct"))
    ap.add_argument("--ref-model-id", default=os.environ.get("REF_MODEL_ID", None))
    ap.add_argument("--ref-policy-init", action="store_true",
                    help="Use initial policy (base + loaded LoRA) as the frozen reference model. "
                         "Recommended when resuming from a LoRA checkpoint (e.g., step_000050).")

    # Data / env
    ap.add_argument("--dataset", default=os.environ.get("TOT_DATASET", "biomedical"))
    ap.add_argument("--data-dir", default=None,
                    help="Optional override for dataset directory. "
                         "Defaults to tot/data/<dataset> when using json backend.")
    ap.add_argument("--kg-backend", choices=["json", "freebase_sparql"], default="json",
                    help="Knowledge graph backend used by GraphAgent.")
    ap.add_argument("--schema-mode", choices=["strict", "light"], default=None,
                    help="Optional override for schema validation mode. "
                         "Defaults to strict for json, light for freebase.")
    ap.add_argument("--freebase-sparql-url", default=None,
                    help="Freebase SPARQL endpoint URL.")
    ap.add_argument("--freebase-odbc-dsn", default=None,
                    help="Optional ODBC DSN when connecting to Freebase via Virtuoso.")
    ap.add_argument("--freebase-odbc-host", default=None,
                    help="Freebase ODBC host (fallback when DSN not provided).")
    ap.add_argument("--freebase-odbc-port", default=None,
                    help="Freebase ODBC port (fallback when DSN not provided).")
    ap.add_argument("--freebase-odbc-user", default=None,
                    help="Freebase ODBC username; defaults to FREEBASE_DBA_USER env.")
    ap.add_argument("--freebase-odbc-password", default=None,
                    help="Freebase ODBC password; defaults to FREEBASE_DBA_PASSWORD env.")
    ap.add_argument("--freebase-alias", default=None,
                    help="Optional alias table (tsv) mapping surface forms to MIDs.")

    ap.add_argument("--reason-max", type=int, default=50)
    ap.add_argument("--json-max", type=int, default=70)
    ap.add_argument(
        "--refl-char-budget",
        type=int,
        default=None,
        help="若为空，用 reason_max + json_max",
    )

    # Rollout
    ap.add_argument("--steps", type=int, default=8, help="rollouts per iter (sequential)")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max-new-thought", type=int, default=256)
    ap.add_argument("--max-new-action", type=int, default=128)
    ap.add_argument("--max-new-reflection", type=int, default=256)

    # PPO / reward
    ap.add_argument("--kl-coef", type=float, default=0.02)
    ap.add_argument("--kl-target", type=float, default=0.02)
    ap.add_argument("--kl-adapt", action="store_true", help="enable adaptive KL")
    ap.add_argument("--kl-min", type=float, default=1e-4)
    ap.add_argument("--kl-max", type=float, default=0.5)
    ap.add_argument("--kl-up-mul", type=float, default=1.5)
    ap.add_argument("--kl-down-div", type=float, default=1.5)

    ap.add_argument("--stage-reward", type=float, default=0.25)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.0, help="entropy coef; 0 to disable")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--adv-tau", type=float,
                    default=float(os.getenv("ADV_TAU", "0.3")),
                    help="shrink-to-mean coef (recommend 0.2~0.5)")
    ap.add_argument("--adv-mean-cap", type=float,
                    default=float(os.getenv("ADV_MEAN_CAP", "0.2")),
                    help="cap for residual mean shift (recommend 0.1~0.3)")

    # --- 3-phase schedule ---
    ap.add_argument("--phase-a-iters", type=int, default=5,
                    help="段A轮数：REINFORCE，baseline=0，v_head关闭")
    ap.add_argument("--phase-b-iters", type=int, default=8,
                    help="段B轮数：只训练critic，不参与adv")
    ap.add_argument("--ramp-iters", type=int, default=10,
                    help="段C渐变轮数：baseline从0→1，vf从B→C")

    # vf系数在各段的目标值
    ap.add_argument("--vf-coef-a", type=float, default=0.0)
    ap.add_argument("--vf-coef-b", type=float, default=0.02)
    ap.add_argument("--vf-coef-c", type=float, default=0.10)

    # 各段学习率（按参数组 kind 调度）
    ap.add_argument("--lora-lr-a", type=float, default=1e-4)
    ap.add_argument("--lora-lr-b", type=float, default=0.0)
    ap.add_argument("--lora-lr-c", type=float, default=1e-4)

    ap.add_argument("--vhead-lr-a", type=float, default=0.0)
    ap.add_argument("--vhead-lr-b", type=float, default=3e-6)
    ap.add_argument("--vhead-lr-c", type=float, default=3e-6)

    # baseline 渐变范围
    ap.add_argument("--adv-baseline-scale-start", type=float, default=0.0)
    ap.add_argument("--adv-baseline-scale-end", type=float, default=1.0)

    # value 损失类型与 Huber δ
    ap.add_argument("--value-loss-type", choices=["mse", "huber"], default="huber")
    ap.add_argument("--value-huber-delta", type=float, default=1.0)

    # 只在 action tokens 上训练 value；thought/reflection 可给权重（默认 0）
    ap.add_argument("--value-weight-action", type=float, default=1.0)
    ap.add_argument("--value-weight-thought", type=float, default=0.0)
    ap.add_argument("--value-weight-reflection", type=float, default=0.0)
    # NEW: 反思细分权重（默认 0，保持旧行为）
    ap.add_argument("--value-weight-reflection-thought", type=float, default=0.0)
    ap.add_argument("--value-weight-reflection-action",  type=float, default=0.0)

    # Train schedule
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=0, help="split experiences per PPO update")
    ap.add_argument("--acc-steps", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--seed", type=int, default=1234)

    # LoRA / optim
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--vhead-lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lora-weight-decay", type=float, default=0.0,
                    help="Weight decay for LoRA parameters (A/B). Recommended 0.0~1e-4.")
    ap.add_argument("--vhead-weight-decay", type=float, default=0.01,
                    help="Weight decay for value head. Recommended ~1e-2.")

    # Scheduler
    ap.add_argument("--lr-sched", choices=["none", "linear", "cosine"], default="none")
    ap.add_argument("--warmup-steps", type=int, default=0)

    # System / memory
    ap.add_argument("--reserve-gib", type=int, default=4, help="per-GPU memory reserve for sharding")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--save-dir", default="ckpts/minippo")
    ap.add_argument("--log-file", default="logs/minippo_train.jsonl")
    ap.add_argument("--resume", default="", help="path to a previous checkpoint dir")
    # === NEW: 从 Hugging Face 直接恢复 ===
    ap.add_argument("--resume_hub", default="", help="HF repo id, e.g. org/repo")
    ap.add_argument("--resume_subfolder", default=None, help="subfolder inside repo, e.g. step_000030_upload")
    ap.add_argument("--resume_revision", default=None, help="branch/tag/commit, e.g. main")
    ap.add_argument("--resume-optim", choices=["auto", "on", "off"], default="auto",
                    help="是否恢复优化器/调度器状态。auto=训练脚本默认加载；推理/评测建议传 off。")

    # Penalties used by RewardComputer
    ap.add_argument("--penalty-parse", type=float, default=0.1)
    ap.add_argument("--penalty-dup-thought", type=float, default=0.1)
    ap.add_argument("--penalty-tool", type=float, default=0.1)
    ap.add_argument("--penalty-default", type=float, default=0.1,
                    help="fallback penalty for any unknown error code")
    ap.add_argument("--penalty-reflection-mul", type=float, default=0.4,
                    help="multiplier when an explicit error leads to reflection")
    ap.add_argument("--penalty-enter-reflection-base", type=float, default=0.0,
                    help="base penalty when entering reflection without explicit error (0=off)")
    ap.add_argument("--penalty-reflection-only-if-error", action="store_true",
                    help="only apply reflection multiplier if err_code is present")
    ap.add_argument("--penalty-thought-contam", type=float, default=0.08)
    ap.add_argument("--term-fail-penalty", type=float, default=0.3)
    ap.add_argument("--term-success-thr", type=float, default=0.999)
    ap.add_argument("--term-penalty-mode", choices=["subtract", "override"], default="subtract")
    ap.add_argument("--term-punish-wrong", action="store_true",
                    help="启用：对终局错误施加负回报（默认关闭，传此开关即开启）")

    # --- Per-step files (one file per step) ---
    ap.add_argument("--log-steps", action="store_true",
                    help="启用步级日志（配合 --step-dir 写“一步一个文件”）")
    ap.add_argument("--step-dir", default="logs/minippo_steps_dir",
                    help="每一步写成独立文件的目录根（dataset/run_tag/iter_xxx/step_*.json|txt）")
    ap.add_argument("--step-run-tag", default="",
                    help="本次 run 的标识（默认时间戳）；用于 step-dir/<dataset>/<run_tag>/")
    ap.add_argument("--prompt-max-chars", type=int, default=2000,
                    help="仅用于 console/pretty 的可读截断；文件内使用完整 prompt_full")
    ap.add_argument("--dump-prompts-full", action="store_true",
                    help="历史兼容，无影响：文件内始终写 prompt_full")
    ap.add_argument("--log-steps-stdout", action="store_true",
                    help="把精简版步级日志也打印到控制台")

    # Chat 强校验：不走 chat 模板就直接退出
    ap.add_argument("--require-chat", action="store_true",
                    help="assert chat templating is used; abort if not")

    # Sampling
    ap.add_argument("--sample-mode", choices=["epoch","sequence","random"], default="epoch",
                    help="Episode sampling: epoch=无放回且每轮打乱；sequence=固定顺序轮转；random=有放回随机。")
    # Dynamic difficulty sampling (HardnessBook)
    ap.add_argument("--dds", action="store_true", help="启用动态难度采样（HardnessBook）")
    ap.add_argument("--scorebook", default="logs/hardness_book.json", help="HardnessBook JSON 文件路径")
    ap.add_argument("--dds-K", type=int, default=64, help="滑窗长度 K")
    ap.add_argument("--dds-eps", type=float, default=0.02, help="采样保底权重 eps")
    ap.add_argument("--dds-w-steps", type=float, default=0.2, help="步数权重系数")
    ap.add_argument("--dds-w-errs", type=float, default=0.1, help="错误次数权重系数")
    ap.add_argument("--dds-w-tokens", type=float, default=0.0, help="token 使用权重系数")
    ap.add_argument("--dds-steps-ref", type=float, default=8.0, help="步数归一化参考值")
    ap.add_argument("--dds-errs-ref", type=float, default=2.0, help="错误归一化参考值")
    ap.add_argument("--dds-tokens-ref", type=float, default=512.0, help="token 归一化参考值")
    ap.add_argument("--dds-recency-R", type=int, default=10, help="recency boost 的线性饱和步数")
    ap.add_argument("--dds-cold-bonus", type=float, default=0.5, help="未见题目的加成")
    # --- 新增：一键可移植开关（保存优化器状态为 CPU 张量） ---
    ap.add_argument("--save-optim-on-cpu", action="store_true",
                    help="把优化器状态保存为 CPU 张量，便于跨机器/单卡恢复（默认关闭，纯 GPU 保存）")

    return ap


# ---------------------------- main ---------------------------- #

def main():
    args = build_argparser().parse_args()
    if args.refl_char_budget is None:
        args.refl_char_budget = args.reason_max + args.json_max
    # 允许通过 CLI 控制是否把 optim 状态保存为 CPU
    global SAVE_OPTIM_ON_CPU
    SAVE_OPTIM_ON_CPU = bool(args.save_optim_on_cpu)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    ref_id = args.ref_model_id or args.model_id
    print("[cfg] model =", args.model_id, "| ref =", ref_id)
    print("[cfg] dataset =", args.dataset, "| backend =", args.kg_backend,
          "| iters =", args.iters, "| steps =", args.steps,
          "| epochs =", args.epochs, "| micro-batch =", args.micro_batch, "| acc-steps =", args.acc_steps)
    print("[cfg] kl: coef=", args.kl_coef, "target=", args.kl_target, "adapt=", args.kl_adapt)
    print("[cfg] sched:", args.lr_sched, "warmup=", args.warmup_steps)

    # ---- per-step 输出根目录：logs/minippo_steps_dir/<dataset>/<run_tag>/ ----
    run_ts = time.strftime("%Y%m%d_%H%M%S")
    run_tag = args.step_run_tag or run_ts
    step_root = os.path.join(args.step_dir, args.dataset, run_tag)
    if args.log_steps:
        os.makedirs(step_root, exist_ok=True)
        print(f"[steps] per-step files will be saved under: {step_root}")

    # tokenizer
    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    pad_id = _ensure_pad_id(tok)

    # QLoRA config
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=(torch.bfloat16 if _bf16_ok() else torch.float16),
    )
    max_memory_gpu_only = {
        i: v for i, v in _guess_max_memory(args.reserve_gib).items() if isinstance(i, int)
    }

    # build policy (train)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_cfg,
        device_map="balanced",
        max_memory=max_memory_gpu_only,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    base = prepare_model_for_kbit_training(base)

    from tot.rl.optim_utils import build_optimizer  # ensure import
    # —— NEW: 恢复优先级：记录 LoRA 来源（hub/local/new） —— #
    policy = None
    lora_src = "new"
    if args.resume_hub:
        if args.resume:
            print("[resume][note] both --resume_hub and --resume provided; prefer --resume_hub.")
        try:
            policy = PeftModel.from_pretrained(
                base, args.resume_hub,
                subfolder=args.resume_subfolder,
                revision=args.resume_revision
            )
            sub = f"/{args.resume_subfolder}" if args.resume_subfolder else ""
            rev = f"@{args.resume_revision}" if args.resume_revision else ""
            lora_src = "hub"
            print(f"[resume] LoRA from Hub: {args.resume_hub}{sub}{rev}")
        except Exception as e:
            print(f"[resume][warn] failed to load LoRA from Hub: {e}")
            policy = None
    if policy is None and args.resume:
        maybe_peft = _load_resume(base, args.resume)
        if maybe_peft is not None:
            lora_src = "local"
        policy = maybe_peft
    if policy is None:
        # 首训：按当前超参新建 LoRA
        policy = get_peft_model(
            base,
            LoraConfig(
                r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
                target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        lora_src = "new"

    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(policy, "config"):
        policy.config.use_cache = False

    # freeze base; only LoRA + v_head trainable
    for n, p in policy.named_parameters():
        lname = n.lower()
        p.requires_grad_(("lora" in lname) or ("adapter" in lname) or ("v_head" in n))

    dev = next(policy.parameters()).device
    print(f"[device] primary={dev} bf16_ok={_bf16_ok()} shards={getattr(policy, 'hf_device_map', None)}")
    try: torch.backends.cuda.matmul.allow_tf32 = True
    except Exception: pass

    # --------- ★ ref 常驻（4-bit）---------
    # 当 --ref-policy-init 打开时：让 ref = policy 初始化时的快照（base + LoRA@step50 等）
    # 否则仍然用纯 base 作为 ref。
    def _build_ref_base():
        return AutoModelForCausalLM.from_pretrained(
            ref_id,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=(torch.bfloat16 if _bf16_ok() else torch.float16),
            ),
            device_map="balanced",
            max_memory=max_memory_gpu_only,  # 禁止 CPU offload
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )

    if getattr(args, "ref_policy_init", False):
        # 用“与 policy 同源”的 LoRA 构建 ref
        ref_base = _build_ref_base()
        try:
            if lora_src == "hub" and args.resume_hub:
                ref = PeftModel.from_pretrained(
                    ref_base,
                    args.resume_hub,
                    subfolder=args.resume_subfolder,
                    revision=args.resume_revision
                )
                print("[ref] built from Hub LoRA to mirror policy init.")
            elif lora_src == "local" and args.resume:
                ref = PeftModel.from_pretrained(ref_base, args.resume)
                print("[ref] built from local LoRA to mirror policy init.")
            else:
                # policy 是“新建 LoRA”的情况：通常 LoRA 为零起点，不影响基线 KL；
                # 直接回退为纯 base 也能获得 KL≈0 的起点。
                ref = ref_base
                print("[ref][note] policy LoRA is new; using base-only ref (zero-init LoRA -> KL≈0 at init).")
        except Exception as e:
            print(f"[ref][warn] failed to build ref from policy init: {e}; fallback to base-only ref.")
            ref = ref_base
    else:
        ref = _build_ref_base()

    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    # v_head attach & load
    _attach_v_head_if_missing(policy)
    # P0‑2: 强制 value head 为 FP32，数值更稳
    policy.v_head.float()
    # —— NEW: v_head 同步支持 Hub / 本地 —— #
    if args.resume_hub:
        if hf_hub_download is None:
            print("[resume][warn] huggingface_hub not installed; cannot fetch v_head.pt from Hub.")
        else:
            try:
                vhead_path = hf_hub_download(
                    repo_id=args.resume_hub,
                    filename="v_head.pt",
                    subfolder=args.resume_subfolder,
                    revision=args.resume_revision
                )
                sd = _safe_load_weights(vhead_path, map_location=dev)
                policy.v_head.load_state_dict(sd, strict=False)
                print("[resume] v_head loaded from Hub.")
            except Exception as e:
                print("[resume][warn] failed to load v_head from Hub:", e)
    elif args.resume:
        vhead_path = os.path.join(args.resume, "v_head.pt")
        if os.path.isfile(vhead_path):
            try:
                sd = _safe_load_weights(vhead_path, map_location=dev)
                policy.v_head.load_state_dict(sd, strict=False)
                print("[resume] v_head loaded from local checkpoint.")
            except Exception as e:
                print("[resume][warn] v_head load failed:", e)

    # optimizer
    try:
        optimizer = build_optimizer(policy, lora_lr=args.lora_lr, vhead_lr=args.vhead_lr,
                                    weight_decay=args.weight_decay)
    except Exception as e:
        print(f"[optim][warn] build_optimizer failed: {e}. Fallback to v_head only.")
        params = [p for n, p in policy.named_parameters() if "v_head" in n and p.requires_grad]
        try:
            optimizer = torch.optim.AdamW(params, lr=args.vhead_lr, betas=(0.9, 0.95), eps=1e-8,
                                          weight_decay=args.vhead_weight_decay, foreach=False)
        except TypeError:
            optimizer = torch.optim.AdamW(params, lr=args.vhead_lr, betas=(0.9, 0.95), eps=1e-8,
                                          weight_decay=args.vhead_weight_decay)

    # ensure param groups have proper kind tags, then enforce weight decay by kind
    optimizer = _ensure_kind_tags_or_rebuild(policy, optimizer, args)
    _apply_wd_by_kind(optimizer, args.lora_weight_decay, args.vhead_weight_decay)

    # ★ NEW: 如检测到某个 group 混入多个设备，按设备重建优化器（并禁用 foreach）
    if _optimizer_has_mixed_devices(optimizer):
        print("[optim][fix] mixed-device param groups detected; rebuilding AdamW by device (foreach=False).")
        optimizer = _build_adamw_by_device(policy,
                                           args.lora_lr, args.vhead_lr,
                                           args.lora_weight_decay, args.vhead_weight_decay)
        _apply_wd_by_kind(optimizer, args.lora_weight_decay, args.vhead_weight_decay)

    # ---------------- resume optimizer/scheduler state + kl_coef/global_step --------------
    def _should_resume_optim(args) -> bool:
        if args.resume_optim == "on":
            return True
        if args.resume_optim == "off":
            return False
        # auto: 本脚本是训练脚本，默认加载优化器/调度器
        return True

    global_step = 0
    loaded_any_optim = False
    scheduler_state = None
    scheduler = None

    if not _should_resume_optim(args):
        print("[resume] skip optimizer/scheduler resume due to --resume-optim=off")
    else:
        prefer_hub = (lora_src == "hub")

        def _resume_local() -> bool:
            nonlocal global_step, scheduler_state, optimizer
            loaded = False
            if args.resume:
                try:
                    opt_path = os.path.join(args.resume, "optim.pt")
                    if os.path.isfile(opt_path):
                        state = _load_any(opt_path)  # 优先 CUDA，失败回退 CPU
                        optimizer.load_state_dict(state)
                        moved = _align_optim_state_to_params(optimizer)
                        optimizer = _ensure_kind_tags_or_rebuild(policy, optimizer, args)
                        _apply_wd_by_kind(optimizer, args.lora_weight_decay, args.vhead_weight_decay)
                        print(f"[resume] optimizer state (local) loaded & aligned (moved_tensors={moved}).")
                        loaded = True
                except Exception as e:
                    print("[resume][warn] optimizer state (local) load failed:", e)

                try:
                    sch_path = os.path.join(args.resume, "sched.pt")
                    if os.path.isfile(sch_path):
                        scheduler_state = _load_any(sch_path)
                        print("[resume] scheduler state (local) loaded.")
                except Exception as e:
                    print("[resume][warn] scheduler state (local) load failed:", e)

                try:
                    ts_path = os.path.join(args.resume, "train_state.json")
                    if os.path.isfile(ts_path):
                        with open(ts_path, "r", encoding="utf-8") as f:
                            state = json.load(f)
                        args.kl_coef = float(state.get("kl_coef", args.kl_coef))
                        global_step = int(state.get("global_step", global_step))
                        print(f"[resume] train_state (local): kl_coef={args.kl_coef}, global_step={global_step}")
                except Exception as e:
                    print("[resume][warn] train_state (local) load failed:", e)
            return loaded

        def _resume_hub() -> bool:
            nonlocal global_step, scheduler_state, optimizer
            loaded = False
            if args.resume_hub:
                if hf_hub_download is None:
                    print("[resume][warn] huggingface_hub not installed; cannot fetch optim/sched/train_state from Hub.")
                else:
                    # optim.pt
                    try:
                        opt_repo_path = None
                        try:
                            opt_repo_path = hf_hub_download(
                                repo_id=args.resume_hub,
                                filename="optim.pt",
                                subfolder=args.resume_subfolder,
                                revision=args.resume_revision
                            )
                        except Exception:
                            opt_repo_path = None
                        if opt_repo_path:
                            state = _load_any(opt_repo_path)
                            optimizer.load_state_dict(state)
                            moved = _align_optim_state_to_params(optimizer)
                            optimizer = _ensure_kind_tags_or_rebuild(policy, optimizer, args)
                            _apply_wd_by_kind(optimizer, args.lora_weight_decay, args.vhead_weight_decay)
                            print(f"[resume] optimizer state (hub) loaded & aligned (moved_tensors={moved}).")
                            loaded = True
                        else:
                            print("[resume] optim.pt not found in Hub; optimizer starts cold.")
                    except Exception as e:
                        print("[resume][warn] optimizer state (hub) load failed:", e)

                    # sched.pt
                    try:
                        sch_repo_path = None
                        try:
                            sch_repo_path = hf_hub_download(
                                repo_id=args.resume_hub,
                                filename="sched.pt",
                                subfolder=args.resume_subfolder,
                                revision=args.resume_revision
                            )
                        except Exception:
                            sch_repo_path = None
                        if sch_repo_path:
                            scheduler_state = _load_any(sch_repo_path)
                            print("[resume] scheduler state (hub) loaded.")
                    except Exception as e:
                        print("[resume][warn] scheduler state (hub) load failed:", e)

                    # train_state.json
                    try:
                        ts_repo_path = None
                        try:
                            ts_repo_path = hf_hub_download(
                                repo_id=args.resume_hub,
                                filename="train_state.json",
                                subfolder=args.resume_subfolder,
                                revision=args.resume_revision
                            )
                        except Exception:
                            ts_repo_path = None
                        if ts_repo_path:
                            with open(ts_repo_path, "r", encoding="utf-8") as f:
                                state = json.load(f)
                            args.kl_coef = float(state.get("kl_coef", args.kl_coef))
                            global_step = int(state.get("global_step", global_step))
                            print(f"[resume] train_state (hub): kl_coef={args.kl_coef}, global_step={global_step}")
                    except Exception as e:
                        print("[resume][warn] train_state (hub) load failed:", e)
            return loaded

        if prefer_hub:
            loaded_any_optim = _resume_hub()
            if not loaded_any_optim:
                loaded_any_optim = _resume_local()
        else:
            loaded_any_optim = _resume_local()
            if not loaded_any_optim:
                loaded_any_optim = _resume_hub()

    if _should_resume_optim(args) and not loaded_any_optim:
        print("[resume] no optimizer state found (local/hub); optimizer starts cold.")

    # —— resume 之后兜底：如被 ckpt 覆盖回“混设备”分组，重建优化器（会丢失已加载的动量，但避免崩溃）
    if _optimizer_has_mixed_devices(optimizer):
        print("[resume][fix] mixed-device param groups after resume; rebuilding AdamW by device (dropping loaded optim state).")
        optimizer = _build_adamw_by_device(policy,
                                           args.lora_lr, args.vhead_lr,
                                           args.lora_weight_decay, args.vhead_weight_decay)
        _apply_wd_by_kind(optimizer, args.lora_weight_decay, args.vhead_weight_decay)
        scheduler_state = None

    # 现在 optimizer 已最终确定，再构建/重建 scheduler
    mb_per_iter = (1 if args.micro_batch == 0 else max(1, math.ceil(args.steps / float(args.micro_batch))))
    opt_steps_per_iter = max(1, math.ceil(mb_per_iter / max(1, args.acc_steps))) * max(1, args.epochs)
    total_opt_steps = int(args.iters * opt_steps_per_iter)
    scheduler = _build_scheduler(optimizer, args.lr_sched, args.warmup_steps, total_opt_steps)
    if scheduler_state is not None:
        try:
            scheduler.load_state_dict(scheduler_state)
            print("[resume] scheduler state loaded.")
        except Exception as e:
            print("[resume][warn] scheduler state load failed:", e)

    # —— 可选：对齐后健诊断（方便排查）
    try:
        bad = 0
        for p, st in optimizer.state.items():
            if not isinstance(st, dict):
                continue
            for k, v in st.items():
                if torch.is_tensor(v) and k != "step":
                    if v.device != p.device or v.dtype != p.dtype:
                        bad += 1
        if bad > 0:
            print(f"[resume][warn] {bad} optimizer state tensors still mismatched after alignment.")
    except Exception:
        pass
    # --------------------------------------------------------------------------------------

    # Env & helpers
    helper = ChatHFWrapper(model=policy, tokenizer=tok)
    data_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    default_dataset_dir = os.path.join(data_root, args.dataset)
    dataset_dir = args.data_dir or default_dataset_dir
    dataset_dir_exists = bool(dataset_dir and os.path.isdir(dataset_dir))
    if dataset_dir and not dataset_dir_exists:
        if args.kg_backend != "freebase_sparql":
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
        else:
            print(f"[cfg][warn] dataset directory not found: {dataset_dir}; continue without local graph.")
            dataset_dir_exists = False

    agent_cfg = SimpleNamespace()
    agent_cfg.dataset = args.dataset
    agent_cfg.path = dataset_dir or default_dataset_dir
    agent_cfg.kg_backend = args.kg_backend
    agent_cfg.stage_budget = 6
    agent_cfg.temperature = float(args.temperature)
    setattr(agent_cfg, "eval_mode", "exact")
    if args.schema_mode:
        agent_cfg.schema_mode = args.schema_mode
    if hasattr(args, "reason_max"):
        agent_cfg.reason_max = int(args.reason_max)
    if hasattr(args, "json_max"):
        agent_cfg.json_max = int(args.json_max)
    if getattr(args, "refl_char_budget", None) is not None:
        agent_cfg.refl_char_budget = int(args.refl_char_budget)
    if args.kg_backend == "freebase_sparql":
        if args.freebase_sparql_url:
            agent_cfg.freebase_sparql_url = args.freebase_sparql_url
            os.environ["FREEBASE_SPARQL_URL"] = args.freebase_sparql_url
        if args.freebase_odbc_dsn:
            agent_cfg.freebase_odbc_dsn = args.freebase_odbc_dsn
            os.environ["FREEBASE_ODBC_DSN"] = args.freebase_odbc_dsn
        if args.freebase_odbc_host:
            agent_cfg.freebase_odbc_host = args.freebase_odbc_host
            os.environ["FREEBASE_SQL_HOST"] = args.freebase_odbc_host
        if args.freebase_odbc_port:
            agent_cfg.freebase_odbc_port = args.freebase_odbc_port
            os.environ["FREEBASE_SQL_PORT"] = str(args.freebase_odbc_port)
        if args.freebase_alias:
            agent_cfg.freebase_alias = args.freebase_alias
        if args.freebase_odbc_user:
            os.environ["FREEBASE_DBA_USER"] = args.freebase_odbc_user
        if args.freebase_odbc_password:
            os.environ["FREEBASE_DBA_PASSWORD"] = args.freebase_odbc_password

    prompt_template = graph_agent_prompt
    agent = GraphAgent(helper, agent_cfg, prompt_template)
    if not hasattr(agent, "args"):
        setattr(agent, "args", agent_cfg)

    env = GraphAgentEnv(
        agent=agent,
        stage_reward=float(args.stage_reward),
        final_success_reward=1.0,
        dataset_name=args.dataset,
        data_dir=dataset_dir if dataset_dir_exists else None,
    )
    book: Optional[HardnessBook] = None
    planner: Optional[WeightedPlanner] = None
    next_qa_fn = None
    episode_recorder = None
    if args.dds:
        book = HardnessBook(
            path=args.scorebook,
            K=args.dds_K,
            eps=args.dds_eps,
            steps_ref=args.dds_steps_ref,
            errs_ref=args.dds_errs_ref,
            tokens_ref=args.dds_tokens_ref,
            w_s=args.dds_w_steps,
            w_e=args.dds_w_errs,
            w_t=args.dds_w_tokens,
            cold_bonus=args.dds_cold_bonus,
            recency_R=args.dds_recency_R,
        )
        planner = WeightedPlanner(dataset=list(env.dataset), book=book, seed=args.seed)
        planner.plan(steps=args.steps, now_iter=1)

        def _next_qa() -> Tuple[str, str, Optional[str]]:
            return planner.next_qa()

        def _record_episode(qid: str, passed: bool, steps: int, errs: int, tokens: int) -> None:
            book.record_episode(qid, passed, steps, errs, tokens)

        next_qa_fn = _next_qa
        episode_recorder = _record_episode

    cursor = EnvCursor(
        env,
        tok,
        helper,
        chat_mode="auto",
        device=dev,
        sample_mode=args.sample_mode,
        next_qa_fn=next_qa_fn,
    )

    # === 强校验：要求 chat 模板可用（chat_mode=auto 前提下） ===
    try:
        mode = getattr(cursor, "chat_mode", "auto")
    except Exception:
        mode = "auto"
    has_helper = bool(helper is not None and hasattr(helper, "build_query_ids"))
    has_template = hasattr(tok, "apply_chat_template")
    will_use_chat = (mode in ("on", "auto")) and (has_helper or has_template)
    print(f"[chat] mode={mode} helper={has_helper} template={has_template} -> use_chat={will_use_chat}")
    if args.require_chat and not will_use_chat:
        raise SystemExit("[chat][FATAL] --require-chat is set, but neither ChatHFWrapper.build_query_ids "
                         "nor tokenizer.apply_chat_template is available. Ensure you use an *Instruct* model "
                         "and pass ChatHFWrapper to EnvCursor.")
    provider = PromptProvider(cursor)  # 保留，不再用批量预取
    rewarder = RewardComputer(cursor,
                              penalty_parse=args.penalty_parse,
                              penalty_dup_thought=args.penalty_dup_thought,
                              penalty_tool=args.penalty_tool,
                              penalty_default=args.penalty_default,
                              penalty_reflection_mul=args.penalty_reflection_mul,
                              penalty_enter_reflection_base=args.penalty_enter_reflection_base,
                              only_if_error_for_reflection=args.penalty_reflection_only_if_error,
                              penalty_thought_contam=getattr(args, "penalty_thought_contam", 0.08),
                              terminal_fail_penalty=args.term_fail_penalty,
                              terminal_success_threshold=args.term_success_thr,
                              terminal_penalty_mode=args.term_penalty_mode,
                              punish_terminal_wrong=bool(args.term_punish_wrong),
                              episode_recorder=episode_recorder)

    # logging (train progress)
    logf = _open_jsonl(args.log_file)
    start_ts = time.time()

    def _summarize_trainables(model):
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        total_elems = sum(p.numel() for _, p in trainable)
        has_lora = any(("lora" in n.lower()) for n, _ in trainable)
        has_vhead = any(("v_head" in n) for n, _ in trainable)
        top = [n for n, _ in trainable[:50]]
        return {
            "count": len(trainable),
            "total_elems": int(total_elems),
            "has_lora": bool(has_lora),
            "has_v_head": bool(has_vhead),
            "top50_names": top,
        }

    def _summarize_optimizer_groups(optimizer):
        groups = []
        for i, g in enumerate(optimizer.param_groups):
            sz = sum(p.numel() for p in g.get("params", []))
            groups.append({
                "idx": i,
                "tag": str(g.get("tag", "")),
                "kind": str(g.get("kind", "")),
                "decay": bool(g.get("decay", False)),
                "lr": float(g.get("lr", 0.0)),
                "n_tensors": int(sum(1 for p in g.get("params", []) if p is not None)),
                "n_elems": int(sz),
                "weight_decay": float(g.get("weight_decay", 0.0)),
            })
        return groups

    # ---- 训练前体检：可训练参数 + 优化器分组（一次性）----
    init_train = _summarize_trainables(policy)
    init_groups = _summarize_optimizer_groups(optimizer)
    print("[trainables]", init_train)
    print("[opt_groups]", init_groups)
    logf.write(json.dumps({
        "event": "init",
        "trainables": init_train,
        "optimizer_groups": init_groups
    }, ensure_ascii=False) + "\n"); logf.flush()

    # ----------------------------- TRAIN LOOP ----------------------------- #
    import inspect
    sig_params = {}
    try:
        sig_params = inspect.signature(update_minibatch).parameters
    except Exception:
        sig_params = {}

    if args.acc_steps > 1 and ("pre_zero_grad" not in sig_params or "do_step" not in sig_params):
        print("[warn] update_minibatch 不支持 (pre_zero_grad, do_step)，将忽略 --acc-steps 进行普通更新。")

    # -------- 调度器：阶段划分 + lr/grad 开关 --------
    def _phase_schedule(it: int):
        A, B, R = int(args.phase_a_iters), int(args.phase_b_iters), int(args.ramp_iters)
        if it <= A:
            stage = "A"
            baseline_s = args.adv_baseline_scale_start
            vf = args.vf_coef_a
            lora_lr = args.lora_lr_a
            vhead_lr = args.vhead_lr_a
        elif it <= A + B:
            stage = "B"
            baseline_s = args.adv_baseline_scale_start
            vf = args.vf_coef_b
            lora_lr = args.lora_lr_b
            vhead_lr = args.vhead_lr_b
        else:
            stage = "C"
            k = 0.0 if R <= 0 else min(1.0, max(0.0, (it - (A + B)) / float(max(1, R))))
            baseline_s = (1.0 - k) * args.adv_baseline_scale_start + k * args.adv_baseline_scale_end
            vf = (1.0 - k) * args.vf_coef_b + k * args.vf_coef_c
            lora_lr = args.lora_lr_c
            vhead_lr = args.vhead_lr_c
        return stage, float(baseline_s), float(vf), float(lora_lr), float(vhead_lr)

    def _set_group_lr(optimizer, kind: str, lr: float):
        for g in optimizer.param_groups:
            if str(g.get("kind", "")) == kind:
                g["lr"] = float(lr)

    def _toggle_requires_grad(model, kind: str, enable: bool):
        for n, p in model.named_parameters():
            lname = n.lower()
            if kind == "lora" and (("lora" in lname) or ("adapter" in lname)):
                p.requires_grad_(bool(enable))
            if kind == "v_head" and ("v_head" in n):
                p.requires_grad_(bool(enable))

    last_stage = None

    for it in range(1, args.iters + 1):
        t0 = time.time()

        stage, baseline_s, vf_now, lora_lr_now, vhead_lr_now = _phase_schedule(it)
        if last_stage != stage:
            if stage == "A":
                _toggle_requires_grad(policy, "lora", True)
                _toggle_requires_grad(policy, "v_head", False)
            elif stage == "B":
                _toggle_requires_grad(policy, "lora", False)
                _toggle_requires_grad(policy, "v_head", True)
            else:
                _toggle_requires_grad(policy, "lora", True)
                _toggle_requires_grad(policy, "v_head", True)
            last_stage = stage
        _set_group_lr(optimizer, "lora", lora_lr_now)
        _set_group_lr(optimizer, "v_head", vhead_lr_now)

        if args.dds and planner is not None and it > 1:
            planner.plan(steps=args.steps, now_iter=it)

        # ===== Phase 1: rollout — 严格串行，每步取 1 条 → 生成 → 立即 env.step() =====
        want_logs = bool(args.log_steps or args.log_steps_stdout)
        exps, stats, step_logs = [], [], []

        # Phase 1 rollout 必须在 eval()（防止 dropout）
        # ★ 仅在生成阶段启用 KV cache，用完立刻还原
        prev_training = policy.training
        prev_use_cache = getattr(policy.config, "use_cache", None)

        policy.eval()
        policy.config.use_cache = True
        if hasattr(policy, "generation_config"):
            # 兼容部分版本在 generate() 读取 generation_config.use_cache
            try:
                policy.generation_config.use_cache = True
            except Exception:
                pass

        try:
            # inference_mode 比 no_grad 更省事（还禁用版本/grad相关元数据）
            with torch.inference_mode():
                for _ in range(int(args.steps)):
                    item = cursor.next_prompt()  # 只取 1 条（不推进 env）
                    (resp_ids, resp_text) = generate_for_batch(
                        actor_pretrained=policy,
                        tokenizer=tok,
                        device=dev,
                        prompts=[item],
                        max_new_thought=args.max_new_thought,
                        max_new_action=args.max_new_action,
                        max_new_reflection=args.max_new_reflection,
                        temperature=args.temperature,
                        top_p=0.95,
                        # 如果你的 generate_for_batch 支持 use_cache 参数，也可以显式传：use_cache=True
                    )[0]
                    e, s, sl = rewarder.score_and_advance(
                        [item], [(resp_ids, resp_text)],
                        want_logs=want_logs,
                        prompt_max_chars=(0 if args.dump_prompts_full else args.prompt_max_chars),
                    )
                    e = [x for x in e if int(x.resp_len) > 0]
                    exps.extend(e); stats.extend(s); step_logs.extend(sl)
        finally:
            # 训练阶段需与 gradient checkpointing 共存 => 还原 use_cache
            policy.config.use_cache = False if prev_use_cache is None else prev_use_cache
            if hasattr(policy, "generation_config"):
                try:
                    policy.generation_config.use_cache = policy.config.use_cache
                except Exception:
                    pass
            if prev_training:
                policy.train()

        if not exps:
            print(f"[iter {it}] no valid responses; skip update.")
            continue

        # ★★★ 写步级日志：每一步单独两个文件（JSON + pretty TXT）
        if args.log_steps and step_logs:
            iter_dir = os.path.join(step_root, f"iter_{it:06d}")
            os.makedirs(iter_dir, exist_ok=True)
            for idx, rec in enumerate(step_logs, 1):
                rec_out = {
                    "iter": it,
                    "idx": idx,
                    "dataset": args.dataset,
                    "phase_before": rec.get("phase_before"),
                    "phase_after": rec.get("phase_after"),
                    "stage_before": rec.get("stage_before"),
                    "stage_after": rec.get("stage_after"),
                    # ---- 日志解码验证：完整 + 原始解码 + chat 使用情况 ----
                    "prompt_full": rec.get("prompt_full", rec.get("prompt_in", "")),
                    "prompt_decoded_raw": rec.get("prompt_decoded_raw", ""),
                    "chat": {
                        "mode": rec.get("chat_mode"),
                        "backend": rec.get("chat_backend"),
                        "used": rec.get("chat_used"),
                    },
                    "prompt_tokens": rec.get("prompt_tokens"),
                    "response_text": rec.get("response_text", ""),
                    "response_text_raw": rec.get("response_text_raw", ""),
                    "response_tokens": rec.get("response_tokens"),
                    "next_state_full": rec.get("next_state_full", ""),
                    "reward": {
                        "raw": rec.get("r_raw", 0.0),
                        "penalty": rec.get("penalty", 0.0),
                        "final": rec.get("r_final", 0.0),
                    },
                    "err_code": rec.get("err_code"),
                    "done": rec.get("done", False),
                    "last_action_reward": rec.get("last_action_reward", 0.0),
                    "mirrored_reward_for_last_thought": rec.get("mirrored_reward_for_last_thought", 0.0),
                    "mirror_applied": rec.get("mirror_applied"),
                    "mirror_qid": rec.get("mirror_qid"),
                    "mirror_reward": rec.get("mirror_reward"),
                    "thought_sanitized": rec.get("thought_sanitized"),
                    "thought_sanitized_raw_len": rec.get("thought_sanitized_raw_len"),
                    "thought_sanitized_kept_len": rec.get("thought_sanitized_kept_len"),
                    "pretty": rec.get("pretty", ""),
                }
                base = os.path.join(iter_dir, f"step_{idx:04d}")
                with open(base + ".json", "w", encoding="utf-8") as jf:
                    json.dump(rec_out, jf, ensure_ascii=False, indent=2)
                # 直接使用 sampler 生成的 pretty（包含 MIRROR/THOUGHT_SANITIZE 等行）
                pretty_txt = rec_out["pretty"] or ""
                if not pretty_txt:
                    # 旧版本兜底：构造一个简化版
                    hdr = (f"[iter {it} | step {idx}] "
                           f"phase={rec_out['phase_before']}→{rec_out['phase_after']} "
                           f"stage={rec_out['stage_before']}→{rec_out['stage_after']} "
                           f"err={rec_out['err_code']} done={rec_out['done']}")
                    pretty_txt = "\n".join([
                        hdr, "STATE:", rec_out["prompt_full"] or "", "OUTPUT:",
                        rec_out["response_text"] or "",
                        f"REWARD: raw={rec_out['reward']['raw']:.6f} "
                        f"penalty={rec_out['reward']['penalty']:.6f} "
                        f"final={rec_out['reward']['final']:.6f}",
                        f"TOKENS: prompt={rec_out['prompt_tokens']} resp={rec_out['response_tokens']}",
                        ("NEXT_STATE: " + (rec_out["next_state_full"] or "")),
                        "-" * 80,
                    ])
                with open(base + ".txt", "w", encoding="utf-8") as tf:
                    tf.write(pretty_txt + ("\n" if not pretty_txt.endswith("\n") else ""))
                if args.log_steps_stdout:
                    print(f"[iter {it} | step {idx}] "
                          f"r={rec_out['reward']['final']:.4f} "
                          f"phase={rec_out['phase_before']}→{rec_out['phase_after']} "
                          f"err={rec_out['err_code']} "
                          f"prompt_tok={rec_out['prompt_tokens']} resp_tok={rec_out['response_tokens']}")

        # simple counters
        phase_counts, err_counts = {}, {}
        for st in stats:
            phase_counts[st["phase_after"]] = phase_counts.get(st["phase_after"], 0) + 1
            if st["err_code"]:
                err_counts[st["err_code"]] = err_counts.get(st["err_code"], 0) + 1

        # micro-batch slicing
        mb_list = list(_chunks(exps, args.micro_batch)) if args.micro_batch > 0 else [exps]
        mb_logs: List[Dict] = []
        kl_acc = 0.0           # accumulate |kl_t|
        kl_signed_acc = 0.0    # optional: for diagnostics
        kl_tok = 0

        # 统计本 iter 的 NaN 情况及梯度快照（首个 step）
        nan_skip_count = 0
        nan_by_kind = {}
        grad_snapshot_iter = None

        acc_bucket = 0  # for gradient accumulation across calls

        # P0‑1: 在任何参数更新前，预先计算所有 micro‑batch 的 old/ref/value/lens（固定 old）
        mb_batches = [collate_experiences(mb, pad_id=pad_id, device=dev) for mb in mb_list]
        # （可选）迭代级分相位 token 计数（用于日志）
        tok_counts_iter = {"tok_thought": 0, "tok_action": 0, "tok_refl_th": 0, "tok_refl_act": 0}
        with torch.no_grad():
            for _b in mb_batches:
                rmask_b = _b["response_mask"][:, 1:].to(dev).bool()
                def _getb(name):
                    return _b.get(name, torch.zeros_like(_b["response_mask"])).to(dev).bool()
                tok_counts_iter["tok_thought"]  += int(( _getb("thought_mask")[:,1:] & rmask_b).sum().item())
                tok_counts_iter["tok_action"]   += int(( _getb("action_mask")[:,1:] & rmask_b).sum().item())
                tok_counts_iter["tok_refl_th"]  += int(( _getb("reflection_thought_mask")[:,1:] & rmask_b).sum().item())
                tok_counts_iter["tok_refl_act"] += int(( _getb("reflection_action_mask")[:,1:] & rmask_b).sum().item())

            precomp = []
            for b in mb_batches:
                out2 = compute_old(policy=policy, ref=ref, batch=b)  # 此时 policy 仍为“采样时”的参数
                flat_val = out2.get("flat_value")
                precomp.append({
                    "flat_old":  out2["flat_old_logp"].detach(),
                    "flat_ref":  out2["flat_ref_logp"].detach(),
                    "values_old": (flat_val if isinstance(flat_val, torch.Tensor) else None),
                    "lens":      out2["lens"],
                    "kl_abs_mean": float(out2.get("kl_abs_mean", abs(out2.get("kl_mean", 0.0)))),
                    "kl_signed":   float(out2.get("kl_mean", 0.0)),
                })

        # P1‑1: 为 approx_kl（policy vs old）做长度加权累计
        approx_kl_sum = 0.0
        kl_newref_sum = 0.0
        tok_sum_ppo   = 0.0

        for mb_idx, mb_exps in enumerate(mb_list, 1):
            # Phase 2: 读取预计算缓存（固定 old，不再重算）
            batch = mb_batches[mb_idx - 1]
            cache = precomp[mb_idx - 1]

            flat_old = cache["flat_old"]
            flat_ref = cache["flat_ref"]
            lens     = cache["lens"]
            kl_mean2 = cache["kl_abs_mean"]

            # Phase 3: KL shaping with current kl_coef
            final_rewards = [float(e.final_reward) for e in mb_exps]
            # 仅做样本级奖励分配；KL 惩罚改成在 PPO loss（new vs ref）里计算
            out3 = build_kl_rewards(flat_old, flat_ref, lens, final_rewards, kl_coef=0.0)
            r_t = out3["r_t"]; kl_t = out3["kl_t"]

            # Phase 4: GAE with baseline scaling
            values_old = cache["values_old"]
            if values_old is None:
                values_old = torch.zeros_like(r_t)
            else:
                values_old = values_old.to(r_t.device)
            values_for_adv = baseline_s * values_old
            adv, ret = gae(rewards=r_t.to(values_old.device), values=values_for_adv,
                           lens=lens, gamma=args.gamma, lam=args.lam)
            # GAE() 已做全局标准化，这里不再二次处理

            # 构造 value 权重（仅在 action token 上回归）
            rmask = batch["response_mask"][:, 1:].to(dev).bool()
            def _get(name):
                return batch.get(name, torch.zeros_like(batch["response_mask"])).to(dev)

            w_action  = float(args.value_weight_action)
            w_thought = float(args.value_weight_thought)
            w_refl    = float(args.value_weight_reflection)
            w_rt      = float(args.value_weight_reflection_thought)
            w_ra      = float(args.value_weight_reflection_action)

            W = torch.zeros_like(rmask, dtype=torch.float32)
            if "action_mask" in batch:
                W = W + _get("action_mask")[:, 1:].float() * w_action
            else:
                W = W + batch["response_mask"][:, 1:].float() * w_action
            if "thought_mask" in batch:
                W = W + _get("thought_mask")[:, 1:].float() * w_thought
            # NEW: reflection 细分（若 rt/ra 有任何一个 >0，则忽略聚合权重 w_refl）
            if (w_rt + w_ra) > 0.0:
                if "reflection_thought_mask" in batch:
                    W = W + _get("reflection_thought_mask")[:, 1:].float() * w_rt
                if "reflection_action_mask" in batch:
                    W = W + _get("reflection_action_mask")[:, 1:].float() * w_ra
            else:
                if "reflection_mask" in batch:
                    W = W + _get("reflection_mask")[:, 1:].float() * w_refl
            value_weights_flat = W[rmask].contiguous()
            values_for_clip = values_old.detach()   # clip anchor 必须是未缩放的旧值

            # 与 ppo_core 里的 N_mask 保持一致
            N_mask = int(rmask.sum().item())
            assert value_weights_flat.numel() == N_mask, \
                   f"value_weights_flat length mismatch: got={value_weights_flat.numel()} vs N_mask={N_mask}"

            # Phase 5: PPO update (epochs)
            step_logs_ppo = []
            for ep in range(1, args.epochs + 1):
                pre_zero = (args.acc_steps <= 1) or (acc_bucket % args.acc_steps == 0)
                do_step  = (args.acc_steps <= 1) or ((acc_bucket + 1) % args.acc_steps == 0)
                kwargs5 = dict(
                    model=policy,
                    optimizer=optimizer,
                    batch=batch,
                    old_logp=flat_old.detach(),
                    ref_logp=flat_ref.detach(),
                    values=values_for_clip,
                    adv=adv.detach(),
                    ret=ret.detach(),
                    lens=lens,
                    clip=args.clip,
                    vf_coef=vf_now,
                    ent_coef=args.ent_coef,
                    grad_clip=args.grad_clip,
                    autocast_dtype=(torch.bfloat16 if _bf16_ok() else None),
                    value_weights=value_weights_flat,
                    value_loss_type=args.value_loss_type,
                    value_huber_delta=args.value_huber_delta,
                    fit_value_only=(stage == "B"),
                    kl_loss_coef=float(args.kl_coef),
                )
                if "pre_zero_grad" in sig_params:
                    kwargs5["pre_zero_grad"] = pre_zero
                if "do_step" in sig_params:
                    kwargs5["do_step"] = do_step
                # ★ Patch B: 梯度累积保持等效 LR
                if "loss_divisor" in sig_params:
                    kwargs5["loss_divisor"] = float(args.acc_steps) if args.acc_steps > 1 else 1.0

                stats5 = update_minibatch(**kwargs5)
                step_logs_ppo.append(stats5)

                if "do_step" in sig_params:
                    if do_step:
                        if scheduler is not None:
                            scheduler.step()
                        global_step += 1
                        acc_bucket = 0
                    else:
                        acc_bucket += 1
                else:
                    if scheduler is not None:
                        scheduler.step()
                    global_step += 1
                    acc_bucket = 0

            if kl_t.numel() > 0:
                kl_acc += float(kl_t.abs().sum().item())     # ★ use absolute
                kl_signed_acc += float(kl_t.sum().item())    #   keep signed for logging
                kl_tok += int(kl_t.numel())

            # P1‑1: 累计 approx_kl（policy vs old），做长度加权
            for st in step_logs_ppo:
                w = float(st.get("sum_mask", 1.0))
                approx_kl_sum += float(st.get("approx_kl", 0.0)) * w   # new vs old（诊断）
                kl_newref_sum += float(st.get("kl_new_ref_abs", 0.0)) * w  # new vs ref（自适应）
                tok_sum_ppo   += w

            # 控制 JSON 体积：不在 micro_batches[*].ppo 内重复写 grad_groups
            ppo_last = dict(step_logs_ppo[-1])
            grad_groups = ppo_last.pop("grad_groups", None)
            if ppo_last.get("nan_skip", False):
                nan_skip_count += 1
            if grad_groups:
                for gs in grad_groups:
                    if not gs.get("finite", True):
                        k = gs.get("kind", "?")
                        nan_by_kind[k] = nan_by_kind.get(k, 0) + 1
                if grad_snapshot_iter is None and ppo_last.get("did_step", False):
                    grad_snapshot_iter = grad_groups

            mb_logs.append({
                "mb_idx": mb_idx,
                "n_exp": len(mb_exps),
                "sum_mask": ppo_last.get("sum_mask"),
                "ppo": ppo_last,
                "kl_mean_mb": kl_mean2,
                "kl_signed_mb": cache["kl_signed"],
            })
            torch.cuda.empty_cache()

        # —— Adaptive KL after this iter ——
        kl_mean_iter   = (kl_acc / max(1, kl_tok)) if kl_tok > 0 else 0.0      # 诊断：policy-ref
        kl_signed_iter = (kl_signed_acc / max(1, kl_tok)) if kl_tok > 0 else 0.0
        approx_kl_iter = (approx_kl_sum / max(1.0, tok_sum_ppo))               # 诊断：new vs old
        kl_newref_iter = (kl_newref_sum / max(1.0, tok_sum_ppo))               # 自适应：new vs ref
        adapt_msg = ""
        if args.kl_adapt:
            hi = args.kl_target * 1.2
            lo = args.kl_target * 0.8
            old_coef = args.kl_coef
            if kl_newref_iter > hi:
                args.kl_coef = min(args.kl_coef * args.kl_up_mul, args.kl_max)
                adapt_msg = f"↑KL(new,ref) ({kl_newref_iter:.4f} > {hi:.4f}) coef {old_coef:.4g}->{args.kl_coef:.4g}"
            elif kl_newref_iter < lo:
                args.kl_coef = max(args.kl_coef / max(1e-8, args.kl_down_div), args.kl_min)
                adapt_msg = f"↓KL(new,ref) ({kl_newref_iter:.4f} < {lo:.4f}) coef {old_coef:.4g}->{args.kl_coef:.4g}"

        # —— logging ——
        mem = _cuda_mem_snapshot()
        elapsed = round(time.time() - t0, 3)
        cur_lr = optimizer.param_groups[0]["lr"]
        # 统计：一共产出多少条 Experience，其中有多少是镜像（thought/reflection）
        n_mirrors = sum(
            1 for e in exps if getattr(e, "phase", "") in ("thought_mirror", "reflection_thought_mirror")
        )
        out_line = {
            "iter": it, "time_sec": elapsed, "since_start_sec": round(time.time() - start_ts, 3),
            "phase_counts": phase_counts, "err_counts": err_counts,
            "micro_batches": mb_logs,
            "kl_mean_iter": round(kl_mean_iter, 6),          # 非负
            "kl_signed_iter": round(kl_signed_iter, 6),      # 诊断用
            "approx_kl_iter": round(approx_kl_iter, 6),
            "kl_newref_iter": round(kl_newref_iter, 6),
            "kl_coef": round(args.kl_coef, 6),
            "lr": cur_lr, "global_step": global_step,
            "gpu_mem": mem,
            "adapt": adapt_msg,
            "stage": stage,
            "baseline_scale": round(baseline_s, 4),
            "vf_coef_now": round(vf_now, 6),
            "lr_lora_now": lora_lr_now,
            "lr_vhead_now": vhead_lr_now,
            "n_exps": len(exps),
            "n_mirrors": n_mirrors,
            "nan_skip_count": int(nan_skip_count),          # 本 iter 有多少次“真 NaN 跳步”
            "nan_by_group_kind": nan_by_kind,               # 哪些组出现了非有限梯度（lora/v_head）
            "grad_snapshot_first_step": grad_snapshot_iter,  # 本 iter 第一次 step 的按组梯度体检
            "tok_counts": tok_counts_iter,
        }
        if args.dds and book is not None:
            book.save()
            if planner is not None and planner.qid2qa:
                qids_all = list(planner.qid2qa.keys())
                hardness_list = [(qid, book.hardness(qid, now_iter=it)) for qid in qids_all]
                hardness_list.sort(key=lambda x: x[1], reverse=True)
                hardest = ", ".join(f"{qid}:{score:.2f}" for qid, score in hardness_list[:3])
                easiest = ", ".join(f"{qid}:{score:.2f}" for qid, score in hardness_list[-3:])
                print(f"[dds] iter={it} hardest: {hardest or 'N/A'} | easiest: {easiest or 'N/A'}")

        logf.write(json.dumps(out_line, ensure_ascii=False) + "\n"); logf.flush()

        last = mb_logs[-1]["ppo"] if mb_logs else {}
        print(f"[iter {it}] approx_kl={approx_kl_iter:.6f} KL(new,ref)={kl_newref_iter:.6f} (ref_kl={kl_mean_iter:.6f}) coef={args.kl_coef:.4g} "
              f"loss={last.get('loss', 0):.4f} lr={cur_lr:.2e} "
              f"mem={mem['alloc_gb']:.2f}/{mem['reserved_gb']:.2f}GB "
              f"phases={phase_counts} errs={err_counts} mirrors={n_mirrors} {adapt_msg}")

        # periodic checkpoint
        if (it % args.save_every) == 0:
            save_dir = os.path.join(args.save_dir, f"step_{it:06d}")
            _save_checkpoint(
                model=policy, optimizer=optimizer, scheduler=scheduler,
                save_dir=save_dir, step=it,
                train_state={"kl_coef": args.kl_coef, "global_step": global_step,
                             "model_id": args.model_id, "ref_model_id": ref_id,
                             "dataset": args.dataset}
            )

    # final checkpoint
    final_dir = os.path.join(args.save_dir, f"final_step_{args.iters:06d}")
    _save_checkpoint(policy, optimizer, scheduler, final_dir, args.iters,
                     train_state={"kl_coef": args.kl_coef, "global_step": global_step,
                                  "model_id": args.model_id, "ref_model_id": ref_id,
                                  "dataset": args.dataset})
    if args.dds and book is not None:
        book.save()
    logf.close()

    print("[done] training completed.")


if __name__ == "__main__":
    main()
