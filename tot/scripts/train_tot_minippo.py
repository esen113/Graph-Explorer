# -*- coding: utf-8 -*-
"""
Train ToT with minimal PPO (Phase 1~5 loop) + Phase 7/8 refinements:
- Adaptive KL (optional)
- Save/Resume (LoRA + v_head + optim/sched + kl_coef/global_step)
- JSONL monitoring (lr, kl_coef, mem, kl)
- Optional LR scheduler (linear/cosine with warmup)
- Optional gradient accumulation (requires tiny patch in ppo_core, see note)
- ★ Step-level logging (prompt/response/reward) with JSONL + pretty TXT
"""

from __future__ import annotations
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256,garbage_collection_threshold:0.8")

import json
import math
import time
import random
import argparse
from typing import List, Dict

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

# PPO core
from tot.rl.ppo_core import update_minibatch
from tot.rl.optim_utils import build_optimizer

# Project modules
from tot.env.rl_env import TotEnv
from tot.chat_hf_wrapper import ChatHFWrapper
from tot.rl.sampler import EnvCursor, PromptProvider, RewardComputer, generate_for_batch
from tot.rl.token_stats import collate_experiences, compute_old
from tot.rl.kl_reward import build_kl_rewards
from tot.rl.advantages import gae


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
    mm["cpu"] = "64GiB"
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

def _attach_v_head_if_missing(model) -> None:
    if getattr(model, "v_head", None) is not None:
        return
    hid = getattr(model.config, "hidden_size", None) \
          or getattr(model.config, "n_embd", None) \
          or model.get_input_embeddings().embedding_dim
    model.v_head = nn.Linear(int(hid), 1, bias=False).to(next(model.parameters()).device)
    for p in model.v_head.parameters():
        p.requires_grad = True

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
        torch.save(optimizer.state_dict(), os.path.join(save_dir, "optim.pt"))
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

    # Data / env
    ap.add_argument("--dataset", default=os.environ.get("TOT_DATASET", "biomedical"))

    # Rollout
    ap.add_argument("--steps", type=int, default=8, help="rollouts per iter (sequential)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-thought", type=int, default=64)
    ap.add_argument("--max-new-action", type=int, default=128)
    ap.add_argument("--max-new-reflection", type=int, default=192)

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

    # Train schedule
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=0, help="split experiences per PPO update")
    ap.add_argument("--acc-steps", type=int, default=1, help="gradient accumulation steps (see ppo_core patch)")
    ap.add_argument("--seed", type=int, default=1234)

    # LoRA / optim
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--vhead-lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)

    # Scheduler
    ap.add_argument("--lr-sched", choices=["none", "linear", "cosine"], default="none")
    ap.add_argument("--warmup-steps", type=int, default=0)

    # System / memory
    ap.add_argument("--reserve-gib", type=int, default=4, help="per-GPU memory reserve for sharding")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--save-dir", default="ckpts/minippo")
    ap.add_argument("--log-file", default="logs/minippo_train.jsonl")
    ap.add_argument("--resume", default="", help="path to a previous checkpoint dir")

    # Penalties used by RewardComputer
    ap.add_argument("--penalty-parse", type=float, default=0.5)
    ap.add_argument("--penalty-dup-thought", type=float, default=0.1)
    ap.add_argument("--penalty-tool", type=float, default=0.2)

    # --- Step-level logging (LLM input/output/reward) ---
    ap.add_argument("--log-steps", action="store_true",
                    help="记录每一步的 LLM 输入/输出与奖励（JSONL + 可读 TXT）")
    ap.add_argument("--step-jsonl", default="logs/minippo_steps.jsonl",
                    help="步级 JSONL 输出文件")
    ap.add_argument("--step-pretty", default="logs/minippo_steps.txt",
                    help="步级可读 TXT 输出文件")
    ap.add_argument("--prompt-max-chars", type=int, default=2000,
                    help="可读日志里 STATE(PROMPT) 最大字符数（0=不截断）")
    ap.add_argument("--dump-prompts-full", action="store_true",
                    help="步级日志里写入完整 PROMPT（可能非常大）")
    ap.add_argument("--log-steps-stdout", action="store_true",
                    help="把精简版步级日志也打印到控制台（噪声较大）")

    return ap


# ---------------------------- main ---------------------------- #

def main():
    args = build_argparser().parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    ref_id = args.ref_model_id or args.model_id
    print("[cfg] model =", args.model_id, "| ref =", ref_id)
    print("[cfg] dataset =", args.dataset, "| iters =", args.iters, "| steps =", args.steps,
          "| epochs =", args.epochs, "| micro-batch =", args.micro_batch, "| acc-steps =", args.acc_steps)
    print("[cfg] kl: coef=", args.kl_coef, "target=", args.kl_target, "adapt=", args.kl_adapt)
    print("[cfg] sched:", args.lr_sched, "warmup=", args.warmup_steps)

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
    max_memory = _guess_max_memory(args.reserve_gib)

    # build policy (train)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id, quantization_config=bnb_cfg,
        device_map="balanced", max_memory=max_memory, trust_remote_code=True
    )
    base = prepare_model_for_kbit_training(base)

    if args.resume:
        maybe_peft = _load_resume(base, args.resume)
        policy = maybe_peft if maybe_peft is not None else get_peft_model(
            base,
            LoraConfig(
                r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
                target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    else:
        policy = get_peft_model(
            base,
            LoraConfig(
                r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
                target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"],
                task_type="CAUSAL_LM",
            ),
        )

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

    # v_head attach & load
    _attach_v_head_if_missing(policy)
    if args.resume:
        vhead_path = os.path.join(args.resume, "v_head.pt")
        if os.path.isfile(vhead_path):
            try:
                policy.v_head.load_state_dict(torch.load(vhead_path, map_location=dev))
                print("[resume] v_head loaded.")
            except Exception as e:
                print("[resume][warn] v_head load failed:", e)

    # optimizer
    try:
        optimizer = build_optimizer(policy, lora_lr=args.lora_lr, vhead_lr=args.vhead_lr,
                                    weight_decay=args.weight_decay)
    except Exception as e:
        print(f"[optim][warn] build_optimizer failed: {e}. Fallback to v_head only.")
        params = [p for n, p in policy.named_parameters() if "v_head" in n and p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.vhead_lr, betas=(0.9, 0.95), eps=1e-8,
                                      weight_decay=args.weight_decay)

    # scheduler (optional, step per optimizer.step)
    total_opt_steps = args.iters * max(1, math.ceil((args.steps if args.micro_batch==0 else args.micro_batch) / max(1, args.acc_steps))) * args.epochs
    scheduler = _build_scheduler(optimizer, args.lr_sched, args.warmup_steps, total_opt_steps)

    # resume optimizer/scheduler state + kl_coef/global_step
    global_step = 0
    if args.resume:
        try:
            opt_path = os.path.join(args.resume, "optim.pt")
            if os.path.isfile(opt_path):
                optimizer.load_state_dict(torch.load(opt_path, map_location=dev))
                print("[resume] optimizer state loaded.")
        except Exception as e:
            print("[resume][warn] optimizer state load failed:", e)
        try:
            sch_path = os.path.join(args.resume, "sched.pt")
            if scheduler is not None and os.path.isfile(sch_path):
                scheduler.load_state_dict(torch.load(sch_path, map_location=dev))
                print("[resume] scheduler state loaded.")
        except Exception as e:
            print("[resume][warn] scheduler state load failed:", e)
        try:
            with open(os.path.join(args.resume, "train_state.json"), "r", encoding="utf-8") as f:
                state = json.load(f)
            args.kl_coef = float(state.get("kl_coef", args.kl_coef))
            global_step = int(state.get("global_step", global_step))
            print(f"[resume] train_state: kl_coef={args.kl_coef}, global_step={global_step}")
        except Exception as e:
            print("[resume][warn] train_state load failed:", e)

    # Env & helpers
    helper = ChatHFWrapper(model=policy, tokenizer=tok)
    env = TotEnv(
        dataset_name=args.dataset,
        llm=helper,
        external_thought=True,
        external_reflection=True,
        use_planner=True,
        stage_reward=float(args.stage_reward),
        eval_mode="exact",
    )
    cursor = EnvCursor(env, tok, helper, chat_mode="auto", device=dev)
    provider = PromptProvider(cursor)
    rewarder = RewardComputer(cursor,
                              penalty_parse=args.penalty_parse,
                              penalty_dup_thought=args.penalty_dup_thought,
                              penalty_tool=args.penalty_tool)

    # logging
    logf = _open_jsonl(args.log_file)
    start_ts = time.time()

    # ★ NEW: step-level logs (JSONL + pretty TXT)
    step_jsonl_f = None
    step_pretty_f = None
    if args.log_steps:
        os.makedirs(os.path.dirname(args.step_jsonl), exist_ok=True)
        os.makedirs(os.path.dirname(args.step_pretty), exist_ok=True)
        step_jsonl_f = open(args.step_jsonl, "a", encoding="utf-8")
        step_pretty_f = open(args.step_pretty, "a", encoding="utf-8")
        step_pretty_f.write(f"\n==== Start step logging at {time.strftime('%Y-%m-%d %H:%M:%S')} ====\n")
        step_pretty_f.flush()

    # ----------------------------- TRAIN LOOP ----------------------------- #
    for it in range(1, args.iters + 1):
        t0 = time.time()

        # Phase 1: rollout (no grad)
        prompts = provider.next_batch(args.steps)
        with torch.no_grad():
            responses = generate_for_batch(
                actor_pretrained=policy,
                tokenizer=tok,
                device=dev,
                prompts=prompts,
                max_new_thought=args.max_new_thought,
                max_new_action=args.max_new_action,
                max_new_reflection=args.max_new_reflection,
                temperature=args.temperature,
            )

        want_logs = bool(args.log_steps or args.log_steps_stdout)
        exps, stats, step_logs = rewarder.score_and_advance(
            prompts, responses,
            want_logs=want_logs,
            prompt_max_chars=(0 if args.dump_prompts_full else args.prompt_max_chars),
        )
        exps = [e for e in exps if int(e.resp_len) > 0]
        if not exps:
            print(f"[iter {it}] no valid responses; skip update.")
            continue

        # ★ 写步级日志（结构化 JSONL + 可读 TXT + 控制台精简）
        if want_logs and step_logs:
            # JSONL
            if step_jsonl_f is not None:
                for idx, rec in enumerate(step_logs, 1):
                    rec_out = dict(rec)
                    rec_out.update({"iter": it, "idx": idx})
                    step_jsonl_f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                step_jsonl_f.flush()
            # 可读 TXT（pretty）
            if step_pretty_f is not None:
                for idx, rec in enumerate(step_logs, 1):
                    step_pretty_f.write(f"[iter {it} | step {idx}]\n")
                    step_pretty_f.write(rec.get("pretty", "") + "\n")
                step_pretty_f.flush()
            # 控制台精简行（可选）
            if args.log_steps_stdout:
                for idx, rec in enumerate(step_logs, 1):
                    print(f"[iter {it} | step {idx}] "
                          f"phase={rec['phase_before']}→{rec['phase_after']} "
                          f"r={rec['r_final']:.4f} err={rec['err_code']} "
                          f"stage={rec['stage_before']}→{rec['stage_after']} "
                          f"prompt_len={rec['prompt_in_len']} resp={_one_line(rec['response_text'])[:160]}")

        # simple counters
        phase_counts, err_counts = {}, {}
        for st in stats:
            phase_counts[st["phase_after"]] = phase_counts.get(st["phase_after"], 0) + 1
            if st["err_code"]:
                err_counts[st["err_code"]] = err_counts.get(st["err_code"], 0) + 1

        # micro-batch slicing
        mb_list = list(_chunks(exps, args.micro_batch)) if args.micro_batch > 0 else [exps]
        mb_logs: List[Dict] = []
        kl_acc = 0.0
        kl_tok = 0

        acc_bucket = 0  # for gradient accumulation across calls

        for mb_idx, mb_exps in enumerate(mb_list, 1):
            # Phase 2: token stats (no grad); build a temp ref and free it later to save memory
            ref = AutoModelForCausalLM.from_pretrained(
                ref_id, quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=(torch.bfloat16 if _bf16_ok() else torch.float16),
                ),
                device_map="balanced", max_memory=_guess_max_memory(args.reserve_gib), trust_remote_code=True
            )
            batch = collate_experiences(mb_exps, pad_id=pad_id, device=dev)
            with torch.no_grad():
                out2 = compute_old(policy=policy, ref=ref, batch=batch)
            del ref; torch.cuda.empty_cache()

            flat_old = out2["flat_old_logp"]
            flat_ref = out2["flat_ref_logp"]
            lens = out2["lens"]
            kl_mean2 = out2["kl_mean"]

            # Phase 3: KL shaping with current kl_coef
            final_rewards = [float(e.final_reward) for e in mb_exps]
            out3 = build_kl_rewards(flat_old, flat_ref, lens, final_rewards, kl_coef=args.kl_coef)
            r_t = out3["r_t"]; kl_t = out3["kl_t"]

            # Phase 4: GAE
            values_old = out2.get("flat_value", None)
            if values_old is None:
                values_old = torch.zeros_like(r_t)
            adv, ret = gae(rewards=r_t.to(values_old.device), values=values_old,
                           lens=lens, gamma=args.gamma, lam=args.lam)

            # Phase 5: PPO update (epochs)
            step_logs_ppo = []
            for ep in range(1, args.epochs + 1):
                # —— NOTE for accumulation ——
                pre_zero = (args.acc_steps <= 1) or (acc_bucket % args.acc_steps == 0)
                do_step  = (args.acc_steps <= 1) or ((acc_bucket + 1) % args.acc_steps == 0)

                stats5 = update_minibatch(
                    model=policy,
                    optimizer=optimizer,
                    batch=batch,
                    old_logp=flat_old.detach(),
                    values=values_old.detach() if isinstance(values_old, torch.Tensor) else None,
                    adv=adv.detach(),
                    ret=ret.detach(),
                    lens=lens,
                    clip=args.clip,
                    vf_coef=args.vf_coef,
                    ent_coef=args.ent_coef,
                    grad_clip=args.grad_clip,
                    autocast_dtype=(torch.bfloat16 if _bf16_ok() else None),
                    pre_zero_grad=pre_zero,
                    do_step=do_step,
                )
                step_logs_ppo.append(stats5)

                if do_step:
                    if scheduler is not None:
                        scheduler.step()
                    global_step += 1
                    acc_bucket = 0
                else:
                    acc_bucket += 1

            # accumulate kl for adaptive control
            if kl_t.numel() > 0:
                kl_acc += float(kl_t.sum().item())
                kl_tok += int(kl_t.numel())

            mb_logs.append({
                "mb_idx": mb_idx,
                "n_exp": len(mb_exps),
                "sum_mask": step_logs_ppo[-1]["sum_mask"],
                "ppo": step_logs_ppo[-1],
                "kl_mean_mb": float(kl_mean2),
            })
            torch.cuda.empty_cache()

        # —— Adaptive KL after this iter (affects next iter) ——
        kl_mean_iter = (kl_acc / max(1, kl_tok)) if kl_tok > 0 else 0.0
        adapt_msg = ""
        if args.kl_adapt:
            hi = args.kl_target * 1.2
            lo = args.kl_target * 0.8
            old_coef = args.kl_coef
            if kl_mean_iter > hi:
                args.kl_coef = min(args.kl_coef * args.kl_up_mul, args.kl_max)
                adapt_msg = f"↑KL ({kl_mean_iter:.4f} > {hi:.4f}) coef {old_coef:.4g}->{args.kl_coef:.4g}"
            elif kl_mean_iter < lo:
                args.kl_coef = max(args.kl_coef / max(1e-8, args.kl_down_div), args.kl_min)
                adapt_msg = f"↓KL ({kl_mean_iter:.4f} < {lo:.4f}) coef {old_coef:.4g}->{args.kl_coef:.4g}"

        # —— logging —— 
        mem = _cuda_mem_snapshot()
        elapsed = round(time.time() - t0, 3)
        cur_lr = optimizer.param_groups[0]["lr"]
        out_line = {
            "iter": it, "time_sec": elapsed, "since_start_sec": round(time.time() - start_ts, 3),
            "phase_counts": phase_counts, "err_counts": err_counts,
            "micro_batches": mb_logs,
            "kl_mean_iter": round(kl_mean_iter, 6),
            "kl_coef": round(args.kl_coef, 6),
            "lr": cur_lr, "global_step": global_step,
            "gpu_mem": mem,
            "adapt": adapt_msg,
        }
        logf.write(json.dumps(out_line, ensure_ascii=False) + "\n"); logf.flush()

        last = mb_logs[-1]["ppo"] if mb_logs else {}
        print(f"[iter {it}] kl={kl_mean_iter:.6f} coef={args.kl_coef:.4g} "
              f"loss={last.get('loss', 0):.4f} lr={cur_lr:.2e} "
              f"mem={mem['alloc_gb']:.2f}/{mem['reserved_gb']:.2f}GB "
              f"phases={phase_counts} errs={err_counts} {adapt_msg}")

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
    logf.close()

    if step_jsonl_f is not None:
        step_jsonl_f.close()
    if step_pretty_f is not None:
        step_pretty_f.close()

    print("[done] training completed.")


if __name__ == "__main__":
    main()

