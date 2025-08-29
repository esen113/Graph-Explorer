# -*- coding: utf-8 -*-
"""
Sanity: Phase1 采样 → Phase2 token stats → Phase3 KL → Phase4 GAE → Phase5 miniPPO
  * policy/ref 均 4-bit（QLoRA）+ HF 自动切片到多卡
  * 仅训练 LoRA + v_head（底座彻底冻结）
  * Phase 2 结束后释放 ref，清显存
  * 采样/统计阶段 no_grad，训练阶段再建图
  * 梯度检查点、禁用 use_cache、碎片优化
"""

from __future__ import annotations
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256,garbage_collection_threshold:0.8"
import sys
import random
from collections import Counter
import argparse
from typing import List, Dict

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Phase-5
import torch.nn as nn
from tot.rl.ppo_core import update_minibatch
from tot.rl.optim_utils import build_optimizer

# 项目内模块
from tot.env.rl_env import TotEnv
from tot.chat_hf_wrapper import ChatHFWrapper
from tot.rl.sampler import EnvCursor, PromptProvider, RewardComputer, generate_for_batch
from tot.rl.token_stats import collate_experiences, compute_old
from tot.rl.kl_reward import build_kl_rewards
from tot.rl.advantages import gae


def _ensure_pad_id(tok) -> int:
    if tok.pad_token_id is not None:
        return int(tok.pad_token_id)
    if tok.eos_token_id is not None:
        return int(tok.eos_token_id)
    return 0


def _bf16_ok() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported()
    except Exception:
        return False


def _guess_max_memory(reserve_gib: int = 4) -> Dict:
    """为 device_map='balanced' 构建 max_memory 映射，留出安全余量。"""
    mm = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            cap_gib = int(torch.cuda.get_device_properties(i).total_memory / (1024**3))
            mm[i] = f"{max(1, cap_gib - reserve_gib)}GiB"
    # 给 CPU 一点空间以防溢出到 CPU
    mm["cpu"] = "64GiB"
    return mm


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model-id", default=os.environ.get("MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct"))
    ap.add_argument("--ref-model-id", default=os.environ.get("REF_MODEL_ID", None),
                    help="默认与 --model-id 相同（KL≈0）；想看明显 KL，可指定不同模型。")
    ap.add_argument("--dataset", default=os.environ.get("TOT_DATASET", "biomedical"))
    ap.add_argument("--steps", type=int, default=int(os.environ.get("N_STEPS", "8")))
    ap.add_argument("--temperature", type=float, default=float(os.environ.get("TEMP", "0.7")))

    # 生成长度
    ap.add_argument("--max-new-thought", type=int, default=int(os.environ.get("MAX_NEW_THOUGHT", "64")))
    ap.add_argument("--max-new-action", type=int, default=int(os.environ.get("MAX_NEW_ACTION", "128")))
    ap.add_argument("--max-new-reflection", type=int, default=int(os.environ.get("MAX_NEW_REFLECTION", "192")))

    # 奖励塑形
    ap.add_argument("--kl-coef", type=float, default=float(os.environ.get("KL_COEF", "0.02")))
    ap.add_argument("--stage-reward", type=float, default=float(os.environ.get("STAGE_REWARD", "0.25")))

    # 罚项
    ap.add_argument("--penalty-parse", type=float, default=0.5)
    ap.add_argument("--penalty-dup-thought", type=float, default=0.1)
    ap.add_argument("--penalty-tool", type=float, default=0.2)

    # 其它
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--save-to", default=os.environ.get("SAVE_TO", "ppo_samples_debug/phase_all.pt"))
    ap.add_argument("--show-index", type=int, default=-1, help="展示第几条样本（<0 随机一条 resp_len>0 的样本）")
    ap.add_argument("--reserve-gib", type=int, default=4, help="多卡每张预留显存 GiB")
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    ref_id = args.ref_model_id or args.model_id

    print("[cfg] model =", args.model_id)
    print("[cfg] ref   =", ref_id)
    print("[cfg] dataset =", args.dataset, "steps =", args.steps, "temp =", args.temperature)
    print("[cfg] kl_coef =", args.kl_coef, "stage_reward =", args.stage_reward)

    # ---------- tokenizer ----------
    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    pad_id = _ensure_pad_id(tok)

    # ---------- QLoRA 4-bit 配置 ----------
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=(torch.bfloat16 if _bf16_ok() else torch.float16),
    )
    max_memory = _guess_max_memory(args.reserve_gib)

    # ---------- policy / ref（4-bit + 自动切片） ----------
    policy = AutoModelForCausalLM.from_pretrained(
        args.model_id, quantization_config=bnb_cfg,
        device_map="balanced", max_memory=max_memory, trust_remote_code=True
    )
    ref = AutoModelForCausalLM.from_pretrained(
        ref_id, quantization_config=bnb_cfg,
        device_map="balanced", max_memory=max_memory, trust_remote_code=True
    )

    # ---------- policy 注入 LoRA，仅训练 LoRA ----------
    policy = prepare_model_for_kbit_training(policy)
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"],
        task_type="CAUSAL_LM",
    )
    policy = get_peft_model(policy, lora_cfg)
    # 梯度检查点 & 训练态缓存禁用
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(policy, "config"):
        policy.config.use_cache = False
        # 不强行设置 flash-attn，保持 SDPA 默认；如需 FAttn2，可自行改：
        # if hasattr(policy.config, "attn_implementation"): policy.config.attn_implementation = "flash_attention_2"

    # 底座参数彻底冻结（只留 LoRA + v_head）
    for n, p in policy.named_parameters():
        lname = n.lower()
        if ("lora" in lname) or ("adapter" in lname) or ("v_head" in n):
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)

    # ---------- 设备信息 ----------
    dev = next(policy.parameters()).device
    print(f"[device] primary={dev} bf16_ok={_bf16_ok()} shards={getattr(policy, 'hf_device_map', None)}")
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    # ---------- Env ----------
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

    # ---------- Phase 1：采样（no_grad） ----------
    cur  = EnvCursor(env, tok, helper, chat_mode="auto", device=dev)
    prov = PromptProvider(cur)
    rw   = RewardComputer(cur,
                          penalty_parse=args.penalty_parse,
                          penalty_dup_thought=args.penalty_dup_thought,
                          penalty_tool=args.penalty_tool)

    prompts = prov.next_batch(args.steps)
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
    exps, stats = rw.score_and_advance(prompts, responses)

    for i, st in enumerate(stats, 1):
        print(f"[{i}] before={st['phase_before']:<12} -> after={str(st['phase_after']):<12} "
              f"r={st['r_final']:.3f} err={st['err_code']} done={st['done']}")
    phases = [e.phase for e in exps]
    cnt = Counter(phases)
    total_resp_tokens = sum(int(e.resp_len) for e in exps)
    print("—— 采样完成 ——")
    print("样本数 =", len(exps), "resp_tokens =", total_resp_tokens, "phases =", dict(cnt))

    exps = [e for e in exps if int(e.resp_len) > 0]
    if not exps:
        print("[err] resp_len 全为 0；请增大 steps 或生成长度。")
        sys.exit(1)

    # ---------- Phase 2：token-level 统计（no_grad） ----------
    batch = collate_experiences(exps, pad_id=pad_id, device=dev)
    with torch.no_grad():
        out2 = compute_old(policy=policy, ref=ref, batch=batch)
    flat_old = out2["flat_old_logp"]
    flat_ref = out2["flat_ref_logp"]
    lens     = out2["lens"]
    kl_mean2 = out2["kl_mean"]
    print(f"[phase2] sum(lens)={sum(lens)}  flat_old.numel()={flat_old.numel()}  kl_mean={kl_mean2:.6f}")

    # ---------- 释放 ref，清显存 ----------
    del ref
    torch.cuda.empty_cache()

    # ---------- Phase 3：KL 塑形 ----------
    final_rewards = [float(e.final_reward) for e in exps]
    out3 = build_kl_rewards(flat_old, flat_ref, lens, final_rewards, kl_coef=args.kl_coef)
    r_t   = out3["r_t"]
    kl_t  = out3["kl_t"]
    print(f"[phase3] r_t.size={tuple(r_t.shape)}  kl_mean={out3['kl_mean']:.6f}  r_mean={r_t.mean().item():.6f}")

    # ---------- Phase 4：GAE ----------
    values = out2.get("flat_value", None)
    if values is None:
        values = torch.zeros_like(r_t)
    adv, ret = gae(rewards=r_t.to(values.device), values=values, lens=lens, gamma=1.0, lam=0.95)
    mad = (ret - (values + adv)).abs().mean().item()
    print(f"[phase4] adv.size={tuple(adv.shape)} ret.size={tuple(ret.shape)} | "
          f"adv.mean={adv.mean().item():.6f} adv.std={adv.std(unbiased=False).item():.6f}")
    if adv.numel() == flat_old.numel():
        print("[check] len(adv) == len(old_logp) ✓")
    else:
        print(f"[warn] len(adv)={adv.numel()} != len(old_logp)={flat_old.numel()}（可能 lens 调整）")
    print(f"[check] mean(|ret - (v+adv)|) = {mad:.8f} (应≈0)")

    # ---------- Phase 5：mini-PPO 更新 ----------
    # 若模型没有 v_head，则挂一个最小 value head（增量，不动底座）
    if not hasattr(policy, "v_head") or policy.v_head is None:
        hid = getattr(policy.config, "hidden_size", None) \
              or getattr(policy.config, "n_embd", None) \
              or policy.get_input_embeddings().embedding_dim
        # 注意：v_head 放在 primary 设备即可（PEFT/LoRA 参数已分布在多卡）
        policy.v_head = nn.Linear(int(hid), 1, bias=False).to(dev)
        for p in policy.v_head.parameters():
            p.requires_grad = True
        print("[phase5] attach minimal v_head ✓ (trainable)")

    # 优化器：只管 LoRA + v_head
    try:
        optimizer = build_optimizer(policy, lora_lr=1e-4, vhead_lr=5e-4, weight_decay=0.01)
    except Exception as e:
        print(f"[phase5][warn] build_optimizer failed: {e}")
        print("[phase5] fallback: only optimize v_head")
        params = [p for n, p in policy.named_parameters() if "v_head" in n and p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=5e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)

    amp_dtype = (torch.bfloat16 if _bf16_ok() else None)

    stats5 = update_minibatch(
        model=policy,
        optimizer=optimizer,
        batch=batch,
        old_logp=flat_old.detach(),
        values=values.detach() if isinstance(values, torch.Tensor) else None,
        adv=adv.detach(),
        ret=ret.detach(),
        lens=lens,
        clip=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        grad_clip=1.0,
        autocast_dtype=amp_dtype,
    )

    print("—— Phase 5: mini-PPO update ——")
    for k, v in stats5.items():
        print(f"[phase5] {k:16s} = {v}")

    # ---------- 落盘 ----------
    try:
        os.makedirs(os.path.dirname(args.save_to), exist_ok=True)
        torch.save({
            "r_t": r_t.detach().cpu(),
            "kl_t": kl_t.detach().cpu(),
            "lens": lens,
            "final_rewards": final_rewards,
            "kl_coef": args.kl_coef,
            "model_id": args.model_id,
            "ref_model_id": ref_id,
            "dataset": args.dataset,
            "adv": adv.detach().cpu(),
            "ret": ret.detach().cpu(),
            "phase5_stats": stats5,
        }, args.save_to)
        print(f"[saved] tensor pack -> {args.save_to}")
    except Exception as e:
        print(f"[warn] 保存失败：{e}")

    print("[done] sanity + miniPPO pass completed.")


if __name__ == "__main__":
    # 建议在外部 shell 设置：PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256
    main()



