# -*- coding: utf-8 -*-
"""
Sanity: Phase1(采样) → Phase2(token stats) → Phase3(KL塑形) → Phase4(GAE/Returns) 一次通过（不训练）。
- 采样：TotEnv + EnvCursor/PromptProvider/RewardComputer
- 统计：compute_old(policy/ref) 得到 old_logp/ref_logp/value（value 可无）
- 塑形：build_kl_rewards(flat_old, flat_ref, lens, final_rewards, kl_coef)
- GAE ：gae(rewards=r_t, values, lens)

注意：
- 若 policy == ref，则 KL 均值 kl_mean ≈ 0（正常）；想看明显 KL>0，可把 ref 换成旧/弱模型或历史 ckpt。
- 环境如提前终局需要 GPT-4 评分，未设置 OPENAI_API_KEY 可能报错；默认步数较短，不易终局。
"""

from __future__ import annotations
import os
import sys
import random
from collections import Counter
import argparse
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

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


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # 模型/数据
    ap.add_argument("--model-id", default=os.environ.get("MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct"))
    ap.add_argument("--ref-model-id", default=os.environ.get("REF_MODEL_ID", None),
                    help="默认与 --model-id 相同（KL≈0）；想看明显 KL，可指定一个不同/旧模型。")
    ap.add_argument("--dataset", default=os.environ.get("TOT_DATASET", "biomedical"))
    ap.add_argument("--steps", type=int, default=int(os.environ.get("N_STEPS", "8")))
    ap.add_argument("--temperature", type=float, default=float(os.environ.get("TEMP", "0.7")))

    # 相位长度
    ap.add_argument("--max-new-thought", type=int, default=int(os.environ.get("MAX_NEW_THOUGHT", "64")))
    ap.add_argument("--max-new-action", type=int, default=int(os.environ.get("MAX_NEW_ACTION", "128")))
    ap.add_argument("--max-new-reflection", type=int, default=int(os.environ.get("MAX_NEW_REFLECTION", "192")))

    # 奖励塑形
    ap.add_argument("--kl-coef", type=float, default=float(os.environ.get("KL_COEF", "0.02")))
    ap.add_argument("--stage-reward", type=float, default=float(os.environ.get("STAGE_REWARD", "0.25")),
                    help="阶段推进奖励（传给 TotEnv），仅示例；不影响 KL 塑形逻辑。")

    # 罚项（与 Phase1 对齐）
    ap.add_argument("--penalty-parse", type=float, default=0.5)
    ap.add_argument("--penalty-dup-thought", type=float, default=0.1)
    ap.add_argument("--penalty-tool", type=float, default=0.2)

    # 其它
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--save-to", default=os.environ.get("SAVE_TO", "ppo_samples_debug/phase_all.pt"))
    ap.add_argument("--show-index", type=int, default=-1, help="展示第几条样本（<0 随机一条 resp_len>0 的样本）")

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

    # ---------- policy / ref ----------
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    policy = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=dtype, device_map="auto", trust_remote_code=True
    )
    ref = AutoModelForCausalLM.from_pretrained(
        ref_id, torch_dtype=dtype, device_map="auto", trust_remote_code=True
    )
    try:
        v1 = policy.get_output_embeddings().weight.size(0)
        v2 = ref.get_output_embeddings().weight.size(0)
        if v1 != v2:
            print(f"[warn] vocab_size mismatch: policy={v1} ref={v2}. "
                  f"确保两者 tokenizer/词表兼容，否则 logp 可能无效。")
    except Exception:
        pass

    dev = next(policy.parameters()).device
    print(f"[device] {dev} dtype={next(policy.parameters()).dtype}")
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    # ---------- Env（仅用 helper 编码；不在 env 内部生成） ----------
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

    # ---------- Phase 1：采样 ----------
    cur  = EnvCursor(env, tok, helper, chat_mode="auto", device=dev)
    prov = PromptProvider(cur)
    rw   = RewardComputer(cur,
                          penalty_parse=args.penalty_parse,
                          penalty_dup_thought=args.penalty_dup_thought,
                          penalty_tool=args.penalty_tool)

    prompts = prov.next_batch(args.steps)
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

    # 采样日志
    for i, st in enumerate(stats, 1):
        print(f"[{i}] before={st['phase_before']:<12} -> after={str(st['phase_after']):<12} "
              f"r={st['r_final']:.3f} err={st['err_code']} done={st['done']}")
    phases = [e.phase for e in exps]
    cnt = Counter(phases)
    total_resp_tokens = sum(int(e.resp_len) for e in exps)
    print("—— 采样完成 ——")
    print("样本数 =", len(exps), "resp_tokens =", total_resp_tokens, "phases =", dict(cnt))

    # 过滤 resp_len==0
    exps = [e for e in exps if int(e.resp_len) > 0]
    if not exps:
        print("[err] resp_len 全为 0；请增大 steps 或生成长度。")
        sys.exit(1)

    # ---------- Phase 2：token-level 统计 ----------
    batch = collate_experiences(exps, pad_id=pad_id, device=dev)
    out2 = compute_old(policy=policy, ref=ref, batch=batch)
    flat_old = out2["flat_old_logp"]
    flat_ref = out2["flat_ref_logp"]
    lens     = out2["lens"]
    kl_mean2 = out2["kl_mean"]
    print(f"[phase2] sum(lens)={sum(lens)}  flat_old.numel()={flat_old.numel()}  kl_mean={kl_mean2:.6f}")

    # ---------- Phase 3：KL 塑形 + 末位注入 ----------
    final_rewards = [float(e.final_reward) for e in exps]
    out3 = build_kl_rewards(flat_old, flat_ref, lens, final_rewards, kl_coef=args.kl_coef)
    r_t   = out3["r_t"]
    kl_t  = out3["kl_t"]
    print(f"[phase3] r_t.size={tuple(r_t.shape)}  kl_mean={out3['kl_mean']:.6f}  r_mean={r_t.mean().item():.6f} "
          f"(r_mean 通常略负；末位 token 叠加样本级奖励)")

    # 验收：只末位加终局奖
    nz_idx = [i for i, L in enumerate(lens) if L > 0]
    if nz_idx:
        j = args.show_index if (0 <= args.show_index < len(lens) and lens[args.show_index] > 0) else random.choice(nz_idx)
        pfx = sum(lens[:j]); Lj = lens[j]
        seg = r_t[pfx:pfx+Lj].detach().cpu()
        fr  = final_rewards[j]
        body = seg[:-1].mean().item() if Lj > 1 else float('nan')
        print(f"[check] sample#{j} resp_len={Lj} final_reward={fr:.6f} | r_t[-1]={seg[-1].item():.6f}, r_t[:-1].mean={body:.6f}")
    else:
        print("[warn] lens 全为 0，跳过段尾校验。")

    # ---------- Phase 4：GAE / Returns ----------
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
        }, args.save_to)
        print(f"[saved] tensor pack -> {args.save_to}")
    except Exception as e:
        print(f"[warn] 保存失败：{e}")

    print("[done] sanity pass completed.")


if __name__ == "__main__":
    main()


