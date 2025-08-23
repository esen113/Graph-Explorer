# tot/scripts/train_ppo.py
# -*- coding: utf-8 -*-

import os
import sys
import json
import argparse
import random
from datetime import datetime

import torch
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer

# 让 "python -m tot.scripts.train_ppo" 能 import 包
THIS_FILE = os.path.abspath(__file__)
REPO_ROOT = os.path.dirname(os.path.dirname(THIS_FILE))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tot.env.rl_env import TotEnv


def set_global_seed(seed: int):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_policy_and_tokenizer(
    model_name: str,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
    torch_dtype: str = "float16",
):
    """加载策略模型（带价值头）与分词器；支持 4bit/8bit/16bit。"""
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(torch_dtype, torch.float16)

    bnb_cfg = None
    if load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif load_in_8bit:
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)

    model_kwargs = dict(
        torch_dtype=dtype,
        device_map="auto",
    )
    if bnb_cfg is not None:
        model_kwargs["quantization_config"] = bnb_cfg

    policy = AutoModelForCausalLMWithValueHead.from_pretrained(
        model_name, **model_kwargs
    )
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    return policy, tok


def rebind_env_llm_to_policy(env: TotEnv, policy_model, tokenizer):
    """
    关键一步：
    用 PPO 的策略模型/分词器“替换” llm_factory(hf_chat) 包装器里的底层模型，
    让环境与 PPO 共享参数，训练中权重更新即时生效。
    """
    llm = getattr(env.agent, "llm", None)
    # hf_chat 包装器通常有 model/tokenizer/enc/temperature 等属性
    if llm is None or not hasattr(llm, "invoke"):
        raise RuntimeError("env.agent.llm 不存在或不兼容（缺少 invoke）。请确认 llm_factory 走的是 hf_chat。")

    if hasattr(llm, "model"):
        llm.model = policy_model.pretrained_model if hasattr(policy_model, "pretrained_model") else policy_model
    if hasattr(llm, "tokenizer"):
        llm.tokenizer = tokenizer
    # 有些日志/统计模块会取 llm.enc.encode 估 token
    if hasattr(llm, "enc"):
        try:
            llm.enc = tokenizer  # tokenizer.encode 存在，用作估计
        except Exception:
            pass

    # 对齐温度（可按需覆盖）
    if hasattr(llm, "temperature"):
        llm.temperature = 0.0  # 环境逻辑内默认 0；训练时生成温度由 PPOTrainer.generate 控制


def extract_new_tokens_only(full_ids, prompt_ids):
    """仅取生成的新 tokens（去掉 prompt 部分）。"""
    gen = full_ids[0]
    cut = prompt_ids["input_ids"].shape[1]
    return gen[cut:]


def first_json_like(text: str) -> str:
    """
    保险：从模型输出里“尽力”抽出第一段 JSON（避免因多余前后缀导致解析失败）。
    若找不到，原样返回（交由环境处理：解析失败→反思/恢复）。
    """
    s = text.strip()
    if not s:
        return s
    # 常见 fenced code 块
    if s.startswith("```"):
        s = s.split("```", 2)[1] if "```" in s else s
    # 粗略截取 { ... } 或 [ ... ]
    for l, r in [("{", "}"), ("[", "]")]:
        lpos = s.find(l)
        rpos = s.rfind(r)
        if lpos != -1 and rpos != -1 and rpos > lpos:
            return s[lpos : rpos + 1].strip()
    return s


def main():
    ap = argparse.ArgumentParser("Train PPO with TotEnv (hf_chat via llm_factory, generic datasets)")
    # 数据与环境
    ap.add_argument("--dataset", required=True, help="数据集名（例：biomedical / goodreads / ...）")
    ap.add_argument("--data-root", default=None, help="可选：数据根目录（默认使用仓库 tot/data）")
    ap.add_argument("--use-planner", action="store_true", help="启用 Planner")
    ap.add_argument("--eval-mode", choices=["exact", "gpt4"], default="exact")
    ap.add_argument("--stage-reward", type=float, default=0.0, help="阶段奖励（进入新阶段时的额外奖励）")

    # 模型/工厂
    ap.add_argument("--llm-preset", default="llama31", help="llm_factory 预设（默认 llama31，经由 hf_chat）")
    ap.add_argument("--model-name", required=True, help="HuggingFace 模型路径或ID（与预设架构一致，如 Llama-3.1-8B-Instruct）")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--torch-dtype", default="float16", choices=["float16", "bfloat16", "float32"])

    # 训练超参
    ap.add_argument("--max-episodes", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=None, help="每个 episode 限制步数（可选）")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--outdir", default=os.path.join(REPO_ROOT, "runs", "ppo"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_global_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    # 1) 策略模型 & 分词器
    policy_model, tokenizer = build_policy_and_tokenizer(
        model_name=args.model_name,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        torch_dtype=args.torch_dtype,
    )

    # 2) PPO 配置/实例
    ppo_cfg = PPOConfig(
        learning_rate=args.lr,
        batch_size=1,         # 单步在线更新最稳定
        mini_batch_size=1,
        ppo_epochs=args.ppo_epochs,
        horizon=1024,
    )
    # 参考模型用于 KL 约束（与策略初值一致）
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.model_name,
        device_map="auto",
        torch_dtype=policy_model.pretrained_model.dtype
            if hasattr(policy_model, "pretrained_model") else torch.float16,
        quantization_config=policy_model.pretrained_model.quantization_config
            if hasattr(policy_model, "pretrained_model") else None,
    )
    ppo_trainer = PPOTrainer(config=ppo_cfg, model=policy_model, ref_model=ref_model, tokenizer=tokenizer)

    # 3) 环境（通过 llm_factory → hf_chat）；不写死数据集
    #    注意：这里用 llm_config preset=llama31（内部将用 hf_chat 包装器）
    env = TotEnv(
        dataset_name=args.dataset,
        llm_config={"preset": args.llm_preset},  # 保持和项目一致的工厂入口
        eval_mode=args.eval_mode,
        stage_reward=args.stage_reward,
        use_planner=args.use_planner,
    )
    # 将包装器内部的底层模型/分词器与 PPO 策略绑定，保证共享权重、即时生效
    rebind_env_llm_to_policy(env, policy_model, tokenizer)

    # 4) 训练主循环
    for ep in range(1, args.max_episodes + 1):
        obs, _, done, info = env.reset()
        ep_reward = 0.0
        step_no = 0

        while not done:
            step_no += 1
            if args.max_steps and step_no > args.max_steps:
                # 达到步数上限，强制终止
                break

            # 生成动作
            prompt_ids = tokenizer(obs, return_tensors="pt").to(policy_model.pretrained_model.device)
            gen_ids = ppo_trainer.generate(
                prompt_ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = extract_new_tokens_only(gen_ids, prompt_ids)
            action_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            action_text = first_json_like(action_text)  # 保险裁剪，尽量只保留 JSON 主体

            # 环境执行一步
            next_obs, reward, done, info = env.step(action_text)
            ep_reward += float(reward)

            # PPO 单步更新
            rewards = [torch.tensor(float(reward), device=new_tokens.device)]
            ppo_trainer.step([prompt_ids[0]], [new_tokens], rewards)

            # 准备下一轮
            obs = next_obs

        print(f"[Episode {ep}] total_reward={ep_reward:.3f}  finished={done}")
        if (ep % args.save_every) == 0:
            ckpt = os.path.join(args.outdir, f"ppo_ep{ep}")
            os.makedirs(ckpt, exist_ok=True)
            ppo_trainer.save_pretrained(ckpt)

    # 最终保存
    final_dir = os.path.join(args.outdir, f"ppo_final_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(final_dir, exist_ok=True)
    ppo_trainer.save_pretrained(final_dir)
    print(f"[DONE] saved to: {final_dir}")


if __name__ == "__main__":
    main()
