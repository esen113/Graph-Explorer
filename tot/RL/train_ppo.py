# tot/scripts/train_ppo.py
# -*- coding: utf-8 -*-

import os, sys, argparse, random, torch
from datetime import datetime
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer

# 让 "python -m tot.scripts.train_ppo" 能 import 包
THIS = os.path.abspath(__file__)
REPO_ROOT = os.path.dirname(os.path.dirname(THIS))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tot.env.rl_env import TotEnv
# 用别名确保兼容不同分支的 llm_factory 实现
from tot.llm_factory import get_llm as get_llm_backend


def set_seed(seed: int):
    random.seed(seed)
    try:
        import numpy as np; np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_policy_and_tokenizer(model_path: str, load_in_4bit: bool, load_in_8bit: bool, torch_dtype: str):
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map.get(torch_dtype, torch.float16)
    qconf = None
    if load_in_4bit:
        qconf = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    elif load_in_8bit:
        qconf = BitsAndBytesConfig(load_in_8bit=True)

    model_kwargs = dict(device_map="auto", torch_dtype=dtype)
    if qconf is not None:
        model_kwargs["quantization_config"] = qconf

    policy = AutoModelForCausalLMWithValueHead.from_pretrained(model_path, **model_kwargs)
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return policy, tok


def rebind_env_llm_to_policy(env: TotEnv, policy, tok):
    """让 env.agent.llm（hf_chat 包装器）共享 PPO 策略权重/分词器。"""
    llm = getattr(env.agent, "llm", None)
    if llm is None or not hasattr(llm, "invoke"):
        raise RuntimeError("env.agent.llm 不存在或不兼容。请确认 --llm_backend=hf_chat。")
    base = policy.pretrained_model if hasattr(policy, "pretrained_model") else policy
    if hasattr(llm, "model"):     llm.model = base
    if hasattr(llm, "tokenizer"): llm.tokenizer = tok
    if hasattr(llm, "tok"):       llm.tok = tok      # ChatHFWrapper 常用字段名
    if hasattr(llm, "enc"):       llm.enc = tok      # 估 token 用
    # 环境内部 Thought 阶段保持确定性；动作温度由 PPO generate 控制
    if hasattr(llm, "temperature"): llm.temperature = 0.0


def first_json_like(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("```"):  # 去掉 fenced code 包裹
        parts = s.split("```")
        s = parts[1] if len(parts) > 1 else s
    for l, r in [("{", "}"), ("[", "]")]:
        a, b = s.find(l), s.rfind(r)
        if a != -1 and b != -1 and b > a:
            return s[a:b+1].strip()
    return s


def main():
    ap = argparse.ArgumentParser("PPO training with TotEnv (llm_factory backend style)")
    # —— 与 run.sh 风格一致：位置参数 dataset + 输出目录 ——
    ap.add_argument("dataset", help="数据集名（tot/data/<dataset>/ 下应有 graph.json、data.json|jsonl）")
    ap.add_argument("outdir",  help="输出目录（保存 checkpoint/日志）")
    # —— llm_factory 风格参数 ——
    ap.add_argument("--llm_backend", "--llm-backend", default="hf_chat", choices=["hf_chat", "hf_local", "openai"],
                    help="llm_factory 后端（推荐 hf_chat）")
    ap.add_argument("--model_path", "--model-path", "--model", required=True,
                    help="HuggingFace 模型路径或ID（例：meta-llama/Meta-Llama-3.1-8B-Instruct）")
    ap.add_argument("--temperature", type=float, default=0.7, help="策略生成温度（作用于 PPO generate）")
    ap.add_argument("--max_steps", "--max-steps", type=int, default=None, help="单个 episode 的步数上限")
    # —— 精度/量化 ——
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--torch-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    # —— 环境与奖励 ——
    ap.add_argument("--use-planner", action="store_true")
    ap.add_argument("--stage-reward", type=float, default=0.0)
    ap.add_argument("--eval-mode", choices=["exact", "gpt4"], default="exact")
    # —— PPO 超参 ——
    ap.add_argument("--max-episodes", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.llm_backend != "hf_chat":
        # 训练时我们需要可本地微调的基座模型；openai 等远程后端不适合做 PPO。
        raise SystemExit("当前训练脚本仅支持 --llm_backend=hf_chat（本地可训练模型）。")

    set_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    # 1) 策略模型 & 分词器（可 4/8bit/16bit）
    policy, tok = build_policy_and_tokenizer(
        model_path=args.model_path,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        torch_dtype=args.torch_dtype,
    )

    # 2) PPO 配置 + 参考模型（KL 约束）
    ppo_cfg = PPOConfig(
        learning_rate=args.lr, batch_size=1, mini_batch_size=1,
        ppo_epochs=args.ppo_epochs, horizon=1024
    )
    ref = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.model_path,
        device_map="auto",
        torch_dtype=policy.pretrained_model.dtype if hasattr(policy, "pretrained_model") else torch.float16,
        quantization_config=getattr(policy.pretrained_model, "quantization_config", None)
    )
    ppo = PPOTrainer(config=ppo_cfg, model=policy, ref_model=ref, tokenizer=tok)

    # 3) 用 llm_factory 构建 hf_chat 包装器（与 run.sh 一样），交给环境
    llm = get_llm_backend(args.llm_backend, model_path=args.model_path)
    env = TotEnv(
        dataset_name=args.dataset,
        llm=llm,                          # 直接注入 llm_factory 创建的包装器
        eval_mode=args.eval_mode,
        stage_reward=args.stage_reward,
        use_planner=args.use_planner,
    )
    # 让包装器共享 PPO 策略权重/分词器
    rebind_env_llm_to_policy(env, policy, tok)

    # 4) 训练主循环
    for ep in range(1, args.max_episodes + 1):
        obs, _, done, _ = env.reset()
        total_r, step = 0.0, 0
        while not done:
            step += 1
            if args.max_steps and step > args.max_steps:
                break
            # 用 chat 模板构造输入，与 ChatHFWrapper.invoke 对齐
            msgs = [{"role": "user", "content": obs}]
            prompt = tok.apply_chat_template(
                msgs, add_generation_prompt=True, return_tensors="pt"
            ).to(ppo.accelerator.device)
            gen = ppo.generate(
                prompt,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            )
            # 仅取新生成部分
            new_tokens = gen[0, prompt.shape[1]:]
            action_text = tok.decode(new_tokens, skip_special_tokens=True).strip()
            action_text = first_json_like(action_text)

            nxt, r, done, _ = env.step(action_text)
            total_r += float(r)

            # PPO 单步更新
            ppo.step([prompt[0]], [new_tokens], [torch.tensor(float(r), device=new_tokens.device)])

            obs = nxt

        print(f"[Episode {ep}] total_reward={total_r:.3f} finished={done}")
        if ep % args.save_every == 0:
            ckpt = os.path.join(args.outdir, f"ppo_ep{ep}")
            os.makedirs(ckpt, exist_ok=True)
            ppo.save_pretrained(ckpt)

    final_dir = os.path.join(args.outdir, f"ppo_final_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(final_dir, exist_ok=True)
    ppo.save_pretrained(final_dir)
    print(f"[DONE] saved to: {final_dir}")


if __name__ == "__main__":
    main()
