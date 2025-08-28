# -*- coding: utf-8 -*-
# 说明：
# - 只惩罚“出错的输出”（action/重复 thought/反思里的纠正 JSON 仍 parse fail），不惩罚“处在 reflection 相位”的步。
# - 默认把第 n 步 action 的奖励复制一份给它的上步 n‑1 thought（无开关）。
# - 适配 TRL 0.21（PPOTrainer(args=..., processing_class=..., reward_model=..., value_model=..., train_dataset=...)）。
# - 支持 4bit/LoRA，chat 模板/普通模式编码切换，调试日志完整。

import os, json, logging, argparse
import torch
import torch.nn as nn
from datasets import Dataset

from trl import (
    PPOConfig,
    PPOTrainer,
    AutoModelForCausalLMWithValueHead,
    create_reference_model,
)
from transformers import AutoTokenizer, BitsAndBytesConfig, GenerationConfig
from peft import LoraConfig

from tot.chat_hf_wrapper import ChatHFWrapper   # 对话模板编码（构建 query input_ids）
from tot.env.rl_env import TotEnv               # 环境


def ensure_generation_config_on_wrapper(wrapper_model, tok):
    """
    给 TRL 的 AutoModelForCausalLMWithValueHead（或 PEFT 包装）补上 .generation_config。
    优先取到底座 LM 的 generation_config；没有就从 config 构造；最后兜底一个空的。
    并把 eos/pad token id 用 tokenizer 补齐。
    """
    base = getattr(wrapper_model, "pretrained_model", wrapper_model)
    gen_cfg = getattr(wrapper_model, "generation_config", None)
    if gen_cfg is None:
        gen_cfg = getattr(base, "generation_config", None)
    if gen_cfg is None and hasattr(base, "config"):
        try:
            gen_cfg = GenerationConfig.from_model_config(base.config)
        except Exception:
            gen_cfg = GenerationConfig()

    # 补齐 eos/pad
    if tok is not None:
        if getattr(gen_cfg, "eos_token_id", None) is None and tok.eos_token_id is not None:
            gen_cfg.eos_token_id = tok.eos_token_id
        if getattr(gen_cfg, "pad_token_id", None) is None and tok.pad_token_id is not None:
            gen_cfg.pad_token_id = tok.pad_token_id

    wrapper_model.generation_config = gen_cfg


def setup_logger():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def build_policy_and_tok(model_id, load_in_4bit=False, lora=None, dtype="bf16", attn_impl="auto"):
    # 1) tokenizer
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # 2) 量化/精度
    if dtype == "bf16":
        td = torch.bfloat16
    elif dtype == "fp16":
        td = torch.float16
    else:
        td = torch.float32

    qconf = None
    if load_in_4bit:
        qconf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )

    # 3) LoRA（仅套底座 Transformer 的注意力/MLP；不套 v_head）
    peft_cfg = None
    if lora is not None:
        peft_cfg = LoraConfig(
            r=lora.get("r", 16),
            lora_alpha=lora.get("alpha", 32),
            lora_dropout=lora.get("dropout", 0.05),
            bias="none",
            target_modules=lora.get("target", ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]),
            task_type="CAUSAL_LM"
        )

    # 4) 策略（带价值头）
    attn_impl_resolved = (
        "flash_attention_2" if attn_impl == "flash2"
        else attn_impl if attn_impl in {"sdpa", "eager", "auto"} else "auto"
    )
    policy = AutoModelForCausalLMWithValueHead.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=None if qconf else td,
        quantization_config=qconf,
        peft_config=peft_cfg,
        trust_remote_code=True,
        attn_implementation=attn_impl_resolved,
    )

    base = getattr(policy, "pretrained_model", policy)
    try:
        base.config.use_cache = False  # 反向更稳；生成时可临时覆盖
    except Exception:
        pass

    return policy, tok


# === 兼容接线：让包装器看起来像完整 HF 模型（供 TRL PolicyAndValueWrapper 取 backbone）===
def _wire_value_model_compat(m):
    """
    让 TRL 能把 value_model 当成“有 backbone 的完整模型”用：
      - 给 wrapper 挂 base_model_prefix（从底座抄过来，通常是 'model'）
      - 再把同名 backbone 模块挂到 wrapper 上（指向底座的 backbone）
    """
    base = getattr(m, "pretrained_model", None)
    if base is None:
        return m
    prefix = getattr(base, "base_model_prefix", "model")   # LLaMA 等通常是 'model'
    if not hasattr(m, "base_model_prefix"):
        setattr(m, "base_model_prefix", prefix)
    if not hasattr(m, prefix):  # wrapper.model = base.model
        setattr(m, prefix, getattr(base, prefix))
    return m


def build_ref(policy):
    # clone & freeze，结构完全匹配，KL 稳定
    ref = create_reference_model(policy)
    # 对齐 generation_config（部分版本需要）
    try:
        gen_cfg = getattr(ref, "generation_config", None) or getattr(policy, "generation_config", None)
        if gen_cfg is not None:
            ref.generation_config = gen_cfg
    except Exception:
        pass
    return ref


def install_reward_fn(env_class: type, mode: str = "gpt4_em"):
    """
    猴补 TotEnv._final_reward：
      - gpt4_em：GPT4 打分优先，异常/不可用时回退 EM；最终取 max(EM, GPT)
      - em：仅 EM
    """
    from tot.agent.GraphAgent import EM as _EM
    try:
        from gpt4_eval import gpt4_score
    except Exception:
        gpt4_score = None

    def _only_em(self, answer: str) -> float:
        gt = self.cur_answer or ""
        return 1.0 if _EM(answer or "", gt) else 0.0

    def _gpt4_or_em(self, answer: str) -> float:
        gt = self.cur_answer or ""
        if not gt:
            return 0.0
        em = 1.0 if _EM(answer or "", gt) else 0.0
        if gpt4_score is None:
            return em
        try:
            g = float(gpt4_score(self.cur_question or "", gt, answer or ""))
            g = 0.0 if g < 0.0 else (1.0 if g > 1.0 else g)
        except Exception:
            g = None
        return max(em, g) if g is not None else em

    if mode == "em":
        env_class._final_reward = _only_em
        logging.info("[Reward] use EM only.")
    else:
        env_class._final_reward = _gpt4_or_em
        logging.info("[Reward] use GPT4 score with EM fallback.")


def encode_query(obs: str, tok: AutoTokenizer, device, chat_mode: str, chat_helper: ChatHFWrapper|None):
    """
    chat_mode: "auto"（有模板就用）|"on"|"off"
    chat_helper: 若传入，用它的 build_query_ids（含滑窗截断）；否则退回 tok.apply_chat_template
    """
    def has_template(tk): return hasattr(tk, "apply_chat_template")
    use_chat = (chat_mode == "on") or (chat_mode == "auto" and has_template(tok))

    if use_chat:
        messages = [{"role": "user", "content": obs}]
        if chat_helper is not None:
            ids = chat_helper.build_query_ids(messages, device=device, add_generation_prompt=True)
            return ids
        # 兜底：直接用 tokenizer 的模板
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    else:
        return tok(obs, return_tensors="pt", add_special_tokens=True).input_ids.to(device)


def build_penalty_map(args):
    return {
        "parse": float(args.penalty_parse),                   # JSON 解析失败
        "duplicate_thought": float(args.penalty_dup_thought), # Thought 重复
        "tool_error": float(args.penalty_tool),               # 工具错误（若环境会返回）
    }


def apply_error_shaping(base_reward: float, info: dict, penalty_map: dict) -> tuple[float, float, str]:
    """只在“当前这一步的输出有明确错误码”时扣分。"""
    r = float(base_reward)
    err = info.get("last_err_code")
    if not err:
        return r, 0.0, None
    penalty = float(penalty_map.get(err, 0.0))
    return r - penalty, penalty, err


def print_trainable_summary(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info("[Trainable] %.2f%% params trainable (%d/%d)",
                 100.0*trainable/total, trainable, total)

    if hasattr(model, "v_head"):
        v_params = list(model.v_head.parameters())
        v_trainable = any(p.requires_grad for p in v_params)
        v_dtype = list({str(p.dtype) for p in v_params})
        v_device = list({str(p.device) for p in v_params})
        logging.info("[v_head] trainable=%s dtype=%s device=%s", v_trainable, v_dtype, v_device)
    else:
        logging.info("[v_head] not found")

    has_lora = False
    for n, p in model.named_parameters():
        if p.requires_grad and ("lora" in n.lower()):
            logging.info("[LoRA] %s %s", n, tuple(p.shape)); has_lora = True
    if not has_lora:
        logging.info("[LoRA] no trainable lora modules detected")


def save_ckpt(ppo: PPOTrainer, policy, path: str):
    os.makedirs(path, exist_ok=True)
    try:
        ppo.save_model(path)  # TRL 0.21 推荐
        logging.info("[SAVE] checkpoint via PPOTrainer.save_model -> %s", path)
        return
    except Exception:
        pass
    try:
        policy.save_pretrained(path)  # 兜底：只存策略
        logging.info("[SAVE] checkpoint via policy.save_pretrained -> %s", path)
    except Exception as e:
        logging.warning("[SAVE] failed: %s", e)


def main():
    setup_logger()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--outdir", default="ppo_runs")
    ap.add_argument("--chat-template", default="auto", choices=["auto","on","off"])

    # 生成长度（按相位可分开）
    ap.add_argument("--max-new-thought", type=int, default=64)
    ap.add_argument("--max-new-action", type=int, default=128)
    ap.add_argument("--max-new-reflection", type=int, default=192)

    ap.add_argument("--temperature", type=float, default=0.7)

    # PPO（TRL 0.21）
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--mini-batch", type=int, default=4)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--init-kl", type=float, default=0.05)

    # 量化/精度/LoRA
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--dtype", default="bf16", choices=["bf16","fp16","fp32"])
    ap.add_argument("--attn-impl", default="auto", choices=["auto","flash2","sdpa"])
    ap.add_argument("--use-lora", action="store_true")

    # 错误惩罚（分类型）
    ap.add_argument("--penalty-parse", type=float, default=0.5)
    ap.add_argument("--penalty-dup-thought", type=float, default=0.1)
    ap.add_argument("--penalty-tool", type=float, default=0.2)

    # 奖励度量（终局）
    ap.add_argument("--reward-metric", default="gpt4_em", choices=["gpt4_em","em"])

    # 训练控制与日志
    ap.add_argument("--log-jsonl", default="ppo_steps.jsonl")
    ap.add_argument("--print-every", type=int, default=10)
    ap.add_argument("--max-total-steps", type=int, default=0)  # 0=无限循环
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    jsonl_path = os.path.join(args.outdir, args.log_jsonl)

    # 1) 策略/分词器（含量化/LoRA）
    lora_cfg = dict(r=16, alpha=32, dropout=0.05) if args.use_lora else None
    actor, tok = build_policy_and_tok(
        args.model_id, load_in_4bit=args.load_in_4bit, lora=lora_cfg, dtype=args.dtype, attn_impl=args.attn_impl
    )
    actor = _wire_value_model_compat(actor)  # ★ 给包装器挂上 backbone/前缀
    ensure_generation_config_on_wrapper(actor, tok)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    print_trainable_summary(actor)

    # ★ 保存“底座 LM”，以后一直用这个来 generate（避免拿到 PolicyAndValueWrapper）
    actor_base = getattr(actor, "pretrained_model", actor)

    # 2) 参考（KL）
    ref = build_ref(actor)
    ensure_generation_config_on_wrapper(ref, tok)

    # 3) PPO（TRL 0.21：必须补齐 reward_model / value_model / train_dataset）
    ppo_cfg = PPOConfig(
        learning_rate=args.lr,
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch,
        num_ppo_epochs=args.ppo_epochs,
        kl_coef=args.init_kl,
        kl_estimator="k1",
        logging_steps=args.print_every,
    )
    if hasattr(ppo_cfg, "stop_token_id") and tok.eos_token_id is not None:
        ppo_cfg.stop_token_id = tok.eos_token_id

    reward_model = nn.Identity()                      # 占位：我们用环境的 score
    train_dataset = Dataset.from_dict({"prompt": ["_"]})  # 占位数据集

    ppo = PPOTrainer(
        args=ppo_cfg,
        processing_class=tok,     # v0.21 用 processing_class（而非 tokenizer）
        model=actor,              # actor（带 value head 的 TRL wrapper）
        ref_model=ref,            # KL 对照
        reward_model=reward_model,
        value_model=actor,        # ★ 让 TRL 找得到 critic_backbone（共享 backbone + v_head）
        train_dataset=train_dataset,
    )
    device = ppo.accelerator.device

    # 4) 环境（注入同一策略到 ChatHFWrapper：只用于编码 query ids）
    chat_helper = ChatHFWrapper(model=actor, tokenizer=tok)
    install_reward_fn(TotEnv, mode=args.reward_metric)
    env = TotEnv(
        dataset_name=args.dataset,
        llm=chat_helper,
        external_thought=True,
        external_reflection=True,
        stage_reward=0.0,
        eval_mode="gpt4",   # 标签而已；终局奖励由我们猴补的 _final_reward 决定
    )

    # 5) 生成参数（按当前相位选择 max_new_*）
    def cur_gen_kwargs(phase: str):
        if phase == "thought":
            mx = args.max_new_thought
        elif phase == "reflection":
            mx = args.max_new_reflection
        else:
            mx = args.max_new_action
        return dict(
            max_new_tokens=mx,
            do_sample=True,
            temperature=args.temperature,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            use_cache=True,  # 生成阶段开 cache
        )

    # ★ A. 统一取得“单步更新”函数（兼容不同 TRL 构建）
    train_step_fn = getattr(ppo, "step", None) or getattr(ppo, "batched_step", None)
    if train_step_fn is None:
        raise RuntimeError(
            "This TRL build does not expose PPOTrainer.step/batched_step. "
            "Please keep trl==0.21.0 (PyPI) or adjust to the trainer.train() pipeline."
        )

    # 6) 主循环
    f = open(jsonl_path, "a", encoding="utf-8")
    obs, _, done, info = env.reset(sample="sequence")
    step_idx = 0
    penalty_map = build_penalty_map(args)

    # 上一条 thought 的缓存（无开关）：用于把“当前 action 的奖励”复制给“上一 thought”
    prev_thought = None   # (query_tensor, response_tensor)

    try:
        while True:
            step_idx += 1
            phase = info.get("phase", "action")  # 本步要生成的相位
            q_ids = encode_query(obs, tok, device, args.chat_template, chat_helper)  # shape: [1, L]

            # —— 生成：固定用“策略底座 LM” —— #
            # ★ B. 显式 attention_mask，避免 pad==eos 的警告与潜在不稳定
            with torch.no_grad():
                attn_mask = (q_ids != tok.pad_token_id).long()
                out_ids = actor_base.generate(
                    input_ids=q_ids,
                    attention_mask=attn_mask,
                    **cur_gen_kwargs(phase)
                )
            resp_ids = out_ids[0, q_ids.size(1):]  # 仅“新生成”的响应
            response = tok.decode(resp_ids, skip_special_tokens=True)

            # 环境交互 -> 基础奖励
            next_obs, base_r, done, info = env.step(response)

            # 只在“当前这一步出现错误码”时扣分
            final_r, penalty, err_code = apply_error_shaping(float(base_r), info, penalty_map)

            # 1) 先更新本步（thought/action/reflection 都照常）
            train_step_fn(
                queries=[q_ids[0]],
                responses=[resp_ids],
                scores=[torch.tensor(final_r, dtype=torch.float32, device=device)],
                response_masks=[torch.ones_like(resp_ids, dtype=torch.long)]
            )

            # 2) 如果本步是 action，把同一份奖励复制给“上一条 thought”
            if phase == "action" and prev_thought is not None:
                tq, tr = prev_thought
                train_step_fn(
                    queries=[tq],
                    responses=[tr],
                    scores=[torch.tensor(final_r, dtype=torch.float32, device=device)],
                    response_masks=[torch.ones_like(tr, dtype=torch.long)]
                )
                prev_thought = None  # 用过一次就清掉

            # 若本步是 thought，则把它存为“上一条 thought”
            if phase == "thought":
                prev_thought = (q_ids[0], resp_ids)

            # Debug：写 JSONL
            stats = dict(
                t=step_idx,
                phase_before=phase,
                phase_after=info.get("phase"),
                r_raw=float(base_r),
                penalty=float(penalty),
                r_final=float(final_r),
                err_code=err_code,
                stage=info.get("stage_index"),
                kl=float(getattr(getattr(ppo, "current_kl", None), "value", -1.0)),
                lr=float(getattr(ppo.optimizer, "param_groups", [{}])[0].get("lr", -1.0)),
                mem_alloc=float(torch.cuda.memory_allocated()/1e9) if torch.cuda.is_available() else 0.0,
                mem_reserved=float(torch.cuda.memory_reserved()/1e9) if torch.cuda.is_available() else 0.0,
                done=bool(done),
            )
            f.write(json.dumps(stats, ensure_ascii=False) + "\n"); f.flush()

            if args.print_every and step_idx % args.print_every == 0:
                logging.info(
                    "[step=%d] phase=%s -> %s | r=%.4f raw=%.4f - penalty=%.3f | err=%s | KL=%.4f | mem=%.1f/%.1f GB",
                    step_idx, phase, info.get("phase"),
                    stats["r_final"], stats["r_raw"], stats["penalty"], stats["err_code"],
                    stats["kl"], stats["mem_alloc"], stats["mem_reserved"]
                )

            # 下一轮
            if done:
                obs, _, done, info = env.reset(sample="sequence")
                prev_thought = None  # 开新 episode 清空
            else:
                obs = next_obs

            # 全局步数上限
            if args.max_total_steps > 0 and step_idx >= args.max_total_steps:
                break
    finally:
        f.close()

    # 保存 checkpoint（双路兜底）
    ckpt = os.path.join(args.outdir, "ppo_final")
    save_ckpt(ppo, actor, ckpt)


if __name__ == "__main__":
    main()
