# -*- coding: utf-8 -*-
# 说明：
# - 只惩罚“出错的输出”（action/重复 thought/反思里的纠正 JSON 仍 parse fail），不惩罚“处在 reflection 相位”的步。
# - 支持 GPT4 优先 + EM 兜底的终局奖励（可开关）。
# - 支持 4bit/LoRA，chat 模板/普通模式编码切换，调试日志完整。

import os, json, time, logging, argparse
import torch
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead, create_reference_model
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig

from tot.chat_hf_wrapper import ChatHFWrapper   # ☆ 用于对话模板编码（支持注入已有策略，生成走底座 LM）
from your_pkg.tot_env import TotEnv             # ☆ 你的环境

# -------------------- logging --------------------
def setup_logger():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# -------------------- policy / tok --------------------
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
    policy = AutoModelForCausalLMWithValueHead.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=None if qconf else td,
        quantization_config=qconf,
        peft_config=peft_cfg,
        trust_remote_code=True,
    )
    base = getattr(policy, "pretrained_model", policy)
    try:
        # 训练更稳：反向关闭 use_cache（生成时 PPO 会处理）
        base.config.use_cache = False
        if attn_impl == "flash2":
            base.config._attn_implementation = "flash_attention_2"
        elif attn_impl == "sdpa":
            base.config._attn_implementation = "sdpa"
    except Exception:
        pass

    return policy, tok, qconf

def build_ref(policy):
    # 用 TRL 的 clone & freeze，结构完全匹配，KL 更稳
    ref = create_reference_model(policy)
    # 对齐 generation_config（部分版本必需）
    try:
        gen_cfg = getattr(ref, "generation_config", None) or getattr(policy, "generation_config", None)
        if gen_cfg is not None:
            ref.generation_config = gen_cfg
    except Exception:
        pass
    return ref

# -------------------- 训练期 reward 函数 --------------------
def install_reward_fn(env_class: type, mode: str = "gpt4_em"):
    """
    在不改环境源码的前提下，猴补 TotEnv._final_reward：
      - gpt4_em：GPT4 打分优先，异常/不可用时回退 EM；最终取 max(EM, GPT)
      - em：仅 EM（便宜且可重复）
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

# -------------------- 编码（chat/普通） --------------------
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

# -------------------- 错误惩罚（只罚“出错的输出”） --------------------
def build_penalty_map(args):
    return {
        "parse": float(args.penalty_parse),                   # JSON 解析失败（含反思里的纠正 JSON 解析失败）
        "duplicate_thought": float(args.penalty_dup_thought), # Thought 重复
        "tool_error": float(args.penalty_tool),               # 工具错误（若你的环境会返回）
        # 可继续扩展新的错误码...
    }

def apply_error_shaping(base_reward: float, info: dict, penalty_map: dict) -> tuple[float, float, str]:
    """
    只在“当前这一步的输出有明确错误码”时扣分。
    不因为进入 reflection 就扣（避免冤罚）。
    返回：(最终奖励, 施加的惩罚值, 错误码或 None)
    """
    r = float(base_reward)
    err = info.get("last_err_code")
    if not err:
        return r, 0.0, None
    penalty = float(penalty_map.get(err, 0.0))
    return r - penalty, penalty, err

# -------------------- 可训练参数检查（v_head/LoRA） --------------------
def print_trainable_summary(policy):
    total = sum(p.numel() for p in policy.parameters())
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    logging.info("[Trainable] %.2f%% params trainable (%d/%d)",
                 100.0*trainable/total, trainable, total)

    if hasattr(policy, "v_head"):
        v_params = list(policy.v_head.parameters())
        v_trainable = any(p.requires_grad for p in v_params)
        v_dtype = list({str(p.dtype) for p in v_params})
        v_device = list({str(p.device) for p in v_params})
        logging.info("[v_head] trainable=%s dtype=%s device=%s", v_trainable, v_dtype, v_device)
    else:
        logging.info("[v_head] not found")

    # LoRA 模块一览（如有）
    has_lora = False
    for n, p in policy.named_parameters():
        if p.requires_grad and ("lora" in n.lower()):
            logging.info("[LoRA] %s %s", n, tuple(p.shape)); has_lora = True
    if not has_lora:
        logging.info("[LoRA] no trainable lora modules detected")

# -------------------- main --------------------
def main():
    setup_logger()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--dataset", default=None)                 # TotEnv 内部会按数据集名加载
    ap.add_argument("--outdir", default="ppo_runs")            # 保存日志/ckpt
    ap.add_argument("--chat-template", default="auto", choices=["auto","on","off"])

    # 生成长度（按相位可分开）
    ap.add_argument("--max-new-thought", type=int, default=64)
    ap.add_argument("--max-new-action", type=int, default=128)
    ap.add_argument("--max-new-reflection", type=int, default=192)

    ap.add_argument("--temperature", type=float, default=0.7)

    # PPO
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--mini-batch", type=int, default=4)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--target-kl", type=float, default=0.1)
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
    policy, tok, qconf = build_policy_and_tok(
        args.model_id, load_in_4bit=args.load_in_4bit, lora=lora_cfg, dtype=args.dtype, attn_impl=args.attn_impl
    )
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    print_trainable_summary(policy)

    # 2) 参考（KL）
    ref = build_ref(policy)

    # 3) PPO
    ppo_cfg = PPOConfig(
        learning_rate=args.lr,
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch,
        ppo_epochs=args.ppo_epochs,
        target_kl=args.target_kl,
        init_kl_coef=args.init_kl,
        adap_kl_ctrl=True,
    )
    ppo = PPOTrainer(config=ppo_cfg, model=policy, ref_model=ref, tokenizer=tok)
    device = ppo.accelerator.device

    # 4) 环境（注入同一策略到 ChatHFWrapper：生成统一走底座 LM，不用价值头）
    chat_helper = ChatHFWrapper(model=policy, tokenizer=tok)
    # 训练期：装载“GPT4优先 + EM兜底”或“纯 EM”奖励
    install_reward_fn(TotEnv, mode=args.reward_metric)

    env = TotEnv(
        dataset_name=args.dataset,
        llm=chat_helper,
        external_thought=True,
        external_reflection=True,
        stage_reward=0.0,         # 如需阶段奖励，可在这里设置
        eval_mode="gpt4",         # 仅标签；最终奖励由我们猴补的 _final_reward 决定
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
        )

    # 6) 主循环
    f = open(jsonl_path, "a", encoding="utf-8")
    obs, _, done, info = env.reset(sample="sequence")
    step_idx = 0
    penalty_map = build_penalty_map(args)

    # ☆ 新增：上一条 thought 的缓存（仅用于“复制 action 奖励”）
    prev_thought = None   # (query_tensor, response_tensor)

    try:
        while True:
            step_idx += 1
            phase = info.get("phase", "action")  # 本步要生成的相位
            q_ids = encode_query(obs, tok, device, args.chat_template, chat_helper)

            # 生成（用 PPO 的 generate；内部会对齐 dtype/设备。采样只走“响应段”）
            with torch.no_grad():
                out_ids = ppo.generate(q_ids, **cur_gen_kwargs(phase))
            resp_ids = out_ids[0, q_ids.size(1):]
            response = tok.decode(resp_ids, skip_special_tokens=True)

            # 环境交互 -> 奖励（镜像奖励已在 env 内部处理）
            next_obs, base_r, done, info = env.step(response)

            # ☆ 只在“当前这一步出现错误码”时扣分（覆盖：action 出错 / thought 重复 / 反思纠正 JSON 解析失败）
            final_r, penalty, err_code = apply_error_shaping(float(base_r), info, penalty_map)

            # 先更新本步（thought/action/reflection 都照常）
            ppo.step(
                queries=[q_ids[0]],
                responses=[resp_ids],
                scores=[torch.tensor(final_r, dtype=torch.float32, device=device)],
                response_masks=[torch.ones_like(resp_ids, dtype=torch.bool)]
            )

            # ☆ 唯一新增逻辑：如果本步是 action，复制同一份奖励给“上一条 thought”
            if phase == "action" and prev_thought is not None:
                tq, tr = prev_thought
                ppo.step(
                    queries=[tq],
                    responses=[tr],
                    scores=[torch.tensor(final_r, dtype=torch.float32, device=device)],
                    response_masks=[torch.ones_like(tr, dtype=torch.bool)]
                )
                prev_thought = None  # 用过一次就清掉，避免下个 action 再吃一遍

            # 若本步是 thought，则把它存为“上一条 thought”
            if phase == "thought":
                prev_thought = (q_ids[0], resp_ids)

            # Debug：写 JSONL（保持原字段，不新增开关/字段）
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
                prev_thought = None  # 开新 episode 时清空
            else:
                obs = next_obs

            # 全局步数上限
            if args.max_total_steps > 0 and step_idx >= args.max_total_steps:
                break
    finally:
        f.close()

    # 可选：保存一次 checkpoint
    ckpt = os.path.join(args.outdir, "ppo_final")
    os.makedirs(ckpt, exist_ok=True)
    ppo.save_pretrained(ckpt)
    logging.info("[SAVE] checkpoint -> %s", ckpt)

if __name__ == "__main__":
    main()

