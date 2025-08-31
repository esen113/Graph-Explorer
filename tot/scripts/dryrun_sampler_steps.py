# -*- coding: utf-8 -*-
"""
Dry-run sampler (HF, Llama-3.1-8B-Instruct) to inspect training-like step-level outputs.
- 100% mirror training rollout path, but **strictly serial** to avoid phase drift:
    for t in range(T):
        item = cursor.next_prompt()                  # 只取 1 条
        (resp_ids, resp_text) = generate_for_batch(..., [item])[0]
        rewarder.score_and_advance([item], [(resp_ids, resp_text)], want_logs=True)
- Writes ONE FILE PER STEP under:
    logs/minippo_steps_dir/<dataset>/<run_tag>/iter_XXXXXX/step_YYYY.json|txt

Examples:
  # 基本：用预训练底座
  python -m tot.scripts.dryrun_sampler_steps \
    --dataset biomedical --iters 1 --steps 8 \
    --model-id meta-llama/Llama-3.1-8B-Instruct \
    --log-steps-stdout --step-run-tag llama31_baseline

  # 复现某训练步的 actor（加载 LoRA 适配器）
  python -m tot.scripts.dryrun_sampler_steps \
    --dataset biomedical --iters 1 --steps 8 \
    --model-id meta-llama/Llama-3.1-8B-Instruct \
    --resume ckpts/minippo/step_000100 \
    --log-steps-stdout --step-run-tag resume_000100
"""

from __future__ import annotations
import os
import json
import time
import argparse
import random
from typing import List, Tuple, Dict, Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# Project imports (must exist)
from tot.env.rl_env import TotEnv
from tot.chat_hf_wrapper import ChatHFWrapper
from tot.rl.sampler import EnvCursor, RewardComputer, generate_for_batch


# ---------------------------- helpers (match training) ---------------------------- #

def _ensure_pad_id(tok) -> int:
    if tok.pad_token_id is not None:
        return int(tok.pad_token_id)
    if tok.eos_token_id is not None:
        return int(tok.eos_token_id)
    return 0

def _bf16_ok() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()

def _guess_max_memory(reserve_gib: int = 4) -> Dict:
    mm: Dict[Any, str] = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            cap_gib = int(torch.cuda.get_device_properties(i).total_memory / (1024**3))
            mm[i] = f"{max(1, cap_gib - reserve_gib)}GiB"
    mm["cpu"] = "64GiB"
    return mm


# ---------------------------- I/O: save one file per step ---------------------------- #

def _save_step_records(step_root: str, dataset: str, run_tag: str, iterno: int,
                       step_logs: List[Dict[str, Any]], log_steps_stdout: bool = False):
    """Save each step as JSON + pretty TXT under:
         step_root/<dataset>/<run_tag>/iter_XXXXXX/step_YYYY.json|txt
    """
    iter_dir = os.path.join(step_root, dataset, run_tag, f"iter_{iterno:06d}")
    os.makedirs(iter_dir, exist_ok=True)

    for idx, rec in enumerate(step_logs, 1):
        rec_out = {
            # --- meta ---
            "iter": iterno,
            "idx": idx,
            "dataset": dataset,
            "t": rec.get("t"),
            "qid": rec.get("qid"),

            # --- phases/stage ---
            "phase_before": rec.get("phase_before"),
            "phase_after": rec.get("phase_after"),
            "stage_before": rec.get("stage_before"),
            "stage_after": rec.get("stage_after"),

            # --- prompts & outputs ---
            "prompt_full": rec.get("prompt_full", rec.get("prompt_in", "")),
            "prompt_tokens": rec.get("prompt_tokens"),
            "prompt_decoded_raw": rec.get("prompt_decoded_raw", ""),
            "response_text": rec.get("response_text", ""),
            "response_tokens": rec.get("response_tokens"),
            "next_state_full": rec.get("next_state_full", ""),

            # --- chat templating audit ---
            "chat_mode": rec.get("chat_mode"),
            "chat_backend": rec.get("chat_backend"),
            "chat_used": rec.get("chat_used"),
            "chat_pre_templated": rec.get("chat_pre_templated"),
            "chat_decision": rec.get("chat_decision"),

            # --- rewards ---
            "reward": {
                "raw": rec.get("r_raw", 0.0),
                "penalty": rec.get("penalty", 0.0),
                "final": rec.get("r_final", 0.0),
            },
            "last_action_reward": rec.get("last_action_reward", 0.0),
            "mirrored_reward_for_last_thought": rec.get("mirrored_reward_for_last_thought", 0.0),

            # --- status ---
            "err_code": rec.get("err_code"),
            "done": rec.get("done", False),

            # --- pretty view (human-friendly) ---
            "pretty": rec.get("pretty", ""),
        }

        base = os.path.join(iter_dir, f"step_{idx:04d}")
        json_path = base + ".json"
        txt_path = base + ".txt"

        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(rec_out, jf, ensure_ascii=False, indent=2)

        hdr = (f"[iter {iterno} | step {idx}] "
               f"phase={rec_out['phase_before']}→{rec_out['phase_after']} "
               f"stage={rec_out['stage_before']}→{rec_out['stage_after']} "
               f"err={rec_out['err_code']} done={rec_out['done']}")
        pretty_txt = "\n".join([
            hdr,
            "STATE:",
            rec_out["prompt_full"] or "",
            "OUTPUT:",
            rec_out["response_text"] or "",
            f"REWARD: raw={rec_out['reward']['raw']:.6f} "
            f"penalty={rec_out['reward']['penalty']:.6f} "
            f"final={rec_out['reward']['final']:.6f}",
            f"TOKENS: prompt={rec_out['prompt_tokens']} resp={rec_out['response_tokens']}",
            ("NEXT_STATE: " + (rec_out["next_state_full"] or "")),
            "-" * 80,
        ])
        with open(txt_path, "w", encoding="utf-8") as tf:
            tf.write(pretty_txt + ("\n" if not pretty_txt.endswith("\n") else ""))

        if log_steps_stdout:
            print(f"[iter {iterno} | step {idx}] "
                  f"r={rec_out['reward']['final']:.4f} "
                  f"phase={rec_out['phase_before']}→{rec_out['phase_after']} "
                  f"err={rec_out['err_code']} "
                  f"prompt_tok={rec_out['prompt_tokens']} resp_tok={rec_out['response_tokens']}")


# ---------------------------- CLI ---------------------------- #

def build_argparser():
    ap = argparse.ArgumentParser("Dry-run (HF) to dump per-step files, mirroring training rollout")
    # Data / env
    ap.add_argument("--dataset", default="biomedical", help="dataset name registered in TotEnv")
    ap.add_argument("--iters", type=int, default=1, help="how many dry-run iterations")
    ap.add_argument("--steps", type=int, default=8, help="rollout steps per iteration (sequential)")

    # Models (match training defaults)
    ap.add_argument("--model-id", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--resume", default="", help="optional LoRA adapter dir to load (replicate a trained actor)")
    ap.add_argument("--reserve-gib", type=int, default=4, help="per-GPU memory reserve for sharding")

    # Generation (match training)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-thought", type=int, default=64)
    ap.add_argument("--max-new-action", type=int, default=128)
    ap.add_argument("--max-new-reflection", type=int, default=192)

    # Env switches (training parity)
    ap.add_argument("--external-thought", dest="external_thought", action="store_true")
    ap.add_argument("--no-external-thought", dest="external_thought", action="store_false")
    ap.set_defaults(external_thought=True)

    ap.add_argument("--external-reflection", dest="external_reflection", action="store_true")
    ap.add_argument("--no-external-reflection", dest="external_reflection", action="store_false")
    ap.set_defaults(external_reflection=True)

    ap.add_argument("--use-planner", dest="use_planner", action="store_true")
    ap.add_argument("--no-use-planner", dest="use_planner", action="store_false")
    ap.set_defaults(use_planner=True)

    ap.add_argument("--stage-reward", type=float, default=0.25)
    ap.add_argument("--penalty-parse", type=float, default=0.5)
    ap.add_argument("--penalty-dup-thought", type=float, default=0.1)
    ap.add_argument("--penalty-tool", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)

    # Chat templating in encode_query (same as training: "auto")
    ap.add_argument("--chat-mode", choices=["auto", "on", "off"], default="auto")

    # Per-step files
    ap.add_argument("--step-dir", default="logs/minippo_steps_dir", help="root dir for per-step outputs")
    ap.add_argument("--step-run-tag", default="", help="run tag under <dataset>/ (default: timestamp)")
    ap.add_argument("--log-steps-stdout", action="store_true", help="print concise per-step line to console")

    # Only affects pretty view inside step_logs (files store full prompt anyway)
    ap.add_argument("--prompt-max-chars", type=int, default=2000)

    # Chat 强校验：不走 chat 模板就直接退出（与训练保持一致）
    ap.add_argument("--require-chat", action="store_true",
                    help="assert chat templating is used; abort if not")

    return ap


# ---------------------------- main ---------------------------- #

def main():
    args = build_argparser().parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- per-step root
    run_ts = time.strftime("%Y%m%d_%H%M%S")
    run_tag = args.step_run_tag or run_ts
    step_root = args.step_dir
    os.makedirs(step_root, exist_ok=True)
    print(f"[steps] per-step files will be saved under: {os.path.join(step_root, args.dataset, run_tag)}")

    # ---- tokenizer
    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    _ = _ensure_pad_id(tok)  # kept for parity / future use

    # ---- model (mirror training: 4-bit NF4 quant, balanced sharding)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=(torch.bfloat16 if _bf16_ok() else torch.float16),
    )
    policy = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_cfg,
        device_map="balanced",
        max_memory=_guess_max_memory(args.reserve_gib),
        trust_remote_code=True,
    )

    # ---- optional LoRA adapter (replicate your trained actor)
    if args.resume:
        try:
            policy = PeftModel.from_pretrained(policy, args.resume)
            print(f"[resume] loaded LoRA adapter from: {args.resume}")
        except Exception as e:
            print(f"[resume][warn] failed to load LoRA from {args.resume}: {e}")

    dev = next(policy.parameters()).device
    print(f"[device] primary={dev} bf16_ok={_bf16_ok()} shards={getattr(policy, 'hf_device_map', None)}")

    # ---- helper wrapper (exactly as training)
    helper = ChatHFWrapper(model=policy, tokenizer=tok)

    # ---- env (training parity)  ★ 修正: stage_reward（不要写成 stage_reword）
    env = TotEnv(
        dataset_name=args.dataset,
        llm=helper,                        # training uses ChatHFWrapper here
        external_thought=bool(args.external_thought),
        external_reflection=bool(args.external_reflection),
        use_planner=bool(args.use_planner),
        stage_reward=float(args.stage_reward),
        eval_mode="exact",
    )

    # ---- cursor/rewarder (training parity)
    cursor = EnvCursor(env, tok, chat_helper=helper, chat_mode=args.chat_mode, device=dev)

    # === 强校验（与训练一致，但允许“预模板化”） ===
    mode = getattr(cursor, "chat_mode", "auto")
    has_helper = bool(helper is not None and hasattr(helper, "build_query_ids"))
    has_template = hasattr(tok, "apply_chat_template")

    first_obs = getattr(cursor, "obs", "") or ""

    def _looks_pre_templated_chat(text: str) -> bool:
        markers = ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|im_start|>", "<|im_end|>")
        return isinstance(text, str) and any(m in text for m in markers)

    pre_templated = _looks_pre_templated_chat(first_obs)

    will_use_chat = ((mode in ("on", "auto")) and (has_helper or has_template)) or pre_templated
    print(f"[chat] mode={mode} helper={has_helper} template={has_template} pre_templated={pre_templated} -> use_chat={will_use_chat}")

    if args.require_chat and not will_use_chat:
        raise SystemExit(
            "[chat][FATAL] --require-chat is set, but neither ChatHFWrapper.build_query_ids/tokenizer.apply_chat_template "
            "is available, nor is the prompt pre-templated. Use an *Instruct* model or a pre-templated prompt."
        )

    rewarder = RewardComputer(
        cursor,
        penalty_parse=args.penalty_parse,
        penalty_dup_thought=args.penalty_dup_thought,
        penalty_tool=args.penalty_tool,
    )

    # ---- STRICT-SERIAL rollout loop (no PPO/updates)
    for it in range(1, int(args.iters) + 1):
        step_logs_all: List[Dict[str, Any]] = []

        with torch.no_grad():
            for _ in range(int(args.steps)):
                # 1) 只取 1 条
                item = cursor.next_prompt()

                # 2) 生成（与训练同一函数/同一设置） ★ 强制用“底座 LM”
                base_for_gen = getattr(policy, "pretrained_model", policy)
                (resp_ids, resp_text) = generate_for_batch(
                    actor_pretrained=base_for_gen,
                    tokenizer=tok,
                    device=dev,
                    prompts=[item],
                    max_new_thought=args.max_new_thought,
                    max_new_action=args.max_new_action,
                    max_new_reflection=args.max_new_reflection,
                    temperature=args.temperature,
                )[0]

                # 3) 立刻推进 env，并拿到 FULL step_logs
                _, _, step_logs = rewarder.score_and_advance(
                    [item], [(resp_ids, resp_text)],
                    want_logs=True,
                    prompt_max_chars=args.prompt_max_chars
                )
                step_logs_all.extend(step_logs)

        # 4) 每步写文件（JSON + pretty TXT）——包含原始解码与 chat 审计字段
        _save_step_records(step_root, args.dataset, run_tag, it, step_logs_all, args.log_steps_stdout)

    print("[done] dry-run sampler completed.")


if __name__ == "__main__":
    main()

