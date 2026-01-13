# -*- coding: utf-8 -*-
"""
QLoRA 4-bit LoRA SFT 训练脚本
- 数据：每行 {"conversations":[{"from":"system","value":...},{"from":"user","value":...},{"from":"assistant","value":...}]}
- 输入：chat_template(system+user, add_generation_prompt=True)
- 目标：assistant 文本（labels 仅在答案段非 -100；其余位置 -100）
- 模型：bitsandbytes 4-bit 量化 + PEFT LoRA
"""

import os
import math
import json
import argparse
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Set

import torch
from torch.utils.data import default_collate
from datasets import load_dataset, Dataset, concatenate_datasets, interleave_datasets, config

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)


# ----------------------------
# Utils
# ----------------------------

def bf16_available() -> bool:
    try:
        return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    except Exception:
        return False


def is_distributed() -> bool:
    """Detect DDP launch via env vars (works before dist.init)."""
    try:
        if int(os.getenv("WORLD_SIZE", "1")) > 1:
            return True
    except Exception:
        pass
    try:
        import torch.distributed as dist
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    except Exception:
        return False


def pick_compute_dtype(user: str = "auto"):
    if user.lower() == "bf16":
        return torch.bfloat16
    if user.lower() == "fp16":
        return torch.float16
    return torch.bfloat16 if bf16_available() else torch.float16


def ensure_pad_token(tokenizer: AutoTokenizer):
    # Llama 类模型常无 pad_token，直接对齐到 eos
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            # 强兜底
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    # 训练时建议右侧 padding，方便 labels 对齐
    tokenizer.padding_side = "right"


def normalize_text(s: str) -> str:
    return " ".join((s or "").strip().split())


def example_has_leak(conversations: List[Dict[str, str]]) -> bool:
    """简单再校验：assistant 文本不要是 system+user 的子串"""
    sys_txt = ""
    user_txt = ""
    ans_txt = ""
    for m in (conversations or []):
        role = (m.get("from") or "").lower()
        if role == "system":
            sys_txt += "\n" + (m.get("value") or "")
        elif role == "user":
            user_txt += "\n" + (m.get("value") or "")
        elif role == "assistant":
            ans_txt = (m.get("value") or "")
    prompt_all = normalize_text(sys_txt + "\n" + user_txt).lower()
    ans_norm = normalize_text(ans_txt).lower()
    return bool(ans_norm) and (ans_norm in prompt_all)


def apply_chat_template_to_prompt(tokenizer: AutoTokenizer, conversations: List[Dict[str, str]]) -> List[int]:
    """把 system+user 转为 prompt ids（带 assistant 起始标记）"""
    sys_txt = ""
    user_txt = ""
    for m in conversations:
        role = (m.get("from") or "").lower()
        if role == "system":
            sys_txt = m.get("value") or ""
        elif role == "user":
            user_txt = m.get("value") or ""
    messages = []
    if sys_txt:
        messages.append({"role": "system", "content": sys_txt})
    messages.append({"role": "user", "content": user_txt})

    # 优先使用官方 chat_template
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer(
            prompt_text, add_special_tokens=False, return_attention_mask=False
        )["input_ids"]
    except TypeError:
        # 兼容老版本
        prompt_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors=None
        )
        if isinstance(prompt_ids, str):
            prompt_ids = tokenizer(prompt_ids, add_special_tokens=False)["input_ids"]
    return prompt_ids


def encode_answer(tokenizer: AutoTokenizer, answer: str) -> List[int]:
    ids = tokenizer(answer, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    # 结尾追加 EOS，帮助模型学会终止
    if tokenizer.eos_token_id is not None:
        if len(ids) == 0 or ids[-1] != tokenizer.eos_token_id:
            ids = ids + [tokenizer.eos_token_id]
    return ids


def truncate_pair(prompt_ids: List[int], answer_ids: List[int], max_len: int) -> (List[int], List[int]):
    """尽量保留答案完整；如超长，优先裁剪 prompt（保留尾部），必要时截断答案尾部。"""
    if len(prompt_ids) + len(answer_ids) <= max_len:
        return prompt_ids, answer_ids
    # 至少给答案留出 1/3 空间
    min_ans = min(len(answer_ids), max(32, max_len // 3))
    # 先尝试仅裁剪 prompt
    keep_prompt = max_len - len(answer_ids)
    if keep_prompt > 16:
        return prompt_ids[-keep_prompt:], answer_ids
    # 否则 prompt 留少量 token，答案也截断到上限
    keep_prompt = max(8, max_len // 8)
    keep_answer = max_len - keep_prompt
    return prompt_ids[-keep_prompt:], answer_ids[:keep_answer]


# ----------------------------
# Dataset preprocess
# ----------------------------

def load_tot_jsonl(paths: List[str]) -> Dataset:
    parts = []
    for p in paths:
        ds = load_dataset("json", data_files=p, split="train")
        parts.append(ds)
    if len(parts) == 1:
        return parts[0]
    # 默认 concat，你也可以在 main 里改为 interleave
    return concatenate_datasets(parts)


def build_preprocess_fn(tokenizer: AutoTokenizer, max_seq_len: int, recheck_anti_leak: bool):
    def _fn(ex: Dict[str, Any]) -> Dict[str, Any]:
        conv = ex.get("conversations") or []
        # （可选）再做一次防泄漏：把有嫌疑的样本直接过滤掉
        if recheck_anti_leak and example_has_leak(conv):
            return {"input_ids": [], "labels": [], "ignore": True}

        # 解析 assistant 文本
        assistant = ""
        for m in conv:
            if (m.get("from") or "").lower() == "assistant":
                assistant = m.get("value") or ""
                break

        prompt_ids = apply_chat_template_to_prompt(tokenizer, conv)
        answer_ids = encode_answer(tokenizer, assistant)

        total_len = len(prompt_ids) + len(answer_ids)
        if total_len > max_seq_len:
            return {"input_ids": [], "labels": [], "ignore": True}
        prompt_ids, answer_ids = truncate_pair(prompt_ids, answer_ids, max_seq_len)
        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids  # 仅答案部分计算loss

        return {"input_ids": input_ids, "labels": labels, "ignore": False}
    return _fn


@dataclass
class DataCollatorForCausalLM:
    tokenizer: AutoTokenizer
    pad_token_id: int = -1

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # 过滤被标记 ignore 的样本
        feats = [f for f in features if not f.get("ignore", False)]
        if len(feats) == 0:
            # Trainer 会跳过空 batch；这里简单垫个空
            feats = [{"input_ids": [self.pad_token_id], "labels": [-100]}]

        input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in feats]
        labels = [torch.tensor(f["labels"], dtype=torch.long) for f in feats]

        # 找出最长长度并进行右侧 padding
        max_len = max(x.size(0) for x in input_ids)
        pad_id = self.pad_token_id if self.pad_token_id >= 0 else (self.tokenizer.pad_token_id or 0)

        padded_inputs = []
        padded_labels = []
        attn_masks = []
        for ids, lab in zip(input_ids, labels):
            pad_len = max_len - ids.size(0)
            if pad_len > 0:
                ids = torch.nn.functional.pad(ids, (0, pad_len), value=pad_id)
                lab = torch.nn.functional.pad(lab, (0, pad_len), value=-100)
            padded_inputs.append(ids)
            padded_labels.append(lab)
            attn_masks.append((ids != pad_id).long())

        batch = {
            "input_ids": torch.stack(padded_inputs),
            "labels": torch.stack(padded_labels),
            "attention_mask": torch.stack(attn_masks),
        }
        return batch


# ----------------------------
# Model / LoRA
# ----------------------------

def load_qlora_base(model_name: str, attn_impl: str, compute_dtype: torch.dtype):
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )
    distributed = is_distributed()
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    device_map = {"": local_rank} if distributed else "auto"
    if distributed:
        print(f"[model] detected distributed launch (WORLD_SIZE>1), forcing device_map={{'': {local_rank}}}")
    else:
        print("[model] single process, allowing device_map='auto'")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        device_map=device_map,
        attn_implementation=attn_impl,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    return model


def _collect_leaf_module_suffixes(model: AutoModelForCausalLM) -> Set[str]:
    names: Set[str] = set()
    for name, _ in model.named_modules():
        suffix = name.split(".")[-1]
        names.add(suffix)
    return names


def infer_default_lora_modules(model: AutoModelForCausalLM) -> List[str]:
    """Best-effort LoRA target modules based on model_type + actual module names."""
    model_type = (getattr(model.config, "model_type", "") or "").lower()
    suffixes = _collect_leaf_module_suffixes(model)

    def _filter(candidates: List[str]) -> List[str]:
        existing = [m for m in candidates if m in suffixes]
        return existing if existing else candidates

    if "qwen" in model_type:
        # Qwen2/3：MLP 仍使用 gate/up/down，早期版本保留 w1/w2/w3
        return _filter([
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "w1", "w2", "w3",
        ])
    if any(tag in model_type for tag in ("llama", "mistral", "yi")):
        return _filter([
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ])
    # Fallback：保守沿用常见投影层
    return _filter([
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])


def attach_lora(model: AutoModelForCausalLM,
                r: int = 16,
                alpha: int = 32,
                dropout: float = 0.05,
                target_modules: Optional[List[str]] = None):
    if target_modules is None or len(target_modules) == 0:
        target_modules = infer_default_lora_modules(model)
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    # 仅 LoRA 训练
    for n, p in model.named_parameters():
        p.requires_grad = ("lora_" in n) or ("adapter" in n)
    try:
        model.print_trainable_parameters()
    except Exception:
        pass
    return model


# ----------------------------
# Main
# ----------------------------

def main():
    parser = argparse.ArgumentParser()
    # 必填
    parser.add_argument("--model", type=str,
                        default="meta-llama/Meta-Llama-3.1-8B-Instruct",
                        help="基座模型")
    parser.add_argument("--data", type=str, nargs="+", required=True,
                        help="一个或多个 .jsonl 文件路径（如 tot/sft/sft_thought.jsonl tot/sft/sft_action.jsonl ...）")
    parser.add_argument("--out", type=str, required=True, help="输出目录（LoRA 适配器将保存在该目录）")

    # 训练超参
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=4, help="per-device batch size")
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_steps", type=int, default=-1, help=">0 则覆盖 epochs")
    parser.add_argument("--seed", type=int, default=42)

    # 序列与精度
    parser.add_argument("--max_seq_len", type=int, default=4096)
    parser.add_argument("--compute_dtype", type=str, default="auto", choices=["auto", "bf16", "fp16"])
    parser.add_argument("--attn_impl", type=str, default="sdpa", choices=["sdpa", "flash_attention_2"])

    # LoRA
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", type=str, default="",
                        help="逗号分隔的 LoRA 目标模块；为空则按模型类型自动推断（支持 Llama/Qwen 等）。")

    # 数据混合
    parser.add_argument("--mix", type=str, default="concat", choices=["concat", "interleave"],
                        help="多文件混合策略：串接或按概率交错采样")
    parser.add_argument("--mix_probs", type=str, default="",
                        help="当 mix=interleave 时使用，如 '0.4,0.4,0.2' 与 --data 顺序一一对应")

    # 其他
    parser.add_argument("--recheck_anti_leak", action="store_true",
                        help="训练前再次用字符串包含关系过滤可能泄漏样本")
    parser.add_argument("--deepspeed", type=str, default="",
                        help="DeepSpeed 配置 JSON 路径（可选）")
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=50)

    args = parser.parse_args()
    set_seed(args.seed)

    # ---- tokenizer ----
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=False, trust_remote_code=True)
    ensure_pad_token(tok)

    # ---- dataset ----
    raw_splits = []
    for p in args.data:
        ds = load_dataset("json", data_files=p, split="train")
        raw_splits.append(ds)

    if len(raw_splits) == 1 or args.mix == "concat":
        dataset = concatenate_datasets(raw_splits) if len(raw_splits) > 1 else raw_splits[0]
    else:
        # 交错采样
        probs = None
        if args.mix_probs:
            parts = [float(x) for x in args.mix_probs.split(",") if x.strip()]
            if len(parts) == len(raw_splits):
                s = sum(parts)
                probs = [x / s for x in parts]
        dataset = interleave_datasets(
            raw_splits,
            probabilities=probs,
            seed=args.seed,
            stopping_strategy="all_exhausted",
        )

    preprocess_fn = build_preprocess_fn(tok, args.max_seq_len, args.recheck_anti_leak)
    num_proc = int(os.getenv("HF_DATASETS_NUM_PROC", "0"))
    if num_proc <= 0:
        num_proc = min(os.cpu_count() or 1, 8)
    proc = dataset.map(preprocess_fn, remove_columns=dataset.column_names, num_proc=num_proc)

    # 过滤空样本（被 ignore 或 token 化失败）
    proc = proc.filter(lambda x: (not x.get("ignore", False)) and len(x["input_ids"]) > 0)

    # ---- model (4-bit QLoRA) ----
    compute_dtype = pick_compute_dtype(args.compute_dtype)
    model = load_qlora_base(args.model, args.attn_impl, compute_dtype)
    model = prepare_model_for_kbit_training(model)
    # gradient checkpointing + 关闭缓存
    try:
        # use_reentrant=False 可避免 DDP + checkpoint 触发 “mark variable ready twice”
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        pass
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    cli_target_modules = None
    if args.lora_target_modules:
        cli_target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]

    model = attach_lora(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=cli_target_modules,
    )

    # ---- collator ----
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    collator = DataCollatorForCausalLM(tokenizer=tok, pad_token_id=pad_id)

    # ---- training args ----
    total_train_examples = len(proc)
    print(f"[data] total train examples: {total_train_examples}")

    train_args = TrainingArguments(
        output_dir=args.out,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs if args.max_steps <= 0 else 1,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=(compute_dtype == torch.bfloat16),
        fp16=(compute_dtype == torch.float16),
        dataloader_num_workers=min(4, os.cpu_count() or 1),
        report_to="none",               # 如需 wandb 改为 "wandb"
        remove_unused_columns=False,    # 我们手工构造了 input_ids/labels
        deepspeed=(args.deepspeed or None),
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=proc,
        data_collator=collator,
        tokenizer=tok,
    )

    trainer.train()

    # 只保存 LoRA 适配器
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"[done] LoRA adapter saved to: {args.out}")


if __name__ == "__main__":
    main()
