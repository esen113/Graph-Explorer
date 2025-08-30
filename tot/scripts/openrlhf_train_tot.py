# -*- coding: utf-8 -*-
"""
OpenRLHF + ToT Env: Online PPO with multi-phase (thought/action/reflection).

关键设计（与原脚本行为完全对齐）：
- “两层极薄适配”：
  (1) PromptProvider：从 TotEnv 拿 obs（含 phase），编码成 prompt_ids，批量喂给 actor 采样。
  (2) RewardComputer：把 actor 的 response_text 回灌 env.step()，得到 base_r、info，应用“只罚出错步”的奖励整形；
      若当前步为 action，则把同一份 final_r 镜像给上一条 thought（队列记账）。

- KL / PPO 更新：由 OpenRLHF 的 PPO 引擎完成。
  我们构造经验条目：
    {input_ids, attention_mask, response_mask, rewards, metas}
  input_ids = concat(prompt_ids, response_ids)，只在 response 段计算 logprob/KL/优势。

- 保留：bitsandbytes 4bit、QLoRA、chat 模板编码、显式 attention_mask、Debug JSONL、checkpoint 保存。
"""

import os, json, logging, argparse, random
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn as nn

# —— HF & TRL（用于：带价值头策略 + 参考模型克隆）——
from transformers import AutoTokenizer, BitsAndBytesConfig, GenerationConfig
from trl import AutoModelForCausalLMWithValueHead, create_reference_model

# —— LoRA —— #
from peft import LoraConfig

# —— 你的 ToT 环境 —— #
from tot.chat_hf_wrapper import ChatHFWrapper
from tot.env.rl_env import TotEnv


# ========================= Utils & Builders ========================= #

def setup_logger():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def set_global_flags():
    # 提升吞吐（可选）
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def seed_everything(seed: int):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_generation_config_on_wrapper(wrapper_model, tok):
    """把 .generation_config 补齐到 wrapper（优先取底座）。并对齐 eos/pad。"""
    base = getattr(wrapper_model, "pretrained_model", wrapper_model)
    gen_cfg = getattr(wrapper_model, "generation_config", None) or getattr(base, "generation_config", None)
    if gen_cfg is None and hasattr(base, "config"):
        try:
            gen_cfg = GenerationConfig.from_model_config(base.config)
        except Exception:
            gen_cfg = GenerationConfig()
    if tok is not None:
        if getattr(gen_cfg, "eos_token_id", None) is None and tok.eos_token_id is not None:
            gen_cfg.eos_token_id = tok.eos_token_id
        if getattr(gen_cfg, "pad_token_id", None) is None and tok.pad_token_id is not None:
            gen_cfg.pad_token_id = tok.pad_token_id
    wrapper_model.generation_config = gen_cfg


def _resolve_attn_impl(attn_impl: str) -> str:
    # flash2 → 只有在安装了 flash-attn 时使用，否则回退到 sdpa
    if attn_impl == "flash2":
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except Exception:
            logging.warning("[ATTN] flash-attn not found, fallback to sdpa.")
            return "sdpa"
    return attn_impl if attn_impl in {"sdpa", "eager", "auto"} else "auto"


def build_policy_and_tok(model_id: str, load_in_4bit=False, lora=None, dtype="bf16", attn_impl="auto"):
    # 1) tokenizer
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    # 2) dtype
    if dtype == "bf16":
        td = torch.bfloat16
    elif dtype == "fp16":
        td = torch.float16
    else:
        td = torch.float32

    # 3) quantization
    qconf = None
    if load_in_4bit:
        compute_dtype = torch.bfloat16 if dtype == "bf16" else (torch.float16 if dtype == "fp16" else torch.float32)
        qconf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype
        )

    # 4) LoRA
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

    # 5) policy with value head
    attn_impl_resolved = _resolve_attn_impl(attn_impl)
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
        base.config.use_cache = False  # 训练期关 cache；生成时再开
    except Exception:
        pass

    ensure_generation_config_on_wrapper(policy, tok)
    return policy, tok


def print_trainable_summary(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info("[Trainable] %.2f%% params trainable (%d/%d)", 100.0*trainable/total, trainable, total)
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


def save_ckpt(policy, engine, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    # 优先尝试发动机的 save（若支持）
    try:
        if engine is not None and hasattr(engine, "save_model"):
            engine.save_model(outdir)
            logging.info("[SAVE] checkpoint via engine.save_model -> %s", outdir)
            return
    except Exception as e:
        logging.warning("[SAVE] engine.save_model failed: %s", e)
    # 兜底保存 policy
    try:
        policy.save_pretrained(outdir)
        logging.info("[SAVE] checkpoint via policy.save_pretrained -> %s", outdir)
    except Exception as e:
        logging.warning("[SAVE] fallback policy.save_pretrained failed: %s", e)


# ========================= Thin Adapters (核心两层) ========================= #

@dataclass
class PromptItem:
    qid: int
    phase: str
    prompt_ids: torch.Tensor         # 1D
    prompt_attn: torch.Tensor        # 1D


@dataclass
class ResponseItem:
    qid: int
    phase: str
    prompt_ids: torch.Tensor         # 1D
    prompt_attn: torch.Tensor        # 1D
    resp_ids: torch.Tensor           # 1D (newly generated segment only)
    resp_text: str
    info_before: Dict                # env info at prompt time（可选）
    info_after: Dict                 # env info after step（可选）


class EnvCursor:
    """封装一个可持续“取下一步 obs”的游标；内部驱动同一个 TotEnv 实例。"""
    def __init__(self, env: TotEnv, tokenizer: AutoTokenizer, chat_helper: Optional[ChatHFWrapper],
                 chat_mode: str = "auto", device: torch.device = torch.device("cuda")):
        self.env = env
        self.tok = tokenizer
        self.chat_helper = chat_helper
        self.chat_mode = chat_mode
        self.device = device

        self.obs, _, self.done, self.info = self.env.reset(sample="sequence")
        self.qid_counter = 0
        self.prev_thought_queue: List[Tuple[int, torch.Tensor, torch.Tensor]] = []  # 存 (qid, prompt_ids, resp_ids_for_that_thought)

    def _encode_query(self, obs: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """chat 模板或普通模式编码 + attention_mask（显式）"""
        def has_template(tk): return hasattr(tk, "apply_chat_template")
        use_chat = (self.chat_mode == "on") or (self.chat_mode == "auto" and has_template(self.tok))
        if use_chat:
            messages = [{"role": "user", "content": obs}]
            if self.chat_helper is not None:
                ids = self.chat_helper.build_query_ids(messages, device=self.device, add_generation_prompt=True)  # [1,L]
            else:
                text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        else:
            ids = self.tok(obs, return_tensors="pt", add_special_tokens=True).input_ids.to(self.device)
        attn = (ids != self.tok.pad_token_id).long().to(self.device)
        return ids[0], attn[0]

    def next_prompt(self) -> PromptItem:
        """拿到当前 obs 的编码作为一个 PromptItem，并记录 phase / qid。"""
        phase = self.info.get("phase", "action")
        prompt_ids, prompt_attn = self._encode_query(self.obs)
        self.qid_counter += 1
        return PromptItem(
            qid=self.qid_counter,
            phase=phase,
            prompt_ids=prompt_ids,
            prompt_attn=prompt_attn
        )

    def step_with_response_text(self, resp_text: str) -> Tuple[str, float, bool, Dict]:
        """把 response 文本喂回 env.step，返回下一轮的 (obs, reward, done, info)。"""
        next_obs, r, done, info = self.env.step(resp_text)
        self.obs, self.done, self.info = next_obs, done, info
        return next_obs, r, done, info

    def on_episode_end_if_any(self):
        if self.done:
            self.obs, _, self.done, self.info = self.env.reset(sample="sequence")
            self.prev_thought_queue.clear()


class PromptProvider:
    """批量取 B 个 PromptItem（串行滚动一个 env，就像你原训练循环，只是批量化）。"""
    def __init__(self, cursor: EnvCursor):
        self.cursor = cursor

    def next_batch(self, batch_size: int) -> List[PromptItem]:
        items = []
        for _ in range(batch_size):
            items.append(self.cursor.next_prompt())
            # 不在这里推进 env；等 RewardComputer 消费模型的响应后再推进
        return items


class RewardComputer:
    """
    把 response_text 回灌 env.step() -> base_r/info -> 应用“只罚出错步”的 shaping；
    若当前是 action：把 final_r 镜像给上一条 thought（通过 EnvCursor.prev_thought_queue 记账）。
    """
    def __init__(self, cursor: EnvCursor, penalty_parse=0.5, penalty_dup=0.1, penalty_tool=0.2):
        self.cursor = cursor
        self.penalty_map = {
            "parse": float(penalty_parse),
            "duplicate_thought": float(penalty_dup),
            "tool_error": float(penalty_tool),
        }

    def _apply_error_shaping(self, base_r: float, info: Dict) -> Tuple[float, float, Optional[str]]:
        r = float(base_r)
        err = info.get("last_err_code")
        if not err:
            return r, 0.0, None
        penalty = float(self.penalty_map.get(err, 0.0))
        return r - penalty, penalty, err

    def score_and_advance(
        self,
        prompts: List[PromptItem],
        responses: List[Tuple[torch.Tensor, str]],   # (resp_ids, resp_text) per prompt
    ) -> Tuple[List["Experience"], List[Dict]]:
        """
        对齐 prompts 与 responses，逐条推进 env，产出 experience 列表（含“镜像 Thought”补票）。
        返回 (experiences, step_stats_list)。
        """
        experiences: List[Experience] = []
        stats_list: List[Dict] = []

        for item, (resp_ids, resp_text) in zip(prompts, responses):
            # —— 回灌到 env —— #
            next_obs, base_r, done, info_after = self.cursor.step_with_response_text(resp_text)
            final_r, penalty, err_code = self._apply_error_shaping(base_r, info_after)

            # 打包本步经验
            exp_main = pack_experience(
                qid=item.qid,
                phase=item.phase,
                prompt_ids=item.prompt_ids,
                resp_ids=resp_ids,
                tokenizer=self.cursor.tok,
                reward=final_r,
            )
            experiences.append(exp_main)

            # —— 镜像奖励：仅在 action 时，把同一份 final_r 给上一条 thought —— #
            if item.phase == "thought":
                # 把本条 thought 暂存到队列：等下一次 action 来发放镜像奖励
                self.cursor.prev_thought_queue.append((item.qid, item.prompt_ids, resp_ids))
            elif item.phase == "action":
                if self.cursor.prev_thought_queue:
                    tqid, t_prompt, t_resp = self.cursor.prev_thought_queue.pop(0)
                    exp_mirror = pack_experience(
                        qid=tqid,
                        phase="thought_mirror",
                        prompt_ids=t_prompt,
                        resp_ids=t_resp,
                        tokenizer=self.cursor.tok,
                        reward=final_r,
                    )
                    experiences.append(exp_mirror)
            # reflection：不镜像（与原逻辑保持一致）

            # Debug 记录
            stats = dict(
                qid=item.qid,
                phase_before=item.phase,
                phase_after=info_after.get("phase"),
                r_raw=float(base_r),
                penalty=float(penalty),
                r_final=float(final_r),
                err_code=err_code,
                stage=info_after.get("stage_index"),
                done=bool(done),
            )
            stats_list.append(stats)

            # 终局重置
            if done:
                self.cursor.on_episode_end_if_any()

        return experiences, stats_list


# ========================= Experience & Packing ========================= #

@dataclass
class Experience:
    """一次 bandit step 的最小训练单元（prompt → response → reward）。"""
    qid: int
    phase: str
    input_ids: torch.Tensor         # concat(prompt, response)  1D
    attention_mask: torch.Tensor    # 1D，对应 input_ids
    response_mask: torch.Tensor     # 1D，response 段为 1，其它为 0
    reward: torch.Tensor            # 标量 tensor(float32)
    meta: Dict


def pack_experience(qid: int, phase: str, prompt_ids: torch.Tensor, resp_ids: torch.Tensor,
                    tokenizer: AutoTokenizer, reward: float) -> Experience:
    input_ids = torch.cat([prompt_ids, resp_ids], dim=0)
    attn = (input_ids != tokenizer.pad_token_id).long()
    resp_mask = torch.zeros_like(input_ids, dtype=torch.long)
    resp_mask[-resp_ids.size(0):] = 1

    return Experience(
        qid=qid,
        phase=phase,
        input_ids=input_ids,
        attention_mask=attn,
        response_mask=resp_mask,
        reward=torch.tensor(float(reward), dtype=torch.float32, device=input_ids.device),
        meta={"qid": qid, "phase": phase, "resp_len": int(resp_ids.size(0))}
    )


# ========================= OpenRLHF Engine Wrapper ========================= #

class OpenRLHFEngine:
    """
    轻量封装 OpenRLHF 的 PPO 引擎。
    - 兼容多版本导入（若失败请根据你安装的 openrlhf 版本改“导入区”与“调用落点”两处）。
    - 假定：引擎能接受一批 Experience（或字典）并完成一次 PPO 更新。
    """
    def __init__(self, policy, ref_policy, tokenizer, lr: float, batch_size: int,
                 mini_batch_size: int, ppo_epochs: int, kl_coef: float):
        # [ENGINE IMPORT] —— 多版本兜底导入 —— #
        self._eng = None
        last_err = None
        candidates = [
            ("openrlhf.trainer.ppo_trainer", "PPOTrainer"),  # 常见路径 1
            ("openrlhf.trainer", "PPOTrainer"),              # 常见路径 2
        ]
        for mod, cls in candidates:
            try:
                _m = __import__(mod, fromlist=[cls])
                Trainer = getattr(_m, cls)
                self._eng = Trainer
                break
            except Exception as e:
                last_err = e
                continue
        if self._eng is None:
            raise ImportError(
                f"Cannot import OpenRLHF PPOTrainer from candidates={candidates}. "
                f"Please adjust the import to your version. Last error: {last_err}"
            )

        # [ENGINE INIT] —— 可能存在构造签名差异，这里做两轮尝试 —— #
        self.policy = policy
        self.ref = ref_policy
        self.tokenizer = tokenizer

        trainer = None
        try:
            # 签名 A
            trainer = self._eng(
                model=policy,
                ref_model=ref_policy,
                tokenizer=tokenizer,
                learning_rate=lr,
                batch_size=batch_size,
                mini_batch_size=mini_batch_size,
                num_ppo_epochs=ppo_epochs,
                kl_coef=kl_coef,
            )
        except TypeError:
            try:
                # 签名 B（参数名略不同）
                trainer = self._eng(
                    actor=policy,
                    ref=ref_policy,
                    tokenizer=tokenizer,
                    lr=lr,
                    batch_size=batch_size,
                    micro_batch_size=mini_batch_size,
                    ppo_epochs=ppo_epochs,
                    kl_coef=kl_coef,
                )
            except Exception as e:
                raise RuntimeError(f"OpenRLHF PPOTrainer signature mismatch: {e}\n"
                                   f"Please tweak __init__ in OpenRLHFEngine to your version.")
        self.trainer = trainer

    def update(self, experiences: List[Experience]) -> Dict:
        """
        把 Experience 批打包喂给引擎一次更新。不同版本引擎的输入字典 key 可能不同，
        这里统一转成较通用的字段；若仍不匹配，请按你版本在此处调整。
        """
        device = next(self.policy.parameters()).device
        batch = {
            "input_ids": [e.input_ids for e in experiences],
            "attention_mask": [e.attention_mask for e in experiences],
            "response_mask": [e.response_mask for e in experiences],
            "rewards": torch.stack([e.reward for e in experiences], dim=0).to(device),
            "meta": [e.meta for e in experiences],
        }

        # [ENGINE HOOK] —— 兼容多版本的“更新落点” —— #
        if hasattr(self.trainer, "update"):
            return self.trainer.update(batch)        # 版本一：update()
        elif hasattr(self.trainer, "train_step"):
            return self.trainer.train_step(batch)    # 版本二：train_step()
        elif hasattr(self.trainer, "learn"):
            return self.trainer.learn(batch)         # 版本三：learn()
        else:
            raise RuntimeError("OpenRLHF PPO trainer has no update/train_step/learn method.")

    def save_model(self, outdir: str):
        if hasattr(self.trainer, "save_model"):
            return self.trainer.save_model(outdir)
        if hasattr(self.trainer, "save_pretrained"):
            return self.trainer.save_pretrained(outdir)
        # 否则上层会兜底用 policy.save_pretrained


# ========================= Generation Helpers ========================= #

def gen_kwargs_for_phase(phase: str, args, tok: AutoTokenizer) -> Dict:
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
        use_cache=True,
    )


def generate_for_batch(actor_base, tok: AutoTokenizer, device: torch.device,
                       prompts: List[PromptItem], args) -> List[Tuple[torch.Tensor, str]]:
    """对一批 PromptItem 逐条生成；每条返回 (resp_ids_1D, resp_text)。"""
    outs: List[Tuple[torch.Tensor, str]] = []
    for it in prompts:
        with torch.no_grad():
            out_ids = actor_base.generate(
                input_ids=it.prompt_ids.unsqueeze(0),
                attention_mask=it.prompt_attn.unsqueeze(0),  # ★ 显式 attention_mask
                **gen_kwargs_for_phase(it.phase, args, tok)
            )
        resp_ids = out_ids[0, it.prompt_ids.size(0):]
        resp_text = tok.decode(resp_ids, skip_special_tokens=True)
        outs.append((resp_ids, resp_text))
    return outs


# ========================= 主训练入口 ========================= #

def main():
    setup_logger()
    set_global_flags()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--outdir", default="ppo_runs_orlhf")
    ap.add_argument("--chat-template", default="auto", choices=["auto","on","off"])

    # 生成长度
    ap.add_argument("--max-new-thought", type=int, default=64)
    ap.add_argument("--max-new-action", type=int, default=128)
    ap.add_argument("--max-new-reflection", type=int, default=192)

    ap.add_argument("--temperature", type=float, default=0.7)

    # PPO 超参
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

    # 错误惩罚
    ap.add_argument("--penalty-parse", type=float, default=0.5)
    ap.add_argument("--penalty-dup-thought", type=float, default=0.1)
    ap.add_argument("--penalty-tool", type=float, default=0.2)

    # 奖励度量（TotEnv 内部猴补）
    ap.add_argument("--reward-metric", default="gpt4_em", choices=["gpt4_em","em"])

    # 训练控制与日志
    ap.add_argument("--log-jsonl", default="ppo_steps.jsonl")
    ap.add_argument("--print-every", type=int, default=10)
    ap.add_argument("--max-total-steps", type=int, default=0)  # 0=无限
    ap.add_argument("--save-every", type=int, default=1000)   # 每多少 step 存一次
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)

    os.makedirs(args.outdir, exist_ok=True)
    jsonl_path = os.path.join(args.outdir, args.log_jsonl)
    f_log = open(jsonl_path, "a", encoding="utf-8")

    # 1) 策略 & tokenizer（含量化/LoRA）
    lora_cfg = dict(r=16, alpha=32, dropout=0.05) if args.use_lora else None
    actor, tok = build_policy_and_tok(
        args.model_id, load_in_4bit=args.load_in_4bit, lora=lora_cfg, dtype=args.dtype, attn_impl=args.attn_impl
    )
    print_trainable_summary(actor)
    device = next(actor.parameters()).device
    actor_base = getattr(actor, "pretrained_model", actor)  # 生成固定用底座 LM（与旧逻辑一致）

    # 2) 参考模型（KL）
    ref = create_reference_model(actor)
    ensure_generation_config_on_wrapper(ref, tok)

    # 3) 环境 + 游标 + 适配层
    chat_helper = ChatHFWrapper(model=actor, tokenizer=tok)

    # 猴补 TotEnv 最终奖励（GPT4 优先/EM 兜底）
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
            g = max(0.0, min(1.0, g))
        except Exception:
            g = None
        return max(em, g) if g is not None else em

    if args.reward_metric == "em":
        TotEnv._final_reward = _only_em
        logging.info("[Reward] use EM only.")
    else:
        TotEnv._final_reward = _gpt4_or_em
        logging.info("[Reward] use GPT4 score with EM fallback.")

    env = TotEnv(
        dataset_name=args.dataset,
        llm=chat_helper,
        external_thought=True,
        external_reflection=True,
        stage_reward=0.0,
        eval_mode="gpt4",
    )

    cursor = EnvCursor(env=env, tokenizer=tok, chat_helper=chat_helper,
                       chat_mode=args.chat_template, device=device)
    provider = PromptProvider(cursor)
    rwd = RewardComputer(
        cursor, penalty_parse=args.penalty_parse,
        penalty_dup=args.penalty_dup_thought,
        penalty_tool=args.penalty_tool
    )

    # 4) OpenRLHF PPO 引擎
    engine = OpenRLHFEngine(
        policy=actor, ref_policy=ref, tokenizer=tok,
        lr=args.lr, batch_size=args.batch_size,
        mini_batch_size=args.mini_batch, ppo_epochs=args.ppo_epochs,
        kl_coef=args.init_kl
    )

    # 5) 训练主循环（在线 Rollout + 更新）
    step_idx = 0
    try:
        while True:
            # (a) 取一批 prompt（仅编码，不推进 env）
            prompts = provider.next_batch(args.batch_size)  # List[PromptItem]

            # (b) 模型逐条生成（相位自适应 max_new_tokens）
            responses = generate_for_batch(actor_base, tok, device, prompts, args)
            # responses: List[(resp_ids, resp_text)]

            # (c) 回灌 env.step + 奖励整形 + 镜像（可能生成“补票”经验）
            experiences, stats_list = rwd.score_and_advance(prompts, responses)

            # (d) 一次 PPO 更新（由 OpenRLHF 引擎完成）
            train_stats = engine.update(experiences)

            # (e) Debug JSONL（沿用你的字段，并补 KL/显存）
            for s in stats_list:
                ext = {
                    "t": step_idx + 1,
                    "kl": float(train_stats.get("kl", -1.0)) if isinstance(train_stats, dict) else -1.0,
                    "lr": float(args.lr),
                    "mem_alloc": float(torch.cuda.memory_allocated()/1e9) if torch.cuda.is_available() else 0.0,
                    "mem_reserved": float(torch.cuda.memory_reserved()/1e9) if torch.cuda.is_available() else 0.0,
                }
                f_log.write(json.dumps({**s, **ext}, ensure_ascii=False) + "\n")
            f_log.flush()

            step_idx += len([s for s in stats_list if s["phase_before"] != "thought_mirror"])  # 只把“真步”累加
            if args.print_every and (step_idx % args.print_every == 0):
                last = stats_list[-1] if stats_list else {}
                logging.info(
                    "[step=%d] phase=%s -> %s | r=%.4f raw=%.4f - penalty=%.3f | err=%s | KL=%.4f | mem=%.1f/%.1f GB",
                    step_idx, last.get("phase_before"), last.get("phase_after"),
                    last.get("r_final", 0.0), last.get("r_raw", 0.0), last.get("penalty", 0.0),
                    last.get("err_code"), float(train_stats.get("kl", -1.0)) if isinstance(train_stats, dict) else -1.0,
                    float(torch.cuda.memory_allocated()/1e9) if torch.cuda.is_available() else 0.0,
                    float(torch.cuda.memory_reserved()/1e9) if torch.cuda.is_available() else 0.0
                )

            # (f) 保存
            if args.save_every and (step_idx % args.save_every == 0):
                save_ckpt(actor, engine, os.path.join(args.outdir, f"ckpt_step{step_idx}"))

            # (g) 终止条件
            if args.max_total_steps > 0 and step_idx >= args.max_total_steps:
                break

    finally:
        f_log.close()
        save_ckpt(actor, engine, os.path.join(args.outdir, "ppo_final"))


if __name__ == "__main__":
    main()

